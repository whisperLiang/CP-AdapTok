"""Zero-dependency Official Pretrained AdapTok loader, LoRA adaptation, and FlashAttention execution."""

import json
import math
import struct
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .pyramid_quantization import StageQuantized, _diagnostics
from .sf_config import SFAdapTokConfig

_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
}


def load_safetensors_subset(path: str | Path, prefixes_to_skip: tuple[str, ...] = ("prior_model.",)) -> dict[str, Tensor]:
    """Read a HuggingFace .safetensors file using Python stdlib + PyTorch with zero third-party deps."""
    file_path = Path(path)
    raw = file_path.read_bytes()
    header_len = struct.unpack_from("<Q", raw, 0)[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    data_start = 8 + header_len
    mv = memoryview(bytearray(raw))
    tensors: dict[str, Tensor] = {}
    for key, meta in header.items():
        if key == "__metadata__" or key.startswith(prefixes_to_skip):
            continue
        dtype = _SAFETENSORS_DTYPES[meta["dtype"]]
        begin, end = meta["data_offsets"]
        buf = mv[data_start + begin : data_start + end]
        if end == begin:
            tensors[key] = torch.empty(meta["shape"], dtype=dtype)
        else:
            tensors[key] = torch.frombuffer(buf, dtype=dtype).reshape(meta["shape"]).clone()
    return tensors


class LoRALinear(nn.Module):
    """Linear layer with zero-initialized LoRA adapter and automatic eval-time weight merging."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.scale = alpha / float(max(1, rank))
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.xavier_uniform_(self.weight)

        if rank > 0:
            self.lora_a = nn.Parameter(torch.empty(rank, in_features))
            self.lora_b = nn.Parameter(torch.zeros(out_features, rank))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        else:
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)
        self._merged_cache: Tensor | None = None

    def train(self, mode: bool = True) -> "LoRALinear":
        super().train(mode)
        self._merged_cache = None
        return self

    def _invalidate_cache(self) -> None:
        self._merged_cache = None

    def forward(self, x: Tensor) -> Tensor:
        if self.rank <= 0 or self.lora_a is None or self.lora_b is None:
            return F.linear(x, self.weight, self.bias)
        if not self.training:
            if self._merged_cache is None or self._merged_cache.device != self.weight.device:
                delta = (self.lora_b.float() @ self.lora_a.float()) * self.scale
                self._merged_cache = (self.weight.float() + delta).to(self.weight.dtype).detach()
            return F.linear(x, self._merged_cache.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))
        base = F.linear(x, self.weight, self.bias)
        lora = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale
        return base + lora


class _FoundationViTBlock(nn.Module):
    """Exact architectural match to Official AdapTok's timm ViT Block with FlashAttention & LoRA."""

    def __init__(self, dim: int, heads: int, lora_rank: int = 16, lora_alpha: float = 16.0):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = LoRALinear(dim, dim * 3, bias=False, rank=lora_rank, alpha=lora_alpha)
        self.proj = LoRALinear(dim, dim, bias=True, rank=lora_rank, alpha=lora_alpha)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.fc1 = nn.Linear(dim, dim * 4, bias=True)
        self.fc2 = nn.Linear(dim * 4, dim, bias=True)

    def forward_full(self, x: Tensor) -> Tensor:
        """Unmasked bidirectional FlashAttention (exact Group-0 encoder match)."""
        b, n, c = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        x = x + self.proj(out)
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x

    def forward_decoupled(
        self, z_lat: Tensor, x_img: Tensor, lat_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Exact Group-0 full_causal_type2 decoder: lat->lat only, img->(lat + img)."""
        b, k_len, c = z_lat.shape
        p_len = x_img.size(1)
        qkv_l = self.qkv(self.norm1(z_lat)).reshape(b, k_len, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        qkv_i = self.qkv(self.norm1(x_img)).reshape(b, p_len, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        ql, kl, vl = qkv_l.unbind(0)
        qi, ki, vi = qkv_i.unbind(0)
        k_cat = torch.cat((kl, ki), dim=2)
        v_cat = torch.cat((vl, vi), dim=2)

        if lat_mask is None:
            ol = F.scaled_dot_product_attention(ql, kl, vl)
            oi = F.scaled_dot_product_attention(qi, k_cat, v_cat)
        else:
            # lat_mask: [B, 1, 1, k_len] bool
            img_ones = torch.ones((b, 1, 1, p_len), dtype=torch.bool, device=z_lat.device)
            cat_mask = torch.cat((lat_mask, img_ones), dim=-1)
            ol = F.scaled_dot_product_attention(ql, kl, vl, attn_mask=lat_mask)
            oi = F.scaled_dot_product_attention(qi, k_cat, v_cat, attn_mask=cat_mask)

        z_lat = z_lat + self.proj(ol.transpose(1, 2).reshape(b, k_len, c))
        z_lat = z_lat + self.fc2(F.gelu(self.fc1(self.norm2(z_lat))))
        x_img = x_img + self.proj(oi.transpose(1, 2).reshape(b, p_len, c))
        x_img = x_img + self.fc2(F.gelu(self.fc1(self.norm2(x_img))))
        return z_lat, x_img


class FoundationVQ(nn.Module):
    """Exact L2-normalized VQ bottleneck matching Official AdapTok's 8,192 codebook."""

    def __init__(self, vit_dim: int, vq_dim: int, codebook_size: int, w_commit: float = 0.25):
        super().__init__()
        self.vit_dim = vit_dim
        self.vq_dim = vq_dim
        self.codebook_size = codebook_size
        self.w_commit = w_commit
        self.in_linear = nn.Linear(vit_dim, vq_dim, bias=True)
        self.embedding = nn.Embedding(codebook_size, vq_dim)
        self.out_linear = nn.Linear(vq_dim, vit_dim, bias=True)
        nn.init.normal_(self.embedding.weight, std=0.02)

    def normalized_codebook(self) -> Tensor:
        with torch.autocast(self.embedding.weight.device.type, enabled=False):
            return F.normalize(self.embedding.weight.float(), p=2, dim=-1)

    def encode(self, z: Tensor, diagnostics: bool = False) -> StageQuantized:
        z_proj = self.in_linear(z)
        with torch.autocast(z.device.type, enabled=False):
            u = F.normalize(z_proj.float(), p=2, dim=-1)
            emb = self.normalized_codebook()
            sim = torch.einsum("bnd,kd->bnk", u, emb)
            codes = sim.argmax(dim=-1).to(torch.int32)
            q = F.embedding(codes.long(), emb)
            loss = (
                self.w_commit * F.mse_loss(u, q.detach())
                if self.training
                else u.new_zeros(())
            )
            if self.embedding.weight.requires_grad and self.training:
                loss = loss + F.mse_loss(q, u.detach())
            q_ste = u + (q - u).detach() if self.training else q
        out = self.out_linear(q_ste.to(self.out_linear.weight.dtype))
        stats = _diagnostics(z_proj.detach(), codes) if diagnostics else None
        return StageQuantized(out, codes, loss, stats)

    def dequantize(self, codes: Tensor) -> Tensor:
        emb = self.normalized_codebook()
        q = F.embedding(codes.long(), emb)
        return self.out_linear(q.to(self.out_linear.weight.dtype))


class OfficialFoundationBackbone(nn.Module):
    """4-frame streaming ViT-B + VQ-8192 foundation inherited from Official Pretrained AdapTok."""

    encoder_patch_pe: Tensor
    decoder_latent_pe: Tensor
    decoder_patch_query_embed: Tensor

    def __init__(self, config: SFAdapTokConfig, *, load_pretrained: bool = True):
        super().__init__()
        self.config = config
        self.grad_checkpointing = False
        d = config.vit_dim
        p_toks = config.patches_per_window
        k_f = config.foundation_tokens_per_window

        self.patch_proj = nn.Conv3d(
            3,
            d,
            kernel_size=(config.temporal_patch_size, config.patch_size, config.patch_size),
            stride=(config.temporal_patch_size, config.patch_size, config.patch_size),
            bias=True,
        )
        self.register_buffer("encoder_patch_pe", torch.zeros(1, p_toks, d))
        self.encoder_latent_query_embed = nn.Parameter(torch.randn(k_f, d) * 0.02)
        self.register_buffer("decoder_latent_pe", torch.zeros(1, k_f, d))
        self.register_buffer("decoder_patch_query_embed", torch.zeros(1, p_toks, d))
        self.decoder_patch_query_token_type_embed = nn.Parameter(torch.zeros(1, 1, d))

        self.encoder_blocks = nn.ModuleList(
            _FoundationViTBlock(d, config.vit_heads, config.lora_rank, config.lora_alpha)
            for _ in range(config.vit_depth)
        )
        self.bottleneck = FoundationVQ(d, config.vq_dim, config.codebook_size)
        self.decoder_blocks = nn.ModuleList(
            _FoundationViTBlock(d, config.vit_heads, config.lora_rank, config.lora_alpha)
            for _ in range(config.vit_depth)
        )
        self.final_norm = nn.LayerNorm(d, eps=1e-6)
        out_dim = config.temporal_patch_size * config.patch_size * config.patch_size * 3
        self.final_linear = nn.Linear(d, out_dim, bias=True)

        if load_pretrained and config.pretrained_checkpoint is not None:
            ckpt_path = Path(config.pretrained_checkpoint)
            if not ckpt_path.is_absolute():
                root = Path(__file__).resolve().parents[1]
                ckpt_path = root / ckpt_path
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Official AdapTok checkpoint not found at {ckpt_path}")
            self.load_official_safetensors(ckpt_path)
            self.configure_trainable_foundation()

    @torch.no_grad()
    def load_official_safetensors(self, path: str | Path) -> None:
        sd = load_safetensors_subset(path)
        p_toks = self.config.patches_per_window
        k_f = self.config.foundation_tokens_per_window

        assert self.patch_proj.bias is not None
        self.patch_proj.weight.copy_(sd["x_embedder.proj.weight"])
        self.patch_proj.bias.copy_(sd["x_embedder.proj.bias"])
        self.encoder_patch_pe.copy_(sd["encoder_patch_pe"][:, :p_toks])
        self.encoder_latent_query_embed.copy_(sd["encoder_latent_query_embed"][:k_f])
        self.decoder_latent_pe.copy_(sd["decoder_latent_pe"][:, :k_f])
        self.decoder_patch_query_embed.copy_(sd["decoder_patch_query_embed"][:, :p_toks])
        self.decoder_patch_query_token_type_embed.copy_(sd["decoder_patch_query_token_type_embed"])

        self.bottleneck.in_linear.weight.copy_(sd["bottleneck.in_linear.weight"])
        self.bottleneck.in_linear.bias.copy_(sd["bottleneck.in_linear.bias"])
        self.bottleneck.embedding.weight.copy_(sd["bottleneck.regularizer.embedding.weight"])
        self.bottleneck.out_linear.weight.copy_(sd["bottleneck.out_linear.weight"])
        self.bottleneck.out_linear.bias.copy_(sd["bottleneck.out_linear.bias"])

        self.final_norm.weight.copy_(sd["final_layer.norm_final.weight"])
        self.final_norm.bias.copy_(sd["final_layer.norm_final.bias"])
        self.final_linear.weight.copy_(sd["final_layer.linear.weight"])
        self.final_linear.bias.copy_(sd["final_layer.linear.bias"])

        for prefix, blocks in (("encoder", self.encoder_blocks), ("decoder", self.decoder_blocks)):
            for i, blk in enumerate(blocks):
                assert isinstance(blk, _FoundationViTBlock)
                p = f"{prefix}.blocks.{i}"
                blk.norm1.weight.copy_(sd[f"{p}.norm1.weight"])
                blk.norm1.bias.copy_(sd[f"{p}.norm1.bias"])
                assert blk.proj.bias is not None
                blk.qkv.weight.copy_(sd[f"{p}.attn.qkv.weight"])
                blk.proj.weight.copy_(sd[f"{p}.attn.proj.weight"])
                blk.proj.bias.copy_(sd[f"{p}.attn.proj.bias"])
                blk.norm2.weight.copy_(sd[f"{p}.norm2.weight"])
                blk.norm2.bias.copy_(sd[f"{p}.norm2.bias"])
                blk.fc1.weight.copy_(sd[f"{p}.mlp.fc1.weight"])
                blk.fc1.bias.copy_(sd[f"{p}.mlp.fc1.bias"])
                blk.fc2.weight.copy_(sd[f"{p}.mlp.fc2.weight"])
                blk.fc2.bias.copy_(sd[f"{p}.mlp.fc2.bias"])
                blk.qkv._invalidate_cache()
                blk.proj._invalidate_cache()

    def configure_trainable_foundation(self) -> None:
        """Freeze base Kinetics-600 VQ & lower ViT weights; keep LoRA + top blocks + projections trainable."""
        self.requires_grad_(False)
        self.encoder_latent_query_embed.requires_grad_(True)
        self.decoder_patch_query_token_type_embed.requires_grad_(True)
        self.bottleneck.in_linear.requires_grad_(True)
        self.bottleneck.out_linear.requires_grad_(True)
        # Keep the 8,192 codebook vectors frozen to preserve Kinetics-600 VQ clusters & AR IDs.
        top_n = self.config.unfreeze_top_vit_blocks
        for blocks in (self.encoder_blocks, self.decoder_blocks):
            for idx, blk in enumerate(blocks):
                assert isinstance(blk, _FoundationViTBlock)
                if blk.qkv.lora_a is not None and blk.qkv.lora_b is not None:
                    blk.qkv.lora_a.requires_grad_(True)
                    blk.qkv.lora_b.requires_grad_(True)
                if blk.proj.lora_a is not None and blk.proj.lora_b is not None:
                    blk.proj.lora_a.requires_grad_(True)
                    blk.proj.lora_b.requires_grad_(True)
                if idx >= len(blocks) - top_n:
                    blk.norm1.requires_grad_(True)
                    blk.norm2.requires_grad_(True)
                    blk.fc1.requires_grad_(True)
                    blk.fc2.requires_grad_(True)

    def embed_full_frame(self, padded_rgb: Tensor) -> Tensor:
        """Full-frame Conv3d(4,8,8) [B, 3, 4, Hp, Wp] -> [B, D, H8, W8] (exact tile x_embedder match)."""
        return self.patch_proj(padded_rgb).squeeze(2)

    def encode_windows(
        self, win_patches: Tensor, diagnostics: bool = False,
    ) -> tuple[Tensor, StageQuantized]:
        """win_patches: [BM, 256, D] -> (pre_vq: [BM, K_f, D], quantized: StageQuantized)."""
        bm = win_patches.size(0)
        k_f = self.config.foundation_tokens_per_window
        x_tok = win_patches + self.encoder_patch_pe.to(win_patches.dtype)
        q_tok = self.encoder_latent_query_embed.unsqueeze(0).expand(bm, -1, -1).to(win_patches.dtype)
        seq = torch.cat((x_tok, q_tok), dim=1)
        use_ckpt = self.training and self.grad_checkpointing and seq.requires_grad
        for blk in self.encoder_blocks:
            assert isinstance(blk, _FoundationViTBlock)
            if use_ckpt:
                seq = checkpoint(blk.forward_full, seq, use_reentrant=False)
            else:
                seq = blk.forward_full(seq)
        z = seq[:, -k_f:]
        q_out = self.bottleneck.encode(z, diagnostics=diagnostics)
        return z, q_out

    def _decode_bucket(self, z_lat: Tensor) -> Tensor:
        bm, k_len, _ = z_lat.shape
        z = z_lat + self.decoder_latent_pe[:, :k_len].to(z_lat.dtype)
        img_q = (
            self.decoder_patch_query_embed + self.decoder_patch_query_token_type_embed
        ).expand(bm, -1, -1).to(z_lat.dtype)
        use_ckpt = self.training and self.grad_checkpointing and (z.requires_grad or img_q.requires_grad)
        for blk in self.decoder_blocks:
            assert isinstance(blk, _FoundationViTBlock)
            if use_ckpt:
                z, img_q = checkpoint(blk.forward_decoupled, z, img_q, None, use_reentrant=False)
            else:
                z, img_q = blk.forward_decoupled(z, img_q, lat_mask=None)
        return img_q

    def decode_windows(self, z_lat: Tensor, counts: Tensor | None = None) -> Tensor:
        """Decode [BM, K_active, D] into [BM, 256, D] window patch features with dropped-token speedup."""
        bm, k_max, d = z_lat.shape
        p_toks = self.config.patches_per_window
        if counts is None:
            return self._decode_bucket(z_lat)

        clamped = counts.clamp(0, k_max)
        if not self.training:
            # Bucket identical counts -> 100% unmasked FlashAttention + zero wasted FLOPs on dropped tokens!
            out = z_lat.new_zeros((bm, p_toks, d))
            for uniq in clamped.unique():
                k = int(uniq.item())
                idx = torch.nonzero(clamped == uniq, as_tuple=True)[0]
                if k <= 0:
                    continue
                out[idx] = self._decode_bucket(z_lat.index_select(0, idx)[:, :k])
            return out

        k_active = int(clamped.max().item())
        if k_active <= 0:
            return z_lat.new_zeros((bm, p_toks, d))
        if int(clamped.min().item()) == k_active:
            return self._decode_bucket(z_lat[:, :k_active])

        z = z_lat[:, :k_active] + self.decoder_latent_pe[:, :k_active].to(z_lat.dtype)
        img_q = (
            self.decoder_patch_query_embed + self.decoder_patch_query_token_type_embed
        ).expand(bm, -1, -1).to(z_lat.dtype)
        lat_mask = (torch.arange(k_active, device=z_lat.device)[None, :] < clamped[:, None])[:, None, None, :]
        use_ckpt = self.training and self.grad_checkpointing and (z.requires_grad or img_q.requires_grad)
        for blk in self.decoder_blocks:
            assert isinstance(blk, _FoundationViTBlock)
            if use_ckpt:
                z, img_q = checkpoint(blk.forward_decoupled, z, img_q, lat_mask, use_reentrant=False)
            else:
                z, img_q = blk.forward_decoupled(z, img_q, lat_mask=lat_mask)
        return img_q

    def unpatchify_windows(self, win_decoded: Tensor, batch: int, gh: int, gw: int) -> Tensor:
        """Official final_layer + unpatchify from [B*gh*gw, 256, D] -> full-frame [B, 3, 4, Hp, Wp]."""
        w = self.config.f8_window_size
        pt = self.config.temporal_patch_size
        ps = self.config.patch_size
        raw = self.final_linear(self.final_norm(win_decoded))  # [BM, w*w, pt*ps*ps*3]
        tiles = raw.reshape(batch, gh, gw, w, w, pt, ps, ps, 3)
        # Reassemble directly into contiguous full-frame [B, 3, 4, gh*w*ps, gw*w*ps]
        return tiles.permute(0, 8, 5, 1, 3, 6, 2, 4, 7).reshape(batch, 3, pt, gh * w * ps, gw * w * ps)


__all__ = ["FoundationVQ", "LoRALinear", "OfficialFoundationBackbone", "load_safetensors_subset"]
