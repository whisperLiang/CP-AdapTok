"""Full-frame stem, orthogonal F8(T=2) PolarBSQ-8192 detail codec, and seam-aware F16/F8/F4/F2 decoder for SF-AdapTok v5."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .attention import WindowBlock
from .pyramid_backbone import CausalConvNeXt, ChannelToSpace, SpaceToChannel, _dtype, inverse_haar2d
from .sf_config import SFAdapTokConfig, sf_padded_pixel_size
from .sf_foundation import OfficialFoundationBackbone
from .stem import BLOCK_FRAMES, haar2d
from .win_bottleneck import partition_windows_2d, unpartition_windows_2d
from .win_quantization import CodeDiagnostics, GainShapePolarBSQ, StageQuantized


class _SpatialBudgetAdaLN(nn.Module):
    """Continuous spatial token-budget modulation eliminating gain jumps across 128x128 tile borders."""

    freqs: Tensor

    def __init__(self, dim: int):
        super().__init__()
        half = 16
        self.register_buffer("freqs", 2.0 ** torch.arange(half, dtype=torch.float32) * math.pi, persistent=False)
        out_proj = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(out_proj.weight)
        nn.init.zeros_(out_proj.bias)
        self.mlp = nn.Sequential(nn.Linear(2 * half, dim), nn.SiLU(), out_proj)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)

    def forward(self, x_bhwc: Tensor, rho_bhw1: Tensor) -> Tensor:
        angles = rho_bhw1.float() * self.freqs
        emb = torch.cat((angles.sin(), angles.cos()), dim=-1).to(x_bhwc.dtype)
        scale, shift = self.mlp(emb).chunk(2, dim=-1)
        return self.norm(x_bhwc) * (1.0 + scale) + shift


class FullFrameContextStem(nn.Module):
    """Pads 1080p cleanly, adapts full-frame F8 context across tile seams, and encodes exact Stage-A pixel residual."""

    def __init__(self, config: SFAdapTokConfig):
        super().__init__()
        self.config = config
        c8, c4 = config.width_f8, config.width_f4
        w8 = config.f8_window_size

        self.ctx_norm = nn.LayerNorm(config.vit_dim)
        self.ctx_in = nn.Linear(config.vit_dim, c8)
        self.prior_in = nn.Linear(c8, c8)
        self.ctx_blocks = nn.ModuleList(
            WindowBlock(c8, config.seamless_heads, w8, shift=bool(i % 2))
            for i in range(config.pre_context_depth)
        )
        self.ctx_conv = CausalConvNeXt(c8)
        self.ctx_out = nn.Linear(c8, config.vit_dim)
        nn.init.zeros_(self.ctx_out.weight)
        nn.init.zeros_(self.ctx_out.bias)

        # High-frequency Haar-ConvNeXt encoder operating directly on Stage-A pixel residual (X - rgb_base_A)
        self.enc2 = CausalConvNeXt(12)
        self.down4 = SpaceToChannel(12, c4, time=1)
        self.enc4 = CausalConvNeXt(c4)
        self.down8 = SpaceToChannel(c4, c8, time=2)
        self.enc8 = CausalConvNeXt(c8)

    def pad_video(self, x: Tensor) -> Tensor:
        t, h, w = x.shape[-3:]
        hp, wp = sf_padded_pixel_size((h, w), self.config.tile_pixels)
        if (t, h, w) == (BLOCK_FRAMES, hp, wp):
            return x
        return F.pad(x, (0, wp - w, 0, hp - h, BLOCK_FRAMES - t, 0), mode="replicate")

    def extract_pixel_residual_f8(self, pixel_residual: Tensor) -> Tensor:
        """Encode exact Stage-A pixel residual [B, 3, 4, Hp, Wp] into [B, width_f8, 2, H8, W8]."""
        bands = torch.cat(haar2d(pixel_residual), dim=1)
        f4 = self.enc4(self.down4(self.enc2(bands)))
        del bands
        f8_res = self.enc8(self.down8(f4)).contiguous()
        del f4
        return f8_res

    def forward(
        self,
        x: Tensor,
        foundation: OfficialFoundationBackbone,
        prior_f8: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        dtype = _dtype(x, self.down4.project.weight)
        padded = self.pad_video(x.to(dtype))
        f8_base = foundation.embed_full_frame(padded)  # [B, vit_dim, H8, W8]

        ctx = self.ctx_in(self.ctx_norm(f8_base.permute(0, 2, 3, 1)))
        if prior_f8 is not None:
            ctx = ctx + self.prior_in(prior_f8.to(ctx.dtype).permute(0, 2, 3, 1))
        for blk in self.ctx_blocks:
            ctx = blk(ctx)
        ctx_3d = self.ctx_conv(ctx.permute(0, 3, 1, 2).unsqueeze(2)).squeeze(2)
        delta_base = self.ctx_out(ctx_3d.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        f8_adapted = f8_base + delta_base
        return f8_adapted, padded


class _PolarF8GridStage(nn.Module):
    """Localized 16x16 F8 residual quantizer using GainShapePolarBSQ matching exact codebook_size."""

    def __init__(self, width: int, w8: int, codebook_size: int):
        super().__init__()
        self.width = width
        self.w8 = w8
        self.seg_len = w8 * w8
        gain_levels = 8
        if codebook_size % gain_levels != 0 or (codebook_size // gain_levels) & ((codebook_size // gain_levels) - 1):
            raise ValueError(f"codebook_size={codebook_size} must be 8 * 2^dir_bits for PolarBSQ")
        dir_bits = int(math.log2(codebook_size // gain_levels))
        self.pre_refine = CausalConvNeXt(width)
        self.quantizer = GainShapePolarBSQ(width, dir_bits=dir_bits, gain_levels=gain_levels)
        self.project = nn.Linear(self.quantizer.dim, width, bias=False)
        nn.init.normal_(self.project.weight, std=0.10)
        self.post_refine = CausalConvNeXt(width)

    def encode(
        self, res_win: Tensor, batch_size: int, alpha: float, diagnostics: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, CodeDiagnostics | None]:
        bm = res_win.size(0)
        windows = bm // batch_size
        refined = self.pre_refine(res_win.unsqueeze(2)).squeeze(2)
        tokens = refined.flatten(2).transpose(1, 2)  # [BM, seg_len, width]
        frame_tokens = tokens.reshape(batch_size, windows * self.seg_len, self.width)
        q_out = self.quantizer(frame_tokens, alpha=alpha, diagnostics=diagnostics)
        values = q_out.values.reshape(bm, self.seg_len, -1)
        codes = q_out.codes.reshape(bm, self.seg_len)
        return tokens, values, codes, q_out.loss, q_out.diagnostics

    def decode(self, values: Tensor, valid_tokens: Tensor | None = None) -> Tensor:
        dtype = _dtype(values, self.project.weight)
        vals = values.to(dtype)
        if valid_tokens is not None:
            vals = vals * valid_tokens.unsqueeze(-1).to(dtype)
        grid = self.project(vals).transpose(1, 2).reshape(vals.size(0), self.width, self.w8, self.w8)
        refined = self.post_refine(grid.unsqueeze(2)).squeeze(2)
        if valid_tokens is not None:
            valid_grid = valid_tokens.reshape(vals.size(0), 1, self.w8, self.w8).to(dtype)
            refined = refined * valid_grid
        return refined


class StageBCausalDetailCodec(nn.Module):
    """Orthogonal F8_mean + F8_diff localized PolarBSQ-8192 detail codec (zero collapse, exact prefix)."""

    def __init__(self, config: SFAdapTokConfig):
        super().__init__()
        self.config = config
        c8 = config.width_f8
        w8 = config.f8_window_size
        self.seg_len = w8 * w8
        self.stage_mean = _PolarF8GridStage(c8, w8, config.codebook_size)
        self.stage_diff = _PolarF8GridStage(c8, w8, config.codebook_size)
        self.q_dim = self.stage_mean.quantizer.dim
        self.val_to_scorer = nn.Linear(self.q_dim, config.vq_dim, bias=False)
        self.feat_to_scorer = nn.Identity() if c8 == config.stage_b_dim else nn.Linear(c8, config.stage_b_dim, bias=False)

    def encode(
        self,
        f8_pixel_res: Tensor,
        k_b_needed: int,
        alpha: float = 1.0,
        diagnostics: bool = False,
    ) -> tuple[Tensor, StageQuantized, tuple[CodeDiagnostics, ...]]:
        """Encode orthogonal F8_mean (first w8*w8 tokens) and F8_diff (next w8*w8 tokens) with early-exit skip."""
        b = f8_pixel_res.size(0)
        w8 = self.config.f8_window_size
        f8_0 = partition_windows_2d(f8_pixel_res[:, :, 0], w8)
        f8_1 = partition_windows_2d(f8_pixel_res[:, :, 1], w8)
        rem_mean = 0.5 * (f8_0 + f8_1)
        rem_diff = 0.5 * (f8_1 - f8_0)

        tok_m, val_m, code_m, loss_m, stat_m = self.stage_mean.encode(rem_mean, b, alpha, diagnostics)
        stats: list[CodeDiagnostics] = [stat_m] if stat_m is not None else []
        if k_b_needed <= self.seg_len:
            return (
                self.feat_to_scorer(tok_m[:, :k_b_needed]),
                StageQuantized(val_m[:, :k_b_needed], code_m[:, :k_b_needed], loss_m, stat_m),
                tuple(stats),
            )

        tok_d, val_d, code_d, loss_d, stat_d = self.stage_diff.encode(rem_diff, b, alpha, diagnostics)
        if stat_d is not None:
            stats.append(stat_d)
        toks = torch.cat((tok_m, tok_d), dim=1)[:, :k_b_needed]
        vals = torch.cat((val_m, val_d), dim=1)[:, :k_b_needed]
        codes = torch.cat((code_m, code_d), dim=1)[:, :k_b_needed]
        return (
            self.feat_to_scorer(toks),
            StageQuantized(vals, codes, 0.5 * (loss_m + loss_d), stat_d),
            tuple(stats),
        )

    def dequantize_codes(self, codes_b: Tensor) -> Tensor:
        """Dequantize Stage-B int32 codes [BM, K_b] into [BM, K_b, q_dim]."""
        k_b = codes_b.size(1)
        k_m = min(k_b, self.seg_len)
        val_m = self.stage_mean.quantizer.dequantize(codes_b[:, :k_m])
        if k_b <= self.seg_len:
            return val_m
        val_d = self.stage_diff.quantizer.dequantize(codes_b[:, self.seg_len :])
        return torch.cat((val_m, val_d), dim=1)

    def decode(self, values_b: Tensor, counts_b: Tensor, work_dtype: torch.dtype) -> Tensor:
        """Decode kept Stage-B tokens into [BM, width_f8, 2, w8, w8] (exact zero when counts_b == 0)."""
        bm, k_max, _ = values_b.shape
        w8 = self.config.f8_window_size
        c8 = self.config.width_f8
        clamped = counts_b.clamp(0, k_max)
        if int(clamped.max().item()) <= 0:
            return values_b.new_zeros((bm, c8, 2, w8, w8), dtype=work_dtype)

        k_m = min(k_max, self.seg_len)
        if k_m < self.seg_len:
            pad_m = values_b.new_zeros((bm, self.seg_len - k_m, values_b.size(-1)))
            vals_m = torch.cat((values_b[:, :k_m], pad_m), dim=1)
        else:
            vals_m = values_b[:, : self.seg_len]
        valid_m = torch.arange(self.seg_len, device=values_b.device)[None, :] < clamped[:, None]
        d_mean = self.stage_mean.decode(vals_m, valid_m).to(work_dtype)

        if k_max <= self.seg_len or int((clamped - self.seg_len).max().item()) <= 0:
            return torch.stack((d_mean, d_mean), dim=2)

        k_d = k_max - self.seg_len
        if k_d < self.seg_len:
            pad_d = values_b.new_zeros((bm, self.seg_len - k_d, values_b.size(-1)))
            vals_d = torch.cat((values_b[:, self.seg_len :], pad_d), dim=1)
        else:
            vals_d = values_b[:, self.seg_len : 2 * self.seg_len]
        valid_d = torch.arange(self.seg_len, device=values_b.device)[None, :] < (clamped - self.seg_len).clamp_min(0)[:, None]
        d_diff = self.stage_diff.decode(vals_d, valid_d).to(work_dtype)
        return torch.stack((d_mean - d_diff, d_mean + d_diff), dim=2)


class SeamlessDetailDecoder(nn.Module):
    """Wide-receptive-field F16/F8/F4/F2 seam-erasure U-Net + Stage-B detail synthesis over Foundation RGB."""

    def __init__(self, config: SFAdapTokConfig):
        super().__init__()
        self.config = config
        self.grad_checkpointing = False
        c8, c4, c2 = config.width_f8, config.width_f4, config.width_f2
        w8 = config.f8_window_size

        self.norm_a = nn.LayerNorm(config.vit_dim)
        self.proj_a8 = nn.Linear(config.vit_dim, 2 * c8)
        self.stage_b_scale = nn.Parameter(torch.tensor(1.0))
        self.prior_proj = nn.Conv2d(c8, c8, 1)
        self.prior_scale = nn.Parameter(torch.tensor(0.25))

        # Pixel-space multi-scale U-Net encoder on rgb_base down to F16 (>256px receptive field to cancel 128px tile DC steps!)
        self.base_f2_in = nn.Conv2d(12, c2, 3, padding=1)
        self.base_down4 = SpaceToChannel(12, c4, time=1)
        self.base_down8 = SpaceToChannel(c4, c8, time=2)
        self.seam_down16 = SpaceToChannel(c8, c8, time=2)
        self.seam_f16_a = CausalConvNeXt(c8)
        self.seam_f16_b = CausalConvNeXt(c8)
        self.seam_up8 = ChannelToSpace(c8, c8, time=2)
        self.budget_adaln = _SpatialBudgetAdaLN(c8)

        self.fusion8 = nn.ModuleList(
            WindowBlock(c8, config.seamless_heads, w8, shift=bool(i % 2))
            for i in range(config.dec_fusion_depth)
        )
        self.dec8a = CausalConvNeXt(c8)
        self.dec8b = CausalConvNeXt(c8)

        self.up4 = ChannelToSpace(c8, c4, time=2)
        self.dec4a = CausalConvNeXt(c4)
        self.dec4b = CausalConvNeXt(c4)

        self.up2 = ChannelToSpace(c4, c2, time=1)
        self.dec2a = CausalConvNeXt(c2)
        self.dec2b = CausalConvNeXt(c2)
        self.to_haar = nn.Conv2d(c2, 12, 3, padding=1)
        assert self.to_haar.bias is not None
        nn.init.zeros_(self.to_haar.weight)
        nn.init.zeros_(self.to_haar.bias)

        # Dedicated decoupled Stage-B pixel-residual synthesizer (skipped when counts_b == 0 -> 0 ms at <=0.054 bpp!)
        cb4 = max(64, c4 * 3 // 4)
        cb2 = max(32, c2)
        self.b_dec8 = CausalConvNeXt(c8)
        self.b_up4 = ChannelToSpace(c8, cb4, time=2)
        self.b_dec4 = CausalConvNeXt(cb4)
        self.b_up2 = ChannelToSpace(cb4, cb2, time=1)
        self.b_dec2 = CausalConvNeXt(cb2)
        self.b_to_haar = nn.Conv2d(cb2, 12, 3, padding=1)
        assert self.b_to_haar.bias is not None
        nn.init.zeros_(self.b_to_haar.weight)
        nn.init.zeros_(self.b_to_haar.bias)

    def _forward_impl(
        self,
        rgb_base: Tensor,
        win_dec_a: Tensor,
        delta_f8_win: Tensor | None,
        counts: Tensor,
        prior_f8: Tensor | None,
        output_size: tuple[int, int],
        frames: int,
    ) -> Tensor:
        b = rgb_base.size(0)
        w8 = self.config.f8_window_size
        c8 = self.config.width_f8
        gh, gw = self.config.window_grid(output_size)
        h8, w8_full = gh * w8, gw * w8

        base_haar = torch.cat(haar2d(rgb_base.clamp(0.0, 1.0) - 0.5), dim=1)  # [B, 12, 4, H2, W2]
        base_f4 = torch.cat([self.base_down4(p) for p in base_haar.split(2, dim=2)], dim=2)
        base_f8 = self.base_down8(base_f4)

        a_proj = self.proj_a8(self.norm_a(win_dec_a)).reshape(b * gh * gw, w8, w8, 2, c8)
        a_t0 = unpartition_windows_2d(a_proj[:, :, :, 0].permute(0, 3, 1, 2), b, h8, w8_full, w8)
        a_t1 = unpartition_windows_2d(a_proj[:, :, :, 1].permute(0, 3, 1, 2), b, h8, w8_full, w8)
        hat8 = torch.stack((a_t0, a_t1), dim=2) + base_f8
        del a_proj, a_t0, a_t1, base_f8

        # F16 U-Net bridge across 128x128 tile borders to measure & cancel low-frequency tile DC/color steps!
        f16_ctx = self.seam_f16_b(self.seam_f16_a(self.seam_down16(hat8)))
        hat8 = hat8 + self.seam_up8(f16_ctx)
        del f16_ctx

        delta_f8_full: Tensor | None = None
        if delta_f8_win is not None:
            d_t0 = unpartition_windows_2d(delta_f8_win[:, :, 0], b, h8, w8_full, w8)
            d_t1 = unpartition_windows_2d(delta_f8_win[:, :, 1], b, h8, w8_full, w8)
            delta_f8_full = torch.stack((d_t0, d_t1), dim=2) * self.stage_b_scale.to(hat8.dtype)
            hat8 = hat8 + delta_f8_full

        if prior_f8 is not None:
            p_feat = self.prior_proj(prior_f8.to(hat8.dtype)) * self.prior_scale.to(hat8.dtype)
            hat8 = hat8 + p_feat.unsqueeze(2)

        rho_tiles = (counts.float() / float(self.config.max_tokens_per_window)).reshape(b, 1, gh, gw)
        rho_full = F.interpolate(rho_tiles, size=(h8, w8_full), mode="bilinear", align_corners=False)
        rho_bt = rho_full.unsqueeze(1).expand(b, 2, 1, h8, w8_full).reshape(b * 2, h8, w8_full, 1)

        flat8 = hat8.permute(0, 2, 3, 4, 1).reshape(b * 2, h8, w8_full, c8)
        flat8 = self.budget_adaln(flat8, rho_bt)
        for blk in self.fusion8:
            flat8 = blk(flat8)
        y8 = flat8.reshape(b, 2, h8, w8_full, c8).permute(0, 4, 1, 2, 3).contiguous()
        del flat8
        if delta_f8_full is not None:
            y8 = y8 + delta_f8_full
        y8 = self.dec8b(self.dec8a(y8))

        y4 = self.dec4b(self.dec4a(self.up4(y8) + base_f4))
        del y8, base_f4

        delta_pairs: list[Tensor] = []
        for y4_pair, bh_pair in zip(y4.split(2, dim=2), base_haar.split(2, dim=2), strict=True):
            y2_up = self.up2(y4_pair)
            h2, w2 = y2_up.size(-2), y2_up.size(-1)
            bh_2d = (
                bh_pair.permute(0, 2, 1, 3, 4)
                .reshape(b * 2, 12, h2, w2)
                .contiguous(memory_format=torch.channels_last)
            )
            bh_feat = self.base_f2_in(bh_2d).reshape(b, 2, -1, h2, w2).permute(0, 2, 1, 3, 4)
            y2_pair = self.dec2b(self.dec2a(y2_up + bh_feat))
            del y2_up, bh_2d, bh_feat
            y2_2d = (
                y2_pair.permute(0, 2, 1, 3, 4)
                .reshape(b * 2, -1, h2, w2)
                .contiguous(memory_format=torch.channels_last)
            )
            del y2_pair
            bands = self.to_haar(y2_2d).reshape(b, 2, 12, h2, w2).permute(0, 2, 1, 3, 4)
            del y2_2d
            delta_pairs.append(inverse_haar2d(bands))
            del bands
        del y4, base_haar

        delta_rgb = torch.cat(delta_pairs, dim=2)
        video = rgb_base + delta_rgb.to(rgb_base.dtype)
        del delta_rgb, delta_pairs

        # Decoupled Stage-B high-frequency spatiotemporal residual synthesis (active only when Stage B present!)
        if delta_f8_full is not None:
            yb4 = self.b_dec4(self.b_up4(self.b_dec8(delta_f8_full)))
            del delta_f8_full
            b_pairs: list[Tensor] = []
            for yb4_pair in yb4.split(2, dim=2):
                yb2_pair = self.b_dec2(self.b_up2(yb4_pair))
                h2, w2 = yb2_pair.size(-2), yb2_pair.size(-1)
                yb2_2d = (
                    yb2_pair.permute(0, 2, 1, 3, 4)
                    .reshape(b * 2, -1, h2, w2)
                    .contiguous(memory_format=torch.channels_last)
                )
                del yb2_pair
                b_bands = self.b_to_haar(yb2_2d).reshape(b, 2, 12, h2, w2).permute(0, 2, 1, 3, 4)
                del yb2_2d
                b_pairs.append(inverse_haar2d(b_bands))
                del b_bands
            del yb4
            # Mask Stage-B pixel residual cleanly to windows where counts > foundation_tokens_per_window
            has_b = (counts > self.config.foundation_tokens_per_window).float().reshape(b, 1, 1, gh, gw)
            has_b_px = F.interpolate(
                has_b.squeeze(2), size=(rgb_base.size(-2), rgb_base.size(-1)), mode="nearest",
            ).unsqueeze(2).to(video.dtype)
            video = video + torch.cat(b_pairs, dim=2).to(video.dtype) * has_b_px
            del b_pairs, has_b_px

        h, w = output_size
        return video[:, :, -frames:, :h, :w]

    def forward(
        self,
        rgb_base: Tensor,
        win_dec_a: Tensor,
        delta_f8_win: Tensor | None,
        counts: Tensor,
        prior_f8: Tensor | None,
        output_size: tuple[int, int],
        frames: int,
    ) -> Tensor:
        if self.training and self.grad_checkpointing and win_dec_a.requires_grad:
            return checkpoint(
                self._forward_impl,
                rgb_base,
                win_dec_a,
                delta_f8_win,
                counts,
                prior_f8,
                output_size,
                frames,
                use_reentrant=False,
            )
        return self._forward_impl(
            rgb_base, win_dec_a, delta_f8_win, counts, prior_f8, output_size, frames,
        )


__all__ = ["FullFrameContextStem", "SeamlessDetailDecoder", "StageBCausalDetailCodec"]
