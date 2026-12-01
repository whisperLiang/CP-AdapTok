"""SF-AdapTok v5: Pretrained AdapTok Foundation + Seamless Full-Frame Fusion + Stage-B Spatiotemporal Detail."""

from collections.abc import Iterable, Iterator, Sequence
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .pyramid_backbone import CausalConvNeXt, _dtype
from .sf_bottleneck import FullFrameContextStem, SeamlessDetailDecoder, StageBCausalDetailCodec
from .sf_config import SFAdapTokConfig
from .sf_foundation import OfficialFoundationBackbone
from .stem import BLOCK_FRAMES
from .win_backbone import BaseAnchorMotionFusion, BaseAnchorTemporalPrior
from .win_bottleneck import (
    WindowMarginScorer,
    allocate_window_slices,
    partition_windows_2d,
    unpartition_windows_2d,
)
from .win_model import (
    DecodedWinBlock,
    EncodedWinBlock,
    TierSpec,
    WinOutput,
    WinPacket,
    WinStateCache,
    _interleave_slices,
    _pack_adaptive_codes,
    _uninterleave_codes,
    _unpack_adaptive_codes,
)
from .win_quantization import CodeDiagnostics


class SFSupervision(NamedTuple):
    mixed: Tensor
    full: Tensor
    mixed_mean_ratio: float
    quantization_loss: Tensor
    diagnostics: tuple[CodeDiagnostics, ...]


class _BaseAnchorLatentProjector(nn.Module):
    """Fast O(1) projector from K_base=16 Stage-A tokens [BM, K_base, D] to F8 [B, C8, H8, W8] reference."""

    def __init__(self, k_base: int, vit_dim: int, width_f8: int, w8: int):
        super().__init__()
        self.k_base = k_base
        self.w8 = w8
        self.width_f8 = width_f8
        hidden = 64
        self.tok_reduce = nn.Linear(vit_dim, hidden)
        self.spatial_map = nn.Linear(k_base * hidden, w8 * w8 * width_f8 // 4)
        self.expand = nn.Conv2d(width_f8 // 4, width_f8, 3, padding=1)
        self.refine = CausalConvNeXt(width_f8)

    def forward(self, base_vals_a: Tensor, batch: int, gh: int, gw: int) -> Tensor:
        bm = base_vals_a.size(0)
        w8 = self.w8
        c_mid = self.width_f8 // 4
        h = F.silu(self.tok_reduce(base_vals_a[:, : self.k_base])).reshape(bm, -1)
        grid = self.spatial_map(h).reshape(bm, c_mid, w8, w8)
        win_f8 = self.expand(grid)
        full_f8 = unpartition_windows_2d(win_f8, batch, gh * w8, gw * w8, w8)
        return self.refine(full_f8.unsqueeze(2)).squeeze(2)


class SFAdapTok(nn.Module):
    """Seamless Foundation + Spatiotemporal Detail 1080p video tokenizer (arch: v5_sf_adaptok)."""

    def __init__(self, config: SFAdapTokConfig | None = None, *, load_pretrained: bool = True):
        super().__init__()
        self.config = config or SFAdapTokConfig()
        c = self.config
        self.codebook_size = c.codebook_size

        self.foundation = OfficialFoundationBackbone(c, load_pretrained=load_pretrained)
        self.stem = FullFrameContextStem(c)
        self.temporal_prior = BaseAnchorTemporalPrior(c.width_f8)
        self.anchor_proj = _BaseAnchorLatentProjector(
            c.base_tokens_per_window, c.vit_dim, c.width_f8, c.f8_window_size,
        )
        self.motion_fusion = BaseAnchorMotionFusion(c.width_f8)
        self.stage_b = StageBCausalDetailCodec(c)
        self.decoder = SeamlessDetailDecoder(c)

        self.scorer_proj_a = nn.Linear(c.vit_dim, c.stage_b_dim, bias=False)
        self.scorer = WindowMarginScorer(
            c.stage_b_dim, c.vq_dim, c.slice_tokens, c.max_slices_per_window,
        )

    @staticmethod
    def _check_video(x: Tensor) -> None:
        if x.ndim != 5 or x.size(1) != 3 or min(x.shape) < 1 or not x.is_floating_point():
            raise ValueError("expected nonempty floating point RGB video in BCTHW layout")

    def token_counts(self, output_size: tuple[int, int]) -> tuple[int, ...]:
        return self.config.token_counts(output_size)

    def _work_dtype(self, x: Tensor) -> torch.dtype:
        return _dtype(x, self.stem.down4.project.weight)

    def _resolve_prefix_plan(
        self, size: tuple[int, int], tier: int | None, prefix_tokens: int | None,
    ) -> tuple[int, int]:
        c = self.config
        windows = c.num_windows(size)
        min_toks = windows * c.base_tokens_per_window
        max_toks = windows * c.max_tokens_per_window
        if prefix_tokens is not None:
            if tier is not None:
                raise ValueError("choose either a tier or a token prefix")
            if type(prefix_tokens) is not int or not min_toks <= prefix_tokens <= max_toks:
                raise ValueError(f"prefix_tokens must be an int in [{min_toks}, {max_toks}]")
            unit = windows * c.slice_tokens
            ceil_slices = -(-prefix_tokens // unit)
            return prefix_tokens, ceil_slices * c.slice_tokens
        chosen = c.max_tier if tier is None else c.require_tier(tier)
        win_toks = c.tier_tokens_per_window[chosen]
        return windows * win_toks, win_toks

    def _locked_next_ref(
        self,
        vals_a_base: Tensor,
        batch: int,
        gh: int,
        gw: int,
        prior_f8: Tensor | None,
        prev_base_ref: Tensor | None,
    ) -> Tensor:
        cur_f8 = self.anchor_proj(vals_a_base, batch, gh, gw)
        combined = cur_f8 if prior_f8 is None else cur_f8 + 0.25 * prior_f8.to(cur_f8.dtype)
        return self.motion_fusion(combined, prev_base_ref)

    def _encode_windows(
        self,
        x: Tensor,
        state: WinStateCache,
        win_tokens_needed: int,
        alpha: float,
        diagnostics: bool,
        *,
        need_scorer_inputs: bool = False,
    ) -> tuple[
        Tensor,
        Tensor | None,
        Tensor,
        Tensor | None,
        WinStateCache,
        Tensor,
        tuple[CodeDiagnostics, ...],
        tuple[Tensor, Tensor] | None,
        Tensor | None,
    ]:
        if x.size(2) > BLOCK_FRAMES:
            raise ValueError("encode_block accepts at most four frames")
        c = self.config
        b = x.size(0)
        size = (x.size(-2), x.size(-1))
        gh, gw = c.window_grid(size)
        h8, w8_full = gh * c.f8_window_size, gw * c.f8_window_size
        work_dtype = self._work_dtype(x)

        prior_f8 = self.temporal_prior(state.base_ref, (h8, w8_full), work_dtype)
        need_detail = win_tokens_needed > c.foundation_tokens_per_window
        f8_adapted, padded_rgb = self.stem(x, self.foundation, prior_f8)

        win_patches = partition_windows_2d(f8_adapted, c.f8_window_size).flatten(2).transpose(1, 2)
        pre_a, q_a = self.foundation.encode_windows(win_patches, diagnostics=diagnostics)
        k_base = c.base_tokens_per_window
        next_ref = self._locked_next_ref(q_a.values[:, :k_base], b, gh, gw, prior_f8, state.base_ref)

        stats_list: list[CodeDiagnostics] = []
        if q_a.diagnostics is not None:
            stats_list.append(q_a.diagnostics)

        win_dec_a_full: Tensor | None = None
        vals_b: Tensor | None = None
        if need_detail:
            win_dec_a_full = self.foundation.decode_windows(q_a.values)
            rgb_base_a = self.foundation.unpatchify_windows(win_dec_a_full, b, gh, gw).clamp(0.0, 1.0)
            pixel_residual = padded_rgb - rgb_base_a.detach()
            f8_res = self.stem.extract_pixel_residual_f8(pixel_residual)
            k_b = win_tokens_needed - c.foundation_tokens_per_window
            pre_b, q_b, stats_b = self.stage_b.encode(
                f8_res, k_b, alpha=alpha, diagnostics=diagnostics,
            )
            vals_b = q_b.values
            win_codes = torch.cat((q_a.codes, q_b.codes), dim=1)
            q_loss = q_a.loss + q_b.loss
            stats_list.extend(stats_b)
        else:
            pre_b = None
            win_codes = q_a.codes[:, :win_tokens_needed]
            q_loss = q_a.loss

        scorer_pair: tuple[Tensor, Tensor] | None = None
        if need_scorer_inputs:
            proj_pre_a = self.scorer_proj_a(pre_a.detach())
            emb_a = self.foundation.bottleneck.normalized_codebook()
            vq_a = F.embedding(q_a.codes.long(), emb_a).to(proj_pre_a.dtype)
            if pre_b is not None and vals_b is not None:
                pre_all = torch.cat((proj_pre_a, pre_b.detach()), dim=1)
                vq_b = self.stage_b.val_to_scorer(vals_b.detach().to(self.stage_b.val_to_scorer.weight.dtype))
                vq_all = torch.cat((vq_a, vq_b.to(proj_pre_a.dtype)), dim=1)
            else:
                pre_all = proj_pre_a[:, :win_tokens_needed]
                vq_all = vq_a[:, :win_tokens_needed]
            scorer_pair = (pre_all, vq_all)

        return (
            q_a.values,
            vals_b,
            win_codes,
            prior_f8,
            WinStateCache(next_ref),
            q_loss,
            tuple(stats_list),
            scorer_pair,
            win_dec_a_full,
        )

    def _reconstruct_from_values(
        self,
        vals_a: Tensor,
        vals_b: Tensor | None,
        counts: Tensor,
        prior_f8: Tensor | None,
        output_size: tuple[int, int],
        frames: int,
        batch: int,
        *,
        cached_full_dec_a: Tensor | None = None,
    ) -> Tensor:
        c = self.config
        gh, gw = c.window_grid(output_size)
        k_f = c.foundation_tokens_per_window
        counts_a = counts.clamp(0, k_f)
        if cached_full_dec_a is not None and int(counts_a.min().item()) == k_f:
            win_dec_a = cached_full_dec_a
        else:
            win_dec_a = self.foundation.decode_windows(vals_a, counts_a)

        rgb_base = self.foundation.unpatchify_windows(win_dec_a, batch, gh, gw)
        counts_b = (counts - k_f).clamp_min(0)
        if vals_b is not None and int(counts_b.max().item()) > 0:
            delta_f8_win = self.stage_b.decode(vals_b, counts_b, win_dec_a.dtype)
        else:
            delta_f8_win = None
        return self.decoder(rgb_base, win_dec_a, delta_f8_win, counts, prior_f8, output_size, frames)

    def encode_block(
        self,
        x: Tensor,
        tier: int | None = None,
        cache: WinStateCache | None = None,
        *,
        prefix_tokens: int | None = None,
        step: int | None = None,
        diagnostics: bool = False,
    ) -> EncodedWinBlock:
        self._check_video(x)
        c = self.config
        state = cache or WinStateCache()
        size = (x.size(-2), x.size(-1))
        windows = c.num_windows(size)
        kept, win_needed = self._resolve_prefix_plan(size, tier, prefix_tokens)
        alpha = c.alpha(step) if self.training and step is not None else 1.0
        _, _, win_codes, _, next_cache, q_loss, stats, _, _ = self._encode_windows(
            x, state, win_needed, alpha=alpha, diagnostics=diagnostics,
        )
        codes = _interleave_slices(win_codes, x.size(0), windows, c.slice_tokens)[:, :kept]
        return EncodedWinBlock(WinPacket(codes, size, x.size(2)), next_cache, q_loss, stats)

    def encode_adaptive(
        self,
        x: Tensor,
        total_tokens: int,
        cache: WinStateCache | None = None,
        *,
        diagnostics: bool = False,
    ) -> EncodedWinBlock:
        """Content-adaptive GPU window allocation across all 135 tiles (< 0.05 ms overhead)."""
        self._check_video(x)
        c = self.config
        state = cache or WinStateCache()
        size = (x.size(-2), x.size(-1))
        b = x.size(0)
        windows = c.num_windows(size)
        _, _, win_codes, _, next_cache, q_loss, stats, scorer_pair, _ = self._encode_windows(
            x, state, c.max_tokens_per_window, alpha=1.0, diagnostics=diagnostics, need_scorer_inputs=True,
        )
        assert scorer_pair is not None
        pre_all, vq_all = scorer_pair
        err = pre_all.float().norm(dim=-1, keepdim=True).to(pre_all.dtype)
        gains = self.scorer(pre_all, vq_all, err).reshape(b, windows, -1)
        tier_slices = tuple(t // c.slice_tokens for t in c.tier_tokens_per_window)
        slices = allocate_window_slices(
            gains,
            total_tokens,
            num_windows=windows,
            slice_tokens=c.slice_tokens,
            max_slices=c.max_slices_per_window,
            tier_slices=tier_slices,
        )
        packed = _pack_adaptive_codes(win_codes.reshape(b, windows, -1), slices, c.slice_tokens)
        return EncodedWinBlock(
            WinPacket(packed, size, x.size(2), window_slices=slices),
            next_cache,
            q_loss,
            stats,
            marginal_gains=gains,
        )

    def truncate_encoded(
        self, encoded: EncodedWinBlock, *, tier: int | None = None, prefix_tokens: int | None = None,
    ) -> EncodedWinBlock:
        pkt = encoded.packet
        if pkt.window_slices is not None:
            raise ValueError("truncate_encoded applies to uniform interleaved prefix packets")
        kept, _ = self._resolve_prefix_plan(pkt.output_size, tier, prefix_tokens)
        if kept > pkt.num_tokens:
            raise ValueError("cannot expand a truncated packet beyond its encoded length")
        new_pkt = WinPacket(pkt.codes[:, :kept], pkt.output_size, pkt.frames)
        return EncodedWinBlock(new_pkt, encoded.cache, encoded.quantization_loss, encoded.diagnostics)

    def pack_ar_tokens(self, encoded: EncodedWinBlock, sep_token_id: int | None = None) -> Tensor:
        sep = self.codebook_size if sep_token_id is None else sep_token_id
        c = self.config
        pkt = encoded.packet
        b = pkt.codes.size(0)
        windows = c.num_windows(pkt.output_size)
        if pkt.window_slices is None:
            win_codes, counts = _uninterleave_codes(pkt.codes, windows, c.slice_tokens)
            win_codes_bm = win_codes.reshape(b, windows, -1)
            counts_bm = counts.reshape(b, windows)
        else:
            win_codes, counts = _unpack_adaptive_codes(
                pkt.codes, pkt.window_slices, c.slice_tokens,
            )
            win_codes_bm = win_codes.reshape(b, windows, -1)
            counts_bm = counts.reshape(b, windows)

        rows: list[Tensor] = []
        for bi in range(b):
            pieces: list[Tensor] = []
            sep_t = pkt.codes.new_full((1,), sep)
            for m in range(windows):
                km = int(counts_bm[bi, m].item())
                pieces.append(win_codes_bm[bi, m, :km])
                pieces.append(sep_t)
            rows.append(torch.cat(pieces, dim=0))
        max_len = max(r.numel() for r in rows)
        out = pkt.codes.new_full((b, max_len), sep)
        for bi, r in enumerate(rows):
            out[bi, : r.numel()] = r
        return out

    def unpack_ar_tokens(
        self,
        ar_tokens: Tensor,
        output_size: tuple[int, int],
        frames: int = BLOCK_FRAMES,
        sep_token_id: int | None = None,
    ) -> WinPacket:
        sep = self.codebook_size if sep_token_id is None else sep_token_id
        c = self.config
        b = ar_tokens.size(0)
        windows = c.num_windows(output_size)
        slices = torch.zeros((b, windows), dtype=torch.int64, device=ar_tokens.device)
        win_codes = ar_tokens.new_zeros((b, windows, c.max_tokens_per_window))
        for bi in range(b):
            row = ar_tokens[bi]
            sep_pos = torch.nonzero(row == sep, as_tuple=True)[0]
            if sep_pos.numel() < windows:
                raise ValueError(f"expected at least {windows} <SEP> tokens, got {sep_pos.numel()}")
            start = 0
            for m in range(windows):
                end = int(sep_pos[m].item())
                seg = row[start:end]
                km = seg.numel()
                if km < c.base_tokens_per_window or km > c.max_tokens_per_window or km % c.slice_tokens:
                    raise ValueError(f"invalid window token length {km} in AR sequence")
                win_codes[bi, m, :km] = seg
                slices[bi, m] = km // c.slice_tokens
                start = end + 1
        packed = _pack_adaptive_codes(win_codes, slices, c.slice_tokens)
        return WinPacket(packed, output_size, frames, window_slices=slices)

    def decode_block(
        self, encoded: EncodedWinBlock | WinPacket, cache: WinStateCache | None = None,
    ) -> DecodedWinBlock:
        c = self.config
        pkt = encoded.packet if isinstance(encoded, EncodedWinBlock) else encoded
        state = cache or WinStateCache()
        b = pkt.codes.size(0)
        windows = c.num_windows(pkt.output_size)
        min_toks = windows * c.base_tokens_per_window
        max_toks = windows * c.max_tokens_per_window
        if not min_toks <= pkt.num_tokens <= max_toks:
            raise ValueError(f"packet token count must be in [{min_toks}, {max_toks}]")

        if pkt.window_slices is None:
            win_codes, counts = _uninterleave_codes(pkt.codes, windows, c.slice_tokens)
        else:
            win_codes, counts = _unpack_adaptive_codes(
                pkt.codes, pkt.window_slices, c.slice_tokens,
            )

        work_dtype = self.stem.down4.project.weight.dtype
        if pkt.codes.is_cuda and torch.is_autocast_enabled():
            work_dtype = torch.get_autocast_dtype("cuda")

        gh, gw = c.window_grid(pkt.output_size)
        h8, w8_full = gh * c.f8_window_size, gw * c.f8_window_size
        prior_f8 = self.temporal_prior(state.base_ref, (h8, w8_full), work_dtype)

        k_f = c.foundation_tokens_per_window
        k_a_pad = min(win_codes.size(1), k_f)
        vals_a = self.foundation.bottleneck.dequantize(win_codes[:, :k_a_pad]).to(work_dtype)
        next_ref = self._locked_next_ref(
            vals_a[:, : c.base_tokens_per_window], b, gh, gw, prior_f8, state.base_ref,
        )

        if win_codes.size(1) > k_f and int((counts - k_f).max().item()) > 0:
            vals_b: Tensor | None = self.stage_b.dequantize_codes(win_codes[:, k_f:]).to(work_dtype)
        else:
            vals_b = None

        rec = self._reconstruct_from_values(
            vals_a, vals_b, counts, prior_f8, pkt.output_size, pkt.frames, b,
        )
        return DecodedWinBlock(rec, WinStateCache(next_ref))

    def set_grad_checkpointing(self, enabled: bool) -> None:
        self.foundation.grad_checkpointing = enabled
        self.decoder.grad_checkpointing = enabled

    def progressive_blocks(
        self,
        video: Tensor,
        *,
        step: int,
        mixed_slices: Sequence[Tensor],
        diagnostics: bool = False,
    ) -> Iterator[SFSupervision]:
        """Single-encode multi-rate supervision across Mixed (low/mid/heterogeneous) and Full tiers."""
        self._check_video(video)
        c = self.config
        size = (video.size(-2), video.size(-1))
        b = video.size(0)
        alpha = c.alpha(step)
        state = WinStateCache()

        for chunk, mix_s in zip(video.split(BLOCK_FRAMES, dim=2), mixed_slices, strict=True):
            vals_a, vals_b, _, prior_f8, next_state, q_loss, stats, _, full_dec_a = self._encode_windows(
                chunk, state, c.max_tokens_per_window, alpha=alpha, diagnostics=diagnostics,
            )
            bm = vals_a.size(0)
            mix_cnt = (mix_s.to(device=video.device, dtype=torch.int64) * c.slice_tokens).clamp(
                c.base_tokens_per_window, c.max_tokens_per_window,
            )
            full_cnt = torch.full((bm,), c.max_tokens_per_window, dtype=torch.int64, device=video.device)

            mix_rec = self._reconstruct_from_values(
                vals_a, vals_b, mix_cnt, prior_f8, size, chunk.size(2), b,
            )
            full_rec = self._reconstruct_from_values(
                vals_a, vals_b, full_cnt, prior_f8, size, chunk.size(2), b, cached_full_dec_a=full_dec_a,
            )
            mean_ratio = float(mix_cnt.float().mean().item()) / float(c.max_tokens_per_window)
            yield SFSupervision(mix_rec, full_rec, mean_ratio, q_loss, stats)
            state = WinStateCache(next_state.base_ref.detach() if next_state.base_ref is not None else None)

    def forward_stream(
        self,
        chunks: Iterable[Tensor],
        tiers: TierSpec = None,
        *,
        prefix_tokens: int | Sequence[int | None] | None = None,
        step: int | None = None,
        diagnostics: bool = False,
    ) -> Iterator[tuple[EncodedWinBlock, DecodedWinBlock]]:
        tier_list = None if tiers is None or isinstance(tiers, int) else list(tiers)
        pref_list = None if prefix_tokens is None or isinstance(prefix_tokens, int) else list(prefix_tokens)
        enc_cache = WinStateCache()
        dec_cache = WinStateCache()
        for idx, chunk in enumerate(chunks):
            t_i: int | None = tiers if isinstance(tiers, int) or tiers is None else tier_list[idx]  # type: ignore[index]
            p_i: int | None = (
                prefix_tokens if isinstance(prefix_tokens, int) or prefix_tokens is None else pref_list[idx]  # type: ignore[index]
            )
            enc = self.encode_block(chunk, t_i, enc_cache, prefix_tokens=p_i, step=step, diagnostics=diagnostics)
            dec = self.decode_block(enc, dec_cache)
            enc_cache = enc.cache
            dec_cache = dec.cache
            yield enc, dec

    def forward(
        self,
        x: Tensor,
        tiers: TierSpec = None,
        *,
        prefix_tokens: int | Sequence[int | None] | None = None,
        step: int | None = None,
        diagnostics: bool = False,
    ) -> WinOutput:
        self._check_video(x)
        encoded_blocks: list[EncodedWinBlock] = []
        reconstructions: list[Tensor] = []
        for enc, dec in self.forward_stream(
            x.split(BLOCK_FRAMES, dim=2),
            tiers,
            prefix_tokens=prefix_tokens,
            step=step,
            diagnostics=diagnostics,
        ):
            encoded_blocks.append(enc)
            reconstructions.append(dec.reconstruction)
        return WinOutput(torch.cat(reconstructions, dim=2), tuple(encoded_blocks))


__all__ = ["SFAdapTok", "SFSupervision"]
