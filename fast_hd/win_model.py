"""Win-AdapTok: seamless wavelet stem + closed-loop window 1D prefixes + Base-Anchor zero-drift state."""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .pyramid_backbone import _dtype
from .stem import BLOCK_FRAMES
from .win_backbone import (
    BaseAnchorMotionFusion,
    BaseAnchorTemporalPrior,
    SeamlessWaveletDecoder,
    SeamlessWaveletStem,
)
from .win_bottleneck import WindowedResidualCodec, WindowMarginScorer, allocate_window_slices
from .win_config import WinAdapTokConfig, padded_grid_size
from .win_quantization import CodeDiagnostics

TierSpec = int | Sequence[int] | None


@dataclass(frozen=True)
class WinStateCache:
    """Locked K_base F16 reference feature guaranteeing zero drift across post-hoc truncations."""

    base_ref: Tensor | None = None


@dataclass(frozen=True)
class WinPacket:
    codes: Tensor
    output_size: tuple[int, int]
    frames: int
    window_slices: Tensor | None = None

    @property
    def num_tokens(self) -> int:
        return self.codes.size(1)


@dataclass(frozen=True)
class EncodedWinBlock:
    packet: WinPacket
    cache: WinStateCache
    quantization_loss: Tensor
    diagnostics: tuple[CodeDiagnostics, ...]
    marginal_gains: Tensor | None = None

    @property
    def codes(self) -> Tensor:
        return self.packet.codes


class DecodedWinBlock(NamedTuple):
    reconstruction: Tensor
    cache: WinStateCache


class WinOutput(NamedTuple):
    reconstruction: Tensor
    blocks: tuple[EncodedWinBlock, ...]


class WinSupervision(NamedTuple):
    base: Tensor
    mixed: Tensor
    full: Tensor
    coarse_base: tuple[Tensor, Tensor]
    coarse_full: tuple[Tensor, Tensor]
    quantization_loss: Tensor
    diagnostics: tuple[CodeDiagnostics, ...]


def _interleave_slices(win_tensor: Tensor, batch: int, windows: int, slice_tokens: int) -> Tensor:
    """[B * M, S * delta, ...] -> [B, S * M * delta, ...] with coarse slices across all windows first."""
    extra = win_tensor.shape[2:]
    slices = win_tensor.size(1) // slice_tokens
    reshaped = win_tensor.reshape(batch, windows, slices, slice_tokens, *extra)
    return reshaped.permute(0, 2, 1, 3, *range(4, 4 + len(extra))).reshape(
        batch, windows * slices * slice_tokens, *extra,
    )


def _uninterleave_codes(
    codes: Tensor, windows: int, slice_tokens: int,
) -> tuple[Tensor, Tensor]:
    """Unpack slice-interleaved 1D prefix codes [B, N] into [B * M, K_pad] and per-window counts."""
    b, n = codes.shape
    unit = windows * slice_tokens
    ceil_slices = -(-n // unit)
    k_pad = ceil_slices * slice_tokens
    total_pad = ceil_slices * unit
    padded = F.pad(codes, (0, total_pad - n), value=0)
    win_codes = (
        padded.reshape(b, ceil_slices, windows, slice_tokens)
        .permute(0, 2, 1, 3)
        .reshape(b * windows, k_pad)
    )
    stream_valid = torch.arange(total_pad, device=codes.device)[None, :] < n
    win_valid = (
        stream_valid.expand(b, -1)
        .reshape(b, ceil_slices, windows, slice_tokens)
        .permute(0, 2, 1, 3)
        .reshape(b * windows, k_pad)
    )
    return win_codes, win_valid.sum(dim=-1, dtype=torch.int64)


def _pack_adaptive_codes(win_codes: Tensor, window_slices: Tensor, slice_tokens: int) -> Tensor:
    """Pack variable-length per-window prefixes [B, M, K_max] into contiguous [B, total_tokens]."""
    b, m, k_max = win_codes.shape
    counts = window_slices.to(torch.int64) * slice_tokens
    totals = counts.sum(dim=-1)
    if not bool((totals == totals[:1]).all()):
        raise ValueError("all batch items must share the same adaptive total_tokens")
    mask = torch.arange(k_max, device=win_codes.device)[None, None, :] < counts[:, :, None]
    return win_codes[mask].reshape(b, int(totals[0].item()))


def _unpack_adaptive_codes(
    codes: Tensor, window_slices: Tensor, slice_tokens: int,
) -> tuple[Tensor, Tensor]:
    """Unpack [B, total_tokens] + [B, M] slice counts into [B * M, K_pad] and [B * M] counts."""
    b, total = codes.shape
    if window_slices.ndim != 2 or window_slices.size(0) != b:
        raise ValueError("window_slices must have shape (batch, num_windows)")
    counts = window_slices.to(torch.int64) * slice_tokens
    if not bool((counts.sum(dim=-1) == total).all()):
        raise ValueError("sum of window_slices * slice_tokens does not match codes length")
    m = window_slices.size(1)
    k_pad = int(counts.max().item())
    mask = torch.arange(k_pad, device=codes.device)[None, None, :] < counts[:, :, None]
    out = torch.zeros((b, m, k_pad), dtype=torch.int32, device=codes.device)
    out[mask] = codes.reshape(-1)
    return out.reshape(b * m, k_pad), counts.reshape(b * m)


class WinAdapTok(nn.Module):
    """High-speed 1080p windowed 1D-Matryoshka video tokenizer with exact prefix & zero-drift properties."""

    def __init__(self, config: WinAdapTokConfig | None = None):
        super().__init__()
        self.config = config or WinAdapTokConfig()
        c = self.config
        self.stem = SeamlessWaveletStem(c)
        self.temporal_prior = BaseAnchorTemporalPrior(c.width)
        self.codec = WindowedResidualCodec(c)
        self.codebook_size = self.codec.codebook_size
        self.motion_fusion = BaseAnchorMotionFusion(c.width)
        self.decoder = SeamlessWaveletDecoder(c)
        self.scorer = WindowMarginScorer(
            c.width, self.codec.quantizer_dim, c.slice_tokens, c.max_slices_per_window,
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
        """Return (total_stream_tokens, per_window_tokens_needed_in_encoder)."""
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
            win_needed = ceil_slices * c.slice_tokens
            return prefix_tokens, win_needed
        chosen = c.max_tier if tier is None else c.require_tier(tier)
        win_toks = c.tier_tokens_per_window[chosen]
        return windows * win_toks, win_toks

    def _encode_windows(
        self,
        x: Tensor,
        state: WinStateCache,
        win_tokens_needed: int,
        alpha: float,
        diagnostics: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor, tuple[CodeDiagnostics, ...]]:
        if x.size(2) > BLOCK_FRAMES:
            raise ValueError("encode_block accepts at most four frames")
        f16 = self.stem(x)
        h16, w16 = f16.size(-2), f16.size(-1)
        prior = self.temporal_prior(state.base_ref, (h16, w16), f16.dtype)
        residual = f16 if prior is None else f16 - prior
        pre_quant, win_values, win_codes, q_loss, stats = self.codec.encode(
            residual, win_tokens_needed, alpha=alpha, diagnostics=diagnostics,
        )
        return pre_quant, win_values, win_codes, prior, q_loss, stats

    def _reconstruct_grid(
        self,
        win_values: Tensor,
        counts: Tensor,
        grid_hw: tuple[int, int],
        batch: int,
        prior: Tensor | None,
        base_ref: Tensor | None,
    ) -> Tensor:
        decoded_res = self.codec.decode_values(win_values, counts, grid_hw, batch)
        combined = decoded_res if prior is None else prior + decoded_res
        return self.motion_fusion(combined, base_ref)

    def _locked_base_ref(
        self,
        base_values: Tensor,
        grid_hw: tuple[int, int],
        batch: int,
        prior: Tensor | None,
        prev_base_ref: Tensor | None,
    ) -> Tensor:
        bm = base_values.size(0)
        k_base = self.config.base_tokens_per_window
        counts = torch.full((bm,), k_base, dtype=torch.int64, device=base_values.device)
        return self._reconstruct_grid(base_values[:, :k_base], counts, grid_hw, batch, prior, prev_base_ref)

    def encode_block(
        self,
        x: Tensor,
        tier: int | None = None,
        cache: WinStateCache | None = None,
        *,
        prefix_tokens: int | None = None,
        diagnostics: bool = False,
        score_slices: bool = False,
    ) -> EncodedWinBlock:
        """Encode up to 4 frames into a slice-interleaved 1D prefix stream with early-exit execution."""
        self._check_video(x)
        state = cache or WinStateCache()
        size = (x.size(-2), x.size(-1))
        b = x.size(0)
        windows = self.config.num_windows(size)
        stream_tokens, win_needed = self._resolve_prefix_plan(size, tier, prefix_tokens)
        encode_win = self.config.max_tokens_per_window if score_slices else win_needed
        pre_q, win_values, win_codes, prior, q_loss, stats = self._encode_windows(
            x, state, encode_win, alpha=1.0, diagnostics=diagnostics,
        )
        gains = None
        if score_slices:
            err = pre_q.float().norm(dim=-1, keepdim=True).to(pre_q.dtype)
            gains = self.scorer(pre_q, win_values, err).reshape(b, windows, -1)
        codes = _interleave_slices(
            win_codes[:, :win_needed], b, windows, self.config.slice_tokens,
        )[:, :stream_tokens]
        grid_hw = padded_grid_size(size, self.config.window_size)
        k_base = self.config.base_tokens_per_window
        dtype = self._work_dtype(x)
        base_vals = self.codec.dequantize_window_codes(win_codes[:, :k_base]).to(dtype)
        next_ref = self._locked_base_ref(base_vals, grid_hw, b, prior, state.base_ref)
        packet = WinPacket(codes, size, x.size(2))
        return EncodedWinBlock(packet, WinStateCache(next_ref.detach()), q_loss, stats, gains)

    def encode_adaptive(
        self,
        x: Tensor,
        total_tokens: int,
        cache: WinStateCache | None = None,
        *,
        diagnostics: bool = False,
    ) -> EncodedWinBlock:
        """Encode up to 4 frames and allocate variable 1D prefix lengths per window via GPU top-k."""
        self._check_video(x)
        state = cache or WinStateCache()
        size = (x.size(-2), x.size(-1))
        b = x.size(0)
        c = self.config
        windows = c.num_windows(size)
        pre_q, win_values, win_codes, prior, q_loss, stats = self._encode_windows(
            x, state, c.max_tokens_per_window, alpha=1.0, diagnostics=diagnostics,
        )
        err = pre_q.float().norm(dim=-1, keepdim=True).to(pre_q.dtype)
        gains = self.scorer(pre_q, win_values, err).reshape(b, windows, -1)
        tier_slices = tuple(t // c.slice_tokens for t in c.tier_tokens_per_window)
        slice_counts = allocate_window_slices(
            gains,
            total_tokens,
            num_windows=windows,
            slice_tokens=c.slice_tokens,
            max_slices=c.max_slices_per_window,
            tier_slices=tier_slices,
        )
        codes_3d = win_codes.reshape(b, windows, c.max_tokens_per_window)
        packed_codes = _pack_adaptive_codes(codes_3d, slice_counts, c.slice_tokens)
        grid_hw = padded_grid_size(size, c.window_size)
        dtype = self._work_dtype(x)
        base_vals = self.codec.dequantize_window_codes(win_codes[:, : c.base_tokens_per_window]).to(dtype)
        next_ref = self._locked_base_ref(base_vals, grid_hw, b, prior, state.base_ref)
        packet = WinPacket(packed_codes, size, x.size(2), slice_counts.to(torch.uint8))
        return EncodedWinBlock(packet, WinStateCache(next_ref.detach()), q_loss, stats, gains)

    def decode_block(
        self, block: WinPacket | EncodedWinBlock, cache: WinStateCache | None = None,
    ) -> DecodedWinBlock:
        """Decode either a uniform/truncated 1D prefix stream or an adaptive per-window packet."""
        packet = block.packet if isinstance(block, EncodedWinBlock) else block
        state = cache or WinStateCache()
        c = self.config
        size = packet.output_size
        b = packet.codes.size(0)
        windows = c.num_windows(size)
        min_toks = windows * c.base_tokens_per_window
        max_toks = windows * c.max_tokens_per_window
        if not min_toks <= packet.num_tokens <= max_toks:
            raise ValueError(f"packet token count {packet.num_tokens} outside [{min_toks}, {max_toks}]")
        if packet.window_slices is None:
            win_codes, counts = _uninterleave_codes(packet.codes, windows, c.slice_tokens)
        else:
            win_codes, counts = _unpack_adaptive_codes(packet.codes, packet.window_slices, c.slice_tokens)
        grid_hw = padded_grid_size(size, c.window_size)
        dtype = _dtype(packet.codes, self.stem.down4.project.weight)
        values = self.codec.dequantize_window_codes(win_codes).to(dtype)
        prior = self.temporal_prior(state.base_ref, grid_hw, dtype)
        grid16 = self._reconstruct_grid(values, counts, grid_hw, b, prior, state.base_ref)
        k_base = c.base_tokens_per_window
        if bool((counts == k_base).all()):
            next_ref = grid16
        else:
            next_ref = self._locked_base_ref(values[:, :k_base], grid_hw, b, prior, state.base_ref)
        pixels, _ = self.decoder(grid16, size, packet.frames)
        return DecodedWinBlock(pixels, WinStateCache(next_ref.detach()))

    def decode_codes(
        self,
        codes: Tensor,
        output_size: tuple[int, int],
        frames: int = BLOCK_FRAMES,
        *,
        cache: WinStateCache | None = None,
        window_slices: Tensor | None = None,
    ) -> DecodedWinBlock:
        if codes.ndim != 2 or codes.size(0) < 1 or codes.dtype != torch.int32:
            raise ValueError("expected int32 codes with shape (batch, tokens)")
        if len(output_size) != 2 or min(output_size) < 1 or not 1 <= frames <= BLOCK_FRAMES:
            raise ValueError("expected positive height and width and between one and four frames")
        device = self.stem.down4.project.weight.device
        codes = codes.to(device)
        if bool(((codes < 0) | (codes.to(torch.int64) >= self.codebook_size)).any()):
            raise ValueError("code index outside codebook")
        slices_dev = None if window_slices is None else window_slices.to(device)
        return self.decode_block(WinPacket(codes, output_size, frames, slices_dev), cache)

    def pack_ar_sequence(self, packet: WinPacket, sep_token_id: int | None = None) -> Tensor:
        """Convert a WinPacket into a <SEP>-delimited 1D token sequence for AR generation."""
        sep = self.codebook_size if sep_token_id is None else sep_token_id
        if sep < self.codebook_size:
            raise ValueError("sep_token_id must be >= codebook_size to avoid colliding with codes")
        c = self.config
        windows = c.num_windows(packet.output_size)
        if packet.window_slices is None:
            win_codes, counts = _uninterleave_codes(packet.codes, windows, c.slice_tokens)
        else:
            win_codes, counts = _unpack_adaptive_codes(packet.codes, packet.window_slices, c.slice_tokens)
        b = packet.codes.size(0)
        win_3d = win_codes.reshape(b, windows, -1)
        cnt_2d = counts.reshape(b, windows)
        rows: list[Tensor] = []
        sep_t = torch.tensor([sep], dtype=torch.int32, device=packet.codes.device)
        for bi in range(b):
            pieces: list[Tensor] = []
            for mi in range(windows):
                pieces.append(win_3d[bi, mi, : int(cnt_2d[bi, mi].item())])
                pieces.append(sep_t)
            rows.append(torch.cat(pieces, dim=0))
        return torch.stack(rows, dim=0)

    def unpack_ar_sequence(
        self,
        ar_tokens: Tensor,
        output_size: tuple[int, int],
        frames: int = BLOCK_FRAMES,
        sep_token_id: int | None = None,
    ) -> WinPacket:
        """Reconstruct a WinPacket from a <SEP>-delimited 1D token sequence."""
        sep = self.codebook_size if sep_token_id is None else sep_token_id
        c = self.config
        windows = c.num_windows(output_size)
        b = ar_tokens.size(0)
        code_rows: list[Tensor] = []
        slice_rows: list[Tensor] = []
        for bi in range(b):
            seq = ar_tokens[bi]
            sep_pos = torch.nonzero(seq == sep, as_tuple=False).flatten()
            if sep_pos.numel() != windows:
                raise ValueError(f"expected {windows} <SEP> tokens, got {sep_pos.numel()}")
            starts = torch.cat((torch.zeros(1, dtype=sep_pos.dtype, device=seq.device), sep_pos[:-1] + 1))
            lengths = sep_pos - starts
            if bool(((lengths < c.base_tokens_per_window) | (lengths % c.slice_tokens != 0)).any()):
                raise ValueError("each window segment must be a multiple of slice_tokens >= base_tokens")
            pieces = [seq[int(s.item()) : int(e.item())].to(torch.int32) for s, e in zip(starts, sep_pos)]
            code_rows.append(torch.cat(pieces, dim=0))
            slice_rows.append((lengths // c.slice_tokens).to(torch.uint8))
        return WinPacket(torch.stack(code_rows, dim=0), output_size, frames, torch.stack(slice_rows, dim=0))

    @staticmethod
    def _blocks_with_tiers(
        blocks: Iterable[Tensor], tiers: TierSpec,
    ) -> Iterator[tuple[Tensor, int | None]]:
        if tiers is None or isinstance(tiers, int):
            return ((block, tiers) for block in blocks)
        return zip(blocks, tiers, strict=True)

    def encode(self, x: Tensor, tier: TierSpec = None, *, diagnostics: bool = False) -> tuple[EncodedWinBlock, ...]:
        self._check_video(x)
        cache = WinStateCache()
        result: list[EncodedWinBlock] = []
        for block, chosen in self._blocks_with_tiers(x.split(BLOCK_FRAMES, dim=2), tier):
            encoded = self.encode_block(block, chosen, cache, diagnostics=diagnostics)
            cache = encoded.cache
            result.append(encoded)
        return tuple(result)

    def decode(self, blocks: Iterable[WinPacket | EncodedWinBlock]) -> Tensor:
        cache = WinStateCache()
        pixels: list[Tensor] = []
        for block in blocks:
            decoded = self.decode_block(block, cache)
            cache = decoded.cache
            pixels.append(decoded.reconstruction)
        return torch.cat(pixels, dim=2)

    def forward(self, x: Tensor, tier: TierSpec = None, *, diagnostics: bool = False) -> WinOutput:
        self._check_video(x)
        size = (x.size(-2), x.size(-1))
        c = self.config
        windows = c.num_windows(size)
        grid_hw = padded_grid_size(size, c.window_size)
        state = WinStateCache()
        blocks: list[EncodedWinBlock] = []
        pixels: list[Tensor] = []
        for block, chosen in self._blocks_with_tiers(x.split(BLOCK_FRAMES, dim=2), tier):
            stream_tokens, win_needed = self._resolve_prefix_plan(size, chosen, None)
            _, win_values, win_codes, prior, q_loss, stats = self._encode_windows(
                block, state, win_needed, alpha=1.0, diagnostics=diagnostics,
            )
            bm = win_values.size(0)
            counts = torch.full((bm,), win_needed, dtype=torch.int64, device=block.device)
            grid16 = self._reconstruct_grid(win_values, counts, grid_hw, block.size(0), prior, state.base_ref)
            rendered, _ = self.decoder(grid16, size, block.size(2))
            k_base = c.base_tokens_per_window
            next_ref = (
                grid16
                if win_needed == k_base
                else self._locked_base_ref(win_values[:, :k_base], grid_hw, block.size(0), prior, state.base_ref)
            )
            codes = _interleave_slices(
                win_codes, block.size(0), windows, c.slice_tokens,
            )[:, :stream_tokens]
            next_cache = WinStateCache(next_ref.detach())
            blocks.append(EncodedWinBlock(WinPacket(codes, size, block.size(2)), next_cache, q_loss, stats))
            pixels.append(rendered)
            state = next_cache
        return WinOutput(torch.cat(pixels, dim=2), tuple(blocks))

    def forward_supervision(
        self,
        x: Tensor,
        *,
        step: int,
        mixed_slices: Sequence[Tensor],
        diagnostics: bool = False,
    ) -> WinSupervision:
        """Jointly supervise Base Anchor, per-window heterogeneous prefixes, and Full tier in one pass."""
        self._check_video(x)
        size = (x.size(-2), x.size(-1))
        c = self.config
        b = x.size(0)
        grid_hw = padded_grid_size(size, c.window_size)
        alpha = c.alpha(step)
        chunks = x.split(BLOCK_FRAMES, dim=2)
        if len(mixed_slices) != len(chunks):
            raise ValueError("mixed_slices must supply one [B * M] slice tensor per 4-frame chunk")
        state = WinStateCache()
        base_out, mixed_out, full_out = [], [], []
        c16_base, c4_base, c16_full, c4_full = [], [], [], []
        losses = []
        all_stats: list[tuple[CodeDiagnostics, ...]] = []
        for chunk, slices in zip(chunks, mixed_slices, strict=True):
            _, win_values, _, prior, q_loss, stats = self._encode_windows(
                chunk, state, c.max_tokens_per_window, alpha=alpha, diagnostics=diagnostics,
            )
            bm = win_values.size(0)
            k_base = c.base_tokens_per_window
            k_max = c.max_tokens_per_window

            base_counts = torch.full((bm,), k_base, dtype=torch.int64, device=x.device)
            grid_base = self._reconstruct_grid(
                win_values[:, :k_base], base_counts, grid_hw, b, prior, state.base_ref,
            )
            pix_base, prev_base = self.decoder(grid_base, size, chunk.size(2), return_previews=True)
            assert prev_base is not None
            b16, b4 = prev_base

            mix_counts = slices.to(device=x.device, dtype=torch.int64) * c.slice_tokens
            k_mix_pad = int(mix_counts.max().item())
            grid_mix = self._reconstruct_grid(
                win_values[:, :k_mix_pad], mix_counts, grid_hw, b, prior, state.base_ref,
            )
            pix_mix, _ = self.decoder(grid_mix, size, chunk.size(2))

            full_counts = torch.full((bm,), k_max, dtype=torch.int64, device=x.device)
            grid_full = self._reconstruct_grid(win_values, full_counts, grid_hw, b, prior, state.base_ref)
            pix_full, prev_full = self.decoder(grid_full, size, chunk.size(2), return_previews=True)
            assert prev_full is not None
            f16_rgb, f4_rgb = prev_full

            base_out.append(pix_base)
            mixed_out.append(pix_mix)
            full_out.append(pix_full)
            c16_base.append(b16[:, :, -chunk.size(2) :])
            c4_base.append(b4[:, :, -chunk.size(2) :])
            c16_full.append(f16_rgb[:, :, -chunk.size(2) :])
            c4_full.append(f4_rgb[:, :, -chunk.size(2) :])
            losses.append(q_loss)
            if diagnostics:
                all_stats.append(stats)
            state = WinStateCache(grid_base.detach())

        flat_stats = tuple(s for block_stats in all_stats for s in block_stats)
        return WinSupervision(
            torch.cat(base_out, dim=2),
            torch.cat(mixed_out, dim=2),
            torch.cat(full_out, dim=2),
            (torch.cat(c16_base, dim=2), torch.cat(c4_base, dim=2)),
            (torch.cat(c16_full, dim=2), torch.cat(c4_full, dim=2)),
            torch.stack(losses).mean(),
            flat_stats,
        )

    def progressive_blocks(
        self,
        x: Tensor,
        *,
        step: int,
        mixed_slices: Sequence[Tensor],
        diagnostics: bool = False,
    ) -> Iterator[WinSupervision]:
        """Yield per-chunk WinSupervision so callers can backpropagate chunk-by-chunk in O(1) memory."""
        self._check_video(x)
        size = (x.size(-2), x.size(-1))
        c = self.config
        b = x.size(0)
        grid_hw = padded_grid_size(size, c.window_size)
        alpha = c.alpha(step)
        chunks = x.split(BLOCK_FRAMES, dim=2)
        if len(mixed_slices) != len(chunks):
            raise ValueError("mixed_slices must supply one [B * M] slice tensor per 4-frame chunk")
        state = WinStateCache()
        k_base = c.base_tokens_per_window
        k_max = c.max_tokens_per_window
        for chunk, slices in zip(chunks, mixed_slices, strict=True):
            _, win_values, _, prior, q_loss, stats = self._encode_windows(
                chunk, state, c.max_tokens_per_window, alpha=alpha, diagnostics=diagnostics,
            )
            bm = win_values.size(0)
            base_counts = torch.full((bm,), k_base, dtype=torch.int64, device=x.device)
            grid_base = self._reconstruct_grid(
                win_values[:, :k_base], base_counts, grid_hw, b, prior, state.base_ref,
            )
            pix_base, prev_base = self.decoder(grid_base, size, chunk.size(2), return_previews=True)
            assert prev_base is not None

            mix_counts = slices.to(device=x.device, dtype=torch.int64) * c.slice_tokens
            k_mix_pad = int(mix_counts.max().item())
            grid_mix = self._reconstruct_grid(
                win_values[:, :k_mix_pad], mix_counts, grid_hw, b, prior, state.base_ref,
            )
            pix_mix, _ = self.decoder(grid_mix, size, chunk.size(2))

            full_counts = torch.full((bm,), k_max, dtype=torch.int64, device=x.device)
            grid_full = self._reconstruct_grid(win_values, full_counts, grid_hw, b, prior, state.base_ref)
            pix_full, prev_full = self.decoder(grid_full, size, chunk.size(2), return_previews=True)
            assert prev_full is not None

            next_state = WinStateCache(grid_base.detach())
            yield WinSupervision(
                pix_base,
                pix_mix,
                pix_full,
                (prev_base[0][:, :, -chunk.size(2) :], prev_base[1][:, :, -chunk.size(2) :]),
                (prev_full[0][:, :, -chunk.size(2) :], prev_full[1][:, :, -chunk.size(2) :]),
                q_loss,
                stats if diagnostics else (),
            )
            state = next_state
