"""Interleaved integer Token layout and independent streaming state."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

from .config import SFAdapTokConfig
from .quantization import CodeDiagnostics

TierSpec = int | Sequence[int] | None


@dataclass(frozen=True)
class StreamState:
    """Locked K_base F8 reference feature guaranteeing zero drift across post-hoc truncations."""

    base_ref: Tensor | None = None


@dataclass(frozen=True)
class TokenPacket:
    codes: Tensor
    output_size: tuple[int, int]
    frames: int
    window_slices: Tensor | None = None

    @property
    def num_tokens(self) -> int:
        return self.codes.size(1)


@dataclass(frozen=True)
class EncodedBlock:
    packet: TokenPacket
    cache: StreamState
    quantization_loss: Tensor
    diagnostics: tuple[CodeDiagnostics, ...]
    marginal_gains: Tensor | None = None

    @property
    def codes(self) -> Tensor:
        return self.packet.codes


class DecodedBlock(NamedTuple):
    reconstruction: Tensor
    cache: StreamState


class VideoOutput(NamedTuple):
    reconstruction: Tensor
    blocks: tuple[EncodedBlock, ...]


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


def pack_ar_tokens(pkt: TokenPacket, c: SFAdapTokConfig, sep: int) -> Tensor:
    b = pkt.codes.size(0)
    windows = c.num_windows(pkt.output_size)
    if pkt.window_slices is None:
        win_codes, counts = _uninterleave_codes(pkt.codes, windows, c.slice_tokens)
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
    c: SFAdapTokConfig,
    ar_tokens: Tensor,
    output_size: tuple[int, int],
    frames: int,
    sep: int,
) -> TokenPacket:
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
    return TokenPacket(packed, output_size, frames, window_slices=slices)
