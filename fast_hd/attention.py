"""Local grid refinement and asymmetric attention over nested latent prefixes."""

from collections.abc import Sequence
from itertools import pairwise
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

KV = tuple[Tensor, Tensor]


def split_kv(projected: Tensor, heads: int) -> KV:
    b, n, channels = projected.shape
    k, v = projected.reshape(b, n, 2, heads, channels // (2 * heads)).unbind(2)
    return k.transpose(1, 2), v.transpose(1, 2)


def concatenate_kv(parts: Sequence[KV]) -> KV:
    if len(parts) == 1:
        return parts[0]
    keys, values = zip(*parts, strict=True)
    return torch.cat(keys, dim=-2), torch.cat(values, dim=-2)


def _grid_angles(h: int, w: int, dim: int, device: torch.device) -> Tensor:
    frequencies = 10_000 ** (-torch.arange(dim // 4, device=device, dtype=torch.float32) / (dim // 4))
    rows = torch.arange(h, device=device)[:, None, None] * frequencies
    cols = torch.arange(w, device=device)[None, :, None] * frequencies
    return torch.cat((rows.expand(-1, w, -1), cols.expand(h, -1, -1)), dim=-1)


def grid_position(h: int, w: int, dim: int, like: Tensor) -> Tensor:
    angles = _grid_angles(h, w, dim, like.device)
    return torch.cat((angles.sin(), angles.cos()), dim=-1).to(like.dtype)


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)

    def queries(self, x: Tensor) -> Tensor:
        b, n, _ = x.shape
        return self.q(x).reshape(b, n, self.heads, self.head_dim).transpose(1, 2)

    def keys_values(self, x: Tensor) -> KV:
        return split_kv(self.kv(x), self.heads)

    def attend(self, q: Tensor, kv: KV, mask: Tensor | None = None) -> Tensor:
        result = F.scaled_dot_product_attention(q, *kv, attn_mask=mask)
        return self.out(result.transpose(1, 2).flatten(2))


class FeedForward(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)


def _partition(x: Tensor, window: int) -> Tensor:
    b, h, w, d = x.shape
    return (
        x.reshape(b, h // window, window, w // window, window, d)
        .transpose(2, 3)
        .reshape(
            -1,
            window * window,
            d,
        )
    )


def _unpartition(x: Tensor, b: int, h: int, w: int, window: int) -> Tensor:
    return x.reshape(b, h // window, w // window, window, window, -1).transpose(2, 3).reshape(b, h, w, -1)


class WindowBlock(nn.Module):
    cos: Tensor
    sin: Tensor

    def __init__(self, dim: int, heads: int, window: int, shift: bool):
        super().__init__()
        self.window = window
        self.shift = window // 2 if shift else 0
        self.norm = nn.LayerNorm(dim)
        self.attention = Attention(dim, heads)
        self.ffn = FeedForward(dim)
        angles = _grid_angles(window, window, dim // heads, torch.device("cpu")).flatten(0, 1)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, grid: Tensor) -> Tensor:
        b, h, w, _ = grid.shape
        top, left = self.shift if h > self.window else 0, self.shift if w > self.window else 0
        bottom, right = -(h + top) % self.window, -(w + left) % self.window
        # Offset windows without cyclic roll. The key mask excludes only the padded border.
        mask = None
        if top or left or bottom or right:
            grid = F.pad(grid, (0, 0, left, right, top, bottom))
            valid = F.pad(
                torch.ones((b, h, w, 1), dtype=torch.bool, device=grid.device),
                (0, 0, left, right, top, bottom),
            )
            mask = _partition(valid, self.window).squeeze(-1)[:, None, None, :]
        windows = _partition(grid, self.window)
        x = self.norm(windows)
        q = self.attention.queries(x)
        k, v = self.attention.keys_values(x)
        cos, sin = self.cos.to(q.dtype), self.sin.to(q.dtype)
        refined = self.ffn(
            windows + self.attention.attend(_rotate(q, cos, sin), (_rotate(k, cos, sin), v), mask)
        )
        return _unpartition(refined, b, grid.size(1), grid.size(2), self.window)[
            :, top : top + h, left : left + w
        ]


def _group_mask(
    start: int, length: int, history: int, group_size: int, device: torch.device
) -> Tensor | None:
    if length <= group_size:
        return None  # All queries in this segment belong to the same group.
    queries = torch.arange(start, start + length, device=device) // group_size
    keys = torch.arange(-history, start + length, device=device) // group_size
    return queries[:, None] >= keys[None, :]


class LatentLayer(nn.Module):
    def __init__(self, dim: int, heads: int, group_size: int):
        super().__init__()
        self.group_size = group_size
        self.cross_norm = nn.LayerNorm(dim)
        self.cross = Attention(dim, heads)
        self.self_norm = nn.LayerNorm(dim)
        self.self_attention = Attention(dim, heads)
        self.ffn = FeedForward(dim)

    def forward(self, segments: tuple[Tensor, ...], visual: Tensor, history: KV | None) -> tuple[Tensor, ...]:
        visual_kv = self.cross.keys_values(visual)
        previous = [] if history is None else [history]
        history_length = 0 if history is None else history[0].size(-2)
        start = 0
        outputs = []
        for segment in segments:
            x = segment + self.cross.attend(self.cross.queries(self.cross_norm(segment)), visual_kv)
            norm = self.self_norm(x)
            previous.append(self.self_attention.keys_values(norm))
            mask = _group_mask(start, x.size(1), history_length, self.group_size, x.device)
            y = self.self_attention.attend(self.self_attention.queries(norm), concatenate_kv(previous), mask)
            outputs.append(self.ffn(x + y))
            start += x.size(1)
        return tuple(outputs)


class AsymmetricEncoder(nn.Module):
    def __init__(self, dim: int, heads: int, depth: int, tiers: tuple[int, ...], group_size: int):
        super().__init__()
        self.segments = tuple(pairwise((0, *tiers)))
        self.queries = nn.Parameter(torch.randn(tiers[-1], dim) * 0.02)
        self.visual_norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList(LatentLayer(dim, heads, group_size) for _ in range(depth))

    def forward(self, grid: Tensor, active_tokens: int, history: KV | None) -> tuple[Tensor, ...]:
        b, h, w, dim = grid.shape
        visual = self.visual_norm(grid + grid_position(h, w, dim, grid)).flatten(1, 2)
        # Use the same projection, attention and quantization shapes at common tiers.
        segments = tuple(
            self.queries[start:stop].unsqueeze(0).expand(b, -1, -1)
            for start, stop in self.segments
            if stop <= active_tokens
        )
        for layer in self.layers:
            segments = layer(segments, visual, history)
        return segments


class AsymmetricDecoder(nn.Module):
    def __init__(self, dim: int, heads: int, depth: int, window: int, code_dim: int, tiers: tuple[int, ...]):
        super().__init__()
        self.query = nn.Parameter(torch.randn(dim) * 0.02)
        self.latent_position = nn.Parameter(torch.randn(tiers[-1], dim) * 0.02)
        self.latent_projection = nn.Linear(code_dim, dim)
        self.latent_norm = nn.LayerNorm(dim)
        base = min(2, depth)
        self.query_norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(base))
        self.cross = nn.ModuleList(Attention(dim, heads) for _ in range(base))
        self.windows = nn.ModuleList(WindowBlock(dim, heads, window, bool(i)) for i in range(base))
        # Reuse both window blocks so short-tier training updates all decoder weights.
        self.depth_by_tier = {
            n: base + (depth - base) * i // max(1, len(tiers) - 1) for i, n in enumerate(tiers)
        }

    def forward(self, retained: Tensor, size: tuple[int, int]) -> Tensor:
        h, w = size
        b, n, _ = retained.shape
        context = self.latent_norm(self.latent_projection(retained) + self.latent_position[:n])
        cross = tuple(cast(Attention, layer) for layer in self.cross)
        keys_values = tuple(layer.keys_values(context) for layer in cross)
        x = (self.query + grid_position(h, w, self.query.numel(), self.query)).expand(b, -1, -1, -1)
        for step in range(self.depth_by_tier[n]):
            i = step % len(cross)
            queries = x.flatten(1, 2)
            attention = cross[i]
            update = attention.attend(attention.queries(self.query_norms[i](queries)), keys_values[i])
            x = self.windows[i]((queries + update).reshape(b, h, w, -1))
        return x
