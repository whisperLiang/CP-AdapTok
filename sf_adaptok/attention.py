"""Shifted spatial window attention with rotary position encoding."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

KV = tuple[Tensor, Tensor]


def split_kv(projected: Tensor, heads: int) -> KV:
    b, n, channels = projected.shape
    k, v = projected.reshape(b, n, 2, heads, channels // (2 * heads)).unbind(2)
    return k.transpose(1, 2), v.transpose(1, 2)


def _grid_angles(h: int, w: int, dim: int, device: torch.device) -> Tensor:
    frequencies = 10_000 ** (-torch.arange(dim // 4, device=device, dtype=torch.float32) / (dim // 4))
    rows = torch.arange(h, device=device)[:, None, None] * frequencies
    cols = torch.arange(w, device=device)[None, :, None] * frequencies
    return torch.cat((rows.expand(-1, w, -1), cols.expand(h, -1, -1)), dim=-1)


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
