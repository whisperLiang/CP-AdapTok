"""Spatial, temporal, and channel transforms used by the detail codec."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

BLOCK_FRAMES = 4


def haar2d(x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Orthonormal LL, LH, HL, HH bands over the last two dimensions."""
    x = F.pad(x, (0, x.size(-1) % 2, 0, x.size(-2) % 2))
    a, b = x[..., ::2, ::2], x[..., ::2, 1::2]
    c, d = x[..., 1::2, ::2], x[..., 1::2, 1::2]
    top, bottom = (a + b) * 0.5, (c + d) * 0.5
    top_detail, bottom_detail = (a - b) * 0.5, (c - d) * 0.5
    return top + bottom, top_detail + bottom_detail, top - bottom, top_detail - bottom_detail


def _shuffle(x: Tensor, time_scale: int) -> Tensor:
    """Rearrange channels into time and 2×2 space, preserving channels-last layout."""
    b, c, t, h, w = x.shape
    x = x.permute(0, 2, 3, 4, 1).reshape(b, t, h, w, c // (4 * time_scale), time_scale, 2, 2)
    x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(b, t * time_scale, h * 2, w * 2, -1)
    return x.permute(0, 4, 1, 2, 3)


def inverse_haar2d(x: Tensor) -> Tensor:
    ll, lh, hl, hh = x.chunk(4, dim=1)
    top, bottom, hd, bd = ll + hl, ll - hl, lh + hh, lh - hh
    samples = torch.stack((top + hd, top - hd, bottom + bd, bottom - bd), dim=2).flatten(1, 2)
    return _shuffle(samples * 0.5, 1)


def _group_channels(x: Tensor, width: int) -> Tensor:
    groups = math.gcd(x.size(-1), width)
    grouped = x.unflatten(-1, (groups, -1))
    pooled = grouped.mean(dim=-1) if grouped.size(-1) > 1 else grouped.squeeze(-1)
    return pooled.repeat_interleave(width // groups, dim=-1) if groups < width else pooled


def _space_to_channel(x: Tensor, time: int) -> Tensor:
    b, c, t, h, w = x.shape
    x = x.reshape(b, c, t // time, time, h // 2, 2, w // 2, 2)
    return x.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(b, t // time, h // 2, w // 2, -1)


def _dtype(x: Tensor, weight: Tensor) -> torch.dtype:
    device = x.device.type
    return torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else weight.dtype


class CausalConvNeXt(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.depthwise = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.norm = nn.LayerNorm(width)
        self.channel = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.scale = nn.Parameter(torch.full((width,), 0.1))

    def forward(self, x: Tensor) -> Tensor:
        return x + self._update(x)

    def _update(self, x: Tensor) -> Tensor:
        grid = x.permute(0, 2, 3, 4, 1)
        flat = grid.flatten(0, 1).movedim(-1, 1).contiguous(memory_format=torch.channels_last)
        dw = self.depthwise(flat).movedim(1, -1).unflatten(0, (grid.size(0), grid.size(1)))
        return (self.channel(self.norm(dw)) * self.scale.to(dw.dtype)).movedim(-1, 1)


class SpaceToChannel(nn.Module):
    def __init__(self, source: int, dest: int, *, time: int = 1):
        super().__init__()
        self.time, self.dest = time, dest
        self.project = nn.Linear(source * 4 * time, dest)
        self.refine = CausalConvNeXt(dest)

    def forward(self, x: Tensor) -> Tensor:
        h, w = x.shape[-2:]
        if h % 2 or w % 2:
            x = F.pad(x, (0, w % 2, 0, h % 2, 0, 0), mode="replicate")
        packed = _space_to_channel(x, self.time)
        feature = self.project(packed) + _group_channels(packed, self.dest)
        return self.refine(feature.movedim(-1, 1))


class ChannelToSpace(nn.Module):
    def __init__(self, source: int, dest: int, *, time: int = 1, initialize_detail: bool = False):
        super().__init__()
        self.time = time
        self.packed = 4 * time * dest
        self.refine = CausalConvNeXt(source)
        self.project = nn.Linear(source, self.packed)
        self.skip_gain = nn.Parameter(torch.tensor(0.05 if initialize_detail else 1.0))
        if initialize_detail:
            nn.init.normal_(self.project.weight, std=0.002)
            nn.init.zeros_(self.project.bias)

    def forward(self, x: Tensor) -> Tensor:
        x = self.refine(x).movedim(1, -1)
        packed = self.project(x) + self.skip_gain.to(x.dtype) * _group_channels(x, self.packed)
        return _shuffle(packed.movedim(-1, 1), self.time)
