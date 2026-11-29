"""Block-causal local analysis and synthesis with DC-AE shortcuts."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .pyramid_config import padded_size, pyramid_size
from .stem import BLOCK_FRAMES, _shuffle, haar2d

# The first channels of a pyramid feature are the four centered RGB averages.
RGB_CHANNELS = 3 * BLOCK_FRAMES
WIDTHS = {16: 256, 32: 256, 64: 384, 128: 384}


def _channels_last(x: Tensor) -> Tensor:
    return x.contiguous(memory_format=torch.channels_last_3d)


def _group_channels(x: Tensor, width: int) -> Tensor:
    groups = math.gcd(x.size(-1), width)
    grouped = x.unflatten(-1, (groups, -1))
    pooled = grouped.mean(dim=-1) if grouped.size(-1) > 1 else grouped.squeeze(-1)
    return pooled.repeat_interleave(width // groups, dim=-1) if groups < width else pooled


def _space_to_channel(x: Tensor, time: int) -> Tensor:
    b, c, t, h, w = x.shape
    x = x.reshape(b, c, t // time, time, h // 2, 2, w // 2, 2)
    return x.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(b, t // time, h // 2, w // 2, -1)


class CausalConvNeXt(nn.Module):
    def __init__(self, width: int, use_history: bool = False):
        super().__init__()
        self.use_history = use_history
        self.depthwise = nn.Conv2d(width * (2 if use_history else 1), width, 3, padding=1, groups=width)
        self.norm = nn.LayerNorm(width)
        self.channel = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.scale = nn.Parameter(torch.full((width,), 0.1))

    def forward(self, x: Tensor) -> Tensor:
        return x + self._update(x)

    def _update(self, x: Tensor) -> Tensor:
        grid = x.permute(0, 2, 3, 4, 1)
        if self.use_history:
            # Each group receives the two temporal taps of a depthwise 3D kernel.
            grid = torch.stack((grid[:, :-1], grid[:, 1:]), dim=-1).flatten(-2)
        flat = grid.flatten(0, 1).movedim(-1, 1).contiguous(memory_format=torch.channels_last)
        dw = self.depthwise(flat).movedim(1, -1).unflatten(0, (grid.size(0), grid.size(1)))
        return (self.channel(self.norm(dw)) * self.scale.to(dw.dtype)).movedim(-1, 1)

    def causal(self, x: Tensor, left: Tensor | None) -> tuple[Tensor, Tensor]:
        left = torch.zeros_like(x[:, :, :1]) if left is None else left
        source = torch.cat((left, x), dim=2)
        return x + self._update(source), _channels_last(x[:, :, -1:]).detach()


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


def _dtype(x: Tensor, weight: Tensor) -> torch.dtype:
    device = x.device.type
    return torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else weight.dtype


class CausalPyramidEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.down4 = SpaceToChannel(12, 64, time=2)
        self.down8 = SpaceToChannel(64, 128, time=2)
        self.down16 = SpaceToChannel(128, WIDTHS[16])
        self.down32 = SpaceToChannel(WIDTHS[16], WIDTHS[32])
        self.temporal = CausalConvNeXt(WIDTHS[32], use_history=True)
        self.down64 = SpaceToChannel(WIDTHS[32], WIDTHS[64])
        self.down128 = SpaceToChannel(WIDTHS[64], WIDTHS[128])

    def forward(self, x: Tensor, left: Tensor | None) -> tuple[dict[int, Tensor], Tensor]:
        t, h, w = x.shape[-3:]
        dtype = _dtype(x, self.down4.project.weight)
        x = x.to(dtype) - 0.5
        hp, wp = padded_size((h, w))
        if (t, h, w) != (BLOCK_FRAMES, hp, wp):
            x = F.pad(x, (0, wp - w, 0, hp - h, BLOCK_FRAMES - t, 0), mode="replicate")
        grid16 = self.down16(self.down8(self.down4(torch.cat(haar2d(x), dim=1))))
        rgb = F.avg_pool2d(x.transpose(1, 2).flatten(1, 2), 16).unsqueeze(2)
        grid16 = torch.cat((rgb, grid16[:, RGB_CHANNELS:]), dim=1)
        grid32, left = self.temporal.causal(self.down32(grid16), left)
        grid32 = torch.cat((self._pool_rgb(rgb), grid32[:, RGB_CHANNELS:]), dim=1)
        grid64 = self._down_with_rgb(self.down64, grid32)
        grid128 = self._down_with_rgb(self.down128, grid64)
        return {16: grid16.squeeze(2), 32: grid32.squeeze(2), 64: grid64.squeeze(2), 128: grid128.squeeze(2)}, left

    @staticmethod
    def _pool_rgb(rgb: Tensor) -> Tensor:
        rgb = rgb.squeeze(2)
        h, w = rgb.shape[-2:]
        if h % 2 or w % 2:
            rgb = F.pad(rgb, (0, w % 2, 0, h % 2), mode="replicate")
        return F.avg_pool2d(rgb, 2).unsqueeze(2)

    def _down_with_rgb(self, down: SpaceToChannel, feature: Tensor) -> Tensor:
        return torch.cat((self._pool_rgb(feature[:, :RGB_CHANNELS]), down(feature)[:, RGB_CHANNELS:]), dim=1)


def upsample_grid(x: Tensor, size: tuple[int, int]) -> Tensor:
    """Double the lattice, then crop any replicated right or bottom cells."""
    x = x.contiguous(memory_format=torch.channels_last)
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)[..., :size[0], :size[1]]


def rgb_frames(rgb: Tensor) -> Tensor:
    return rgb.unflatten(1, (BLOCK_FRAMES, 3)).transpose(1, 2)


def inverse_haar2d(x: Tensor) -> Tensor:
    ll, lh, hl, hh = x.chunk(4, dim=1)
    top, bottom, hd, bd = ll + hl, ll - hl, lh + hh, lh - hh
    samples = torch.stack((top + hd, top - hd, bottom + bd, bottom - bd), dim=2).flatten(1, 2)
    return _shuffle(samples * 0.5, 1)


class _LocalPatchSynthesis(nn.Module):
    """Synthesize local texture from code-conditioned mixtures of positional bases."""

    def __init__(self, width: int, basis_count: int = 16):
        super().__init__()
        self.basis_count = basis_count
        self.patch_size = 16
        self.patch_channels = 3 * self.patch_size**2
        self.modulate = nn.Conv2d(width, BLOCK_FRAMES * basis_count, 1, bias=False)
        size = pyramid_size((1080, 1920), 32)
        self.basis = nn.Parameter(torch.empty(1, basis_count * self.patch_channels, *size))
        self.project = nn.Conv2d(width, BLOCK_FRAMES * self.patch_channels, 1, bias=False)
        nn.init.normal_(self.basis, std=0.001)
        nn.init.normal_(self.project.weight, std=0.002)

    def forward(self, grid: Tensor) -> Tensor:
        weights = self.modulate(grid).unflatten(1, (BLOCK_FRAMES, self.basis_count))
        weights = F.normalize(weights.float(), dim=2, eps=1e-4).to(weights.dtype)
        basis = self.basis.to(weights.dtype)
        if basis.shape[-2:] != grid.shape[-2:]:
            basis = F.interpolate(basis, size=grid.shape[-2:], mode="bilinear", align_corners=False)
        basis = basis[0].unflatten(0, (self.basis_count, self.patch_channels))
        spatial = torch.einsum("btkhw,kchw->btchw", weights, basis).flatten(1, 2)
        return F.pixel_shuffle(self.project(grid) + 12 * spatial, self.patch_size)


class CausalPyramidDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal = CausalConvNeXt(WIDTHS[32], use_history=True)
        self.up16 = ChannelToSpace(WIDTHS[32], WIDTHS[16])
        self.up8 = ChannelToSpace(WIDTHS[16], 128)
        self.up4 = ChannelToSpace(128, 64, time=2)
        self.up2 = ChannelToSpace(64, 12, time=2, initialize_detail=True)
        self.patches = _LocalPatchSynthesis(WIDTHS[32])

    def forward(
        self, grid: Tensor, high: Tensor | None, left: Tensor | None, output_size: tuple[int, int],
        frames: int, *, fine: bool,
    ) -> tuple[Tensor, Tensor]:
        temporal, left = self.temporal.causal(grid.unsqueeze(2), left)
        if high is None:
            x = self.up16(temporal)
            rgb = grid[:, :RGB_CHANNELS]
        else:
            # The aligned F16 stage already supplies the finer feature lattice.
            x = high.unsqueeze(2) + self.up16(temporal - grid.unsqueeze(2))
            rgb = high[:, :RGB_CHANNELS]
        details = inverse_haar2d(self.up2(self.up4(self.up8(x))))
        # The channels-last FP32 kernel avoids BF16 atomic contention in large-ratio upsampling backward.
        rgb = rgb.to(dtype=torch.float32, memory_format=torch.channels_last)
        if fine:
            patches = self.patches(temporal.squeeze(2)).to(dtype=torch.float32, memory_format=torch.channels_last)
            rgb = F.interpolate(rgb, size=patches.shape[-2:], mode="bilinear", align_corners=False) + patches
        rgb = F.interpolate(rgb, size=details.shape[-2:], mode="bilinear", align_corners=False)
        h, w = output_size
        video = 0.5 + rgb_frames(rgb) + details
        return video[:, :, -frames:, :h, :w], left
