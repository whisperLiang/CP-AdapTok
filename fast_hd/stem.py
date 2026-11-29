"""Causal four-frame analysis and synthesis with one globally visible feature grid."""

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


def grid_size(height: int, width: int, downsample: int) -> tuple[int, int]:
    return -(-height // downsample), -(-width // downsample)


def _shuffle(x: Tensor, time_scale: int) -> Tensor:
    """Rearrange channels into time and 2×2 space, preserving channels-last layout."""
    b, c, t, h, w = x.shape
    x = x.permute(0, 2, 3, 4, 1).reshape(b, t, h, w, c // (4 * time_scale), time_scale, 2, 2)
    x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(b, t * time_scale, h * 2, w * 2, -1)
    return x.permute(0, 4, 1, 2, 3)


def _stage_shapes(channels: int, width: int, downsample: int) -> tuple[tuple[int, int, int], ...]:
    stages = {16: 3, 32: 4}[downsample]
    widths = [4 * channels, *(max(16, width >> level) for level in reversed(range(1, stages))), width]
    return tuple(zip(widths, widths[1:], (2, 2, 1, 1), strict=False))


class CausalConvBlock(nn.Module):
    def __init__(self, channels: int, out: int, time_stride: int = 1, spatial_stride: int = 1):
        super().__init__()
        self.time_stride = time_stride
        self.spatial_stride = spatial_stride
        self.depthwise = nn.Conv3d(
            channels,
            channels,
            3,
            stride=(time_stride, spatial_stride, spatial_stride),
            padding=(0, 1, 1),
            groups=channels,
            bias=False,
        )
        self.pointwise = nn.Conv3d(channels, out, 1)
        self.skip = nn.Identity() if channels == out else nn.Conv3d(channels, out, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        # A stride-two output is timestamped at the last frame of its two-frame cell.
        step_t, step_s = self.time_stride, self.spatial_stride
        left_padded = F.pad(x, (0, 0, 0, 0, 3 - step_t, 0))
        residual = x[:, :, step_t - 1 :: step_t, ::step_s, ::step_s]
        return F.silu(self.pointwise(self.depthwise(left_padded)) + self.skip(residual))


class CausalWaveletConvEncoder(nn.Module):
    def __init__(self, channels: int, width: int, spatial_downsample: int):
        super().__init__()
        self.spatial_downsample = spatial_downsample
        self.blocks = nn.Sequential(
            *(
                CausalConvBlock(src, dst, time_stride, 2)
                for src, dst, time_stride in _stage_shapes(channels, width, spatial_downsample)
            )
        )

    def forward(self, x: Tensor, measure_energy: bool = False) -> tuple[Tensor, Tensor | None]:
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % self.spatial_downsample, 0, -h % self.spatial_downsample))
        energy = None
        if measure_energy:
            bands = haar2d(x.float())[1:]
            energy = torch.stack(tuple(band.square().mean(dim=(1, 2, 3, 4)) for band in bands), dim=-1)
        x = F.pixel_unshuffle(x.transpose(1, 2), 2).transpose(1, 2)
        return self.blocks(x.contiguous(memory_format=torch.channels_last_3d)), energy


class CausalUpsampleBlock(nn.Module):
    def __init__(self, channels: int, out: int, time_scale: int):
        super().__init__()
        self.time_scale = time_scale
        self.refine = CausalConvBlock(channels, channels)
        self.expand = nn.Conv3d(channels, out * 4 * time_scale, 1)

    def forward(self, x: Tensor) -> Tensor:
        return _shuffle(self.expand(self.refine(x)), self.time_scale)


class CausalWaveletConvDecoder(nn.Module):
    def __init__(self, channels: int, width: int, spatial_downsample: int):
        super().__init__()
        stages = _stage_shapes(channels, width, spatial_downsample)
        self.blocks = nn.Sequential(
            *(CausalUpsampleBlock(dst, src, time_scale) for src, dst, time_scale in reversed(stages))
        )

    def forward(self, features: Tensor, output_size: tuple[int, int]) -> Tensor:
        h, w = output_size
        x = self.blocks(features.contiguous(memory_format=torch.channels_last_3d))
        return _shuffle(x, 1)[..., :h, :w]
