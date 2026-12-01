"""Seamless full-frame variance-equalized Haar-ConvNeXt stem, synthesis, and Base-Anchor motion fusion."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import WindowBlock
from .pyramid_backbone import (
    CausalConvNeXt,
    ChannelToSpace,
    SpaceToChannel,
    _dtype,
    inverse_haar2d,
    rgb_frames,
)
from .stem import BLOCK_FRAMES, haar2d
from .win_config import WinAdapTokConfig, padded_pixel_size

RGB4_CHANNELS = 3 * BLOCK_FRAMES
HAAR2_CHANNELS = 192  # ll16 (12) + d16 (36) + d8 (144)
D16_GAIN = 1.25
D8_GAIN = 2.5


def _align_ref_size(ref: Tensor, size: tuple[int, int]) -> Tensor:
    if ref.shape[-2:] == size:
        return ref
    return F.interpolate(ref.float(), size=size, mode="bilinear", align_corners=False).to(ref.dtype)


def _pack_balanced_haar(x_centered: Tensor, full_tree: bool) -> Tensor:
    """Pack variance-equalized 16x16, 8x8, and 4x4 Haar subbands so BSQ sees balanced energy."""
    frames_ch = x_centered.transpose(1, 2).flatten(1, 2)
    if not full_tree:
        return F.avg_pool2d(frames_ch, 16)
    x4 = F.avg_pool2d(frames_ch, 4)
    ll8, lh8, hl8, hh8 = haar2d(x4)
    d8 = F.pixel_unshuffle(torch.cat((lh8, hl8, hh8), dim=1), 2) * D8_GAIN
    ll16, lh16, hl16, hh16 = haar2d(ll8)
    d16 = torch.cat((lh16, hl16, hh16), dim=1) * D16_GAIN
    return torch.cat((ll16 * 0.25, d16, d8), dim=1)


def _unpack_balanced_haar(f16: Tensor, full_tree: bool) -> tuple[Tensor, Tensor]:
    c16 = f16[:, :RGB4_CHANNELS].to(dtype=torch.float32, memory_format=torch.channels_last)
    if not full_tree:
        c4 = F.interpolate(c16, scale_factor=4, mode="bilinear", align_corners=False)
        return c16, c4
    ll16 = c16 * 4.0
    d16 = f16[:, 12:48].float() * (1.0 / D16_GAIN)
    d8 = F.pixel_shuffle(f16[:, 48:HAAR2_CHANNELS].float() * (1.0 / D8_GAIN), 2)
    ll8 = inverse_haar2d(torch.cat((ll16, d16), dim=1).unsqueeze(2)).squeeze(2)
    c4 = inverse_haar2d(torch.cat((ll8, d8), dim=1).unsqueeze(2)).squeeze(2)
    return c16, c4.contiguous(memory_format=torch.channels_last)


class BaseAnchorTemporalPrior(nn.Module):
    """Predicts pre-bottleneck F16 feature prior solely from the locked K_base reference."""

    def __init__(self, width: int):
        super().__init__()
        self.block1 = CausalConvNeXt(width)
        self.dilated = nn.Conv2d(width, width, 3, padding=2, dilation=2, groups=width)
        self.proj = nn.Conv2d(width, width, 1, bias=False)
        self.gate = nn.Parameter(torch.tensor(-1.7))
        nn.init.normal_(self.proj.weight, std=0.005)

    def forward(self, base_ref: Tensor | None, size: tuple[int, int], dtype: torch.dtype) -> Tensor | None:
        if base_ref is None:
            return None
        ref = _align_ref_size(base_ref, size).to(dtype)
        refined = self.block1(ref.unsqueeze(2)).squeeze(2)
        context = refined + F.gelu(self.dilated(refined))
        return self.proj(context) * self.gate.sigmoid().to(dtype)


class BaseAnchorMotionFusion(nn.Module):
    """Warps and fuses the previous block's K_base F16 feature without drift across truncations."""

    def __init__(self, width: int):
        super().__init__()
        head = nn.Conv2d(128, width + 2, 3, padding=1)
        nn.init.zeros_(head.weight)
        assert head.bias is not None
        nn.init.zeros_(head.bias)
        self.estimator = nn.Sequential(
            nn.Conv2d(2 * width, 128, 3, padding=1),
            nn.GELU(),
            head,
        )
        self.fuse = nn.Conv2d(width, width, 3, padding=1)
        nn.init.normal_(self.fuse.weight, std=0.005)
        assert self.fuse.bias is not None
        nn.init.zeros_(self.fuse.bias)

    def forward(self, current: Tensor, base_ref: Tensor | None) -> Tensor:
        if base_ref is None:
            return current
        b, _, h, w = current.shape
        ref = _align_ref_size(base_ref, (h, w)).to(current.dtype)
        raw = self.estimator(torch.cat((current, ref), dim=1))
        offsets = 4.0 * raw[:, :2].float().tanh()
        gate = (raw[:, 2:] - 2.0).sigmoid()
        yy = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=current.device, dtype=torch.float32)
        xx = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=current.device, dtype=torch.float32)
        base_y, base_x = torch.meshgrid(yy, xx, indexing="ij")
        grid_x = base_x[None] + offsets[:, 0] * (2.0 / w)
        grid_y = base_y[None] + offsets[:, 1] * (2.0 / h)
        sample_grid = torch.stack((grid_x, grid_y), dim=-1).expand(b, -1, -1, -1)
        warped = F.grid_sample(
            ref.float(), sample_grid, mode="bilinear", padding_mode="border", align_corners=False,
        ).to(current.dtype)
        return current + gate * self.fuse(warped - current)


class SeamlessWaveletStem(nn.Module):
    """Full-frame variance-equalized Haar + ConvNeXt encoder with cross-window shifted attention."""

    def __init__(self, config: WinAdapTokConfig):
        super().__init__()
        self.window_size = config.window_size
        self.full_tree = config.width >= 224
        self.anchor_ch = HAAR2_CHANNELS if self.full_tree else RGB4_CHANNELS
        self.down4 = SpaceToChannel(12, 80, time=2)
        self.down8 = SpaceToChannel(80, 160, time=2)
        self.down16 = SpaceToChannel(160, config.width, time=1)
        self.fusion = nn.ModuleList(
            WindowBlock(config.width, config.heads, config.window_size, shift=bool(i % 2))
            for i in range(config.enc_fusion_depth)
        )
        self.fusion_scale = nn.Parameter(torch.full((config.width,), 0.15))

    def forward(self, x: Tensor) -> Tensor:
        t, h, w = x.shape[-3:]
        dtype = _dtype(x, self.down4.project.weight)
        x = x.to(dtype) - 0.5
        hp, wp = padded_pixel_size((h, w), self.window_size)
        if (t, h, w) != (BLOCK_FRAMES, hp, wp):
            x = F.pad(x, (0, wp - w, 0, hp - h, BLOCK_FRAMES - t, 0), mode="replicate")
        bands = torch.cat(haar2d(x), dim=1)
        f16 = self.down16(self.down8(self.down4(bands))).squeeze(2)
        grid = f16.permute(0, 2, 3, 1)
        ctx = grid
        for block in self.fusion:
            ctx = block(ctx)
        fused = (grid + (ctx - grid) * self.fusion_scale.to(dtype)).permute(0, 3, 1, 2)
        haar_anchor = _pack_balanced_haar(x, self.full_tree).to(dtype)
        return torch.cat((haar_anchor, fused[:, self.anchor_ch :]), dim=1).contiguous()


class _SubpixelDetailDictionary(nn.Module):
    """Translation-equivariant shared dictionary synthesizing sharp sub-pixel textures."""

    def __init__(self, in_ch: int, scale: int, dict_size: int = 48):
        super().__init__()
        self.scale = scale
        patch_ch = 3 * scale * scale
        self.selector = nn.Conv2d(in_ch, BLOCK_FRAMES * dict_size, 3, padding=1, bias=False)
        self.dictionary = nn.Parameter(torch.randn(dict_size, patch_ch) * 0.004)
        self.direct = nn.Conv2d(in_ch, RGB4_CHANNELS * scale * scale, 1, bias=False)
        nn.init.normal_(self.direct.weight, std=0.002)

    def forward(self, feat: Tensor) -> Tensor:
        b, _, h, w = feat.shape
        weights = self.selector(feat).reshape(b, BLOCK_FRAMES, -1, h, w)
        weights = F.normalize(weights.float(), dim=2, eps=1e-4).to(feat.dtype)
        composed = torch.einsum("btkhw,kc->btchw", weights, self.dictionary.to(feat.dtype)).reshape(
            b, RGB4_CHANNELS * self.scale * self.scale, h, w,
        )
        return F.pixel_shuffle(self.direct(feat) + 6.0 * composed, self.scale)


class _F2WaveletRefiner(nn.Module):
    """Lightweight zero-initialized residual refiner on F2 (H/2, W/2) Haar subbands."""

    def __init__(self, channels: int = 12, hidden: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, hidden, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden, channels, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        assert self.conv2.bias is not None
        nn.init.zeros_(self.conv2.bias)

    def forward(self, subbands: Tensor) -> Tensor:
        b, c, t, h, w = subbands.shape
        flat = (
            subbands.permute(0, 2, 1, 3, 4)
            .reshape(b * t, c, h, w)
            .contiguous(memory_format=torch.channels_last)
        )
        delta = self.conv2(F.gelu(self.conv1(flat)))
        return subbands + delta.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)


class SeamlessWaveletDecoder(nn.Module):
    """Cross-window shifted fusion + 2-level Haar inversion + translation-equivariant sub-pixel synthesis."""

    def __init__(self, config: WinAdapTokConfig):
        super().__init__()
        width = config.width
        self.full_tree = width >= 224
        self.fusion = nn.ModuleList(
            WindowBlock(width, config.heads, config.window_size, shift=bool(i % 2))
            for i in range(config.dec_fusion_depth)
        )
        self.fusion_scale = nn.Parameter(torch.full((width,), 0.15))
        self.up8 = ChannelToSpace(width, 160, time=1)
        self.refine8 = CausalConvNeXt(160)
        extra_blocks = config.decoder_blocks_per_stage - 1
        self.refine8_extra = nn.ModuleList(CausalConvNeXt(160) for _ in range(extra_blocks))
        self.detail8_to_4 = _SubpixelDetailDictionary(160, scale=2, dict_size=48)
        self.up4 = ChannelToSpace(160, 80, time=2)
        self.refine4 = CausalConvNeXt(80)
        self.refine4_extra = nn.ModuleList(CausalConvNeXt(80) for _ in range(extra_blocks))
        self.up2 = ChannelToSpace(80, 12, time=2, initialize_detail=True)
        if config.use_f2_refiner:
            with torch.no_grad():
                self.up2.skip_gain.fill_(0.25)
        self.f2_refiner: _F2WaveletRefiner | None = (
            _F2WaveletRefiner(12, 32) if config.use_f2_refiner else None
        )

    def forward(
        self,
        grid16: Tensor,
        output_size: tuple[int, int],
        frames: int,
        *,
        return_previews: bool = False,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        base = grid16.permute(0, 2, 3, 1)
        ctx = base
        for block in self.fusion:
            ctx = block(ctx)
        f16 = (base + (ctx - base) * self.fusion_scale.to(grid16.dtype)).permute(0, 3, 1, 2).contiguous()
        del base, ctx

        c16, c4 = _unpack_balanced_haar(f16, self.full_tree)
        x8 = self.refine8(self.up8(f16.unsqueeze(2)))
        for block in self.refine8_extra:
            x8 = block(x8)
        del f16
        c4 = c4 + self.detail8_to_4(x8.squeeze(2)).to(dtype=torch.float32)

        x4 = self.refine4(self.up4(x8))
        for block in self.refine4_extra:
            x4 = block(x4)
        del x8
        subbands = self.up2(x4)
        del x4
        if self.f2_refiner is not None:
            subbands = self.f2_refiner(subbands)
        details = inverse_haar2d(subbands)
        del subbands

        previews = (0.5 + rgb_frames(c16), 0.5 + rgb_frames(c4)) if return_previews else None
        del c16
        base_rgb = F.interpolate(
            c4.contiguous(memory_format=torch.channels_last),
            scale_factor=4,
            mode="bilinear",
            align_corners=False,
        )
        del c4
        h, w = output_size
        video = 0.5 + rgb_frames(base_rgb) + details
        return video[:, :, -frames:, :h, :w], previews
