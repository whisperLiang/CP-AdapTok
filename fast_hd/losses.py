"""Joint coarse, mixed-tier, and full-tier supervision for Pyr-AdapTok."""

import torch
from torch import Tensor
from torch.nn import functional as F

from .loss import _lpips_frames, _PerceptualLoss
from .pyramid import PyramidSupervision
from .pyramid_config import padded_size
from .stem import haar2d


def _charbonnier(residual: Tensor) -> Tensor:
    return (residual.square() + 1e-6).sqrt().mean() - 1e-3


def _spectral(prediction: Tensor, target: Tensor, *, low: float, high: float) -> Tensor:
    residual = prediction.float() - target.float()
    ll, *details = haar2d(residual)
    return _charbonnier(residual) + low * _charbonnier(ll) + (high / 3) * sum(map(_charbonnier, details))


def _coarse_targets(target: Tensor) -> tuple[Tensor, Tensor]:
    b, c, t, h, w = target.shape
    hp, wp = padded_size((h, w))
    frames = target.transpose(1, 2).reshape(b * t, c, h, w).float()
    if (h, w) != (hp, wp):
        frames = F.pad(frames, (0, wp - w, 0, hp - h), mode="replicate")
    coarse = F.avg_pool2d(frames, 32).unflatten(0, (b, t)).transpose(1, 2)
    detail = F.avg_pool2d(frames, 4).unflatten(0, (b, t)).transpose(1, 2)
    return coarse, detail


def _preview_loss(prediction: Tensor, reference: Tensor, scale: int) -> Tensor:
    rgb = prediction.flatten(1, 2).to(dtype=torch.float32, memory_format=torch.channels_last)
    resized = F.interpolate(rgb, scale_factor=scale, mode="bilinear", align_corners=False)
    cropped = resized[..., :reference.size(-2), :reference.size(-1)]
    return _charbonnier(cropped.unflatten(1, (3, prediction.size(2))) - reference)


class PyramidProgressiveLoss(_PerceptualLoss):
    def __init__(
        self, *, lpips_weight: float = 0.05, lpips_warmup: int = 100, lpips_ramp: int = 50,
        lpips_max_side: int = 1920, coarse_weight: float = 0.35, intermediate_weight: float = 0.65,
        mse_weight: float = 4.0,
    ):
        if min(lpips_weight, coarse_weight, intermediate_weight, lpips_warmup, mse_weight) < 0:
            raise ValueError("loss weights and LPIPS warmup must be nonnegative")
        if lpips_max_side < 32 or lpips_ramp < 1:
            raise ValueError("LPIPS maximum side must be at least 32 and ramp at least one step")
        super().__init__(lpips_weight)
        self.lpips_warmup = lpips_warmup
        self.lpips_ramp = lpips_ramp
        self.lpips_max_side = lpips_max_side
        self.coarse_weight = coarse_weight
        self.intermediate_weight = intermediate_weight
        self.mse_weight = mse_weight

    def forward(self, output: PyramidSupervision, target: Tensor, *, step: int) -> Tensor:
        if output.full.shape != target.shape or output.intermediate.shape != target.shape:
            raise ValueError("target must match both reconstructed blocks")
        coarse = sum(_preview_loss(x, y, scale) for x, y, scale in zip(
            output.coarse, _coarse_targets(target), (4, 16), strict=True,
        ))
        low, high = (0.5, 0.15) if output.tier < 2 else (0.15, 0.5)
        intermediate = _spectral(output.intermediate, target, low=low, high=high)
        full = _spectral(output.full, target, low=0.15, high=0.5)
        full = full + self.mse_weight * F.mse_loss(output.full.float(), target.float())
        ramp = min(1.0, max(0.0, (step - self.lpips_warmup) / self.lpips_ramp))
        if ramp and self.perceptual is not None:
            with torch.autocast(target.device.type, enabled=False):
                prediction = _lpips_frames(output.full, self.lpips_max_side)
                reference = _lpips_frames(target, self.lpips_max_side)
                full = full + (ramp * self.lpips_weight) * self.perceptual(prediction, reference, normalize=True).mean()
        return full + self.intermediate_weight * intermediate + self.coarse_weight * coarse + output.quantization_loss
