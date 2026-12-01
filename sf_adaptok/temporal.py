"""Prediction and motion fusion from the locked Base-Anchor reference."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .layers import CausalConvNeXt


def _align_ref_size(ref: Tensor, size: tuple[int, int]) -> Tensor:
    if ref.shape[-2:] == size:
        return ref
    return F.interpolate(ref.float(), size=size, mode="bilinear", align_corners=False).to(ref.dtype)


class BaseAnchorTemporalPrior(nn.Module):
    """Predicts pre-bottleneck F8 feature prior solely from the locked K_base reference."""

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
    """Warps and fuses the previous block's K_base F8 feature without drift across truncations."""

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
