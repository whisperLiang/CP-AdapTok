"""Tier-aware reconstruction and distortion supervision for both budget allocators."""

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .model import EncodedBlock, FastHDOutput
from .stem import haar2d


def _load_lpips() -> nn.Module:
    try:
        import lpips
    except ImportError as exc:
        raise ImportError("install cp-adaptok[eval] to enable LPIPS") from exc
    return lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False)


def _lpips_frames(x: Tensor, max_side: int) -> Tensor:
    frames = x.transpose(1, 2).flatten(0, 1).float()
    h, w = frames.shape[-2:]
    scale = min(1.0, max_side / max(h, w))
    size = (max(32, round(h * scale)), max(32, round(w * scale)))
    if size != (h, w):
        return F.interpolate(frames, size=size, mode="bilinear", align_corners=False, antialias=True)
    return frames


class _PerceptualLoss(nn.Module):
    def __init__(self, lpips_weight: float):
        super().__init__()
        self.perceptual = _load_lpips() if lpips_weight else None
        self.lpips_weight = lpips_weight

    def train(self, mode: bool = True) -> "_PerceptualLoss":
        super().train(mode)
        if self.perceptual is not None:
            self.perceptual.eval()
        return self


class MatryoshkaSpectralLoss(_PerceptualLoss):
    def __init__(
        self,
        *,
        lpips_weight: float = 0.1,
        lpips_max_side: int = 256,
        allocator_weight: float = 0.1,
        patchgan_loss: Callable[[Tensor, Tensor], Tensor] | None = None,
    ):
        if lpips_weight < 0 or lpips_max_side < 32 or allocator_weight < 0:
            raise ValueError("weights must be nonnegative and lpips_max_side must be at least 32")
        super().__init__(lpips_weight)
        self.lpips_max_side = lpips_max_side
        self.allocator_weight = allocator_weight
        self.patchgan_loss = patchgan_loss

    def _detail_loss(
        self, residual: Tensor, prediction: Tensor, target: Tensor, bands: tuple[Tensor, ...]
    ) -> Tensor:
        detail = torch.stack(tuple(band.abs().mean() for band in bands)).mean()
        loss = residual.abs().mean() + 0.25 * detail
        if self.perceptual is not None:
            predicted_frames = _lpips_frames(prediction, self.lpips_max_side)
            target_frames = _lpips_frames(target, self.lpips_max_side)
            with torch.autocast(prediction.device.type, enabled=False):
                loss = (
                    loss
                    + self.lpips_weight
                    * self.perceptual(
                        predicted_frames,
                        target_frames,
                        normalize=True,
                    ).mean()
                )
        if self.patchgan_loss is not None:
            loss = loss + self.patchgan_loss(prediction, target)
        return loss

    def _block_loss(self, block: EncodedBlock, prediction: Tensor, target: Tensor) -> Tensor:
        residual = prediction.float() - target.float()
        # By linearity, this is the bandwise difference of the target and reconstruction transforms.
        ll, *details = haar2d(residual)
        low = ll.abs().mean()
        if block.num_tokens <= 128:
            image = 2 * low
            if block.frames > 1:
                image = image + 0.5 * ll.diff(dim=2).abs().mean()
        else:
            image = low + self._detail_loss(residual, prediction, target, tuple(details))
        distortion = residual.detach().abs().mean(dim=(1, 2, 3, 4))
        supervision = image.new_zeros(())
        for estimate in (block.router_distortion, block.tier_distortions):
            if estimate is not None:
                supervision = supervision + F.smooth_l1_loss(estimate.reshape(-1).float(), distortion)
        return image + block.quantization_loss + self.allocator_weight * supervision

    def forward(self, output: FastHDOutput, target: Tensor) -> Tensor:
        prediction = output.reconstruction
        if prediction.shape != target.shape:
            raise ValueError("target must match the reconstructed video")
        frame_counts = [block.frames for block in output.blocks]
        losses = (
            block.frames * self._block_loss(block, x, y)
            for block, x, y in zip(
                output.blocks,
                prediction.split(frame_counts, dim=2),
                target.split(frame_counts, dim=2),
                strict=True,
            )
        )
        return torch.stack(tuple(losses)).sum() / target.size(2)
