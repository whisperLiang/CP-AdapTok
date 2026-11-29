"""Shared progressive optimization step for the overfit gate and v2 short training."""

import random
from dataclasses import dataclass

import torch
from torch import Tensor

from .losses import PyramidProgressiveLoss
from .pyramid import PyrAdapTok
from .pyramid_quantization import CodeDiagnostics
from .stem import BLOCK_FRAMES


@dataclass(frozen=True)
class StepResult:
    loss: float
    grad_norm: float
    intermediate_tiers: tuple[int, ...]
    diagnostics: tuple[tuple[CodeDiagnostics, ...], ...]


def train_step(
    model: PyrAdapTok,
    loss_fn: PyramidProgressiveLoss,
    optimizer: torch.optim.Optimizer,
    clip: Tensor,
    step: int,
    rng: random.Random,
    *,
    diagnostics: bool = False,
    bf16: bool = True,
) -> StepResult:
    targets = clip.split(BLOCK_FRAMES, dim=2)
    tiers = tuple(rng.randrange(model.config.max_tier) for _ in targets)
    alpha = model.config.alpha(step)
    outputs = model.progressive_blocks(clip, tiers, alpha=alpha, diagnostics=diagnostics)
    optimizer.zero_grad(set_to_none=True)
    total = clip.new_zeros((), dtype=torch.float32)
    stats = []
    for target in targets:
        with torch.autocast(clip.device.type, dtype=torch.bfloat16, enabled=bf16):
            output = next(outputs)
            loss = loss_fn(output, target, step=step) * (target.size(2) / clip.size(2))
        loss.backward()
        total += loss.detach()
        if diagnostics:
            stats.append(output.diagnostics)
        del output, loss
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    if not bool(total.isfinite()):
        raise RuntimeError(f"nonfinite loss at step {step + 1}")
    optimizer.step()
    return StepResult(float(total), float(grad), tiers, tuple(stats))
