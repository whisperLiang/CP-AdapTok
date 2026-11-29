"""Online CNN routing and the Scorer + IPAL objective over discrete prefix tiers."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class RouterState:
    """One pooled CNN descriptor per video in the batch."""

    previous: Tensor | None = None


class TemporalTierRouter(nn.Module):
    rate: Tensor

    def __init__(self, width: int, tiers: tuple[int, ...], rate_penalty: float):
        super().__init__()
        self.tiers = tiers
        self.rate_penalty = rate_penalty
        self.register_buffer("rate", torch.tensor(tiers) / tiers[-1], persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(width + 3, width // 2), nn.SiLU(), nn.Linear(width // 2, len(tiers))
        )

    def forward(self, current: Tensor, previous: Tensor | None, haar_energy: Tensor) -> Tensor:
        # Pooling commutes with the temporal subtraction. Keep no previous visual grid.
        delta = current if previous is None else current - previous
        descriptor = torch.cat((delta, haar_energy.to(delta.dtype)), dim=-1)
        return F.softplus(self.mlp(descriptor))

    def choose(self, distortion: Tensor) -> int:
        preferred = (distortion.float() + self.rate_penalty * self.rate.float()).argmin(dim=-1)
        return self.tiers[int(preferred.max().item())]


class TierScorer(nn.Module):
    def __init__(self, width: int, code_dim: int, max_tokens: int):
        super().__init__()
        self.max_tokens = max_tokens
        self.mlp = nn.Sequential(
            nn.Linear(width + code_dim + 1, width // 2), nn.SiLU(), nn.Linear(width // 2, 1)
        )

    def forward(self, continuous: Tensor, quantized: Tensor, tiers: tuple[int, ...]) -> Tensor:
        features = torch.cat((continuous.detach(), quantized.detach()), dim=-1)
        sizes = torch.tensor(tiers, device=features.device)
        totals = features.float().cumsum(dim=1).index_select(1, sizes - 1)
        sizes = sizes[None, :, None].expand(features.size(0), -1, -1)
        descriptors = torch.cat((totals / sizes, sizes / self.max_tokens), dim=-1)
        return F.softplus(self.mlp(descriptors.to(features.dtype)).squeeze(-1))


def validate_tiers(tiers: tuple[int, ...], group_size: int = 1) -> None:
    if not tiers or any(type(tier) is not int or tier <= 0 or tier % group_size for tier in tiers):
        raise ValueError("tiers must be positive integer multiples of group_size")
    if tiers != tuple(sorted(set(tiers))):
        raise ValueError("tiers must be strictly increasing")


def _best_costs(
    distortions: np.ndarray,
    steps: tuple[int, ...],
    capacity: int,
) -> tuple[np.ndarray, np.ndarray]:
    choices = np.full((len(distortions), capacity + 1), -1, dtype=np.int32)
    costs = np.full(capacity + 1, np.inf)
    costs[0] = 0
    for row, distortion in enumerate(distortions):
        updated = np.full_like(costs, np.inf)
        for column, (step, error) in enumerate(zip(steps, distortion, strict=True)):
            if step > capacity:
                break
            candidate = costs[:-step] + error
            better = candidate < updated[step:]
            updated[step:][better] = candidate[better]
            choices[row, step:][better] = column
        costs = updated
    return costs, choices


def allocate_tiers(distortions: Tensor, tiers: tuple[int, ...], total_tokens: int) -> tuple[int, ...]:
    """Minimize total predicted distortion with one valid tier per block under a token cap."""
    validate_tiers(tiers)
    if distortions.ndim != 2 or distortions.size(1) != len(tiers) or distortions.size(0) == 0:
        raise ValueError("distortions must have shape (blocks, len(tiers))")
    blocks = distortions.size(0)
    if type(total_tokens) is not int or total_tokens < blocks * tiers[0]:
        raise ValueError("token budget cannot cover the lowest tier of every block")
    scores = distortions.detach().to(device="cpu", dtype=torch.float64).numpy()
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")

    unit = math.gcd(*tiers)
    capacity = min(total_tokens, blocks * tiers[-1]) // unit
    steps = tuple(tier // unit for tier in tiers)
    costs, choices = _best_costs(scores, steps, capacity)
    remaining = int(costs.argmin())
    plan = []
    for row in reversed(choices):
        column = int(row[remaining])
        plan.append(tiers[column])
        remaining -= steps[column]
    return tuple(reversed(plan))
