"""Profiles and geometry of the spatial residual pyramid."""

import math
from dataclasses import dataclass, field
from itertools import accumulate
from pathlib import Path

from .config import _model_options
from .stem import grid_size

# Each entry describes the spatial strides of the residual passes in one tier.
PROFILES = {
    "fast_f32": ((128,), (64,), (32,), (32,), (32, 32)),
    "hd_f16": ((128,), (64,), (32,), (16,)),
}


def padded_size(size: tuple[int, int]) -> tuple[int, int]:
    h, w = size
    return h + (-h % 64), w + (-w % 64)


def pyramid_size(size: tuple[int, int], stride: int) -> tuple[int, int]:
    return grid_size(*padded_size(size), stride)


@dataclass(frozen=True)
class PyramidConfig:
    profile: str = "fast_f32"
    quantizer: str = "bsq"
    quantizer_dim: int = 14
    fsq_levels: tuple[int, ...] = (8, 8, 8, 5, 5, 5)
    init_gain: float = 1.5
    beta: float = 3.0
    w_commit: float = 0.2
    w_ent: float = 0.26
    gamma: float = 3.35
    w_decorr: float = 0.42
    quant_anneal_steps: int = 100
    interleave: bool = True
    energy_thresholds: tuple[float, ...] = ()
    strides: tuple[int, ...] = field(init=False)
    pass_counts: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        if self.profile not in PROFILES:
            raise ValueError(f"profile must be one of {tuple(PROFILES)}")
        groups = PROFILES[self.profile]
        object.__setattr__(self, "strides", tuple(stride for group in groups for stride in group))
        object.__setattr__(self, "pass_counts", tuple(accumulate(map(len, groups))))
        object.__setattr__(self, "energy_thresholds", tuple(self.energy_thresholds))
        object.__setattr__(self, "fsq_levels", tuple(self.fsq_levels))
        self._validate_quantizer()
        if type(self.quant_anneal_steps) is not int or self.quant_anneal_steps < 0:
            raise ValueError("quant_anneal_steps must be a nonnegative integer")
        if self.energy_thresholds and len(self.energy_thresholds) != self.max_tier:
            raise ValueError("provide one energy threshold per tier except the last")
        if any(not 0 <= value < math.inf for value in self.energy_thresholds):
            raise ValueError("energy thresholds must be finite and nonnegative")

    def _validate_quantizer(self) -> None:
        if self.quantizer not in ("bsq", "fsq"):
            raise ValueError("quantizer must be bsq or fsq")
        if not 0 < self.init_gain < math.inf or not 0 < self.beta < math.inf:
            raise ValueError("init_gain and beta must be finite and positive")
        if any(not 0 <= value < math.inf for value in (self.w_commit, self.w_ent, self.gamma, self.w_decorr)):
            raise ValueError("BSQ loss weights must be finite and nonnegative")

    @property
    def max_tier(self) -> int:
        return len(self.pass_counts) - 1

    def require_tier(self, tier: int) -> int:
        if type(tier) is not int or not 0 <= tier <= self.max_tier:
            raise ValueError(f"tier must be an integer in [0, {self.max_tier}]")
        return tier

    def alpha(self, step: int) -> float:
        return min(1.0, step / self.quant_anneal_steps) if self.quant_anneal_steps else 1.0

    def _pass_sizes(self, output_size: tuple[int, int]) -> tuple[int, ...]:
        return tuple(math.prod(pyramid_size(output_size, stride)) for stride in self.strides)

    def token_counts(self, output_size: tuple[int, int]) -> tuple[int, ...]:
        offsets = tuple(accumulate(self._pass_sizes(output_size)))
        return tuple(offsets[count - 1] for count in self.pass_counts)

    def prefix_sizes(self, output_size: tuple[int, int], tokens: int) -> tuple[int, ...]:
        """Split a valid transport prefix across its retained residual passes."""
        if type(tokens) is not int or tokens < 1:
            raise ValueError("token count must be a positive integer")
        remaining = tokens
        retained = []
        for size in self._pass_sizes(output_size):
            count = min(size, remaining)
            retained.append(count)
            remaining -= count
            if remaining == 0:
                break
        if remaining or not self._valid_prefix(retained, output_size, tokens):
            raise ValueError("code count must be a configured tier or an interleaved F32 prefix")
        return tuple(retained)

    def _valid_prefix(self, retained: list[int], size: tuple[int, int], tokens: int) -> bool:
        if self.interleave and self.strides[len(retained) - 1] == 32:
            return True
        return tokens in self.token_counts(size)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PyramidConfig":
        config = _model_options(path, required_type=False)
        if config.pop("arch", None) != "v2_pyr_adaptok":
            raise ValueError("expected arch: v2_pyr_adaptok")
        return cls(**config)
