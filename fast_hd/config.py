"""Configuration for the separate Fast-HD tokenizer."""

import math
from dataclasses import dataclass
from pathlib import Path

import yaml

from .routing import validate_tiers


def _default_tiers(group_size: int, maximum: int) -> tuple[int, ...]:
    tiers = []
    current = group_size
    while current < maximum:
        tiers.append(current)
        current *= 2
    return (*tiers, maximum)


@dataclass(frozen=True)
class FastHDConfig:
    spatial_downsample: int = 32
    width: int = 128
    heads: int = 4
    depth: int = 2
    window_size: int = 8
    group_size: int = 64
    max_tokens_per_block: int | None = None
    tiers: tuple[int, ...] = ()
    max_window_blocks: int = 4
    quantizer: str = "fsq"
    fsq_levels: tuple[int, ...] = (8, 8, 8, 5, 5, 5)
    quantizer_dim: int = 16
    vq_codebook_size: int = 8192
    router_rate_penalty: float = 0.15

    def __post_init__(self) -> None:
        self._validate_architecture()
        if type(self.group_size) is not int or self.group_size <= 0:
            raise ValueError("group_size must be a positive integer")
        maximum = self.max_tokens_per_block
        if maximum is None:
            maximum = self.tiers[-1] if self.tiers else 1024
        if type(maximum) is not int or maximum < self.group_size or maximum % self.group_size:
            raise ValueError("max_tokens_per_block must be a positive multiple of group_size")

        tiers = tuple(self.tiers) if self.tiers else _default_tiers(self.group_size, maximum)
        validate_tiers(tiers, self.group_size)
        if tiers[-1] != maximum:
            raise ValueError("last tier must equal max_tokens_per_block")
        object.__setattr__(self, "tiers", tiers)
        object.__setattr__(self, "max_tokens_per_block", maximum)
        object.__setattr__(self, "fsq_levels", tuple(self.fsq_levels))

    def _validate_architecture(self) -> None:
        if type(self.spatial_downsample) is not int or self.spatial_downsample not in (16, 32):
            raise ValueError("spatial_downsample must be 16 or 32")
        dimensions = (self.width, self.heads, self.depth, self.window_size)
        if any(type(size) is not int or size < 1 for size in dimensions) or self.width % (4 * self.heads):
            raise ValueError("width must be a positive multiple of 4 * heads, with positive depth and window")
        if self.quantizer not in ("fsq", "bsq", "vq"):
            raise ValueError("quantizer must be fsq, bsq or vq")
        if type(self.max_window_blocks) is not int or self.max_window_blocks < 1:
            raise ValueError("max_window_blocks must be a positive integer")
        if not math.isfinite(self.router_rate_penalty) or self.router_rate_penalty < 0:
            raise ValueError("router_rate_penalty must be finite and nonnegative")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "FastHDConfig":
        config = yaml.safe_load(Path(path).read_text())
        if not isinstance(config, dict) or config.pop("model_type", None) != "fast_hd_adaptok":
            raise ValueError("expected model_type: fast_hd_adaptok")
        return cls(**config)

    def require_tier(self, tier: int) -> int:
        if type(tier) is not int or tier not in self.tiers:
            raise ValueError(f"active tokens must be a configured tier in {self.tiers}")
        return tier
