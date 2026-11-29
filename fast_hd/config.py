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


def _require_positive_int(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _model_options(path: str | Path, *, required_type: bool = True) -> dict:
    config = yaml.safe_load(Path(path).read_text())
    default = None if required_type else "fast_hd_adaptok"
    if not isinstance(config, dict) or config.pop("model_type", default) != "fast_hd_adaptok":
        raise ValueError("expected model_type: fast_hd_adaptok")
    return config


def _resolve_tiers(group_size: int, tiers: tuple[int, ...], maximum: int | None) -> tuple[int, ...]:
    _require_positive_int(group_size, "group_size")
    if maximum is None:
        maximum = tiers[-1] if tiers else 1024
    _require_positive_int(maximum, "max_tokens_per_block")
    if maximum % group_size:
        raise ValueError("max_tokens_per_block must be a multiple of group_size")
    resolved = tuple(tiers) if tiers else _default_tiers(group_size, maximum)
    validate_tiers(resolved, group_size)
    if resolved[-1] != maximum:
        raise ValueError("last tier must equal max_tokens_per_block")
    return resolved


@dataclass(frozen=True)
class FastHDConfig:
    spatial_downsample: int = 32
    width: int = 128
    heads: int = 4
    depth: int = 2
    decoder_depth: int = 6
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
        tiers = _resolve_tiers(self.group_size, self.tiers, self.max_tokens_per_block)
        object.__setattr__(self, "tiers", tiers)
        object.__setattr__(self, "max_tokens_per_block", tiers[-1])
        object.__setattr__(self, "fsq_levels", tuple(self.fsq_levels))

    def _validate_architecture(self) -> None:
        for name in (
            "spatial_downsample",
            "width",
            "heads",
            "depth",
            "decoder_depth",
            "window_size",
            "max_window_blocks",
        ):
            _require_positive_int(getattr(self, name), name)
        if self.spatial_downsample not in (16, 32):
            raise ValueError("spatial_downsample must be 16 or 32")
        if self.width % (4 * self.heads):
            raise ValueError("width must be a multiple of 4 * heads")
        if self.quantizer not in ("fsq", "bsq", "vq"):
            raise ValueError("quantizer must be fsq, bsq or vq")
        if not 0 <= self.router_rate_penalty < math.inf:
            raise ValueError("router_rate_penalty must be finite and nonnegative")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "FastHDConfig":
        return cls(**_model_options(path))

    def require_tier(self, tier: int) -> int:
        if type(tier) is not int or tier not in self.tiers:
            raise ValueError(f"active tokens must be a configured tier in {self.tiers}")
        return tier
