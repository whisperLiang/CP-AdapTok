"""Configuration and lattice geometry for Win-AdapTok (v3 windowed 1D-Matryoshka codec)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

STRIDE = 16
QuantizerKind = Literal["bsq", "simvq"]


def padded_grid_size(size: tuple[int, int], window_size: int = 12) -> tuple[int, int]:
    """F16 grid dimensions padded on bottom/right so macro-windows tile without remainder."""
    h, w = size
    if h < 1 or w < 1 or window_size < 2 or window_size % 2:
        raise ValueError("expected positive image dimensions and an even window_size >= 2")
    unit = STRIDE * window_size
    hp = -(-h // unit) * unit
    wp = -(-w // unit) * unit
    return hp // STRIDE, wp // STRIDE


def padded_pixel_size(size: tuple[int, int], window_size: int = 12) -> tuple[int, int]:
    h16, w16 = padded_grid_size(size, window_size)
    return h16 * STRIDE, w16 * STRIDE


@dataclass(frozen=True)
class WinAdapTokConfig:
    model_type: str = "fast_hd_adaptok"
    arch: str = "v3_win_adaptok"
    width: int = 256
    heads: int = 8
    window_size: int = 12
    slice_tokens: int = 4
    tier_tokens_per_window: tuple[int, ...] = (4, 16, 52, 124, 268)
    enc_fusion_depth: int = 2
    enc_latent_depth: int = 3
    dec_latent_depth: int = 3
    dec_fusion_depth: int = 2
    decoder_blocks_per_stage: int = 1
    use_f2_refiner: bool = False
    quantizer: QuantizerKind = "bsq"
    quantizer_dim: int = 14
    simvq_codebook_size: int = 16384
    init_gain: float = 1.5
    beta: float = 2.0
    w_commit: float = 0.1
    w_ent: float = 0.1
    gamma: float = 2.0
    w_decorr: float = 0.15
    quant_anneal_steps: int = 100

    def __post_init__(self) -> None:
        if self.arch != "v3_win_adaptok":
            raise ValueError(f"WinAdapTokConfig requires arch='v3_win_adaptok', got {self.arch!r}")
        if self.window_size < 4 or self.window_size % 2:
            raise ValueError("window_size must be an even integer >= 4")
        if self.width < 32 or self.heads < 1 or self.width % self.heads or (self.width // self.heads) % 4:
            raise ValueError("width must be >= 32, divisible by heads, with head_dim divisible by 4")
        if min(self.enc_fusion_depth, self.enc_latent_depth, self.dec_latent_depth, self.dec_fusion_depth) < 1:
            raise ValueError("encoder and decoder depths must be positive")
        if self.slice_tokens < 1:
            raise ValueError("slice_tokens must be positive")
        tiers = tuple(self.tier_tokens_per_window)
        if len(tiers) < 2 or any(a >= b for a, b in zip(tiers, tiers[1:])):
            raise ValueError("tier_tokens_per_window must contain at least two strictly increasing counts")
        if any(t < self.slice_tokens or t % self.slice_tokens for t in tiers):
            raise ValueError("every tier in tier_tokens_per_window must be a positive multiple of slice_tokens")
        if tiers[-1] > 4 * self.window_size * self.window_size:
            raise ValueError("max tier per window cannot exceed 4 * window_size * window_size")
        if self.decoder_blocks_per_stage < 1:
            raise ValueError("decoder_blocks_per_stage must be positive")
        object.__setattr__(self, "tier_tokens_per_window", tiers)
        if self.quantizer not in ("bsq", "simvq"):
            raise ValueError(f"unsupported quantizer: {self.quantizer!r}")
        if self.quantizer == "bsq" and not 2 <= self.quantizer_dim <= 30:
            raise ValueError("BSQ quantizer_dim must be in [2, 30]")
        if self.quantizer == "simvq" and (self.quantizer_dim < 4 or self.simvq_codebook_size < 16):
            raise ValueError("SimVQ requires quantizer_dim >= 4 and simvq_codebook_size >= 16")
        if self.init_gain <= 0 or self.beta <= 0 or self.quant_anneal_steps < 0:
            raise ValueError("init_gain and beta must be positive and quant_anneal_steps nonnegative")
        if min(self.w_commit, self.w_ent, self.gamma, self.w_decorr) < 0:
            raise ValueError("quantization regularization weights must be nonnegative")

    @property
    def base_tokens_per_window(self) -> int:
        return self.tier_tokens_per_window[0]

    @property
    def max_tokens_per_window(self) -> int:
        return self.tier_tokens_per_window[-1]

    @property
    def max_slices_per_window(self) -> int:
        return self.max_tokens_per_window // self.slice_tokens

    @property
    def max_tier(self) -> int:
        return len(self.tier_tokens_per_window) - 1

    def require_tier(self, tier: int) -> int:
        if type(tier) is not int or not 0 <= tier <= self.max_tier:
            raise ValueError(f"tier must be an int in [0, {self.max_tier}], got {tier!r}")
        return tier

    def window_grid(self, output_size: tuple[int, int]) -> tuple[int, int]:
        h16, w16 = padded_grid_size(output_size, self.window_size)
        return h16 // self.window_size, w16 // self.window_size

    def num_windows(self, output_size: tuple[int, int]) -> int:
        gh, gw = self.window_grid(output_size)
        return gh * gw

    def base_tokens(self, output_size: tuple[int, int]) -> int:
        return self.num_windows(output_size) * self.base_tokens_per_window

    def max_tokens(self, output_size: tuple[int, int]) -> int:
        return self.num_windows(output_size) * self.max_tokens_per_window

    def token_counts(self, output_size: tuple[int, int]) -> tuple[int, ...]:
        windows = self.num_windows(output_size)
        return tuple(windows * k for k in self.tier_tokens_per_window)

    def alpha(self, step: int) -> float:
        if self.quant_anneal_steps == 0:
            return 1.0
        return min(1.0, max(0.0, step / self.quant_anneal_steps))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "WinAdapTokConfig":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        if "tier_tokens_per_window" in raw:
            raw["tier_tokens_per_window"] = tuple(raw["tier_tokens_per_window"])
        return cls(**raw)
