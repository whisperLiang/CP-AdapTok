"""Configuration and lattice geometry for SF-AdapTok v5 (Seamless Foundation + Spatiotemporal Detail)."""

from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_PRETRAINED_CHECKPOINT = (
    "checkpoints/original_adaptok_official/"
    "c514b22615a140c06f4c9792e93cbef9e5c79f32/model.safetensors"
)


def sf_padded_pixel_size(output_size: tuple[int, int], tile_pixels: int = 128) -> tuple[int, int]:
    """Pad (H, W) up to an integer multiple of tile_pixels (128 -> 1152x1920 for 1080p)."""
    h, w = output_size
    if h < 1 or w < 1:
        raise ValueError(f"invalid spatial output_size: {output_size!r}")
    hp = -(-h // tile_pixels) * tile_pixels
    wp = -(-w // tile_pixels) * tile_pixels
    return hp, wp


@dataclass(frozen=True)
class SFAdapTokConfig:
    model_type: str = "fast_hd_adaptok"
    arch: str = "v5_sf_adaptok"
    pretrained_checkpoint: str | None = DEFAULT_PRETRAINED_CHECKPOINT

    # Pretrained Foundation ViT-B geometry (128x128x4 tile = 16x16 F8 grid)
    tile_pixels: int = 128
    patch_size: int = 8
    temporal_patch_size: int = 4
    vit_dim: int = 768
    vit_depth: int = 12
    vit_heads: int = 12
    vq_dim: int = 16
    codebook_size: int = 8192
    lora_rank: int = 16
    lora_alpha: float = 16.0
    unfreeze_top_vit_blocks: int = 2

    # Full-frame high-frequency stem & seamless multi-scale synthesis widths
    width_f8: int = 256
    width_f4: int = 160
    width_f2: int = 64
    seamless_heads: int = 8
    pre_context_depth: int = 2
    dec_fusion_depth: int = 4

    # Stage-B causal 1D F8(T=2) spatiotemporal residual bottleneck
    stage_b_dim: int = 256
    stage_b_depth: int = 4
    stage_b_heads: int = 8
    simvq_init_gain: float = 1.5
    simvq_w_commit: float = 0.25
    simvq_w_ent: float = 0.08
    simvq_gamma: float = 2.0
    quant_anneal_steps: int = 80

    # Unified 13-bit token schedule per 128x128x4 window (135 windows at 1080p):
    # Stage A: 1..256 (Foundation) | Stage B1: +256 F8_mean (512) | Stage B2: +256 F8_diff (768)
    slice_tokens: int = 16
    foundation_tokens_per_window: int = 256
    tier_tokens_per_window: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 768)

    def __post_init__(self) -> None:
        if self.arch != "v5_sf_adaptok":
            raise ValueError(f"SFAdapTokConfig requires arch='v5_sf_adaptok', got {self.arch!r}")
        if self.tile_pixels % (2 * self.patch_size) != 0:
            raise ValueError("tile_pixels must be divisible by 2 * patch_size for shift=win/2 fusion")
        if self.temporal_patch_size != 4:
            raise ValueError("SFAdapTokConfig operates on 4-frame streaming blocks")
        if self.vit_dim % self.vit_heads or (self.vit_dim // self.vit_heads) % 4:
            raise ValueError("vit_dim must be divisible by vit_heads with head_dim divisible by 4")
        if self.width_f8 % self.seamless_heads or (self.width_f8 // self.seamless_heads) % 4:
            raise ValueError("width_f8 must be divisible by seamless_heads with head_dim divisible by 4")
        if self.stage_b_dim % self.stage_b_heads:
            raise ValueError("stage_b_dim must be divisible by stage_b_heads")
        tiers = tuple(self.tier_tokens_per_window)
        if len(tiers) < 2 or any(a >= b for a, b in zip(tiers, tiers[1:])):
            raise ValueError("tier_tokens_per_window must have >= 2 strictly increasing counts")
        if any(t < self.slice_tokens or t % self.slice_tokens for t in tiers):
            raise ValueError("every tier must be a positive multiple of slice_tokens")
        if self.foundation_tokens_per_window not in tiers:
            raise ValueError("foundation_tokens_per_window must appear as an exact tier boundary")
        object.__setattr__(self, "tier_tokens_per_window", tiers)

    @property
    def f8_window_size(self) -> int:
        return self.tile_pixels // self.patch_size

    @property
    def patches_per_window(self) -> int:
        return self.f8_window_size * self.f8_window_size

    @property
    def detail_tokens_per_window(self) -> int:
        return max(0, self.max_tokens_per_window - self.foundation_tokens_per_window)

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
        hp, wp = sf_padded_pixel_size(output_size, self.tile_pixels)
        return hp // self.tile_pixels, wp // self.tile_pixels

    def f8_grid_size(self, output_size: tuple[int, int]) -> tuple[int, int]:
        gh, gw = self.window_grid(output_size)
        return gh * self.f8_window_size, gw * self.f8_window_size

    def num_windows(self, output_size: tuple[int, int]) -> int:
        gh, gw = self.window_grid(output_size)
        return gh * gw

    def token_counts(self, output_size: tuple[int, int]) -> tuple[int, ...]:
        windows = self.num_windows(output_size)
        return tuple(windows * k for k in self.tier_tokens_per_window)

    def alpha(self, step: int) -> float:
        if self.quant_anneal_steps == 0:
            return 1.0
        return min(1.0, max(0.0, step / self.quant_anneal_steps))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SFAdapTokConfig":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        if "tier_tokens_per_window" in raw:
            raw["tier_tokens_per_window"] = tuple(raw["tier_tokens_per_window"])
        return cls(**raw)


__all__ = ["DEFAULT_PRETRAINED_CHECKPOINT", "SFAdapTokConfig", "sf_padded_pixel_size"]
