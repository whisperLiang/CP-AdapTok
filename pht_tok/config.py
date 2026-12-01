"""Backend geometry, reference cuts and verified checkpoint profiles."""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

from common.inputs import json_at
from common.integrity import sha256_file
from common.paths import ROOT
from pht_tok.bitstream import Mode

NATIVE_FRAMES: Final = {"ld": 1, "hts": 8}
QP_RANGE: Final = range(64)
DEFAULT_REFERENCE_LAYERS: Final = {("ld", 8): 5, ("ld", 16): 10, ("hts", 8): 4, ("hts", 16): 8}
PROFILES: Final = {"psnr": "a3", "perceptual": "a4"}
SKIP_THRESHOLD: Final = 0.15
RESET_INTERVAL: Final = 128
EVALUATION_QPS: Final = (16, 32, 48, 63)


def mode_for(backend: str, layers: int) -> Mode:
    for mode in Mode:
        if not mode.is_intra and mode.name != "PRECISION" and mode.backend == backend and mode.layers == layers:
            return mode
    raise ValueError("layer counts are 8 or 16 for LD and 4, 8 or 16 for HT-S")


@dataclass(frozen=True, slots=True, init=False)
class CodecConfig:
    backend: str
    layers: int
    reference_layers: int
    profile: str | None
    mode: Mode

    def __init__(self, backend: str, layers: int | None = None,
                 reference_layers: int | None = None, profile: str | None = None) -> None:
        if backend not in NATIVE_FRAMES:
            raise ValueError("backend must be ld or hts")
        if profile is not None and profile not in PROFILES:
            raise ValueError("profile must be psnr or perceptual")
        default_layers = 16 if backend == "hts" and profile != "perceptual" else 8
        mode = mode_for(backend, default_layers if layers is None else layers)
        reference = reference_layers
        if reference is None:
            reference = DEFAULT_REFERENCE_LAYERS.get((backend, mode.layers), 2)
        if type(reference) is not int or not 1 <= reference <= mode.layers:
            raise ValueError("reference_layers must select a legal prefix")
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "layers", mode.layers)
        object.__setattr__(self, "profile", profile)
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "reference_layers", reference)


def profile_hashes(backend: str, profile: str) -> dict[str, str]:
    files = json_at(ROOT / "results/pht_tok/ordered/checkpoint_manifest.json")["bundles"][PROFILES[profile]]["files"]
    names = ("cvpr2026_image.pth.tar", f"cvpr2026_video_{backend}.pth.tar")
    return {name: files[name]["sha256"] for name in names}


def checkpoint_directory(checkpoint: Path, backend: str, profile: str | None) -> Path:
    directory = checkpoint.parent if checkpoint.is_file() else checkpoint
    if profile is None:
        return directory
    expected = profile_hashes(backend, profile)
    if checkpoint.is_file() and checkpoint.name not in expected:
        raise ValueError(f"checkpoint profile {profile} does not use {checkpoint.name}")
    for filename, digest in expected.items():
        path = directory / filename
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"checkpoint profile {profile} requires the frozen {backend} digest for {path}")
    return directory
