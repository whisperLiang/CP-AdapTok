"""Backend geometry, reference cuts and verified checkpoint profiles."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from typing import Final

from pht_tok.bitstream import NATIVE_FRAMES as NATIVE_FRAMES
from pht_tok.bitstream import QP_RANGE as QP_RANGE
from pht_tok.bitstream import Mode
from pht_tok.integrity import file_chunks

DEFAULT_REFERENCE_LAYERS: Final = {("ld", 8): 5, ("ld", 16): 10, ("hts", 8): 4, ("hts", 16): 8}
PROFILES: Final = ("psnr", "perceptual")
SKIP_THRESHOLD: Final = 0.15
RESET_INTERVAL: Final = 128
EVALUATION_QPS: Final = (16, 32, 48, 63)


def mode_for(backend: str, layers: int) -> Mode:
    for mode in Mode:
        if not mode.is_intra and mode.backend == backend and mode.layers == layers:
            return mode
    raise ValueError("layer counts are 8 or 16 for LD and HT-S")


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
            reference = DEFAULT_REFERENCE_LAYERS[backend, mode.layers]
        if type(reference) is not int or not 1 <= reference <= mode.layers:
            raise ValueError("reference_layers must select a legal prefix")
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "layers", mode.layers)
        object.__setattr__(self, "profile", profile)
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "reference_layers", reference)


def profile_hashes(backend: str, profile: str) -> dict[str, str]:
    catalog = json.loads(files("pht_tok").joinpath("profiles.json").read_text(encoding="utf-8"))
    return catalog["image"] | catalog["profiles"][profile][backend]


def checkpoint_filenames(backend: str) -> tuple[str, str]:
    return "cvpr2026_image.pth.tar", f"cvpr2026_video_{backend}.pth.tar"


def _checkpoint_path(checkpoint: Path, backend: str, profile: str | None) -> tuple[Path, dict[str, str]]:
    is_file = checkpoint.is_file()
    expected = {} if profile is None else profile_hashes(backend, profile)
    if is_file and profile is not None and checkpoint.name not in expected:
        raise ValueError(f"checkpoint profile {profile} does not use {checkpoint.name}")
    return (checkpoint.parent if is_file else checkpoint), expected


def _scan_checkpoint(path: Path, expected: str | None, backend: str, profile: str | None,
                     update_model: Callable[[bytes], None] | None = None) -> None:
    message = f"checkpoint profile {profile} requires the frozen {backend} digest for {path}"
    if expected is not None and not path.is_file():
        raise ValueError(f"{message} (checkpoint is missing)")
    digest = None if expected is None else sha256()
    for chunk in file_chunks(path):
        if digest is not None:
            digest.update(chunk)
        if update_model is not None:
            update_model(chunk)
    if digest is not None and digest.hexdigest() != expected:
        raise ValueError(f"{message} (SHA256 mismatch)")


def checkpoint_directory(checkpoint: Path, backend: str, profile: str | None) -> Path:
    directory, expected = _checkpoint_path(checkpoint, backend, profile)
    for filename, digest in expected.items():
        _scan_checkpoint(directory / filename, digest, backend, profile)
    return directory


def _model_identifier(directory: Path, skip: float, backend: str, profile: str | None,
                      expected: dict[str, str]) -> bytes:
    variant = b"PHT1/HTS" if backend == "hts" else b"PHT2/LD"
    digest = sha256(variant + b"/cbdae87a/" + str(skip).encode())
    for name in checkpoint_filenames(backend):
        expected_digest = None if profile is None else expected[name]
        _scan_checkpoint(directory / name, expected_digest, backend, profile, digest.update)
    return digest.digest()[:8]


def model_identifier(weights: Path, skip: float, backend: str = "hts") -> bytes:
    return _model_identifier(weights, skip, backend, None, {})


def resolve_checkpoint(checkpoint: Path, backend: str, profile: str | None, skip: float) -> tuple[Path, bytes]:
    directory, expected = _checkpoint_path(checkpoint, backend, profile)
    return directory, _model_identifier(directory, skip, backend, profile, expected)
