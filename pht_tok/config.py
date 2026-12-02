"""Backend geometry, coding/precision modes, reference cuts, and verified checkpoint profiles."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Final

from pht_tok.bitstream import NATIVE_FRAMES as NATIVE_FRAMES
from pht_tok.bitstream import QP_RANGE as QP_RANGE
from pht_tok.bitstream import Mode
from pht_tok.integrity import file_chunks

if TYPE_CHECKING:
    from pht_tok.drec.spec import DrecSpec

DEFAULT_REFERENCE_LAYERS: Final = {("ld", 8): 5, ("ld", 16): 10, ("hts", 8): 4, ("hts", 16): 8}
CODEC_MODES: Final = ("progressive", "native")
PRECISIONS: Final = ("fp16", "drec")
PROFILES: Final = ("psnr", "perceptual", "official")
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
    mode: Mode | None
    coding_mode: str
    precision: str

    def __init__(
        self,
        backend: str,
        layers: int | None = None,
        reference_layers: int | None = None,
        profile: str | None = None,
        *,
        coding_mode: str = "progressive",
        precision: str = "fp16",
    ) -> None:
        if backend not in NATIVE_FRAMES:
            raise ValueError("backend must be ld or hts")
        if coding_mode not in CODEC_MODES:
            raise ValueError("mode must be progressive or native")
        if precision not in PRECISIONS:
            raise ValueError("precision must be fp16 or drec")
        if profile is not None and profile not in PROFILES:
            raise ValueError("profile must be psnr, perceptual, or official")
        if coding_mode == "native":
            if layers is not None or reference_layers is not None:
                raise ValueError("layers and reference_layers apply only to progressive mode")
            resolved_mode: Mode | None = None
            resolved_layers = 1
            resolved_ref = 1
        else:
            if profile == "official":
                raise ValueError("official profile is only valid in native mode; omit profile for explicit progressive weights")
            default_layers = 16 if backend == "hts" and profile != "perceptual" else 8
            resolved_mode = mode_for(backend, default_layers if layers is None else layers)
            resolved_layers = resolved_mode.layers
            resolved_ref = DEFAULT_REFERENCE_LAYERS[backend, resolved_layers] if reference_layers is None else reference_layers
            if type(resolved_ref) is not int or not 1 <= resolved_ref <= resolved_layers:
                raise ValueError("reference_layers must select a legal prefix")
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "layers", resolved_layers)
        object.__setattr__(self, "profile", profile)
        object.__setattr__(self, "mode", resolved_mode)
        object.__setattr__(self, "reference_layers", resolved_ref)
        object.__setattr__(self, "coding_mode", coding_mode)
        object.__setattr__(self, "precision", precision)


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


def _scan_checkpoint(
    path: Path,
    expected: str | None,
    backend: str,
    profile: str | None,
    update_model: Callable[[bytes], None] | None = None,
    *,
    compute_digest: bool = False,
) -> str | None:
    message = f"checkpoint profile {profile} requires the frozen {backend} digest for {path}"
    if expected is not None and not path.is_file():
        raise ValueError(f"{message} (checkpoint is missing)")
    digest = sha256() if (expected is not None or compute_digest) else None
    for chunk in file_chunks(path):
        if digest is not None:
            digest.update(chunk)
        if update_model is not None:
            update_model(chunk)
    actual = None if digest is None else digest.hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(f"{message} (SHA256 mismatch)")
    return actual


def checkpoint_directory(checkpoint: Path, backend: str, profile: str | None) -> Path:
    directory, expected = _checkpoint_path(checkpoint, backend, profile)
    for filename, digest in expected.items():
        _scan_checkpoint(directory / filename, digest, backend, profile)
    return directory


def _scan_bundle(
    directory: Path,
    skip: float,
    backend: str,
    profile: str | None,
    expected: dict[str, str],
    *,
    compute_hashes: bool = False,
) -> tuple[bytes, tuple[str, ...]]:
    variant = b"PHT1/HTS" if backend == "hts" else b"PHT2/LD"
    digest = sha256(variant + b"/cbdae87a/" + str(skip).encode())
    hashes: list[str] = []
    for name in checkpoint_filenames(backend):
        expected_digest = None if profile is None else expected[name]
        file_sha = _scan_checkpoint(
            directory / name,
            expected_digest,
            backend,
            profile,
            digest.update,
            compute_digest=compute_hashes,
        )
        if file_sha is not None:
            hashes.append(file_sha)
    return digest.digest()[:8], tuple(hashes)


def model_identifier(weights: Path, skip: float, backend: str = "hts") -> bytes:
    base_id, _ = _scan_bundle(weights, skip, backend, None, {}, compute_hashes=False)
    return base_id


def resolve_checkpoint(checkpoint: Path, backend: str, profile: str | None, skip: float) -> tuple[Path, bytes]:
    directory, expected = _checkpoint_path(checkpoint, backend, profile)
    base_id, _ = _scan_bundle(directory, skip, backend, profile, expected, compute_hashes=False)
    return directory, base_id


def resolve_checkpoint_bundle(
    checkpoint: Path,
    backend: str,
    profile: str | None,
    skip: float,
    *,
    precision: str = "fp16",
    drec_spec: DrecSpec | None = None,
) -> tuple[Path, bytes, tuple[str, str]]:
    """Verify checkpoints in a single scan and return `(directory, model_id, (intra_sha256, video_sha256))`."""
    directory, expected = _checkpoint_path(checkpoint, backend, profile)
    base_id, hashes = _scan_bundle(directory, skip, backend, profile, expected, compute_hashes=True)
    if len(hashes) != 2:
        raise RuntimeError("expected exactly two verified checkpoint digests")
    weight_hashes = (hashes[0], hashes[1])
    if precision == "drec":
        from pht_tok.drec.packer import drec_model_identifier
        from pht_tok.drec.spec import load_drec_spec

        spec = load_drec_spec() if drec_spec is None else drec_spec
        spec.for_checkpoint(weight_hashes[0])
        spec.for_checkpoint(weight_hashes[1])
        return directory, drec_model_identifier(base_id, spec.spec_sha256), weight_hashes
    return directory, base_id, weight_hashes
