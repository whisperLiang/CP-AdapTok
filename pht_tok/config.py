"""PHT-Tok geometry, precision, and verified checkpoint identity."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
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
CHECKPOINT_FILENAMES: Final = {
    "image": "cvpr2026_image.pth.tar", "ld": "pht_tok_ld.pth.tar", "hts": "pht_tok_hts.pth.tar",
}
PRECISIONS: Final = ("fp16", "drec")
SKIP_THRESHOLD: Final = 0.15
RESET_INTERVAL: Final = 128
EVALUATION_QPS: Final = (16, 32, 48, 63)


def mode_for(backend: str, layers: int) -> Mode:
    for mode in Mode:
        if not mode.is_intra and mode.backend == backend and type(layers) is int and mode.layers == layers:
            return mode
    raise ValueError("layer counts are 8 or 16 for LD and HT-S")


@dataclass(frozen=True, slots=True, init=False)
class CodecConfig:
    backend: str
    layers: int
    reference_layers: int
    precision: str
    mode: Mode = field(init=False)

    def __init__(
        self,
        backend: str,
        layers: int = 8,
        reference_layers: int | None = None,
        *,
        precision: str = "fp16",
    ) -> None:
        if backend not in NATIVE_FRAMES:
            raise ValueError("backend must be ld or hts")
        if precision not in PRECISIONS:
            raise ValueError("precision must be fp16 or drec")
        mode = mode_for(backend, layers)
        reference = DEFAULT_REFERENCE_LAYERS[backend, layers] if reference_layers is None else reference_layers
        if type(reference) is not int or not 1 <= reference <= layers:
            raise ValueError("reference_layers must select a legal prefix")
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "layers", mode.layers)
        object.__setattr__(self, "reference_layers", reference)
        object.__setattr__(self, "precision", precision)
        object.__setattr__(self, "mode", mode)


def official_video_filename(backend: str) -> str:
    return f"cvpr2026_video_{backend}.pth.tar"


def _validate_entry(entry: dict, role: str, filename: str, *, digest_required: bool) -> None:
    if entry.get("filename") != filename:
        raise ValueError(f"{role}: invalid checkpoint filename in manifest")
    digest = entry.get("sha256")
    if digest is None and not digest_required:
        return
    if not isinstance(digest, str) or re.fullmatch("[0-9a-f]{64}", digest) is None:
        raise ValueError(f"{role}: manifest requires a SHA256 digest")


def load_manifest() -> dict:
    manifest = json.loads(files("pht_tok").joinpath("manifest.json").read_bytes())
    header = manifest.get("schema_version"), manifest.get("method")
    sealed = manifest.get("sealed")
    if header != (1, "PHT-Tok") or type(sealed) is not bool:
        raise ValueError("invalid PHT-Tok weight manifest")
    for role, filename in CHECKPOINT_FILENAMES.items():
        _validate_entry(manifest["files"].get(role, {}), role, filename, digest_required=sealed or role == "image")
    return manifest


def _scan_checkpoint(path: Path, expected: str | None, update_model: Callable[[bytes], None]) -> str:
    digest = sha256()
    try:
        for block in file_chunks(path):
            digest.update(block)
            update_model(block)
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError) as error:
        raise ValueError(f"{path}: checkpoint file is missing") from error
    actual = digest.hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(f"{path}: SHA256 mismatch")
    return actual


def resolve_checkpoint_bundle(
    checkpoint: Path,
    backend: str,
    skip: float,
    *,
    precision: str = "fp16",
    drec_spec: DrecSpec | None = None,
) -> tuple[Path, bytes, tuple[str, str]]:
    """Read each checkpoint once for its SHA256 and the wire model ID."""
    expected = load_manifest()["files"]
    variant = b"PHT1/HTS" if backend == "hts" else b"PHT2/LD"
    digest = sha256(variant + b"/cbdae87a/" + str(skip).encode())
    hashes = (
        _scan_checkpoint(checkpoint / CHECKPOINT_FILENAMES["image"], expected["image"]["sha256"], digest.update),
        _scan_checkpoint(checkpoint / CHECKPOINT_FILENAMES[backend], expected[backend]["sha256"], digest.update),
    )
    model = digest.digest()[:8]
    if precision == "drec":
        from pht_tok.drec.packer import drec_model_identifier
        from pht_tok.drec.spec import load_drec_spec

        spec = load_drec_spec() if drec_spec is None else drec_spec
        for checkpoint_hash in hashes:
            spec.for_checkpoint(checkpoint_hash)
        model = drec_model_identifier(model, spec.spec_sha256)
    return checkpoint, model, hashes
