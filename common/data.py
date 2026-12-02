"""Verified RGB reading for the frozen Train and Validation splits."""

import hashlib
import json
import os
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np
from torch import Tensor

from common.paths import ROOT
from pht_tok.integrity import sha256_file
from pht_tok.media import NATIVE_SHAPE, rgb_tensor

ALLOWED_ROLES = {"train": {"train"}, "validation": {"validation", "historical-development"}}


def dataset_path(recorded: str) -> Path:
    """Keep archived manifest identities while locating the native data on this machine."""
    path = Path(recorded)
    marker = "/data/"
    if marker in recorded:
        root = Path(os.environ.get("CP_ADAPTOK_DATA_ROOT", ROOT / "data"))
        return root / recorded.rsplit(marker, 1)[1]
    return path


def sealed_roots(records: list[dict]) -> tuple[Path, ...]:
    """Reject both relocated Test data and its original manifest locations."""
    roots = (root for row in records for root in (Path(row["path"]), dataset_path(row["path"])))
    return tuple(dict.fromkeys(root.resolve() for root in roots))


def _test_records() -> list[dict]:
    return json.loads((ROOT / "data/manifests/cpat_test.json").read_bytes())["records"]


def _unsealed_path(path: Path, sealed: tuple[Path, ...]) -> Path:
    candidate = path.resolve()
    if any(candidate.is_relative_to(source) or source.is_relative_to(candidate) for source in sealed):
        raise PermissionError("Test remains sealed")
    return candidate


def require_unsealed_path(path: Path) -> Path:
    return _unsealed_path(path, sealed_roots(_test_records()))


def _frame_hashes(records: list[dict]) -> set[str]:
    return {frame["sha256"] for row in records for frame in row["frame_hashes"]}


def unsealed_file_hashes(paths: Iterable[Path]) -> list[str]:
    """Reject Test paths and byte-identical aliases before opening a media decoder."""
    records = _test_records()
    sealed = sealed_roots(records)
    forbidden = _frame_hashes(records)
    hashes = [sha256_file(_unsealed_path(path, sealed)) for path in paths]
    if not forbidden.isdisjoint(hashes):
        raise PermissionError("input aliases sealed Test content")
    return hashes


def load_manifests(directory: Path) -> tuple[dict, dict]:
    records, hashes = {}, {}
    for split in ("train", "validation", "test"):
        manifest = json.loads((directory / f"cpat_{split}.json").read_bytes())
        if manifest["split"] != split:
            raise ValueError("manifest split differs from the requested split")
        canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        hashes[split] = hashlib.sha256(canonical).hexdigest()
        records[split] = manifest["records"]
    return records, hashes


class AuditedFrames:
    def __init__(self, manifest_dir: Path, expected_hashes: dict[str, str]):
        splits, hashes = load_manifests(manifest_dir.resolve())
        if hashes != expected_hashes:
            raise ValueError("manifest identity differs from the frozen Validation provenance")
        self.hashes = hashes
        self.counts = dict.fromkeys(splits, 0)
        self._sealed_paths = sealed_roots(splits["test"])
        self._sealed_hashes = _frame_hashes(splits["test"])
        self._sealed_videos = {row["content_id"] for row in splits["test"]}
        self._catalog = {split: {row["content_id"]: row for row in rows} for split, rows in splits.items()
                         if split in ALLOWED_ROLES}
        self._check_split_isolation(splits)

    @staticmethod
    def _check_split_isolation(splits: dict) -> None:
        owners: dict[str, str] = {}
        for split, rows in splits.items():
            for row in rows:
                for frame in row["frame_hashes"]:
                    if owners.setdefault(frame["sha256"], split) != split:
                        raise ValueError("a frame digest belongs to more than one split")

    def catalog(self, split: str) -> dict:
        if split not in ALLOWED_ROLES:
            raise PermissionError("Test remains sealed")
        return self._catalog[split]


    def _open_allowed(self, row: dict, item: dict) -> bytes:
        root = dataset_path(row["path"]).resolve()
        path = (root / item["file"]).resolve()
        if any(path.is_relative_to(sealed) for sealed in self._sealed_paths) or item["sha256"] in self._sealed_hashes:
            raise PermissionError("manifest entry aliases sealed Test content")
        if not path.is_relative_to(root):
            raise ValueError("source frame escapes its manifest directory")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest in self._sealed_hashes:
            raise PermissionError("file aliases sealed Test content")
        if digest != item["sha256"]:
            raise ValueError(f"source bytes do not match audited manifest: {path}")
        return data

    def verified_frame_bytes(self, split: str, video: str, index: int) -> bytes:
        """Check the frozen identity of a frame before decoding any pixels."""
        row = self.catalog(split)[video]
        if row["role"] not in ALLOWED_ROLES[split] or video in self._sealed_videos:
            raise PermissionError("source role is outside the allowed split")
        if type(index) is not int or not 0 <= index < len(row["frame_hashes"]):
            raise ValueError("frame index is outside the manifest")
        return self._open_allowed(row, row["frame_hashes"][index])

    def read(self, split: str, video: str, index: int) -> Tensor:
        data = self.verified_frame_bytes(split, video, index)
        self.counts[split] += 1
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        row = self._catalog[split][video]
        if image is None or tuple(image.shape[:2]) != tuple(reversed(row["resolution"])):
            raise ValueError(f"decoded RGB dimensions differ from the manifest: {video} frame {index}")
        return rgb_tensor(image)


def load_cohort(path: Path, reader: AuditedFrames) -> dict[str, int]:
    """Cross-check every archived Validation frame against the frozen manifest before opening pixels."""
    identity = json.loads(path.read_text())
    if identity["manifest_hashes"] != reader.hashes:
        raise ValueError("cohort and dataset manifest identities differ")
    counts: Counter[str] = Counter()
    for row in identity["frames"]:
        video, index = row["video"], row["index"]
        source = reader.catalog("validation")[video]
        if tuple(reversed(source["resolution"])) != NATIVE_SHAPE or source["resized"]:
            raise ValueError("matched Validation frame is not native 1080p")
        if index != counts[video] or source["frame_hashes"][index]["sha256"] != row["source_sha256"]:
            raise ValueError("matched Validation frame identity differs")
        counts[video] += 1
    if sum(counts.values()) != 174:
        raise ValueError("matched Validation requires exactly 174 source frames")
    return dict(counts)
