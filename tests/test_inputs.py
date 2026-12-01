"""Audited clip loading and the sealed Test split."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from common.data import AuditedFrames, load_manifests
from common.inputs import Clip, validation_clip


@pytest.fixture
def frames(tmp_path: Path) -> tuple[AuditedFrames, Path]:
    source = tmp_path / "pixels"
    source.mkdir()
    files = []
    for index, bgr in enumerate(((10, 20, 30), (100, 110, 120), (4, 5, 6))):
        image = np.full((2, 3, 3), bgr, dtype=np.uint8)
        ok, png = cv2.imencode(".png", image)
        assert ok
        name = f"{index:05}.png"
        (source / name).write_bytes(png.tobytes())
        files.append({"file": name, "sha256": hashlib.sha256(png.tobytes()).hexdigest()})
    validation = {"role": "validation", "content_id": "DAVIS2017:sample", "resolution": [3, 2],
                  "path": str(source), "frame_hashes": files[:2]}
    sealed = {"content_id": "DAVIS2017:sealed", "path": str(tmp_path / "sealed"), "frame_hashes": files[2:]}
    for split, rows in [("train", []), ("validation", [validation]), ("test", [sealed])]:
        (tmp_path / f"cpat_{split}.json").write_text(json.dumps({"split": split, "records": rows}))
    _, hashes = load_manifests(tmp_path)
    return AuditedFrames(tmp_path, hashes), source


def test_validation_clip_reads_only_requested_rgb_frames(frames):
    reader, _ = frames
    clip = Clip("validation", "DAVIS2017:sample", 1, 1)
    pixels = validation_clip(reader, [clip], "sample", frames=1)
    assert pixels.shape == (1, 3, 1, 2, 3)
    assert torch.equal(pixels[0, :, 0, 0, 0], torch.tensor([120, 110, 100]).float() / 255)
    with pytest.raises(PermissionError, match="sealed"):
        reader.read("test", "DAVIS2017:sealed", 0)
    assert reader.counts == {"train": 0, "validation": 1, "test": 0}


def test_validation_clip_rejects_changed_bytes_and_invalid_excerpts(frames):
    reader, source = frames
    clip = Clip("validation", "DAVIS2017:sample", 0, 2)
    with pytest.raises(ValueError, match="excerpt"):
        validation_clip(reader, [clip], "sample", frames=3)
    (source / "00000.png").write_bytes(b"different bytes")
    with pytest.raises(ValueError, match="do not match audited manifest"):
        validation_clip(reader, [clip], "sample", frames=1)
    assert reader.counts == {"train": 0, "validation": 0, "test": 0}
