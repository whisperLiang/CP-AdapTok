import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from pht_tok import PHTTok
from pht_tok.cli import input_clip, write_outputs
from pht_tok.native.adapter import centered_yuv
from pht_tok.native.units import Unit
from pht_tok.official_adapter import require_centered_frames


@pytest.mark.parametrize(("backend", "options", "message"), [
    ("other", {}, "backend"),
    ("ld", {"layers": 4}, "layer counts"),
    ("hts", {"layers": 8, "reference_layers": 9}, "reference_layers"),
    ("ld", {}, "require CUDA"),
])
def test_public_api_rejects_invalid_backend_settings_without_loading_weights(backend, options, message):
    with pytest.raises(ValueError, match=message):
        PHTTok(backend, "unused", "cpu", **options)


def test_rgb_input_is_normalized_on_the_native_grid():
    values = torch.arange(48, dtype=torch.uint8).view(1, 3, 4, 4)
    assert torch.equal(centered_yuv(values, 1, torch.device("cpu")),
                       centered_yuv(values.float() / 255, 1, torch.device("cpu")))
    with pytest.raises(ValueError, match="RGB input"):
        centered_yuv(values.int(), 1, torch.device("cpu"))
    with pytest.raises(ValueError, match="RGB frames"):
        centered_yuv(values[:, :2], 1, torch.device("cpu"))
    with pytest.raises(ValueError, match="CUDA FP16"):
        require_centered_frames(values.half(), 1)
    with pytest.raises(ValueError, match="YCbCr frames"):
        require_centered_frames(values[:0], 1)


def test_cli_reads_only_requested_frames_and_accounts_written_bytes(tmp_path, monkeypatch):
    original_open = Path.open

    def open_without_test_manifest(path, *args, **kwargs):
        if path.name == "cpat_test.json":
            raise AssertionError("the production CLI read a research data manifest")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_without_test_manifest)
    images = tmp_path / "frames"
    images.mkdir()
    for i in range(2):
        assert cv2.imwrite(str(images / f"{i}.png"), np.zeros((8, 10, 3), dtype=np.uint8))
    clip, fps = input_clip(images, 1)
    assert clip.shape == (1, 3, 8, 10) and fps == 30
    with pytest.raises(ValueError, match="positive"):
        input_clip(images, 0)
    args = argparse.Namespace(output=tmp_path / "out", backend="ld", precision="fp16", benchmark=True)
    write_outputs(args, fps, [(Unit(0, 1, 1, True, False), b"unit", (4,), 1, 2)])
    ledger = json.loads((args.output / "units.json").read_text())["units"]
    assert ledger[0]["file"].endswith(".pht")
    assert ledger[0]["bytes"] == len((args.output / ledger[0]["file"]).read_bytes()) == 4
    assert ledger[0]["encode_ms"] == 1 and ledger[0]["decode_ms"] == 2


@pytest.mark.parametrize("sealed", (False, True))
def test_api_reads_each_checkpoint_once_and_checks_manifest(tmp_path, monkeypatch, sealed):
    from hashlib import sha256

    contents = {
        "cvpr2026_image.pth.tar": b"test image checkpoint",
        "pht_tok_ld.pth.tar": b"test video checkpoint",
    }
    for name, data in contents.items():
        (tmp_path / name).write_bytes(data)
    files = {
        role: {"filename": name, "sha256": sha256(data).hexdigest()}
        for role, (name, data) in zip(("image", "ld"), contents.items(), strict=True)
    }
    if not sealed:
        files["ld"]["sha256"] = None
    monkeypatch.setattr("pht_tok.config.load_manifest", lambda: {"sealed": sealed, "files": files})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **_: None)
    opened = []
    original_open = Path.open

    def track_weights(path, *args, **kwargs):
        if path.name in contents:
            opened.append(path.name)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track_weights)
    codec = PHTTok("ld", tmp_path)
    assert codec.model_id == sha256(b"PHT2/LD/cbdae87a/0.15" + b"".join(contents.values())).digest()[:8]
    assert opened == list(contents)
    (tmp_path / "pht_tok_ld.pth.tar").write_bytes(b"different video checkpoint")
    if sealed:
        with pytest.raises(ValueError, match=r"pht_tok_ld.*SHA256 mismatch"):
            PHTTok("ld", tmp_path)
    else:
        assert PHTTok("ld", tmp_path).model_id != codec.model_id
    (tmp_path / "pht_tok_ld.pth.tar").unlink()
    with pytest.raises(ValueError, match=r"pht_tok_ld.*missing"):
        PHTTok("ld", tmp_path)
    (tmp_path / "cvpr2026_image.pth.tar").write_bytes(b"changed image")
    with pytest.raises(ValueError, match=r"cvpr2026_image.*SHA256 mismatch"):
        PHTTok("ld", tmp_path)


def test_packaged_manifest_rejects_null_sealed_digest(tmp_path, monkeypatch):
    from pht_tok.config import load_manifest

    manifest = load_manifest()
    manifest["sealed"] = True
    manifest["files"]["ld"]["sha256"] = None
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr("pht_tok.config.files", lambda _: tmp_path)
    with pytest.raises(ValueError, match="ld.*SHA256"):
        load_manifest()


def test_drec_identity_requires_the_exact_calibration(monkeypatch, tmp_path):
    from dataclasses import replace
    from hashlib import sha256

    from pht_tok.config import CHECKPOINT_FILENAMES, resolve_checkpoint_bundle
    from pht_tok.drec.packer import drec_model_identifier
    from pht_tok.drec.spec import load_drec_spec

    body = {"image": b"intra", "hts": b"video"}
    entries = {}
    for role, data in body.items():
        name = CHECKPOINT_FILENAMES[role]
        (tmp_path / name).write_bytes(data)
        entries[role] = {"filename": name, "sha256": sha256(data).hexdigest()}
    monkeypatch.setattr("pht_tok.config.load_manifest", lambda: {"sealed": True, "files": entries})
    sample = load_drec_spec()
    hashes = tuple(row["sha256"] for row in entries.values())
    calibration = replace(sample, models={
        digest: replace(model, checkpoint_sha256=digest)
        for digest, model in zip(hashes, list(sample.models.values())[:2], strict=True)
    })
    _, base, expected_hashes = resolve_checkpoint_bundle(tmp_path, "hts", 0.15)
    _, drec, verified = resolve_checkpoint_bundle(tmp_path, "hts", 0.15, precision="drec", drec_spec=calibration)
    assert verified == expected_hashes == hashes
    assert drec == drec_model_identifier(base, calibration.spec_sha256)
    incomplete = replace(calibration, models={hashes[0]: calibration.models[hashes[0]]})
    with pytest.raises(KeyError, match=hashes[1]):
        resolve_checkpoint_bundle(tmp_path, "hts", 0.15, precision="drec", drec_spec=incomplete)


def test_unsealed_manifest_still_requires_the_official_image_digest(tmp_path, monkeypatch):
    from pht_tok.config import load_manifest

    manifest = load_manifest()
    manifest["sealed"] = False
    for role in ("ld", "hts"):
        manifest["files"][role]["sha256"] = None
    file = tmp_path / "manifest.json"
    file.write_text(json.dumps(manifest))
    monkeypatch.setattr("pht_tok.config.files", lambda _: tmp_path)
    verified = load_manifest()
    assert verified["sealed"] is False and verified["files"]["ld"]["sha256"] is None
    manifest["files"]["image"]["sha256"] = None
    file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="image.*SHA256"):
        load_manifest()


@pytest.mark.parametrize(("key", "invalid"), [("schema_version", 2), ("sealed", "true"), ("method", "different")])
def test_manifest_rejects_invalid_header_fields(tmp_path, monkeypatch, key, invalid):
    from pht_tok.config import load_manifest

    manifest = load_manifest() | {key: invalid}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr("pht_tok.config.files", lambda _: tmp_path)
    with pytest.raises(ValueError, match="invalid PHT-Tok weight manifest"):
        load_manifest()
