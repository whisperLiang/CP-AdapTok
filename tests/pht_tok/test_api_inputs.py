import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from pht_tok import PHTTok
from pht_tok.api import centered_yuv
from pht_tok.cli import input_clip, write_outputs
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
    args = argparse.Namespace(output=tmp_path / "out", backend="ld", mode="progressive", benchmark=True)
    write_outputs(args, fps, [(Unit(0, 1, 1, True, False), b"unit", (4,), 1, 2)])
    ledger = json.loads((args.output / "units.json").read_text())["units"]
    assert ledger[0]["bytes"] == len((args.output / ledger[0]["file"]).read_bytes()) == 4
    assert ledger[0]["encode_ms"] == 1 and ledger[0]["decode_ms"] == 2


@pytest.mark.parametrize(("backend", "profile", "layers", "reference"), [
    ("ld", "psnr", 8, 5), ("hts", "psnr", 16, 8),
    ("ld", "perceptual", 8, 5), ("hts", "perceptual", 8, 4),
])
def test_profile_resolves_recommended_layers_and_reference(backend, profile, layers, reference):
    from pht_tok.config import CodecConfig

    default = CodecConfig(backend, profile=profile)
    assert (default.mode.layers, default.reference_layers) == (layers, reference)
    explicit = CodecConfig(backend, layers=16, reference_layers=1, profile=profile)
    assert (explicit.mode.layers, explicit.reference_layers) == (16, 1)


def test_explicit_profile_refuses_a_checkpoint_with_a_different_digest(tmp_path, monkeypatch):
    from pht_tok.config import checkpoint_directory

    monkeypatch.setattr("pht_tok.config.profile_hashes", lambda *_: {
        "cvpr2026_image.pth.tar": "0" * 64, "cvpr2026_video_ld.pth.tar": "1" * 64,
    })
    (tmp_path / "cvpr2026_image.pth.tar").write_bytes(b"not the official intra weights")
    with pytest.raises(ValueError, match=r"checkpoint profile psnr.*cvpr2026_image"):
        checkpoint_directory(tmp_path, "ld", "psnr")


def test_profiles_match_frozen_bundles_without_reading_research_manifest(monkeypatch):
    from common.paths import ROOT
    from pht_tok.config import profile_hashes

    manifest = ROOT / "results/pht_tok/ordered/checkpoint_manifest.json"
    research = json.loads(manifest.read_bytes())["bundles"]
    original_open = Path.open

    def open_without_research(path, *args, **kwargs):
        if path == manifest:
            raise AssertionError("production opened the research checkpoint manifest")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_without_research)
    for profile, bundle in (("psnr", "a3"), ("perceptual", "a4")):
        for backend in ("ld", "hts"):
            expected = {name: research[bundle]["files"][name]["sha256"] for name in (
                "cvpr2026_image.pth.tar", f"cvpr2026_video_{backend}.pth.tar",
            )}
            assert profile_hashes(backend, profile) == expected


def test_verified_api_reads_each_checkpoint_once_and_detects_changes(tmp_path, monkeypatch):
    from hashlib import sha256

    contents = {
        "cvpr2026_image.pth.tar": b"test image checkpoint",
        "cvpr2026_video_ld.pth.tar": b"test video checkpoint",
    }
    for name, data in contents.items():
        (tmp_path / name).write_bytes(data)

    expected = {name: sha256(data).hexdigest() for name, data in contents.items()}
    monkeypatch.setattr("pht_tok.config.profile_hashes", lambda *_: expected)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **_: None)
    opened = []
    original_open = Path.open

    def track_weights(path, *args, **kwargs):
        if path.name in contents:
            opened.append(path.name)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track_weights)
    codec = PHTTok("ld", tmp_path, profile="psnr")
    assert codec.model_id == sha256(b"PHT2/LD/cbdae87a/0.15" + b"".join(contents.values())).digest()[:8]
    assert opened == list(contents)
    (tmp_path / "cvpr2026_video_ld.pth.tar").write_bytes(b"different video checkpoint")
    with pytest.raises(ValueError, match=r"checkpoint profile psnr.*cvpr2026_video_ld"):
        PHTTok("ld", tmp_path, profile="psnr")
    (tmp_path / "cvpr2026_video_ld.pth.tar").unlink()
    with pytest.raises(ValueError, match=r"checkpoint profile psnr.*cvpr2026_video_ld"):
        PHTTok("ld", tmp_path, profile="psnr")
