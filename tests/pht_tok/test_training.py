import json
from hashlib import sha256

import pytest

from experiments.pht_tok import train
from pht_tok.config import CHECKPOINT_FILENAMES


def test_training_resumes_completed_phases_and_exports_a_single_backend(tmp_path, monkeypatch):
    base, output, work_dir = (tmp_path / name for name in ("base", "weights", "work"))
    base.mkdir()
    image = b"frozen intra checkpoint"
    (base / CHECKPOINT_FILENAMES["image"]).write_bytes(image)
    hashes = {"image": sha256(image).hexdigest(), "hts": "0" * 64}
    monkeypatch.setattr(train, "verify_base_weights", lambda *args: hashes)
    monkeypatch.setattr(train, "load_manifest", lambda: {"sealed": False, "files": {}})
    runs = []

    def rank(base_weights, backend, checkpoint):
        assert base_weights == base and backend == "hts"
        checkpoint.write_bytes(b"ordered")
        runs.append("ordered")
        return {"test_pixel_reads": 0, "validation_pixel_reads": 0, "calibration_pixel_reads": 0}

    def optimize(backend, phase, base_weights, init, checkpoint, *, seed, num_workers, log_every):
        assert backend == "hts" and base_weights == base and num_workers == 0 and log_every == 50
        previous = init.read_bytes().decode()
        runs.append((previous, phase.name, phase.steps, phase.k_ref, phase.patch_high, seed))
        if phase.name == "resolution-refinement" and len(runs) == 4:
            raise InterruptedError("preemption")
        checkpoint.write_bytes(phase.name.encode())
        return {"steps": phase.steps, "test_pixel_reads": 0, "validation_pixel_reads": 0,
                "calibration_pixel_reads": 0}

    monkeypatch.setattr(train, "build_ordered_init", rank)
    monkeypatch.setattr(train, "optimize_phase", optimize)
    with pytest.raises(InterruptedError, match="preemption"):
        train.run_unified_training("hts", base, output, work_dir, num_workers=0)
    assert not (output / CHECKPOINT_FILENAMES["hts"]).exists()

    train.run_unified_training("hts", base, output, work_dir, num_workers=0)
    expected = [
        "ordered",
        ("ordered", "decoder-warmup", 420, 4, 384, 2026),
        ("decoder-warmup", "joint-rd", 750, 8, 512, 2026),
        ("joint-rd", "resolution-refinement", 260, 8, 512, 2027),
        ("joint-rd", "resolution-refinement", 260, 8, 512, 2027),
        ("resolution-refinement", "prefix-perceptual", 450, 8, 384, 2026),
    ]
    assert runs == expected
    video = output / CHECKPOINT_FILENAMES["hts"]
    assert video.read_bytes() == b"prefix-perceptual"
    assert not (output / CHECKPOINT_FILENAMES["ld"]).exists()
    assert (output / CHECKPOINT_FILENAMES["image"]).read_bytes() == image
    assert not (output / CHECKPOINT_FILENAMES["image"]).is_symlink()
    ledger = json.loads((output / "provenance_hts.json").read_bytes())
    assert ledger["checkpoint_sha256"] == sha256(video.read_bytes()).hexdigest()
    assert ledger["validation_pixel_reads"] == ledger["test_pixel_reads"] == ledger["calibration_pixel_reads"] == 0
    train.run_unified_training("hts", base, output, work_dir, num_workers=0)
    assert runs == expected


def test_ld_recipe_keeps_reference_and_training_schedule():
    warmup, joint, refine = train.training_phases("ld")
    assert (warmup.steps, warmup.cascade_units, warmup.tbptt_chunk, warmup.tau) == (420, 16, 4, 0.85)
    assert (joint.steps, joint.k_ref, joint.cascade_units, joint.tbptt_chunk, joint.joint) == (750, 10, 16, 4, True)
    assert (refine.steps, refine.k_ref, refine.cascade_units, refine.tbptt_chunk, refine.eta0) == (
        450, 10, 12, 3, 0.055,
    )


def test_seal_binds_both_video_checkpoints_to_drec(tmp_path, monkeypatch):
    from experiments.pht_tok.drec import calibrate
    from pht_tok.drec.spec import DrecModelSpec, load_drec_spec
    from pht_tok.integrity import sha256_file

    weights, base, package = (tmp_path / name for name in ("weights", "base", "pht_tok"))
    for folder in (weights, base, package):
        folder.mkdir()
    checkpoint_paths = {role: weights / name for role, name in CHECKPOINT_FILENAMES.items()}
    for role, path in checkpoint_paths.items():
        path.write_bytes(role.encode())
    base_files = {"image": checkpoint_paths["image"]}
    for backend in ("ld", "hts"):
        path = base / f"cvpr2026_video_{backend}.pth.tar"
        path.write_bytes(f"official_{backend}".encode())
        base_files[backend] = path
    monkeypatch.setattr(calibrate, "verify_base_weights", lambda *_: {
        role: sha256_file(path) for role, path in base_files.items()
    })
    calls = []

    def record(kind, path, clips, device):
        calls.append(kind)
        return DrecModelSpec(kind, sha256_file(path), "0" * 64, "1" * 64, {}, {})

    monkeypatch.setattr(calibrate, "calibration_inputs", lambda: ([], {"test_pixel_reads": 0}))
    monkeypatch.setattr(calibrate, "_calibrate_intra", lambda path, clips, device: record("intra", path, clips, device))
    monkeypatch.setattr(calibrate, "_calibrate_video", record)

    checkpoint_paths["hts"].unlink()
    with pytest.raises(ValueError, match="pht_tok_hts.*missing"):
        calibrate.seal(weights, base, package=package)
    assert not calls and not (package / "manifest.json").exists()

    checkpoint_paths["hts"].write_bytes(b"hts")
    calibrate.seal(weights, base, package=package)
    manifest_path = package / "manifest.json"
    assert manifest_path.read_bytes() == (weights / "manifest.json").read_bytes()
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["sealed"] is True
    spec = load_drec_spec(package / "drec_spec_v1.json")
    for role, path in checkpoint_paths.items():
        expected = "intra" if role == "image" else f"pht_tok_{role}"
        info = manifest["files"][role]
        assert info["bytes"] == path.stat().st_size
        assert spec.for_checkpoint(info["sha256"]).kind == expected
    assert set(calls) == {"intra", "pht_tok_ld", "pht_tok_hts", "official_ld", "official_hts"}


def test_seeded_crop_workers_reproduce_batches():
    from io import BytesIO

    import numpy as np
    import torch
    from PIL import Image

    class Frames:
        def verified_frame_bytes(self, split, video, index):
            assert split == "train" and video == "fit"
            image = np.arange(9 * 11 * 3, dtype=np.int64).reshape(9, 11, 3)
            stream = BytesIO()
            Image.fromarray(((image + index) % 256).astype(np.uint8)).save(stream, format="PNG")
            return stream.getvalue()

    sequences = [{"content_id": "fit", "files": tuple(range(20))}]
    dataset = train.VideoCropDataset(sequences, 2, 5, 7, 12, reader=Frames())

    def materialize(seed):
        return torch.cat(list(train.batches(dataset, 2, 2, seed)))

    first = materialize(2026)
    assert first.shape == (12, 2, 3, 5, 7)
    assert torch.equal(first, materialize(2026))
    assert not torch.equal(first, materialize(2027))
