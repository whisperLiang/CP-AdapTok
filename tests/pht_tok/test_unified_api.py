"""Capability contract and production/research imports for PHT-Tok."""

import ast
from importlib.resources import files
from pathlib import Path

import pytest

import pht_tok
from pht_tok import CodecConfig
from pht_tok.drec.spec import load_drec_spec

PHT_ROOT = Path(__file__).resolve().parents[2] / "pht_tok"
FORBIDDEN_PREFIXES = ("common", "baselines", "experiments", "benchmarks")


@pytest.mark.parametrize(("backend", "layers", "reference"), [
    ("ld", 8, 5), ("hts", 8, 4), ("ld", 16, 10), ("hts", 16, 8),
])
@pytest.mark.parametrize("precision", ("fp16", "drec"))
def test_progressive_config_resolves_reference(backend, layers, reference, precision):
    cfg = CodecConfig(backend, precision=precision, **({"layers": layers} if layers == 16 else {}))
    assert (cfg.backend, cfg.mode.backend, cfg.precision) == (backend, backend, precision)
    assert (cfg.mode.layers, cfg.layers, cfg.reference_layers) == (layers, layers, reference)
    assert CodecConfig(backend, layers, 1).reference_layers == 1


@pytest.mark.parametrize("value", (False, 0, 9, 1.0))
def test_config_rejects_invalid_reference_layer(value):
    with pytest.raises(ValueError, match="reference_layers"):
        CodecConfig("ld", reference_layers=value)


def test_config_rejects_unknown_precision():
    with pytest.raises(ValueError, match="precision must be fp16 or drec"):
        CodecConfig("ld", precision="int8")


def test_production_exports():
    assert pht_tok.__all__ == ["Chunk", "CodecConfig", "DecodeResult", "PHTTok"]
    assert not files("pht_tok").joinpath("profiles.json").is_file()


def test_manifest_matches_drec_calibration():
    from pht_tok.config import load_manifest

    manifest = load_manifest()
    assert manifest["schema_version"] == 1 and manifest["method"] == "PHT-Tok"
    assert manifest["files"]["image"]["sha256"] == (
        "b3b900de23f30e4fc437010ddffe6a5413a56d6cfd97fb6235adbcd2b6973302"
    )
    spec = load_drec_spec()
    assert (spec.calibration_audit["validation_pixel_reads"], spec.calibration_audit["test_pixel_reads"]) == (0, 0)
    assert set(entry.kind for entry in spec.models.values()) == (
        {"intra", "official_ld", "official_hts", "pht_tok_ld", "pht_tok_hts"}
        if manifest["sealed"] else {"intra", "official_ld", "official_hts"}
    )
    for key, expected_name in {
        "image": "cvpr2026_image.pth.tar", "ld": "pht_tok_ld.pth.tar", "hts": "pht_tok_hts.pth.tar",
    }.items():
        entry = manifest["files"][key]
        assert entry["filename"] == expected_name
        if manifest["sealed"] or key == "image":
            digest = entry["sha256"]
            assert len(digest) == 64 and bytes.fromhex(digest)
            spec.for_checkpoint(digest)
        else:
            assert entry["sha256"] is None


def test_production_package_has_no_research_imports():
    for path in sorted(PHT_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(FORBIDDEN_PREFIXES), f"{path} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(FORBIDDEN_PREFIXES), f"{path} imports {node.module}"
