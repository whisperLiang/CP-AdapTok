"""Capability contract and production/research boundary tests for the unified PHTTok API."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from pht_tok.config import CodecConfig, profile_hashes
from pht_tok.drec.spec import load_drec_spec

ROOT = Path(__file__).resolve().parents[2]
PHT_ROOT = ROOT / "pht_tok"
FORBIDDEN_PREFIXES = ("common", "baselines", "experiments", "benchmarks")


@pytest.mark.parametrize("backend", ("ld", "hts"))
@pytest.mark.parametrize("precision", ("fp16", "drec"))
@pytest.mark.parametrize("profile", (None, "psnr", "perceptual"))
def test_progressive_config_valid_matrix(backend: str, precision: str, profile: str | None) -> None:
    cfg = CodecConfig(backend, profile=profile, coding_mode="progressive", precision=precision)
    assert cfg.backend == backend
    assert cfg.coding_mode == "progressive"
    assert cfg.precision == precision
    assert cfg.mode is not None
    assert cfg.layers in (8, 16)
    assert 1 <= cfg.reference_layers <= cfg.layers


@pytest.mark.parametrize("backend", ("ld", "hts"))
@pytest.mark.parametrize("precision", ("fp16", "drec"))
@pytest.mark.parametrize("profile", (None, "official", "psnr", "perceptual"))
def test_native_config_valid_matrix(backend: str, precision: str, profile: str | None) -> None:
    cfg = CodecConfig(backend, profile=profile, coding_mode="native", precision=precision)
    assert cfg.backend == backend
    assert cfg.coding_mode == "native"
    assert cfg.precision == precision
    assert cfg.mode is None
    assert cfg.layers == 1
    assert cfg.reference_layers == 1


def test_config_rejects_invalid_combinations() -> None:
    with pytest.raises(ValueError, match="official profile"):
        CodecConfig("hts", profile="official", coding_mode="progressive")
    with pytest.raises(ValueError, match="layers and reference_layers"):
        CodecConfig("hts", layers=16, coding_mode="native")
    with pytest.raises(ValueError, match="layers and reference_layers"):
        CodecConfig("ld", reference_layers=5, coding_mode="native")
    with pytest.raises(ValueError, match="mode must be progressive or native"):
        CodecConfig("ld", coding_mode="invalid")
    with pytest.raises(ValueError, match="precision must be fp16 or drec"):
        CodecConfig("ld", precision="int8")


def test_all_published_profiles_covered_by_drec_spec() -> None:
    spec = load_drec_spec()
    for profile in ("psnr", "perceptual", "official"):
        for backend in ("ld", "hts"):
            digests = profile_hashes(backend, profile)
            for digest in digests.values():
                assert digest in spec.models, f"missing DREC spec for {profile}/{backend}: {digest}"


def test_production_package_has_no_research_imports() -> None:
    for path in sorted(PHT_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(FORBIDDEN_PREFIXES), f"{path} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(FORBIDDEN_PREFIXES), f"{path} imports {node.module}"
