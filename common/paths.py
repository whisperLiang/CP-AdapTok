"""Repository-relative configuration paths."""

import os
from pathlib import Path


def _workspace_root() -> Path:
    if value := os.environ.get("CP_ADAPTOK_ROOT"):
        return Path(value).expanduser().resolve()
    package_root = Path(__file__).resolve().parents[1]
    for path in (package_root, Path.cwd()):
        if (path / "configs/validation_cohort.json").is_file():
            return path
    return package_root


ROOT = _workspace_root()
