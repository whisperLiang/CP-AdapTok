"""Atomic JSON output for codec ledgers and research artifacts."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    value = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(value)
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
