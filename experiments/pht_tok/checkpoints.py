"""Atomic checkpoint publication and frozen base weight identities."""

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from fcntl import LOCK_EX, flock
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from typing import IO

from common.inputs import json_at
from common.paths import ROOT
from pht_tok.integrity import sha256_file


@contextmanager
def directory_lock(directory: Path) -> Iterator[None]:
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        flock(fd, LOCK_EX)
        yield
    finally:
        os.close(fd)


def write_checkpoint(path: Path, write: Callable[[IO[bytes]], None]) -> None:
    with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream.file)
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def copy_checkpoint(source: Path, target: Path) -> None:
    with source.open("rb") as stream:
        write_checkpoint(target, lambda out: copyfileobj(stream, out, length=1 << 20))


def verify_base_weights(directory: Path, *roles: str) -> dict[str, str]:
    identity = json_at(ROOT / "configs/baselines/dcvc_uf.json")["weights"]
    verified = {}
    for role in roles:
        record = identity["intra" if role == "image" else role]
        path = directory / record["filename"]
        if sha256_file(path) != record["sha256"]:
            raise ValueError(f"{path}: SHA256 mismatch for the official base checkpoint")
        verified[role] = record["sha256"]
    return verified
