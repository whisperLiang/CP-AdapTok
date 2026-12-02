"""File and tensor identities for reproducible bitstream checks."""

import hashlib
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path

import torch
from torch import Tensor


def file_chunks(path: Path) -> Iterator[bytes]:
    with path.open("rb") as stream:
        yield from iter(lambda: stream.read(1 << 20), b"")


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    for chunk in file_chunks(Path(path)):
        digest.update(chunk)
    return digest.hexdigest()


def tensor_digest(tensors: list[Tensor]) -> str:
    digest = sha256()
    for tensor in tensors:
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()
