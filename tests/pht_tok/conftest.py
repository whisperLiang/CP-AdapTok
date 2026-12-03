import pytest

from pht_tok.config import CHECKPOINT_FILENAMES, load_manifest


@pytest.fixture
def synthetic_bundle(monkeypatch):
    """Build a local synthetic bundle while preserving the official intra check."""
    manifest = load_manifest()
    manifest["sealed"] = False
    for backend in ("ld", "hts"):
        manifest["files"][backend]["sha256"] = None
    monkeypatch.setattr("pht_tok.config.load_manifest", lambda: manifest)

    def prepare(directory, base, backend, state=None):
        import torch

        directory.mkdir(exist_ok=True)
        image = CHECKPOINT_FILENAMES["image"]
        (directory / image).symlink_to((base / image).resolve())
        video = directory / CHECKPOINT_FILENAMES[backend]
        if state is None:
            video.symlink_to((base / f"cvpr2026_video_{backend}.pth.tar").resolve())
        else:
            torch.save({"state_dict": state}, video)
        return directory

    return prepare
