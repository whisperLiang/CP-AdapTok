"""Pinned stock DCVC-UF assets and official I/P plus SPS framing."""

import json
import subprocess
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from baselines.dcvc_uf.frames import BaseFrame, FrameInfo
from common.integrity import sha256_file
from common.paths import ROOT

UPSTREAM = ROOT / "third_party/DCVC"
LOCK = ROOT / "configs/baselines/dcvc_uf.json"
DELAYS = {"ld": 1, "hts": 8}
SKIP_THRESHOLD = 0.15
RESET_INTERVAL = 128


@dataclass(frozen=True, slots=True)
class OfficialAssets:
    intra: Path
    video: Path
    variant: str

    @classmethod
    def verify(cls, directory: Path, variant: str) -> "OfficialAssets":
        if variant not in DELAYS:
            raise ValueError(f"expected one of {tuple(DELAYS)}, got {variant!r}")
        lock = json.loads(LOCK.read_text())
        git = ["git", "-C", str(UPSTREAM)]
        commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        changed = subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=no"], text=True)
        if commit != lock["commit"] or changed:
            raise ValueError("official DCVC-UF source must be the clean pinned checkout")
        intra = _verified_file(directory, lock["weights"]["intra"])
        video = _verified_file(directory, lock["weights"][variant])
        return cls(intra, video, variant)


def _verified_file(directory: Path, expected: dict) -> Path:
    path = directory / expected["filename"]
    if path.stat().st_size != expected["bytes"] or sha256_file(path) != expected["sha256"]:
        raise ValueError(f"official weight hash or length differs: {path}")
    return path


def _sps(info: FrameInfo) -> dict:
    return {"sps_id": 0, "height": info.height, "width": info.width}


class NativeNAL:
    def __init__(self) -> None:
        self.sps: dict | None = None

    def encode(self, frame: BaseFrame) -> bytes:
        from third_party.DCVC.src.utils.stream_helper import write_ip, write_sps

        info = frame.info
        output = BytesIO()
        sps = _sps(info)
        if self.sps is None:
            write_sps(output, sps)
            self.sps = sps
        elif self.sps != sps:
            raise ValueError("SPS resolution changed inside a fixed-resolution sequence")
        write_ip(output, info.intra, 0, info.qp, info.parallel, info.reset, frame.payload)
        return output.getvalue()

    def decode(self, raw: bytes, index: int) -> BaseFrame:
        from third_party.DCVC.src.utils.stream_helper import (
            NalType,
            read_header,
            read_ip_remaining,
            read_sps_remaining,
        )

        source = BytesIO(raw)
        header = read_header(source)
        if header["nal_type"] == NalType.NAL_SPS:
            self.sps = read_sps_remaining(source, header["sps_id"])
            header = read_header(source)
        if header["nal_type"] not in (NalType.NAL_I, NalType.NAL_P):
            raise ValueError("expected one native I/P access unit")
        if self.sps is None or header["sps_id"] != self.sps["sps_id"]:
            raise ValueError("missing native sequence parameter set")
        qp, parallel, reset, payload = read_ip_remaining(source)
        if source.read(1):
            raise ValueError("unexpected trailing NAL data")
        info = FrameInfo(index, self.sps["height"], self.sps["width"], qp,
                         header["nal_type"] == NalType.NAL_I, parallel, bool(reset))
        return BaseFrame(info, payload)
