"""Frames and NAL I/O for the pinned DCVC-UF wire format."""

from dataclasses import dataclass
from io import BytesIO

from third_party.DCVC.src.utils.stream_helper import (
    NalType,
    read_header,
    read_ip_remaining,
    read_sps_remaining,
    write_ip,
    write_sps,
)


@dataclass(frozen=True, slots=True)
class FrameInfo:
    index: int
    height: int
    width: int
    qp: int
    intra: bool
    parallel: int
    reset: bool

    def __post_init__(self) -> None:
        if not 0 <= self.index < 2**32 or not (0 < self.height <= 8192 and 0 < self.width <= 8192):
            raise ValueError("invalid frame index or dimensions")
        if not 0 <= self.qp < 64 or not 1 <= self.parallel <= 8 or (self.intra and self.reset):
            raise ValueError("invalid native frame flags or QP")


@dataclass(frozen=True, slots=True)
class BaseFrame:
    info: FrameInfo
    payload: bytes


def _sps(info: FrameInfo) -> dict:
    return {"sps_id": 0, "height": info.height, "width": info.width}


def read_access_unit(source: BytesIO, kind: NalType, sps: dict, index: int) -> BaseFrame:
    if kind not in (NalType.NAL_I, NalType.NAL_P):
        raise ValueError("expected one native I/P access unit")
    qp, parallel, reset, payload = read_ip_remaining(source)
    info = FrameInfo(index, sps["height"], sps["width"], qp, kind == NalType.NAL_I, parallel, bool(reset))
    return BaseFrame(info, payload)


class NativeNAL:
    def __init__(self) -> None:
        self.sps: dict | None = None

    def encode(self, frame: BaseFrame) -> bytes:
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
        source = BytesIO(raw)
        header = read_header(source)
        if header["nal_type"] == NalType.NAL_SPS:
            self.sps = read_sps_remaining(source, header["sps_id"])
            header = read_header(source)
        if self.sps is None or header["sps_id"] != self.sps["sps_id"]:
            raise ValueError("missing native sequence parameter set")
        frame = read_access_unit(source, header["nal_type"], self.sps, index)
        if source.read(1):
            raise ValueError("unexpected trailing NAL data")
        return frame
