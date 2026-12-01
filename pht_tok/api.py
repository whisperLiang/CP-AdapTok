"""Encode and decode the next native coding unit on one CUDA device."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from baselines.dcvc_uf.native import NativeNetworks
from pht_tok.bitstream import Chunk, Mode
from pht_tok.codec import PHTDecoder, PHTEncoder, model_identifier
from pht_tok.config import NATIVE_FRAMES as NATIVE_FRAMES
from pht_tok.config import RESET_INTERVAL, SKIP_THRESHOLD, CodecConfig, checkpoint_directory
from third_party.DCVC.src.utils.transforms import rgb2ycbcr, ycbcr2rgb


@dataclass(frozen=True, slots=True)
class DecodeResult:
    frames: Tensor | None
    stage: int
    reference_committed: bool
    consumed_bytes: int


class PHTTok:
    """One I-frame followed by LD frames or HT-S chunks of up to eight RGB frames."""

    def __init__(self, backend: str, checkpoint: str | Path, device: str = "cuda", *,
                 profile: str | None = None, layers: int | None = None,
                 reference_layers: int | None = None) -> None:
        self.config = CodecConfig(backend, layers, reference_layers, profile)
        self.mode = self.config.mode
        self.reference_layers = self.config.reference_layers
        placement = torch.device(device)
        if placement.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("the official inference backends require CUDA")
        self.backend = backend
        self.weights = checkpoint_directory(Path(checkpoint), backend, profile)
        self.stream = torch.cuda.Stream(device=placement)
        self.skip = SKIP_THRESHOLD
        self.model_id = model_identifier(self.weights, self.skip, self.backend)
        self.tx: PHTEncoder | None = None
        self.rx: PHTDecoder | None = None
        self._next_frame = 0

    @staticmethod
    def _mode(backend: str, layers: int | None) -> Mode:
        return CodecConfig(backend, layers).mode

    @contextmanager
    def _device_stream(self):
        caller_stream = torch.cuda.current_stream(self.stream.device)
        self.stream.wait_stream(caller_stream)
        try:
            with torch.cuda.device(self.stream.device), torch.cuda.stream(self.stream):
                yield
        finally:
            caller_stream.wait_stream(self.stream)

    @torch.inference_mode()
    def encode(self, video_unit: Tensor, *, qp: int, intra: bool | None = None, reset: bool = False) -> Chunk:
        first = not self._next_frame if intra is None else intra
        if reset and first:
            raise ValueError("an independent I-frame already resets the reference")
        with self._device_stream():
            frames = centered_yuv(video_unit, 1 if first else NATIVE_FRAMES[self.backend], self.stream.device)
            if self.tx is None:
                self.tx = PHTEncoder(NativeNetworks(self.weights, self.backend, self.skip),
                                     self.model_id, backend=self.backend)
            if first:
                packet = self.tx.encode_intra(frames, qp, self._next_frame)
            else:
                packet = self.tx.encode_chunk_once(frames, qp, self._next_frame, self.reference_layers,
                                                   mode=self.mode, reset=reset)
        self._next_frame += len(video_unit)
        return packet

    @torch.inference_mode()
    def decode(self, payload: bytes, *, new_unit: bool = True, offset: int | None = None) -> DecodeResult:
        """Begin an access unit or append bytes at their original offset."""
        with self._device_stream():
            if self.rx is None:
                self.rx = PHTDecoder(NativeNetworks(self.weights, self.backend, self.skip),
                                     self.model_id, backend=self.backend)
            session = self.rx.begin_chunk() if new_unit else self.rx.session
            if session is None:
                raise ValueError("start receiving an access unit before appending a fragment")
            session.append_bytes(payload, offset=offset)
            session.decode_new_layers()
            output = ycbcr2rgb(torch.cat(session.reconstruct()) + 0.5).float() if session.stage else None
        return DecodeResult(output, session.stage, session.reference_committed,
                            session.parser.received - len(session.parser.buffer))


def official_settings():
    return {"skip_threshold": SKIP_THRESHOLD, "reset_interval": RESET_INTERVAL,
            "initial_intra": True, "periodic_intra": False}


def centered_yuv(video: Tensor, maximum: int, device: torch.device) -> Tensor:
    if video.ndim != 4 or video.shape[1] != 3 or not 1 <= len(video) <= maximum:
        raise ValueError(f"expected 1–{maximum} native RGB frames with shape T,3,H,W")
    if not video.is_floating_point() and video.dtype != torch.uint8:
        raise ValueError("RGB input must be floating point in [0, 1] or unsigned eight-bit")
    rgb = video.to(device=device, dtype=torch.float32)
    if video.dtype == torch.uint8:
        rgb = rgb / 255
    return rgb2ycbcr(rgb).half() - 0.5
