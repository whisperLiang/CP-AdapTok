"""Unified progressive (PHT) and native (DCVC-UF) codec API on FP16 or DREC INT16."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from pht_tok.bitstream import Chunk, Mode
from pht_tok.codec import PHTDecoder, PHTEncoder
from pht_tok.config import NATIVE_FRAMES as NATIVE_FRAMES
from pht_tok.config import RESET_INTERVAL, SKIP_THRESHOLD, CodecConfig, resolve_checkpoint_bundle
from pht_tok.native.adapter import NativeNetworks, restore_native_rgb
from pht_tok.native.adapter import centered_yuv as centered_yuv
from pht_tok.native.units import Unit
from pht_tok.native.wire import FrameInfo, NativeNAL
from third_party.DCVC.src.utils.transforms import ycbcr2rgb

if TYPE_CHECKING:
    from pht_tok.drec.spec import DrecSpec


@dataclass(frozen=True, slots=True)
class DecodeResult:
    frames: Tensor | None
    stage: int
    reference_committed: bool
    consumed_bytes: int


@dataclass(frozen=True, slots=True)
class NativeAccessUnit:
    """Single-prefix native DCVC-UF NAL access unit with a Chunk-compatible surface."""

    data: bytes
    prefix_boundaries: tuple[int, ...]
    info: FrameInfo
    payload_bytes: int

    def prefix(self, *, max_bytes: int) -> bytes:
        return self.data if max_bytes >= len(self.data) else b""

    @property
    def ledger(self) -> dict:
        return {
            "header_bytes": len(self.data) - self.payload_bytes,
            "payload_bytes": [self.payload_bytes],
            "physical_bytes": len(self.data),
            "boundaries": list(self.prefix_boundaries),
        }


class PHTTok:
    """Unified LD / HT-S codec supporting Progressive PHT & Native DCVC-UF in FP16 or DREC."""

    def __init__(
        self,
        backend: str,
        checkpoint: str | Path | None = None,
        device: str = "cuda",
        *,
        mode: str = "progressive",
        precision: str = "fp16",
        profile: str | None = None,
        layers: int | None = None,
        reference_layers: int | None = None,
    ) -> None:
        self.config = CodecConfig(
            backend, layers, reference_layers, profile, coding_mode=mode, precision=precision
        )
        self.coding_mode = self.config.coding_mode
        self.precision = self.config.precision
        self.mode = self.config.mode
        self.reference_layers = self.config.reference_layers
        if checkpoint is None:
            raise ValueError("checkpoint directory or file is required")
        placement = torch.device(device)
        if placement.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("the official inference backends require CUDA")
        self.backend = backend
        self.skip = SKIP_THRESHOLD
        self.drec_spec: DrecSpec | None = None
        if self.precision == "drec":
            from pht_tok.drec.spec import load_drec_spec

            self.drec_spec = load_drec_spec()
        self.weights, self.model_id, self.weight_hashes = resolve_checkpoint_bundle(
            Path(checkpoint),
            backend,
            profile,
            self.skip,
            precision=self.precision,
            drec_spec=self.drec_spec,
        )
        self.stream = torch.cuda.Stream(device=placement)
        self.tx: PHTEncoder | None = None
        self.rx: PHTDecoder | None = None
        self._native_tx: NativeNetworks | None = None
        self._native_rx: NativeNetworks | None = None
        self._native_tx_nal = NativeNAL()
        self._native_rx_nal = NativeNAL()
        self._native_tx_reset = False
        self._native_rx_reset = False
        self._next_frame = 0
        self._rx_next_frame = 0

    @staticmethod
    def _mode(backend: str, layers: int | None) -> Mode:
        resolved = CodecConfig(backend, layers).mode
        assert resolved is not None
        return resolved

    @contextmanager
    def _device_stream(self):
        caller_stream = torch.cuda.current_stream(self.stream.device)
        self.stream.wait_stream(caller_stream)
        try:
            with torch.cuda.device(self.stream.device), torch.cuda.stream(self.stream):
                yield
        finally:
            caller_stream.wait_stream(self.stream)

    def create_networks(self) -> NativeNetworks:
        """Instantiate verified FP16 or DREC NativeNetworks on this endpoint's CUDA device."""
        with torch.cuda.device(self.stream.device):
            return NativeNetworks(
                self.weights,
                self.backend,
                self.skip,
                precision=self.precision,
                weight_hashes=self.weight_hashes,
                drec_spec=self.drec_spec,
            )

    def create_pht_encoder(self) -> PHTEncoder:
        """Create an independent PHTEncoder peer with matching precision and model identity."""
        return PHTEncoder(self.create_networks(), self.model_id, backend=self.backend)

    def create_pht_decoder(self) -> PHTDecoder:
        """Create an independent PHTDecoder peer with matching precision and model identity."""
        return PHTDecoder(self.create_networks(), self.model_id, backend=self.backend)

    @torch.inference_mode()
    def encode(
        self,
        video_unit: Tensor,
        *,
        qp: int,
        intra: bool | None = None,
        reset: bool = False,
    ) -> Chunk | NativeAccessUnit:
        first = not self._next_frame if intra is None else intra
        if reset and first:
            raise ValueError("an independent I-frame already resets the reference")
        coded = 1 if first else NATIVE_FRAMES[self.backend]
        with self._device_stream():
            frames = centered_yuv(video_unit, coded, self.stream.device)
            if self.coding_mode == "native":
                if self._native_tx is None:
                    self._native_tx = self.create_networks()
                if first:
                    self._native_tx_nal = NativeNAL()
                unit = Unit(self._next_frame, len(video_unit), coded, first, reset)
                base = self._native_tx.encode_centered(frames, unit, qp)
                raw = self._native_tx_nal.encode(base)
                self._native_tx_reset = first or reset
                packet: Chunk | NativeAccessUnit = NativeAccessUnit(
                    raw, (len(raw),), base.info, len(base.payload)
                )
            else:
                if self.tx is None:
                    self.tx = self.create_pht_encoder()
                if first:
                    packet = self.tx.encode_intra(frames, qp, self._next_frame)
                else:
                    packet = self.tx.encode_chunk_once(
                        frames, qp, self._next_frame, self.reference_layers, mode=self.mode, reset=reset
                    )
        self._next_frame += len(video_unit)
        return packet

    @torch.inference_mode()
    def decode(
        self,
        payload: bytes,
        *,
        new_unit: bool = True,
        offset: int | None = None,
        render: bool = True,
        valid_frames: int | None = None,
    ) -> DecodeResult:
        """Begin an access unit or append bytes at their original offset."""
        with self._device_stream():
            if self.coding_mode == "native":
                if not new_unit or (offset is not None and offset != 0):
                    raise ValueError("native mode requires one complete NAL access unit at offset 0")
                if self._native_rx is None:
                    self._native_rx = self.create_networks()
                base = self._native_rx_nal.decode(payload, self._rx_next_frame)
                info = base.info
                decoded = self._native_rx.decode(base)
                coded = 1 if info.intra else NATIVE_FRAMES[self.backend]
                valid = coded if valid_frames is None else valid_frames
                unit = Unit(info.index, valid, coded, info.intra, info.reset)
                output = restore_native_rgb(decoded, unit, info.height, info.width) if render else None
                self._native_rx_reset = bool(info.intra or info.reset)
                self._rx_next_frame += valid
                return DecodeResult(output, 1, True, len(payload))
            if self.rx is None:
                self.rx = self.create_pht_decoder()
            session = self.rx.begin_chunk() if new_unit else self.rx.session
            if session is None:
                raise ValueError("start receiving an access unit before appending a fragment")
            session.append_bytes(payload, offset=offset)
            session.decode_new_layers()
            output = (
                ycbcr2rgb(torch.cat(session.reconstruct()) + 0.5).float()
                if (render and session.stage)
                else None
            )
        return DecodeResult(
            output,
            session.stage,
            session.reference_committed,
            session.parser.received - len(session.parser.buffer),
        )

    def tx_reference_digest(self) -> str:
        if self.coding_mode == "native":
            return "" if self._native_tx is None else self._native_tx.reference_digest(self._native_tx_reset)
        if self.tx is None or self.tx.adapter.reference is None:
            return ""
        return self.tx.adapter.reference.digest()

    def rx_reference_digest(self) -> str:
        if self.coding_mode == "native":
            return "" if self._native_rx is None else self._native_rx.reference_digest(self._native_rx_reset)
        if self.rx is None or self.rx.adapter.reference is None:
            return ""
        return self.rx.adapter.reference.digest()

    def reset(self) -> None:
        self._next_frame = 0
        self._rx_next_frame = 0
        self._native_tx_nal = NativeNAL()
        self._native_rx_nal = NativeNAL()
        self._native_tx_reset = False
        self._native_rx_reset = False
        if self.tx is not None:
            self.tx.key = self.tx.layout = None
        if self.rx is not None:
            self.rx.session = self.rx.key = self.rx.layout = None


def official_settings():
    return {
        "skip_threshold": SKIP_THRESHOLD,
        "reset_interval": RESET_INTERVAL,
        "initial_intra": True,
        "periodic_intra": False,
    }
