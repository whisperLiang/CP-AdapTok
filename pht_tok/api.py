"""Progressive PHT-Tok endpoints for LD and HT-S in FP16 or DREC."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from pht_tok.bitstream import Chunk
from pht_tok.codec import Peer, PHTDecoder, PHTEncoder
from pht_tok.config import NATIVE_FRAMES, SKIP_THRESHOLD, CodecConfig, resolve_checkpoint_bundle
from pht_tok.native.adapter import NativeNetworks, centered_yuv
from third_party.DCVC.src.utils.transforms import ycbcr2rgb

if TYPE_CHECKING:
    from pht_tok.drec.spec import DrecSpec


@dataclass(frozen=True, slots=True)
class DecodeResult:
    frames: Tensor | None
    stage: int
    reference_committed: bool
    consumed_bytes: int


def _reference_digest(peer: Peer | None) -> str:
    reference = None if peer is None else peer.adapter.reference
    return "" if reference is None else reference.digest()


class PHTTok:
    """Encode and incrementally decode progressive PHT access units."""

    def __init__(
        self,
        backend: str,
        checkpoint: str | Path,
        device: str = "cuda",
        *,
        layers: int = 8,
        reference_layers: int | None = None,
        precision: str = "fp16",
    ) -> None:
        self.config = CodecConfig(backend, layers, reference_layers, precision=precision)
        self.precision = self.config.precision
        self.mode = self.config.mode
        self.reference_layers = self.config.reference_layers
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
            Path(checkpoint), backend, self.skip, precision=self.precision, drec_spec=self.drec_spec
        )
        self.stream = torch.cuda.Stream(device=placement)
        self.tx: PHTEncoder | None = None
        self.rx: PHTDecoder | None = None
        self._next_frame = 0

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
        """Instantiate verified FP16 or DREC networks on this endpoint's CUDA device."""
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
        """Create an independent encoder with matching precision and model identity."""
        return PHTEncoder(self.create_networks(), self.model_id, backend=self.backend)

    def create_pht_decoder(self) -> PHTDecoder:
        """Create an independent decoder with matching precision and model identity."""
        return PHTDecoder(self.create_networks(), self.model_id, backend=self.backend)

    @torch.inference_mode()
    def encode(
        self,
        video_unit: Tensor,
        *,
        qp: int,
        intra: bool | None = None,
        reset: bool = False,
    ) -> Chunk:
        first = not self._next_frame if intra is None else intra
        if reset and first:
            raise ValueError("an independent I-frame already resets the reference")
        coded = 1 if first else NATIVE_FRAMES[self.backend]
        with self._device_stream():
            frames = centered_yuv(video_unit, coded, self.stream.device)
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
    ) -> DecodeResult:
        """Begin an access unit or append bytes at their original offset."""
        with self._device_stream():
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
        return _reference_digest(self.tx)

    def rx_reference_digest(self) -> str:
        return _reference_digest(self.rx)

    def reset(self) -> None:
        self._next_frame = 0
        if self.tx is not None:
            self.tx.key = self.tx.layout = None
        if self.rx is not None:
            self.rx.session = self.rx.key = self.rx.layout = None
