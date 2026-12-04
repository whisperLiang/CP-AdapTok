"""PHT one-pass encoder and independent incremental receiver."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from pht_tok.bitstream import NO_REFERENCE, Chunk, ChunkHeader, CorruptStream, Mode, StreamReader
from pht_tok.config import CodecConfig
from pht_tok.entropy import NativeEntropy
from pht_tok.native.adapter import NativeNetworks, decode_intra, encode_intra
from pht_tok.native.wire import NativeNAL
from pht_tok.official_adapter import (
    HTSBackend,
    LDBackend,
    NativeBackend,
    NativeSymbols,
    require_centered_frames,
)
from pht_tok.official_adapter import assemble as assemble
from pht_tok.streaming import should_reconstruct


class MissingReference(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ReferenceKey:
    chunk_id: int
    version: int
    height: int
    width: int


def flat_nhwc(values: Tensor) -> Tensor:
    return values.permute(0, 2, 3, 1).reshape(-1)


class Layout:
    def __init__(self, adapter: NativeBackend):
        from pht_entropy_native import PartitionPlan

        masks = adapter.masks()
        _, channels, h, w = masks[0].shape
        self.masks = masks
        self.channels = channels
        self.shape = (1, h, w, channels)
        self.device = masks[0].device
        self.size = masks[0].numel()
        pos_i32 = [np.flatnonzero(flat_nhwc(mask).cpu().numpy()).astype(np.int32) for mask in masks]
        self.plan: Any = PartitionPlan(pos_i32, channels, self.size)
        self._spatial_masks: dict[tuple[int, int], Tensor] = {}
        self._layer_orders: dict[int, tuple[Tensor, Tensor]] = {}
        pin = self.device.type == "cuda"
        self.copy_stream = torch.cuda.Stream(device=self.device, priority=-1) if pin else None
        self.ev_prior = torch.cuda.Event() if pin else None
        z_template = adapter.proxy.pht_symbols(False)[0]
        _, z_ch, z_h, z_w = z_template.shape
        self.z_channels = z_ch
        self.z_pin = torch.empty((1, z_h, z_w, z_ch), dtype=torch.int8, pin_memory=pin)
        self.z_pin_flat_np = self.z_pin.view(-1).numpy()
        self.z_pin_nchw = self.z_pin.permute(0, 3, 1, 2)
        self.compact_idx_pin = torch.empty(self.size, dtype=torch.uint8, pin_memory=pin)
        self.compact_sym_pin = torch.empty(self.size, dtype=torch.int8, pin_memory=pin)
        self.compact_packed_pin = torch.empty(self.size, dtype=torch.int16, pin_memory=pin)
        self.offsets_pin = torch.empty(17, dtype=torch.int64, pin_memory=pin)
        self.compact_sym_gpu = torch.empty(self.size, dtype=torch.int8, device=self.device)
        self.dense_gpu = torch.zeros(self.size, dtype=torch.float16, device=self.device)

    def layer_order(self, layers: int) -> tuple[Tensor, Tensor]:
        cached = self._layer_orders.get(layers)
        if cached is not None:
            return cached
        order_np, bounds_np = self.plan.flat_order(layers)
        order_gpu = torch.from_numpy(order_np).to(device=self.device, dtype=torch.int64)
        bounds_gpu = torch.from_numpy(bounds_np).to(device=self.device, dtype=torch.int64)
        cached = (order_gpu, bounds_gpu)
        self._layer_orders[layers] = cached
        return cached

    def spatial_mask(self, layers: int, k_ref: int) -> Tensor:
        key = (layers, k_ref)
        cached = self._spatial_masks.get(key)
        if cached is not None:
            return cached
        m_count = len(self.masks)
        partitions = layers // m_count
        band_width = 64 // partitions
        ch_idx = torch.arange(self.channels, device=self.device).view(1, self.channels, 1, 1)
        band_of_ch = (ch_idx % 64) // band_width
        acc = torch.zeros_like(self.masks[0], dtype=torch.float16)
        for stage in range(k_ref):
            m_idx, b_idx = divmod(stage, partitions)
            acc = acc + (self.masks[m_idx] & (band_of_ch == b_idx)).to(torch.float16)
        cached = acc.contiguous(memory_format=torch.channels_last)
        self._spatial_masks[key] = cached
        return cached

    def to_spatial(self, dense: Tensor) -> Tensor:
        return dense.view(self.shape).permute(0, 3, 1, 2)

    def zeros(self) -> Tensor:
        return torch.zeros(self.size, device=self.device, dtype=torch.float16)



class Peer:
    def __init__(self, networks: NativeNetworks, model_id: bytes, *, backend: str = "hts"):
        self.adapter: NativeBackend = {"hts": HTSBackend, "ld": LDBackend}[backend](networks.video)
        self.backend = backend
        self.entropy = NativeEntropy(networks.video)
        self.intra = networks.intra
        self.model_id = model_id
        self.key: ReferenceKey | None = None
        self.layout: Layout | None = None

    def install(self, header: ChunkHeader, reconstructed: Tensor) -> None:
        if self.key is None or (self.key.height, self.key.width) != (header.height, header.width):
            self.layout = None
        self.adapter.initialize(reconstructed)
        self.key = ReferenceKey(header.chunk_id, header.reference_version, header.height, header.width)
        if self.layout is None:
            self.layout = Layout(self.adapter)

    def commit(self, header: ChunkHeader) -> None:
        self.adapter.commit_reference(self.adapter.snapshot_reference(header.reset_memory))
        self.key = ReferenceKey(header.chunk_id, header.reference_version, header.height, header.width)


class PHTEncoder(Peer):
    @torch.inference_mode()
    def encode_intra(self, frame: Tensor, qp: int, chunk_id: int) -> Chunk:
        require_centered_frames(frame, 1)
        height, width = frame.shape[-2:]
        if self.key is not None and chunk_id <= self.key.chunk_id:
            raise ValueError("I-frame IDs must advance")
        version = 0 if self.key is None else self.key.version + 1
        mode = Mode.INTRA if self.backend == "hts" else Mode.LD_INTRA
        header = ChunkHeader(self.model_id, chunk_id, NO_REFERENCE, version, height, width,
                             qp, 1, mode, 1, False)
        encoded, reconstructed = encode_intra(self.intra, frame.contiguous(memory_format=torch.channels_last),
                                              qp, chunk_id)
        stream = Chunk.pack(header, (NativeNAL().encode(encoded),))
        self.install(header, reconstructed)
        return stream

    @torch.inference_mode()
    def encode_chunk_once(self, frames: Tensor, qp: int, chunk_id: int, k_ref: int,
                          *, mode: Mode | None = None, reset: bool = False, commit: bool = True) -> Chunk:
        if self.key is None or self.layout is None:
            raise MissingReference("send a complete I-frame first")
        if mode is None:
            mode = CodecConfig(self.backend).mode
            assert mode is not None
        if frames.shape[-2:] != (self.key.height, self.key.width) or mode.is_intra or mode.backend != self.backend:
            raise ValueError("a progressive chunk must match its reference dimensions")
        header = ChunkHeader(self.model_id, chunk_id, self.key.chunk_id, self.key.version,
                             self.key.height, self.key.width, qp, len(frames), mode, k_ref, reset)
        analysis = self.adapter.analyze(frames, qp)
        payloads = self._mask_payloads(analysis, header, self.layout, commit)
        stream = Chunk.pack(header, payloads)
        if commit:
            self.commit(header)
        return stream

    def _mask_payloads(self, analysis: NativeSymbols, header: ChunkHeader, layout: Layout,
                       commit: bool) -> tuple[bytes, ...]:
        layers = header.mode.layers
        order_gpu, bounds_gpu = layout.layer_order(layers)
        if layout.ev_prior is not None and layout.copy_stream is not None:
            layout.ev_prior.record()
            if commit:
                residuals = analysis.residuals
                if header.k_ref < layers:
                    residuals = residuals * layout.spatial_mask(layers, header.k_ref)
                self.adapter.render(header, header.k_ref, residuals, display=False)
            with torch.cuda.stream(layout.copy_stream):
                layout.copy_stream.wait_event(layout.ev_prior)
                layout.z_pin.copy_(analysis.hyper.permute(0, 2, 3, 1), non_blocking=True)
                active_ord = torch.nonzero(analysis.keep[order_gpu], as_tuple=False).squeeze(1)
                n_active = int(active_ord.numel())
                offsets_gpu = torch.searchsorted(active_ord, bounds_gpu)
                layout.offsets_pin[:layers + 1].copy_(offsets_gpu, non_blocking=True)
                if n_active:
                    compact_pos = order_gpu[active_ord]
                    layout.compact_packed_pin[:n_active].copy_(analysis.packed[compact_pos], non_blocking=True)
            layout.copy_stream.synchronize()
            return self.entropy.bank.encode_compacted(
                layout.z_pin_flat_np, header.qp * layout.z_channels, layout.z_channels,
                layout.compact_packed_pin[:n_active].numpy(),
                layout.offsets_pin[:layers + 1].numpy(), layers,
            )
        hyper = flat_nhwc(analysis.hyper).cpu().numpy()
        packed = analysis.packed.cpu().numpy()
        keep = analysis.keep.cpu().numpy()
        if commit:
            residuals = analysis.residuals
            if header.k_ref < layers:
                residuals = residuals * layout.spatial_mask(layers, header.k_ref)
            self.adapter.render(header, header.k_ref, residuals, display=False)
        return self.entropy.bank.encode_masked(
            hyper, header.qp * layout.z_channels, layout.z_channels,
            packed, keep, layout.plan, layers,
        )

class ProgressiveDecodeSession:
    def __init__(self, peer: "PHTDecoder", commit: bool):
        self.peer = peer
        self.parser = StreamReader()
        self.pending: list[bytes] = []
        self.stage = 0
        self.entropy_decodes = 0
        self.display_reconstructions = 0
        self.reference_committed = False
        self._allow_commit = commit
        self._ready = False
        self._cache: list[Tensor] | None = None
        self._feature_stage = 0
        self._failed = False

    @property
    def header(self) -> ChunkHeader:
        if self.parser.header is None:
            raise ValueError("the full header is required")
        return self.parser.header

    def _active(self) -> None:
        if self.peer.session is not self or self._failed:
            raise ValueError("chunk session is closed")

    def append_bytes(self, data: bytes, *, offset: int | None = None) -> None:
        self._active()
        self.pending.extend(self.parser.append_bytes(data, offset=offset))

    @torch.inference_mode()
    def decode_new_layers(self) -> int:
        self._active()
        try:
            batch: list[bytes] = []
            for payload in self.pending:
                if not self._ready:
                    self._decode_initial_record(payload)
                else:
                    batch.append(payload)
                    if (self._allow_commit and not self.reference_committed
                            and self.stage + len(batch) == self.header.k_ref):
                        self._decode_mask_batch(batch)
                        batch.clear()
            if batch:
                self._decode_mask_batch(batch)
        except (ValueError, RuntimeError):
            self._failed = True
            raise
        self.pending.clear()
        return self.stage

    def _decode_initial_record(self, payload: bytes) -> None:
        header = self.header
        self.peer.check_header(header)
        self._ready = True
        if header.mode.is_intra:
            self._cache = [self.peer.decode_intra(header, payload)]
            self.stage, self.reference_committed = 1, True
        else:
            self._decode_hyper(payload)
        self.entropy_decodes += 1

    def _decode_hyper(self, payload: bytes) -> None:
        header, peer = self.header, self.peer
        layout = peer.layout
        assert layout is not None
        layers = header.mode.layers
        # Overlap Window 1: GPU feature_adaptor + temporal_prior while CPU decodes z.
        peer.adapter.prepare_prior(header.qp)
        peer.entropy.bank.decode_z_into(
            payload, layout.z_pin_flat_np, header.qp * layout.z_channels, layout.z_channels
        )
        indexes, keep = peer.adapter.decode_prior_only(layout.z_pin_nchw, header.qp)
        layout.dense_gpu.zero_()
        self._dense = layout.dense_gpu
        order_gpu, bounds_gpu = layout.layer_order(layers)
        if layout.ev_prior is not None and layout.copy_stream is not None:
            layout.ev_prior.record()
            # Overlap Window 2: GPU feature_extractor (m_ctx) while copy_stream compacts
            # active symbols and CPU decodes y layers.
            peer.adapter.extract_context()
            with torch.cuda.stream(layout.copy_stream):
                layout.copy_stream.wait_event(layout.ev_prior)
                active_ord = torch.nonzero(keep[order_gpu], as_tuple=False).squeeze(1)
                n_active = int(active_ord.numel())
                self._compact_pos = order_gpu[active_ord]
                offsets_gpu = torch.searchsorted(active_ord, bounds_gpu)
                layout.offsets_pin[:layers + 1].copy_(offsets_gpu, non_blocking=True)
                if n_active:
                    layout.compact_idx_pin[:n_active].copy_(indexes[self._compact_pos], non_blocking=True)
            layout.copy_stream.synchronize()
        else:
            peer.adapter.extract_context()
            active_ord = torch.nonzero(keep[order_gpu], as_tuple=False).squeeze(1)
            n_active = int(active_ord.numel())
            self._compact_pos = order_gpu[active_ord]
            layout.offsets_pin[:layers + 1].copy_(torch.searchsorted(active_ord, bounds_gpu))
            if n_active:
                layout.compact_idx_pin[:n_active].copy_(indexes[self._compact_pos])
        self._n_active = n_active
        self._layer_offsets = layout.offsets_pin[:layers + 1].numpy()
        self._compact_idx = layout.compact_idx_pin[:n_active].numpy()
        self._compact_sym_np = layout.compact_sym_pin[:n_active].numpy()

    def _decode_mask_batch(self, batch: list[bytes]) -> None:
        peer, header = self.peer, self.header
        layout = peer.layout
        assert layout is not None
        start = self.stage
        layers = header.mode.layers
        peer.entropy.bank.decode_compacted_batch(
            batch, start, self._compact_idx, self._layer_offsets, self._compact_sym_np, layers,
        )
        s_off = int(self._layer_offsets[start])
        e_off = int(self._layer_offsets[start + len(batch)])
        if e_off > s_off:
            sym_gpu = layout.compact_sym_gpu[s_off:e_off]
            sym_gpu.copy_(layout.compact_sym_pin[s_off:e_off], non_blocking=True)
            self._dense.index_put_((self._compact_pos[s_off:e_off],), sym_gpu.to(torch.float16))
        self.entropy_decodes += len(batch)
        self.stage += len(batch)
        self._cache = None
        if self.stage == header.k_ref and self._allow_commit:
            self.commit_reference()

    def _render(self, display: bool) -> list[Tensor]:
        out = self.peer.adapter.render(self.header, self.stage, self.residuals(), display=display)
        self._feature_stage = self.stage
        return out

    @torch.inference_mode()
    def commit_reference(self) -> None:
        self._active()
        if self.reference_committed:
            return
        if self.stage != self.header.k_ref:
            raise MissingReference("the negotiated reference prefix has not arrived")
        if self._feature_stage != self.stage:
            self._render(display=False)
        self.peer.commit(self.header)
        self.reference_committed = True

    @torch.inference_mode()
    def reconstruct(self) -> list[Tensor]:
        self._active()
        if not self.stage:
            raise MissingReference("no complete display prefix")
        if self._cache is None:
            h = self.header
            frames = (self.peer.adapter.display_feature() if self._feature_stage == self.stage
                      else self._render(display=True))
            self.display_reconstructions += 1
            self._cache = [frame[..., :h.height, :h.width].clone() for frame in frames[:h.valid_frames]]
        return self._cache

    @torch.inference_mode()
    def reconstruct_if_due(self, now: float, playback_deadline: float, render_delay: float, *,
                           safety_margin: float = 0.0) -> list[Tensor] | None:
        """Lazily reconstruct only when the full chunk has arrived or the playout deadline is due."""
        self._active()
        if not self.stage:
            return None
        if should_reconstruct(now, playback_deadline, render_delay, self.stage,
                              self.header.mode.layers, safety_margin=safety_margin):
            return self.reconstruct()
        return None

    def residuals(self) -> Tensor:
        assert self.peer.layout is not None
        return self.peer.layout.to_spatial(self._dense)


class PHTDecoder(Peer):
    session: ProgressiveDecodeSession | None = None

    def begin_chunk(self, *, commit: bool = True) -> ProgressiveDecodeSession:
        self.session = ProgressiveDecodeSession(self, commit)
        return self.session

    def decode_prefix(self, prefix: bytes, *, commit: bool = True) -> ProgressiveDecodeSession:
        session = self.begin_chunk(commit=commit)
        session.append_bytes(prefix)
        session.decode_new_layers()
        return session

    def check_header(self, header: ChunkHeader) -> None:
        if header.mode.backend != self.backend:
            raise CorruptStream("PHT backend mismatch")
        if header.model != self.model_id:
            raise CorruptStream("PHT model/configuration identity mismatch")
        if header.mode.is_intra:
            if self.key is not None and (header.chunk_id <= self.key.chunk_id
                                         or header.reference_version <= self.key.version):
                raise MissingReference("stale refresh")
        elif self.key != ReferenceKey(header.parent_id, header.reference_version, header.height, header.width):
            raise MissingReference("required reference chunk or version is missing")

    def decode_intra(self, header: ChunkHeader, nal: bytes) -> Tensor:
        packet = NativeNAL().decode(nal, header.chunk_id)
        info = packet.info
        if not info.intra or (info.height, info.width, info.qp) != (header.height, header.width, header.qp):
            raise CorruptStream("PHT refresh and official I-frame metadata disagree")
        frames = decode_intra(self.intra, packet)
        self.install(header, frames)
        return frames[..., :info.height, :info.width].clone()
