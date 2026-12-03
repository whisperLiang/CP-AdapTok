"""Audited inputs, physical access units and quality ledgers shared across experiments."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import Tensor

from common.inputs import COHORT, inputs, published_uvg_path, source_clips
from common.metrics import MetricSuite, metric_hashes
from experiments.pht_tok.checkpoints import verify_base_weights
from pht_tok import PHTTok
from pht_tok.bitstream import Mode
from pht_tok.config import (
    NATIVE_FRAMES,
    RESET_INTERVAL,
    SKIP_THRESHOLD,
    CodecConfig,
    official_video_filename,
    resolve_checkpoint_bundle,
)
from pht_tok.media import NATIVE_SHAPE
from pht_tok.native.adapter import NativeNetworks
from pht_tok.native.units import NativeSchedule, Unit
from pht_tok.native.wire import NativeNAL
from pht_tok.official_adapter import Reference
from third_party.DCVC.src.utils.transforms import rgb2ycbcr, ycbcr2rgb, ycbcr420_to_444_np
from third_party.DCVC.src.utils.video_reader import YUV420Reader

HEIGHT, WIDTH = NATIVE_SHAPE
EXPECTED_VALIDATION_READS = {"train": 0, "validation": 174, "test": 0}


def load_cohort_sources(split: str) -> tuple[list[Source], dict]:
    if split not in ("calibration", "validation", "fit"):
        raise ValueError(f"unsupported split: {split}")
    reader, plans = inputs()
    clips = source_clips(reader, plans[split])
    expected = EXPECTED_VALIDATION_READS if split == "validation" else {
        "train": sum(plan.length for plan in plans[split]), "validation": 0, "test": 0,
    }
    if reader.counts != expected:
        raise RuntimeError(f"audited {split} pixel reads differed: {reader.counts}")
    return [Source(x.clip.video, x.fps, x.rgb, rgb2ycbcr(x.rgb).half() - 0.5) for x in clips], reader.counts


@dataclass(frozen=True, slots=True)
class Source:
    name: str
    fps: float
    rgb: Tensor
    yuv: Tensor


def uvg_source(path: Path, count: int) -> Source:
    with YUV420Reader(str(published_uvg_path(path)), WIDTH, HEIGHT) as reader:
        frames = [ycbcr420_to_444_np(*reader.read_one_frame()) for _ in range(count)]
    yuv = torch.from_numpy(np.stack(frames)).cuda().half() / 255 - 0.5
    rgb = ycbcr2rgb(yuv.float() + 0.5)
    return Source("UVG:ShakeNDry", 120, rgb, yuv)


class Quality:
    def __init__(self, perceptual: bool = True, metrics: tuple[str, ...] = ("lpips", "dists", "ms-ssim")):
        self.names = metrics if perceptual else ()
        if perceptual:
            if metric_hashes() != json.loads(COHORT.read_text())["metric_weights"]:
                raise ValueError("perceptual weights differ from the frozen source identity")
            self.metrics = MetricSuite("cuda", self.names)
            if self.metrics.errors:
                raise RuntimeError(self.metrics.errors)
            for name in self.names:
                if name == "ms-ssim":
                    continue
                self.metrics.networks[name].to(memory_format=torch.channels_last)

    def score(self, source: Tensor, decoded: list[Tensor]) -> list[dict]:
        output = ycbcr2rgb(torch.cat(decoded)[..., :HEIGHT, :WIDTH] + 0.5).float()
        return self.score_rgb(source, output)

    def score_rgb(self, source: Tensor, output: Tensor) -> list[dict]:
        original = source.float().contiguous(memory_format=torch.channels_last)
        error = (output - original).square().mean(dim=(1, 2, 3))
        columns = {"mse": error, "psnr": -10 * error.clamp_min(1e-12).log10()}
        if self.names:
            measured: dict[str, list[Tensor]] = {name: [] for name in self.names}
            for a, b in zip(original.split(4), output.split(4), strict=True):
                for name in measured:
                    measured[name].append(self._score_metric(name, a, b).reshape(-1))
            columns.update({name: torch.cat(values) for name, values in measured.items()})
        return [dict(zip(columns, row, strict=True)) for row in torch.stack(tuple(columns.values())).T.tolist()]

    def _score_metric(self, name: str, a: Tensor, b: Tensor) -> Tensor:
        metric = self.metrics.networks[name]
        if name == "lpips":
            return metric(a * 2 - 1, b * 2 - 1)
        if name == "dists":
            return metric(a, b, batch_average=False)
        return metric(a, b, data_range=1.0, size_average=False)


def summarize_quality(rows: list[dict]) -> dict:
    per_frame = [item for row in rows for item in row["frame_metrics"]]
    stats = {metric: mean(item[metric] for item in per_frame) for metric in per_frame[0]}
    return {"frames": len(per_frame), "global_psnr": float(-10 * np.log10(stats["mse"])), **stats}


def summarize(rows: list[dict]) -> dict:
    quality = summarize_quality(rows)
    count = quality["frames"]
    bits = sum(row["bytes"] for row in rows) * 8
    seconds = sum(row["unit_valid"] / row["fps"] for row in rows)
    return {"frames": count, "bytes": bits // 8, "bpp": bits / (count * HEIGHT * WIDTH),
            "mbps": bits / seconds / 1e6, **quality}


def ledger_row(source: Source, unit: Unit, qp: int, method: str, stage: int, size: int,
               frames: list[dict]) -> dict:
    return {"source": source.name, "fps": source.fps, "start": unit.start, "unit_valid": unit.valid,
            "tail_padding": unit.coded - unit.valid, "qp": qp, "intra": unit.intra, "reset": unit.reset,
            "method": method, "stage": stage, "bytes": size, "frame_metrics": frames}


def aggregate_curves(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], row["qp"], row["stage"]].append(row)
    return [{"method": method, "qp": qp, "stage": stage, **summarize(groups[method, qp, stage])}
            for method, qp, stage in sorted(groups)]


def official_encode(stock, source, unit, qp, writer):
    frames = source.yuv[unit.start:unit.start + unit.valid]
    return writer.encode(stock.encode_centered(frames, unit, qp))


def official_decode(stock, unit, wire, reader):
    base = reader.decode(wire, unit.start)
    return stock.decode(base)


@dataclass(frozen=True, slots=True)
class Case:
    backend: str
    mode: Mode | None = None
    reference: int = 0
    method: str = "native_dcvc"

    @classmethod
    def progressive(cls, backend: str, layers: int = 8, reference: int | None = None, *,
                    method: str = "pht_tok") -> Case:
        config = CodecConfig(backend, layers, reference)
        return cls(backend, config.mode, config.reference_layers, method)

    @property
    def name(self) -> str:
        base = f"{self.method}_{self.backend}"
        return base if self.mode is None else f"{base}_L{self.mode.layers}"

    def units(self, count: int) -> list[Unit]:
        return list(NativeSchedule(NATIVE_FRAMES[self.backend], reset_interval=RESET_INTERVAL).units(count))


def native_cases(base_weights: Path, weights: Path, backend: str):
    yield base_weights, Case(backend)
    yield weights, Case(backend, method="matched_native")


class Endpoints:
    def __init__(self, weights, case: Case):
        self.case = case
        if case.mode is not None:
            endpoint = PHTTok(case.backend, weights, layers=case.mode.layers, reference_layers=case.reference)
            self.weight_hashes = endpoint.weight_hashes
            self.tx = endpoint.create_pht_encoder()
            self.rx = endpoint.create_pht_decoder()
        else:
            if case.method == "native_dcvc":
                verified = verify_base_weights(weights, "image", case.backend)
                self.weight_hashes = (verified["image"], verified[case.backend])
                filename = official_video_filename(case.backend)
            else:
                _, _, self.weight_hashes = resolve_checkpoint_bundle(weights, case.backend, SKIP_THRESHOLD)
                filename = None
            build = partial(NativeNetworks, weights, case.backend, SKIP_THRESHOLD, video_filename=filename)
            self.native_tx, self.native_rx = build(), build()
        self.reset()

    def reset(self):
        self.writer, self.reader = NativeNAL(), NativeNAL()
        if self.case.mode is not None:
            self.tx.key = self.rx.key = None
            self.rx.session = None

    def encode_native(self, source, unit, qp):
        return official_encode(self.native_tx, source, unit, qp, self.writer)

    def decode_native(self, unit, wire):
        return official_decode(self.native_rx, unit, wire, self.reader)

    def encode_progressive(self, source, unit, qp):
        frames = source.yuv[unit.start:unit.start + unit.valid]
        if unit.intra:
            return self.tx.encode_intra(frames, qp, unit.start)
        return self.tx.encode_chunk_once(frames, qp, unit.start, self.case.reference,
                                         mode=self.case.mode, reset=unit.reset)

    def decode_progressive(self, payload):
        return self.rx.decode_prefix(payload).reconstruct()


def clone_frames(frames, unit, source):
    h, w = source.yuv.shape[-2:]
    return [frame[..., :h, :w].clone() for frame in frames[:unit.valid]]


def score_clip(source, units, physical, images, qp, method, stage, quality):
    per_frame = quality.score(source.rgb, images)
    return [ledger_row(source, unit, qp, method, stage, size,
                       per_frame[unit.start:unit.start + unit.valid])
            for unit, size in zip(units, physical, strict=True)]


def native_rd(source, endpoints, qp, quality):
    endpoints.reset()
    units = endpoints.case.units(len(source.rgb))
    packets = [endpoints.encode_native(source, u, qp) for u in units]
    frames = []
    for unit, packet in zip(units, packets, strict=True):
        frames.extend(clone_frames(endpoints.decode_native(unit, packet), unit, source))
    return score_clip(source, units, list(map(len, packets)), frames, qp, endpoints.case.name, 1, quality)


def committed_reference(peer) -> Reference:
    reference = peer.adapter.reference
    if reference is None:
        raise RuntimeError("expected a committed reference")
    return reference


def exact_tuple(left, right, label):
    if not all(torch.equal(a, b) for a, b in zip(left, right, strict=True)):
        raise ValueError(f"strict comparison failed for {label}")


def verify_full(ep, native, session, source, unit, expected, received):
    exact_tuple(received, clone_frames(expected, unit, source), "native reconstruction")
    native_state = native.native_rx.video.proxy.audit_reference(unit.intra or unit.reset)
    exact_tuple(committed_reference(ep.rx).tensors, native_state, "official reference tensors")
    if not unit.intra:
        z, y, indexes, keep = native.native_rx.video.proxy.pht_symbols(False)
        pz, _, pindexes, pkeep = ep.rx.adapter.proxy.pht_symbols(False)
        exact_tuple((pz, session.residuals(), pindexes, pkeep), (z, y, indexes, keep),
                    "physically decoded native integers, indexes and skip mask")
