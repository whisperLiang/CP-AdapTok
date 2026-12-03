"""Replay the five frozen bandwidth traces with native or progressive access units."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import torch

from common.artifacts import write_csv, write_json
from experiments.pht_tok.replay import (
    Case,
    Endpoints,
    Quality,
    Source,
    clone_frames,
    committed_reference,
    exact_tuple,
    load_cohort_sources,
    native_cases,
)
from pht_tok.bitstream import Chunk
from pht_tok.config import EVALUATION_QPS, NATIVE_FRAMES
from pht_tok.native.units import Unit
from pht_tok.streaming import Observation, RateTrace, Transport, goodput_at, network_sizes, select_prefix
from third_party.DCVC.src.utils.common import set_torch_env

PLAYOUT = 0.5
RTT = 0.04
FEEDBACK_BYTES = 48
INITIAL_BPS = 3e6


def traces():
    jitter = np.random.default_rng(272026).uniform(0.25, 8.0, 25)
    return {
        "stable": RateTrace(((0.0, 2.5),)),
        "pre_encode_change": RateTrace(((0.0, 7.0), (0.035, 0.8), (0.65, 5.0))),
        "post_encode_drop": RateTrace(((0.0, 7.0), (0.28, 0.35), (0.57, 7.0))),
        "recovery": RateTrace(((0.0, 0.4), (0.52, 9.0), (1.25, 2.4))),
        "random": RateTrace(tuple((i * 0.09, float(rate)) for i, rate in enumerate(jitter))),
    }


def calibration_sizes(ep, sources):
    result = {}
    for qp in EVALUATION_QPS:
        sizes = {True: [], False: []}
        for source in sources:
            ep.reset()
            for unit in ep.case.units(len(source.rgb)):
                if ep.case.mode is None:
                    boundaries = (len(ep.encode_native(source, unit, qp)),)
                else:
                    packet = ep.encode_progressive(source, unit, qp)
                    minimum = 1 if unit.intra else minimum_delivery_stage(ep.case)
                    boundaries = packet.prefix_boundaries[:minimum]
                sizes[unit.intra].append(network_sizes(boundaries)[-1])
        result[qp] = {kind: mean(values) for kind, values in sizes.items()}
    return result


def choose_qp(models, unit, budget):
    return max((qp for qp, counts in models.items() if counts[unit.intra] <= budget), default=min(models))


def display_score(frame_scores, done, source, unit):
    deadlines = [(unit.start + i) / source.fps + PLAYOUT for i in range(unit.valid)]
    shown = [row for row, deadline in zip(frame_scores, deadlines, strict=True) if done <= deadline]
    dropped = unit.valid - len(shown)
    return len(shown), sum(row["psnr"] for row in shown) - 20 * dropped, sum(row["lpips"] for row in shown)


def minimum_delivery_stage(case: Case) -> int:
    if case.mode is not None and case.method == "pht_tok_full":
        return case.mode.layers
    return case.reference


def eligible(trace, starts, wire_sizes, decode_free, decode, deadline):
    return tuple(i for i, size in enumerate(wire_sizes, 1)
                 if max(trace.finish(starts, size) + RTT / 2, decode_free) + decode <= deadline)


def oracle_prefix(ep, packet, source, unit, trace, link_ready, decoder_ready, dec_seconds, quality, min_stage: int):
    if unit.intra:
        return 1
    first_deadline = unit.start / source.fps + PLAYOUT
    elig = [
        s for s in eligible(trace, link_ready, network_sizes(packet.prefix_boundaries), decoder_ready, dec_seconds, first_deadline)
        if s >= min_stage
    ]
    if not elig:
        return min_stage
    original = source.rgb[unit.start:unit.start + unit.valid]
    values = []
    for stage in elig:
        prefix = packet.prefix(max_bytes=packet.prefix_boundaries[stage - 1])
        frames = ep.rx.decode_prefix(prefix, commit=False).reconstruct()
        values.append(mean(row["psnr"] for row in quality.score(original, frames)))
    return max(zip(values, elig, strict=True), key=lambda pt: (pt[0], -pt[1]))[1]


def decode_delivered(ep: Endpoints, source: Source, unit: Unit, wire: bytes, stage: int, boundaries: tuple[int, ...]):
    if ep.case.mode is None:
        return clone_frames(ep.decode_native(unit, wire), unit, source)
    frames = ep.decode_progressive(wire[:boundaries[stage - 1]])
    exact_tuple(committed_reference(ep.tx).tensors, committed_reference(ep.rx).tensors, "network reference state")
    return frames


def packet_for_delivery(
    ep: Endpoints,
    source: Source,
    unit: Unit,
    qp: int,
    choose: Callable[[Chunk, int], int],
) -> tuple[bytes, tuple[int, ...], int, int]:
    if ep.case.mode is None:
        raw = ep.encode_native(source, unit, qp)
        return raw, (len(raw),), 1, len(raw)
    packet = ep.encode_progressive(source, unit, qp)
    minimum = 1 if unit.intra else minimum_delivery_stage(ep.case)
    reference = 1 if unit.intra else ep.case.reference
    boundaries = packet.prefix_boundaries[:choose(packet, minimum)]
    return packet.prefix(max_bytes=boundaries[-1]), boundaries, minimum, boundaries[reference - 1]


def session_replay(
    ep: Endpoints, source: Source, trace: RateTrace, timing: tuple[float, float], models: dict, quality: Quality,
    oracle_quality: Quality | None = None,
):
    ep.reset()
    transport = Transport(trace, seed=272026, rtt_seconds=RTT)
    enc_seconds, dec_seconds = timing
    observations: list[Observation] = []
    rows = []
    enc_free = dec_free = forecast_free = 0.0
    for unit in ep.case.units(len(source.rgb)):
        acquired = (unit.start + unit.valid - 1) / source.fps
        start = max(acquired, enc_free)
        deadline = unit.start / source.fps + PLAYOUT
        estimate = goodput_at(tuple(observations), start, INITIAL_BPS)
        predicted_start = max(start, forecast_free)
        budget = max(
            0.0,
            min(deadline - predicted_start - enc_seconds - dec_seconds - RTT / 2, unit.coded / source.fps),
        ) * estimate / 8
        qp = choose_qp(models, unit, budget)
        enc_free = start + enc_seconds
        def choose(packet: Chunk, minimum: int) -> int:
            if oracle_quality is not None:
                return oracle_prefix(ep, packet, source, unit, trace, max(enc_free, transport.free),
                                     dec_free, dec_seconds, oracle_quality, minimum)
            deadline_window = deadline - max(enc_free, forecast_free)
            return max(minimum, select_prefix(packet.prefix_boundaries, estimate, deadline_window, 0.0, dec_seconds, RTT / 2))

        wire, boundaries, min_stage, reference_bytes = packet_for_delivery(ep, source, unit, qp, choose)
        delivery = transport.send(enc_free, boundaries)
        timely_stage = delivery.stage_by(deadline, dec_seconds) if dec_free + dec_seconds <= deadline else 0
        received = max(min_stage, timely_stage)
        arrival = delivery.arrivals[received - 1]
        if arrival is None:
            raise ValueError("ordered lossless packet delivery required")
        dec_free = max(arrival, dec_free) + dec_seconds
        frames = decode_delivered(ep, source, unit, wire, received, boundaries)
        original = source.rgb[unit.start:unit.start + unit.valid]
        shown, score, lpips = display_score(quality.score(original, frames), dec_free, source, unit)
        rows.append({
            "source": source.name,
            "method": ep.case.name if oracle_quality is None else ep.case.name.replace("pht_tok_", "pht_tok_oracle_", 1),
            "start": unit.start,
            "frames": unit.valid,
            "qp": qp,
            "encoded_ms": enc_free * 1000,
            "deadline_ms": deadline * 1000,
            "display_ms": dec_free * 1000,
            "stage_sent": len(boundaries),
            "stage_decoded": received,
            "payload_bytes": len(wire),
            "reference_bytes": reference_bytes,
            "wire_bytes": delivery.bytes_sent,
            "received_wire_bytes": delivery.bytes_received,
            "late_wire_bytes": delivery.bytes_sent - delivery.received_by(deadline),
            "feedback_bytes": FEEDBACK_BYTES,
            "on_time_frames": shown,
            "penalized_psnr_sum": score,
            "shown_lpips_sum": lpips,
        })
        observations.append(delivery.observation)
        forecast_free = max(enc_free, forecast_free) + delivery.bytes_sent * 8 / estimate
    return rows


def summarize(rows):
    frames = sum(r["frames"] for r in rows)
    shown = sum(r["on_time_frames"] for r in rows)
    return {"frames": frames, "on_time_frames": shown, "on_time_fraction": shown / frames,
            "on_time_lpips": sum(r["shown_lpips_sum"] for r in rows) / shown if shown else None,
            "drop_penalized_psnr_db": sum(r["penalized_psnr_sum"] for r in rows) / frames,
            **{key: sum(r[key] for r in rows) for key in
               ("payload_bytes", "wire_bytes", "received_wire_bytes", "feedback_bytes", "late_wire_bytes", "reference_bytes")}}


def paired_video_intervals(rows: list[dict], source_names: list[str]) -> dict:
    by_video: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        by_video[row["method"], row["source"]].append(row)
    result = {}
    for backend in NATIVE_FRAMES:
        native = Case(backend).name
        controls = [summarize(by_video[native, name])["drop_penalized_psnr_db"] for name in source_names]
        methods = sorted({case for case, _ in by_video if case != native and
                          (case.endswith(f"_{backend}") or f"_{backend}_L" in case)})
        for method in methods:
            scores = [summarize(by_video[method, name])["drop_penalized_psnr_db"] for name in source_names]
            values = [score - control for score, control in zip(scores, controls, strict=True)]
            draws = np.random.default_rng(272026).choice(values, (10000, len(values)), replace=True).mean(axis=1)
            result[f"{method}_minus_{native}"] = {
                "mean_db": float(np.mean(values)),
                "per_video_db": dict(zip(source_names, values, strict=True)),
                "bootstrap_95_db": np.percentile(draws, [2.5, 97.5]).tolist(),
            }
    return result


@torch.inference_mode()
def run_dynamic_network_suite(base_weights: Path, weights: Path, out_dir: Path, timing_table: Path, layers: int) -> dict:
    with timing_table.open(newline="") as f:
        profiles = {r["method"]: r for r in csv.DictReader(f) if r.get("encode_ms_p50")}
    validate, reads = load_cohort_sources("validation")
    train_cal, train_reads = load_cohort_sources("calibration")
    quality = Quality(metrics=("lpips",))
    oracle_quality = Quality(perceptual=False)
    scenarios = traces()
    detail: dict[str, list[dict[str, Any]]] = {name: [] for name in scenarios}
    for backend in NATIVE_FRAMES:
        specs = [*native_cases(base_weights, weights, backend),
                 (weights, Case.progressive(backend, layers, method="pht_tok_full")),
                 (weights, Case.progressive(backend, layers))]
        for directory, case in specs:
            ep = Endpoints(directory, case)
            row = profiles[case.name]
            if (row["intra_sha256"], row["video_sha256"]) != ep.weight_hashes:
                raise ValueError(f"runtime measurements for {case.name} came from different checkpoints")
            timing = float(row["encode_ms_p50"]) / 1000, float(row["decode_ms_p50"]) / 1000
            models = calibration_sizes(ep, train_cal[:2])
            for scenario, trace in scenarios.items():
                for score in (None, oracle_quality) if case.method == "pht_tok" else (None,):
                    for source in validate:
                        detail[scenario].extend(session_replay(ep, source, trace, timing, models, quality, score))
            del ep
            print(f"Dynamic replay {case.name} complete", flush=True)

    aggregate: list[dict[str, Any]] = []
    intervals = {}
    source_names = sorted({s.name for s in validate})
    for scenario, rows in detail.items():
        for method in sorted({row["method"] for row in rows}):
            aggregate.append({"trace": scenario, "method": method,
                              **summarize([row for row in rows if row["method"] == method])})
        intervals[scenario] = paired_video_intervals(rows, source_names)

    write_csv(out_dir / "dynamic_network.csv", aggregate)
    evidence = {
        "reads": reads,
        "calibration_reads": train_reads,
        "paired_video_intervals": intervals,
        "traces_mbps": {k: t.knots for k, t in scenarios.items()},
        "playout_s": PLAYOUT,
        "rtt_s": RTT,
        "feedback_bytes_per_unit": FEEDBACK_BYTES,
        "units": [{"trace": scenario, **row} for scenario, rows in detail.items() for row in rows],
        "layers": layers,
        "online_lpips_denominator": "frames presented by their deadlines",
        "missing_frame_psnr_db": -20,
    }
    write_json(out_dir / "dynamic_evidence.json", evidence)
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-weights", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--layers", type=int, choices=(8, 16), default=8)
    parser.add_argument("--timings", type=Path, required=True, help="CSV with frozen per-method runtime medians")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    set_torch_env()
    with torch.cuda.stream(torch.cuda.Stream()):
        run_dynamic_network_suite(args.base_weights, args.weights, args.output, args.timings, args.layers)


if __name__ == "__main__":
    main()
