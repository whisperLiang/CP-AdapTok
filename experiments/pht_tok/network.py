"""Replay the five frozen bandwidth traces with native or progressive access units."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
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
    clone_frames,
    exact_tuple,
    experiment_checkpoint,
    load_cohort_sources,
)
from pht_tok.config import EVALUATION_QPS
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


def calibration_sizes(weights, sources, backend):
    ep = Endpoints(weights, Case(backend))
    result = {}
    for qp in EVALUATION_QPS:
        sizes = {True: [], False: []}
        for source in sources:
            ep.reset()
            for unit in ep.case.units(len(source.rgb)):
                raw = ep.encode_native(source, unit, qp)
                sizes[unit.intra].append(network_sizes((len(raw),))[0])
        result[qp] = {kind: mean(values) for kind, values in sizes.items()}
    return result


def choose_qp(models, unit, budget):
    return max((qp for qp, counts in models.items() if counts[unit.intra] <= budget), default=min(models))


def display_score(frame_scores, done, source, unit):
    ready = [(unit.start + i) / source.fps + PLAYOUT for i in range(unit.valid)]
    shown = [row["psnr"] for row, deadline in zip(frame_scores, ready, strict=True) if done <= deadline]
    return len(shown), sum(shown) - 20 * (unit.valid - len(shown))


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


def session_replay(ep, method_label: str, source, trace, timing, models, quality, oracle: bool = False):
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
        if ep.case.mode is None:
            wire = ep.encode_native(source, unit, qp)
            boundaries = (len(wire),)
            min_stage = 1
        else:
            packet = ep.encode_progressive(source, unit, qp)
            boundaries = packet.prefix_boundaries
            min_stage = 1 if unit.intra else ep.case.reference
            if oracle:
                stage = oracle_prefix(
                    ep, packet, source, unit, trace, max(enc_free, transport.free), dec_free, dec_seconds, quality, min_stage
                )
            else:
                stage = max(
                    min_stage,
                    select_prefix(boundaries, estimate, deadline - max(enc_free, forecast_free), 0.0, dec_seconds, RTT / 2),
                )
            boundaries = boundaries[:stage]
            wire = packet.prefix(max_bytes=boundaries[-1])
        delivery = transport.send(enc_free, boundaries)
        timely_stage = delivery.stage_by(deadline, dec_seconds) if dec_free + dec_seconds <= deadline else 0
        received = max(min_stage, timely_stage) if ep.case.mode is not None else 1
        arrival = delivery.arrivals[received - 1]
        if arrival is None:
            raise ValueError("ordered lossless packet delivery required")
        dec_free = max(arrival, dec_free) + dec_seconds
        if ep.case.mode is None:
            frames = clone_frames(ep.decode_native(unit, wire), unit, source)
        else:
            frames = ep.decode_progressive(wire[:boundaries[received - 1]])
            exact_tuple(ep.tx.adapter.reference.tensors, ep.rx.adapter.reference.tensors, "network reference state")
        original = source.rgb[unit.start:unit.start + unit.valid]
        shown, score = display_score(quality.score(original, frames), dec_free, source, unit)
        rows.append({
            "source": source.name,
            "method": method_label + ("_oracle" if oracle else ""),
            "start": unit.start,
            "frames": unit.valid,
            "qp": qp,
            "encoded_ms": enc_free * 1000,
            "deadline_ms": deadline * 1000,
            "display_ms": dec_free * 1000,
            "stage_sent": len(boundaries),
            "stage_decoded": received,
            "payload_bytes": len(wire),
            "reference_bytes": boundaries[min_stage - 1],
            "wire_bytes": delivery.bytes_sent,
            "received_wire_bytes": delivery.bytes_received,
            "late_wire_bytes": delivery.bytes_sent - delivery.received_by(deadline),
            "feedback_bytes": FEEDBACK_BYTES,
            "on_time_frames": shown,
            "penalized_psnr_sum": score,
        })
        observations.append(delivery.observation)
        forecast_free = max(enc_free, forecast_free) + delivery.bytes_sent * 8 / estimate
    return rows


def summarize(rows):
    frames = sum(r["frames"] for r in rows)
    shown = sum(r["on_time_frames"] for r in rows)
    return {"frames": frames, "on_time_frames": shown, "on_time_fraction": shown / frames,
            "drop_penalized_psnr_db": sum(r["penalized_psnr_sum"] for r in rows) / frames,
            **{key: sum(r[key] for r in rows) for key in
               ("payload_bytes", "wire_bytes", "received_wire_bytes", "feedback_bytes", "late_wire_bytes", "reference_bytes")}}


def paired_video_intervals(rows: list[dict], source_names: list[str]) -> dict:
    by_video: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        by_video[row["method"], row["source"]].append(row)
    result = {}
    for backend in ("hts", "ld"):
        native = f"native_{backend}"
        controls = [summarize(by_video[native, name])["drop_penalized_psnr_db"] for name in source_names]
        for suffix in ("", "_oracle"):
            method = f"a3_{backend}_L16{suffix}"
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
def run_dynamic_network_suite(base_weights: Path, ckpt_root: Path, out_dir: Path, timing_table: Path) -> dict:
    with timing_table.open(newline="") as f:
        profiles = {r["method"]: r for r in csv.DictReader(f) if r.get("encode_ms_p50")}
    validate, reads = load_cohort_sources("validation")
    train_cal, train_reads = load_cohort_sources("calibration")
    quality = Quality(perceptual=False)

    models = {b: calibration_sizes(base_weights, train_cal[:2], b) for b in ("hts", "ld")}
    endpoints: list[tuple[str, Endpoints]] = []
    for backend in ("hts", "ld"):
        endpoints.append((f"native_{backend}", Endpoints(base_weights, Case(backend))))
        for label, layers in (("a0", 8), ("a3", 8), ("a3", 16)):
            weights = experiment_checkpoint(label, backend, base_weights, ckpt_root)
            endpoints.append((f"{label}_{backend}_L{layers}", Endpoints(weights, Case.progressive(backend, layers))))


    aggregate: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    intervals: dict[str, dict] = {}
    sources_names = sorted({s.name for s in validate})

    scenarios = traces()
    for scenario, trace in scenarios.items():
        scen_rows = []
        for label, ep in endpoints:
            timings = tuple(float(profiles[label][f"{side}_ms_p50"]) / 1000.0 for side in ("encode", "decode"))
            for oracle in ((False, True) if ep.case.mode is not None else (False,)):
                recs = [
                    r
                    for s in validate
                    for r in session_replay(ep, label, s, trace, timings, models[ep.case.backend], quality, oracle)
                ]
                scen_rows.extend(recs)
                aggregate.append({"trace": scenario, "method": recs[0]["method"], **summarize(recs)})
        details.extend({"trace": scenario, **r} for r in scen_rows)

        intervals[scenario] = paired_video_intervals(scen_rows, sources_names)
        print(f"[Dynamic Network] {scenario} complete", flush=True)

    write_csv(out_dir / "dynamic_network.csv", aggregate)
    evidence = {
        "reads": reads,
        "calibration_reads": train_reads,
        "paired_video_intervals": intervals,
        "traces_mbps": {k: t.knots for k, t in scenarios.items()},
        "playout_s": PLAYOUT,
        "rtt_s": RTT,
        "feedback_bytes_per_unit": FEEDBACK_BYTES,
        "units": details,
    }
    write_json(out_dir / "dynamic_evidence.json", evidence)
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-weights", type=Path, required=True)
    parser.add_argument("--ckpt-root", type=Path, required=True)
    parser.add_argument("--timings", type=Path, required=True, help="CSV with frozen per-method runtime medians")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    set_torch_env()
    with torch.cuda.stream(torch.cuda.Stream()):
        run_dynamic_network_suite(args.base_weights, args.ckpt_root, args.output, args.timings)


if __name__ == "__main__":
    main()
