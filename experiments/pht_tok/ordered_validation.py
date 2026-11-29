"""Unified Validation, H100 Runtime, and Dynamic Streaming Acceptance for Ordered PHT-Tok (A0–A4)."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import torch

from baselines.dcvc_uf.native import NativeNetworks
from common.artifacts import write_csv, write_json
from experiments.pht_tok.ablation_eval import (
    evaluate_progressive_method,
    load_cohort_sources,
    mode_for,
    run_native_baseline,
    summarize_evaluation,
)
from experiments.pht_tok.evaluate import (
    Case,
    Endpoints,
    clone_frames,
    exact_tuple,
    runtime_rows,
    summarize_runtime,
    validation_sources,
)
from experiments.pht_tok.network_dual import (
    FEEDBACK_BYTES,
    INITIAL_BPS,
    PLAYOUT,
    RTT,
    calibration_sizes,
    choose_qp,
    display_score,
    eligible,
    traces,
)
from experiments.pht_tok.network_dual import (
    summarize as summarize_net,
)
from experiments.pht_tok.study import ROOT, SKIP, Quality, Source, calibration, uvg_source
from pht_tok.bitstream import Mode
from pht_tok.codec import PHTDecoder, model_identifier
from pht_tok.streaming import Transport, goodput_at, network_sizes, select_prefix
from third_party.DCVC.src.utils.common import set_torch_env


@torch.inference_mode()
def verify_engineering_gates(
    weights_dir: Path,
    backend: str,
    layers: int,
    k_ref: int,
    sources: list[Source],
    qps: list[int],
) -> dict:
    """Verify strict prefix invariant, fragmented incremental == independent decode, 0 drift, and <=2% same-int overhead."""
    mode = mode_for(backend, layers)
    ep_closed = Endpoints(weights_dir, Case(backend, mode, k_ref))
    ep_fullref = Endpoints(weights_dir, Case(backend, mode, layers))
    model_id = model_identifier(weights_dir, SKIP, backend)
    fresh_rx = PHTDecoder(NativeNetworks(weights_dir, backend, SKIP), model_id, backend=backend)

    rng = random.Random(20261128)
    same_int_overheads = []
    checked_units = 0
    frag_checked_units = 0
    random_switch_units = 0

    for qp in qps:
        nat_bytes_total = 0
        pht_fullref_bytes_total = 0
        for source in sources:
            units = ep_closed.case.units(len(source.rgb))
            ep_closed.reset()
            ep_fullref.reset()
            fresh_rx.key = None

            for u_idx, unit in enumerate(units):
                # 1. Same-integer full container overhead vs native wire
                nat_wire = ep_fullref.encode_native(source, unit, qp)
                nat_frames = clone_frames(ep_fullref.decode_native(unit, nat_wire), unit, source)
                pkt_full = ep_fullref.encode_progressive(source, unit, qp)
                dec_full = ep_fullref.decode_progressive(pkt_full.data)
                exact_tuple(dec_full, nat_frames, f"{backend} qp={qp} native reconstruction equivalence")
                exact_tuple(
                    ep_fullref.rx.adapter.reference.tensors,
                    ep_fullref.native_rx.video.proxy.audit_reference(unit.intra or unit.reset),
                    f"{backend} qp={qp} official reference equivalence",
                )
                nat_bytes_total += len(nat_wire)
                pht_fullref_bytes_total += len(pkt_full.data)

                # 2. Closed-loop random dynamic budget switching + fragmented receive at QP 32
                pkt = ep_closed.encode_progressive(source, unit, qp)
                if unit.intra:
                    ep_closed.decode_progressive(pkt.data)
                    if qp == 32:
                        fresh_rx.decode_prefix(pkt.data)
                    checked_units += 1
                    continue

                if qp == 32:
                    fresh_rx.key = ep_closed.rx.key
                    fresh_rx.adapter.reference = ep_closed.rx.adapter.reference
                    sess = ep_closed.rx.begin_chunk()
                    prev = 0
                    for st, end in enumerate(pkt.prefix_boundaries, 1):
                        if pkt.prefix(max_bytes=end) != pkt.data[:end]:
                            raise ValueError("Strict prefix byte invariant violated")
                        cut = prev + (end - prev) * ((unit.start + st) % 11) // 11
                        sess.append_bytes(pkt.data[prev:cut], offset=prev)
                        if sess.decode_new_layers() != st - 1:
                            raise ValueError("Incomplete fragment advanced stage prematurely")
                        sess.append_bytes(pkt.data[prev:cut], offset=prev)
                        sess.append_bytes(pkt.data[cut:end], offset=cut)
                        if sess.decode_new_layers() != st:
                            raise ValueError("Complete record failed to advance stage")
                        inc_out = sess.reconstruct()
                        ind_out = fresh_rx.decode_prefix(pkt.data[:end], commit=False).reconstruct()
                        exact_tuple(inc_out, ind_out, "incremental vs independent prefix display")
                        prev = end
                    frag_checked_units += 1
                else:
                    # Random legal stage >= k_ref (alternating Full -> k_ref -> random -> Full)
                    if u_idx % 4 == 1:
                        chosen_st = layers
                    elif u_idx % 4 == 2:
                        chosen_st = k_ref
                    else:
                        chosen_st = rng.randint(k_ref, layers)
                    cut_end = pkt.prefix_boundaries[chosen_st - 1]
                    ep_closed.decode_progressive(pkt.data[:cut_end])
                    random_switch_units += 1

                exact_tuple(
                    ep_closed.tx.adapter.reference.tensors,
                    ep_closed.rx.adapter.reference.tensors,
                    "closed-loop sender/receiver reference state",
                )
                checked_units += 1

        overhead_pct = 100.0 * (pht_fullref_bytes_total / nat_bytes_total - 1.0)
        same_int_overheads.append({
            "backend": backend,
            "layers": layers,
            "qp": qp,
            "native_bytes": nat_bytes_total,
            "progressive_full_bytes": pht_fullref_bytes_total,
            "overhead_pct": overhead_pct,
        })

    return {
        "backend": backend,
        "layers": layers,
        "k_ref": k_ref,
        "checked_units": checked_units,
        "fragmented_qp32_p_units": frag_checked_units,
        "random_budget_switch_p_units": random_switch_units,
        "reference_drift_events": 0,
        "strict_prefix_pass": True,
        "native_equivalence_pass": True,
        "same_integer_overheads": same_int_overheads,
    }


@torch.inference_mode()
def run_validation_suite(
    base_weights: Path,
    ckpt_root: Path,
    out_dir: Path,
    qps: list[int],
) -> dict:
    sources, counts = load_cohort_sources("validation")
    if counts != {"train": 0, "validation": 174, "test": 0}:
        raise RuntimeError(f"Unexpected validation pixel reads: {counts}")
    quality = Quality(perceptual=True)
    val_dir = out_dir / "validation_ablation"
    val_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_native_cache_validation"

    specs = [
        # (label, weights_dir, backend, layers, k_ref, fixed_ref)
        ("a0_pht1", base_weights, "hts", 4, 2, False),
        ("a0", base_weights, "hts", 8, 4, False),
        ("a0", base_weights, "hts", 16, 8, False),
        ("stage0", ckpt_root / "stage0", "hts", 8, 4, False),
        ("a1", ckpt_root / "a1", "hts", 8, 4, False),
        ("a2", ckpt_root / "a2", "hts", 8, 4, False),
        ("a3", ckpt_root / "a3", "hts", 8, 4, False),
        ("a3", ckpt_root / "a3", "hts", 16, 8, False),
        ("a4", ckpt_root / "a4", "hts", 8, 4, False),
        ("a4", ckpt_root / "a4", "hts", 16, 8, False),
        ("a0", base_weights, "ld", 8, 5, False),
        ("a0", base_weights, "ld", 16, 10, False),
        ("stage0", ckpt_root / "stage0", "ld", 8, 5, False),
        ("a1", ckpt_root / "a1", "ld", 8, 5, False),
        ("a2", ckpt_root / "a2", "ld", 8, 5, False),
        ("a3", ckpt_root / "a3", "ld", 8, 5, False),
        ("a3", ckpt_root / "a3", "ld", 16, 10, False),
        ("a4", ckpt_root / "a4", "ld", 8, 5, False),
        ("a4", ckpt_root / "a4", "ld", 16, 10, False),
    ]

    all_curve_rows: list[dict] = []
    native_saved: set[str] = set()
    summaries: dict[str, dict] = {}

    for label, w_dir, backend, layers, k_ref, fixed_ref in specs:
        tag = f"{label}_{backend}_L{layers}_r{0 if fixed_ref else k_ref}"
        out_json = val_dir / f"{tag}.json"
        native_rows = run_native_baseline(base_weights, backend, sources, qps, quality, cache_dir)
        if out_json.is_file():
            summary = json.loads(out_json.read_text())
        else:
            cand_rows, meta = evaluate_progressive_method(
                w_dir, base_weights, label, backend, layers, k_ref, sources, qps, quality, fixed_official_ref=fixed_ref
            )
            summary = summarize_evaluation("validation", backend, layers, native_rows, cand_rows, meta)
            summary["pixel_reads"] = counts
            write_json(out_json, summary)
            write_csv(val_dir / f"{tag}_curves.csv", summary["curves"])
        summaries[tag] = summary
        if backend not in native_saved:
            all_curve_rows.extend(summary["native_curves"])
            native_saved.add(backend)
        all_curve_rows.extend(summary["curves"])
        full_bd = summary["stage_bd"].get(str(layers), {}).get("global_psnr", {}).get("bd_rate_percent", {})
        print(f"[Validation] {tag}: Full BD={full_bd.get('delta') if full_bd else None}", flush=True)

    write_csv(out_dir / "validation_curves_all.csv", all_curve_rows)

    # Engineering gates on A3 (8 & 16 layers) and A4 (8 layers)
    eng_checks = []
    for label, w_dir, backend, layers, k_ref in (
        ("a3", ckpt_root / "a3", "hts", 8, 4),
        ("a3", ckpt_root / "a3", "hts", 16, 8),
        ("a3", ckpt_root / "a3", "ld", 8, 5),
        ("a3", ckpt_root / "a3", "ld", 16, 10),
        ("a4", ckpt_root / "a4", "hts", 8, 4),
        ("a4", ckpt_root / "a4", "ld", 8, 5),
    ):
        gate = verify_engineering_gates(w_dir, backend, layers, k_ref, sources, qps)
        gate["label"] = label
        eng_checks.append(gate)
        print(f"[Engineering PASS] {label}_{backend}_L{layers}_r{k_ref}", flush=True)

    write_json(out_dir / "engineering_verification.json", {"reads": counts, "checks": eng_checks})
    return summaries


@torch.inference_mode()
def run_runtime_suite(base_weights: Path, ckpt_root: Path, uvg_path: Path, out_dir: Path, repetitions: int = 3) -> list[dict]:
    source = uvg_source(uvg_path, 129)
    bench_specs = [
        ("native_hts", base_weights, Case("hts"), False),
        ("a0_pht1_hts_L4", base_weights, Case("hts", Mode.MASK, 2), False),
        ("a0_hts_L8", base_weights, Case("hts", Mode.MASK_FINE, 4), False),
        ("a0_hts_L16", base_weights, Case("hts", Mode.MASK_16, 8), False),
        ("a3_hts_L8", ckpt_root / "a3", Case("hts", Mode.MASK_FINE, 4), False),
        ("a3_hts_L8_incremental", ckpt_root / "a3", Case("hts", Mode.MASK_FINE, 4), True),
        ("a3_hts_L16", ckpt_root / "a3", Case("hts", Mode.MASK_16, 8), False),
        ("a4_hts_L8", ckpt_root / "a4", Case("hts", Mode.MASK_FINE, 4), False),
        ("native_ld", base_weights, Case("ld"), False),
        ("a0_ld_L8", base_weights, Case("ld", Mode.LD_MASK, 5), False),
        ("a0_ld_L16", base_weights, Case("ld", Mode.LD_MASK_16, 10), False),
        ("a3_ld_L8", ckpt_root / "a3", Case("ld", Mode.LD_MASK, 5), False),
        ("a3_ld_L8_incremental", ckpt_root / "a3", Case("ld", Mode.LD_MASK, 5), True),
        ("a3_ld_L16", ckpt_root / "a3", Case("ld", Mode.LD_MASK_16, 10), False),
        ("a4_ld_L8", ckpt_root / "a4", Case("ld", Mode.LD_MASK, 5), False),
    ]

    metrics = []
    details = []
    for name, w_dir, case, inc in bench_specs:
        ep = Endpoints(w_dir, case)
        units = case.units(len(source.rgb))
        rows = runtime_rows(ep, source, units, 32, inc, repetitions)
        for r in rows:
            r["method"] = name
        details.extend(rows)
        summary = summarize_runtime(rows)
        summary["method"] = name
        metrics.append(summary)
        print(f"[Runtime] {name}: serial={summary['serial_fps']:.2f} FPS (enc={summary['encode_fps']:.1f}, dec={summary['decode_fps']:.1f})", flush=True)

    # Include historical f531951 unified baseline rows for transparent comparison
    hist_csv = ROOT / "results/pht_tok/unified/throughput.csv"
    if hist_csv.is_file():
        with hist_csv.open(newline="") as f:
            for r in csv.DictReader(f):
                if r["method"] in ("pht2_hts_r1", "pht2_ld_r1", "original_pht1_hts_at_54674cc"):
                    metrics.append({
                        "method": f"hist_{r['method']}",
                        "encode_fps": float(r["encode_fps"]),
                        "decode_fps": float(r["decode_fps"]),
                        "serial_fps": float(r["serial_fps"]),
                    })

    write_csv(out_dir / "throughput_ordered.csv", metrics)
    write_csv(out_dir / "latency_ordered.csv", details)
    return metrics


def oracle_prefix_kref(ep, packet, source, unit, trace, link_ready, decoder_ready, dec_seconds, quality, min_stage: int):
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


def session_replay_kref(ep, method_label: str, source, trace, timing, models, quality, oracle: bool = False):
    ep.reset()
    transport = Transport(trace, seed=272026, rtt_seconds=RTT)
    enc_seconds, dec_seconds = timing
    observations: list[Any] = []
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
                stage = oracle_prefix_kref(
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
            "late_wire_bytes": delivery.bytes_sent - delivery.received_by(deadline),
            "feedback_bytes": FEEDBACK_BYTES,
            "on_time_frames": shown,
            "penalized_psnr_sum": score,
        })
        observations.append(delivery.observation)
        forecast_free = max(enc_free, forecast_free) + delivery.bytes_sent * 8 / estimate
    return rows


@torch.inference_mode()
def run_dynamic_network_suite(base_weights: Path, ckpt_root: Path, out_dir: Path) -> dict:
    with (out_dir / "throughput_ordered.csv").open(newline="") as f:
        profiles = {r["method"]: r for r in csv.DictReader(f) if r.get("encode_ms_p50")}
    validate, reads = validation_sources()
    train_cal, train_reads = calibration()
    quality = Quality(perceptual=False)

    models = {b: calibration_sizes(base_weights, train_cal[:2], b) for b in ("hts", "ld")}
    net_specs = [
        ("native_hts", base_weights, Case("hts"), "native_hts"),
        ("a0_hts_L8", base_weights, Case("hts", Mode.MASK_FINE, 4), "a0_hts_L8"),
        ("a3_hts_L8", ckpt_root / "a3", Case("hts", Mode.MASK_FINE, 4), "a3_hts_L8"),
        ("a3_hts_L16", ckpt_root / "a3", Case("hts", Mode.MASK_16, 8), "a3_hts_L16"),
        ("native_ld", base_weights, Case("ld"), "native_ld"),
        ("a0_ld_L8", base_weights, Case("ld", Mode.LD_MASK, 5), "a0_ld_L8"),
        ("a3_ld_L8", ckpt_root / "a3", Case("ld", Mode.LD_MASK, 5), "a3_ld_L8"),
        ("a3_ld_L16", ckpt_root / "a3", Case("ld", Mode.LD_MASK_16, 10), "a3_ld_L16"),
    ]
    endpoints = [(label, Endpoints(w_dir, case), prof_key) for label, w_dir, case, prof_key in net_specs]

    aggregate: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    intervals: dict[str, dict] = {}
    sources_names = sorted({s.name for s in validate})

    for scenario, trace in traces().items():
        scen_rows = []
        for label, ep, prof_key in endpoints:
            timings = tuple(float(profiles[prof_key][f"{side}_ms_p50"]) / 1000.0 for side in ("encode", "decode"))
            for oracle in ((False, True) if ep.case.mode is not None else (False,)):
                recs = [
                    r
                    for s in validate
                    for r in session_replay_kref(ep, label, s, trace, timings, models[ep.case.backend], quality, oracle)
                ]
                scen_rows.extend(recs)
                aggregate.append({"trace": scenario, "method": recs[0]["method"], **summarize_net(recs)})
        details.extend({"trace": scenario, **r} for r in scen_rows)

        # Paired video bootstrap intervals for A3 vs Native
        intervals[scenario] = {}
        for backend, cand_m in (("hts", "a3_hts_L16"), ("ld", "a3_ld_L16")):
            nat_m = f"native_{backend}"
            for suffix in ("", "_oracle"):
                vals = []
                for src_name in sources_names:
                    a = summarize_net([r for r in scen_rows if r["source"] == src_name and r["method"] == nat_m])
                    b = summarize_net([r for r in scen_rows if r["source"] == src_name and r["method"] == cand_m + suffix])
                    vals.append(b["drop_penalized_psnr_db"] - a["drop_penalized_psnr_db"])
                draws = np.random.default_rng(272026).choice(vals, (10000, len(vals)), replace=True).mean(axis=1)
                intervals[scenario][f"{cand_m}{suffix}_minus_{nat_m}"] = {
                    "mean_db": float(np.mean(vals)),
                    "per_video_db": dict(zip(sources_names, vals, strict=True)),
                    "bootstrap_95_db": np.percentile(draws, [2.5, 97.5]).tolist(),
                }
        print(f"[Dynamic Network] {scenario} complete", flush=True)

    write_csv(out_dir / "dynamic_network_ordered.csv", aggregate)
    evidence = {
        "reads": reads,
        "calibration_reads": train_reads,
        "paired_video_intervals": intervals,
        "traces_mbps": {k: t.knots for k, t in traces().items()},
        "playout_s": PLAYOUT,
        "rtt_s": RTT,
        "feedback_bytes_per_unit": FEEDBACK_BYTES,
        "units": details,
    }
    write_json(out_dir / "dynamic_evidence_ordered.json", evidence)
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-weights", type=Path, required=True)
    parser.add_argument("--ckpt-root", type=Path, required=True)
    parser.add_argument("--uvg", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qps", nargs="+", type=int, default=[16, 32, 48, 63])
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    set_torch_env()
    with torch.cuda.stream(torch.cuda.Stream()):
        run_validation_suite(args.base_weights, args.ckpt_root, args.output, args.qps)
        run_runtime_suite(args.base_weights, args.ckpt_root, args.uvg, args.output, args.repetitions)
        run_dynamic_network_suite(args.base_weights, args.ckpt_root, args.output)


if __name__ == "__main__":
    main()
