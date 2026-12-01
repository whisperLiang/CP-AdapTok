"""Evaluate native and progressive rate–distortion on the frozen clip plans."""

import argparse
import csv
import random
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

from baselines.dcvc_uf.native import NativeNetworks
from baselines.dcvc_uf.official import NativeNAL
from common.artifacts import write_csv, write_json
from common.integrity import tensor_digest
from common.paths import ROOT
from experiments.pht_tok.replay import (
    FEATURED_CASES,
    Case,
    Endpoints,
    Quality,
    Source,
    aggregate_curves,
    clone_frames,
    exact_tuple,
    experiment_checkpoint,
    load_cohort_sources,
    native_rd,
    official_encode,
    score_clip,
    verify_full,
)
from pht_tok.codec import PHTDecoder, ReferenceKey, model_identifier
from pht_tok.config import EVALUATION_QPS, NATIVE_FRAMES, QP_RANGE, SKIP_THRESHOLD, mode_for
from pht_tok.official_adapter import Reference
from third_party.DCVC.src.utils.common import set_torch_env


def load_official_64pt_envelope(backend: str, profile: str = "official") -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load 64-point Calibration envelope from results/dcvc_uf/native_rd.csv for exact equal-quality rate interpolation."""
    csv_path = ROOT / "results/dcvc_uf/native_rd.csv"
    envelopes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    with csv_path.open(newline="") as f:
        all_rows = [r for r in csv.DictReader(f) if r["model"] == backend and r["profile"] == profile]
    if not all_rows:
        with csv_path.open(newline="") as f:
            all_rows = [r for r in csv.DictReader(f) if r["model"] == backend]
    for metric, sign in (("global_psnr", 1.0), ("lpips", -1.0), ("dists", -1.0)):
        pts = [(sign * float(r["quality"]), float(r["actual_mbps"])) for r in all_rows if r["metric"] == metric]
        if len(pts) < 4:
            continue
        pts.sort(key=lambda t: t[0])
        # Keep strictly monotone frontier in quality -> log(rate)
        qx: list[float] = []
        lr: list[float] = []
        for q_val, mbps in pts:
            if not qx or q_val > qx[-1] + 1e-9:
                qx.append(q_val)
                lr.append(float(np.log(mbps)))
        if len(qx) >= 4:
            envelopes[metric] = (np.array(qx), np.array(lr))
    return envelopes


def equal_quality_extra_rate_percent(
    native_curves: list[dict], cand_row: dict, metric: str, calib_env: dict | None = None
) -> float | None:
    sign = -1.0 if metric in ("lpips", "dists") else 1.0
    target_q = sign * float(cand_row[metric])
    cand_mbps = float(cand_row["mbps"])

    if calib_env and metric in calib_env:
        qx_arr, lr_arr = calib_env[metric]
    else:
        pts = sorted((sign * float(r[metric]), float(np.log(float(r["mbps"])))) for r in native_curves)
        qx_l: list[float] = []
        lr_l: list[float] = []
        for q_v, l_v in pts:
            if not qx_l or q_v > qx_l[-1] + 1e-9:
                qx_l.append(q_v)
                lr_l.append(l_v)
        if len(qx_l) < 2:
            return None
        qx_arr, lr_arr = np.array(qx_l), np.array(lr_l)

    if not (qx_arr[0] <= target_q <= qx_arr[-1]):
        return None
    interp = PchipInterpolator(qx_arr, lr_arr, extrapolate=False)
    ref_mbps = float(np.exp(interp(target_q)))
    return float(100.0 * (cand_mbps / ref_mbps - 1.0))


def bd(left, right, quality, mode):
    # Each curve is cut to its shared measured domain before integrating.
    def knots(rows):
        rates = np.log([r["mbps"] for r in rows])
        values = np.array([r[quality] for r in rows])
        return (rates, values) if mode == "quality" else (values, rates)

    x, y = knots(left)
    u, v = knots(right)
    if min(len(x), len(u)) < 4:
        return None
    a, b = np.argsort(x), np.argsort(u)
    x, y, u, v = x[a], y[a], u[b], v[b]
    lower, upper = max(x[0], u[0]), min(x[-1], u[-1])
    if lower >= upper or np.any(np.diff(x) == 0) or np.any(np.diff(u) == 0):
        return None
    baseline = PchipInterpolator(x, y, extrapolate=False)
    candidate = PchipInterpolator(u, v, extrapolate=False)
    diff = (candidate.integrate(lower, upper) - baseline.integrate(lower, upper)) / (upper - lower)
    center = (lower + upper) / 2
    point = ({"rate_mbps": float(np.exp(center)), "native": float(baseline(center)),
              "progressive": float(candidate(center))} if mode == "quality" else
             {"quality": float(center), "native_mbps": float(np.exp(baseline(center))),
              "progressive_mbps": float(np.exp(candidate(center)))})
    return {"shared_interval": [float(lower), float(upper)],
            "delta": float(diff if mode == "quality" else 100 * np.expm1(diff)),
            "matched_midpoint": point}


def reversals(rows, method):
    metrics = {"psnr": 1, "lpips": -1, "dists": -1, "ms-ssim": 1}
    reversals = dict.fromkeys(metrics, 0)
    indexed = {(r["source"], r["qp"], r["start"], r["stage"]): r for r in rows
               if r["method"] == method and not r["intra"]}
    pairs = 0
    for (name, qp, start, stage), row in indexed.items():
        previous = indexed.get((name, qp, start, stage - 1))
        if previous is not None:
            for a, b in zip(previous["frame_metrics"], row["frame_metrics"], strict=True):
                pairs += 1
                for metric, direction in metrics.items():
                    reversals[metric] += int((b[metric] - a[metric]) * direction < 0)
    return {"pairs": pairs, "decreases": reversals}


@torch.inference_mode()
def run_native_baseline(weights: Path, backend: str, sources: list[Source], qps: list[int],
                        quality: Quality) -> list[dict]:
    endpoints = Endpoints(weights, Case(backend))
    return [row for qp in qps for source in sources
            for row in native_rd(source, endpoints, qp, quality)]


def push_prefixes(ep, stream, unit, check_receiver=None, *, commit=True):
    rx = ep.rx
    if check_receiver is not None and not unit.intra:
        check_receiver.key, check_receiver.adapter.reference = rx.key, rx.adapter.reference
    session = rx.begin_chunk(commit=commit)
    previous = 0
    images = []
    for stage, end in enumerate(stream.prefix_boundaries, 1):
        if stream.prefix(max_bytes=end) != stream.data[:end]:
            raise ValueError("legal budget changed physical prefix bytes")
        if check_receiver is None:
            session.append_bytes(stream.data[previous:end], offset=previous)
        else:
            cut = previous + (end - previous) * ((unit.start + stage) % 11) // 11
            session.append_bytes(stream.data[previous:cut], offset=previous)
            if session.decode_new_layers() != stage - 1:
                raise ValueError("incomplete entropy record advanced the prefix")
            session.append_bytes(stream.data[previous:cut], offset=previous)
            session.append_bytes(stream.data[cut:end], offset=cut)
        if session.decode_new_layers() != stage:
            raise ValueError("a complete prefix failed to advance exactly one stage")
        output = session.reconstruct()
        if check_receiver is not None:
            independent = check_receiver.decode_prefix(stream.data[:end], commit=False)
            exact_tuple(output, independent.reconstruct(), "independent versus incremental display")
        images.append(output)
        previous = end
    return session, images


@torch.inference_mode()
def evaluate_progressive_method(
    weights_dir: Path,
    base_weights: Path,
    label: str,
    backend: str,
    layers: int,
    k_ref: int,
    sources: list[Source],
    qps: list[int],
    quality: Quality,
    fixed_official_ref: bool = False,
) -> tuple[list[dict], dict]:
    case = Case.progressive(backend, layers, k_ref)
    ep = Endpoints(weights_dir, case)
    tx, rx = ep.tx, ep.rx
    stock = NativeNetworks(base_weights, backend, SKIP_THRESHOLD) if fixed_official_ref else None

    method_name = f"{label}_{backend}_L{layers}_r{0 if fixed_official_ref else k_ref}"
    all_rows: list[dict] = []
    ref_bytes_sum: dict[int, int] = dict.fromkeys(qps, 0)
    full_bytes_sum: dict[int, int] = dict.fromkeys(qps, 0)
    unit_count = 0

    for qp in qps:
        for source in sources:
            units = case.units(len(source.rgb))
            sizes: list[list[int]] = [[] for _ in range(layers)]
            images: list[list[torch.Tensor]] = [[] for _ in range(layers)]
            ep.reset()

            if fixed_official_ref:
                assert stock is not None
                writer, reader = NativeNAL(), NativeNAL()
                streams = [official_encode(stock, source, u, qp, writer) for u in units]
                controls = [reader.decode(raw, u.start) for raw, u in zip(streams, units, strict=True)]

            for idx, unit in enumerate(units):
                if unit.intra:
                    pkt = ep.encode_progressive(source, unit, qp)
                    sess = rx.decode_prefix(pkt.data)
                    out0 = sess.reconstruct()
                    if fixed_official_ref:
                        assert stock is not None
                        stock.decode(controls[0])
                    for st in range(layers):
                        sizes[st].append(pkt.prefix_boundaries[0])
                        images[st].extend(out0)
                    ref_bytes_sum[qp] += pkt.prefix_boundaries[0]
                    full_bytes_sum[qp] += pkt.prefix_boundaries[0]
                    unit_count += 1
                    continue

                if fixed_official_ref:
                    assert stock is not None
                    prev_u = units[idx - 1]
                    state = tuple(stock.video.proxy.audit_reference(prev_u.intra or prev_u.reset))
                    ref_obj = Reference(prev_u.intra or prev_u.reset, state)
                    for peer in (tx, rx):
                        peer.adapter.commit_reference(ref_obj)
                        peer.key = ReferenceKey(idx - 1, 0, source.yuv.shape[-2], source.yuv.shape[-1])
                    stock.decode(controls[idx])
                    frames = source.yuv[unit.start:unit.start + unit.valid]
                    pkt = tx.encode_chunk_once(frames, qp, idx, k_ref, mode=case.mode, reset=unit.reset, commit=False)
                else:
                    pkt = ep.encode_progressive(source, unit, qp)
                _, display = push_prefixes(ep, pkt, unit, commit=not fixed_official_ref)
                for stage, (end, frames) in enumerate(zip(pkt.prefix_boundaries, display, strict=True)):
                    sizes[stage].append(end)
                    images[stage].extend(frames)

                if not fixed_official_ref:
                    assert tx.adapter.reference is not None and rx.adapter.reference is not None
                    exact_tuple(tx.adapter.reference.tensors, rx.adapter.reference.tensors, "closed-loop reference")

                ref_bytes_sum[qp] += pkt.prefix_boundaries[k_ref - 1]
                full_bytes_sum[qp] += pkt.prefix_boundaries[-1]
                unit_count += 1

            for st in range(1, layers + 1):
                all_rows.extend(score_clip(source, units, sizes[st - 1], images[st - 1], qp, method_name, st, quality))

    meta = {
        "method": method_name,
        "backend": backend,
        "layers": layers,
        "k_ref": k_ref,
        "fixed_official_ref": fixed_official_ref,
        "units": unit_count,
        "ref_byte_ratio_by_qp": {
            str(qp): ref_bytes_sum[qp] / max(full_bytes_sum[qp], 1) for qp in qps
        },
        "ref_bytes_by_qp": {str(qp): ref_bytes_sum[qp] for qp in qps},
        "full_bytes_by_qp": {str(qp): full_bytes_sum[qp] for qp in qps},
    }
    return all_rows, meta


def summarize_evaluation(
    split: str,
    backend: str,
    layers: int,
    native_rows: list[dict],
    cand_rows: list[dict],
    meta: dict,
) -> dict:
    native_curves = aggregate_curves(native_rows)
    cand_curves = aggregate_curves(cand_rows)
    calib_env = load_official_64pt_envelope(backend, "official") if split == "calibration" else None
    matched_env = load_official_64pt_envelope(backend, "matched") if split == "calibration" else None

    stage_bd: dict[str, dict] = {}
    for st in range(1, layers + 1):
        pts = [r for r in cand_curves if r["stage"] == st]
        if len(pts) >= 4 and len(native_curves) >= 4:
            stage_bd[str(st)] = {
                metric: {
                    "bd_rate_percent": bd(native_curves, pts, metric, "rate"),
                    "bd_quality": bd(native_curves, pts, metric, "quality"),
                }
                for metric in ("global_psnr", "lpips", "dists", "ms-ssim")
            }

    extra_rates = []
    for row in cand_curves:
        er_row = {
            "qp": row["qp"],
            "stage": row["stage"],
            "mbps": row["mbps"],
            "global_psnr": row["global_psnr"],
            "lpips": row["lpips"],
            "dists": row["dists"],
            "ms-ssim": row["ms-ssim"],
        }
        for metric in ("global_psnr", "lpips", "dists"):
            env_use = (matched_env if (split == "calibration" and metric in ("lpips", "dists") and matched_env)
                       else calib_env)
            er_row[f"extra_rate_{metric}_pct"] = equal_quality_extra_rate_percent(
                native_curves, row, metric, env_use
            )
        extra_rates.append(er_row)

    rev = reversals(cand_rows, meta["method"])
    return {
        "meta": meta,
        "curves": cand_curves,
        "native_curves": native_curves,
        "stage_bd": stage_bd,
        "equal_quality_extra_rates": extra_rates,
        "nonmonotonic_reversals": rev,
    }


@torch.inference_mode()
def verify_engineering_gates(
    weights_dir: Path,
    backend: str,
    layers: int,
    k_ref: int,
    sources: list[Source],
    qps: list[int],
) -> dict:
    """Verify prefixes, independent receivers and native full-reference decoding."""
    mode = mode_for(backend, layers)
    ep_closed = Endpoints(weights_dir, Case(backend, mode, k_ref))
    ep_fullref = Endpoints(weights_dir, Case(backend, mode, layers))
    model_id = model_identifier(weights_dir, SKIP_THRESHOLD, backend)
    fresh_rx = PHTDecoder(NativeNetworks(weights_dir, backend, SKIP_THRESHOLD), model_id, backend=backend)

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
                full_session = ep_fullref.rx.decode_prefix(pkt_full.data)
                verify_full(ep_fullref, full_session, source, unit, nat_frames, full_session.reconstruct())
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
                    push_prefixes(ep_closed, pkt, unit, fresh_rx)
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


def official_control(weights, output, qps):
    sources, reads = load_cohort_sources("validation")
    ledger = {}
    for backend in NATIVE_FRAMES:
        ep = Endpoints(weights, Case(backend))
        for source in sources:
            for qp in qps:
                ep.reset()
                units = ep.case.units(len(source.rgb))
                packets = [ep.encode_native(source, unit, qp) for unit in units]
                ledger[f"{backend}/{source.name}/{qp}"] = [{
                    "wire_sha256": sha256(packet).hexdigest(),
                    "reconstruction_sha256": tensor_digest(clone_frames(ep.decode_native(unit, packet), unit, source)),
                } for unit, packet in zip(units, packets, strict=True)]
    write_json(output / "native_stock_wire.json", {"reads": reads, "sha256": ledger})


def run_evaluation(base_weights: Path, output: Path, qps: list[int],
                   split: str, specs: list[tuple[str, Path, Case]], *, engineering: bool = False,
                   fixed_official_ref: bool = False) -> None:
    sources, reads = load_cohort_sources(split)
    quality = Quality()
    native: dict[str, list[dict]] = {}
    all_curves: list[dict] = []
    for label, weights, case in specs:
        assert case.mode is not None
        if case.backend not in native:
            native[case.backend] = run_native_baseline(base_weights, case.backend, sources, qps, quality)
            write_json(output / f"native_{case.backend}_units.json",
                       {"pixel_reads": reads, "units": native[case.backend]})
            all_curves.extend(aggregate_curves(native[case.backend]))
        layers = case.mode.layers
        rows, meta = evaluate_progressive_method(
            weights, base_weights, label, case.backend, layers, case.reference, sources, qps, quality,
            fixed_official_ref=fixed_official_ref,
        )
        summary = summarize_evaluation(split, case.backend, layers, native[case.backend], rows, meta)
        name = meta["method"]
        write_json(output / "ablation" / f"{name}.json", summary | {"pixel_reads": reads, "split": split})
        write_json(output / "units" / f"{name}.json", {"pixel_reads": reads, "units": rows})
        all_curves.extend(summary["curves"])
        print(f"[{split}] {name} {summary['stage_bd'].get(str(layers), {}).get('global_psnr')}", flush=True)
    write_csv(output / f"{split}_curves.csv", all_curves)
    if engineering:
        checks = []
        for label, weights, case in specs:
            assert case.mode is not None
            check = verify_engineering_gates(weights, case.backend, case.mode.layers, case.reference, sources, qps)
            checks.append(check | {"label": label})
            print(f"[Engineering] {check['backend']} {check['layers']} {label}", flush=True)
        write_json(output / "engineering_verification.json", {"reads": reads, "checks": checks})


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-weights", type=Path, required=True)
    parser.add_argument("--ckpt-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qps", nargs="+", type=int, choices=QP_RANGE, default=list(EVALUATION_QPS))
    parser.add_argument("--split", choices=("calibration", "validation"), default="validation")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ablation", action="store_true", help="include A0, Stage 0, A1, A2 and exploratory A4 L16")
    group.add_argument("--official-control", action="store_true", help="record hashes from the native DCVC-UF wire")
    group.add_argument("--weights", type=Path, help="evaluate one explicit checkpoint directory")
    parser.add_argument("--label", default="candidate")
    parser.add_argument("--backend", choices=NATIVE_FRAMES)
    parser.add_argument("--layers", type=int, choices=(8, 16), default=8)
    parser.add_argument("--reference-layers", "--k-ref", type=int)
    parser.add_argument("--fixed-official-ref", action="store_true")
    parser.add_argument("--engineering", action="store_true")
    args = parser.parse_args()
    if args.weights is not None and args.backend is None:
        parser.error("an explicit checkpoint requires --backend")
    if args.fixed_official_ref and (args.weights is None or args.engineering):
        parser.error("--fixed-official-ref requires an explicit checkpoint without --engineering")
    if args.official_control and args.split != "validation":
        parser.error("--official-control uses the frozen Validation cohort")
    if args.weights is None and not args.official_control and args.ckpt_root is None:
        parser.error("the evaluation suite requires --ckpt-root")
    if args.weights is not None:
        try:
            specs = [(args.label, args.weights, Case.progressive(args.backend, args.layers, args.reference_layers))]
        except ValueError as error:
            parser.error(str(error))
    else:
        matrix = list(FEATURED_CASES)
        if args.ablation:
            matrix.extend((label, backend, 8) for label in ("a0", "stage0", "a1", "a2") for backend in NATIVE_FRAMES)
            matrix.extend((label, backend, 16) for label in ("a0", "a4") for backend in NATIVE_FRAMES)
        specs = [(label, experiment_checkpoint(label, backend, args.base_weights, args.ckpt_root),
                  Case.progressive(backend, layers)) for label, backend, layers in matrix] if not args.official_control else []
    set_torch_env()
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.official_control:
            official_control(args.base_weights, args.output, args.qps)
        else:
            run_evaluation(args.base_weights, args.output, args.qps, args.split, specs,
                           engineering=args.engineering, fixed_official_ref=args.fixed_official_ref)


if __name__ == "__main__":
    main()
