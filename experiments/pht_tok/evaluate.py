"""Evaluate native and progressive rate–distortion on the frozen clip plans."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

from common.artifacts import write_csv, write_json
from experiments.pht_tok.replay import (
    Case,
    Endpoints,
    Quality,
    Source,
    aggregate_curves,
    committed_reference,
    exact_tuple,
    load_cohort_sources,
    native_cases,
    native_rd,
    score_clip,
    verify_full,
)
from pht_tok import PHTTok
from pht_tok.config import EVALUATION_QPS, NATIVE_FRAMES, QP_RANGE
from third_party.DCVC.src.utils.common import set_torch_env


def equal_quality_extra_rate_percent(
    native_curves: list[dict], cand_row: dict, metric: str
) -> float | None:
    sign = -1.0 if metric in ("lpips", "dists") else 1.0
    target_q = sign * float(cand_row[metric])
    cand_mbps = float(cand_row["mbps"])

    pts = sorted((sign * float(row[metric]), float(np.log(float(row["mbps"])))) for row in native_curves)
    qx: list[float] = []
    lr: list[float] = []
    for quality, rate in pts:
        if not qx or quality > qx[-1] + 1e-9:
            qx.append(quality)
            lr.append(rate)
    if len(qx) < 2:
        return None
    qx_arr, lr_arr = np.array(qx), np.array(lr)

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
def run_native_baseline(weights: Path, case: Case, sources: list[Source], qps: list[int],
                        quality: Quality) -> list[dict]:
    endpoints = Endpoints(weights, case)
    return [row for qp in qps for source in sources
            for row in native_rd(source, endpoints, qp, quality)]


def push_prefixes(ep, stream, unit, check_receiver=None):
    rx = ep.rx
    if check_receiver is not None and not unit.intra:
        check_receiver.key, check_receiver.adapter.reference = rx.key, rx.adapter.reference
    session = rx.begin_chunk()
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


def progressive_clip(ep: Endpoints, source: Source, qp: int, layers: int):
    units = ep.case.units(len(source.rgb))
    sizes: list[list[int]] = [[] for _ in range(layers)]
    images: list[list[torch.Tensor]] = [[] for _ in range(layers)]
    ep.reset()
    for unit in units:
        packet = ep.encode_progressive(source, unit, qp)
        _, display = push_prefixes(ep, packet, unit)
        exact_tuple(committed_reference(ep.tx).tensors, committed_reference(ep.rx).tensors, "closed-loop reference")
        repetitions = layers if unit.intra else 1
        for stage, (end, frames) in enumerate(zip(packet.prefix_boundaries * repetitions,
                                                   display * repetitions, strict=True)):
            sizes[stage].append(end)
            images[stage].extend(frames)
    return units, sizes, images


@torch.inference_mode()
def evaluate_progressive_method(
    weights_dir: Path,
    case: Case,
    sources: list[Source],
    qps: list[int],
    quality: Quality,
) -> tuple[list[dict], dict]:
    assert case.mode is not None
    layers, k_ref = case.mode.layers, case.reference
    ep = Endpoints(weights_dir, case)
    method_name = case.name
    all_rows: list[dict] = []
    ref_bytes_sum: dict[int, int] = dict.fromkeys(qps, 0)
    full_bytes_sum: dict[int, int] = dict.fromkeys(qps, 0)
    unit_count = 0

    for qp in qps:
        for source in sources:
            units, sizes, images = progressive_clip(ep, source, qp, layers)
            ref_bytes_sum[qp] += sum(sizes[k_ref - 1])
            full_bytes_sum[qp] += sum(sizes[-1])
            unit_count += len(units)
            for stage, (byte_counts, reconstruction) in enumerate(zip(sizes, images, strict=True), 1):
                all_rows.extend(score_clip(source, units, byte_counts, reconstruction, qp, method_name, stage, quality))

    meta = {
        "method": method_name,
        "backend": case.backend,
        "layers": layers,
        "k_ref": k_ref,
        "checkpoint_sha256": dict(zip(("image", case.backend), ep.weight_hashes, strict=True)),
        "units": unit_count,
        "ref_byte_ratio_by_qp": {
            str(qp): ref_bytes_sum[qp] / max(full_bytes_sum[qp], 1) for qp in qps
        },
        "ref_bytes_by_qp": {str(qp): ref_bytes_sum[qp] for qp in qps},
        "full_bytes_by_qp": {str(qp): full_bytes_sum[qp] for qp in qps},
    }
    return all_rows, meta


def summarize_evaluation(
    layers: int,
    native_rows: list[dict],
    cand_rows: list[dict],
    meta: dict,
) -> dict:
    native_curves = aggregate_curves(native_rows)
    cand_curves = aggregate_curves(cand_rows)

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
            er_row[f"extra_rate_{metric}_pct"] = equal_quality_extra_rate_percent(native_curves, row, metric)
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
    case = Case.progressive(backend, layers, k_ref)
    ep_closed = Endpoints(weights_dir, case)
    ep_fullref = Endpoints(weights_dir, Case.progressive(backend, layers, layers))
    matched = Endpoints(weights_dir, Case(backend, method="matched_native"))
    endpoint = PHTTok(backend, weights_dir, layers=layers, reference_layers=k_ref)
    fresh_rx, budget_rx = endpoint.create_pht_decoder(), endpoint.create_pht_decoder()

    rng = random.Random(20261128)
    same_int_overheads = []
    checked_units = frag_checked_units = random_switch_units = checked_frames = 0
    for qp in qps:
        nat_bytes_total = pht_fullref_bytes_total = 0
        for source in sources:
            units = case.units(len(source.rgb))
            ep_closed.reset()
            ep_fullref.reset()
            matched.reset()
            fresh_rx.key = budget_rx.key = None
            for unit in units:
                native_wire = matched.encode_native(source, unit, qp)
                native_frames = matched.decode_native(unit, native_wire)
                full = ep_fullref.encode_progressive(source, unit, qp)
                full_session = ep_fullref.rx.decode_prefix(full.data)
                verify_full(ep_fullref, matched, full_session, source, unit, native_frames, full_session.reconstruct())
                nat_bytes_total += len(native_wire)
                pht_fullref_bytes_total += len(full.data)

                packet = ep_closed.encode_progressive(source, unit, qp)
                push_prefixes(ep_closed, packet, unit, fresh_rx)
                stage = 1 if unit.intra else rng.randint(k_ref, layers)
                prefix = packet.prefix(max_bytes=packet.prefix_boundaries[stage - 1])
                budget_session = budget_rx.decode_prefix(prefix)
                if not budget_session.reference_committed:
                    raise ValueError("a legal display budget failed to commit its reference")
                reference = committed_reference(ep_closed.tx).tensors
                exact_tuple(reference, committed_reference(ep_closed.rx).tensors, "fragmented receiver reference")
                exact_tuple(reference, committed_reference(budget_rx).tensors, "budget-switch receiver reference")
                checked_units += 1
                checked_frames += unit.valid
                frag_checked_units += int(not unit.intra)
                random_switch_units += int(not unit.intra)

        same_int_overheads.append({
            "backend": backend,
            "layers": layers,
            "qp": qp,
            "native_bytes": nat_bytes_total,
            "progressive_full_bytes": pht_fullref_bytes_total,
            "overhead_pct": 100.0 * (pht_fullref_bytes_total / nat_bytes_total - 1.0),
        })

    return {
        "backend": backend,
        "layers": layers,
        "k_ref": k_ref,
        "checked_units": checked_units,
        "checked_frames": checked_frames,
        "fragmented_p_units": frag_checked_units,
        "random_budget_switch_p_units": random_switch_units,
        "reference_drift_events": 0,
        "strict_prefix_pass": True,
        "native_equivalence_pass": True,
        "same_integer_overheads": same_int_overheads,
    }


def run_evaluation(
    base_weights: Path,
    weights: Path,
    output: Path,
    qps: list[int],
    split: str,
    backends: tuple[str, ...],
    layers: int,
    *,
    engineering: bool,
) -> None:
    sources, reads = load_cohort_sources(split)
    quality = Quality()
    all_curves = []
    checks = []
    for backend in backends:
        native = {}
        for directory, case in native_cases(base_weights, weights, backend):
            control = run_native_baseline(directory, case, sources, qps, quality)
            native[case.method] = control
            write_json(output / "units" / f"{case.name}.json", {"pixel_reads": reads, "units": control})
            all_curves.extend(aggregate_curves(control))
        case = Case.progressive(backend, layers)
        rows, meta = evaluate_progressive_method(weights, case, sources, qps, quality)
        summary = summarize_evaluation(layers, native["native_dcvc"], rows, meta)
        full_only = Case.progressive(backend, layers, method="pht_tok_full")
        full_rows = [row | {"method": full_only.name} for row in rows if row["stage"] == layers]
        for name, ledger in ((case.name, rows), (full_only.name, full_rows)):
            write_json(output / "units" / f"{name}.json", {"pixel_reads": reads, "units": ledger})
        write_json(output / f"{case.name}.json", summary | {"pixel_reads": reads, "split": split})
        all_curves.extend(summary["curves"] + aggregate_curves(full_rows))
        print(f"{split} {case.name} complete", flush=True)
        if engineering:
            checks.append(verify_engineering_gates(weights, backend, layers, case.reference, sources, [32]))
            print(f"Engineering {case.name} passed", flush=True)
    write_csv(output / f"{split}_curves.csv", all_curves)
    if engineering:
        write_json(output / "engineering_verification.json", {"reads": reads, "checks": checks})


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-weights", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qps", nargs="+", type=int, choices=QP_RANGE, default=list(EVALUATION_QPS))
    parser.add_argument("--split", choices=("calibration", "validation"), default="validation")
    parser.add_argument("--backend", choices=NATIVE_FRAMES)
    parser.add_argument("--layers", type=int, choices=(8, 16), default=8)
    parser.add_argument("--engineering", action="store_true")
    args = parser.parse_args()
    backends = (args.backend,) if args.backend else tuple(NATIVE_FRAMES)
    set_torch_env()
    with torch.cuda.stream(torch.cuda.Stream()):
        run_evaluation(args.base_weights, args.weights, args.output, args.qps, args.split, backends, args.layers,
                       engineering=args.engineering)


if __name__ == "__main__":
    main()
