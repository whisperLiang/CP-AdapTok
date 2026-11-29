"""Stage 0 permutation builder and unified A0–A4 progressive evaluation harness."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

from baselines.dcvc_uf.native import NativeNetworks
from baselines.dcvc_uf.official import NativeNAL
from baselines.dcvc_uf.units import NativeSchedule
from common.artifacts import write_csv, write_json
from common.inputs import inputs, source_clips
from experiments.pht_tok.closed import official_decode, official_encode
from experiments.pht_tok.evaluate import bd, clone_frames, exact_tuple, reversals, score_clip
from experiments.pht_tok.study import ROOT, SKIP, Quality, Source, aggregate_curves
from pht_tok.api import NATIVE_FRAMES
from pht_tok.bitstream import Mode
from pht_tok.codec import PHTDecoder, PHTEncoder, ReferenceKey, model_identifier
from pht_tok.official_adapter import Reference
from pht_tok.permutation import permute_video_state_dict, rank_quadrant_channels
from third_party.DCVC.src.utils.common import get_state_dict, set_torch_env
from third_party.DCVC.src.utils.transforms import rgb2ycbcr


def mode_for(backend: str, layers: int) -> Mode:
    if backend == "ld":
        if layers == 8:
            return Mode.LD_MASK
        if layers == 16:
            return Mode.LD_MASK_16
    elif backend == "hts":
        if layers == 4:
            return Mode.MASK
        if layers == 8:
            return Mode.MASK_FINE
        if layers == 16:
            return Mode.MASK_16
    raise ValueError(f"Unsupported (backend={backend}, layers={layers})")


def load_cohort_sources(split: str) -> tuple[list[Source], dict]:
    reader, plans = inputs()
    if split not in ("calibration", "validation", "fit"):
        raise ValueError(f"Unsupported split: {split}")
    clips = source_clips(reader, plans[split])
    if reader.counts["test"] != 0:
        raise RuntimeError("Test seal violated!")
    if split != "validation" and reader.counts["validation"] != 0:
        raise RuntimeError("Validation accessed outside validation split!")
    sources = [Source(x.clip.video, x.fps, x.rgb, rgb2ycbcr(x.rgb).half() - 0.5) for x in clips]
    return sources, dict(reader.counts)


def build_stage0(base_weights: Path, out_dir: Path) -> dict:
    """Compute quadrant-preserving channel importance permutations on Train fit clips and fold into weights."""
    out_dir.mkdir(parents=True, exist_ok=True)
    reader, plans = inputs()
    # Select up to 6 diverse Train-only fit clips (strictly disjoint from Calibration, Validation, Test)
    seen_videos = set()
    fit_clips = []
    for clip in plans["fit"]:
        if clip.video not in seen_videos:
            seen_videos.add(clip.video)
            fit_clips.append(clip)
        if len(fit_clips) >= 6:
            break
    sources = source_clips(reader, fit_clips)
    assert reader.counts["validation"] == 0 and reader.counts["test"] == 0
    rgb_list = [s.rgb for s in sources]

    intra_dst = out_dir / "cvpr2026_image.pth.tar"
    if not intra_dst.exists():
        os.symlink((base_weights / "cvpr2026_image.pth.tar").resolve(), intra_dst)

    manifest: dict = {"pixel_reads": dict(reader.counts), "fit_videos": [c.video for c in fit_clips], "backends": {}}
    for backend in ("ld", "hts"):
        pi, summary = rank_quadrant_channels(base_weights, backend, rgb_list, qps=(16, 32, 48), skip_threshold=SKIP)
        raw_sd = get_state_dict(base_weights / f"cvpr2026_video_{backend}.pth.tar")
        perm_sd = permute_video_state_dict(raw_sd, pi, backend)
        torch.save({"state_dict": perm_sd}, out_dir / f"cvpr2026_video_{backend}.pth.tar")
        manifest["backends"][backend] = summary
        print(f"[Stage 0] Built {backend} permutation: top4={summary['permutation'][:4]}", flush=True)

    write_json(out_dir / "stage0_manifest.json", manifest)
    return manifest


def load_official_64pt_envelope(backend: str, profile: str = "official") -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load 64-point Calibration envelope from results/dcvc_uf/native_rd.csv for exact equal-quality rate interpolation."""
    csv_path = ROOT / "results/dcvc_uf/native_rd.csv"
    envelopes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if not csv_path.is_file():
        return envelopes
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


@torch.inference_mode()
def run_native_baseline(
    base_weights: Path, backend: str, sources: list[Source], qps: list[int], quality: Quality, cache_dir: Path
) -> list[dict]:
    cache_file = cache_dir / f"native_{backend}_{'_'.join(map(str, qps))}.json"
    if cache_file.is_file():
        return json.loads(cache_file.read_text())
    tx = NativeNetworks(base_weights, backend, SKIP)
    rx = NativeNetworks(base_weights, backend, SKIP)
    delay = NATIVE_FRAMES[backend]
    rows = []
    for qp in qps:
        for source in sources:
            writer, reader = NativeNAL(), NativeNAL()
            units = list(NativeSchedule(delay, reset_interval=128).units(len(source.rgb)))
            packets = [official_encode(tx, source, u, qp, writer) for u in units]
            frames = []
            for u, pkt in zip(units, packets, strict=True):
                frames.extend(clone_frames(official_decode(rx, u, pkt, reader), u, source))
            rows.extend(score_clip(source, units, list(map(len, packets)), frames, qp, f"native_{backend}", 1, quality))
    cache_dir.mkdir(parents=True, exist_ok=True)
    write_json(cache_file, rows)
    return rows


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
    mode = mode_for(backend, layers)
    delay = NATIVE_FRAMES[backend]
    model_id = model_identifier(weights_dir, SKIP, backend)
    tx = PHTEncoder(NativeNetworks(weights_dir, backend, SKIP), model_id, backend=backend)
    rx = PHTDecoder(NativeNetworks(weights_dir, backend, SKIP), model_id, backend=backend)
    stock = NativeNetworks(base_weights, backend, SKIP) if fixed_official_ref else None

    method_name = f"{label}_{backend}_L{layers}_r{0 if fixed_official_ref else k_ref}"
    all_rows: list[dict] = []
    ref_bytes_sum: dict[int, int] = dict.fromkeys(qps, 0)
    full_bytes_sum: dict[int, int] = dict.fromkeys(qps, 0)
    unit_count = 0

    for qp in qps:
        for source in sources:
            units = list(NativeSchedule(delay, reset_interval=128).units(len(source.rgb)))
            sizes: list[list[int]] = [[] for _ in range(layers)]
            images: list[list[torch.Tensor]] = [[] for _ in range(layers)]
            tx.key = rx.key = None

            if fixed_official_ref:
                assert stock is not None
                writer, reader = NativeNAL(), NativeNAL()
                streams = [official_encode(stock, source, u, qp, writer) for u in units]
                controls = [reader.decode(raw, u.start) for raw, u in zip(streams, units, strict=True)]

            for idx, unit in enumerate(units):
                frames_yuv = source.yuv[unit.start:unit.start + unit.valid]
                if unit.intra:
                    pkt = tx.encode_intra(frames_yuv, qp, unit.start)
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
                    pkt = tx.encode_chunk_once(frames_yuv, qp, idx, k_ref, mode=mode, reset=unit.reset, commit=False)
                    sess = rx.begin_chunk(commit=False)
                else:
                    pkt = tx.encode_chunk_once(frames_yuv, qp, unit.start, k_ref, mode=mode, reset=unit.reset, commit=True)
                    sess = rx.begin_chunk(commit=True)

                prev_end = 0
                for st, end in enumerate(pkt.prefix_boundaries, 1):
                    if pkt.prefix(max_bytes=end) != pkt.data[:end]:
                        raise ValueError("Strict prefix byte invariant violated")
                    sess.append_bytes(pkt.data[prev_end:end], offset=prev_end)
                    if sess.decode_new_layers() != st:
                        raise ValueError("Prefix stage mismatch")
                    out_st = sess.reconstruct()
                    sizes[st - 1].append(end)
                    images[st - 1].extend(out_st)
                    prev_end = end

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_s0 = sub.add_parser("stage0")
    p_s0.add_argument("--base-weights", type=Path, required=True)
    p_s0.add_argument("--out-dir", type=Path, required=True)

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--weights", type=Path, required=True)
    p_ev.add_argument("--base-weights", type=Path, required=True)
    p_ev.add_argument("--label", type=str, required=True)
    p_ev.add_argument("--split", choices=("calibration", "validation"), default="calibration")
    p_ev.add_argument("--backend", choices=("ld", "hts"), required=True)
    p_ev.add_argument("--layers", type=int, choices=(4, 8, 16), default=8)
    p_ev.add_argument("--k-ref", type=int, default=2)
    p_ev.add_argument("--qps", nargs="+", type=int, default=[16, 32, 48, 63])
    p_ev.add_argument("--fixed-official-ref", action="store_true")
    p_ev.add_argument("--out-dir", type=Path, required=True)

    args = parser.parse_args()
    set_torch_env()
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.cmd == "stage0":
            build_stage0(args.base_weights, args.out_dir)
            return

        sources, counts = load_cohort_sources(args.split)
        quality = Quality(perceptual=True)
        cache_dir = args.out_dir.parent / f"_native_cache_{args.split}"
        native_rows = run_native_baseline(args.base_weights, args.backend, sources, args.qps, quality, cache_dir)
        cand_rows, meta = evaluate_progressive_method(
            args.weights, args.base_weights, args.label, args.backend,
            args.layers, args.k_ref, sources, args.qps, quality,
            fixed_official_ref=args.fixed_official_ref,
        )
        summary = summarize_evaluation(args.split, args.backend, args.layers, native_rows, cand_rows, meta)
        summary["pixel_reads"] = counts
        args.out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{args.label}_{args.backend}_L{args.layers}_r{0 if args.fixed_official_ref else args.k_ref}"
        write_json(args.out_dir / f"{tag}.json", summary)
        write_csv(args.out_dir / f"{tag}_curves.csv", summary["curves"])
        print(f"[Eval {args.split}] {tag} complete:", flush=True)
        for er in summary["equal_quality_extra_rates"]:
            if er["qp"] == 32:
                print(
                    f"  QP32 s={er['stage']:2d}: {er['mbps']:.4f} Mbps, "
                    f"PSNR={er['global_psnr']:.3f} dB (extra={er['extra_rate_global_psnr_pct']}), "
                    f"LPIPS={er['lpips']:.4f} (extra={er['extra_rate_lpips_pct']}), "
                    f"DISTS={er['dists']:.4f}",
                    flush=True,
                )
        if str(args.layers) in summary["stage_bd"]:
            full_bd = summary["stage_bd"][str(args.layers)]["global_psnr"]["bd_rate_percent"]
            print(f"  Full Stage {args.layers} PSNR BD-Rate: {full_bd}", flush=True)


if __name__ == "__main__":
    main()
