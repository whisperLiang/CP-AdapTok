"""Matched-rate and single-stream progressive visual comparison between Ordered PHT-Tok (A3/A4) and AdapTok."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from torch import Tensor

from baselines.dcvc_uf.native import NativeNetworks
from baselines.dcvc_uf.units import NativeSchedule, Unit
from common.artifacts import write_csv, write_json
from common.metrics import MetricSuite
from experiments.pht_tok.ablation_eval import mode_for
from experiments.pht_tok.study import ROOT, SKIP, calibration
from pht_tok.codec import PHTDecoder, PHTEncoder, model_identifier
from third_party.DCVC.src.utils.common import set_torch_env
from third_party.DCVC.src.utils.transforms import ycbcr2rgb

SAMPLE = 19
CROP_W, CROP_H = 448, 252
CROPS: dict[str, tuple[int, int]] = {
    "car-turn": (816, 606),
    "surf": (1048, 768),
    "train": (1408, 462),
    "mallard-fly": (994, 610),
}
SCENE_ORDER = ("car-turn", "surf", "train", "mallard-fly")
BUDGETS = (32, 64, 96, 128, 256, 384, 480, 512)
LADDER_BUDGETS = (32, 64, 128, 256, 512)
RATE_TOLERANCE = 0.08

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
    "font.size": 9.5,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

INK = "#162028"
SUB = "#424c55"
ACCENT = "#0b5d7a"
WARN = "#9c480a"


def rgb8_from_yuv(frames_yuv: list[Tensor]) -> Tensor:
    rgb = ycbcr2rgb(torch.cat(frames_yuv, dim=0).float() + 0.5)
    return rgb.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu()


def save_png(path: Path, frame_chw_u8: Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = frame_chw_u8.permute(1, 2, 0).contiguous().numpy()
    Image.fromarray(arr).save(path)


def crop_image(path: Path, scene: str) -> Image.Image:
    x, y = CROPS[scene]
    with Image.open(path) as img:
        return img.convert("RGB").crop((x, y, x + CROP_W, y + CROP_H))


class RGB8Scorer:
    """Exact full-frame 1920x1080 RGB8 scorer matching results/pht_tok/adaptok_comparison."""

    def __init__(self) -> None:
        suite = MetricSuite("cuda", ("lpips", "dists"))
        if suite.errors:
            raise RuntimeError(str(suite.errors))
        self.lpips: Any = suite.networks["lpips"].to(memory_format=torch.channels_last)
        self.dists: Any = suite.networks["dists"].to(memory_format=torch.channels_last)

    @torch.inference_mode()
    def score_clip(self, src_f32_cuda: Tensor, rec_u8_cpu: Tensor) -> dict[str, float]:
        mses: list[float] = []
        lps: list[float] = []
        dsts: list[float] = []
        for a, b_u8 in zip(src_f32_cuda.split(4), rec_u8_cpu.split(4), strict=True):
            b = b_u8.cuda().float().div_(255.0).contiguous(memory_format=torch.channels_last)
            mse = (a - b).square().mean(dim=(1, 2, 3))
            lp = self.lpips(a * 2.0 - 1.0, b * 2.0 - 1.0).flatten()
            ds = self.dists(a, b, batch_average=False).flatten()
            mses.extend(float(v) for v in mse.tolist())
            lps.extend(float(v) for v in lp.tolist())
            dsts.extend(float(v) for v in ds.tolist())
        mean_mse = mean(mses)
        return {
            "mse": mean_mse,
            "psnr_db": -10.0 * math.log10(mean_mse),
            "lpips": mean(lps),
            "dists": mean(dsts),
        }

    @torch.inference_mode()
    def score_single_frame(self, src_frame_f32_cuda: Tensor, rec_frame_u8_cpu: Tensor) -> dict[str, float]:
        a = src_frame_f32_cuda.unsqueeze(0)
        b = rec_frame_u8_cpu.unsqueeze(0).cuda().float().div_(255.0).contiguous(memory_format=torch.channels_last)
        mse = float((a - b).square().mean().item())
        lp = float(self.lpips(a * 2.0 - 1.0, b * 2.0 - 1.0).item())
        ds = float(self.dists(a, b, batch_average=False).item())
        return {"mse": mse, "psnr_db": -10.0 * math.log10(mse), "lpips": lp, "dists": ds}


def encode_clip_qp(
    tx: PHTEncoder, yuv: Tensor, units: list[Unit], qp: int, layers: int, k_ref: int, backend: str
) -> tuple[int, list[Any], str]:
    mode = mode_for(backend, layers)
    tx.key = None
    packets: list[Any] = [tx.encode_intra(yuv[:1], qp, units[0].start)]
    for u in units[1:]:
        packets.append(
            tx.encode_chunk_once(
                yuv[u.start : u.start + u.valid], qp, u.start, k_ref, mode=mode, reset=u.reset, commit=True
            )
        )
    assert tx.adapter.reference is not None
    total_bytes = sum(len(p.data) for p in packets)
    return total_bytes, packets, tx.adapter.reference.digest()


def decode_clip_stage(
    rx: PHTDecoder, packets: list[Any], units: list[Unit], stage: int, expected_ref_digest: str | None = None
) -> tuple[Tensor, int]:
    rx.key = None
    frames_yuv: list[Tensor] = []
    used_bytes = 0
    for pkt, u in zip(packets, units, strict=True):
        if u.intra:
            raw = pkt.data
        else:
            end = pkt.prefix_boundaries[stage - 1]
            raw = pkt.prefix(max_bytes=end)
        used_bytes += len(raw)
        sess = rx.decode_prefix(raw, commit=True)
        out = sess.reconstruct()
        frames_yuv.extend(out)
    if expected_ref_digest is not None:
        assert rx.adapter.reference is not None
        if rx.adapter.reference.digest() != expected_ref_digest:
            raise ValueError("Closed-loop sender/receiver reference mismatch!")
    return rgb8_from_yuv(frames_yuv), used_bytes


def decode_progressive_stages_incremental(
    rx: PHTDecoder,
    packets: list[Any],
    units: list[Unit],
    stages: tuple[int, ...],
    expected_ref_digest: str,
) -> dict[int, tuple[Tensor, int]]:
    """Incrementally feed prefixes 1..K on one session per unit (preview <k_ref, commit at k_ref, refine to K)."""
    rx.key = None
    max_stage = max(stages)
    wanted = set(stages)
    frames_by_st: dict[int, list[Tensor]] = {st: [] for st in stages}
    bytes_by_st: dict[int, int] = dict.fromkeys(stages, 0)

    for pkt, u in zip(packets, units, strict=True):
        if u.intra:
            sess = rx.decode_prefix(pkt.data, commit=True)
            out0 = sess.reconstruct()
            for st in stages:
                frames_by_st[st].extend(out0)
                bytes_by_st[st] += len(pkt.data)
            continue

        sess = rx.begin_chunk(commit=True)
        prev_end = 0
        for st in range(1, max_stage + 1):
            end = pkt.prefix_boundaries[st - 1]
            sess.append_bytes(pkt.data[prev_end:end], offset=prev_end)
            if sess.decode_new_layers() != st:
                raise ValueError(f"Expected stage {st}")
            if st in wanted:
                frames_by_st[st].extend(sess.reconstruct())
                bytes_by_st[st] += end
            prev_end = end

    assert rx.adapter.reference is not None
    if rx.adapter.reference.digest() != expected_ref_digest:
        raise ValueError("Incremental progressive decode reference mismatch!")
    return {st: (rgb8_from_yuv(frames_by_st[st]), bytes_by_st[st]) for st in stages}


def find_matched_qps(
    tx: PHTEncoder,
    yuv: Tensor,
    units: list[Unit],
    target_sizes: dict[int, int],
    layers: int,
    k_ref: int,
    backend: str,
    existing_qps: list[int] | None = None,
) -> dict[int, tuple[int, list[Any], str]]:
    """Coarse-to-fine exact QP search across [0..63] exploiting monotonic rate(qp)."""
    cache: dict[int, tuple[int, list[Any], str]] = {}

    def eval_qp(q: int) -> tuple[int, list[Any], str]:
        if q not in cache:
            cache[q] = encode_clip_qp(tx, yuv, units, q, layers, k_ref, backend)
        return cache[q]

    if existing_qps:
        for q in sorted(set(existing_qps)):
            eval_qp(q)
        return cache

    coarse = list(range(0, 64, 4)) + [63]
    for q in coarse:
        eval_qp(q)

    best_by_budget: dict[int, int] = {}
    for budget, target in target_sizes.items():
        q_coarse = min(cache, key=lambda q: (abs(cache[q][0] - target), cache[q][0], q))
        for q_nb in range(max(0, q_coarse - 3), min(63, q_coarse + 3) + 1):
            eval_qp(q_nb)
        best_by_budget[budget] = min(cache, key=lambda q: (abs(cache[q][0] - target), cache[q][0], q))

    needed_qps = set(best_by_budget.values())
    return {q: cache[q] for q in sorted(needed_qps)}


def render_multi_scene_sheet(
    out_path: Path,
    title: str,
    subtitle: str,
    scenes: tuple[str, ...],
    col_headers: tuple[str, ...],
    panel_grid: list[list[tuple[Image.Image, str, str]]],
    pdf: PdfPages | None = None,
) -> None:
    nrows = len(scenes)
    ncols = len(col_headers)
    width = 13.8
    margins = 0.24
    gutter = 0.10
    img_w = (width - 2 * margins - (ncols - 1) * gutter) / ncols
    img_h = img_w * CROP_H / CROP_W
    top_m, bot_m, row_sp = 0.94, 0.70, 0.50
    height = top_m + bot_m + nrows * img_h + (nrows - 1) * row_sp

    fig = plt.figure(figsize=(width, height), facecolor="white")
    grid = fig.add_gridspec(
        nrows,
        ncols,
        left=margins / width,
        right=1.0 - margins / width,
        bottom=bot_m / height,
        top=1.0 - top_m / height,
        wspace=gutter / img_w,
        hspace=row_sp / img_h,
    )

    fig.text(margins / width, (height - 0.14) / height, title, fontsize=14.5, weight="bold", color=INK, va="top")
    fig.text(margins / width, (height - 0.43) / height, subtitle, fontsize=9.5, color=SUB, va="top")

    for r_idx, scene in enumerate(scenes):
        for c_idx in range(ncols):
            img, line1, line2 = panel_grid[r_idx][c_idx]
            ax = fig.add_subplot(grid[r_idx, c_idx])
            ax.imshow(img, interpolation="nearest")
            ax.set_axis_off()
            pos = ax.get_position()
            if r_idx == 0:
                fig.text(
                    pos.x0,
                    pos.y1 + 0.08 / height,
                    col_headers[c_idx],
                    fontsize=9.8,
                    weight="bold",
                    color=INK,
                    va="bottom",
                )
            if line1:
                fig.text(pos.x0, pos.y0 - 0.055 / height, line1, fontsize=8.3, color=INK, va="top", weight="bold")
            if line2:
                fig.text(pos.x0, pos.y0 - 0.225 / height, line2, fontsize=8.0, color=SUB, va="top")

    fig.text(
        margins / width,
        0.14 / height,
        "Native 1920x1080 RGB8 evaluation (448x252 lossless crops). Physical bitrates include all headers; PSNR/LPIPS-Alex computed on full 1080p clips.",
        fontsize=8.0,
        color=SUB,
        va="bottom",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    if out_path.suffix == ".png":
        fig.savefig(out_path.with_suffix(".pdf"), dpi=300)
    if pdf is not None:
        pdf.savefig(fig, dpi=300)
    plt.close(fig)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-weights", type=Path, default=Path("/home/whisperliang/CP-AdapTok/checkpoints"))
    parser.add_argument("--ckpt-root", type=Path, default=ROOT / ".build/pht-tok/checkpoints")
    parser.add_argument("--legacy-dir", type=Path, default=ROOT / "results/pht_tok/adaptok_comparison")
    parser.add_argument("--output", type=Path, default=ROOT / "results/pht_tok/ordered/adaptok_visuals")
    args = parser.parse_args()

    set_torch_env()
    out_dir = args.output
    native_out = out_dir / "native"
    fig_out = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load legacy AdapTok & A0 per_clip metrics
    legacy_rows: dict[tuple[str, int], dict[str, str]] = {}
    with (args.legacy_dir / "per_clip.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            legacy_rows[(row["scene"], int(row["budget_per_group"]))] = row

    sources, counts = calibration()
    if counts.get("validation", 0) != 0 or counts.get("test", 0) != 0:
        raise RuntimeError(f"Data isolation violated: {counts}")
    source_by_scene = {s.name.split(":")[-1]: s for s in sources}

    # Verify pixel-exact alignment with saved AdapTok source.png
    src_cuda: dict[str, Tensor] = {}
    for scene in SCENE_ORDER:
        s = source_by_scene[scene]
        src_u8 = s.rgb.mul(255.0).round().to(torch.uint8).cpu()
        saved_src = torch.from_numpy(
            np.array(Image.open(args.legacy_dir / "native" / scene / "source.png").convert("RGB"), dtype=np.uint8, copy=True)
        ).permute(2, 0, 1)
        if not torch.equal(src_u8[SAMPLE], saved_src):
            raise RuntimeError(f"Source frame mismatch on {scene}!")
        src_cuda[scene] = s.rgb.cuda().float().contiguous(memory_format=torch.channels_last)

    scorer = RGB8Scorer()

    model_specs = [
        ("a3_hts", args.ckpt_root / "a3", "hts", 16, 8),
        ("a4_hts", args.ckpt_root / "a4", "hts", 8, 4),
        ("a3_ld", args.ckpt_root / "a3", "ld", 8, 5),
        ("a4_ld", args.ckpt_root / "a4", "ld", 8, 5),
    ]

    matched_records: list[dict[str, Any]] = []
    img_lookup: dict[tuple[str, str, int], tuple[Path, dict[str, Any]]] = {}
    matched_csv_path = out_dir / "matched_per_clip.csv"

    with torch.cuda.stream(torch.cuda.Stream()):
        if matched_csv_path.is_file():
            with matched_csv_path.open(newline="") as f:
                for r in csv.DictReader(f):
                    rec_loaded: dict[str, Any] = {
                        "method": r["method"],
                        "backend": r["backend"],
                        "layers": int(r["layers"]),
                        "scene": r["scene"],
                        "budget_per_group": int(r["budget_per_group"]),
                        "qp": int(r["qp"]),
                        "original_bytes": int(r["original_bytes"]),
                        "bytes": int(r["bytes"]),
                        "original_mbps": float(r["original_mbps"]),
                        "mbps": float(r["mbps"]),
                        "rate_gap_pct": float(r["rate_gap_pct"]),
                        "matched": r["matched"] == "True",
                        "psnr_db": float(r["psnr_db"]),
                        "lpips": float(r["lpips"]),
                        "dists": float(r["dists"]),
                        "mse": float(r["mse"]),
                        "psnr_gain_vs_adaptok_db": float(r["psnr_gain_vs_adaptok_db"]),
                        "lpips_diff_vs_adaptok": float(r["lpips_diff_vs_adaptok"]),
                        "image_path": r["image_path"],
                    }
                    matched_records.append(rec_loaded)
                    img_lookup[(rec_loaded["method"], rec_loaded["scene"], rec_loaded["budget_per_group"])] = (
                        out_dir / rec_loaded["image_path"],
                        rec_loaded,
                    )
        else:
            for m_key, w_dir, backend, layers, k_ref in model_specs:
                delay = 1 if backend == "ld" else 8
                ident = model_identifier(w_dir, SKIP, backend)
                tx = PHTEncoder(NativeNetworks(w_dir, backend, SKIP), ident, backend=backend)
                rx = PHTDecoder(NativeNetworks(w_dir, backend, SKIP), ident, backend=backend)

                for scene in SCENE_ORDER:
                    s = source_by_scene[scene]
                    units = list(NativeSchedule(delay, reset_interval=128).units(len(s.rgb)))
                    seconds = len(s.rgb) / s.fps
                    targets = {b: int(legacy_rows[(scene, b)]["original_bytes"]) for b in BUDGETS}
                    existing_files = (
                        sorted((native_out / scene).glob(f"{m_key}_Q*.png"))
                        if (native_out / scene).is_dir()
                        else []
                    )
                    cached_qps = [int(p.stem.split("_Q")[1]) for p in existing_files]
                    qp_Pool = find_matched_qps(
                        tx, s.yuv, units, targets, layers, k_ref, backend, existing_qps=cached_qps or None
                    )

                    decoded_qp_cache: dict[int, tuple[Path, dict[str, float], int]] = {}
                    for b in BUDGETS:
                        orig_bytes = targets[b]
                        qp = min(qp_Pool, key=lambda q: (abs(qp_Pool[q][0] - orig_bytes), qp_Pool[q][0], q))
                        if qp not in decoded_qp_cache:
                            tot_b, pkts, ref_dig = qp_Pool[qp]
                            rec_u8, used_b = decode_clip_stage(rx, pkts, units, layers, ref_dig)
                            assert used_b == tot_b
                            png_path = native_out / scene / f"{m_key}_Q{qp:02d}.png"
                            save_png(png_path, rec_u8[SAMPLE])
                            scores_d = scorer.score_clip(src_cuda[scene], rec_u8)
                            decoded_qp_cache[qp] = (png_path, scores_d, tot_b)

                        png_path, scores_d, tot_b = decoded_qp_cache[qp]
                        mbps_val = tot_b * 8.0 / seconds / 1e6
                        orig_mbps = float(legacy_rows[(scene, b)]["original_mbps"])
                        gap_pct = 100.0 * (tot_b / orig_bytes - 1.0)
                        rec_row: dict[str, Any] = {
                            "method": m_key,
                            "backend": backend,
                            "layers": layers,
                            "scene": scene,
                            "budget_per_group": b,
                            "qp": qp,
                            "original_bytes": orig_bytes,
                            "bytes": tot_b,
                            "original_mbps": orig_mbps,
                            "mbps": mbps_val,
                            "rate_gap_pct": gap_pct,
                            "matched": abs(gap_pct) <= RATE_TOLERANCE * 100.0,
                            "psnr_db": scores_d["psnr_db"],
                            "lpips": scores_d["lpips"],
                            "dists": scores_d["dists"],
                            "mse": scores_d["mse"],
                            "psnr_gain_vs_adaptok_db": (
                                scores_d["psnr_db"] - float(legacy_rows[(scene, b)]["original_psnr_db"])
                            ),
                            "lpips_diff_vs_adaptok": (
                                scores_d["lpips"] - float(legacy_rows[(scene, b)]["original_lpips"])
                            ),
                            "image_path": str(png_path.relative_to(out_dir)),
                        }
                        matched_records.append(rec_row)
                        img_lookup[(m_key, scene, b)] = (png_path, rec_row)
                    print(f"[Matched-Rate] {m_key} {scene} complete", flush=True)

        # Single-stream progressive truncation comparison matching the ~0.9-3.4 Mbps AdapTok range
        prog_specs = [
            ("car-turn", 46, ("a0_hts", args.base_weights, "hts", 8, 4, (1, 4, 6, 8))),
            ("car-turn", 46, ("a4_hts", args.ckpt_root / "a4", "hts", 8, 4, (1, 4, 6, 8))),
            ("car-turn", 42, ("a4_ld", args.ckpt_root / "a4", "ld", 8, 5, (1, 3, 5, 8))),
            ("mallard-fly", 44, ("a0_hts", args.base_weights, "hts", 8, 4, (1, 4, 6, 8))),
            ("mallard-fly", 44, ("a4_hts", args.ckpt_root / "a4", "hts", 8, 4, (1, 4, 6, 8))),
            ("mallard-fly", 39, ("a4_ld", args.ckpt_root / "a4", "ld", 8, 5, (1, 3, 5, 8))),
        ]
        prog_records: list[dict[str, Any]] = []
        prog_lookup: dict[tuple[str, str, int], tuple[Path, dict[str, Any]]] = {}
        for scene, qp_fixed, (p_key, w_dir, backend, layers, k_ref, st_tuple) in prog_specs:
            s = source_by_scene[scene]
            delay = 1 if backend == "ld" else 8
            units = list(NativeSchedule(delay, reset_interval=128).units(len(s.rgb)))
            seconds = len(s.rgb) / s.fps
            ident = model_identifier(w_dir, SKIP, backend)
            tx = PHTEncoder(NativeNetworks(w_dir, backend, SKIP), ident, backend=backend)
            rx = PHTDecoder(NativeNetworks(w_dir, backend, SKIP), ident, backend=backend)
            _, pkts, ref_dig = encode_clip_qp(tx, s.yuv, units, qp_fixed, layers, k_ref, backend)
            decoded_stages = decode_progressive_stages_incremental(rx, pkts, units, st_tuple, ref_dig)
            for idx_st, st in enumerate(st_tuple):
                rec_u8, used_b = decoded_stages[st]
                png_p = native_out / scene / f"prog_{p_key}_Q{qp_fixed:02d}_s{st}.png"
                save_png(png_p, rec_u8[SAMPLE])
                scores_p = scorer.score_clip(src_cuda[scene], rec_u8)
                prow = {
                    "scene": scene,
                    "method": p_key,
                    "qp": qp_fixed,
                    "stage": st,
                    "slot_idx": idx_st,
                    "mbps": used_b * 8.0 / seconds / 1e6,
                    "psnr_db": scores_p["psnr_db"],
                    "lpips": scores_p["lpips"],
                    "dists": scores_p["dists"],
                }
                prog_records.append(prow)
                prog_lookup[(scene, p_key, idx_st)] = (png_p, prow)

    write_csv(out_dir / "matched_per_clip.csv", matched_records)
    write_csv(out_dir / "single_stream_progressive.csv", prog_records)

    # Aggregate summary across all 4 scenes by budget
    agg_rows: list[dict[str, Any]] = []
    for b in BUDGETS:
        orig_sub = [legacy_rows[(sc, b)] for sc in SCENE_ORDER]
        orig_mse = mean(float(r["original_mse"]) for r in orig_sub)
        a0_sub = [r for r in orig_sub if r["matched"] == "True"]
        a0_mse = mean(float(r["pht_mse"]) for r in a0_sub)
        row_summary: dict[str, Any] = {
            "budget_per_group": b,
            "adaptok_mbps": mean(float(r["original_mbps"]) for r in orig_sub),
            "adaptok_psnr_db": -10.0 * math.log10(orig_mse),
            "adaptok_lpips": mean(float(r["original_lpips"]) for r in orig_sub),
            "adaptok_dists": mean(float(r["original_dists"]) for r in orig_sub),
            "a0_hts_psnr_db": -10.0 * math.log10(a0_mse),
            "a0_hts_lpips": mean(float(r["pht_lpips"]) for r in a0_sub),
            "a0_hts_dists": mean(float(r["pht_dists"]) for r in a0_sub),
        }
        for m_key, _, _, _, _ in model_specs:
            m_sub = [img_lookup[(m_key, sc, b)][1] for sc in SCENE_ORDER if img_lookup[(m_key, sc, b)][1]["matched"]]
            if m_sub:
                m_mse = mean(float(r["mse"]) for r in m_sub)
                row_summary[f"{m_key}_matched_clips"] = len(m_sub)
                row_summary[f"{m_key}_mbps"] = mean(float(r["mbps"]) for r in m_sub)
                row_summary[f"{m_key}_psnr_db"] = -10.0 * math.log10(m_mse)
                row_summary[f"{m_key}_lpips"] = mean(float(r["lpips"]) for r in m_sub)
                row_summary[f"{m_key}_dists"] = mean(float(r["dists"]) for r in m_sub)
        agg_rows.append(row_summary)
    write_csv(out_dir / "matched_rate_summary.csv", agg_rows)
    write_json(out_dir / "visual_comparison_summary.json", {"pixel_reads": counts, "rate_summary": agg_rows})

    # Render Figure 1A & 1B: All 4 scenes at 0.42 Mbps (K=32) and 1.69 Mbps (K=128)
    for b_target, fname, rate_desc in [
        (32, "four_scenes_042mbps.png", "Low Bitrate (~0.42 Mbps, 32 tokens/group in AdapTok)"),
        (128, "four_scenes_169mbps.png", "Standard Streaming Bitrate (~1.69 Mbps, 128 tokens/group in AdapTok)"),
        (256, "four_scenes_337mbps.png", "High Streaming Bitrate (~3.37 Mbps, 256 tokens/group in AdapTok)"),
    ]:
        grid_rows: list[list[tuple[Image.Image, str, str]]] = []
        for sc in SCENE_ORDER:
            leg = legacy_rows[(sc, b_target)]
            src_img = crop_image(args.legacy_dir / "native" / sc / "source.png", sc)
            adap_img = crop_image(args.legacy_dir / leg["original_image"], sc)
            a0_img = crop_image(args.legacy_dir / leg["pht_image"], sc)
            a4_hts_p, a4_hts_r = img_lookup[("a4_hts", sc, b_target)]
            a4_ld_p, a4_ld_r = img_lookup[("a4_ld", sc, b_target)]

            grid_rows.append([
                (src_img, f"{sc} (frame {int(leg['frame_id']):04d})", f"Crop ({CROPS[sc][0]}, {CROPS[sc][1]}) · Ground Truth"),
                (
                    adap_img,
                    f"{float(leg['original_mbps']):.3f} Mbps · K={b_target}",
                    f"PSNR {float(leg['original_psnr_db']):.2f} dB · LPIPS {float(leg['original_lpips']):.3f}",
                ),
                (
                    a0_img,
                    f"{float(leg['pht_mbps']):.3f} Mbps · QP {leg['pht_qp']}",
                    f"PSNR {float(leg['pht_psnr_db']):.2f} dB · LPIPS {float(leg['pht_lpips']):.3f}",
                ),
                (
                    crop_image(a4_hts_p, sc),
                    f"{a4_hts_r['mbps']:.3f} Mbps · QP {a4_hts_r['qp']}",
                    f"PSNR {a4_hts_r['psnr_db']:.2f} dB · LPIPS {a4_hts_r['lpips']:.3f}",
                ),
                (
                    crop_image(a4_ld_p, sc),
                    f"{a4_ld_r['mbps']:.3f} Mbps · QP {a4_ld_r['qp']}",
                    f"PSNR {a4_ld_r['psnr_db']:.2f} dB · LPIPS {a4_ld_r['lpips']:.3f}",
                ),
            ])

        render_multi_scene_sheet(
            fig_out / fname,
            f"Native 1080p Reconstruction Comparison — {rate_desc}",
            "Unseen DAVIS2017 holdout clips · Identical 448x252 crops · Real entropy-coded bitstreams vs AdapTok F13W",
            SCENE_ORDER,
            (
                "Source (1080p)",
                "Original AdapTok",
                "Zero-Train A0 (HT-S)",
                "Ordered A4-Percep (HT-S)",
                "Ordered A4-Percep (LD)",
            ),
            grid_rows,
        )

    # Render Figure 2: Per-scene 5-rate ladder (0.42, 0.84, 1.69, 3.37, 6.74 Mbps) + combined PDF
    with PdfPages(fig_out / "ordered_vs_adaptok_atlas.pdf") as pdf:
        for sc in SCENE_ORDER:
            ladder_grid: list[list[tuple[Image.Image, str, str]]] = []
            src_img = crop_image(args.legacy_dir / "native" / sc / "source.png", sc)
            frame_id = int(legacy_rows[(sc, 32)]["frame_id"])
            for b in LADDER_BUDGETS:
                leg = legacy_rows[(sc, b)]
                adap_img = crop_image(args.legacy_dir / leg["original_image"], sc)
                a3_hts_p, a3_hts_r = img_lookup[("a3_hts", sc, b)]
                a4_hts_p, a4_hts_r = img_lookup[("a4_hts", sc, b)]
                a4_ld_p, a4_ld_r = img_lookup[("a4_ld", sc, b)]
                ladder_grid.append([
                    (src_img, f"Target ~{float(leg['original_mbps']):.2f} Mbps", f"{sc} frame {frame_id:04d}"),
                    (
                        adap_img,
                        f"{float(leg['original_mbps']):.3f} Mbps · K={b}",
                        f"{float(leg['original_psnr_db']):.2f} dB · LPIPS {float(leg['original_lpips']):.3f}",
                    ),
                    (
                        crop_image(a3_hts_p, sc),
                        f"{a3_hts_r['mbps']:.3f} Mbps · QP {a3_hts_r['qp']}",
                        f"{a3_hts_r['psnr_db']:.2f} dB · LPIPS {a3_hts_r['lpips']:.3f}",
                    ),
                    (
                        crop_image(a4_hts_p, sc),
                        f"{a4_hts_r['mbps']:.3f} Mbps · QP {a4_hts_r['qp']}",
                        f"{a4_hts_r['psnr_db']:.2f} dB · LPIPS {a4_hts_r['lpips']:.3f}",
                    ),
                    (
                        crop_image(a4_ld_p, sc),
                        f"{a4_ld_r['mbps']:.3f} Mbps · QP {a4_ld_r['qp']}",
                        f"{a4_ld_r['psnr_db']:.2f} dB · LPIPS {a4_ld_r['lpips']:.3f}",
                    ),
                ])

            scene_png = fig_out / f"scene_{sc}.png"
            render_multi_scene_sheet(
                scene_png,
                f"Rate-Matched 1080p Reconstruction Ladder — {sc} (frame {frame_id:04d})",
                f"5 bitrate tiers (0.42–6.74 Mbps) · Crop ({CROPS[sc][0]}, {CROPS[sc][1]}) · Comparing A3 (PSNR) and A4 (Perceptual) vs AdapTok",
                tuple(str(b) for b in LADDER_BUDGETS),
                (
                    "Source (1080p)",
                    "Original AdapTok",
                    "Ordered A3-PSNR (HT-S)",
                    "Ordered A4-Percep (HT-S)",
                    "Ordered A4-Percep (LD)",
                ),
                ladder_grid,
                pdf=pdf,
            )

        # Render Figure 3: Single-Stream Progressive Truncation (No Re-encoding!)
        for sc in ("car-turn", "mallard-fly"):
            adap_budgets = (64, 96, 128, 256)
            p_rows: list[list[tuple[Image.Image, str, str]]] = []
            # Row 0: Original AdapTok progressive token truncation
            r_adap: list[tuple[Image.Image, str, str]] = []
            for kb in adap_budgets:
                leg = legacy_rows[(sc, kb)]
                r_adap.append((
                    crop_image(args.legacy_dir / leg["original_image"], sc),
                    f"AdapTok K={kb} · {float(leg['original_mbps']):.2f} Mbps",
                    f"PSNR {float(leg['original_psnr_db']):.2f} dB · LPIPS {float(leg['original_lpips']):.3f}",
                ))
            p_rows.append(r_adap)

            for p_key, label_short in [
                ("a0_hts", "A0 Zero-Train (HT-S)"),
                ("a4_hts", "Ordered A4 (HT-S)"),
                ("a4_ld", "Ordered A4 (LD)"),
            ]:
                r_pht: list[tuple[Image.Image, str, str]] = []
                for idx_st in range(4):
                    p_png, prow = prog_lookup[(sc, p_key, idx_st)]
                    r_pht.append((
                        crop_image(p_png, sc),
                        f"{label_short} s={prow['stage']}/8 · {prow['mbps']:.2f} Mbps",
                        f"PSNR {prow['psnr_db']:.2f} dB · LPIPS {prow['lpips']:.3f}",
                    ))
                p_rows.append(r_pht)

            render_multi_scene_sheet(
                fig_out / f"single_stream_progressive_{sc}.png",
                f"Single-Stream Progressive Prefix Truncation (Encode Once, Truncate Bytes) — {sc}",
                "Row 1: AdapTok token prefix · Row 2: Unordered Zero-Train A0 · Rows 3–4: Ordered PHT-Tok-Perceptual (A4 HT-S & LD)",
                ("AdapTok", "A0-HTS", "A4-HTS", "A4-LD"),
                ("Prefix Tier 1 (Base)", "Prefix Tier 2 (Ref k0)", "Prefix Tier 3 (Mid)", "Prefix Tier 4 (Full)"),
                p_rows,
                pdf=pdf,
            )
    plt.close("all")
    print("All visual comparison figures and ledgers generated successfully.", flush=True)


if __name__ == "__main__":
    main()
