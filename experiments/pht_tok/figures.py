"""Render published curves, timing, replay and comparison figures from their ledgers."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from pht_tok.config import DEFAULT_REFERENCE_LAYERS

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "pht-tok",
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.labelsize": 7,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "legend.frameon": False,
})

COLORS = {
    "native": "#1f2937",
    "a0": "#9ca3af",
    "a1": "#60a5fa",
    "a2": "#f59e0b",
    "a3": "#0f766e",
    "a4": "#be185d",
}


def csv_rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def panel(ax, letter: str, title: str) -> None:
    ax.set_title(f"{letter}   {title}", loc="left", fontweight="semibold", pad=7)


def save_figure(fig, folder: Path, name: str, formats: Sequence[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for extension in formats:
        metadata = {"CreationDate": None, "ModDate": None} if extension == "pdf" else (
            {"Date": None} if extension == "svg" else None
        )
        fig.savefig(folder / f"{name}.{extension}", metadata=metadata, dpi=450)
    plt.close(fig)


def plot_ablation_rd(folder: Path, rows: list[dict], formats: Sequence[str]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8))
    fig.subplots_adjust(left=0.11, bottom=0.11, right=0.97, top=0.84, wspace=0.38, hspace=0.52)

    def series_qp32(method_name: str):
        pts = sorted((r for r in rows if r["method"] == method_name and int(r["qp"]) == 32), key=lambda r: int(r["stage"]))
        return [float(r["mbps"]) for r in pts], [float(r["global_psnr"]) for r in pts], [float(r["lpips"]) for r in pts]

    for col, (backend, b_label) in enumerate((("hts", "HT-S"), ("ld", "LD"))):
        kr8, kr16 = (DEFAULT_REFERENCE_LAYERS[backend, layers] for layers in (8, 16))
        ax_p = axes[0, col]
        ax_l = axes[1, col]
        panel(ax_p, "ab"[col], f"{b_label} 1080p progressive PSNR (QP 32)")
        panel(ax_l, "cd"[col], f"{b_label} 1080p progressive LPIPS (QP 32)")

        nat = sorted((r for r in rows if r["method"] == f"native_{backend}"), key=lambda r: float(r["mbps"]))
        nat_r = [float(r["mbps"]) for r in nat]
        ax_p.plot(nat_r, [float(r["global_psnr"]) for r in nat], "--", color=COLORS["native"], lw=1.1, marker="o", ms=2.8, label="Native DCVC-UF")
        ax_l.plot(nat_r, [float(r["lpips"]) for r in nat], "--", color=COLORS["native"], lw=1.1, marker="o", ms=2.8, label="Native DCVC-UF")

        for key, m_name, lbl, mk in (
            ("a0", f"a0_{backend}_L8_r{kr8}", "A0 Zero-train", "^"),
            ("a1", f"a1_{backend}_L8_r{kr8}", "A1 Stage0+Dec", "v"),
            ("a2", f"a2_{backend}_L8_r{kr8}", "A2 Fixed λ", "s"),
            ("a3", f"a3_{backend}_L16_r{kr16}", "A3 Ordered (16-tier)", "o"),
            ("a4", f"a4_{backend}_L8_r{kr8}", "A4 Perceptual (8-tier)", "D"),
        ):
            rx, py, ly = series_qp32(m_name)
            if not rx:
                continue
            ax_p.plot(rx, py, color=COLORS[key], lw=1.3, marker=mk, ms=2.8, label=lbl)
            ax_l.plot(rx, ly, color=COLORS[key], lw=1.3, marker=mk, ms=2.8, label=lbl)

        ax_p.set(xlabel="Physical rate (Mbps)", ylabel="Pooled PSNR (dB)")
        ax_l.set(xlabel="Physical rate (Mbps)", ylabel="LPIPS-Alex (lower is better)")

    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.52, 0.98))
    save_figure(fig, folder, "ablation_rd", formats)


def plot_runtime_and_dynamic(folder: Path, throughput: list[dict], dyn_evidence: dict,
                             formats: Sequence[str]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    fig.subplots_adjust(left=0.16, bottom=0.23, right=0.98, top=0.83, wspace=0.52)

    by_m = {r["method"]: r for r in throughput}
    order = [
        ("native_hts", "Native HT-S", COLORS["native"]),
        ("a0_hts_L8", "A0 HT-S (8-tier)", COLORS["a0"]),
        ("a3_hts_L8", "A3 HT-S (8-tier)", COLORS["a3"]),
        ("a3_hts_L16", "A3 HT-S (16-tier)", COLORS["a3"]),
        ("a4_hts_L8", "A4 HT-S (8-tier)", COLORS["a4"]),
        ("native_ld", "Native LD", COLORS["native"]),
        ("a0_ld_L8", "A0 LD (8-tier)", COLORS["a0"]),
        ("a3_ld_L8", "A3 LD (8-tier)", COLORS["a3"]),
        ("a3_ld_L16", "A3 LD (16-tier)", COLORS["a3"]),
        ("a4_ld_L8", "A4 LD (8-tier)", COLORS["a4"]),
    ]
    present = [(k, lbl, c) for k, lbl, c in order if k in by_m]
    y = np.arange(len(present))
    fps = [float(by_m[k]["serial_fps"]) for k, _, _ in present]
    axes[0].barh(y, fps, color=[c for _, _, c in present], height=0.68)
    axes[0].axvline(30.0, color="#374151", lw=0.9, ls=":")
    axes[0].set(yticks=y, yticklabels=[lbl for _, lbl, _ in present], xlabel="1080p serial FPS")
    axes[0].invert_yaxis()
    panel(axes[0], "a", "H100 1080p throughput")

    scens = ("stable", "pre_encode_change", "post_encode_drop", "recovery", "random")
    s_labels = ("Stable", "Pre-encode", "Post-drop", "Recovery", "Random")
    iv = dyn_evidence["paired_video_intervals"]
    for idx, (backend, b_title, cand_m) in enumerate((("hts", "HT-S dynamic ΔdB", "a3_hts_L16"), ("ld", "LD dynamic ΔdB", "a3_ld_L16"))):
        ax = axes[idx + 1]
        panel(ax, "bc"[idx], b_title)
        ax.axvline(0.0, color="#4b5563", lw=0.8)
        for i, sc in enumerate(scens):
            st_on = iv[sc][f"{cand_m}_minus_native_{backend}"]
            st_or = iv[sc][f"{cand_m}_oracle_minus_native_{backend}"]
            lo, hi = st_on["bootstrap_95_db"]
            ax.hlines(i - 0.14, lo, hi, color="#9ca3af", lw=1.0)
            ax.plot(st_on["mean_db"], i - 0.14, marker="o", color=COLORS["a3"], ms=3.5, linestyle="none", label="A3 Budget" if i == 0 else "")
            ax.plot(st_or["mean_db"], i + 0.14, marker="D", markerfacecolor="white", color=COLORS["a4"], ms=3.5, linestyle="none", label="A3 Oracle" if i == 0 else "")
        ax.set(yticks=np.arange(len(scens)), yticklabels=s_labels, xlabel="Score Δ vs Native Dyn-QP (dB)")
        ax.invert_yaxis()
    axes[1].legend(loc="upper center", bbox_to_anchor=(1.1, -0.24), ncol=2)
    save_figure(fig, folder, "runtime_dynamic", formats)


def plot_extra_rate(folder: Path, summaries: list[dict], formats: Sequence[str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained")
    for backend, ax in zip(("hts", "ld"), axes, strict=True):
        for entry in summaries:
            label, name = entry["meta"]["method"].split("_", 1)
            if label not in ("a3", "a4") or entry["meta"]["backend"] != backend:
                continue
            points = sorted((r for r in entry["equal_quality_extra_rates"]
                             if r["qp"] == 32 and r["extra_rate_global_psnr_pct"] is not None),
                            key=lambda row: row["stage"])
            if points:
                ax.plot([r["stage"] for r in points], [r["extra_rate_global_psnr_pct"] for r in points],
                        color=COLORS[label], marker="o", ms=2.8, label=f"{label.upper()} {name.split('_')[1]}")
        ax.axhline(0, lw=0.7, color="#4b5563")
        ax.set(title=backend.upper(), xlabel="Prefix stage", ylabel="Equal-PSNR extra rate (%)")
        if ax.lines[:-1]:
            ax.legend()
    save_figure(fig, folder, "equal_quality_rate", formats)


def plot_playout(folder: Path, rows: list[dict], formats: Sequence[str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained")
    scenarios = list(dict.fromkeys(r["trace"] for r in rows))
    for backend, ax in zip(("hts", "ld"), axes, strict=True):
        for method, label, color in ((f"native_{backend}", "Native", COLORS["native"]),
                                     (f"a0_{backend}_L8", "A0 L8", COLORS["a0"]),
                                     (f"a3_{backend}_L8", "A3 L8", COLORS["a3"]),
                                     (f"a3_{backend}_L16", "A3 L16", COLORS["a4"])):
            by_trace = {r["trace"]: 100 * float(r["on_time_fraction"]) for r in rows if r["method"] == method}
            ax.plot(scenarios, [by_trace.get(name, np.nan) for name in scenarios], color=color, marker="o", label=label)
        ax.set(title=backend.upper(), ylabel="On-time playout (%)", ylim=(0, 105))
        ax.tick_params(axis="x", labelrotation=25)
        ax.legend()
    save_figure(fig, folder, "on_time_playout", formats)


def plot_visuals(folder: Path, evidence: Path, formats: Sequence[str]) -> None:
    crops = {"car-turn": (816, 606), "surf": (1048, 768), "train": (1408, 462), "mallard-fly": (994, 610)}
    methods = ("adaptok", "a0_hts", "a4_hts", "a4_ld")
    rows = csv_rows(evidence / "matched_per_clip.csv")
    indexed = {(r["scene"], r["method"], int(r["budget_per_group"])): r for r in rows}
    for budget in (32, 128, 256):
        fig, axes = plt.subplots(4, 5, figsize=(10, 6.5), layout="constrained")
        for row_number, (scene, (x, y)) in enumerate(crops.items()):
            entries = [("Source", f"images/{scene}/source.png")]
            for method in methods:
                row = indexed[scene, method, budget]
                label = f"{method}  {float(row['mbps']):.2f} Mbps\n{float(row['psnr_db']):.2f} dB · LPIPS {float(row['lpips']):.3f}"
                entries.append((label, row["image_path"]))
            for ax, (label, path) in zip(axes[row_number], entries, strict=True):
                with Image.open(evidence / path) as img:
                    ax.imshow(img.crop((x, y, x + 448, y + 252)))
                ax.set_title(label if path.rsplit("/", 1)[-1] != "source.png" else scene)
                ax.set_axis_off()
        fig.suptitle(f"AdapTok fixed-width token rate (K={budget}) and PHT-Tok physical rates")
        save_figure(fig, folder, f"adaptok_K{budget}_comparison", formats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="experiment folder or published evidence snapshot")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--formats", nargs="+", choices=("pdf", "png", "svg"), default=("pdf",))
    parser.add_argument("--visuals", type=Path, help="matched-rate ledger and reconstruction images from compare")
    args = parser.parse_args()
    root = args.results
    ablation_dir = root / "ablation"
    if not ablation_dir.is_dir():
        ablation_dir = root / "validation_ablation"
    summaries = [json.loads(path.read_text()) for path in sorted(ablation_dir.glob("*.json"))]
    if summaries:
        native = {(r["method"], r["qp"]): r for summary in summaries for r in summary["native_curves"]}
        curves = [*native.values(), *(r for summary in summaries for r in summary["curves"])]
        plot_ablation_rd(args.output, curves, args.formats)
        plot_extra_rate(args.output, summaries, args.formats)
    throughput = root / "throughput.csv"
    replay = root / "dynamic_evidence.json"
    play = root / "dynamic_network.csv"
    # Published evidence retains its original filenames and byte digests.
    if not throughput.is_file():
        throughput = root / "throughput_ordered.csv"
    if not replay.is_file():
        replay = root / "dynamic_evidence_ordered.json"
    if not play.is_file():
        play = root / "dynamic_network_ordered.csv"
    if throughput.is_file() and replay.is_file():
        plot_runtime_and_dynamic(args.output, csv_rows(throughput), json.loads(replay.read_text()), args.formats)
    if play.is_file():
        plot_playout(args.output, csv_rows(play), args.formats)
    if args.visuals is not None:
        plot_visuals(args.output, args.visuals, args.formats)
    if not (summaries or play.is_file() or args.visuals or (throughput.is_file() and replay.is_file())):
        parser.error("no curve, throughput, replay or comparison ledger was found")


if __name__ == "__main__":
    main()
