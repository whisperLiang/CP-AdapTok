"""Render audited publication figures for Ordered PHT-Tok (A0–A4)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment = None

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "ordered-pht-tok",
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


def save_audited(fig, folder: Path, name: str) -> None:
    fig.canvas.draw()
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(
            fig, json_out=str(folder / f"{name}.alignment.json"), tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True
        )
    fig.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    vec = folder / f"{name}.svg"
    fig.savefig(vec, metadata={"Date": None})
    vec.write_text("\n".join(line.rstrip() for line in vec.read_text().splitlines()) + "\n")
    fig.savefig(folder / f"{name}.png", dpi=600)
    plt.close(fig)


def plot_ablation_rd(folder: Path, rows: list[dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8))
    fig.subplots_adjust(left=0.11, bottom=0.11, right=0.97, top=0.84, wspace=0.38, hspace=0.52)

    def series_qp32(method_name: str):
        pts = sorted((r for r in rows if r["method"] == method_name and int(r["qp"]) == 32), key=lambda r: int(r["stage"]))
        return [float(r["mbps"]) for r in pts], [float(r["global_psnr"]) for r in pts], [float(r["lpips"]) for r in pts]

    for col, (backend, b_label, kr8, kr16) in enumerate((("hts", "HT-S", 4, 8), ("ld", "LD", 5, 10))):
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
            ("a4", f"a4_{backend}_L16_r{kr16}", "A4 Perceptual (16-tier)", "D"),
        ):
            rx, py, ly = series_qp32(m_name)
            if not rx:
                continue
            ax_p.plot(rx, py, color=COLORS[key], lw=1.3, marker=mk, ms=2.8, label=lbl)
            ax_l.plot(rx, ly, color=COLORS[key], lw=1.3, marker=mk, ms=2.8, label=lbl)

        ax_p.set(xlabel="Physical rate (Mbps)", ylabel="Pooled PSNR (dB)")
        ax_l.set(xlabel="Physical rate (Mbps)", ylabel="LPIPS-Alex (lower is better)")

    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.52, 0.98))
    save_audited(fig, folder, "ordered_ablation_rd")


def plot_runtime_and_dynamic(folder: Path, throughput: list[dict], dyn_evidence: dict) -> None:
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
    save_audited(fig, folder, "ordered_runtime_dynamic")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    fig_dir = args.results / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_ablation_rd(fig_dir, csv_rows(args.results / "validation_curves_all.csv"))
    plot_runtime_and_dynamic(
        fig_dir,
        csv_rows(args.results / "throughput_ordered.csv"),
        json.loads((args.results / "dynamic_evidence_ordered.json").read_text()),
    )


if __name__ == "__main__":
    main()
