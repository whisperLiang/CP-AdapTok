"""Render PHT-Tok rate, runtime, replay, and comparison figures from measured ledgers."""

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from experiments.pht_tok.replay import Case

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "pht-tok",
    "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})

BACKENDS = (("ld", "LD"), ("hts", "HT-S"))
STYLES = {
    "native_dcvc": ("Native DCVC-UF", "#374151", "o"),
    "matched_native": ("Matched Native", "#7c3aed", "s"),
    "pht_tok_full": ("PHT-Tok Full-only", "#c2410c", "D"),
    "pht_tok": ("PHT-Tok Progressive", "#0f766e", "^"),
    "pht_tok_oracle": ("PHT-Tok Oracle", "#2563eb", "v"),
}
SCENARIOS = {
    "stable": "Stable", "pre_encode_change": "Pre-encode", "post_encode_drop": "Post-encode",
    "recovery": "Recovery", "random": "Random",
}


def csv_rows(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save_figure(fig, folder: Path, name: str, formats: Sequence[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for extension in formats:
        metadata = {"CreationDate": None, "ModDate": None} if extension == "pdf" else (
            {"Date": None} if extension == "svg" else None
        )
        fig.savefig(folder / f"{name}.{extension}", metadata=metadata, dpi=450)
    plt.close(fig)


def methods(backend: str, layers: int):
    for method, (label, color, marker) in STYLES.items():
        case = Case.progressive(backend, layers, method=method) if method.startswith("pht_tok") else Case(backend, method=method)
        yield case.name, label, color, marker


def plot_rd(folder: Path, rows: list[dict], layers: int, formats: Sequence[str]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.8), layout="constrained")
    for col, (backend, title) in enumerate(BACKENDS):
        for name, label, color, marker in methods(backend, layers):
            points = sorted((row for row in rows if row["method"] == name and
                             (name != Case.progressive(backend, layers).name or int(row["qp"]) == 32)),
                            key=lambda row: float(row["mbps"]))
            if not points:
                continue
            rate = [float(row["mbps"]) for row in points]
            for ax, metric in zip(axes[:, col], ("global_psnr", "lpips"), strict=True):
                ax.plot(rate, [float(row[metric]) for row in points], color=color, marker=marker, ms=3, label=label)
        axes[0, col].set(title=title, ylabel="Pooled PSNR (dB)")
        axes[1, col].set(xlabel="Physical bitrate (Mbps)", ylabel="LPIPS-Alex")
    axes[0, 0].legend(fontsize=7)
    save_figure(fig, folder, "rate_distortion", formats)


def plot_runtime(folder: Path, rows: list[dict], layers: int, formats: Sequence[str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4), layout="constrained")
    index = {row["method"]: row for row in rows}
    measures = ("encode_fps", "decode_fps", "serial_fps")
    for ax, (backend, title) in zip(axes, BACKENDS, strict=True):
        groups = [(index[name], label, color) for name, label, color, _ in methods(backend, layers)
                  if name in index and not index[name].get("shared_full_decode_timing")]
        x = np.arange(len(measures))
        width = 0.22
        for offset, (row, label, color) in enumerate(groups):
            ax.bar(x + (offset - (len(groups) - 1) / 2) * width,
                   [float(row[key]) for key in measures], width=width, color=color, label=label)
        ax.set(title=title, ylabel="1080p throughput (frames/s)", xticks=x, xticklabels=("Encode", "Decode", "Serial"))
    axes[0].legend(fontsize=7)
    save_figure(fig, folder, "runtime", formats)


def plot_playout(folder: Path, rows: list[dict], layers: int, formats: Sequence[str]) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(8.5, 6.8), layout="constrained", sharex="col")
    for col, (backend, title) in enumerate(BACKENDS):
        axes[0, col].set_title(title)
        for name, label, color, marker in methods(backend, layers):
            by_trace = {row["trace"]: row for row in rows if row["method"] == name}
            if not by_trace:
                continue
            for ax, (field, scale, ylabel) in zip(axes[:, col], (
                ("on_time_fraction", 100, "On-time frames (%)"),
                ("drop_penalized_psnr_db", 1, "Penalized PSNR (dB)"),
                ("on_time_lpips", 1, "On-time LPIPS"),
            ), strict=True):
                raw = [by_trace.get(trace, {}).get(field) for trace in SCENARIOS]
                values = [float(value) * scale if value not in (None, "") else np.nan for value in raw]
                ax.plot(list(SCENARIOS.values()), values, color=color, marker=marker, ms=3, label=label)
                ax.set_ylabel(ylabel)
        axes[-1, col].tick_params(axis="x", labelrotation=22)
    axes[0, 0].legend(fontsize=7)
    save_figure(fig, folder, "dynamic_playout", formats)


def plot_visuals(folder: Path, evidence: Path, formats: Sequence[str]) -> None:
    crops = {"car-turn": (816, 606), "surf": (1048, 768), "train": (1408, 462), "mallard-fly": (994, 610)}
    choices = (
        ("adaptok", "AdapTok-S128"),
        ("native_dcvc_hts", "Native DCVC-UF HT-S"),
        ("matched_native_hts", "Matched Native HT-S"),
        ("pht_tok_full_hts_L8", "PHT-Tok HT-S Full-only"),
        ("pht_tok_full_ld_L8", "PHT-Tok LD Full-only"),
    )
    rows = csv_rows(evidence / "matched_per_clip.csv")
    index = {(row["scene"], row["method"], int(row["budget_per_group"])): row for row in rows}
    for budget in (32, 128, 256):
        fig, axes = plt.subplots(len(crops), len(choices) + 1, figsize=(12, 7), layout="constrained")
        for panels, (scene, (x, y)) in zip(axes, crops.items(), strict=True):
            entries = [(f"Source · {scene}", f"images/{scene}/source.png")]
            for method, name in choices:
                row = index[scene, method, budget]
                rate = f"{float(row['mbps']):.2f} Mbps"
                if row.get("rate_gap_pct"):
                    rate += f" ({float(row['rate_gap_pct']):+.1f}%)"
                label = f"{name}\n{rate}\nLPIPS {float(row['lpips']):.3f}"
                entries.append((label, row["image_path"]))
            for ax, (label, path) in zip(panels, entries, strict=True):
                with Image.open(evidence / path) as img:
                    ax.imshow(img.crop((x, y, x + 448, y + 252)))
                ax.set_title(label, fontsize=7)
                ax.set_axis_off()
        fig.suptitle(f"{budget} AdapTok indices per group at fixed width and the closest codec bitrates")
        save_figure(fig, folder, f"adaptok_K{budget}_comparison", formats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, choices=(8, 16), default=8)
    parser.add_argument("--formats", nargs="+", choices=("pdf", "png", "svg"), default=("pdf",))
    parser.add_argument("--visuals", type=Path, help="matched-rate ledger and reconstruction images from compare")
    args = parser.parse_args()
    ledgers = (
        ("validation_curves.csv", plot_rd),
        ("throughput.csv", plot_runtime),
        ("dynamic_network.csv", plot_playout),
    )
    found = False
    for filename, render in ledgers:
        path = args.results / filename
        if path.is_file():
            render(args.output, csv_rows(path), args.layers, args.formats)
            found = True
    if args.visuals is not None:
        plot_visuals(args.output, args.visuals, args.formats)
    elif not found:
        parser.error("provide a rate, runtime, dynamic replay, or visual comparison ledger")


if __name__ == "__main__":
    main()
