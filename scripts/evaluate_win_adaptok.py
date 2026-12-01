"""Evaluate Win-AdapTok uniform prefixes, GPU top-k adaptive budgets, and visual crops at native 1080p."""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

import torch
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.metrics import MetricSuite, psnr  # noqa: E402
from fast_hd import PyrAdapTok, PyramidConfig, WinAdapTok, WinAdapTokConfig, WinStateCache  # noqa: E402
from scripts.verify_v2_anti_collapse_200steps import validation_clip  # noqa: E402

SCENES = {
    "blackswan": (720, 420, 1200, 690),
    "car-roundabout": (1040, 460, 1520, 730),
    "dog": (640, 465, 1120, 735),
}
FRAME = 7


def _quality(metrics: MetricSuite, source: Tensor, decoded: Tensor) -> dict:
    rows = [metrics(x[None], y[None]) for x, y in zip(source, decoded, strict=True)]
    return dict(
        global_psnr=psnr(mean(row["mse"] for row in rows)),
        mean_frame_psnr=mean(row["psnr"] for row in rows),
        frame_psnr=rows[FRAME]["psnr"],
        ms_ssim=mean(row["ms-ssim"] for row in rows),
        lpips=mean(row["lpips"] for row in rows),
    )


def _save_frame(path: Path, frames: Tensor) -> None:
    pixels = frames[FRAME].mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(pixels).save(path)


def _render_strip(
    scene: str, entries: list[tuple[str, str, dict | None]], output: Path, *, crop: bool,
) -> None:
    box = SCENES[scene]
    width, height = (box[2] - box[0], box[3] - box[1]) if crop else (1920, 1080)
    header, gap = 92, 10
    canvas = Image.new("RGB", (len(entries) * (width + gap) - gap, height + header), "#f5f7fa")
    draw = ImageDraw.Draw(canvas)
    label = ImageFont.load_default(size=22)
    detail = ImageFont.load_default(size=17)
    for i, (key, title, metric) in enumerate(entries):
        left = i * (width + gap)
        draw.text((left + 12, 8), title, fill="#152434", font=label)
        subtitle = f"{scene} · frame {FRAME + 1}"
        if metric is not None:
            subtitle += (
                f" · {metric['global_psnr']:.2f} dB · LPIPS {metric['lpips']:.3f} · {metric['tokens']:,} tok"
            )
        draw.text((left + 12, 44), subtitle, fill="#495e70", font=detail)
        with Image.open(output / f"{scene}-{key}.png") as image:
            canvas.paste(image.crop(box) if crop else image, (left, header))
    suffix = "pixel-crops" if crop else "1080p"
    canvas.save(output / f"{scene}-win-comparison-{suffix}.png")


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/win_adaptok_1080p.yaml")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / ".build/win-adaptok/trained/win-adaptok.pt")
    parser.add_argument("--v2-checkpoint", type=Path, default=ROOT / ".build/fast-hd-v2/short-fit/pyr-adaptok.pt")
    parser.add_argument(
        "--official-metrics",
        type=Path,
        default=ROOT / ".build/fast-hd-v2/reconstruction/official-metrics.json",
    )
    parser.add_argument("--output", type=Path, default=ROOT / ".build/win-adaptok/evaluation")
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    args.output.mkdir(parents=True, exist_ok=True)

    metrics = MetricSuite("cuda", names=("psnr", "ms-ssim", "lpips"))
    if metrics.errors:
        raise RuntimeError(f"metric suite unavailable: {metrics.errors}")

    config = WinAdapTokConfig.from_yaml(args.config)
    model = WinAdapTok(config).cuda().eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))

    v2_model = None
    if args.v2_checkpoint.exists():
        v2_cfg = PyramidConfig.from_yaml(ROOT / "configs/fast_hd_adaptok_v2.yaml")
        v2_model = PyrAdapTok(v2_cfg).cuda().eval()
        v2_model.load_state_dict(torch.load(args.v2_checkpoint, map_location="cpu", weights_only=True))

    official_data = json.loads(args.official_metrics.read_text()) if args.official_metrics.exists() else None
    report: dict = {}

    for scene in SCENES:
        clip = validation_clip(scene).cuda()
        source = clip[0].transpose(0, 1)
        _save_frame(args.output / f"{scene}-original.png", source)

        uniform_rows: list[dict] = []
        uniform_dec_by_tok: dict[int, Tensor] = {}
        for tier, tok_count in enumerate(model.token_counts((1080, 1920))):
            packed = model.encode(clip, tier, diagnostics=True)
            decoded = model.decode(packed)[0].transpose(0, 1).float().clamp(0, 1)
            uniform_dec_by_tok[tok_count] = decoded
            q = _quality(metrics, source, decoded)
            row = dict(
                tier=tier,
                tokens=tok_count,
                **q,
                unique_codes_per_block=[int(b.codes[0].unique().numel()) for b in packed],
            )
            uniform_rows.append(row)
            _save_frame(args.output / f"{scene}-win-u{tok_count}.png", decoded)

        # Post-hoc prefix truncation verification from single full-tier encoding
        full_encoded = model.encode(clip, model.config.max_tier)
        mid_budget = 3120
        dec_cache = WinStateCache()
        posthoc_frames = []
        for blk in full_encoded:
            dec_blk = model.decode_codes(blk.codes[:, :mid_budget], (1080, 1920), blk.packet.frames, cache=dec_cache)
            dec_cache = dec_blk.cache
            posthoc_frames.append(dec_blk.reconstruction)
        posthoc_rec = torch.cat(posthoc_frames, dim=2)[0].transpose(0, 1).float().clamp(0, 1)
        posthoc_diff = float((posthoc_rec - uniform_dec_by_tok[mid_budget]).abs().max())
        posthoc_q = _quality(metrics, source, posthoc_rec)

        adaptive_budgets = [960, 3120, 7440]
        if model.token_counts((1080, 1920))[-1] > 16080:
            adaptive_budgets.append(16080)
        adaptive_rows: list[dict] = []
        for budget in adaptive_budgets:
            enc_c, dec_c = WinStateCache(), WinStateCache()
            recons = []
            unique_blk = []
            spreads = []
            for chunk in clip.split(4, dim=2):
                enc = model.encode_adaptive(chunk, total_tokens=budget, cache=enc_c)
                dec = model.decode_block(enc, cache=dec_c)
                enc_c, dec_c = enc.cache, dec.cache
                recons.append(dec.reconstruction)
                unique_blk.append(int(enc.codes[0].unique().numel()))
                assert enc.packet.window_slices is not None
                ws = enc.packet.window_slices[0]
                spreads.append([int(ws.min().item()) * config.slice_tokens, int(ws.max().item()) * config.slice_tokens])
            adap_rec = torch.cat(recons, dim=2)[0].transpose(0, 1).float().clamp(0, 1)
            q = _quality(metrics, source, adap_rec)
            adaptive_rows.append(
                dict(tokens=budget, **q, unique_codes_per_block=unique_blk, window_token_min_max=spreads)
            )
            _save_frame(args.output / f"{scene}-win-a{budget}.png", adap_rec)

        scene_entry: dict = {
            "win_uniform": uniform_rows,
            "win_adaptive": adaptive_rows,
            "win_posthoc_3120": {"tokens": mid_budget, "max_abs_diff": posthoc_diff, **posthoc_q},
        }

        strip_entries: list[tuple[str, str, dict | None]] = [("original", "Original 1080p", None)]
        if official_data is not None and scene in official_data.get("scenes", {}):
            off_src = ROOT / ".build/fast-hd-v2/reconstruction" / f"{scene}-official.png"
            if off_src.exists():
                (args.output / f"{scene}-official.png").write_bytes(off_src.read_bytes())
                off_row = official_data["scenes"][scene]
                strip_entries.append(("official", "Official AdapTok (Tiled)", off_row))
                scene_entry["official"] = off_row

        if v2_model is not None:
            v2_packed = v2_model.encode(clip, 4)
            v2_dec = v2_model.decode(v2_packed)[0].transpose(0, 1).float().clamp(0, 1)
            v2_q = _quality(metrics, source, v2_dec)
            v2_row = dict(tokens=8805, **v2_q)
            _save_frame(args.output / f"{scene}-v2-8805.png", v2_dec)
            strip_entries.append(("v2-8805", "Pyr-AdapTok v2 (Max)", v2_row))
            scene_entry["pyr_v2_max"] = v2_row

        max_tok = uniform_rows[-1]["tokens"]
        strip_entries.append(("win-a7440", "Win-AdapTok Adaptive", adaptive_rows[2]))
        if len(adaptive_rows) >= 4:
            strip_entries.append(("win-a16080", "Win-AdapTok Adaptive", adaptive_rows[3]))
        else:
            strip_entries.insert(-1, ("win-a3120", "Win-AdapTok Adaptive", adaptive_rows[1]))
        strip_entries.append((f"win-u{max_tok}", "Win-AdapTok Full", uniform_rows[-1]))

        for crop in (False, True):
            _render_strip(scene, strip_entries, args.output, crop=crop)

        report[scene] = scene_entry
        print(
            f"[{scene}] Uniform PSNR={[round(r['global_psnr'], 2) for r in uniform_rows]} "
            f"LPIPS={[round(r['lpips'], 4) for r in uniform_rows]}",
            flush=True,
        )
        print(
            f"[{scene}] Adaptive PSNR={[(r['tokens'], round(r['global_psnr'], 2), round(r['lpips'], 4)) for r in adaptive_rows]}",
            flush=True,
        )

    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
