"""Compare frozen 16-frame Validation reconstructions at native 1080p."""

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
from scripts.verify_v2_anti_collapse_200steps import stage_summary, validation_clip  # noqa: E402

SCENES = {"car-roundabout": (1040, 460, 1520, 730), "dog": (640, 465, 1120, 735)}
FRAME = 7


def _quality(metrics: MetricSuite, source: Tensor, decoded: Tensor) -> dict:
    rows = [metrics(x[None], y[None]) for x, y in zip(source, decoded, strict=True)]
    return dict(
        global_psnr=psnr(mean(row["mse"] for row in rows)),
        mean_frame_psnr=mean(row["psnr"] for row in rows),
        frame_psnr=rows[FRAME]["psnr"], lpips=mean(row["lpips"] for row in rows),
    )


def _save_frame(path: Path, frames: Tensor) -> None:
    pixels = frames[FRAME].mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(pixels).save(path)


def _fast(args: argparse.Namespace, metrics: MetricSuite) -> dict:
    from fast_hd import FastHDAdapTok, FastHDConfig, PyrAdapTok, PyramidConfig

    model = PyrAdapTok(PyramidConfig.from_yaml(args.config)).cuda().eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    v1 = None
    if args.v1_checkpoint is not None:
        v1 = FastHDAdapTok(FastHDConfig.from_yaml(ROOT / "configs/fast_hd_adaptok.yaml")).cuda().eval()
        v1.load_state_dict(torch.load(args.v1_checkpoint, map_location="cpu", weights_only=True))
    report = {}
    for scene in SCENES:
        clip = validation_clip(scene).cuda()
        source = clip[0].transpose(0, 1)
        _save_frame(args.output / f"{scene}-original.png", source)
        rows = []
        for tier, n in enumerate(model.token_counts((1080, 1920))):
            packed = model.encode(clip, tier, diagnostics=True)
            decoded = model.decode(packed)[0].transpose(0, 1).float().clamp(0, 1)
            rows.append(dict(
                tier=tier, tokens=n, **_quality(metrics, source, decoded),
                unique_codes_per_block=[block.codes[0].unique().numel() for block in packed],
                passes=stage_summary(tuple(block.diagnostics for block in packed)),
            ))
            _save_frame(args.output / f"{scene}-v2-{n}.png", decoded)
        report[scene] = {"v2": rows}
        if v1 is not None:
            rows = []
            for n in (64, 256, 1024):
                output = v1(clip, n)
                decoded = output.reconstruction[0].transpose(0, 1).float().clamp(0, 1)
                rows.append(dict(tokens=n, **_quality(metrics, source, decoded),
                                 unique_codes_per_block=[block.codes[0].unique().numel() for block in output.blocks]))
            report[scene]["v1"] = rows
    return report


def _official(args: argparse.Namespace, metrics: MetricSuite) -> dict:
    from baselines.adaptok.model_adapter import DEFAULT_REVISION, OfficialAdapter
    from baselines.adaptok.reconstruction import reconstruct_window
    from baselines.adaptok.tiling import TileLayout

    class MeasuredAdapter(OfficialAdapter):
        codes: list[Tensor]

        def encode(self, tiles):
            encoded = super().encode(tiles)
            self.codes.append(encoded["bottleneck_rep"].cpu())
            return encoded

    checkpoint = args.official_checkpoint or ROOT / "checkpoints/original_adaptok_official" / DEFAULT_REVISION
    model = MeasuredAdapter(checkpoint)
    layout = TileLayout(1080, 1920)
    report = {}
    for scene in SCENES:
        source = validation_clip(scene)[0].transpose(0, 1).cuda()
        model.codes = []
        recon, _ = reconstruct_window(source, model, layout, [model.total_tokens])
        decoded = recon[model.total_tokens]
        codes = torch.cat(model.codes).reshape(len(layout.coordinates), model.groups, model.tokens_per_group)
        report[scene] = dict(
            tokens=len(layout.coordinates) * model.tokens_per_group, **_quality(metrics, source, decoded),
            unique_codes_per_block=[block.unique().numel() for block in codes.unbind(1)],
        )
        _save_frame(args.output / f"{scene}-official.png", decoded)
    return dict(checkpoint=model.verify_unchanged(), scenes=report)


def _comparison(scene: str, rows: list[tuple[str, str, dict | None]], output: Path, *, crop: bool) -> None:
    box = SCENES[scene]
    width, height = (box[2] - box[0], box[3] - box[1]) if crop else (1920, 1080)
    header, gap = 88, 10
    canvas = Image.new("RGB", (len(rows) * (width + gap) - gap, height + header), "#f5f7fa")
    draw = ImageDraw.Draw(canvas)
    label = ImageFont.load_default(size=24)
    detail = ImageFont.load_default(size=18)
    for i, (key, title, metric) in enumerate(rows):
        left = i * (width + gap)
        draw.text((left + 12, 9), title, fill="#152434", font=label)
        subtitle = f"{scene} · frame {FRAME + 1}"
        if metric is not None:
            subtitle += f" · {metric['frame_psnr']:.2f} dB · {metric['tokens']:,} tokens"
        draw.text((left + 12, 46), subtitle, fill="#495e70", font=detail)
        with Image.open(output / f"{scene}-{key}.png") as image:
            canvas.paste(image.crop(box) if crop else image, (left, header))
    suffix = "pixel-crops" if crop else "1080p"
    canvas.save(output / f"{scene}-comparison-{suffix}.png")


def _render(output: Path) -> None:
    fast = json.loads((output / "fast-metrics.json").read_text())
    official = json.loads((output / "official-metrics.json").read_text())
    for scene in SCENES:
        rows = [("original", "Original", None), ("official", "Official Pretrained AdapTok", official["scenes"][scene])]
        rows.extend((f"v2-{row['tokens']}", f"Fast-HD v2 · Tier {row['tier']}", row) for row in fast[scene]["v2"])
        for crop in (False, True):
            _comparison(scene, rows, output, crop=crop)
        fast[scene]["official"] = official["scenes"][scene]
    report = dict(
        dataset="DAVIS2017 Validation, frozen first 16 frames, native 1080p",
        precision="FP32", psnr="RGB [0,1], clamped reconstruction", lpips="AlexNet v0.1 at native 1080p",
        comparison_frame=FRAME, crop_boxes=SCENES, official_checkpoint=official["checkpoint"], scenes=fast,
    )
    (output / "reconstruction-metrics.json").write_text(json.dumps(report, indent=2) + "\n")


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fast", "official", "render"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/fast_hd_adaptok_v2.yaml")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / ".build/fast-hd-v2/short-fit/pyr-adaptok.pt")
    parser.add_argument("--v1-checkpoint", type=Path)
    parser.add_argument("--official-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / ".build/fast-hd-v2/reconstruction")
    args = parser.parse_args()
    if args.mode == "render":
        _render(args.output)
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required to score all 16 native frames")
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = MetricSuite("cuda", names=("psnr", "lpips"))
    if metrics.errors:
        raise RuntimeError(f"native LPIPS unavailable: {metrics.errors}")
    report = _fast(args, metrics) if args.mode == "fast" else _official(args, metrics)
    (args.output / f"{args.mode}-metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
