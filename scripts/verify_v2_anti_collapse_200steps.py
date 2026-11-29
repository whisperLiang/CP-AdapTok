"""Train on one native 1080p clip and fail if hard BSQ prefixes miss the quality gates."""

import argparse
import json
import math
import random
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.inputs import inputs  # noqa: E402
from fast_hd import PyrAdapTok, PyramidConfig, PyramidProgressiveLoss  # noqa: E402
from fast_hd.training import train_step  # noqa: E402


def synthetic_clip(height: int, width: int, frames: int = 16) -> Tensor:
    """A deterministic moving field with fine structure on top of broad RGB gradients."""
    t = torch.arange(frames)[:, None, None]
    y = torch.arange(height)[None, :, None]
    x = torch.arange(width)[None, None, :]
    u, v = x / width, y / height
    phase = t * (2 * torch.pi / frames)
    fine = 0.045 * (x * 0.83 + y * 0.61 - phase).sin() * (y * 0.43 + phase).cos()
    red = 0.48 + 0.24 * (8 * u + 3 * v - phase / 2).sin() + fine
    green = 0.51 + 0.22 * (5 * v - 2 * u + phase / 4).cos() + fine
    blue = 0.42 + 0.21 * (6 * u - 7 * v + phase / 3).sin() - fine
    return torch.stack((red, green, blue), dim=0).unsqueeze(0)


def validation_clip(scene: str) -> Tensor:
    reader, plans = inputs()
    clip = next(clip for clip in plans["validation"] if clip.video == f"DAVIS2017:{scene}")
    frames = [reader.read(clip.split, clip.video, clip.start + i) for i in range(16)]
    return torch.stack(frames, dim=1)[None].float().div_(255)


def _input(source: str) -> tuple[Tensor, str]:
    if source != "synthetic":
        try:
            return validation_clip("car-roundabout"), "DAVIS2017:car-roundabout"
        except FileNotFoundError:
            if source != "auto":
                raise
    return synthetic_clip(1080, 1920), "deterministic 1080p synthetic"


def rgb_psnr(reconstruction: Tensor, source: Tensor) -> tuple[float, list[float]]:
    mse = (reconstruction.float().clamp(0, 1) - source.float()).square().mean(dim=(0, 1, 3, 4))
    return float(-10 * mse.mean().log10()), (-10 * mse.log10()).tolist()


def stage_summary(blocks: tuple, *, include_details: bool = True) -> list[dict]:
    rows = []
    for stage in zip(*blocks, strict=True):
        row = {
            "unique_codes_per_block": [min(s.unique_codes_per_block) for s in stage],
            "pre_quant_std": [s.pre_quant_std for s in stage],
            "codebook_perplexity": [min(s.codebook_perplexity) for s in stage],
        }
        if stage[0].bit_flip_rate:
            hard = [prob for s in stage for sample in s.bit_flip_rate for prob in sample]
            soft = [prob for s in stage for sample in s.soft_marginals for prob in sample]
            row["bit_flip_rate"] = [min(hard), max(hard)]
            row["soft_bit_marginal_range"] = [min(soft), max(soft)]
        if include_details:
            row["blocks"] = [asdict(s) for s in stage]
        rows.append(row)
    return rows


@torch.inference_mode()
def _evaluate(model: PyrAdapTok, source: Tensor) -> list[dict]:
    model.eval()
    try:
        rows = []
        size = (source.size(-2), source.size(-1))
        for tier, tokens in enumerate(model.token_counts(size)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(source, tier, diagnostics=True)
            psnr, frames = rgb_psnr(output.reconstruction, source)
            stages = stage_summary(tuple(block.diagnostics for block in output.blocks))
            counts = [block.codes[0].unique().numel() for block in output.blocks]
            rows.append(dict(
                tier=tier, tokens=tokens, psnr=psnr, frame_psnr=frames,
                unique_codes_per_block=counts, passes=stages,
            ))
        return rows
    finally:
        model.train()


def _check(rows: list[dict]) -> dict[str, bool]:
    psnr = [row["psnr"] for row in rows]
    stages = [stage for row in rows for stage in row["passes"]]
    fine = [stage for row in rows for stage in row["passes"][2:]]
    return {
        "over_26_db": psnr[-1] > 26.0,
        "strictly_monotonic": all(p < q for p, q in zip(psnr, psnr[1:])),
        "improvement_at_least_4_db": psnr[-1] - psnr[0] >= 4.0,
        "at_least_256_codes_in_every_fine_pass": all(min(s["unique_codes_per_block"]) >= 256 for s in fine),
        "balanced_soft_and_hard_bits": all(
            0.2 <= s[field][0] <= s[field][1] <= 0.8
            for s in stages for field in ("bit_flip_rate", "soft_bit_marginal_range")
        ),
    }


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/fast_hd_adaptok_v2.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / ".build/fast-hd-v2/overfit")
    parser.add_argument("--source", choices=("auto", "car-roundabout", "synthetic"), default="auto")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.0032)
    parser.add_argument("--lpips-weight", type=float, default=0.05)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--probe-every", type=int, default=50)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("the native 1080p verification requires CUDA")
    if min(args.steps, args.log_every, args.probe_every, args.lr) <= 0:
        parser.error("steps, learning rate, and logging intervals must be positive")
    return args


def main() -> None:
    args = _arguments()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = False
    config = PyramidConfig.from_yaml(args.config)
    if (config.profile, config.quantizer, config.quantizer_dim) != ("fast_f32", "bsq", 14):
        raise ValueError("the overfit gate requires fast_f32 and 14-bit BSQ")
    clip, source = _input(args.source)
    if clip.shape != (1, 3, 16, 1080, 1920):
        raise ValueError("the overfit gate requires 16 native 1080p RGB frames")
    clip = clip.cuda()
    model = PyrAdapTok(config).cuda()
    loss = PyramidProgressiveLoss(lpips_weight=args.lpips_weight).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    rng = random.Random(args.seed)
    history = []
    start = perf_counter()
    print(f"Training on {source} with {torch.cuda.get_device_name()}", flush=True)
    for step in range(args.steps):
        warmup = min(1.0, (step + 3) / 12)
        lr = args.lr * warmup * (0.85 + 0.15 * math.cos(math.pi * step / args.steps))
        for group in optimizer.param_groups:
            group["lr"] = lr
        log = step == 0 or (step + 1) % args.log_every == 0
        result = train_step(model, loss, optimizer, clip, step, rng, diagnostics=log)
        if log:
            stages = stage_summary(result.diagnostics, include_details=False)
            history.append(dict(step=step + 1, loss=result.loss, grad_norm=result.grad_norm, passes=stages))
            print(f"Step {step + 1} loss={result.loss:.4f} grad={result.grad_norm:.3f} "
                  f"used={[min(s['unique_codes_per_block']) for s in stages]} "
                  f"seconds={perf_counter() - start:.1f}", flush=True)
        if (step + 1) % args.probe_every == 0 and step + 1 < args.steps:
            probe = _evaluate(model, clip)
            print(f"Hard PSNR at {step + 1} {[round(row['psnr'], 3) for row in probe]}", flush=True)
    rows = _evaluate(model, clip)
    checks = _check(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output / "pyr-adaptok.pt")
    report = dict(
        source=source, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
        steps=args.steps, seed=args.seed, lr=args.lr, lpips_weight=args.lpips_weight,
        quantizer=asdict(config), seconds=perf_counter() - start, checks=checks, tiers=rows, history=history,
    )
    (args.output / "overfit-metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Hard tier PSNR {[round(row['psnr'], 3) for row in rows]}")
    print(json.dumps(checks, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
