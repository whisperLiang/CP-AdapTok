"""Train Pyr-AdapTok on the frozen v1 DAVIS2017 Train-fit schedule."""

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.inputs import inputs  # noqa: E402
from fast_hd import (  # noqa: E402
    FastHDAdapTok,
    FastHDConfig,
    MatryoshkaSpectralLoss,
    PyrAdapTok,
    PyramidConfig,
    PyramidProgressiveLoss,
)
from fast_hd.training import StepResult, train_step  # noqa: E402
from scripts.verify_v2_anti_collapse_200steps import stage_summary  # noqa: E402


def _training_pool() -> tuple[list[Tensor], list[Tensor], list[dict]]:
    reader, plans = inputs()
    full, half, manifest = [], [], []
    for clip in plans["fit"]:
        frames = [reader.read(clip.split, clip.video, clip.start + i) for i in range(clip.length)]
        video = torch.stack(frames).cuda()
        downsized = F.interpolate(video.float(), size=(540, 960), mode="bilinear", align_corners=False, antialias=True)
        full.append(video)
        half.append(downsized.round().byte())
        manifest.append(dict(content_id=clip.video, start=clip.start, frames=clip.length))
    return full, half, manifest


def _sample(pool: list[Tensor], step: int, rng: random.Random, legacy_tiers: int) -> tuple[Tensor, tuple[int, ...]]:
    video = rng.choice(pool)
    count = 8 if step % 2 == 0 else 4
    offset = rng.randrange(video.size(0) - count + 1)
    sampled = tuple(rng.randrange(legacy_tiers) for _ in range(count // 4))
    clip = video[offset:offset + count].permute(1, 0, 2, 3)[None].to(torch.bfloat16).div_(255)
    return clip, sampled


def _legacy_step(
    model: FastHDAdapTok, loss: MatryoshkaSpectralLoss, optimizer: torch.optim.Optimizer,
    clip: Tensor, indices: tuple[int, ...],
) -> StepResult:
    tiers = tuple(model.config.tiers[i] for i in indices)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        distortion = loss(model(clip, tiers), clip)
    distortion.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    if not bool(distortion.isfinite()):
        raise ValueError("nonfinite v1 training loss")
    optimizer.step()
    return StepResult(float(distortion.detach()), float(grad), tiers, ())


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--v1", action="store_true", help="replay the archived v1 comparison on the same schedule")
    parser.add_argument("--steps", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=32)
    parser.add_argument("--lpips-weight", type=float, default=0.05)
    args = parser.parse_args()
    if min(args.steps, args.log_every) < 1:
        parser.error("steps and log interval must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for native-resolution training")
    if args.config is None:
        args.config = ROOT / "configs" / ("fast_hd_adaptok.yaml" if args.v1 else "fast_hd_adaptok_v2.yaml")
    if args.output is None:
        args.output = ROOT / ".build/fast-hd-v2" / ("v1-replay" if args.v1 else "short-fit")
    return args


def main() -> None:
    args = _arguments()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    model: FastHDAdapTok | PyrAdapTok
    config: FastHDConfig | PyramidConfig
    loss: MatryoshkaSpectralLoss | PyramidProgressiveLoss
    if args.v1:
        config = FastHDConfig.from_yaml(args.config)
        model = FastHDAdapTok(config).cuda()
        loss = MatryoshkaSpectralLoss(lpips_weight=args.lpips_weight).cuda()
        legacy_tiers = len(config.tiers)
    else:
        config = PyramidConfig.from_yaml(args.config)
        model = PyrAdapTok(config).cuda()
        loss = PyramidProgressiveLoss(lpips_weight=args.lpips_weight).cuda()
        # V1 consumed one draw out of its five tiers per block after drawing the clip offset.
        legacy_tiers = 5
    optimizer = torch.optim.AdamW(model.parameters(), lr=9e-4, fused=True, weight_decay=0.01)
    full, half, manifest = _training_pool()
    sampling, tiers = random.Random(args.seed), random.Random(args.seed)
    rows = []
    full_steps = 0
    torch.cuda.synchronize()
    start = perf_counter()
    for step in range(args.steps):
        native = step % 4 == 3 or step >= args.steps * 0.7
        full_steps += int(native)
        lr = 9e-4 if step < args.steps * 0.65 else 3.5e-4
        for group in optimizer.param_groups:
            group["lr"] = lr
        log = step == 0 or (step + 1) % args.log_every == 0
        clip, sampled = _sample(full if native else half, step, sampling, legacy_tiers)
        if isinstance(model, PyrAdapTok) and isinstance(loss, PyramidProgressiveLoss):
            metrics = train_step(model, loss, optimizer, clip, step, tiers, diagnostics=log)
        else:
            assert isinstance(model, FastHDAdapTok) and isinstance(loss, MatryoshkaSpectralLoss)
            metrics = _legacy_step(model, loss, optimizer, clip, sampled)
        row = dict(step=step + 1, native_1080p=native, lr=lr, loss=metrics.loss,
                   grad_norm=metrics.grad_norm, intermediate_tiers=metrics.intermediate_tiers)
        if metrics.diagnostics:
            row["passes"] = stage_summary(metrics.diagnostics, include_details=False)
        if log:
            print(f"Step {step + 1} loss={metrics.loss:.4f} grad={metrics.grad_norm:.3f} "
                  f"seconds={perf_counter() - start:.1f}", flush=True)
        rows.append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = "fast-hd-short-fit.pt" if args.v1 else "pyr-adaptok.pt"
    torch.save(model.state_dict(), args.output / checkpoint)
    report = dict(
        steps=args.steps, full_resolution_steps=full_steps,
        training_split="train/fit", train_clips=manifest, seconds=perf_counter() - start,
        seed=args.seed, lpips_weight=args.lpips_weight, gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__), config=asdict(config), history=rows,
    )
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
