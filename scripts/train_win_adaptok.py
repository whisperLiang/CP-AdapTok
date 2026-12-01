"""Train Win-AdapTok with either the 3-stage HD curriculum or the frozen 768-step Train-fit schedule."""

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
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.inputs import inputs  # noqa: E402
from fast_hd import (  # noqa: E402
    LeCamEMA,
    PatchVideoDiscriminator,
    WinAdapTok,
    WinAdapTokConfig,
    WinProgressiveLoss,
    win_gan_train_step,
)
from fast_hd.win_losses import calibrate_scorer_step, win_train_step  # noqa: E402


def _load_fit_pool() -> tuple[list[Tensor], list[Tensor], list[dict]]:
    """Exact 8-clip Train-fit pool used by Fast-HD v1 and Pyr-AdapTok v2."""
    reader, plans = inputs()
    full, half, manifest = [], [], []
    for clip in plans["fit"]:
        frames = [reader.read(clip.split, clip.video, clip.start + i) for i in range(clip.length)]
        video = torch.stack(frames).cuda()
        downsized = F.interpolate(
            video.float(), size=(576, 960), mode="bilinear", align_corners=False, antialias=True,
        )
        full.append(video)
        half.append(downsized.round().byte())
        manifest.append(dict(content_id=clip.video, start=clip.start, frames=clip.length))
    return full, half, manifest


def _load_hd_curriculum_pool(max_videos: int = 60, clip_frames: int = 16) -> tuple[list[Tensor], list[Tensor], list[dict]]:
    """Load audited native-1080p and sharp HD Train clips without touching Validation or sealed Test."""
    reader, _ = inputs()
    catalog = reader.catalog("train")
    native_1080p: list[str] = []
    other_hd: list[str] = []
    for vid, meta in sorted(catalog.items()):
        if meta["resized"] or len(meta["frame_hashes"]) < clip_frames:
            continue
        w, h = meta["resolution"]
        if (w, h) == (1920, 1080):
            native_1080p.append(vid)
        elif h >= 720 and w >= 1280:
            other_hd.append(vid)
    selected = native_1080p + other_hd[: max(0, max_videos - len(native_1080p))]
    all_clips: list[Tensor] = []
    native_clips: list[Tensor] = []
    manifest: list[dict] = []
    for vid in selected:
        meta = catalog[vid]
        total = len(meta["frame_hashes"])
        start = max(0, (total - clip_frames) // 2)
        frames = [reader.read("train", vid, start + i) for i in range(clip_frames)]
        # Keep on CPU pinned/uint8 if large, or move compactly; 60x16 frames is ~4.5 GB uint8
        tensor = torch.stack(frames)
        all_clips.append(tensor)
        if tuple(meta["resolution"]) == (1920, 1080):
            native_clips.append(tensor)
        manifest.append(dict(content_id=vid, resolution=meta["resolution"], start=start, frames=clip_frames))
    return all_clips, native_clips, manifest


def _sample_crop_batch(
    pool: list[Tensor], batch_size: int, frames: int, crop_h: int, crop_w: int, rng: random.Random,
) -> Tensor:
    batch = []
    for _ in range(batch_size):
        vid = rng.choice(pool)
        t_off = rng.randrange(vid.size(0) - frames + 1)
        h, w = vid.size(-2), vid.size(-1)
        y0 = rng.randrange(h - crop_h + 1)
        x0 = rng.randrange(w - crop_w + 1)
        sub = vid[t_off : t_off + frames, :, y0 : y0 + crop_h, x0 : x0 + crop_w]
        if rng.random() < 0.5:
            sub = sub.flip(-1)
        batch.append(sub.permute(1, 0, 2, 3))
    return torch.stack(batch, dim=0).cuda(non_blocking=True).to(torch.float32).div_(255.0)


def _sample_native_clip(pool: list[Tensor], frames: int, rng: random.Random) -> Tensor:
    vid = rng.choice(pool)
    t_off = rng.randrange(vid.size(0) - frames + 1)
    sub = vid[t_off : t_off + frames]
    if rng.random() < 0.5:
        sub = sub.flip(-1)
    return sub.permute(1, 0, 2, 3).unsqueeze(0).cuda(non_blocking=True).to(torch.float32).div_(255.0)


def _run_fair_768(args: argparse.Namespace, model: WinAdapTok, config: WinAdapTokConfig) -> dict:
    criterion = WinProgressiveLoss(
        window_size=config.window_size, lpips_weight=args.lpips_weight, lpips_warmup=80,
    ).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.1e-3, fused=True, weight_decay=0.01)
    full, half, manifest = _load_fit_pool()
    rng_data, rng_tier = random.Random(args.seed), random.Random(args.seed)
    rows: list[dict] = []
    full_steps = 0
    torch.cuda.synchronize()
    start = perf_counter()
    for step in range(args.steps):
        native = step % 4 == 3 or step >= args.steps * 0.7
        full_steps += int(native)
        warmup = min(1.0, (step + 4) / 24.0)
        cosine = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * step / args.steps))
        lr = 1.1e-3 * warmup * cosine
        for group in optimizer.param_groups:
            group["lr"] = lr
        pool = full if native else half
        vid = rng_data.choice(pool)
        count = 8 if step % 2 == 0 else 4
        offset = rng_data.randrange(vid.size(0) - count + 1)
        clip = vid[offset : offset + count].permute(1, 0, 2, 3)[None].to(torch.float32).div_(255.0)
        log = step == 0 or (step + 1) % args.log_every == 0
        res = win_train_step(model, criterion, optimizer, clip, step, rng_tier, diagnostics=log)
        if log:
            print(
                f"[fair-768] Step {step + 1:4d}/{args.steps} loss={res.loss:.4f} "
                f"grad={res.grad_norm:.3f} codes={list(res.unique_codes)} sec={perf_counter() - start:.1f}",
                flush=True,
            )
            rows.append(dict(step=step + 1, native_1080p=native, lr=lr, loss=res.loss, grad_norm=res.grad_norm))

    scorer_opt = torch.optim.AdamW(model.scorer.parameters(), lr=3e-3)
    for s_idx in range(args.scorer_steps):
        vid = full[s_idx % len(full)]
        clip = vid[:8].permute(1, 0, 2, 3)[None].to(torch.float32).div_(255.0)
        calibrate_scorer_step(model, scorer_opt, clip)

    return dict(
        mode="fair-768",
        steps=args.steps,
        full_resolution_steps=full_steps,
        scorer_steps=args.scorer_steps,
        seconds=perf_counter() - start,
        train_clips=manifest,
        history=rows,
    )


def _run_curriculum(args: argparse.Namespace, model: WinAdapTok, config: WinAdapTokConfig) -> dict:
    all_clips, native_clips, manifest = _load_hd_curriculum_pool(max_videos=args.max_videos)
    print(
        f"Loaded {len(all_clips)} audited HD train clips ({len(native_clips)} native 1080p).",
        flush=True,
    )
    stage1_steps = args.stage1_steps
    stage2_steps = args.stage2_steps
    total_steps = stage1_steps + stage2_steps

    step_offset = 1000 if args.resume is not None else 0
    criterion_s1 = WinProgressiveLoss(
        window_size=config.window_size,
        lpips_weight=args.lpips_weight,
        lpips_net=args.lpips_net,
        lpips_warmup=0 if args.resume is not None else 120,
        lpips_ramp=1 if args.resume is not None else 50,
        lpips_max_side=384,
        mse_weight=args.mse_weight,
    ).cuda()
    criterion_s2 = WinProgressiveLoss(
        window_size=config.window_size,
        lpips_weight=args.lpips_weight * 1.15,
        lpips_net=args.lpips_net,
        lpips_warmup=0,
        lpips_ramp=1,
        lpips_max_side=1920,
        lpips_crop_size=args.lpips_crop_size if args.lpips_crop_size > 0 else None,
        mse_weight=args.mse_weight,
    ).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True, weight_decay=0.01)
    disc: PatchVideoDiscriminator | None = None
    opt_d: torch.optim.Optimizer | None = None
    lecam: LeCamEMA | None = None
    if args.gan_weight > 0:
        disc = PatchVideoDiscriminator(base_ch=48, multiscale=True).cuda()
        opt_d = torch.optim.AdamW(
            disc.parameters(), lr=args.d_lr, betas=(0.5, 0.9), fused=True, weight_decay=0.01,
        )
        lecam = LeCamEMA(decay=0.99).cuda()

    rng_data, rng_tier = random.Random(args.seed), random.Random(args.seed + 1)
    rows: list[dict] = []
    torch.cuda.synchronize()
    start = perf_counter()

    # Stage 1: Multi-scene native-pixel 384x384 crops (batch=args.batch_size, 8 frames = 2 chunks)
    for step in range(stage1_steps):
        warmup = min(1.0, (step + 4) / 40.0)
        cosine = 0.35 + 0.65 * 0.5 * (1.0 + math.cos(math.pi * step / total_steps))
        lr = args.lr * warmup * cosine
        for group in optimizer.param_groups:
            group["lr"] = lr
        clip = _sample_crop_batch(all_clips, args.batch_size, 8, 384, 384, rng_data)
        log = step == 0 or (step + 1) % args.log_every == 0
        if disc is not None and opt_d is not None and lecam is not None:
            res = win_gan_train_step(
                model,
                criterion_s1,
                optimizer,
                disc,
                opt_d,
                lecam,
                clip,
                step + step_offset,
                rng_tier,
                gan_start_step=args.gan_start_step,
                gan_ramp_steps=args.gan_ramp_steps,
                gan_weight=args.gan_weight,
                lecam_weight=args.lecam_weight,
                diagnostics=log,
            )
        else:
            res = win_train_step(
                model, criterion_s1, optimizer, clip, step + step_offset, rng_tier, diagnostics=log,
            )
        if log:
            gan_str = f" g_gan={res.g_gan_loss:.3f} d_gan={res.d_gan_loss:.3f}" if args.gan_weight > 0 else ""
            print(
                f"[Stage 1 384px B={args.batch_size}] Step {step + 1:4d}/{stage1_steps} "
                f"loss={res.loss:.4f} grad={res.grad_norm:.3f}{gan_str} codes={list(res.unique_codes)} "
                f"sec={perf_counter() - start:.1f}",
                flush=True,
            )
            rows.append(
                dict(
                    stage=1,
                    step=step + 1,
                    lr=lr,
                    loss=res.loss,
                    grad_norm=res.grad_norm,
                    g_gan=res.g_gan_loss,
                    d_gan=res.d_gan_loss,
                )
            )

    # Stage 2: Native full-frame 1080p multi-chunk fine-tuning
    for s2 in range(stage2_steps):
        step = stage1_steps + s2 + step_offset
        progress = s2 / max(1, stage2_steps)
        lr = (args.lr * 0.40) * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        if opt_d is not None:
            d_lr_now = (args.d_lr * 0.50) * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * progress)))
            for group in opt_d.param_groups:
                group["lr"] = d_lr_now
        frames = 8 if s2 % 2 == 0 else 4
        clip = _sample_native_clip(native_clips, frames, rng_data)
        log = s2 == 0 or (s2 + 1) % max(1, args.log_every // 2) == 0
        if disc is not None and opt_d is not None and lecam is not None:
            res = win_gan_train_step(
                model,
                criterion_s2,
                optimizer,
                disc,
                opt_d,
                lecam,
                clip,
                step,
                rng_tier,
                gan_start_step=args.gan_start_step,
                gan_ramp_steps=args.gan_ramp_steps,
                gan_weight=args.gan_weight,
                lecam_weight=args.lecam_weight,
                diagnostics=log,
            )
        else:
            res = win_train_step(model, criterion_s2, optimizer, clip, step, rng_tier, diagnostics=log)
        if log:
            gan_str = f" g_gan={res.g_gan_loss:.3f} d_gan={res.d_gan_loss:.3f}" if args.gan_weight > 0 else ""
            print(
                f"[Stage 2 1080p] Step {s2 + 1:4d}/{stage2_steps} "
                f"loss={res.loss:.4f} grad={res.grad_norm:.3f}{gan_str} codes={list(res.unique_codes)} "
                f"sec={perf_counter() - start:.1f}",
                flush=True,
            )
            rows.append(
                dict(
                    stage=2,
                    step=step + 1,
                    lr=lr,
                    loss=res.loss,
                    grad_norm=res.grad_norm,
                    g_gan=res.g_gan_loss,
                    d_gan=res.d_gan_loss,
                )
            )

    # Stage 3: Freeze backbone and calibrate WindowMarginScorer on native 1080p train clips
    scorer_opt = torch.optim.AdamW(model.scorer.parameters(), lr=3e-3)
    scorer_losses: list[float] = []
    for s3 in range(args.scorer_steps):
        clip = _sample_native_clip(native_clips, 8, rng_data)
        s_loss = calibrate_scorer_step(model, scorer_opt, clip)
        scorer_losses.append(s_loss)
    print(
        f"[Stage 3 Scorer] {args.scorer_steps} steps completed, final loss={scorer_losses[-1]:.4f}, "
        f"total sec={perf_counter() - start:.1f}",
        flush=True,
    )
    return dict(
        mode="curriculum",
        stage1_steps=stage1_steps,
        stage2_steps=stage2_steps,
        scorer_steps=args.scorer_steps,
        batch_size_stage1=args.batch_size,
        seconds=perf_counter() - start,
        num_train_videos=len(manifest),
        train_clips=manifest,
        scorer_final_loss=scorer_losses[-1] if scorer_losses else None,
        history=rows,
    )


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("curriculum", "fair-768"), default="curriculum")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/win_adaptok_1080p.yaml")
    parser.add_argument("--resume", type=Path, default=None, help="optional checkpoint to warm-start from")
    parser.add_argument("--output", type=Path, default=ROOT / ".build/win-adaptok/trained")
    parser.add_argument("--steps", type=int, default=768, help="steps for fair-768 mode")
    parser.add_argument("--stage1-steps", type=int, default=1800)
    parser.add_argument("--stage2-steps", type=int, default=500)
    parser.add_argument("--scorer-steps", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--max-videos", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--d-lr", type=float, default=4.0e-4)
    parser.add_argument("--lpips-weight", type=float, default=0.08)
    parser.add_argument("--lpips-net", choices=("alex", "vgg", "both"), default="alex")
    parser.add_argument("--lpips-crop-size", type=int, default=0)
    parser.add_argument("--mse-weight", type=float, default=8.0)
    parser.add_argument("--gan-weight", type=float, default=0.0)
    parser.add_argument("--gan-start-step", type=int, default=1500)
    parser.add_argument("--gan-ramp-steps", type=int, default=400)
    parser.add_argument("--lecam-weight", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    config = WinAdapTokConfig.from_yaml(args.config)
    model = WinAdapTok(config).cuda()
    if args.resume is not None:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        print(f"Resumed weights from {args.resume}", flush=True)

    info = (
        _run_curriculum(args, model, config)
        if args.mode == "curriculum"
        else _run_fair_768(args, model, config)
    )
    args.output.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.output / "win-adaptok.pt"
    torch.save(model.state_dict(), ckpt_path)
    report = dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        seed=args.seed,
        lpips_weight=args.lpips_weight,
        lpips_net=args.lpips_net,
        lpips_crop_size=args.lpips_crop_size,
        mse_weight=args.mse_weight,
        gan_weight=args.gan_weight,
        gan_start_step=args.gan_start_step,
        lecam_weight=args.lecam_weight,
        config=asdict(config),
        **info,
    )
    (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
