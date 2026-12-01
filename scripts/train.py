"""Train SF-AdapTok v5.2 on the full 10,209-frame unresized HD/4K Train pool (Validation/Test untouched)."""

import argparse
import math
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from common.artifacts import write_json
from common.inputs import inputs
from common.paths import ROOT
from sf_adaptok import SFAdapTok, SFAdapTokConfig
from sf_adaptok.adversarial import LeCamEMA, PatchVideoDiscriminator
from sf_adaptok.losses import SFProgressiveLoss, calibrate_sf_scorer_step, sf_train_step


def _all_contiguous_runs(frame_hashes: list[dict], min_len: int = 8) -> list[tuple[int, int]]:
    """Extract every contiguous shot-free run (>= min_len frames) without truncating long clips."""
    stems = [int(Path(item["file"]).stem) for item in frame_hashes]
    runs: list[tuple[int, int]] = []
    start = 0
    for idx in range(1, len(stems) + 1):
        if idx == len(stems) or stems[idx] != stems[idx - 1] + 1:
            length = idx - start
            if length >= min_len:
                runs.append((start, length))
            start = idx
    return runs


def _load_full_train_pool() -> tuple[list[Tensor], list[Tensor], list[dict], dict[str, int]]:
    """Load all 120 unresized HD/1080p/2K/4K Train videos (~10,209 frames); supersample >1080p cleanly."""
    reader, _ = inputs()
    catalog = reader.catalog("train")
    tasks: list[tuple[str, list[int], int, int]] = []
    for vid, meta in sorted(catalog.items()):
        if meta["resized"]:
            continue
        w, h = meta["resolution"]
        if w < 1280 or h < 720 or len(meta["frame_hashes"]) < 8:
            continue
        for r_start, r_len in _all_contiguous_runs(meta["frame_hashes"], min_len=8):
            tasks.append((vid, meta["resolution"], r_start, r_len))

    def _read_run(item: tuple[str, list[int], int, int]) -> tuple[str, list[int], int, Tensor]:
        vid, res, r_start, r_len = item
        frames = [reader.read("train", vid, r_start + i) for i in range(r_len)]
        return vid, res, r_start, torch.stack(frames)

    all_clips: list[Tensor] = []
    clips_1080p: list[Tensor] = []
    manifest: list[dict] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for vid, res, r_start, tensor in pool.map(_read_run, tasks):
            w, h = res
            if w > 1920 and h > 1080:
                chunks = []
                for sub in tensor.split(16, dim=0):
                    ds = F.interpolate(
                        sub.cuda().float(),
                        size=(1080, 1920),
                        mode="bilinear",
                        align_corners=False,
                        antialias=True,
                    )
                    chunks.append(ds.clamp(0, 255).round().byte().cpu())
                tensor = torch.cat(chunks, dim=0)
                eff_res = [1920, 1080]
            else:
                eff_res = [w, h]
            all_clips.append(tensor)
            if eff_res == [1920, 1080]:
                clips_1080p.append(tensor)
            manifest.append(
                dict(
                    content_id=vid,
                    source_resolution=res,
                    effective_resolution=eff_res,
                    start=r_start,
                    frames=int(tensor.size(0)),
                )
            )

    counts = dict(reader.counts)
    if counts.get("validation", 0) != 0 or counts.get("test", 0) != 0:
        raise RuntimeError(f"Split seal violated during training load: {counts}")
    torch.cuda.empty_cache()
    return all_clips, clips_1080p, manifest, counts


def _sample_crop_batch(
    pool: list[Tensor], batch_size: int, frames: int, crop_h: int, crop_w: int, rng: random.Random,
) -> Tensor:
    eligible = [v for v in pool if v.size(0) >= frames and v.size(-2) >= crop_h and v.size(-1) >= crop_w]
    batch = []
    for _ in range(batch_size):
        vid = rng.choice(eligible)
        t_off = rng.randrange(vid.size(0) - frames + 1)
        h, w = vid.size(-2), vid.size(-1)
        y0 = rng.randrange(h - crop_h + 1)
        x0 = rng.randrange(w - crop_w + 1)
        sub = vid[t_off : t_off + frames, :, y0 : y0 + crop_h, x0 : x0 + crop_w]
        if rng.random() < 0.5:
            sub = sub.flip(-1)
        batch.append(sub.permute(1, 0, 2, 3))
    return torch.stack(batch, dim=0).cuda(non_blocking=True).to(torch.float32).div_(255.0)


def _sample_native_1080p(pool_1080p: list[Tensor], frames: int, rng: random.Random) -> Tensor:
    eligible = [v for v in pool_1080p if v.size(0) >= frames]
    vid = rng.choice(eligible)
    t_off = rng.randrange(vid.size(0) - frames + 1)
    sub = vid[t_off : t_off + frames]
    if rng.random() < 0.5:
        sub = sub.flip(-1)
    return sub.permute(1, 0, 2, 3).unsqueeze(0).cuda(non_blocking=True).to(torch.float32).div_(255.0)


def _set_group_lrs(optimizer: torch.optim.Optimizer, base_lrs: tuple[float, float], mult: float) -> None:
    for group, b_lr in zip(optimizer.param_groups, base_lrs, strict=True):
        group["lr"] = b_lr * mult


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/sf_adaptok_1080p.yaml")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--init-foundation-from", type=Path, default=None)
    parser.add_argument("--freeze-foundation-steps", type=int, default=400)
    parser.add_argument("--output", type=Path, default=ROOT / ".build/sf-adaptok/train")
    parser.add_argument("--stage1-steps", type=int, default=2400)
    parser.add_argument("--stage2-steps", type=int, default=800)
    parser.add_argument("--scorer-steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--lr-new", type=float, default=9.0e-4)
    parser.add_argument("--lr-foundation", type=float, default=1.0e-4)
    parser.add_argument("--lpips-weight", type=float, default=0.85)
    parser.add_argument("--gan-start-step", type=int, default=800)
    parser.add_argument("--gan-weight", type=float, default=0.06)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    import lpips

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    config = SFAdapTokConfig.from_yaml(args.config)
    model = SFAdapTok(config, load_pretrained=args.resume is None and args.init_foundation_from is None).cuda()
    if args.resume is not None:
        model.load_state_dict(torch.load(args.resume, map_location="cpu", weights_only=True), strict=True)
        model.foundation.configure_trainable_foundation()
        print(f"Resumed SF-AdapTok v5.2 weights from {args.resume}", flush=True)
    elif args.init_foundation_from is not None:
        prev_sd = torch.load(args.init_foundation_from, map_location="cpu", weights_only=True)
        found_sd = {k[len("foundation.") :]: v for k, v in prev_sd.items() if k.startswith("foundation.")}
        model.foundation.load_state_dict(found_sd, strict=True)
        model.foundation.configure_trainable_foundation()
        print(f"Initialized trained Foundation weights from {args.init_foundation_from}", flush=True)

    t_load = perf_counter()
    all_clips, clips_1080p, manifest, pixel_reads = _load_full_train_pool()
    total_frames = sum(c.size(0) for c in all_clips)
    frames_1080p = sum(c.size(0) for c in clips_1080p)
    print(
        f"Loaded {len(all_clips)} contiguous HD runs ({total_frames} frames total; "
        f"{len(clips_1080p)} runs / {frames_1080p} frames at 1920x1080) in {perf_counter() - t_load:.1f}s. "
        f"reads={pixel_reads}",
        flush=True,
    )

    criterion_s1 = SFProgressiveLoss(
        lpips_weight=args.lpips_weight,
        lpips_net="both",
        lpips_max_side=512,
    ).cuda()
    criterion_s2 = SFProgressiveLoss(
        lpips_weight=args.lpips_weight * 1.10,
        lpips_net="both",
        lpips_max_side=1920,
        lpips_crop_size=640,
    ).cuda()

    disc = PatchVideoDiscriminator(base_ch=48, multiscale=True).cuda()
    lecam = LeCamEMA(decay=0.99).cuda()

    found_ids = {id(p) for p in model.foundation.parameters()}
    found_params = [p for p in model.foundation.parameters() if p.requires_grad]
    new_params = [p for p in model.parameters() if p.requires_grad and id(p) not in found_ids]
    base_lrs = (args.lr_new, args.lr_foundation)
    optimizer = torch.optim.AdamW(
        [
            {"params": new_params, "lr": args.lr_new, "weight_decay": 0.01},
            {"params": found_params, "lr": args.lr_foundation, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )
    d_optimizer = torch.optim.AdamW(disc.parameters(), lr=2.5e-4, betas=(0.5, 0.9), fused=True)

    print(
        f"Trainable params: new_modules={sum(p.numel() for p in new_params)/1e6:.2f}M, "
        f"foundation_lora_top={sum(p.numel() for p in found_params)/1e6:.2f}M",
        flush=True,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    rng_data, rng_tier = random.Random(args.seed), random.Random(args.seed + 1)
    rows: list[dict] = []
    total_steps = args.stage1_steps + args.stage2_steps
    torch.cuda.synchronize()
    t_start = perf_counter()

    # Stage 1: 384x512 (3x4 = 12 windows) multi-window seam-removal + temporal & Stage-B training
    model.train()
    model.set_grad_checkpointing(False)
    for s in range(1, args.stage1_steps + 1):
        cosine = 0.5 * (1.0 + math.cos(math.pi * (s - 1) / max(1, total_steps)))
        mult = 0.12 + 0.88 * cosine
        _set_group_lrs(optimizer, base_lrs, mult)
        if s <= args.freeze_foundation_steps:
            optimizer.param_groups[1]["lr"] = 0.0

        frames = 8 if (s % 2 == 0) else 4
        bs = max(1, args.batch_size - 1) if frames == 8 else args.batch_size
        clip = _sample_crop_batch(all_clips, bs, frames, 384, 512, rng_data)
        gan_w = (
            args.gan_weight * min(1.0, (s - args.gan_start_step) / 400.0)
            if s > args.gan_start_step
            else 0.0
        )
        diag = s % args.log_every == 0 or s == 1
        res = sf_train_step(
            model,
            criterion_s1,
            optimizer,
            clip,
            step=s,
            rng=rng_tier,
            discriminator=disc if gan_w > 0 else None,
            d_optimizer=d_optimizer if gan_w > 0 else None,
            lecam=lecam if gan_w > 0 else None,
            gan_weight=gan_w,
            diagnostics=diag,
        )
        if diag:
            elapsed = perf_counter() - t_start
            row = dict(
                phase="stage1",
                step=s,
                loss=res.loss,
                d_loss=res.d_loss,
                grad_norm=res.grad_norm,
                mean_tokens=res.mean_tokens,
                min_unique_codes=list(res.min_unique_codes),
                elapsed_s=elapsed,
            )
            rows.append(row)
            print(
                f"[S1 {s:4d}/{args.stage1_steps}] g_loss={res.loss:.4f} d_loss={res.d_loss:.4f} "
                f"grad={res.grad_norm:.3f} codes={list(res.min_unique_codes)} ({elapsed:.0f}s)",
                flush=True,
            )

    torch.save(model.state_dict(), args.output / "sf-adaptok-after-s1.pt")

    # Stage 2: High-res 512x768 & Native Full-Frame 1080x1920 sharpening with 3D PatchGAN + LeCam
    for s2 in range(1, args.stage2_steps + 1):
        g_step = args.stage1_steps + s2
        cosine = 0.5 * (1.0 + math.cos(math.pi * (g_step - 1) / max(1, total_steps)))
        mult = 0.08 + 0.55 * cosine
        _set_group_lrs(optimizer, base_lrs, mult)

        if s2 % 2 == 0:
            model.set_grad_checkpointing(True)
            clip = _sample_native_1080p(clips_1080p, 4, rng_data)
        else:
            model.set_grad_checkpointing(True)
            clip = _sample_crop_batch(all_clips, 2, 8, 512, 768, rng_data)

        diag = s2 % args.log_every == 0 or s2 == args.stage2_steps
        res = sf_train_step(
            model,
            criterion_s2,
            optimizer,
            clip,
            step=g_step,
            rng=rng_tier,
            discriminator=disc,
            d_optimizer=d_optimizer,
            lecam=lecam,
            gan_weight=args.gan_weight,
            diagnostics=diag,
        )
        if diag:
            elapsed = perf_counter() - t_start
            row = dict(
                phase="stage2",
                step=g_step,
                loss=res.loss,
                d_loss=res.d_loss,
                grad_norm=res.grad_norm,
                mean_tokens=res.mean_tokens,
                min_unique_codes=list(res.min_unique_codes),
                elapsed_s=elapsed,
            )
            rows.append(row)
            print(
                f"[S2 {s2:4d}/{args.stage2_steps}] g_loss={res.loss:.4f} d_loss={res.d_loss:.4f} "
                f"grad={res.grad_norm:.3f} codes={list(res.min_unique_codes)} ({elapsed:.0f}s)",
                flush=True,
            )

    # Stage 3: Calibrate perceptual-distortion TileMarginScorer on native 1080p clips
    model.eval()
    model.set_grad_checkpointing(False)
    model.requires_grad_(False)
    model.scorer.requires_grad_(True)
    model.scorer.train()
    spatial_lpips = lpips.LPIPS(net="alex", spatial=True, verbose=False).cuda().eval().requires_grad_(False)
    scorer_opt = torch.optim.AdamW(model.scorer.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scorer_losses: list[float] = []
    for sc in range(1, args.scorer_steps + 1):
        clip = _sample_native_1080p(clips_1080p, 8, rng_data)
        sl = calibrate_sf_scorer_step(model, scorer_opt, clip, spatial_lpips=spatial_lpips)
        scorer_losses.append(sl)
        if sc % 40 == 0 or sc == args.scorer_steps:
            print(f"[Scorer {sc:3d}/{args.scorer_steps}] loss={sl:.5f}", flush=True)

    model.eval()
    ckpt_out = args.output / "sf-adaptok.pt"
    torch.save(model.state_dict(), ckpt_out)
    summary = dict(
        config=asdict(config),
        arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        total_train_runs=len(all_clips),
        total_train_frames=total_frames,
        native_1080p_runs=len(clips_1080p),
        native_1080p_frames=frames_1080p,
        pixel_reads=pixel_reads,
        train_runs=manifest,
        stage1_steps=args.stage1_steps,
        stage2_steps=args.stage2_steps,
        scorer_steps=args.scorer_steps,
        final_scorer_loss=scorer_losses[-1] if scorer_losses else None,
        total_elapsed_s=perf_counter() - t_start,
        history=rows,
    )
    write_json(args.output / "training.json", summary)
    print(f"Saved SF-AdapTok v5.2 checkpoint to {ckpt_out} in {summary['total_elapsed_s']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
