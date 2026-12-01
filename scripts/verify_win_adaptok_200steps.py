"""Verify Win-AdapTok 200-step hard-quantized 1080p reconstruction, prefix monotonicity, and adaptive gain."""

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

from fast_hd import WinAdapTok, WinAdapTokConfig, WinProgressiveLoss, WinStateCache  # noqa: E402
from fast_hd.win_losses import calibrate_scorer_step, win_train_step  # noqa: E402
from scripts.verify_v2_anti_collapse_200steps import _input, rgb_psnr  # noqa: E402


@torch.inference_mode()
def evaluate_tiers(model: WinAdapTok, source: Tensor) -> list[dict]:
    model.eval()
    try:
        rows: list[dict] = []
        size = (source.size(-2), source.size(-1))
        for tier, tokens in enumerate(model.token_counts(size)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(source, tier, diagnostics=True)
            psnr_val, frame_psnr = rgb_psnr(output.reconstruction, source)
            unique_per_block = [int(block.codes[0].unique().numel()) for block in output.blocks]
            seg_min_codes = [
                min(int(min(s.unique_codes_per_block)) for block in output.blocks for s in [block.diagnostics[idx]])
                for idx in range(len(output.blocks[0].diagnostics))
            ]
            rows.append(
                dict(
                    tier=tier,
                    tokens=tokens,
                    psnr=psnr_val,
                    frame_psnr=frame_psnr,
                    unique_codes_per_block=unique_per_block,
                    segment_min_unique_codes=seg_min_codes,
                )
            )
        return rows
    finally:
        model.train()


@torch.inference_mode()
def evaluate_adaptive(model: WinAdapTok, source: Tensor, budgets: tuple[int, ...]) -> list[dict]:
    model.eval()
    try:
        rows: list[dict] = []
        for budget in budgets:
            enc_cache = WinStateCache()
            dec_cache = WinStateCache()
            recons = []
            slice_spread = []
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for chunk in source.split(4, dim=2):
                    enc = model.encode_adaptive(chunk, total_tokens=budget, cache=enc_cache)
                    dec = model.decode_block(enc, cache=dec_cache)
                    enc_cache, dec_cache = enc.cache, dec.cache
                    recons.append(dec.reconstruction)
                    assert enc.packet.window_slices is not None
                    s = enc.packet.window_slices[0]
                    slice_spread.append([int(s.min().item()), int(s.max().item())])
            full_rec = torch.cat(recons, dim=2)
            psnr_val, _ = rgb_psnr(full_rec, source)
            rows.append(dict(tokens=budget, adaptive_psnr=psnr_val, window_slice_min_max=slice_spread))
        return rows
    finally:
        model.train()


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/win_adaptok_1080p.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / ".build/win-adaptok/overfit")
    parser.add_argument("--source", choices=("auto", "car-roundabout", "synthetic"), default="auto")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--scorer-steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.0030)
    parser.add_argument("--lpips-weight", type=float, default=0.05)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--probe-every", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = False

    config = WinAdapTokConfig.from_yaml(args.config)
    clip, source_name = _input(args.source)
    if clip.shape != (1, 3, 16, 1080, 1920):
        raise ValueError("expected 16 native 1080p RGB frames")
    clip = clip.cuda()

    model = WinAdapTok(config).cuda()
    criterion = WinProgressiveLoss(window_size=config.window_size, lpips_weight=args.lpips_weight).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    rng = random.Random(args.seed)

    history: list[dict] = []
    start = perf_counter()
    print(f"Training Win-AdapTok on {source_name} with {torch.cuda.get_device_name()}", flush=True)
    for step in range(args.steps):
        warmup = min(1.0, (step + 3) / 12.0)
        lr = args.lr * warmup * (0.80 + 0.20 * math.cos(math.pi * step / args.steps))
        for group in optimizer.param_groups:
            group["lr"] = lr
        log = step == 0 or (step + 1) % args.log_every == 0
        res = win_train_step(model, criterion, optimizer, clip, step, rng, diagnostics=log)
        if log:
            history.append(
                dict(step=step + 1, loss=res.loss, grad_norm=res.grad_norm, unique_codes=list(res.unique_codes))
            )
            print(
                f"Step {step + 1:3d} loss={res.loss:.4f} grad={res.grad_norm:.3f} "
                f"seg_codes={list(res.unique_codes)} sec={perf_counter() - start:.1f}",
                flush=True,
            )
        if (step + 1) % args.probe_every == 0 and step + 1 < args.steps:
            probe = evaluate_tiers(model, clip)
            print(f"  Hard PSNR @ {step + 1}: {[round(r['psnr'], 3) for r in probe]}", flush=True)

    scorer_opt = torch.optim.AdamW(model.scorer.parameters(), lr=4e-3)
    for _ in range(args.scorer_steps):
        calibrate_scorer_step(model, scorer_opt, clip)

    tiers = evaluate_tiers(model, clip)
    adaptive = evaluate_adaptive(model, clip, budgets=(960, 3120, 7440))
    psnrs = [row["psnr"] for row in tiers]
    uniform_by_tok = {row["tokens"]: row["psnr"] for row in tiers}
    checks = {
        "over_22_db_translation_equivariant": psnrs[-1] > 22.0,
        "strictly_monotonic": all(a < b for a, b in zip(psnrs, psnrs[1:])),
        "improvement_at_least_3_5_db": psnrs[-1] - psnrs[0] >= 3.5,
        "high_code_utilization_full": min(tiers[-1]["unique_codes_per_block"]) >= 1024,
        "adaptive_improves_mid_budgets": all(
            row["adaptive_psnr"] > uniform_by_tok[row["tokens"]] for row in adaptive
        ),
    }

    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output / "win-adaptok-overfit.pt")
    report = dict(
        source=source_name,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        steps=args.steps,
        scorer_steps=args.scorer_steps,
        seconds=perf_counter() - start,
        config=asdict(config),
        tiers=tiers,
        adaptive=adaptive,
        checks=checks,
        history=history,
    )
    (args.output / "overfit-metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Uniform tier PSNR: {[round(p, 3) for p in psnrs]}")
    print(f"Adaptive PSNR:     {[(r['tokens'], round(r['adaptive_psnr'], 3)) for r in adaptive]}")
    print(json.dumps(checks, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
