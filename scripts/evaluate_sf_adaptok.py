"""Evaluate SF-AdapTok v5 across uniform tiers, post-hoc zero-drift truncation, adaptive budgets, and 174f cohort."""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

import torch
from PIL import Image
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.inputs import inputs  # noqa: E402
from common.metrics import MetricSuite, psnr  # noqa: E402
from fast_hd import SFAdapTok, SFAdapTokConfig, WinStateCache  # noqa: E402
from scripts.verify_v2_anti_collapse_200steps import validation_clip  # noqa: E402

SCENES = ("blackswan", "car-roundabout", "dog")
FRAME = 7


def _quality(metrics: MetricSuite, source: Tensor, decoded: Tensor) -> dict:
    rows = [metrics(x[None], y[None]) for x, y in zip(source, decoded, strict=True)]
    return dict(
        global_psnr=psnr(mean(r["mse"] for r in rows)),
        mean_frame_psnr=mean(r["psnr"] for r in rows),
        frame_psnr=rows[FRAME]["psnr"],
        ms_ssim=mean(r["ms-ssim"] for r in rows),
        lpips=mean(r["lpips"] for r in rows),
    )


def _save_frame(path: Path, frames: Tensor) -> None:
    pixels = frames[FRAME].mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(pixels).save(path)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/sf_adaptok_1080p.yaml")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / ".build/sf-adaptok/v5-trained/sf-adaptok.pt")
    parser.add_argument("--output", type=Path, default=ROOT / ".build/sf-adaptok/eval-v5")
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    args.output.mkdir(parents=True, exist_ok=True)

    metrics = MetricSuite("cuda", names=("psnr", "ms-ssim", "lpips"))
    if metrics.errors:
        raise RuntimeError(f"metric suite error: {metrics.errors}")

    config = SFAdapTokConfig.from_yaml(args.config)
    model = SFAdapTok(config, load_pretrained=False).cuda().eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))

    report: dict = {"scenes_16f": {}}
    for scene in SCENES:
        clip = validation_clip(scene).cuda()
        source = clip[0].transpose(0, 1)
        _save_frame(args.output / f"{scene}-original.png", source)

        uniform_rows: list[dict] = []
        uniform_dec_by_tier: dict[int, Tensor] = {}
        full_packets = []
        for tier, tok_count in enumerate(model.token_counts((1080, 1920))):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(clip, tiers=tier, diagnostics=True)
            if tier == config.max_tier:
                full_packets = list(out.blocks)
            decoded = out.reconstruction[0].transpose(0, 1).float().clamp(0, 1)
            uniform_dec_by_tier[tier] = decoded
            q = _quality(metrics, source, decoded)
            uniform_rows.append(
                dict(
                    tier=tier,
                    tokens=tok_count,
                    bpp=(tok_count * 13) / float(4 * 1920 * 1080),
                    **q,
                    unique_codes_per_block=[int(b.codes[0].unique().numel()) for b in out.blocks],
                )
            )
            _save_frame(args.output / f"{scene}-sf-u{tok_count}.png", decoded)

        # Verify zero-drift post-hoc truncation from Full (86,400) down to Tier 5 (51,840), Tier 4 (34,560), Tier 2 (8,640)
        posthoc_checks: dict[str, dict] = {}
        for check_tier in (2, 4, 5):
            rx_cache = WinStateCache()
            pieces = []
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for blk in full_packets:
                    trunc = model.truncate_encoded(blk, tier=check_tier)
                    dec_blk = model.decode_block(trunc, cache=rx_cache)
                    rx_cache = dec_blk.cache
                    pieces.append(dec_blk.reconstruction)
            rec = torch.cat(pieces, dim=2)[0].transpose(0, 1).float().clamp(0, 1)
            diff = float((rec - uniform_dec_by_tier[check_tier]).abs().max().item())
            tok_c = model.token_counts((1080, 1920))[check_tier]
            posthoc_checks[str(tok_c)] = {"tokens": tok_c, "max_abs_diff": diff}

        adaptive_budgets = (4320, 8640, 17280, 34560, 51840, 69120)
        adaptive_rows: list[dict] = []
        for budget in adaptive_budgets:
            ec, dc = WinStateCache(), WinStateCache()
            recons = []
            spreads = []
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for chunk in clip.split(4, dim=2):
                    enc = model.encode_adaptive(chunk, total_tokens=budget, cache=ec)
                    dec = model.decode_block(enc, cache=dc)
                    ec, dc = enc.cache, dec.cache
                    recons.append(dec.reconstruction)
                    assert enc.packet.window_slices is not None
                    ws = enc.packet.window_slices[0].to(torch.int64)
                    spreads.append(
                        [int(ws.min().item()) * config.slice_tokens, int(ws.max().item()) * config.slice_tokens]
                    )
            adap_rec = torch.cat(recons, dim=2)[0].transpose(0, 1).float().clamp(0, 1)
            q = _quality(metrics, source, adap_rec)
            adaptive_rows.append(
                dict(
                    tokens=budget,
                    bpp=(budget * 13) / float(4 * 1920 * 1080),
                    **q,
                    window_token_min_max=spreads,
                )
            )
            _save_frame(args.output / f"{scene}-sf-a{budget}.png", adap_rec)

        report["scenes_16f"][scene] = {
            "sf_uniform": uniform_rows,
            "sf_adaptive": adaptive_rows,
            "sf_posthoc": posthoc_checks,
        }
        print(
            f"[{scene}] Uniform PSNR={[round(r['global_psnr'], 2) for r in uniform_rows]} "
            f"LPIPS={[round(r['lpips'], 4) for r in uniform_rows]} "
            f"posthoc_max_diff={[v['max_abs_diff'] for v in posthoc_checks.values()]}",
            flush=True,
        )
        print(
            f"[{scene}] Adaptive={[(r['tokens'], round(r['global_psnr'], 2), round(r['lpips'], 4)) for r in adaptive_rows]}",
            flush=True,
        )

    # Full 174-frame frozen validation cohort evaluation!
    reader, plans = inputs()
    cohort_rows: list[dict] = []
    cohort_clips: dict[str, dict] = {}
    for clip_spec in plans["validation"]:
        frames = [reader.read(clip_spec.split, clip_spec.video, clip_spec.start + i) for i in range(clip_spec.length)]
        vid = torch.stack(frames).permute(1, 0, 2, 3)[None].cuda().float().div_(255.0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(vid, tiers=config.max_tier)
        dec = out.reconstruction[0].transpose(0, 1).float().clamp(0, 1)
        src = vid[0].transpose(0, 1)
        rows = [metrics(x[None], y[None]) for x, y in zip(src, dec, strict=True)]
        cohort_rows.extend(rows)
        cohort_clips[clip_spec.video] = dict(
            frames=clip_spec.length,
            global_psnr=psnr(mean(r["mse"] for r in rows)),
            mean_frame_psnr=mean(r["psnr"] for r in rows),
            ms_ssim=mean(r["ms-ssim"] for r in rows),
            lpips=mean(r["lpips"] for r in rows),
        )
    if reader.counts.get("test", 0) != 0:
        raise RuntimeError("Test seal violated!")
    report["cohort_174f"] = dict(
        total_frames=len(cohort_rows),
        global_psnr=psnr(mean(r["mse"] for r in cohort_rows)),
        mean_frame_psnr=mean(r["psnr"] for r in cohort_rows),
        ms_ssim=mean(r["ms-ssim"] for r in cohort_rows),
        lpips=mean(r["lpips"] for r in cohort_rows),
        clips=cohort_clips,
        pixel_reads=dict(reader.counts),
    )
    print("Full 174f cohort:", json.dumps(report["cohort_174f"], indent=2), flush=True)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
