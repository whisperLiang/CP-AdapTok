"""Evaluate the trained SF-AdapTok v5.2 model on the sealed native 1080p Validation cohort."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from PIL import Image
from torch import Tensor

from common.artifacts import environment, write_json
from common.data import AuditedFrames
from common.inputs import COHORT, Clip, clip_frames, inputs, json_at, validation_clip
from common.integrity import sha256_file
from common.metrics import MetricSuite, metric_hashes, psnr
from common.paths import ROOT
from common.video import NATIVE_SHAPE
from sf_adaptok import EncodedBlock, SFAdapTok, SFAdapTokConfig, StreamState
from sf_adaptok.layers import BLOCK_FRAMES

SCENES = ("blackswan", "car-roundabout", "dog")
FRAME = 7
ADAPTIVE_BUDGETS = (4320, 8640, 17280, 34560, 51840, 69120)


def _frame_scores(metrics: MetricSuite, source: Tensor, decoded: Tensor) -> list[dict]:
    return [metrics(x[None], y[None]) for x, y in zip(source, decoded, strict=True)]


def _quality(rows: list[dict]) -> dict:
    return {
        "global_psnr": psnr(mean(r["mse"] for r in rows)),
        "mean_frame_psnr": mean(r["psnr"] for r in rows),
        "ms_ssim": mean(r["ms-ssim"] for r in rows),
        "lpips": mean(r["lpips"] for r in rows),
    }


def _save_frame(path: Path, frames: Tensor) -> None:
    pixels = frames[FRAME].mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(pixels).save(path)


def _decoded_frames(video: Tensor) -> Tensor:
    return video[0].transpose(0, 1).float().clamp(0, 1)


def _theoretical_bpp(tokens: int) -> float:
    height, width = NATIVE_SHAPE
    return tokens * 13 / float(BLOCK_FRAMES * height * width)


def _uniform(
    model: SFAdapTok, metrics: MetricSuite, clip: Tensor, scene: str, output: Path,
) -> tuple[list[dict], dict[int, Tensor], tuple[EncodedBlock, ...]]:
    source = clip[0].transpose(0, 1)
    rows, reconstructions, full = [], {}, ()
    for tier, tokens in enumerate(model.token_counts(NATIVE_SHAPE)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(clip, tiers=tier, diagnostics=True)
        if tier == model.config.max_tier:
            full = out.blocks
        decoded = _decoded_frames(out.reconstruction)
        reconstructions[tier] = decoded
        scores = _frame_scores(metrics, source, decoded)
        rows.append(dict(
            tier=tier, tokens=tokens, bpp=_theoretical_bpp(tokens),
            frame_psnr=scores[FRAME]["psnr"], **_quality(scores),
            unique_codes_per_block=[int(b.codes[0].unique().numel()) for b in out.blocks],
        ))
        _save_frame(output / f"{scene}-sf-u{tokens}.png", decoded)
    return rows, reconstructions, full


def _posthoc(
    model: SFAdapTok, full: tuple[EncodedBlock, ...], direct: dict[int, Tensor],
) -> dict[str, dict]:
    result = {}
    for tier in (2, 4, 5):
        receiver = StreamState()
        reconstructions = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for block in full:
                cut = model.truncate_encoded(block, tier=tier)
                decoded = model.decode_block(cut.packet, cache=receiver)
                receiver = decoded.cache
                reconstructions.append(decoded.reconstruction)
        rgb = _decoded_frames(torch.cat(reconstructions, dim=2))
        tokens = model.token_counts(NATIVE_SHAPE)[tier]
        diff = float((rgb - direct[tier]).abs().max())
        result[str(tokens)] = {"tokens": tokens, "max_abs_diff": diff}
    return result


def _adaptive(
    model: SFAdapTok, metrics: MetricSuite, clip: Tensor, scene: str, output: Path,
) -> list[dict]:
    source = clip[0].transpose(0, 1)
    rows = []
    for budget in ADAPTIVE_BUDGETS:
        sender, receiver = StreamState(), StreamState()
        reconstructions, spreads = [], []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for chunk in clip.split(BLOCK_FRAMES, dim=2):
                encoded = model.encode_adaptive(chunk, total_tokens=budget, cache=sender)
                decoded = model.decode_block(encoded.packet, cache=receiver)
                sender, receiver = encoded.cache, decoded.cache
                reconstructions.append(decoded.reconstruction)
                assert encoded.packet.window_slices is not None
                counts = encoded.packet.window_slices[0].to(torch.int64) * model.config.slice_tokens
                spreads.append([int(counts.min()), int(counts.max())])
        rgb = _decoded_frames(torch.cat(reconstructions, dim=2))
        scores = _frame_scores(metrics, source, rgb)
        rows.append(dict(
            tokens=budget, bpp=_theoretical_bpp(budget), frame_psnr=scores[FRAME]["psnr"],
            **_quality(scores), window_token_min_max=spreads,
        ))
        _save_frame(output / f"{scene}-sf-a{budget}.png", rgb)
    return rows


def _cohort(model: SFAdapTok, metrics: MetricSuite, reader: AuditedFrames, clips: list[Clip]) -> dict:
    rows: list[dict] = []
    by_clip = {}
    for clip in clips:
        video = torch.stack(clip_frames(reader, clip)).permute(1, 0, 2, 3)[None].cuda().float().div_(255.0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            reconstruction = model(video, tiers=model.config.max_tier).reconstruction
        scores = _frame_scores(metrics, video[0].transpose(0, 1), _decoded_frames(reconstruction))
        rows.extend(scores)
        by_clip[clip.video] = {"frames": clip.length, **_quality(scores)}
    if len(rows) != 174 or reader.counts != {"train": 0, "validation": 174, "test": 0}:
        raise RuntimeError(f"Validation frame count or split isolation changed: {reader.counts}")
    return {"total_frames": len(rows), **_quality(rows), "clips": by_clip, "pixel_reads": dict(reader.counts)}


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/sf_adaptok_1080p.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = MetricSuite("cuda", names=("psnr", "ms-ssim", "lpips"))
    if metrics.errors:
        raise RuntimeError(f"metric suite error: {metrics.errors}")
    perceptual = metric_hashes(("imagenet_alexnet", "lpips_alex_v01"))
    pinned = json_at(COHORT)["metric_weights"]
    if any(pinned[name] != digest for name, digest in perceptual.items()):
        raise ValueError("LPIPS-Alex weights differ from the frozen Validation provenance")
    config = SFAdapTokConfig.from_yaml(args.config)
    model = SFAdapTok(config, load_pretrained=False).cuda().eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)

    reader, plans = inputs()
    scenes = {}
    for scene in SCENES:
        clip = validation_clip(reader, plans["validation"], scene).cuda()
        _save_frame(args.output / f"{scene}-original.png", clip[0].transpose(0, 1))
        uniform, direct, full = _uniform(model, metrics, clip, scene, args.output)
        posthoc = _posthoc(model, full, direct)
        adaptive = _adaptive(model, metrics, clip, scene, args.output)
        scenes[scene] = {"sf_uniform": uniform, "sf_adaptive": adaptive, "sf_posthoc": posthoc}
        print(f"[{scene}] uniform PSNR={[round(row['global_psnr'], 2) for row in uniform]}", flush=True)
    if reader.counts != {"train": 0, "validation": 16 * len(SCENES), "test": 0}:
        raise RuntimeError(f"Unexpected scene reads: {reader.counts}")

    cohort_reader, _ = inputs()
    cohort = _cohort(model, metrics, cohort_reader, plans["validation"])
    write_json(args.output / "metrics.json", {
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "dataset_sha256": reader.hashes,
        "metric_weights_sha256": perceptual,
        "environment": environment() | {"dtype": "BF16 autocast"},
        "rate_unit": "theoretical 13-bit payload bpp",
        "scene_pixel_reads": dict(reader.counts),
        "scenes_16f": scenes,
        "cohort_174f": cohort,
    })
    print("Full 174-frame cohort", json.dumps(cohort, indent=2), flush=True)


if __name__ == "__main__":
    main()
