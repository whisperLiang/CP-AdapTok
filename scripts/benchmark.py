"""Measure SF-AdapTok on a resident four-frame input with synchronized CUDA timing."""

import argparse
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch import Tensor

from common.artifacts import environment, write_json
from common.integrity import sha256_file, tensor_digest
from common.paths import ROOT
from sf_adaptok import SFAdapTok, SFAdapTokConfig, StreamState
from sf_adaptok.layers import BLOCK_FRAMES


def _run(
    model: SFAdapTok, source: Tensor, chunks: int, *, tier: int | None, budget: int | None,
) -> dict:
    sender, receiver = StreamState(), StreamState()
    markers = [torch.cuda.Event(enable_timing=True) for _ in range(2 * chunks + 1)]
    torch.cuda.synchronize(source.device)
    torch.cuda.reset_peak_memory_stats(source.device)
    start = perf_counter()
    markers[0].record()
    for i in range(chunks):
        if budget is None:
            encoded = model.encode_block(source, tier, sender)
        else:
            encoded = model.encode_adaptive(source, total_tokens=budget, cache=sender)
        markers[2 * i + 1].record()
        decoded = model.decode_block(encoded.packet, cache=receiver)
        markers[2 * i + 2].record()
        sender, receiver = encoded.cache, decoded.cache
        tokens = encoded.packet.num_tokens
        del encoded, decoded
    torch.cuda.synchronize(source.device)
    serial_ms = (perf_counter() - start) * 1000
    return {
        "encode_ms": sum(a.elapsed_time(b) for a, b in zip(markers[::2], markers[1::2])),
        "decode_ms": sum(a.elapsed_time(b) for a, b in zip(markers[1::2], markers[2::2])),
        "serial_ms": serial_ms,
        "actual_tokens_per_chunk": tokens,
        "peak_bytes": torch.cuda.max_memory_allocated(source.device),
    }


def _case(model: SFAdapTok, source: Tensor, args: argparse.Namespace,
          mode: str, tier: int | None, budget: int | None) -> list[dict]:
    _run(model, source, args.warmup, tier=tier, budget=budget)
    rows = []
    for frames in args.frames:
        chunks = frames // BLOCK_FRAMES
        rounds = [_run(model, source, chunks, tier=tier, budget=budget) for _ in range(args.repeats)]
        tokens, = {row["actual_tokens_per_chunk"] for row in rounds}
        summary = {
            f"{phase}_ms_per_chunk": median(row[f"{phase}_ms"] for row in rounds) / chunks
            for phase in ("encode", "decode", "serial")
        }
        summary.update({
            f"{phase}_fps": BLOCK_FRAMES * 1000 / summary[f"{phase}_ms_per_chunk"]
            for phase in ("encode", "decode", "serial")
        })
        row = {
            "mode": mode, "tier": tier, "budget": budget, "frames": frames,
            "actual_tokens_per_chunk": tokens, "actual_tokens": tokens * chunks,
            "median_peak_bytes": median(t["peak_bytes"] for t in rounds),
            "peak_bytes": max(t["peak_bytes"] for t in rounds),
            **summary, "rounds": rounds,
        }
        rows.append(row)
        print(
            f"{mode} {tokens:6d} tokens/chunk, {frames:3d} frames, "
            f"{summary['encode_fps']:.2f}/{summary['decode_fps']:.2f}/{summary['serial_fps']:.2f} "
            "FPS (encode/decode/serial)",
            flush=True,
        )
    return rows


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/sf_adaptok_1080p.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--size", nargs=2, type=int, metavar=("HEIGHT", "WIDTH"), default=[1080, 1920])
    parser.add_argument("--frames", nargs="+", type=int, default=[16, 128])
    parser.add_argument("--mode", choices=("uniform", "adaptive", "both"), default="both")
    parser.add_argument("--tiers", nargs="+", type=int, help="uniform Token counts per chunk (default: all tiers)")
    parser.add_argument("--adaptive-budgets", nargs="+", type=int, help="Tokens per chunk in adaptive mode")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2, help="unmeasured chunks per case")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 1 or any(n < 4 or n % BLOCK_FRAMES for n in args.frames):
        parser.error("repeats and warmup must be positive, and frame counts must be multiples of four")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("an available CUDA device is required")
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    config = SFAdapTokConfig.from_yaml(args.config)
    size = (args.size[0], args.size[1])
    counts = config.token_counts(size)
    tiers = args.tiers or counts
    if args.mode != "adaptive" and any(tokens not in counts for tokens in tiers):
        parser.error(f"uniform tiers must be chosen from {counts}")
    budgets = args.adaptive_budgets or list(dict.fromkeys(counts[i] for i in (1, len(counts) // 2, -1)))
    if args.mode != "uniform" and any(
        budget < counts[0] or budget > counts[-1] or budget % config.slice_tokens for budget in budgets
    ):
        parser.error(f"adaptive budgets must be multiples of {config.slice_tokens} in [{counts[0]}, {counts[-1]}]")

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    with torch.cuda.device(device):
        model = SFAdapTok(config, load_pretrained=False)
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
        model = model.to(device=device, dtype=dtype).eval()
        rng = torch.Generator(device=device).manual_seed(args.seed)
        source = torch.rand((1, 3, BLOCK_FRAMES, *size), device=device, dtype=dtype, generator=rng)
        metadata = environment() | {
            "python": platform.python_version(), "cudnn": torch.backends.cudnn.version(),
            "dtype": args.dtype, "height": size[0], "width": size[1], "seed": args.seed,
            "input_sha256": tensor_digest([source]), "input": "resident synthetic block repeated with streaming state",
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "repeats": args.repeats, "warmup_chunks": args.warmup,
        }
        cases: list[tuple[str, int | None, int | None]] = []
        if args.mode != "adaptive":
            cases.extend(("uniform", counts.index(tokens), None) for tokens in tiers)
        if args.mode != "uniform":
            cases.extend(("adaptive", None, budget) for budget in budgets)
        rows = [row for mode, tier, budget in cases for row in _case(model, source, args, mode, tier, budget)]
    write_json(args.output, {"environment": metadata, "rows": rows})


if __name__ == "__main__":
    main()
