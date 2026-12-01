"""Measure a resident four-frame Fast-HD stream and compare the pinned official AdapTok."""

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BLOCK = 4


@dataclass(frozen=True)
class Timing:
    encode_ms: float
    decode_ms: float
    wall_ms: float


def _summarize(run: Callable[[], Timing], frames: int, repeats: int, device: torch.device) -> dict:
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    timings = [asdict(run()) for _ in range(repeats)]
    result = {key: median(row[key] for row in timings) * BLOCK / frames for key in timings[0]}
    return {"frames": frames, **result, "peak_gb": torch.cuda.max_memory_allocated(device) / 1e9}


def _run_fast(model, source, tier, blocks, device) -> Timing:
    from fast_hd import PyrAdapTok, SFAdapTok, TemporalStateCache, WinAdapTok, WinStateCache

    if isinstance(model, (WinAdapTok, SFAdapTok)):
        enc: object = WinStateCache()
        dec: object = WinStateCache()
        stateful = True
    elif isinstance(model, PyrAdapTok):
        enc = TemporalStateCache()
        dec = TemporalStateCache()
        stateful = True
    else:
        enc = model.new_cache()
        dec = None
        stateful = False
    steps = [torch.cuda.Event(enable_timing=True) for _ in range(2 * blocks + 1)]
    start = perf_counter()
    steps[0].record()
    for i in range(blocks):
        packed = model.encode_block(source, tier, enc)
        steps[2 * i + 1].record()
        if stateful:
            decoded = model.decode_block(packed, dec)
            enc, dec = packed.cache, decoded.cache
            pixels = decoded.reconstruction
            del decoded
        else:
            pixels = model.decode_block(packed)
        steps[2 * i + 2].record()
        del packed, pixels
    torch.cuda.synchronize(device)
    wall_ms = (perf_counter() - start) * 1000
    return Timing(
        sum(a.elapsed_time(b) for a, b in zip(steps[::2], steps[1::2])),
        sum(a.elapsed_time(b) for a, b in zip(steps[1::2], steps[2::2])),
        wall_ms,
    )


def _fast_rows(args, device, dtype, arch: str | None) -> tuple[dict, ...]:
    from fast_hd import (
        FastHDAdapTok,
        FastHDConfig,
        PyrAdapTok,
        PyramidConfig,
        SFAdapTok,
        SFAdapTokConfig,
        WinAdapTok,
        WinAdapTokConfig,
    )

    model: FastHDAdapTok | PyrAdapTok | WinAdapTok | SFAdapTok
    compile_modules: tuple[torch.nn.Module, ...]
    if arch == "v5_sf_adaptok":
        sf_config = SFAdapTokConfig.from_yaml(args.config)
        model = SFAdapTok(sf_config, load_pretrained=args.checkpoint is None)
        counts = model.token_counts(tuple(args.size))
        stream_tiers = dict(zip(counts, range(len(counts)), strict=True))
        warmup = max(args.warmup, 2)
        compile_modules = (model.stem, model.decoder)
    elif arch == "v3_win_adaptok":
        win_config = WinAdapTokConfig.from_yaml(args.config)
        model = WinAdapTok(win_config)
        counts = model.token_counts(tuple(args.size))
        stream_tiers = dict(zip(counts, range(len(counts)), strict=True))
        warmup = max(args.warmup, 2)
        compile_modules = (model.stem, model.decoder)
    elif arch == "v2_pyr_adaptok":
        pyr_config = PyramidConfig.from_yaml(args.config)
        model = PyrAdapTok(pyr_config)
        counts = model.token_counts(tuple(args.size))
        stream_tiers = dict(zip(counts, range(len(counts)), strict=True))
        warmup = max(args.warmup, 2)
        compile_modules = model.encoder, model.decoder
    else:
        config = FastHDConfig.from_yaml(args.config)
        model = FastHDAdapTok(config)
        counts = config.tiers
        stream_tiers = {tier: tier for tier in counts}
        warmup = max(args.warmup, config.max_window_blocks + 1)
        compile_modules = model.stem, model.visual_encoder, model.decoder, model.upsampler
    tiers = tuple(sorted(set(counts if args.tiers is None else args.tiers) | {counts[-1]}))
    if any(tier not in stream_tiers for tier in tiers):
        raise ValueError(f"--tiers expects token counts from {counts}")
    if args.checkpoint is not None:
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model = model.to(device=device, dtype=dtype).eval()
    if args.compile:
        for module in compile_modules:
            module.compile(fullgraph=True, dynamic=False)
    source = torch.rand((1, 3, BLOCK, *args.size), device=device, dtype=dtype)
    rows = []
    for tier in tiers:
        stream_tier = stream_tiers[tier]
        _run_fast(model, source, stream_tier, warmup, device)
        for frames in args.frames:

            def run():
                return _run_fast(model, source, stream_tier, frames // BLOCK, device)

            row = _summarize(run, frames, args.repeats, device)
            rows.append({"tier": tier, **row})
    return tuple(rows)


def _run_official(adapter, source, layout, frames) -> Timing:
    from baselines.adaptok.reconstruction import reconstruct_window

    encode_ms = decode_ms = total_ms = 0.0
    for _ in range(frames // adapter.frame_num):
        output, timing = reconstruct_window(source, adapter, layout, [adapter.total_tokens])
        encode_ms += timing["encode_ms"]
        decode_ms += timing["decode_ms_by_budget"][adapter.total_tokens]
        total_ms += timing["all_budgets_wall_ms"]
        del output
    return Timing(encode_ms, decode_ms, total_ms)


def _official_rows(args, device, dtype) -> tuple[dict, ...]:
    from baselines.adaptok.model_adapter import DEFAULT_REVISION, OfficialAdapter
    from baselines.adaptok.tiling import TileLayout

    checkpoint = args.official_checkpoint or ROOT / "checkpoints/original_adaptok_official" / DEFAULT_REVISION
    try:
        adapter = OfficialAdapter(checkpoint, device=device)
        if any(frames % adapter.frame_num for frames in args.frames):
            raise ValueError("official baseline frame counts must be multiples of its 16-frame window")
        height, width = args.size
        layout = TileLayout(height, width, tile_size=adapter.input_size, stride=adapter.input_size)
        source = torch.rand((adapter.frame_num, 3, *args.size), device=device, dtype=torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
            _run_official(adapter, source, layout, args.warmup * adapter.frame_num)
            rows = []
            for frames in args.frames:

                def run():
                    return _run_official(adapter, source, layout, frames)

                rows.append(_summarize(run, frames, args.repeats, device))
        adapter.verify_unchanged()
        return tuple(rows)
    except torch.cuda.OutOfMemoryError:
        return tuple({"frames": frames, "oom": True} for frames in args.frames)


def _load_baseline(path: Path | None, metadata: dict) -> dict[int, dict]:
    if path is None:
        return {}
    expected = ("gpu", "size", "dtype")
    baseline = json.loads(path.read_text())
    if baseline["model"] != "official_adaptok" or any(baseline[key] != metadata[key] for key in expected):
        raise ValueError("baseline must use the same GPU, resolution and precision")
    return {row["frames"]: row for row in baseline["rows"]}


def _markdown(metadata: dict, rows: tuple[dict, ...], baseline: dict[int, dict]) -> str:
    best_tier = max(row["tier"] for row in rows)
    full = {row["frames"]: row["wall_ms"] for row in rows if row["tier"] == best_tier}
    h, w = metadata["size"]
    device = metadata["gpu"]
    runtime = metadata["torch"]
    precision = metadata["dtype"]
    execution = "Inductor" if metadata["compiled"] else "eager execution"
    lines = [
        "# Fast-HD AdapTok benchmark",
        "",
        f"{w}×{h} on {device} with PyTorch {runtime}, {precision} and {execution}. "
        f"Times are medians of {metadata['repeats']} runs.",
        f"Input is a resident synthetic block. Fast-HD weights are {metadata['weights']}.",
        "",
        "| Frames | Tokens/block | Encode ms/4f | Encode FPS | Decode ms/4f | Decode FPS | Peak GB | "
        "Speedup vs max tier | Speedup vs official |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(rows, key=lambda r: (r["frames"], r["tier"])):
        frames, tier = row["frames"], row["tier"]
        official = baseline.get(frames)
        comparison = "—"
        if official is not None:
            comparison = "OOM" if official.get("oom") else f"{official['wall_ms'] / row['wall_ms']:.2f}×"
        enc, dec = row["encode_ms"], row["decode_ms"]
        lines.append(
            f"| {frames} | {tier} | {enc:.3f} | {4000 / enc:.1f} | {dec:.3f} | {4000 / dec:.1f} | "
            f"{row['peak_gb']:.3f} | {full[frames] / row['wall_ms']:.2f}× | {comparison} |"
        )
    lines += [
        "",
        "Speedup uses synchronized wall time for encoding and decoding the entire stream.",
        "Peak GB measures allocated CUDA memory, including model weights and resident input.",
    ]
    return "\n".join(lines) + "\n"


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/fast_hd_adaptok.yaml")
    parser.add_argument("--checkpoint", type=Path, help="trained Fast-HD state_dict")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--size", nargs=2, metavar=("HEIGHT", "WIDTH"), type=int, default=[1080, 1920])
    parser.add_argument("--frames", nargs="+", type=int, default=[16, 128])
    parser.add_argument("--tiers", nargs="+", type=int, help="defaults to all configured tiers")
    parser.add_argument(
        "--warmup", type=int, default=8, help="blocks for Fast-HD or windows for official AdapTok"
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--compile", action="store_true", help="compile Fast-HD spatial modules with Inductor"
    )
    parser.add_argument("--baseline", type=Path, help="official measurement JSON from --baseline-only")
    parser.add_argument(
        "--baseline-only", action="store_true", help="time the frozen official AdapTok as JSON"
    )
    parser.add_argument("--official-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, help="Markdown output, or JSON with --baseline-only")
    parser.add_argument("--metrics-json", type=Path, help="record the full-precision timings as JSON")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1 or min(args.size) < 1:
        parser.error("size, warmup and repeats must be positive")
    unit = 16 if args.baseline_only else BLOCK
    if any(n < unit or n % unit for n in args.frames):
        parser.error(f"frame counts must be positive multiples of {unit}")
    if not torch.cuda.is_available() or torch.device(args.device).type != "cuda":
        parser.error("a CUDA GPU is required")
    return args


def main() -> None:
    args = _arguments()
    device = torch.device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    arch = None if args.baseline_only else yaml.safe_load(args.config.read_text()).get("arch")
    metadata = {
        "gpu": torch.cuda.get_device_name(device),
        "size": args.size,
        "torch": str(torch.__version__),
        "dtype": args.dtype,
        "repeats": args.repeats,
        "compiled": args.compile,
        "seed": args.seed,
        "model": "official_adaptok" if args.baseline_only else arch or "fast_hd_adaptok",
        "weights": "loaded from a state_dict" if args.checkpoint is not None else "randomly initialized",
    }
    baseline = _load_baseline(args.baseline, metadata)
    with torch.cuda.device(device), torch.inference_mode():
        rows = _official_rows(args, device, dtype) if args.baseline_only else _fast_rows(args, device, dtype, arch)
    if args.baseline_only:
        metadata["weights"] = "frozen official checkpoint"
    encoded = json.dumps({**metadata, "rows": rows}, indent=2) + "\n"
    if args.metrics_json is not None:
        args.metrics_json.write_text(encoded)
    output = encoded if args.baseline_only else _markdown(metadata, rows, baseline)
    if args.output is not None:
        args.output.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
