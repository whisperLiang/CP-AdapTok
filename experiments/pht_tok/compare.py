"""Reconstruct with the released AdapTok checkpoint and compare audited 1080p clips."""

import argparse
import math
from pathlib import Path
from statistics import mean

import torch
from PIL import Image
from torch import Tensor

from baselines.adaptok.model_adapter import OfficialAdapter
from baselines.adaptok.reconstruction import reconstruct_window
from baselines.adaptok.tiling import TileLayout
from baselines.adaptok.video_reader import temporal_windows
from common.artifacts import write_csv, write_json
from common.inputs import inputs, setup, source_clips
from experiments.pht_tok.replay import (
    EXPECTED_VALIDATION_READS,
    Case,
    Endpoints,
    Quality,
    Source,
    clone_frames,
    committed_reference,
    load_cohort_sources,
    native_cases,
    summarize_quality,
)
from pht_tok.bitstream import Chunk
from pht_tok.config import NATIVE_FRAMES, QP_RANGE
from third_party.DCVC.src.utils.common import set_torch_env
from third_party.DCVC.src.utils.transforms import ycbcr2rgb

VALIDATION_BUDGETS = (512, 1024, 2048)
CALIBRATION_BUDGETS = (32, 64, 96, 128, 256, 384, 480, 512)
SAMPLE = 19
FIXED_WIDTH_HEADER_BYTES = 24
RATE_TOLERANCE_PERCENT = 8.0


def assess_clip(clip, adapter, quality):
    layout = TileLayout(1080, 1920, adapter.input_size, adapter.input_size)
    output = []
    for window in temporal_windows(clip.rgb, adapter.frame_num):
        frames, timing = reconstruct_window(window.frames, adapter, layout, VALIDATION_BUDGETS)
        for budget, reconstructed in frames.items():
            original = window.frames[:window.valid_frames]
            scores = quality.score_rgb(original, reconstructed[:window.valid_frames])
            output.append({"source": clip.clip.video, "start": window.offset, "fps": clip.fps,
                           "unit_valid": window.valid_frames, "physical_bytes": None,
                           "budget": budget, "frame_metrics": scores, "timings": timing,
                           "tile_size": adapter.input_size, "tile_count": len(layout.coordinates),
                           "spatial_padding": list(layout.padded_shape), "resize": False})
    return output


@torch.inference_mode()
def validation_control(checkpoint: Path, output: Path):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reader, plans = inputs()
    clips = source_clips(reader, plans["validation"])
    if reader.counts != EXPECTED_VALIDATION_READS:
        raise ValueError("AdapTok control must read the frozen Validation subset")
    model = OfficialAdapter(str(checkpoint), device="cuda")
    quality = Quality()
    rows = []
    for clip in clips:
        rows.extend(assess_clip(clip, model, quality))
        print("AdapTok", clip.clip.video, flush=True)
    metrics = []
    for budget in VALIDATION_BUDGETS:
        result = summarize_quality([row for row in rows if row["budget"] == budget])
        metrics.append({"method": "original_adaptok_quality_only", "tokens_per_tile_window": budget,
                        "mbps": None, "bpp": None, "bytes": None, **result})
    write_csv(output / "adaptok_quality.csv", metrics)
    write_json(output / "adaptok_validation.json", {"reads": reader.counts, "checkpoint": model.verify_unchanged(),
        "temporal_window": model.frame_num, "tile_stride": model.input_size,
        "wire": "The upstream tokenizer exposes token budgets without an entropy-coded transmission format.",
        "windows": rows})


def rgb8(frames: Tensor) -> Tensor:
    return frames.float().clamp(0, 1).mul(255).round().to(torch.uint8)


def image_file(output: Path, scene: str, stem: str, frame: Tensor) -> str:
    relative = Path("images") / scene / f"{stem}.png"
    path = output / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb8(frame).permute(1, 2, 0).contiguous().cpu().numpy()).save(path)
    return relative.as_posix()


def calibration_scores(quality: Quality, source: Tensor, reconstruction: Tensor) -> dict:
    # This comparison protocol scores RGB8; the Validation RD pipeline scores float RGB.
    decoded = rgb8(reconstruction).float().div_(255).contiguous(memory_format=torch.channels_last)
    frames = quality.score_rgb(source, decoded)
    pooled = summarize_quality([{"frame_metrics": frames}])
    return {name: pooled[name] for name in ("mse", "lpips", "dists")} | {"psnr_db": pooled["global_psnr"]}


def fixed_width_bytes(tokens_per_tile: int, tiles: int, codebook_size: int, windows: int) -> tuple[int, int]:
    bits = tokens_per_tile * tiles * (codebook_size - 1).bit_length()
    return windows * math.ceil(bits / 8), windows * FIXED_WIDTH_HEADER_BYTES


def baseline_rows(sources: list[Source], adapter: OfficialAdapter, quality: Quality, output: Path) -> list[dict]:
    budgets = tuple(group_budget * adapter.groups for group_budget in CALIBRATION_BUDGETS)
    rows = []
    for source in sources:
        scene = source.name.split(":")[-1]
        size = adapter.input_size
        h, w = source.rgb.shape[-2:]
        layout = TileLayout(h, w, size, size)
        frames: dict[int, list[Tensor]] = {budget: [] for budget in budgets}
        for window in temporal_windows(source.rgb, adapter.frame_num):
            reconstructed, _ = reconstruct_window(window.frames, adapter, layout, budgets, batch_size=4)
            for budget in budgets:
                frames[budget].append(rgb8(reconstructed[budget][:window.valid_frames]).cpu())
        image_file(output, scene, "source", source.rgb[SAMPLE])
        seconds = len(source.rgb) / source.fps
        for budget, parts in frames.items():
            group_budget = budget // adapter.groups
            reconstruction = torch.cat(parts).cuda().float().div_(255)
            payload, header = fixed_width_bytes(budget, len(layout.coordinates), adapter.model.codebook_size, len(parts))
            rows.append({"scene": scene, "method": "adaptok", "budget_per_group": group_budget,
                         "token_payload_bytes": payload, "fixed_width_header_bytes": header,
                         "rate_bytes": payload + header, "physical_bytes": None,
                         "mbps": (payload + header) * 8 / seconds / 1e6,
                         "image_path": image_file(output, scene, f"adaptok_K{group_budget}", reconstruction[SAMPLE]),
                         **calibration_scores(quality, source.rgb, reconstruction)})
        print(f"AdapTok {scene}", flush=True)
    return rows


def encode_clip(ep: Endpoints, source: Source, qp: int) -> tuple[int, list, str]:
    ep.reset()
    units = ep.case.units(len(source.rgb))
    if ep.case.mode is None:
        physical = [ep.encode_native(source, unit, qp) for unit in units]
        return sum(map(len, physical)), physical, ""
    packets = [ep.encode_progressive(source, unit, qp) for unit in units]
    return sum(len(packet.data) for packet in packets), packets, committed_reference(ep.tx).digest()


def decode_native_clip(ep: Endpoints, source: Source, packets: list[bytes]) -> tuple[Tensor, int]:
    ep.reset()
    units = ep.case.units(len(source.rgb))
    frames = [frame for unit, raw in zip(units, packets, strict=True)
              for frame in clone_frames(ep.decode_native(unit, raw), unit, source)]
    return ycbcr2rgb(torch.cat(frames).float() + 0.5), sum(map(len, packets))


def decode_clip(ep: Endpoints, packets: list[Chunk], stages: tuple[int, ...],
                reference: str) -> dict[int, tuple[Tensor, int]]:
    ep.rx.key = None
    frames: dict[int, list[Tensor]] = {stage: [] for stage in stages}
    sizes = dict.fromkeys(stages, 0)
    for i, packet in enumerate(packets):
        if i == 0:
            decoded = ep.decode_progressive(packet.data)
            for stage in stages:
                frames[stage].extend(decoded)
                sizes[stage] += len(packet.data)
            continue
        session = ep.rx.begin_chunk()
        offset = 0
        for stage in stages:
            end = packet.prefix_boundaries[stage - 1]
            session.append_bytes(packet.data[offset:end], offset=offset)
            if session.decode_new_layers() != stage:
                raise ValueError("prefix stage differs from its physical record boundary")
            frames[stage].extend(session.reconstruct())
            sizes[stage] += end
            offset = end
    if committed_reference(ep.rx).digest() != reference:
        raise ValueError("sender and receiver references differ")
    return {stage: (ycbcr2rgb(torch.cat(frames[stage]).float() + 0.5), sizes[stage]) for stage in stages}


def matched_qps(ep: Endpoints, source: Source, baseline: list[dict]) -> tuple[dict[int, tuple[int, list, str]], list[int]]:
    cache = {qp: encode_clip(ep, source, qp) for qp in (*QP_RANGE[::4], QP_RANGE[-1])}

    def closest(target: int) -> int:
        return min(cache, key=lambda qp: (abs(cache[qp][0] - target), cache[qp][0], qp))

    selected = []
    for target in baseline:
        coarse = closest(target["rate_bytes"])
        for qp in range(max(0, coarse - 3), min(QP_RANGE[-1], coarse + 3) + 1):
            if qp not in cache:
                cache[qp] = encode_clip(ep, source, qp)
        selected.append(closest(target["rate_bytes"]))
    cache = {qp: cache[qp] for qp in sorted(set(selected))}
    return cache, [closest(row["rate_bytes"]) for row in baseline]


def match_clip(ep: Endpoints, source: Source, baseline: list[dict],
               quality: Quality, output: Path) -> list[dict]:
    packets, selected = matched_qps(ep, source, baseline)
    scene = source.name.split(":")[-1]
    seconds = len(source.rgb) / source.fps
    decoded = {}
    method = ep.case.name
    for qp, (total, stream, digest) in packets.items():
        if ep.case.mode is None:
            reconstruction, actual = decode_native_clip(ep, source, stream)
        else:
            layers = ep.case.mode.layers
            reconstruction, actual = decode_clip(ep, stream, (layers,), digest)[layers]
        if actual != total:
            raise ValueError("Full rate differs from the complete encoded stream")
        decoded[qp] = {"qp": qp, "physical_bytes": total, "rate_bytes": total,
                       "mbps": total * 8 / seconds / 1e6,
                       "image_path": image_file(output, scene, f"{method}_Q{qp:02d}", reconstruction[SAMPLE]),
                       **calibration_scores(quality, source.rgb, reconstruction)}
    rows = []
    for reference, qp in zip(baseline, selected, strict=True):
        candidate = decoded[qp]
        gap = 100 * (candidate["rate_bytes"] / reference["rate_bytes"] - 1)
        rows.append(candidate | {"scene": scene, "method": method, "budget_per_group": reference["budget_per_group"],
                                 "rate_gap_pct": gap, "matched": abs(gap) <= RATE_TOLERANCE_PERCENT,
                                 "psnr_gain_vs_adaptok_db": candidate["psnr_db"] - reference["psnr_db"],
                                 "lpips_diff_vs_adaptok": candidate["lpips"] - reference["lpips"]})
    return rows


def progressive_comparison(sources: list[Source], weights: Path,
                           quality: Quality, output: Path) -> list[dict]:
    rows = []
    qps = {"car-turn": (46, 42), "mallard-fly": (44, 39)}
    for source in sources:
        scene = source.name.split(":")[-1]
        if scene not in qps:
            continue
        hts_qp, ld_qp = qps[scene]
        for backend, qp, stages in (("hts", hts_qp, (1, 4, 6, 8)), ("ld", ld_qp, (1, 3, 5, 8))):
            case = Case.progressive(backend)
            method = case.name
            ep = Endpoints(weights, case)
            _, packets, reference = encode_clip(ep, source, qp)
            for stage, (reconstructed, physical_bytes) in decode_clip(ep, packets, stages, reference).items():
                rows.append({"method": method, "scene": scene, "qp": qp, "stage": stage,
                             "physical_bytes": physical_bytes, "mbps": physical_bytes * 8 * source.fps / len(source.rgb) / 1e6,
                             "image_path": image_file(output, scene, f"{method}_Q{qp:02d}_s{stage}", reconstructed[SAMPLE]),
                             **calibration_scores(quality, source.rgb, reconstructed)})
    return rows


@torch.inference_mode()
def calibration_comparison(checkpoint: Path, base_weights: Path, weights: Path, output: Path) -> None:
    set_torch_env()
    setup(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(torch.cuda.Stream()):
        sources, reads = load_cohort_sources("calibration")
        quality = Quality(metrics=("lpips", "dists"))
        model = OfficialAdapter(str(checkpoint))
        control = baseline_rows(sources, model, quality, output)
        manifest = model.verify_unchanged()
        del model
        matched = []
        for backend in NATIVE_FRAMES:
            cases = [*native_cases(base_weights, weights, backend),
                     (weights, Case.progressive(backend, method="pht_tok_full"))]
            for directory, case in cases:
                ep = Endpoints(directory, case)
                for source in sources:
                    scene = source.name.split(":")[-1]
                    targets = [row for row in control if row["scene"] == scene]
                    matched.extend(match_clip(ep, source, targets, quality, output))
                print(case.name, flush=True)
                del ep
        progressive = progressive_comparison(sources, weights, quality, output)

    write_csv(output / "matched_per_clip.csv", control + matched)
    write_csv(output / "single_stream_progressive.csv", progressive)
    per_budget = []
    for budget in CALIBRATION_BUDGETS:
        for method in sorted({row["method"] for row in control + matched}):
            rows = [row for row in control + matched if row["method"] == method
                    and row["budget_per_group"] == budget and row.get("matched", True)]
            if rows:
                per_budget.append({"method": method, "budget_per_group": budget, "clips": len(rows),
                                   "psnr_db": -10 * math.log10(mean(row["mse"] for row in rows)),
                                   **{key: mean(row[key] for row in rows) for key in ("mbps", "lpips", "dists")}})
    write_csv(output / "matched_rate_summary.csv", per_budget)
    write_json(output / "comparison.json", {"pixel_reads": reads, "adaptok_checkpoint": manifest,
               "rate_definition": "AdapTok fixed-width codebook indices and F13W overhead; PHT-Tok physical rANS bytes.",
               "match_tolerance_percent": RATE_TOLERANCE_PERCENT, "sample_offset": SAMPLE})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="split", required=True)
    validation = modes.add_parser("validation", help="score official fixed token budgets on the frozen Validation window")
    matching = modes.add_parser("calibration", help="match fixed-width token rates to PHT-Tok physical bytes")
    for mode in (validation, matching):
        mode.add_argument("--checkpoint", type=Path, required=True)
        mode.add_argument("--output", type=Path, required=True)
    matching.add_argument("--base-weights", type=Path, required=True)
    matching.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    if args.split == "validation":
        validation_control(args.checkpoint, args.output)
    else:
        calibration_comparison(args.checkpoint, args.base_weights, args.weights, args.output)


if __name__ == "__main__":
    main()
