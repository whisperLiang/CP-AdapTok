"""Run an LD or HT-S clip through the unified progressive or native codec (FP16 / DREC)."""

import argparse
from functools import partial
from pathlib import Path

import cv2
import torch

from pht_tok.api import PHTTok, official_settings
from pht_tok.artifacts import write_json
from pht_tok.config import CODEC_MODES, NATIVE_FRAMES, PRECISIONS, PROFILES, QP_RANGE, CodecConfig
from pht_tok.media import IMAGE_TYPES, VideoSpec, read_video
from pht_tok.native.units import NativeSchedule
from pht_tok.timing import timed
from third_party.DCVC.src.utils.common import set_torch_env


def input_clip(location: Path, count: int | None):
    path = location.expanduser().resolve()
    if path.is_dir():
        entries = sorted(item for item in path.iterdir() if item.suffix.lower() in IMAGE_TYPES)
        count = len(entries) if count is None else count
        fps = 30.0
    else:
        if not path.is_file():
            raise ValueError(f"cannot open {path}")
        reader = cv2.VideoCapture(str(path))
        try:
            if not reader.isOpened():
                raise ValueError(f"cannot open {path}")
            count = int(reader.get(cv2.CAP_PROP_FRAME_COUNT)) if count is None else count
            fps = reader.get(cv2.CAP_PROP_FPS)
        finally:
            reader.release()
    if count < 1 or fps <= 0:
        raise ValueError("input needs a positive frame count and frame rate")
    return read_video(VideoSpec(str(path), count)), fps


def run_codec(clip, units, checkpoint, args):
    tx = PHTTok(
        args.backend,
        checkpoint,
        args.device,
        mode=args.mode,
        precision=args.precision,
        profile=args.profile,
        layers=args.layers,
        reference_layers=args.reference_layers,
    )
    rx = PHTTok(
        args.backend,
        checkpoint,
        args.device,
        mode=args.mode,
        precision=args.precision,
        profile=args.profile,
        layers=args.layers,
        reference_layers=args.reference_layers,
    )
    for unit in units:
        encode = partial(tx.encode, qp=args.qp, intra=unit.intra, reset=unit.reset)
        packet, enc = timed(encode, clip[unit.start : unit.start + unit.valid])
        budget = len(packet.data) if args.budget_bytes is None else args.budget_bytes
        payload = packet.prefix(max_bytes=budget)
        required = 1 if (unit.intra or args.mode == "native") else tx.reference_layers
        if len(payload) < packet.prefix_boundaries[required - 1]:
            raise ValueError(f"frame {unit.start} requires {packet.prefix_boundaries[required - 1]} reference bytes")
        result, dec = timed(rx.decode, payload, valid_frames=unit.valid)
        if not result.reference_committed:
            raise RuntimeError("the required reference prefix was not committed")
        yield unit, payload, packet.prefix_boundaries, enc, dec


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=NATIVE_FRAMES, required=True)
    parser.add_argument("--mode", choices=CODEC_MODES, default="progressive")
    parser.add_argument("--precision", choices=PRECISIONS, default="fp16")
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--qp", type=int, choices=QP_RANGE, metavar="0–63", default=32)
    parser.add_argument("--budget-bytes", type=int)
    parser.add_argument(
        "--output", type=Path, default=Path(".build/pht-tok/cli"), help="directory for the physical access units"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--layers", type=int, choices=(8, 16))
    parser.add_argument("--reference-layers", type=int)
    args = parser.parse_args()
    if args.mode == "native" and args.budget_bytes is not None:
        parser.error("--budget-bytes applies to progressive mode")
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    if args.budget_bytes is not None and args.budget_bytes < 0:
        parser.error("--budget-bytes must be nonnegative")
    try:
        CodecConfig(
            args.backend,
            args.layers,
            args.reference_layers,
            args.profile,
            coding_mode=args.mode,
            precision=args.precision,
        )
    except ValueError as error:
        parser.error(str(error))
    return args


@torch.inference_mode()
def main():
    args = arguments()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("the official inference backends require CUDA")
    clip, fps = input_clip(args.input, args.frames)
    settings = official_settings()
    schedule = NativeSchedule(NATIVE_FRAMES[args.backend], reset_interval=settings["reset_interval"])
    units = list(schedule.units(len(clip)))
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        set_torch_env()
        clip = clip.to(device)
        outputs = list(run_codec(clip, units, args.checkpoint, args))
    write_outputs(args, fps, outputs)


def write_outputs(args, fps, outputs):
    args.output.mkdir(parents=True, exist_ok=False)
    suffix = "bin" if args.mode == "native" else "pht"
    ledger = []
    for unit, payload, boundaries, enc, dec in outputs:
        name = f"{unit.start:08d}.{suffix}"
        (args.output / name).write_bytes(payload)
        row = {
            "file": name,
            "start": unit.start,
            "valid_frames": unit.valid,
            "bytes": len(payload),
            "complete_stream_boundaries": boundaries,
        }
        if args.benchmark:
            row.update(encode_ms=enc, decode_ms=dec, capture_wait_ms=(unit.valid - 1) * 1000 / fps)
        ledger.append(row)
    write_json(
        args.output / "units.json",
        {
            "backend": args.backend,
            "mode": args.mode,
            "precision": getattr(args, "precision", "fp16"),
            "fps": fps,
            "units": ledger,
        },
    )
