"""Time stock DCVC-UF LD or HT-S with physically serialized I/P access units."""

import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor

from baselines.dcvc_uf.official import DELAYS, RESET_INTERVAL, NativeNAL, OfficialAssets
from baselines.dcvc_uf.units import NativeSchedule
from common.artifacts import environment, write_json
from common.data import AuditedFrames
from common.inputs import Clip, clip_frames, inputs
from common.integrity import tensor_digest
from common.paths import ROOT
from common.performance import timed


def _run(assets: OfficialAssets, source: Tensor, qps: list[int], repeats: int) -> dict:
    from baselines.dcvc_uf.native import NativeNetworks, restore_native_rgb

    started = perf_counter()
    tx = NativeNetworks(assets)
    rx = NativeNetworks(assets, decoding=True)
    torch.cuda.synchronize()
    load_ms = (perf_counter() - started) * 1000
    units = list(NativeSchedule(DELAYS[assets.variant], reset_interval=RESET_INTERVAL).units(len(source)))
    if len(units) < 2:
        raise ValueError("source must contain at least one I and one P unit")
    if len(qps) not in (1, len(units)):
        raise ValueError("supply one QP or one QP per I/P unit")
    qps = qps * len(units) if len(qps) == 1 else qps
    rounds = []
    ledger = []
    for trial in range(repeats + 1):
        writer, reader = NativeNAL(), NativeNAL()
        encode_ms = decode_ms = 0.0
        torch.cuda.reset_peak_memory_stats()
        for unit, qp in zip(units, qps, strict=True):
            frame, enc_ms = timed(tx.encode, source, unit, qp)
            wire = writer.encode(frame)
            carried = reader.decode(wire, unit.start)
            yuv, dec_ms = timed(rx.decode, carried)
            if len(yuv) != unit.coded:
                raise ValueError("native decoder returned an unexpected number of frames")
            if trial == 0:
                pixels = restore_native_rgb(yuv, unit, *source.shape[-2:])
                ledger.append({
                    "start": unit.start, "valid": unit.valid, "coded": unit.coded,
                    "intra": unit.intra, "qp": carried.info.qp, "bytes": len(wire),
                    "sha256": sha256(wire).hexdigest(), "decoded_sha256": tensor_digest([pixels]),
                })
            encode_ms += enc_ms
            decode_ms += dec_ms
        if trial:
            frames = len(source)
            rounds.append({
                "encode_ms": encode_ms, "decode_ms": decode_ms,
                "encode_fps": 1000 * frames / encode_ms, "decode_fps": 1000 * frames / decode_ms,
                "serial_fps": 1000 * frames / (encode_ms + decode_ms),
                "peak_bytes": torch.cuda.max_memory_allocated(),
            })
    return {"load_ms": load_ms, "physical_bytes": sum(row["bytes"] for row in ledger),
            "units": ledger, "rounds": rounds}


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=tuple(DELAYS))
    parser.add_argument("--weights", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", default="car-roundabout")
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument("--qp", type=int, choices=range(64), nargs="+", default=[32], metavar="0..63")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.frames < 2 or args.repeats < 1:
        parser.error("at least two frames and one timed round are required")

    from third_party.DCVC.src.utils.common import set_torch_env

    reader, plans = inputs()
    clip = _select(reader, plans["validation"], args.scene, args.frames)
    source = torch.stack(clip_frames(reader, clip)).cuda().float().div_(255)
    source = source.contiguous(memory_format=torch.channels_last)
    assets = OfficialAssets.verify(args.weights, args.variant)
    set_torch_env()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = _run(assets, source, args.qp, args.repeats)
    torch.cuda.synchronize()
    write_json(args.output, result | {
        "variant": args.variant, "input": clip.manifest(reader), "dtype": "fp16",
        "pixel_reads": dict(reader.counts), "environment": environment(),
    })


def _select(reader: AuditedFrames, clips: list[Clip], scene: str, frames: int) -> Clip:
    clip = next((row for row in clips if row.video == f"DAVIS2017:{scene}"), None)
    if clip is None or frames > clip.length:
        raise ValueError(f"unknown frozen Validation clip or frame count: {scene}, {frames}")
    selected = Clip(clip.split, clip.video, clip.start, frames)
    selected.manifest(reader)
    return selected


if __name__ == "__main__":
    main()
