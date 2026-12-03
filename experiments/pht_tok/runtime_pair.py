"""Pair archived and current PHT-Tok throughput on identical sealed checkpoint bytes."""

import argparse
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_TAG = "archive/pht-tok-ordered-final"
MEASURES = ("encode_fps", "decode_fps", "serial_fps", "peak_gpu_bytes")


def summarize_pairs(pairs: list[dict]) -> dict:
    from experiments.pht_tok.profile import RUNTIME_TOLERANCE

    report: dict[str, dict] = {}
    for backend in pairs[0]["archive"]:
        samples: dict[str, list[float]] = {metric: [] for metric in MEASURES}
        for pair in pairs:
            old, new = pair["archive"][backend], pair["current"][backend]
            if old["wire_bytes"] != new["wire_bytes"]:
                raise ValueError(f"{backend}: stored weights produced different wire sizes")
            for metric in MEASURES:
                samples[metric].append(new[metric] / old[metric])
        report[backend] = {}
        for metric, ratios in samples.items():
            ratio = median(ratios)
            passed = ratio <= 1 + RUNTIME_TOLERANCE if metric == "peak_gpu_bytes" else ratio >= 1 - RUNTIME_TOLERANCE
            report[backend][metric] = {"median_ratio": ratio, "ratios": ratios, "pass": passed}
    return report


def compute_processes() -> set[int]:
    result = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    )
    return {int(row) for row in result.split()}


def measure_revision(side: str, sources: Path, weights: Path, args, scratch: Path) -> tuple[dict, bool]:
    results = scratch / f"{side}.json"
    env = os.environ | {"PYTHONPATH": os.pathsep.join(map(str, (args.extensions, sources, ROOT)))}
    if compute_processes():
        raise RuntimeError("paired measurement needs the H100 to be idle")
    argv = [sys.executable, str(Path(__file__)), "--peer", str(weights), str(args.uvg), str(results)]
    competing = set()
    with subprocess.Popen(argv, cwd=ROOT, env=env) as process:
        while process.poll() is None:
            competing.update(compute_processes() - {process.pid})
            sleep(0.25)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, argv)
    return json.loads(results.read_bytes()), bool(competing)


def prepare_archive(scratch: Path, weights: Path) -> tuple[Path, Path]:
    from pht_tok.config import CHECKPOINT_FILENAMES, official_video_filename

    source = scratch / "source"
    source.mkdir()
    with TemporaryDirectory(dir=scratch) as folder:
        snapshot = Path(folder) / "archive.tar"
        subprocess.run(["git", "archive", "-o", str(snapshot), ARCHIVE_TAG, "pht_tok"], cwd=ROOT, check=True)
        with tarfile.open(snapshot) as archive:
            archive.extractall(source, filter="data")
    aliases = scratch / "weights"
    aliases.mkdir()
    for role, name in CHECKPOINT_FILENAMES.items():
        archived = name if role == "image" else official_video_filename(role)
        (aliases / archived).symlink_to((weights / name).resolve(strict=True))
    return source, aliases


def run_pairs(args) -> dict:
    from common.artifacts import write_json

    pairs: list[dict] = []
    discarded = 0
    with TemporaryDirectory(prefix="pht-pairs-") as folder:
        scratch = Path(folder)
        source, aliases = prepare_archive(scratch, args.weights)
        for _ in range(args.pairs * 2):
            order = ("archive", "current") if len(pairs) % 2 == 0 else ("current", "archive")
            pair: dict = {"order": order}
            for side in order:
                checkout, weights = (source, aliases) if side == "archive" else (ROOT, args.weights)
                pair[side], contested = measure_revision(side, checkout, weights, args, scratch)
                if contested:
                    discarded += 1
                    break
            else:
                pairs.append(pair)
                print(f"Accepted uncontended pair {len(pairs)} of {args.pairs}", flush=True)
            if len(pairs) == args.pairs:
                break
    summary = summarize_pairs(pairs) if pairs else {}
    passed = len(pairs) == args.pairs and all(row["pass"] for case in summary.values() for row in case.values())
    archive = subprocess.check_output(["git", "rev-parse", ARCHIVE_TAG], cwd=ROOT, text=True).strip()
    report = {"archive": archive, "valid_pairs": len(pairs), "discarded_attempts": discarded,
              "summary": summary, "pass": passed}
    write_json(args.output, report)
    return report


def peer_throughput(backend: str, weights: Path, rgb) -> dict:
    import torch

    from pht_tok import PHTTok
    from pht_tok.config import NATIVE_FRAMES, RESET_INTERVAL
    from pht_tok.native.units import NativeSchedule

    tx, rx = (PHTTok(backend, weights, layers=8) for _ in range(2))
    units = list(NativeSchedule(NATIVE_FRAMES[backend], reset_interval=RESET_INTERVAL).units(len(rgb)))
    encode = decode = 0.0
    frames = 0
    sizes = []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):
        tx.reset()
        rx.reset()
        for unit in units:
            torch.cuda.synchronize()
            start = perf_counter()
            packet = tx.encode(rgb[unit.start:unit.start + unit.valid], qp=32, intra=unit.intra, reset=unit.reset)
            torch.cuda.synchronize()
            middle = perf_counter()
            received = rx.decode(packet.data)
            torch.cuda.synchronize()
            end = perf_counter()
            if not received.reference_committed:
                raise RuntimeError("a complete access unit failed to commit its reference")
            if unit.start >= 33:
                encode += middle - start
                decode += end - middle
                frames += unit.valid
                sizes.append(len(packet.data))
    return {"encode_fps": frames / encode, "decode_fps": frames / decode, "serial_fps": frames / (encode + decode),
            "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "wire_bytes": sizes}


def peer_cli(weights: Path, uvg: Path, output: Path) -> None:
    import numpy as np
    import torch

    from pht_tok.config import NATIVE_FRAMES
    from third_party.DCVC.src.utils.common import set_torch_env
    from third_party.DCVC.src.utils.transforms import ycbcr2rgb, ycbcr420_to_444_np
    from third_party.DCVC.src.utils.video_reader import YUV420Reader

    if "H100" not in torch.cuda.get_device_name():
        raise RuntimeError("the throughput acceptance reference uses an H100")
    set_torch_env()
    with YUV420Reader(str(uvg), 1920, 1080) as reader:
        frames = np.stack([ycbcr420_to_444_np(*reader.read_one_frame()) for _ in range(129)])
    rgb = ycbcr2rgb(torch.from_numpy(frames).cuda().float() / 255)
    report = {backend: peer_throughput(backend, weights, rgb) for backend in NATIVE_FRAMES}
    output.write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    from common.inputs import published_uvg_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--uvg", type=Path, required=True)
    parser.add_argument("--extensions", type=Path, default=ROOT / ".build/pht-tok/dual/site")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=5)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    args.uvg = published_uvg_path(args.uvg)
    args.weights = args.weights.resolve(strict=True)
    args.extensions = args.extensions.resolve(strict=True)
    if not run_pairs(args)["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--peer":
        peer_cli(*map(Path, sys.argv[2:]))
    else:
        main()
