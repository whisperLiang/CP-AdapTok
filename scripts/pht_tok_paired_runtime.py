"""Run alternating same-H100 pairs and discard any pair with GPU competition."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

from scipy.stats import wilcoxon


def gpu_processes(device: str) -> set[int]:
    output = subprocess.check_output(
        ["nvidia-smi", "-i", device, "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    )
    return {int(line) for line in output.splitlines() if line.strip()}


def wait_for_idle(device: str, deadline: float) -> None:
    while gpu_processes(device):
        if time.monotonic() >= deadline:
            raise RuntimeError("H100 is occupied by another compute process")
        time.sleep(1)


def measure(args, root: Path, site: Path, output: Path) -> tuple[dict, bool]:
    output.mkdir(parents=True, exist_ok=True)
    probe = Path(__file__).resolve().with_name("pht_tok_acceptance.py")
    env = os.environ | {"PYTHONPATH": os.pathsep.join((str(site), str(root))),
                        "CUDA_VISIBLE_DEVICES": args.device}
    command = [sys.executable, str(probe), "runtime", "--checkpoints", str(args.checkpoints),
               "--uvg", str(args.uvg), "--output", str(output), "--repetitions", str(args.repetitions)]
    competing = set()
    with (output / "runtime.log").open("w") as log:
        with subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT) as process:
            while process.poll() is None:
                competing.update(gpu_processes(args.device) - {process.pid})
                time.sleep(0.5)
            if process.returncode:
                raise RuntimeError(f"benchmark failed, see {output / 'runtime.log'}")
    competing.update(gpu_processes(args.device))
    if competing:
        (output / "gpu_competition.json").write_text(json.dumps(sorted(competing)) + "\n")
    return json.loads((output / "runtime.json").read_text()), not competing


def summary(pairs: list[dict]) -> dict:
    result = {}
    for case in pairs[0]["before"]:
        metrics = {}
        for key in ("encode_fps", "decode_fps", "serial_fps", "encode_ms_p50", "decode_ms_p50", "serial_ms_p50",
                    "encode_ms_p95", "decode_ms_p95", "serial_ms_p95", "first_display_ms_p95", "peak_gpu_bytes"):
            before = [pair["before"][case][key] for pair in pairs]
            after = [pair["after"][case][key] for pair in pairs]
            ratios = [candidate / baseline for baseline, candidate in zip(before, after, strict=True)]
            ratio = median(ratios)
            row = {"before_samples": before, "after_samples": after, "before_median": median(before),
                   "after_median": median(after), "median_paired_ratio": ratio,
                   "paired_ratio_mad": median(abs(r - ratio) for r in ratios)}
            if key.endswith("_fps"):
                row["gate_pass"] = ratio >= 0.97 and (key == "serial_fps" or median(after) > 30)
            elif key.endswith("_p95"):
                excess = [r - 1.03 for r in ratios]
                pvalue = 1.0 if not any(excess) else float(wilcoxon(excess, alternative="greater").pvalue)
                row.update({"one_sided_p_over_3pct": pvalue, "gate_pass": pvalue >= 0.05})
            elif key == "peak_gpu_bytes":
                row["gate_pass"] = ratio <= 1.03
            metrics[key] = row
        result[case] = metrics
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for side in ("before", "after"):
        parser.add_argument(f"--{side}", type=Path, required=True)
        parser.add_argument(f"--{side}-site", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--uvg", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--lock", type=Path, required=True, help="shared host GPU scheduling lock")
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--wait-seconds", type=float, default=3600)
    args = parser.parse_args()

    if args.pairs < 5 or args.repetitions < 1:
        parser.error("at least five pairs and positive repetitions are required")
    device_info = subprocess.check_output(
        ["nvidia-smi", "-i", args.device, "--query-gpu=name,uuid,driver_version",
         "--format=csv,noheader"], text=True
    ).strip()
    if "H100" not in device_info:
        parser.error("formal runtime acceptance requires an H100")
    deadline = time.monotonic() + args.wait_seconds
    args.output.mkdir(parents=True, exist_ok=True)
    attempts = 0
    pairs: list[dict] = []
    while len(pairs) < args.pairs:
        if time.monotonic() >= deadline:
            raise RuntimeError(f"only {len(pairs)} uncontended pairs completed")
        wait_for_idle(args.device, deadline)
        with args.lock.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(1)
                continue
            if gpu_processes(args.device):
                continue
            attempts += 1
            order = ("before", "after") if len(pairs) % 2 == 0 else ("after", "before")
            rows: dict = {"order": order, "attempt": attempts}
            for side in order:
                output = args.output / f"attempt_{attempts}" / side
                rows[side], idle = measure(args, getattr(args, side), getattr(args, f"{side}_site"), output)
                if not idle:
                    print(f"Discarded pair {attempts} due to concurrent GPU use", flush=True)
                    break
            else:
                pairs.append(rows)
                print(f"Accepted uncontended pair {len(pairs)} of {args.pairs}", flush=True)
            (args.output / "pairs.json").write_text(json.dumps(pairs, indent=2) + "\n")
    metrics = summary(pairs)
    passed = all(row.get("gate_pass", True) for case in metrics.values() for row in case.values())
    (args.output / "summary.json").write_text(json.dumps({
        "device": device_info, "valid_pairs": len(pairs), "discarded_pairs": attempts - len(pairs),
        "repetitions_per_revision": args.repetitions, "metrics": metrics, "pass": passed,
    }, indent=2) + "\n")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
