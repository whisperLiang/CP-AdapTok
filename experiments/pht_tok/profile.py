"""Measure synchronized native throughput, latency, memory and CUDA kernels."""

import argparse
import ctypes
import resource
from pathlib import Path

import torch

from common.artifacts import write_csv, write_json
from common.inputs import json_at
from common.paths import ROOT
from common.performance import distribution, timed
from experiments.pht_tok.replay import FEATURED_CASES, Case, Endpoints, experiment_checkpoint, uvg_source
from pht_tok.config import QP_RANGE
from third_party.DCVC.src.utils.common import set_torch_env

STEADY_START = 33  # I plus four eight-frame P chunks, matched across both backends.


def apply_fragment(session, data):
    session.append_bytes(data)
    session.decode_new_layers()
    session.reconstruct()


def incremental_timing(ep, packet):
    session = ep.rx.begin_chunk()
    previous = 0
    times = []
    for end in packet.prefix_boundaries:
        _, elapsed = timed(apply_fragment, session, packet.data[previous:end])
        times.append(elapsed)
        previous = end
    return sum(times), times[0]


def benchmark_unit(ep, source, unit, qp, incremental):
    mode = ep.case.mode
    if mode is None:
        raw, enc = timed(ep.encode_native, source, unit, qp)
        _, dec = timed(ep.decode_native, unit, raw)
        return len(raw), enc, dec, dec, 0
    packet, enc = timed(ep.encode_progressive, source, unit, qp)
    if incremental:
        dec, first = incremental_timing(ep, packet)
    else:
        _, dec = timed(ep.decode_progressive, packet.data)
        first = dec
    overhead = packet.ledger["header_bytes"] + packet.ledger["layer_header_bytes"]
    return len(packet.data), enc, dec, first, overhead


def kernel_time(ep, source, units, qp):
    from torch.profiler import ProfilerActivity, profile

    ep.reset()
    for unit in units[:5]:
        benchmark_unit(ep, source, unit, qp, False)

    def totals(prof):
        events = [event for event in prof.events() if str(event.device_type).endswith("CUDA")]
        kernels = [event for event in events if not event.name.startswith(("Memcpy", "Memset"))]
        if not kernels:
            return {"kernels": 0, "kernel_sum_ms": None, "status": "CUPTI emitted no kernel events"}
        return {"kernels": len(kernels), "kernel_sum_ms": sum(e.device_time_total for e in kernels) / 1000}

    unit = units[5]
    native = ep.case.mode is None
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as encoding:
        payload = (ep.encode_native if native else ep.encode_progressive)(source, unit, qp)
        torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as decoding:
        if native:
            ep.decode_native(unit, payload)
        else:
            ep.decode_progressive(payload.data)
        torch.cuda.synchronize()
    return {"encode": totals(encoding), "decode": totals(decoding),
            "definition": "CUPTI CUDA kernel-duration sum; overlapping kernels counted individually"}


def runtime_rows(ep, source, units, qp, incremental, repetitions):
    rows = []
    torch.cuda.reset_peak_memory_stats()
    for repeat in range(repetitions):
        ep.reset()
        for unit in units:
            raw, enc, dec, first, meta = benchmark_unit(ep, source, unit, qp, incremental)
            wait = (unit.valid - 1) * 1000 / source.fps
            rows.append({"method": ep.case.name + ("_incremental" if incremental else ""),
                         "repeat": repeat, "start": unit.start, "frames": unit.valid,
                         "intra": unit.intra, "warmup": unit.start < STEADY_START, "wire_bytes": raw,
                         "envelope_bytes": meta, "encode_ms": enc, "decode_ms": dec,
                         "serial_ms": enc + dec, "capture_wait_ms": wait, "first_display_ms": wait + enc + first,
                         "sampled_process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                         "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                         "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()})
    return rows


def summarize_runtime(rows):
    label = rows[0]["method"]
    steady = [r for r in rows if not r["warmup"]]
    frames = sum(r["frames"] for r in steady)
    summary = {"method": label, "frames_after_warmup": frames, "bytes": sum(r["wire_bytes"] for r in steady),
               "envelope_bytes": sum(r["envelope_bytes"] for r in steady),
               "peak_gpu_bytes": max(r["peak_cuda_allocated_bytes"] for r in rows),
               "process_high_water_rss_kib": max(r["sampled_process_peak_rss_kib"] for r in rows)}
    for name in ("encode", "decode", "serial", "capture_wait", "first_display"):
        samples = [r[f"{name}_ms"] for r in steady]
        summary.update(distribution(samples, f"{name}_ms"))
        if name in ("encode", "decode", "serial"):
            summary[f"{name}_fps"] = 1000 * frames / sum(samples)
    return summary


def prefix_latencies(ep: Endpoints, source, units, qp: int) -> list[dict]:
    ep.reset()
    rows = []
    for unit in units:
        packet = ep.encode_progressive(source, unit, qp)
        session = ep.rx.begin_chunk()
        previous = 0
        for stage, end in enumerate(packet.prefix_boundaries, 1):
            session.append_bytes(packet.data[previous:end], offset=previous)
            actual, entropy = timed(session.decode_new_layers)
            if actual != stage:
                raise RuntimeError("complete record did not advance the measured prefix")
            _, render = timed(session.reconstruct)
            rows.append({"start": unit.start, "stage": stage, "prefix_bytes": end,
                         "entropy_ms": entropy, "render_ms": render, "warmup": unit.start < STEADY_START})
            previous = end
    return rows


def api_probe(ep, source, units, qp):
    runtime = ctypes.CDLL(None)
    try:
        start, stop = runtime.pht_count_start, runtime.pht_count_stop
    except AttributeError:
        return {"status": "UNAVAILABLE", "reason": "CUDA runtime counter library was not preloaded"}
    names = ("cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaEventSynchronize",
             "cudaMemcpy", "cudaMemcpyAsync", "cudaGraphLaunch")
    counts = (ctypes.c_uint64 * len(names))()
    start.restype = stop.restype = None
    ep.reset()
    for unit in units[:5]:
        benchmark_unit(ep, source, unit, qp, False)
    torch.cuda.synchronize()
    start()
    try:
        benchmark_unit(ep, source, units[5], qp, False)
    finally:
        stop(counts)
    return dict(zip(names, counts, strict=True)) | {"includes_measurement_synchronizes": True}


def runtime_suite(base_weights: Path, ckpt_root: Path, uvg: Path, output: Path,
                  repetitions: int, qp: int, *, diagnostics: bool = False) -> None:
    source = uvg_source(uvg, 129)
    specs = [(f"native_{backend}", base_weights, Case(backend)) for backend in ("hts", "ld")]
    specs.extend((f"{label}_{backend}_L{layers}", experiment_checkpoint(label, backend, base_weights, ckpt_root),
                  Case.progressive(backend, layers)) for label, backend, layers in (
        *(("a0", backend, layers) for backend in ("hts", "ld") for layers in (8, 16)), *FEATURED_CASES,
    ))
    details, metrics = [], []
    prefixes: list[dict] = []
    profiles = {}
    for name, weights, case in specs:
        ep, load_ms = timed(Endpoints, weights, case)
        units = case.units(len(source.rgb))
        for increment in (False, True) if case.mode is not None else (False,):
            method = name + ("_incremental" if increment else "")
            rows = [row | {"method": method} for row in runtime_rows(ep, source, units, qp, increment, repetitions)]
            details.extend(rows)
            metrics.append(summarize_runtime(rows) | {"model_load_ms": load_ms, "cold_first_ms": rows[0]["first_display_ms"]})
        if diagnostics:
            profiles[name] = {"kernels": kernel_time(ep, source, units, qp), "cuda_api": api_probe(ep, source, units, qp)}
        if case.mode is not None:
            prefixes.extend(row | {"method": name} for row in prefix_latencies(ep, source, units, qp))
        print(name, flush=True)
        ep.reset()
        del ep

    historic = json_at(ROOT / "configs/pht_tok/historical_runtime.json")
    write_csv(output / "throughput.csv", metrics + historic["metrics"])
    write_csv(output / "latency.csv", details)
    write_csv(output / "prefix_latency.csv", prefixes)
    write_json(output / "runtime_diagnostics.json", {
        "resolution": [1080, 1920], "capture_fps": source.fps, "qp": qp, "repetitions": repetitions,
        "first_steady_frame": STEADY_START, "gpu_kernel_profile": profiles,
        "timing": "CUDA-synchronized wall time, preloaded input, batch 1. Prefix breakdown is a separate run.",
    })


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-weights", type=Path, required=True)
    parser.add_argument("--ckpt-root", type=Path, required=True)
    parser.add_argument("--uvg", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qp", type=int, choices=QP_RANGE, default=32)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--diagnostics", action="store_true", help="profile kernel durations and optional CUDA API counters")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    set_torch_env()
    with torch.cuda.stream(torch.cuda.Stream()):
        runtime_suite(args.base_weights, args.ckpt_root, args.uvg, args.output, args.repetitions, args.qp,
                      diagnostics=args.diagnostics)


if __name__ == "__main__":
    main()
