"""Probe native 1080p deployment and checkpoint initialization through the public API."""

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from pht_tok import PHTTok, api, codec, config
from pht_tok.codec import MissingReference

timed: Callable
try:
    from pht_tok.timing import timed as production_timed

    timed = production_timed
except ModuleNotFoundError as error:
    if error.name != "pht_tok.timing":
        raise
    from common.performance import timed as archive_timed

    timed = archive_timed

STARTED = perf_counter()

CASES = (
    ("a3", "psnr", "ld", 8), ("a3", "psnr", "ld", 16),
    ("a3", "psnr", "hts", 8), ("a3", "psnr", "hts", 16),
    ("a4", "perceptual", "ld", 8), ("a4", "perceptual", "hts", 8),
)


def digest(value):
    array = value.detach().contiguous().cpu().numpy()
    return {"shape": list(array.shape), "dtype": str(array.dtype),
            "sha256": hashlib.sha256(memoryview(array).cast("B")).hexdigest()}


def expect_error(call, error_type, message):
    try:
        call()
    except error_type as error:
        if message not in str(error):
            raise
    else:
        raise AssertionError(f"expected {error_type.__name__}: {message}")


def receive_prefixes(rx, packet, commit_stage, valid):
    rows = []
    previous = 0
    for stage, stop in enumerate(packet.prefix_boundaries, 1):
        prefix = packet.prefix(max_bytes=stop)
        assert prefix == packet.data[:stop]
        cut = (previous + stop) // 2
        partial = prefix[previous:cut]
        first = rx.decode(partial, new_unit=stage == 1, offset=previous)
        repeated = rx.decode(partial, new_unit=False, offset=previous)
        assert first.stage == repeated.stage == stage - 1
        result = rx.decode(prefix[cut:], new_unit=False, offset=cut)
        assert result.stage == stage and result.consumed_bytes == stop
        assert result.reference_committed == (stage >= commit_stage)
        assert result.frames is not None and list(result.frames.shape) == [valid, 3, 1080, 1920]
        rows.append({"bytes": stop, "sha256": hashlib.sha256(prefix).hexdigest(),
                     "display": digest(result.frames), "reference_committed": result.reference_committed})
        previous = stop
    return rows


def reference_digest(tx, rx):
    assert tx.tx is not None and rx.rx is not None
    sent, received = tx.tx.adapter.reference, rx.rx.adapter.reference
    assert sent is not None and received is not None
    expected = sent.digest()
    assert received.digest() == expected
    return expected


def recover(tx, rx, video, delay):
    layers = tx.reference_layers
    lost = tx.encode(video[1:1 + delay], qp=32)
    partial = rx.decode(lost.prefix(max_bytes=lost.prefix_boundaries[layers - 1] - 1))
    assert partial.stage == layers - 1 and not partial.reference_committed
    following = tx.encode(video[1 + delay:1 + 2 * delay], qp=48)
    expect_error(lambda: rx.decode(following.data), MissingReference, "reference")
    intra = tx.encode(video[-1:], qp=16, intra=True)
    reset = rx.decode(intra.data)
    assert reset.reference_committed and reset.frames is not None
    assert reset.stage == 1 and reset.consumed_bytes == len(intra.data)
    return {"denied_stage": partial.stage, "lost_bytes": len(lost.data),
            "i_bytes": len(intra.data), "i_sha256": hashlib.sha256(intra.data).hexdigest(),
            "display": digest(reset.frames), "reference": reference_digest(tx, rx)}


def probe_case(weights, video, backend, profile, layers):
    tx = PHTTok(backend, weights, profile=profile, layers=layers)
    rx = PHTTok(backend, weights, profile=profile, layers=layers)
    delay = config.NATIVE_FRAMES[backend]
    assert tx.model_id == rx.model_id
    records = []
    last = 1 + delay + max(1, delay - 1)
    for index, (start, stop) in enumerate(((0, 1), (1, 1 + delay), (1 + delay, last))):
        first = index == 0
        packet = tx.encode(video[start:stop], qp=(16, 32, 63)[index])
        if first:
            expect_error(lambda: rx.decode(b"bad!" + packet.data[4:]), ValueError, "checksum")
        rows = receive_prefixes(rx, packet, 1 if first else tx.reference_layers, stop - start)
        records.append({"start": start, "frames": stop - start, "ledger": packet.ledger,
                        "prefixes": rows, "reference": reference_digest(tx, rx)})
    recovery = recover(tx, rx, video, delay)
    enc, dec = [], []
    for _ in range(3):
        packet, enc_ms = timed(lambda: tx.encode(video[1:1 + delay], qp=32))
        result, dec_ms = timed(rx.decode, packet.data)
        assert result.reference_committed and result.frames is not None
        enc.append(enc_ms)
        dec.append(dec_ms)
    reference_digest(tx, rx)
    return {"model_id": tx.model_id.hex(), "units": records, "recovery": recovery}, {
        "encode_ms": enc, "decode_ms": dec, "frames_per_unit": delay,
    }


def deployment(args, video):
    results, runtime = {}, {}
    for label, profile, backend, layers in CASES:
        case = f"{label}_{backend}_L{layers}"
        results[case], runtime[case] = probe_case(args.checkpoints / label, video, backend, profile, layers)
        print(case, flush=True)
    for backend in ("ld", "hts"):
        expect_error(lambda: PHTTok(backend, args.checkpoints / "a3", profile="perceptual"),
                     ValueError, "SHA256 mismatch")
    expect_error(lambda: PHTTok("ld", args.output.parent / "missing-bundle", profile="psnr"),
                 ValueError, "checkpoint is missing")
    modules = {name: str(origin) for name, module in sys.modules.items()
               if (origin := getattr(module, "__file__", None))}
    libraries = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                        if "/" in line and ".so" in line.split()[-1]})
    return {"input": digest(video), "cases": results, "performance_smoke": runtime,
            "modules": modules, "libraries": libraries}


def timed_function(function: Callable, key: str, timings: dict) -> Callable:
    @wraps(function)
    def measure(*args, **kwargs):
        start = perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            timings[key] += (perf_counter() - start) * 1000
    return measure


class TimedHash:
    def __init__(self, digest, key: str, timings: dict):
        self.digest = timed_function(digest.digest, key, timings)
        self.hexdigest = timed_function(digest.hexdigest, key, timings)
        self.update = timed_function(digest.update, key, timings)


def initialization(args, video):
    timings: dict[str, float] = defaultdict(float)
    backend, profile = args.backend, args.profile
    weights = args.checkpoints / ("a3" if profile == "psnr" else "a4")
    if args.cool_cache:
        for name in ("cvpr2026_image.pth.tar", f"cvpr2026_video_{backend}.pth.tar"):
            with (weights / name).open("rb") as stream:
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

    config.profile_hashes = timed_function(config.profile_hashes, "profile_ms", timings)
    initial_functions = [(config, "sha256"), (codec, "sha256"), (hashlib, "sha256")]
    original = [(module, name, getattr(module, name)) for module, name in initial_functions if hasattr(module, name)]
    sha256 = hashlib.sha256

    def hash_state(initial=b"", **kwargs):
        key = "model_id_compute_ms" if initial.startswith(b"PHT") else "integrity_compute_ms"
        start = perf_counter()
        state = sha256(initial, **kwargs)
        timings[key] += (perf_counter() - start) * 1000
        return TimedHash(state, key, timings)

    for module, name, _ in original:
        setattr(module, name, hash_state)
    started = perf_counter()
    try:
        endpoint = PHTTok(backend, weights, profile=profile)
    finally:
        for module, name, function in original:
            setattr(module, name, function)
    timings["endpoint_init_ms"] = (perf_counter() - started) * 1000

    build = api.NativeNetworks

    def build_timed(*args, **kwargs):
        model, duration = timed(build, *args, **kwargs)
        timings["model_load_ms"] += duration
        return model

    api.NativeNetworks = build_timed
    if args.role != "receiver":
        packet, duration = timed(lambda: endpoint.encode(video[:1], qp=32))
        timings["first_encode_ms"] = duration
        payload = packet.data
        if args.packet is not None:
            args.packet.write_bytes(payload)
    else:
        payload = args.packet.read_bytes()
    if args.role != "sender":
        result, duration = timed(endpoint.decode, payload)
        assert result.reference_committed
        timings["first_decode_ms"] = duration
    return {"model_id": endpoint.model_id.hex(), "timings_ms": timings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("deployment", "initialization"))
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("ld", "hts"))
    parser.add_argument("--profile", choices=("psnr", "perceptual"))
    parser.add_argument("--role", choices=("sender", "receiver", "both"), default="both")
    parser.add_argument("--packet", type=Path)
    parser.add_argument("--cool-cache", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    video = torch.from_numpy(np.load(args.rgb))
    if video.dtype != torch.uint8 or tuple(video.shape[1:]) != (3, 1080, 1920) or len(video) < 18:
        parser.error("provide at least 18 uint8 native RGB frames in T,C,H,W order")
    torch.cuda.init()
    startup_ms = (perf_counter() - STARTED) * 1000
    if args.check == "initialization":
        if not (args.backend and args.profile) or (args.role == "receiver" and args.packet is None):
            parser.error("initialization needs a backend and a profile; a receiver needs an I-frame packet")
        report = initialization(args, video) | {"startup_ms": startup_ms}
    else:
        report = deployment(args, video)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
