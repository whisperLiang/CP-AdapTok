"""Exercise separate PHT-Tok endpoints from an installed wheel."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

from pht_tok import PHTTok
from pht_tok.artifacts import write_json
from pht_tok.codec import MissingReference
from pht_tok.config import NATIVE_FRAMES, PRECISIONS
from pht_tok.timing import timed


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


def probe_case(weights, video, backend, layers, precision):
    tx, rx = (PHTTok(backend, weights, layers=layers, precision=precision) for _ in range(2))
    delay = NATIVE_FRAMES[backend]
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


def deployment(weights: Path, video, precision: str):
    results, runtime = {}, {}
    for backend in NATIVE_FRAMES:
        for layers in (8, 16):
            case = f"{backend}_L{layers}"
            results[case], runtime[case] = probe_case(weights, video, backend, layers, precision)
            print(case, flush=True)
    expect_error(lambda: PHTTok("ld", weights / "missing-bundle"), ValueError, "checkpoint file is missing")
    modules = {name: str(origin) for name, module in sys.modules.items()
               if (origin := getattr(module, "__file__", None))}
    libraries = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                        if "/" in line and ".so" in line.split()[-1]})
    return {"input": digest(video), "cases": results, "performance_smoke": runtime,
            "modules": modules, "libraries": libraries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--precision", choices=PRECISIONS, default="fp16")
    args = parser.parse_args()
    torch.set_num_threads(4)
    video = torch.from_numpy(np.load(args.rgb, allow_pickle=False))
    if video.dtype != torch.uint8 or tuple(video.shape[1:]) != (3, 1080, 1920) or len(video) < 18:
        parser.error("provide at least 18 uint8 native RGB frames in T,C,H,W order")
    report = deployment(args.weights, video, args.precision)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
