"""Verify DREC CUDA operators and bit-exact PHT-Tok peers."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pht_tok import Chunk, PHTTok
from pht_tok.artifacts import write_json
from pht_tok.codec import flat_nhwc
from pht_tok.config import NATIVE_FRAMES, QP_RANGE
from pht_tok.drec.tables import scale_lut_u8, wsilu_lut_q2_13
from pht_tok.integrity import tensor_digest
from pht_tok.native.units import NativeSchedule
from third_party.DCVC.src.utils.common import set_torch_env


def _saturate_i16(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -32768, 32767).astype(np.int16)


def _rne_vec(val: np.ndarray, shift: np.ndarray | int) -> np.ndarray:
    v = np.asarray(val, dtype=np.int64)
    s = np.asarray(shift, dtype=np.int64)
    pos = np.maximum(s, 1)
    q = v >> pos
    half = np.int64(1) << (pos - 1)
    rem = v & ((np.int64(1) << pos) - 1)
    round_up = (rem > half) | ((rem == half) & ((q & 1) != 0))
    shifted = q + round_up.astype(np.int64)
    return np.where(s <= 0, v << np.maximum(-s, 0), shifted)


def _cpu_conv1x1(
    x_nhwc: np.ndarray,
    w_hi: np.ndarray,
    w_lo: np.ndarray,
    bias_i64: np.ndarray,
    shift_out: np.ndarray,
    shift_q13: np.ndarray,
    b_out: int,
    epilogue: int,
    wsilu_lut: np.ndarray,
    sc1: np.ndarray | None = None,
    b_sc1: int = 0,
    sc2: np.ndarray | None = None,
    b_sc2: int = 0,
    quant: np.ndarray | None = None,
    b_q_shift: int = 0,
) -> np.ndarray:
    x_i32 = x_nhwc.astype(np.int32)
    x_hi = np.floor_divide(x_i32 + 128, 256)
    x_lo = x_i32 - (x_hi * 256)
    w_full = w_hi.astype(np.int64) * 256 + w_lo.astype(np.int64)
    x_full = (x_hi * 256 + x_lo).astype(np.int64)
    assert np.array_equal(x_full, x_nhwc.astype(np.int64))
    acc = np.einsum("nhwc,oc->nhwo", x_full, w_full) + bias_i64.reshape(1, 1, 1, -1)

    def _eval_wsilu(a: np.ndarray, sq: np.ndarray, so: np.ndarray) -> np.ndarray:
        u_q13 = _rne_vec(a, sq)
        idx = np.clip(u_q13, -32768, 32767) + 32768
        w_q13 = wsilu_lut[idx].astype(np.int64)
        mid = _rne_vec(w_q13, 13 - b_out) if b_out <= 13 else np.clip(w_q13 << (b_out - 13), -32768, 32767)
        hi = np.clip(_rne_vec(a, so), -32768, 32767)
        return np.where(u_q13 <= -32768, 0, np.where(u_q13 >= 32767, hi, mid))

    if epilogue == 0:
        return _saturate_i16(_rne_vec(acc, shift_out.reshape(1, 1, 1, -1)))
    if epilogue == 1:
        return _saturate_i16(_eval_wsilu(acc, shift_q13.reshape(1, 1, 1, -1), shift_out.reshape(1, 1, 1, -1)))
    if epilogue == 2:
        w = _eval_wsilu(acc, shift_q13.reshape(1, 1, 1, -1), shift_out.reshape(1, 1, 1, -1))
        return _saturate_i16(w.reshape(w.shape[0], w.shape[1], w.shape[2], -1, 4).sum(axis=-1))
    if epilogue == 3:
        assert sc1 is not None
        return _saturate_i16(_rne_vec(acc, shift_out.reshape(1, 1, 1, -1)) + _rne_vec(sc1.astype(np.int64), b_sc1 - b_out))
    if epilogue == 4:
        assert sc1 is not None and sc2 is not None
        base = _rne_vec(acc, shift_out.reshape(1, 1, 1, -1))
        return _saturate_i16(base + _rne_vec(sc1.astype(np.int64), b_sc1 - b_out) + _rne_vec(sc2.astype(np.int64), b_sc2 - b_out))
    if epilogue == 5:
        assert quant is not None
        prod = _rne_vec(acc, shift_out.reshape(1, 1, 1, -1)) * quant.astype(np.int64).reshape(1, 1, 1, -1)
        return _saturate_i16(_rne_vec(prod, b_q_shift))
    if epilogue == 6:
        assert sc1 is not None and quant is not None
        base = _rne_vec(acc, shift_out.reshape(1, 1, 1, -1)) + _rne_vec(sc1.astype(np.int64), b_sc1 - b_out)
        return _saturate_i16(_rne_vec(base * quant.astype(np.int64).reshape(1, 1, 1, -1), b_q_shift))
    raise ValueError(f"Unsupported epilogue: {epilogue}")


def _cpu_d3x3(x_nhwc: np.ndarray, w_hwc: np.ndarray, shift: np.ndarray) -> np.ndarray:
    n, h, w, c = x_nhwc.shape
    pad = np.pad(x_nhwc.astype(np.int64), ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
    acc = np.zeros((n, h, w, c), dtype=np.int64)
    w_i64 = w_hwc.astype(np.int64)
    for kh in range(3):
        for kw in range(3):
            acc += pad[:, kh : kh + h, kw : kw + w, :] * w_i64[kh, kw].reshape(1, 1, 1, c)
    return _saturate_i16(_rne_vec(acc, shift.reshape(1, 1, 1, c)))


def _to_nhwc_cuda(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last).cuda()


def _from_nhwc_cuda(t: torch.Tensor) -> np.ndarray:
    return t.cpu().permute(0, 2, 3, 1).contiguous().numpy()


def verify_operators() -> dict[str, Any]:
    import inference_extensions_cuda as ext

    lut_w = wsilu_lut_q2_13()
    lut_s = scale_lut_u8(10)
    ext.drec_set_wsilu_lut(torch.from_numpy(lut_w.copy()).cuda())
    ext.drec_set_scale_lut(10, torch.from_numpy(lut_s.copy()).cuda())

    rng = np.random.default_rng(20261201)
    hasher = hashlib.sha256()
    cases = 0

    for epilogue in range(7):
        for sliced in (False, True):
            h, w_dim = (17, 19) if sliced else (32, 40)
            cin = 96 if sliced else 64
            cout = 256 if epilogue == 2 else 64
            c_real_out = cout // 4 if epilogue == 2 else cout
            b_out = 10

            if sliced:
                x_parent = rng.integers(-12000, 12000, size=(1, h, w_dim, cin + 64), dtype=np.int16)
                x_np = x_parent[..., 32 : 32 + cin].copy()
                x_t = _to_nhwc_cuda(x_parent)[:, 32 : 32 + cin, :, :]
            else:
                x_np = rng.integers(-12000, 12000, size=(1, h, w_dim, cin), dtype=np.int16)
                x_t = _to_nhwc_cuda(x_np)

            w_hi_np = rng.integers(-127, 127, size=(cout, cin), dtype=np.int8)
            w_lo_np = rng.integers(0, 256, size=(cout, cin), dtype=np.uint8)
            bias_np = rng.integers(-10_000_000, 10_000_000, size=(cout,), dtype=np.int64)
            shift_out_np = rng.integers(14, 19, size=(cout,), dtype=np.int8)
            shift_q13_np = rng.integers(12, 16, size=(cout,), dtype=np.int8)

            sc1_np = rng.integers(-6000, 6000, size=(1, h, w_dim, c_real_out), dtype=np.int16) if epilogue in (3, 4, 6) else None
            sc2_np = rng.integers(-6000, 6000, size=(1, h, w_dim, c_real_out), dtype=np.int16) if epilogue == 4 else None
            quant_np = rng.integers(500, 8000, size=(c_real_out,), dtype=np.int16) if epilogue in (5, 6) else None
            b_sc1 = 9 if sliced else 11
            b_sc2, b_q_shift = 10, 12

            sc1_t = _to_nhwc_cuda(sc1_np) if sc1_np is not None else None
            sc2_t = _to_nhwc_cuda(sc2_np) if sc2_np is not None else None
            quant_t = torch.from_numpy(quant_np).cuda() if quant_np is not None else None

            if sliced:
                out_parent = torch.zeros((1, c_real_out + 64, h, w_dim), dtype=torch.int16, device="cuda").to(memory_format=torch.channels_last)
                out_t = out_parent[:, 32 : 32 + c_real_out, :, :]
            else:
                out_t = torch.empty((1, c_real_out, h, w_dim), dtype=torch.int16, device="cuda").to(memory_format=torch.channels_last)

            ext.drec_conv1x1(
                x_t, torch.from_numpy(w_hi_np).cuda(), torch.from_numpy(w_lo_np).cuda(),
                torch.from_numpy(bias_np).cuda(), torch.from_numpy(shift_out_np).cuda(),
                torch.from_numpy(shift_q13_np).cuda(), b_out, epilogue,
                sc1_t, b_sc1, sc2_t, b_sc2, quant_t, b_q_shift, out_t,
            )
            torch.cuda.synchronize()
            got = _from_nhwc_cuda(out_t)
            ref = _cpu_conv1x1(
                x_np, w_hi_np, w_lo_np, bias_np, shift_out_np, shift_q13_np, b_out, epilogue, lut_w,
                sc1=sc1_np, b_sc1=b_sc1, sc2=sc2_np, b_sc2=b_sc2, quant=quant_np, b_q_shift=b_q_shift,
            )
            mismatches = int(np.count_nonzero(got != ref))
            if mismatches != 0:
                raise AssertionError(f"drec_conv1x1 epilogue={epilogue} sliced={sliced}: {mismatches} mismatches")
            hasher.update(got.tobytes())
            cases += 1

    for sliced in (False, True):
        h, w_dim, c = (23, 29, 96) if sliced else (32, 40, 128)
        if sliced:
            x_parent = rng.integers(-10000, 10000, size=(1, h, w_dim, c + 64), dtype=np.int16)
            x_np = x_parent[..., 32 : 32 + c].copy()
            x_t = _to_nhwc_cuda(x_parent)[:, 32 : 32 + c, :, :]
            out_parent = torch.zeros((1, c + 64, h, w_dim), dtype=torch.int16, device="cuda").to(memory_format=torch.channels_last)
            out_t = out_parent[:, 32 : 32 + c, :, :]
        else:
            x_np = rng.integers(-10000, 10000, size=(1, h, w_dim, c), dtype=np.int16)
            x_t = _to_nhwc_cuda(x_np)
            out_t = torch.empty((1, c, h, w_dim), dtype=torch.int16, device="cuda").to(memory_format=torch.channels_last)
        w_np = rng.integers(-20000, 20000, size=(3, 3, c), dtype=np.int16)
        shift_np = rng.integers(12, 16, size=(c,), dtype=np.int8)
        ext.drec_d3x3(x_t, torch.from_numpy(w_np).cuda(), torch.from_numpy(shift_np).cuda(), out_t)
        torch.cuda.synchronize()
        got = _from_nhwc_cuda(out_t)
        ref = _cpu_d3x3(x_np, w_np, shift_np)
        mismatches = int(np.count_nonzero(got != ref))
        if mismatches != 0:
            raise AssertionError(f"drec_d3x3 sliced={sliced}: {mismatches} mismatches")
        hasher.update(got.tobytes())
        cases += 1

    return {
        "device": torch.cuda.get_device_name(0),
        "cases": cases,
        "mismatches": 0,
        "sha256": hasher.hexdigest(),
    }


def encoded_symbols(tx: PHTTok) -> tuple[torch.Tensor, torch.Tensor]:
    assert tx.tx is not None
    z, y, _, keep = tx.tx.adapter.proxy.pht_symbols(True)
    return z, flat_nhwc(y) * keep


def decoded_symbols(rx: PHTTok) -> tuple[torch.Tensor, torch.Tensor]:
    assert rx.rx is not None and rx.rx.session is not None
    z = rx.rx.adapter.proxy.pht_symbols(False)[0]
    return z, flat_nhwc(rx.rx.session.residuals())


def fragment_decode(receiver: PHTTok, packet: Chunk, anchor: int, reference: str):
    previous = 0
    for stage, end in enumerate(packet.prefix_boundaries, 1):
        incomplete = receiver.decode(packet.data[previous:end - 1], new_unit=stage == 1, offset=previous, render=False)
        if incomplete.stage != stage - 1:
            raise AssertionError("incomplete entropy record advanced a DREC stage")
        result = receiver.decode(packet.data[end - 1:end], new_unit=False, offset=end - 1,
                                 render=end == len(packet.data))
        if result.stage != stage or result.reference_committed != (stage >= anchor):
            raise AssertionError("unexpected DREC prefix transition")
        if stage >= anchor and receiver.rx_reference_digest() != reference:
            raise AssertionError("DREC refinement changed the committed reference")
        previous = end
    return result


def assert_symbols(tx: PHTTok, repeat: PHTTok, rx: PHTTok, incremental: PHTTok) -> str:
    z, y = encoded_symbols(tx)
    for other_z, other_y in (encoded_symbols(repeat), decoded_symbols(rx), decoded_symbols(incremental)):
        torch.testing.assert_close(z, other_z, atol=0, rtol=0)
        torch.testing.assert_close(y, other_y, atol=0, rtol=0)
    return tensor_digest([z, y])


@torch.inference_mode()
def verify_stream(weights: Path, backend: str, video: torch.Tensor, layers: int, qp: int) -> dict:
    tx, repeat, rx, incremental = (PHTTok(backend, weights, precision="drec", layers=layers) for _ in range(4))
    streams = hashlib.sha256()
    symbols = hashlib.sha256()
    references = hashlib.sha256()
    interval = 2 * NATIVE_FRAMES[backend]
    schedule = NativeSchedule(NATIVE_FRAMES[backend], gop_frames=1 + interval, reset_interval=interval)
    quantizers = (qp, min(63, qp + 16), max(0, qp - 16), 0, 63)
    units = 0
    for unit in schedule.units(len(video)):
        frames = video[unit.start:unit.start + unit.valid]
        quantizer = quantizers[units % len(quantizers)]
        packet = tx.encode(frames, qp=quantizer, intra=unit.intra, reset=unit.reset)
        duplicate = repeat.encode(frames, qp=quantizer, intra=unit.intra, reset=unit.reset)
        if packet.data != duplicate.data or packet.prefix_boundaries != duplicate.prefix_boundaries:
            raise AssertionError(f"{backend} sessions emitted different access units")
        anchor = 1 if unit.intra else tx.reference_layers
        reference = tx.tx_reference_digest()
        complete = rx.decode(packet.data)
        fragmented = fragment_decode(incremental, packet, anchor, reference)
        assert complete.frames is not None and fragmented.frames is not None
        torch.testing.assert_close(complete.frames, fragmented.frames, atol=0, rtol=0)
        if len({reference, repeat.tx_reference_digest(), rx.rx_reference_digest(),
                incremental.rx_reference_digest()}) != 1:
            raise AssertionError(f"{backend} reference drift")
        if not unit.intra:
            symbols.update(bytes.fromhex(assert_symbols(tx, repeat, rx, incremental)))
        streams.update(packet.data)
        references.update(reference.encode())
        units += 1
    return {"units": units, "layers": layers, "references_match": True, "symbols_match": True,
            "wire_sha256": streams.hexdigest(), "symbols_sha256": symbols.hexdigest(),
            "reference_sha256": references.hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ops", action="store_true", help="run only the operator gate")
    parser.add_argument("--weights", type=Path, help="run the peer gate on a sealed checkpoint bundle")
    parser.add_argument("--layers", type=int, choices=(8, 16), default=8)
    parser.add_argument("--qp", type=int, choices=QP_RANGE, default=32)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("DREC verification requires CUDA")
    out: dict[str, Any] = {"ops": verify_operators()}
    print("DREC operators passed", flush=True)
    if args.weights is not None and not args.ops:
        set_torch_env()
        video = torch.randint(0, 256, (35, 3, 80, 96), dtype=torch.uint8, generator=torch.Generator().manual_seed(2026))
        out["peers"] = {}
        for backend in NATIVE_FRAMES:
            out["peers"][backend] = verify_stream(args.weights, backend, video, args.layers, args.qp)
            print(f"DREC {backend}/{args.layers} peers passed", flush=True)
    if args.output is not None:
        write_json(args.output, out)
    else:
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
