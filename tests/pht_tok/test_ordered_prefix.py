import os
from pathlib import Path

import numpy as np
import pytest
import torch

from pht_tok.api import PHTTok
from pht_tok.bitstream import Mode
from pht_tok.codec import PHTDecoder, PHTEncoder, flat_nhwc
from pht_tok.config import official_video_filename
from pht_tok.native.adapter import NativeNetworks
from third_party.DCVC.src.utils.common import get_state_dict, set_torch_env


def test_signed_bank_wide_cdf_table_roundtrip():
    """Regression test: CDF tables with length > 129 (max_val >= 128) must not overflow int8."""
    from pht_entropy_native import PartitionPlan, SignedBank

    cols = 257
    cdfs = np.zeros((2, cols), dtype=np.int32)
    sizes = np.array([64, cols], dtype=np.int32)
    for r, length in enumerate(sizes):
        step = np.linspace(0, 65536, length, dtype=np.int64)
        cdfs[r, :length] = step.astype(np.int32)
    bank = SignedBank(cdfs, sizes, cdfs, sizes)
    ch = 128
    m0 = np.arange(0, ch, dtype=np.int32)
    m1 = np.arange(ch, 2 * ch, dtype=np.int32)
    plan = PartitionPlan([m0, m1], ch, 2 * ch)

    z = np.array([-120, -65, 0, 65, 120, -1, 1, 42], dtype=np.int8)
    syms = np.resize(np.array([-127, -90, -40, -1, 0, 1, 40, 90, 127], dtype=np.int8), 2 * ch)
    cdf_idx = np.ones(2 * ch, dtype=np.uint8)
    packed = ((syms.astype(np.int16) << 8) | cdf_idx.astype(np.int16)).astype(np.int16)
    keep = np.ones(2 * ch, dtype=bool)

    payloads = bank.encode_masked(z, 0, 2, packed, keep, plan, 8)
    assert len(payloads) == 9
    z_dec = bank.decode_z(payloads[0], len(z), 0, 2)
    assert np.array_equal(z_dec, z)

    dense_u16 = np.zeros(2 * ch, dtype=np.uint16)
    bank.decode_masked_batch(list(payloads[1:]), 0, cdf_idx, keep, dense_u16, plan, 8)
    decoded_f16 = dense_u16.view(np.float16).astype(np.int32)
    assert np.array_equal(decoded_f16, syms.astype(np.int32))


@pytest.mark.gpu
def test_signed_bank_matches_official_rans_encoder_byte_for_byte():
    weights = os.environ.get("PHT_WEIGHTS")
    if not weights or not torch.cuda.is_available():
        pytest.skip("requires official weights and extensions")
    set_torch_env()
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        nets = NativeNetworks(Path(weights), "ld", 0.15, video_filename=official_video_filename("ld"))
        tx = PHTEncoder(nets, b"testbank", backend="ld")
        frames = torch.rand((2, 3, 64, 80), dtype=torch.float16, device="cuda",
                            generator=torch.Generator("cuda").manual_seed(7)) - 0.5
        tx.encode_intra(frames[:1], 32, 0)
        analysis = tx.adapter.analyze(frames[1:2], 32)
        hyper = flat_nhwc(analysis.hyper).cpu().numpy()
        packed = analysis.packed.cpu().numpy()
        keep = analysis.keep.cpu().numpy()
        from MLCodec_extensions_cpp import RansEncoder

        positions = tx.layout.plan.active_numpy(keep, 8)
        channels = analysis.hyper.shape[1]

        def official_record(kind, symbols, *args):
            writer = RansEncoder()
            writer.set_entropy_coder_parallel(1)
            writer.set_cdf(*getattr(tx.entropy, f"{kind}_tables"), int(kind == "y"))
            writer.reset()
            getattr(writer, f"encode_{kind}")(symbols, *args)
            writer.flush()
            return writer.get_encoded_stream().tobytes()

        legacy = (official_record("z", hyper, 32 * channels, channels),
                  *(official_record("y", packed[idx]) for idx in positions))
        fast = tx.entropy.bank.encode_masked(
            hyper, 32 * analysis.hyper.shape[1], analysis.hyper.shape[1],
            packed, keep, tx.layout.plan, 8,
        )
        assert fast == legacy


@pytest.mark.gpu
@pytest.mark.parametrize(("backend", "mode8", "mode16", "delay"), [
    ("ld", Mode.LD_MASK, Mode.LD_MASK_16, 1),
    ("hts", Mode.MASK_FINE, Mode.MASK_16, 8),
])
def test_sixteen_layer_dyadic_nesting_and_prefix_mod(backend, mode8, mode16, delay, tmp_path, synthetic_bundle):
    weights = os.environ.get("PHT_WEIGHTS")
    if not weights or not torch.cuda.is_available():
        pytest.skip("requires CUDA and official checkpoints")
    set_torch_env()
    wdir = Path(weights)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        frames = torch.rand((1 + delay, 3, 80, 96), dtype=torch.float16, device="cuda",
                            generator=torch.Generator("cuda").manual_seed(11)) - 0.5
        tx8 = PHTEncoder(NativeNetworks(wdir, backend, 0.15, video_filename=official_video_filename(backend)), b"nest-08!", backend=backend)
        rx8 = PHTDecoder(NativeNetworks(wdir, backend, 0.15, video_filename=official_video_filename(backend)), b"nest-08!", backend=backend)
        tx16 = PHTEncoder(NativeNetworks(wdir, backend, 0.15, video_filename=official_video_filename(backend)), b"nest-16!", backend=backend)
        rx16 = PHTDecoder(NativeNetworks(wdir, backend, 0.15, video_filename=official_video_filename(backend)), b"nest-16!", backend=backend)

        i8 = tx8.encode_intra(frames[:1], 32, 0)
        i16 = tx16.encode_intra(frames[:1], 32, 0)
        rx8.decode_prefix(i8.data)
        rx16.decode_prefix(i16.data)

        p8 = tx8.encode_chunk_once(frames[1:], 32, 1, 2, mode=mode8)
        p16 = tx16.encode_chunk_once(frames[1:], 32, 1, 4, mode=mode16)
        assert len(p16.prefix_boundaries) == 16
        for k8 in (1, 2, 4, 8):
            out8 = rx8.decode_prefix(p8.data[:p8.prefix_boundaries[k8 - 1]], commit=False).reconstruct()
            out16 = rx16.decode_prefix(p16.data[:p16.prefix_boundaries[2 * k8 - 1]], commit=False).reconstruct()
            assert all(torch.equal(a, b) for a, b in zip(out8, out16, strict=True))
        full16 = rx16.decode_prefix(p16.data)
        assert full16.reference_committed and full16.stage == 16
        for a, b in zip(tx16.adapter.reference.tensors, rx16.adapter.reference.tensors, strict=True):
            assert torch.equal(a, b)

        # Verify Prefix-Mod checkpoint loading, Full-stage identity when slot 15 is neutral, and non-trivial partial modulation
        sd = get_state_dict(wdir / f"cvpr2026_video_{backend}.pth.tar")
        ch_y = 128 if backend == "ld" else 256
        ch_d = 256 if backend == "ld" else 512
        bias = torch.full((64, 16, ch_y), 0.25, dtype=torch.float16)
        bias[:, 15, :] = 0.0
        scale = torch.full((64, 16, ch_d), 1.125, dtype=torch.float16)
        scale[:, 15, :] = 1.0
        sd["pht_prefix_bias"] = bias
        sd["pht_prefix_scale"] = scale
        cdir = synthetic_bundle(tmp_path / "modulated", wdir, backend, sd)

        codec = PHTTok(backend, cdir, layers=16, reference_layers=4)
        rgb = (frames.float() + 0.5).clamp(0, 1)
        a_pkt = codec.encode(rgb[:1], qp=32)
        assert codec.decode(a_pkt.data).stage == 1
        p_pkt = codec.encode(rgb[1:], qp=32)
        low_mod = codec.decode(p_pkt.prefix(max_bytes=p_pkt.prefix_boundaries[3]))
        full_mod = codec.decode(p_pkt.data[p_pkt.prefix_boundaries[3]:], new_unit=False,
                                offset=p_pkt.prefix_boundaries[3])
        assert low_mod.stage == 4 and low_mod.reference_committed
        assert full_mod.stage == 16

        # Full stage (slot 15) must match unmodulated Full reconstruction
        stock = synthetic_bundle(tmp_path / "stock", wdir, backend)
        stock_codec = PHTTok(backend, stock, layers=16, reference_layers=4)
        stock_codec.decode(stock_codec.encode(rgb[:1], qp=32).data)
        stock_p = stock_codec.encode(rgb[1:], qp=32)
        stock_low = stock_codec.decode(stock_p.prefix(max_bytes=stock_p.prefix_boundaries[3]))
        assert not torch.equal(low_mod.frames, stock_low.frames)
        stock_full = stock_codec.decode(stock_p.data[stock_p.prefix_boundaries[3]:], new_unit=False,
                                        offset=stock_p.prefix_boundaries[3])
        assert torch.equal(full_mod.frames, stock_full.frames)

def test_signed_rans_preserves_every_escape_symbol_and_rejects_truncation():
    official = pytest.importorskip("MLCodec_extensions_cpp")
    native = pytest.importorskip("pht_entropy_native")
    cdf = np.array([[0, 45000, 53000, 61000, 65536]], dtype=np.int32)
    lengths = np.array([5], dtype=np.int32)
    raw = np.arange(-128, 128, dtype=np.int8)
    packed = raw.astype(np.int16) * 256
    index = np.zeros(256, dtype=np.uint8)
    keep = np.ones(256, dtype=bool)
    groups = [np.arange(0, 128, dtype=np.int32), np.arange(128, 256, dtype=np.int32)]
    plan = native.PartitionPlan(groups, 128, 256)
    bank = native.SignedBank(cdf, lengths, cdf, lengths)
    dense = np.zeros(256, dtype=np.uint16)
    payloads = []
    for active in plan.active_numpy(keep, 8):
        writer = official.RansEncoder()
        writer.set_entropy_coder_parallel(1)
        writer.set_cdf(cdf, lengths, 1)
        writer.reset()
        writer.encode_y(packed[active])
        writer.flush()
        payloads.append(writer.get_encoded_stream().tobytes())
    bank.decode_masked_batch(payloads, 0, index, keep, dense, plan, 8)
    np.testing.assert_array_equal(dense.view(np.float16), raw)
    with pytest.raises(ValueError, match="invalid or truncated"):
        bank.decode_masked_batch([payloads[0][:-1]], 0, index, keep, dense, plan, 8)
