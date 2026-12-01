"""Behavioral, prefix, zero-drift, adaptive allocation, and 1080p gates for Win-AdapTok."""

import random
from pathlib import Path

import pytest
import torch

from fast_hd import (
    CalibratedSimVQ,
    LeCamEMA,
    PatchVideoDiscriminator,
    WinAdapTok,
    WinAdapTokConfig,
    WinProgressiveLoss,
    WinStateCache,
    win_gan_train_step,
)
from fast_hd.win_bottleneck import allocate_window_slices, build_radial_dct_basis
from fast_hd.win_losses import calibrate_scorer_step, win_train_step
from scripts.verify_v2_anti_collapse_200steps import synthetic_clip


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 4))
    yield
    torch.set_num_threads(threads)


def _small_config(quantizer: str = "bsq") -> WinAdapTokConfig:
    dim = 10 if quantizer == "bsq" else 16
    return WinAdapTokConfig(
        width=64,
        heads=4,
        window_size=8,
        slice_tokens=4,
        tier_tokens_per_window=(4, 8, 16, 32, 64),
        enc_fusion_depth=1,
        enc_latent_depth=2,
        dec_latent_depth=2,
        dec_fusion_depth=1,
        quantizer=quantizer,  # type: ignore[arg-type]
        quantizer_dim=dim,
        simvq_codebook_size=256,
        quant_anneal_steps=4,
    )


def _video(height: int = 128, width: int = 256, frames: int = 12, device: str = "cpu") -> torch.Tensor:
    return torch.rand(1, 3, frames, height, width, device=device, dtype=torch.float32)


def test_radial_dct_basis_is_orthonormal_and_dc_first():
    basis = build_radial_dct_basis(12, 128)
    assert basis.shape == (128, 144)
    gram = basis @ basis.T
    torch.testing.assert_close(gram, torch.eye(128), rtol=0, atol=1e-5)
    # Row 0 is the uniform DC mode (1 / 12 everywhere).
    torch.testing.assert_close(basis[0], torch.full((144,), 1.0 / 12.0), rtol=0, atol=1e-6)


@pytest.mark.parametrize("quantizer", ["bsq", "simvq"])
@torch.inference_mode()
def test_early_exit_exact_prefix_and_arbitrary_token_slicing(quantizer: str):
    model = WinAdapTok(_small_config(quantizer)).eval()
    x = _video(131, 251, frames=8)
    size = (131, 251)
    first = model.encode_block(x[:, :, :4], tier=1)
    incoming = first.cache
    second = x[:, :, 4:8]
    full = model.encode_block(second, tier=model.config.max_tier, cache=incoming)

    calls: list[int] = []
    hooks = [
        seg.quantizer.register_forward_hook(lambda _m, _inp, _out, idx=idx: calls.append(idx))  # type: ignore[union-attr]
        for idx, seg in enumerate(model.codec.segments)
    ]
    try:
        for tier, count in enumerate(model.token_counts(size)):
            calls.clear()
            early = model.encode_block(second, tier=tier, cache=incoming)
            assert calls == list(range(tier + 1))
            assert early.codes.dtype == torch.int32
            assert torch.equal(early.codes, full.codes[:, :count])

        # Arbitrary non-tier prefix count (even mid-slice) matches full prefix bit-for-bit
        counts = model.token_counts(size)
        odd_prefix = counts[1] + 5
        calls.clear()
        partial = model.encode_block(second, cache=incoming, prefix_tokens=odd_prefix)
        assert calls == [0, 1, 2]  # Only ran segments 0, 1, 2 (skipped 3, 4)
        assert torch.equal(partial.codes, full.codes[:, :odd_prefix])
        decoded = model.decode_codes(partial.codes, size, frames=4, cache=first.cache)
        assert decoded.reconstruction.shape == (1, 3, 4, 131, 251)
        assert decoded.reconstruction.isfinite().all()
    finally:
        for h in hooks:
            h.remove()


@torch.inference_mode()
def test_temporal_causality_and_zero_drift_under_post_hoc_truncation():
    model = WinAdapTok(_small_config("bsq")).eval()
    x = _video(128, 256, frames=16)
    size = (128, 256)
    tiers = (4, 1, 3, 0)
    ref_out = model(x, tiers)

    # Perturbing future frames >= 8 has zero effect on blocks 0 and 1.
    perturbed = x.clone()
    perturbed[:, :, 8:] = torch.rand_like(perturbed[:, :, 8:])
    pert_out = model(perturbed, tiers)
    assert torch.equal(ref_out.reconstruction[:, :, :8], pert_out.reconstruction[:, :, :8])
    for a, b in zip(ref_out.blocks[:2], pert_out.blocks[:2], strict=True):
        assert torch.equal(a.codes, b.codes)
        assert a.cache.base_ref is not None and b.cache.base_ref is not None
        assert torch.equal(a.cache.base_ref, b.cache.base_ref)

    # Encode ONCE at full tier (4, 4, 4, 4), then truncate Block 0 & Block 1 differently post-hoc!
    full_blocks = model.encode(x, tier=4)
    counts = model.token_counts(size)

    # Receiver A truncates Block 0 to Tier 0 (base) and Block 1 to Tier 1, then decodes Block 2 at Tier 3.
    dec_a0 = model.decode_codes(full_blocks[0].codes[:, : counts[0]], size)
    dec_a1 = model.decode_codes(full_blocks[1].codes[:, : counts[1]], size, cache=dec_a0.cache)
    dec_a2 = model.decode_codes(full_blocks[2].codes[:, : counts[3]], size, cache=dec_a1.cache)

    # Receiver B keeps full Tier 4 on Block 0 and Block 1, then decodes Block 2 at Tier 3.
    dec_b0 = model.decode_codes(full_blocks[0].codes, size)
    dec_b1 = model.decode_codes(full_blocks[1].codes, size, cache=dec_b0.cache)
    dec_b2 = model.decode_codes(full_blocks[2].codes[:, : counts[3]], size, cache=dec_b1.cache)

    # Base-Anchor locking guarantees zero drift: Receiver A and Receiver B match identically on Block 2!
    torch.testing.assert_close(dec_a2.cache.base_ref, dec_b2.cache.base_ref, rtol=0, atol=1e-6)
    torch.testing.assert_close(dec_a2.reconstruction, dec_b2.reconstruction, rtol=0, atol=1e-6)


@torch.inference_mode()
def test_gpu_topk_adaptive_allocation_and_ar_sep_roundtrip():
    model = WinAdapTok(_small_config("bsq")).eval()
    # Window 0 has steep gains, Window 1 has tiny gains
    gains = torch.tensor([[[10.0, 8.0, 6.0, 0.1], [0.2, 0.1, 0.05, 0.01]]])
    slices = allocate_window_slices(gains, 20, num_windows=2, slice_tokens=4, max_slices=5)
    assert slices.tolist() == [[4, 1]]

    x = _video(128, 256, frames=3)  # 2 windows, partial 3-frame tail chunk
    size = (128, 256)
    target_budget = 24  # 2 windows * min 4 = 8, max = 128; 24 is adaptive mid-budget
    adap = model.encode_adaptive(x, total_tokens=target_budget)
    assert adap.codes.shape == (1, target_budget)
    assert adap.packet.window_slices is not None
    assert int(adap.packet.window_slices.sum().item()) * model.config.slice_tokens == target_budget

    decoded = model.decode_block(adap)
    assert decoded.reconstruction.shape == (1, 3, 3, 128, 256)

    # Convert to 1D <SEP>-delimited AR sequence and unpack losslessly
    ar_seq = model.pack_ar_sequence(adap.packet)
    assert ar_seq.shape == (1, target_budget + model.config.num_windows(size))
    unpacked = model.unpack_ar_sequence(ar_seq, size, frames=3)
    assert torch.equal(unpacked.codes, adap.codes)
    assert unpacked.window_slices is not None
    assert torch.equal(unpacked.window_slices, adap.packet.window_slices)
    dec_ar = model.decode_block(unpacked)
    torch.testing.assert_close(dec_ar.reconstruction, decoded.reconstruction, rtol=0, atol=1e-6)


@pytest.mark.parametrize("quantizer", ["bsq", "simvq"])
def test_simvq_and_bsq_training_and_scorer_calibration(quantizer: str):
    torch.manual_seed(7)
    cfg = _small_config(quantizer)
    model = WinAdapTok(cfg)
    loss_fn = WinProgressiveLoss(window_size=cfg.window_size, lpips_weight=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    clip = synthetic_clip(128, 256, frames=8)
    rng = random.Random(7)

    seg0_q = model.codec.segments[0].quantizer  # type: ignore[union-attr]
    if isinstance(seg0_q, CalibratedSimVQ):
        before_w = seg0_q.codebook_proj.weight.detach().clone()
    else:
        before_w = seg0_q.projection.weight.detach().clone()

    for step in range(3):
        res = win_train_step(model, loss_fn, opt, clip, step, rng, diagnostics=True, bf16=False)
        assert res.grad_norm > 0 and torch.isfinite(torch.tensor(res.loss))
        assert len(res.unique_codes) > 0 and max(res.unique_codes) >= 4

    if isinstance(seg0_q, CalibratedSimVQ):
        assert not torch.equal(before_w, seg0_q.codebook_proj.weight)
    else:
        assert not torch.equal(before_w, seg0_q.projection.weight)

    scorer_opt = torch.optim.AdamW(model.scorer.parameters(), lr=5e-3)
    s_loss = calibrate_scorer_step(model, scorer_opt, clip[:, :, :4], bf16=False)
    assert s_loss >= 0 and torch.isfinite(torch.tensor(s_loss))


def test_config_yaml_and_validation():
    root = Path(__file__).resolve().parents[1]
    bsq_cfg = WinAdapTokConfig.from_yaml(root / "configs/win_adaptok_1080p.yaml")
    v31_cfg = WinAdapTokConfig.from_yaml(root / "configs/win_adaptok_v31_1080p.yaml")
    sim_cfg = WinAdapTokConfig.from_yaml(root / "configs/win_adaptok_simvq_1080p.yaml")
    assert bsq_cfg.token_counts((1080, 1920)) == (240, 960, 3120, 7440, 16080)
    assert v31_cfg.token_counts((1080, 1920)) == (240, 960, 3120, 7440, 16080, 24720)
    assert v31_cfg.decoder_blocks_per_stage == 2 and v31_cfg.use_f2_refiner
    assert sim_cfg.quantizer == "simvq" and sim_cfg.simvq_codebook_size == 16384
    for bad in (
        {"arch": "wrong"},
        {"window_size": 11},
        {"width": 250, "heads": 8},
        {"tier_tokens_per_window": (8, 8)},
        {"tier_tokens_per_window": (7, 16)},
        {"tier_tokens_per_window": (8, 600)},
        {"decoder_blocks_per_stage": 0},
        {"quantizer": "vq"},  # type: ignore[dict-item]
    ):
        with pytest.raises(ValueError):
            WinAdapTokConfig(**bad)  # type: ignore[arg-type]


def test_whole_segment_adaptive_allocator_and_gan_step():
    torch.manual_seed(11)
    # 4 windows, tier_slices=(1, 4, 13, 31) -> max_slices=31, extra=30
    tier_slices = (1, 4, 13, 31)
    gains = torch.rand(2, 4, 30) + 0.1
    # Budget of 44 slices * 4 = 176 tokens (min=16, max=496)
    slices = allocate_window_slices(
        gains,
        176,
        num_windows=4,
        slice_tokens=4,
        max_slices=31,
        tier_slices=tier_slices,
    )
    assert slices.shape == (2, 4)
    assert (slices.sum(dim=-1) * 4 == 176).all()
    assert (slices >= 1).all() and (slices <= 31).all()
    # At most 1 window per batch item can land strictly between tier boundaries!
    tier_set = set(tier_slices)
    for row in slices.tolist():
        partial = [v for v in row if v not in tier_set]
        assert len(partial) <= 1

    # Verify v3.1 deeper decoder + PatchVideoDiscriminator + LeCam training step
    cfg = WinAdapTokConfig(
        width=64,
        heads=4,
        window_size=8,
        slice_tokens=4,
        tier_tokens_per_window=(4, 8, 16, 32, 64, 128),
        enc_fusion_depth=1,
        enc_latent_depth=2,
        dec_latent_depth=2,
        dec_fusion_depth=1,
        decoder_blocks_per_stage=2,
        use_f2_refiner=True,
        quantizer="bsq",
        quantizer_dim=10,
        quant_anneal_steps=4,
    )
    model = WinAdapTok(cfg)
    disc = PatchVideoDiscriminator(base_ch=16, multiscale=True)
    lecam = LeCamEMA()
    loss_fn = WinProgressiveLoss(window_size=cfg.window_size, lpips_weight=0.0)
    opt_g = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=1e-3)
    clip = synthetic_clip(128, 256, frames=8)
    rng = random.Random(11)

    for step in range(2):
        res = win_gan_train_step(
            model,
            loss_fn,
            opt_g,
            disc,
            opt_d,
            lecam,
            clip,
            step,
            rng,
            gan_start_step=0,
            gan_ramp_steps=1,
            gan_weight=0.04,
            lecam_weight=0.01,
            bf16=False,
        )
        assert torch.isfinite(torch.tensor(res.loss))
        assert res.grad_norm > 0
        assert res.d_gan_loss > 0
    assert bool(lecam.initialized.item())


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="native 1080p gate requires CUDA")
@pytest.mark.parametrize(
    "config_rel",
    ["configs/win_adaptok_1080p.yaml", "configs/win_adaptok_v31_1080p.yaml"],
)
@torch.inference_mode()
def test_native_1080p_streaming_prefix_and_128_frame_memory(config_rel: str):
    root = Path(__file__).resolve().parents[1]
    cfg = WinAdapTokConfig.from_yaml(root / config_rel)
    model = WinAdapTok(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    block = torch.rand(1, 3, 4, 1080, 1920, device="cuda", dtype=torch.bfloat16)
    counts = model.token_counts((1080, 1920))
    assert counts[0] == 240 and counts[-1] in (16080, 24720)

    full = model.encode_block(block, tier=cfg.max_tier)
    for tier, n in enumerate(counts):
        early = model.encode_block(block, tier=tier)
        assert torch.equal(early.codes, full.codes[:, :n])
        dec = model.decode_block(early)
        assert dec.reconstruction.shape == (1, 3, 4, 1080, 1920)

    # Verify O(1) constant peak VRAM across 16 vs 128 frames
    peaks: dict[int, int] = {}
    for total_frames in (16, 128):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        enc_c, dec_c = WinStateCache(), WinStateCache()
        for _ in range(total_frames // 4):
            pkt = model.encode_block(block, tier=cfg.max_tier, cache=enc_c)
            out = model.decode_block(pkt, cache=dec_c)
            enc_c, dec_c = pkt.cache, out.cache
            del pkt, out
        torch.cuda.synchronize()
        peaks[total_frames] = torch.cuda.max_memory_allocated()

    assert peaks[128] < 1_000_000_000  # Strictly under 1.0 GB
    assert abs(peaks[128] - peaks[16]) <= 16 * 1024 * 1024  # Bounded constant memory
