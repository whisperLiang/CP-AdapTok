"""SF-AdapTok streaming, token, quantization, and training contracts."""

import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from sf_adaptok import SFAdapTok, SFAdapTokConfig, StreamState
from sf_adaptok.adversarial import LeCamEMA, PatchVideoDiscriminator
from sf_adaptok.allocation import partition_windows_2d
from sf_adaptok.losses import SFProgressiveLoss, calibrate_sf_scorer_step, sf_train_step
from sf_adaptok.quantization import GainShapePolarBSQ

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 4))
    yield
    torch.set_num_threads(threads)


def _tiny_sf_config() -> SFAdapTokConfig:
    # tile_pixels=64, patch_size=8 -> f8_window_size=8 (even -> shift=4 works cleanly!)
    return SFAdapTokConfig(
        pretrained_checkpoint=None,
        tile_pixels=64,
        patch_size=8,
        temporal_patch_size=4,
        vit_dim=64,
        vit_depth=2,
        vit_heads=4,
        vq_dim=8,
        codebook_size=128,
        lora_rank=4,
        lora_alpha=4.0,
        unfreeze_top_vit_blocks=1,
        width_f8=48,
        width_f4=32,
        width_f2=16,
        seamless_heads=4,
        pre_context_depth=2,
        dec_fusion_depth=2,
        stage_b_dim=48,
        stage_b_depth=2,
        stage_b_heads=4,
        slice_tokens=4,
        foundation_tokens_per_window=16,
        tier_tokens_per_window=(4, 8, 16, 80, 144),
        quant_anneal_steps=4,
    )


def _video(height: int = 128, width: int = 192, frames: int = 8) -> torch.Tensor:
    return torch.rand(1, 3, frames, height, width, dtype=torch.float32)


def test_sf_production_1080p_geometry_and_exact_bpp():
    cfg = SFAdapTokConfig.from_yaml(ROOT / "configs/sf_adaptok_1080p.yaml")
    assert cfg.window_grid((1080, 1920)) == (9, 15)
    assert cfg.num_windows((1080, 1920)) == 135
    assert cfg.f8_grid_size((1080, 1920)) == (144, 240)
    assert cfg.token_counts((1080, 1920)) == (2160, 4320, 8640, 17280, 34560, 69120, 103680)


@torch.inference_mode()
def test_sf_step0_zero_residual_exact_foundation_match():
    torch.manual_seed(7)
    cfg = _tiny_sf_config()
    model = SFAdapTok(cfg, load_pretrained=False).eval()
    x = _video(128, 192, frames=4)

    # At step 0, ctx_out == 0 and decoder.to_haar == 0 -> output equals pure Foundation unpatchify!
    enc = model.encode_block(x, tier=2)  # 16 tok/win = Stage-A full
    dec = model.decode_block(enc)

    f8_base = model.foundation.embed_full_frame(x)
    win = partition_windows_2d(f8_base, cfg.f8_window_size).flatten(2).transpose(1, 2)
    _, q_a = model.foundation.encode_windows(win)
    dec_win = model.foundation.decode_windows(q_a.values)
    expected = model.foundation.unpatchify_windows(dec_win, 1, 2, 3)
    torch.testing.assert_close(dec.reconstruction, expected, rtol=0, atol=1e-6)


@torch.inference_mode()
def test_sf_early_exit_exact_prefix_and_stage_b_skip():
    torch.manual_seed(11)
    model = SFAdapTok(_tiny_sf_config(), load_pretrained=False).eval()
    x = _video(120, 180, frames=8)
    size = (120, 180)
    first = model.encode_block(x[:, :, :4], tier=0)
    second = x[:, :, 4:8]
    full = model.encode_block(second, tier=model.config.max_tier, cache=first.cache)

    stage_b_called: list[str] = []
    h_mean = model.stage_b.stage_mean.quantizer.register_forward_hook(
        lambda _m, _i, _o: stage_b_called.append("mean")
    )
    h_diff = model.stage_b.stage_diff.quantizer.register_forward_hook(
        lambda _m, _i, _o: stage_b_called.append("diff")
    )
    try:
        for tier, count in enumerate(model.token_counts(size)):
            stage_b_called.clear()
            early = model.encode_block(second, tier=tier, cache=first.cache)
            win_tok = model.config.tier_tokens_per_window[tier]
            if win_tok <= model.config.foundation_tokens_per_window:
                assert stage_b_called == []
            elif win_tok <= model.config.foundation_tokens_per_window + model.stage_b.seg_len:
                assert stage_b_called == ["mean"]
            else:
                assert stage_b_called == ["mean", "diff"]
            assert torch.equal(early.codes, full.codes[:, :count])

        # Arbitrary non-tier prefix landing mid-Stage-B1 (skips Stage-B2!)
        mid_prefix = model.token_counts(size)[2] + 13
        stage_b_called.clear()
        early_mid = model.encode_block(second, cache=first.cache, prefix_tokens=mid_prefix)
        assert stage_b_called == ["mean"]
        assert torch.equal(early_mid.codes, full.codes[:, :mid_prefix])
    finally:
        h_mean.remove()
        h_diff.remove()


@torch.inference_mode()
def test_sf_post_hoc_truncation_zero_drift_across_chunks():
    torch.manual_seed(19)
    model = SFAdapTok(_tiny_sf_config(), load_pretrained=False).eval()
    x = _video(128, 192, frames=12)
    chunks = x.split(4, dim=2)

    # Sender encodes full max-tier stream across 3 chunks
    enc_cache = StreamState()
    full_packets = []
    for ch in chunks:
        enc = model.encode_block(ch, tier=model.config.max_tier, cache=enc_cache)
        enc_cache = enc.cache
        full_packets.append(enc)

    # Receiver truncates chunk 0 -> tier 0, chunk 1 -> tier 3, chunk 2 -> tier 1 post-hoc!
    trunc_tiers = (0, 3, 1)
    rx_cache = StreamState()
    rx_full_cache = StreamState()
    direct_enc_cache = StreamState()
    direct_dec_cache = StreamState()
    for pkt, t_idx, ch in zip(full_packets, trunc_tiers, chunks, strict=True):
        trunc = model.truncate_encoded(pkt, tier=t_idx)
        dec_full = model.decode_block(pkt, cache=rx_full_cache)
        rx_full_cache = dec_full.cache
        dec_post = model.decode_block(trunc, cache=rx_cache)
        rx_cache = dec_post.cache

        enc_dir = model.encode_block(ch, tier=t_idx, cache=direct_enc_cache)
        dec_dir = model.decode_block(enc_dir, cache=direct_dec_cache)
        direct_enc_cache = enc_dir.cache
        direct_dec_cache = dec_dir.cache

        assert torch.equal(trunc.codes, enc_dir.codes)
        assert float((dec_post.reconstruction - dec_dir.reconstruction).abs().max().item()) == 0.0
        assert rx_cache.base_ref is not None and enc_dir.cache.base_ref is not None
        assert rx_full_cache.base_ref is not None and pkt.cache.base_ref is not None
        assert float((rx_cache.base_ref - enc_dir.cache.base_ref).abs().max().item()) == 0.0
        assert torch.equal(rx_cache.base_ref, rx_full_cache.base_ref)
        assert torch.equal(rx_cache.base_ref, pkt.cache.base_ref)


@torch.inference_mode()
def test_sf_base_anchor_projector_uses_contiguous_base_slice():
    torch.manual_seed(21)
    model = SFAdapTok(_tiny_sf_config(), load_pretrained=False).eval()
    x = _video(128, 192, frames=4)
    full = model.encode_block(x, tier=model.config.max_tier)
    base_only = model.truncate_encoded(full, tier=0)

    seen_layouts: list[tuple[bool, tuple[int, ...], tuple[int, ...]]] = []
    handle = model.anchor_proj.tok_reduce.register_forward_pre_hook(
        lambda _m, args: seen_layouts.append(
            (args[0].is_contiguous(), tuple(args[0].shape), tuple(args[0].stride()))
        )
    )
    try:
        dec_full = model.decode_block(full.packet)
        dec_base = model.decode_block(base_only.packet)
    finally:
        handle.remove()

    assert len(seen_layouts) == 2
    assert all(is_contig for is_contig, _, _ in seen_layouts)
    assert seen_layouts[0] == seen_layouts[1]
    assert dec_full.cache.base_ref is not None and dec_base.cache.base_ref is not None
    assert torch.equal(dec_full.cache.base_ref, dec_base.cache.base_ref)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for BF16 Base-Anchor drift check")
@torch.inference_mode()
def test_sf_base_anchor_zero_drift_cuda_bf16():
    torch.manual_seed(22)
    cfg = _tiny_sf_config()
    model = SFAdapTok(cfg, load_pretrained=False).cuda().eval()
    chunks = _video(128, 192, frames=12).cuda().split(4, dim=2)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        tx, rx_full, rx_base, rx_var = (StreamState() for _ in range(4))
        for tier, ch in zip((0, 3, 0), chunks, strict=True):
            enc = model.encode_block(ch, tier=cfg.max_tier, cache=tx)
            dec_full = model.decode_block(enc.packet, cache=rx_full)
            dec_base = model.decode_block(model.truncate_encoded(enc, tier=0).packet, cache=rx_base)
            dec_var = model.decode_block(model.truncate_encoded(enc, tier=tier).packet, cache=rx_var)
            assert enc.cache.base_ref is not None and dec_full.cache.base_ref is not None
            assert dec_base.cache.base_ref is not None and dec_var.cache.base_ref is not None
            assert torch.equal(enc.cache.base_ref, dec_full.cache.base_ref)
            assert torch.equal(dec_full.cache.base_ref, dec_base.cache.base_ref)
            assert torch.equal(dec_full.cache.base_ref, dec_var.cache.base_ref)
            tx, rx_full, rx_base, rx_var = enc.cache, dec_full.cache, dec_base.cache, dec_var.cache

    model_bf16 = model.to(dtype=torch.bfloat16)
    tx, rx_full, rx_base = (StreamState() for _ in range(3))
    for ch in chunks:
        enc = model_bf16.encode_block(ch.to(dtype=torch.bfloat16), tier=cfg.max_tier, cache=tx)
        dec_full = model_bf16.decode_block(enc.packet, cache=rx_full)
        dec_base = model_bf16.decode_block(model_bf16.truncate_encoded(enc, tier=0).packet, cache=rx_base)
        assert enc.cache.base_ref is not None and dec_full.cache.base_ref is not None
        assert dec_base.cache.base_ref is not None
        assert torch.equal(enc.cache.base_ref, dec_full.cache.base_ref)
        assert torch.equal(dec_full.cache.base_ref, dec_base.cache.base_ref)
        tx, rx_full, rx_base = enc.cache, dec_full.cache, dec_base.cache


@torch.inference_mode()
def test_sf_adaptive_allocation_and_ar_sep_roundtrip():
    torch.manual_seed(23)
    model = SFAdapTok(_tiny_sf_config(), load_pretrained=False).eval()
    x = _video(128, 192, frames=4)
    size = (128, 192)
    budget = 108  # between min=24 and max=192, multiple of slice_tokens=4

    enc = model.encode_adaptive(x, total_tokens=budget)
    assert enc.codes.shape == (1, budget)
    dec1 = model.decode_block(enc)

    ar = model.pack_ar_tokens(enc)
    unpacked = model.unpack_ar_tokens(ar, size, frames=4)
    dec2 = model.decode_block(unpacked)
    assert float((dec1.reconstruction - dec2.reconstruction).abs().max().item()) == 0.0


@torch.inference_mode()
def test_sf_ar_rejects_missing_separator_and_incomplete_slice():
    torch.manual_seed(3)
    model = SFAdapTok(_tiny_sf_config(), load_pretrained=False).eval()
    video = _video(64, 128, frames=4)
    encoded = model.encode_adaptive(video, total_tokens=16)
    ar = model.pack_ar_tokens(encoded)
    missing_separator = ar[:, :-1]
    with pytest.raises(ValueError, match="expected at least 2 <SEP>"):
        model.unpack_ar_tokens(missing_separator, (64, 128))
    with pytest.raises(ValueError, match="invalid window token length"):
        model.unpack_ar_tokens(ar[:, 1:], (64, 128))


@torch.inference_mode()
def test_sf_ar_accepts_full_windows_and_rejects_oversized_window():
    torch.manual_seed(4)
    model = SFAdapTok(_tiny_sf_config(), load_pretrained=False).eval()
    size = (64, 128)
    video = _video(*size, frames=4)
    full = model.encode_adaptive(video, total_tokens=model.token_counts(size)[-1])
    tokens = model.pack_ar_tokens(full)
    restored = model.unpack_ar_tokens(tokens, size)
    assert torch.equal(restored.codes, full.codes)
    oversized = torch.cat((tokens[:, :model.config.slice_tokens], tokens), dim=1)
    with pytest.raises(ValueError, match="invalid window token length"):
        model.unpack_ar_tokens(oversized, size)


@torch.inference_mode()
def test_sf_video_forward_uses_stream_schedule_and_crops_tail():
    torch.manual_seed(6)
    model = SFAdapTok(_tiny_sf_config(), load_pretrained=False).eval()
    video = _video(60, 125, frames=7)
    prefix = model.token_counts((60, 125))[2] + 3
    streamed = list(model.forward_stream(video.split(4, dim=2), tiers=[0, None], prefix_tokens=[None, prefix]))
    output = model(video, tiers=[0, None], prefix_tokens=[None, prefix])
    assert output.reconstruction.shape == video.shape
    assert [block.packet.frames for block in output.blocks] == [4, 3]
    assert output.blocks[-1].packet.num_tokens == prefix
    assert torch.equal(output.reconstruction, torch.cat([part.reconstruction for _, part in streamed], dim=2))


def test_sf_train_step_gan_and_scorer_calibration(monkeypatch):
    torch.manual_seed(29)
    cfg = _tiny_sf_config()
    model = SFAdapTok(cfg, load_pretrained=False)
    model.foundation.configure_trainable_foundation()
    criterion = SFProgressiveLoss(lpips_weight=0.0)
    disc = PatchVideoDiscriminator(base_ch=16, multiscale=True)
    lecam = LeCamEMA()

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=5e-4)
    d_opt = torch.optim.AdamW(disc.parameters(), lr=5e-4)
    for optimizer in (opt, d_opt):
        monkeypatch.setattr(optimizer, "step", lambda: None)
    clip = _video(128, 192, frames=8)

    res = sf_train_step(
        model,
        criterion,
        opt,
        clip,
        step=2,
        rng=random.Random(5),
        discriminator=disc,
        d_optimizer=d_opt,
        lecam=lecam,
        gan_weight=0.05,
        diagnostics=True,
        bf16=False,
    )
    assert res.loss > 0.0 and res.grad_norm > 0.0 and res.d_loss > 0.0
    for weight in (model.decoder.to_haar.weight, model.stem.ctx_out.weight):
        assert weight.grad is not None and bool(weight.grad.abs().any())
        assert not bool(weight.detach().any())
    assert all(p.grad is None or bool(p.grad.isfinite().all()) for p in model.parameters())
    assert all(p.grad is not None and bool(p.grad.isfinite().all()) for p in disc.parameters())

    model.eval()
    model.requires_grad_(False)
    model.scorer.requires_grad_(True)
    model.scorer.train()
    s_opt = torch.optim.AdamW(model.scorer.parameters(), lr=1e-3)
    monkeypatch.setattr(s_opt, "step", lambda: None)
    s_loss = calibrate_sf_scorer_step(model, s_opt, clip, spatial_lpips=None, bf16=False)
    assert 0.0 < s_loss < float("inf")
    assert all(p.grad is not None and bool(p.grad.isfinite().all()) for p in model.scorer.parameters())


def test_polar_bsq_ste_preserves_codes_and_gradients():
    torch.manual_seed(31)
    quantizer = GainShapePolarBSQ(16, dir_bits=11, gain_levels=4)
    x = torch.randn(2, 12, 16, requires_grad=True)
    output = quantizer(x, alpha=1.0, diagnostics=True)
    torch.testing.assert_close(output.values, quantizer.dequantize(output.codes), rtol=0, atol=0)
    assert output.diagnostics is not None
    assert sum(output.diagnostics.unique_codes_per_block) > 2
    output.values.square().mean().backward()
    assert x.grad is not None and bool(x.grad.isfinite().all()) and bool(x.grad.abs().any())


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for pretrained 1080p smoke test")
@torch.inference_mode()
def test_sf_pretrained_checkpoint_load_and_1080p_vram_gate():
    ckpt = ROOT / "checkpoints/original_adaptok_official/c514b22615a140c06f4c9792e93cbef9e5c79f32/model.safetensors"
    if not ckpt.is_file():
        pytest.skip("Official AdapTok checkpoint not present")
    # Measure in a fresh CUDA process with its own allocator and library state.
    subprocess.run([sys.executable, "-m", "tests.test_sf_adaptok"], cwd=ROOT, check=True)


@torch.inference_mode()
def _check_official_foundation_peak():
    cfg = SFAdapTokConfig.from_yaml(ROOT / "configs/sf_adaptok_1080p.yaml")
    model = SFAdapTok(cfg, load_pretrained=True).to(device="cuda", dtype=torch.bfloat16).eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    x = torch.rand(1, 3, 4, 1080, 1920, device="cuda", dtype=torch.bfloat16)
    enc = model.encode_block(x, tier=4)  # 34,560 tok (0.0542 bpp)
    dec = model.decode_block(enc)
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    assert dec.reconstruction.shape == (1, 3, 4, 1080, 1920)
    assert peak_gb < 2.8, f"1080p BF16 streaming peak VRAM {peak_gb:.2f} GB exceeded 2.8 GB gate"


if __name__ == "__main__":
    _check_official_foundation_peak()
