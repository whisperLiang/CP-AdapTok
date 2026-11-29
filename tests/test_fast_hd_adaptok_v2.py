"""Behavioral gates for the spatially aligned Fast-HD codec."""

import itertools
import random
from pathlib import Path

import pytest
import torch

from fast_hd import AntiCollapseBSQ, PyrAdapTok, PyramidConfig, PyramidProgressiveLoss, TemporalStateCache
from fast_hd.pyramid_backbone import CausalConvNeXt, inverse_haar2d
from fast_hd.pyramid_quantization import bsq_aux_loss
from fast_hd.stem import haar2d
from fast_hd.training import train_step
from scripts.verify_v2_anti_collapse_200steps import synthetic_clip

BF16 = torch.bfloat16


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 4))
    yield
    torch.set_num_threads(threads)


def video(height=128, width=192, frames=16, device="cpu", dtype=torch.float32):
    return torch.rand(1, 3, frames, height, width, device=device, dtype=dtype)


@pytest.mark.parametrize("profile", ["fast_f32", "hd_f16"])
@torch.inference_mode()
def test_early_exit_uses_exact_prefix_and_skips_tail(profile):
    model = PyrAdapTok(PyramidConfig(profile=profile)).eval()
    x = video(129, 255, frames=12)
    first = model.encode_block(x[:, :, :4], 1)
    incoming = first.cache
    second = x[:, :, 4:8]
    full = model.encode_block(second, model.config.max_tier, incoming)
    calls = []
    hooks = [
        module.register_forward_hook(lambda *_, i=i, name=name: calls.append((i, name)))
        for i, stage in enumerate(model.stages)
        for name, module in (("quantize", stage.quantizer), ("decode", stage.decoder))
    ]
    first_decoded = model.decode_block(first.packet)
    try:
        for tier, count in enumerate(model.token_counts(x.shape[-2:])):
            calls.clear()
            early = model.encode_block(second, tier, incoming)
            expected = list(itertools.chain.from_iterable(
                ((i, "quantize"), (i, "decode")) for i in range(model.config.pass_counts[tier])
            ))
            assert calls == expected
            assert early.codes.dtype == torch.int32
            assert torch.equal(early.codes, full.codes[:, :count])

            calls.clear()
            prefix = model.decode_codes(full.codes[:, :count], x.shape[-2:], cache=first_decoded.cache)
            assert calls == [entry for entry in expected if entry[1] == "decode"]
            torch.testing.assert_close(prefix.cache.previous, early.cache.previous, rtol=0, atol=1e-5)
    finally:
        for hook in hooks:
            hook.remove()


@torch.inference_mode()
def test_future_blocks_have_no_effect_and_cache_tracks_retained_tier():
    model = PyrAdapTok().eval()
    x = video()
    tiers = (4, 0, 2, 1)
    reference = model(x, tiers)
    future = x.clone()
    future[:, :, 8:] = torch.randn_like(future[:, :, 8:])
    changed = model(future, tiers)
    assert torch.equal(reference.reconstruction[:, :, :8], changed.reconstruction[:, :, :8])
    for a, b in zip(reference.blocks[:2], changed.blocks[:2], strict=True):
        assert torch.equal(a.codes, b.codes)
        assert a.cache.previous is not None and b.cache.previous is not None
        assert torch.equal(a.cache.previous, b.cache.previous)

    end = x[:, :, 8:12]
    restored = model.encode_block(end, 2, reference.blocks[1].cache)
    assert torch.equal(restored.codes, reference.blocks[2].codes)
    full_previous = model.encode_block(x[:, :, 4:8], 4, reference.blocks[0].cache)
    full_history = model.encode_block(end, 2, full_previous.cache)
    assert not torch.equal(reference.blocks[2].codes, full_history.codes)


@torch.inference_mode()
def test_empty_cache_and_online_residual_early_exit():
    model = PyrAdapTok(PyramidConfig(energy_thresholds=(1e6, 1e6, 1e6, 1e6))).eval()
    x = video(frames=4)
    routed = model.encode_block(x, cache=TemporalStateCache())
    fixed = model.encode_block(x, tier=0)
    assert torch.equal(routed.codes, fixed.codes)
    costs = torch.tensor([[4., 3., 2., 1., 0.], [8., 5., 3., 1., 0.]])
    minimum, second, *_ = model.token_counts(x.shape[-2:])
    assert model.allocate(costs, x.shape[-2:], minimum + second) == (0, 1)


@torch.inference_mode()
def test_interleaved_prefix_keeps_the_encoder_and_decoder_aligned():
    model = PyrAdapTok().eval()
    x = video(frames=8)
    size = x.shape[-2:]
    _, base, complete, *_ = model.token_counts(size)
    count = base + (complete - base) // 4
    full = model.encode_block(x[:, :, :4], 4)
    partial = model.encode_block(x[:, :, :4], prefix_tokens=count, diagnostics=True)
    assert torch.equal(partial.codes, full.codes[:, :count])
    assert partial.diagnostics[2].unique_codes_per_block[0] <= (complete - base) // 4
    decode = model.decode_codes(partial.codes, size)
    torch.testing.assert_close(decode.cache.previous, partial.cache.previous, rtol=0, atol=1e-5)
    next_block = model.encode_block(x[:, :, 4:], 2, partial.cache)
    next_decoded = model.decode_block(next_block, decode.cache)
    torch.testing.assert_close(next_decoded.cache.previous, next_block.cache.previous, rtol=0, atol=1e-5)
    with pytest.raises(ValueError, match="either a tier or a token prefix"):
        model.encode_block(x[:, :, :4], 2, prefix_tokens=count)


def test_bsq_transport_and_soft_to_hard_gradients():
    torch.manual_seed(23)
    quantizer = AntiCollapseBSQ(24)
    x = torch.randn(2, 1024, 24, requires_grad=True)
    soft = quantizer(x, alpha=0)
    hard = quantizer(x, alpha=1)
    assert torch.equal(soft.codes, hard.codes)
    assert not torch.equal(soft.values, hard.values)
    assert torch.equal(hard.values, quantizer.dequantize(hard.codes))
    assert hard.codes.dtype == torch.int32 and hard.codes.min() >= 0 and hard.codes.max() < 2**14
    torch.testing.assert_close(hard.values.norm(dim=-1), torch.ones_like(hard.codes, dtype=torch.float32))
    assert quantizer(torch.zeros_like(x[:, :1])).codes.eq(2**14 - 1).all()
    assert min(row.unique().numel() for row in hard.codes) > 256
    (hard.loss + hard.values[..., 0].mean()).backward()
    assert x.grad is not None and x.grad.isfinite().all() and x.grad.abs().sum() > 0
    assert quantizer.gain.grad is not None and quantizer.gain.grad.abs() > 0


def test_bsq_marginal_entropy_and_decorrelation_are_independent():
    # Exhaust all sign combinations, keeping confidently quantized per-bit amplitudes equal.
    dim = 6
    balanced = (torch.tensor(list(itertools.product((-1., 1.), repeat=dim))) / dim**0.5)[None]
    collapsed = balanced.abs()
    copied = balanced[..., :1].expand_as(balanced)
    options = dict(beta=2., w_commit=0., gamma=2.)
    def entropy(u):
        return bsq_aux_loss(u, u, w_ent=1., w_decorr=0., **options)

    def corr(u):
        return bsq_aux_loss(u, u, w_ent=0., w_decorr=1., **options)
    assert entropy(balanced) < entropy(collapsed) - 0.5
    assert bsq_aux_loss(balanced, balanced, w_commit=0, w_ent=1, gamma=0, w_decorr=0) < 0.4
    assert bsq_aux_loss(balanced * 0, balanced, w_commit=0, w_ent=1, gamma=0, w_decorr=0) > 0.6
    assert corr(balanced) < 1e-10
    assert corr(copied) > corr(balanced) + 0.5
    differentiable = torch.randn_like(balanced, requires_grad=True)
    corr(differentiable).backward()
    assert differentiable.grad is not None and differentiable.grad.norm() > 0


def test_wavelet_roundtrip_preserves_every_frame_and_band():
    x = video(height=21, width=17, frames=3)
    restored = inverse_haar2d(torch.cat(haar2d(x), dim=1))[..., :21, :17]
    torch.testing.assert_close(x, restored, rtol=0, atol=1e-7)


@torch.inference_mode()
def test_temporal_convolution_uses_only_left_context():
    block = CausalConvNeXt(8, use_history=True).eval()
    x = torch.randn(1, 8, 4, 7, 11)
    history = torch.randn_like(x[:, :, :1])
    full, left = block.causal(x, history)
    changed = x.clone()
    changed[:, :, 2:] = torch.randn_like(changed[:, :, 2:])
    perturbed, _ = block.causal(changed, history)
    assert torch.equal(full[:, :, :2], perturbed[:, :, :2])
    first, boundary = block.causal(x[:, :, :2], history)
    second, streamed_left = block.causal(x[:, :, 2:], boundary)
    torch.testing.assert_close(full, torch.cat((first, second), dim=2), rtol=0, atol=1e-6)
    assert torch.equal(left, streamed_left)
    assert not torch.equal(first, block.causal(x[:, :, :2], None)[0])


@torch.inference_mode()
def test_calibrated_fsq_and_profile_configs(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = PyramidConfig.from_yaml(root / "configs/fast_hd_adaptok_v2_hd_f16.yaml")
    assert config.alpha(0) == 0 and config.alpha(250) == 0.5 and config.alpha(500) == 1
    yaml = tmp_path / "fsq.yaml"
    yaml.write_text("arch: v2_pyr_adaptok\nquantizer: fsq\ninterleave: false\ninit_gain: 2\n")
    model = PyrAdapTok(PyramidConfig.from_yaml(yaml)).eval()
    x = video(65, 77, frames=3)
    full = model.encode_block(x, 4, diagnostics=True)
    prefix = model.encode_block(x, 2)
    assert full.codes.dtype == torch.int32
    assert prefix.codes.equal(full.codes[:, :prefix.packet.num_tokens])
    decoded = model.decode_codes(prefix.codes, (65, 77), 3)
    assert decoded.reconstruction.shape == x.shape
    assert decoded.reconstruction.isfinite().all()
    assert all(not stage.bit_flip_rate for stage in full.diagnostics)
    for invalid in (prefix.codes.long(), prefix.codes - 100_000, prefix.codes[:, 1:]):
        with pytest.raises(ValueError):
            model.decode_codes(invalid, (65, 77), 3)


@pytest.mark.parametrize("options", [
    {"profile": "wrong"}, {"quantizer": "vq"}, {"init_gain": 0}, {"gamma": -1},
    {"quant_anneal_steps": -1}, {"energy_thresholds": (1.0,)}, {"energy_thresholds": (0.0, 0.0, 0.0, -1.0)},
])
def test_rejects_invalid_pyramid_options(options):
    with pytest.raises(ValueError):
        PyramidConfig(**options)


def test_progressive_training_smoke_256px():
    torch.manual_seed(42)
    model = PyrAdapTok(PyramidConfig(quant_anneal_steps=2))
    loss = PyramidProgressiveLoss(lpips_weight=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    clip = synthetic_clip(256, 256, frames=16)
    rng = random.Random(42)
    before = [stage.quantizer.projection.weight.detach().clone() for stage in model.stages]
    for step in range(3):
        result = train_step(model, loss, optimizer, clip, step, rng, diagnostics=True, bf16=False)
        assert result.grad_norm > 0 and torch.isfinite(torch.tensor(result.loss))
        assert len(result.intermediate_tiers) == len(result.diagnostics) == 4
    assert all(not param.equal(stage.quantizer.projection.weight) for param, stage in zip(before, model.stages))
    with torch.inference_mode():
        model.eval()
        out = model(clip, 4, diagnostics=True)
        assert all(min(stats.unique_codes_per_block) >= 8 for block in out.blocks for stats in block.diagnostics[2:])
        expected = model.decode(out.blocks)
        torch.testing.assert_close(out.reconstruction, expected, rtol=0, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="native resolution needs CUDA")
@pytest.mark.parametrize("profile,counts", [
    ("fast_f32", (135, 645, 2685, 4725, 8805)),
    ("hd_f16", (135, 645, 2685, 10845)),
])
@torch.inference_mode()
def test_1080p_roundtrip_all_tiers(profile, counts):
    model = PyrAdapTok(PyramidConfig(profile=profile)).cuda().eval()
    x = video(1080, 1920, device="cuda")
    assert model.token_counts((1080, 1920)) == counts
    first = model.encode_block(x[:, :, :4], 1)
    incoming = first.cache
    decode_cache = model.decode_block(first).cache
    second = x[:, :, 4:8]
    full = model.encode_block(second, model.config.max_tier, incoming)
    for tier, count in enumerate(counts):
        output = model(x, tier)
        assert output.reconstruction.shape == x.shape
        assert output.reconstruction.isfinite().all()
        assert all(block.codes.shape == (1, count) for block in output.blocks)
        early = model.encode_block(second, tier, incoming)
        prefix = full.codes[:, :count]
        assert torch.equal(early.codes, prefix)
        decoded = model.decode_codes(prefix, (1080, 1920), cache=decode_cache)
        torch.testing.assert_close(decoded.cache.previous, early.cache.previous, rtol=0, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, pytest.param(BF16, marks=pytest.mark.gpu)])
@torch.inference_mode()
def test_stream_and_full_clip_use_the_same_mixed_tier_history(dtype):
    device = "cuda" if dtype == BF16 else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required by the BF16 comparison")
    model = PyrAdapTok().to(device=device, dtype=dtype).eval()
    x = video(128, 192, frames=15, device=device, dtype=dtype)
    tiers = (4, 0, 2, 1)
    batch = model(x, tiers)
    stream = list(model.stream(x.split(4, dim=2), tiers))
    assert all(torch.equal(stored.codes, streamed.codes) for stored, (streamed, _) in zip(batch.blocks, stream))
    torch.testing.assert_close(
        batch.reconstruction, torch.cat([pixels for _, pixels in stream], dim=2),
        rtol=0, atol=1e-4 if dtype == torch.float32 else 1e-2,
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required to measure stream memory")
@torch.inference_mode()
def test_1080p_stream_memory_is_constant():
    model = PyrAdapTok().cuda().to(BF16).eval()
    x = video(1080, 1920, frames=4, device="cuda", dtype=BF16)

    def peak(blocks):
        torch.cuda.reset_peak_memory_stats()
        plan = tuple(itertools.islice(itertools.cycle((4, 0, 2, 1)), blocks))
        for packed, pixels in model.stream(itertools.repeat(x, blocks), plan):
            assert packed.codes.size(0) == pixels.size(0) == 1
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated()

    peak(4)
    short, long = peak(4), peak(32)
    assert abs(long - short) / short < 0.05
