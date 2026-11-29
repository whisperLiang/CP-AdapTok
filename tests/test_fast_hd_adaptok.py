from itertools import product

import pytest
import torch
from torch.nn import functional as F

from fast_hd import FastHDAdapTok, FastHDConfig, FastHDOutput, MatryoshkaSpectralLoss, RouterState
from fast_hd.attention import AsymmetricEncoder, WindowBlock
from fast_hd.cache import StreamingKVCache
from fast_hd.quantization import BSQ, FSQ, VQ
from fast_hd.routing import allocate_tiers
from fast_hd.stem import CausalWaveletConvDecoder, CausalWaveletConvEncoder, haar2d


def test_haar_preserves_energy_and_band_order():
    x = torch.tensor([[[1.0, 3.0], [5.0, 7.0]]])
    bands = torch.stack(haar2d(x))
    torch.testing.assert_close(bands.flatten(), torch.tensor([8.0, -2.0, -4.0, 0.0]))
    torch.testing.assert_close(bands.square().sum(), x.square().sum())


@pytest.mark.parametrize("downsample", [16, 32])
def test_stem_uses_all_four_frames_and_pads_only_at_spatial_borders(downsample):
    torch.manual_seed(0)
    stem = CausalWaveletConvEncoder(3, 32, downsample).eval()
    upsample = CausalWaveletConvDecoder(3, 32, downsample).eval()
    x = torch.rand(1, 3, 4, 35, 61)
    features, _ = stem(x)
    assert features.shape == (1, 32, 1, -(-35 // downsample), -(-61 // downsample))
    output = upsample(features, x.shape[-2:])
    assert output.shape == x.shape
    assert torch.isfinite(output).all()

    for frame in range(4):
        changed = x.clone()
        changed[:, :, frame] += 1
        assert not torch.equal(stem(changed)[0], features)
    padded = F.pad(x, (0, (-61) % downsample, 0, (-35) % downsample))
    torch.testing.assert_close(stem(padded)[0], features, rtol=0, atol=0)


def test_causal_stem_and_upsampler_have_block_local_temporal_receptive_fields():
    torch.manual_seed(1)
    stem = CausalWaveletConvEncoder(3, 32, 16).eval()
    upsample = CausalWaveletConvDecoder(3, 32, 16).eval()
    x = torch.rand(1, 3, 8, 32, 48)
    e, _ = stem(x)
    changed = x.clone()
    changed[:, :, 4:] = torch.randn_like(changed[:, :, 4:])
    new_e, _ = stem(changed)
    torch.testing.assert_close(e[:, :, :1], new_e[:, :, :1], rtol=0, atol=0)
    y = upsample(e, x.shape[-2:])
    new_y = upsample(new_e, x.shape[-2:])
    torch.testing.assert_close(y[:, :, :4], new_y[:, :, :4], rtol=0, atol=0)


@torch.no_grad()
def test_shifted_windows_connect_neighbors_without_wrapping_edges():
    torch.manual_seed(2)
    regular = WindowBlock(32, 4, 4, shift=False).eval()
    shifted = WindowBlock(32, 4, 4, shift=True).eval()
    grid = torch.randn(1, 7, 16, 32)
    changed = grid.clone()
    changed[:, 3, 3] += torch.randn(32)
    regular_before, regular_after = regular(grid), regular(changed)
    torch.testing.assert_close(regular_before[:, :, 4:], regular_after[:, :, 4:], rtol=0, atol=0)

    before, after = shifted(regular_before), shifted(regular_after)
    assert (before[:, :, 4] - after[:, :, 4]).abs().max().item() > 0
    torch.testing.assert_close(before[:, :, 6:], after[:, :, 6:], rtol=0, atol=0)


@torch.no_grad()
def test_query_groups_inside_a_tier_cannot_read_later_groups():
    torch.manual_seed(3)
    encoder = AsymmetricEncoder(32, 4, 2, (64, 128, 256), 64).eval()
    visual = torch.rand(1, 5, 7, 32)
    original = torch.cat(encoder(visual, 256, None), dim=1)
    encoder.queries[192:].add_(torch.randn_like(encoder.queries[192:]))
    perturbed = torch.cat(encoder(visual, 256, None), dim=1)
    torch.testing.assert_close(original[:, :192], perturbed[:, :192], rtol=0, atol=0)
    assert not torch.equal(original[:, 192:], perturbed[:, 192:])
    encoder.queries[191].add_(torch.randn_like(encoder.queries[191]))
    peer_changed = torch.cat(encoder(visual, 256, None), dim=1)
    torch.testing.assert_close(perturbed[:, :128], peer_changed[:, :128], rtol=0, atol=0)
    assert not torch.equal(perturbed[:, 128], peer_changed[:, 128])
    assert not torch.equal(perturbed[:, 192:], peer_changed[:, 192:])
    visual[:, -1, -1] += torch.randn(32)
    distant_change = torch.cat(encoder(visual, 64, None), dim=1)
    assert not torch.equal(perturbed[:, :64], distant_change)


@pytest.mark.parametrize("kind", ["fsq", "bsq", "vq"])
def test_quantizers_roundtrip_codes_and_pass_ste_gradients(kind):
    torch.manual_seed(4)
    quantizer = {"fsq": lambda: FSQ((8, 5, 3, 3)), "bsq": lambda: BSQ(4), "vq": lambda: VQ(4, 32)}[kind]()
    x = torch.randn(2, 19, 4, requires_grad=True)
    result = quantizer(x)
    torch.testing.assert_close(quantizer.dequantize(result.codes), result.values, rtol=0, atol=0)
    assert result.codes.dtype == torch.long
    assert result.codes.min() >= 0 and result.codes.max() < quantizer.codebook_size
    assert quantizer.utilization(result.codes)["used"] == result.codes.unique().numel()
    (result.values.sum() + result.loss).backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    if kind == "vq":
        assert torch.isfinite(quantizer.codebook.weight.grad).all()


def test_cache_evicts_whole_blocks_and_keeps_streams_independent():
    first, second = StreamingKVCache(2), StreamingKVCache(2)
    assert first.read() is None and second.read() is None
    for count in (2, 4, 8):
        keys = torch.full((1, 2, count, 4), float(count))
        first.append((keys, -keys))
    keys, values = first.read()
    assert len(first) == 2 and first.num_tokens == 12
    assert keys[0, 0, :, 0].tolist() == [4.0] * 4 + [8.0] * 8
    torch.testing.assert_close(values, -keys, rtol=0, atol=0)
    assert len(second) == 0
    first.clear()
    assert len(first) == first.num_tokens == 0
    assert first.read() is None


@pytest.mark.parametrize("budget", [192, 399, 448, 768, 2048])
def test_discrete_ipal_matches_exhaustive_global_optimum(budget):
    tiers = (64, 128, 256)
    losses = torch.tensor([[9.0, 7.0, 0.0], [8.0, 1.0, 0.5], [8.0, 7.0, 1.0]])
    chosen = allocate_tiers(losses, tiers, budget)

    def cost(plan):
        return sum(float(losses[i, tiers.index(n)]) for i, n in enumerate(plan))

    assert len(chosen) == 3 and sum(chosen) <= budget
    assert cost(chosen) == min(cost(plan) for plan in product(tiers, repeat=3) if sum(plan) <= budget)


def test_discrete_ipal_rejects_infeasible_budget_and_nonfinite_scores():
    scores = torch.zeros(2, 2)
    with pytest.raises(ValueError, match="budget"):
        allocate_tiers(scores, (64, 128), 127)
    scores[1, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        allocate_tiers(scores, (64, 128), 128)


def _model(**kwargs):
    return FastHDAdapTok(FastHDConfig(width=32, heads=4, window_size=4, **kwargs))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@torch.inference_mode()
def test_fp32_early_exit_matches_every_full_prefix_and_skips_tail_queries(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(5)
    model = _model().to(device).eval()
    x = torch.rand(1, 3, 4, 48, 72, device=device)
    previous = torch.rand_like(x)
    counts = []
    handle = model.encoder.layers[0].cross.q.register_forward_hook(
        lambda _module, _inputs, output: counts.append(output.size(1))
    )
    for tier in model.config.tiers:
        cache = model.new_cache()
        model.encode_block(previous, 64, cache)
        counts.clear()
        short = model.encode_block(x, tier, cache)
        assert sum(counts) == tier
        assert cache.num_tokens == 64 + tier

        cache.clear()
        model.encode_block(previous, 64, cache)
        full = model.encode_block(x, model.config.tiers[-1], cache)
        torch.testing.assert_close(short.values, full.values[:, :tier], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(short.codes, full.codes[:, :tier], rtol=0, atol=0)
    handle.remove()


@torch.inference_mode()
def test_previous_retained_prefix_changes_the_next_block():
    torch.manual_seed(6)
    model = _model(max_tokens_per_block=256).eval()
    x, y = torch.rand(2, 3, 4, 49, 67).split(1)
    short_history, long_history = model.new_cache(), model.new_cache()
    short = model.encode_block(x, 64, short_history)
    long = model.encode_block(x, 256, long_history)
    assert short_history.num_tokens == 64 and long_history.num_tokens == 256
    torch.testing.assert_close(short.values, long.values[:, :64], rtol=0, atol=0)
    short_next = model.encode_block(y, 64, short_history)
    long_next = model.encode_block(y, 64, long_history)
    assert not torch.equal(short_next.codes, long_next.codes)
    torch.testing.assert_close(
        model.decode_codes(long.codes[:, :64], long.output_size), model.decode_block(short)
    )


@torch.inference_mode()
def test_decoder_only_projects_retained_tokens_and_refines_longer_prefixes():
    torch.manual_seed(14)
    model = _model().eval()
    x = torch.rand(1, 3, 4, 40, 69)
    block = model.encode_block(x, 1024)
    reads = []
    refinement = []
    hooks = [
        layer.kv.register_forward_pre_hook(lambda _, args: reads.append(args[0].size(1)))
        for layer in model.decoder.cross
    ]
    hooks.extend(
        window.register_forward_pre_hook(lambda _, args: refinement.append(args[0].shape[1:3]))
        for window in model.decoder.windows
    )
    passes = []
    for tier in model.config.tiers:
        reads.clear()
        refinement.clear()
        result = model.decode_codes(block.codes[:, :tier], block.output_size)
        assert result.shape == x.shape
        assert reads == [tier, tier]
        assert set(refinement) == {(2, 3)}
        passes.append(len(refinement))
    for hook in hooks:
        hook.remove()
    assert passes == [2, 3, 4, 5, 6]


@pytest.mark.parametrize(
    ("device", "dtype"),
    [("cpu", torch.float32), pytest.param("cuda", torch.bfloat16, marks=pytest.mark.gpu)],
)
@torch.inference_mode()
def test_strict_temporal_causality_end_to_end(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(7)
    model = _model(max_tokens_per_block=256).to(device=device, dtype=dtype).eval()
    x = torch.rand(1, 3, 12, 45, 71, device=device, dtype=dtype)
    noisy = x.clone()
    noisy[:, :, 8:] = torch.randn_like(noisy[:, :, 8:])
    budgets = (64, 128, 256)
    original, changed = model(x, budgets), model(noisy, budgets)
    for a, b in zip(original.blocks[:2], changed.blocks[:2], strict=True):
        assert (a.values - b.values).abs().max().item() == 0
        assert torch.equal(a.codes, b.codes)
    assert (original.reconstruction[:, :, :8] - changed.reconstruction[:, :, :8]).abs().max().item() == 0
    assert not torch.equal(original.blocks[-1].codes, changed.blocks[-1].codes)


@pytest.mark.parametrize(
    ("device", "dtype", "atol"),
    [
        ("cpu", torch.float32, 1e-4),
        pytest.param("cuda", torch.float32, 1e-4, marks=pytest.mark.gpu),
        pytest.param("cuda", torch.bfloat16, 1e-2, marks=pytest.mark.gpu),
    ],
)
@torch.inference_mode()
def test_streaming_matches_full_clip_with_variable_tiers_and_partial_tail(device, dtype, atol):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(8)
    model = _model(max_tokens_per_block=256).to(device=device, dtype=dtype).eval()
    x = torch.rand(1, 3, 15, 37, 77, device=device, dtype=dtype)
    budgets = (64, 256, 128, 64)
    full = model(x, budgets)
    cache = StreamingKVCache(max_window_blocks=4)
    reconstructions = []
    for frames, tier, expected in zip(x.split(4, dim=2), budgets, full.blocks, strict=True):
        block = model.encode_block(frames, tier, cache)
        torch.testing.assert_close(block.codes, expected.codes, rtol=0, atol=0)
        torch.testing.assert_close(block.values, expected.values, rtol=0, atol=atol)
        reconstructions.append(model.decode_codes(block.codes, block.output_size, block.frames))
    assert len(cache) == 4 and cache.num_tokens == sum(budgets)
    reconstruction = torch.cat(reconstructions, dim=2)
    assert reconstruction.shape == x.shape
    torch.testing.assert_close(reconstruction, full.reconstruction, rtol=0, atol=atol)


@torch.inference_mode()
def test_online_routing_precedes_transformer_and_offline_reencodes_selected_tiers():
    torch.manual_seed(9)
    model = _model(max_tokens_per_block=256).eval()
    x = torch.rand(1, 3, 12, 51, 69)
    trace = []
    route_hook = model.router.register_forward_pre_hook(lambda _module, inputs: trace.append(inputs[1]))
    encoder_hook = model.encoder.register_forward_pre_hook(lambda _module, inputs: trace.append(inputs[1]))
    streamed = list(model.stream(x.split(4, dim=2)))
    route_hook.remove()
    encoder_hook.remove()
    assert trace[0] is None and trace[2].shape == (1, model.config.width)
    assert tuple(trace[1::2]) == tuple(block.num_tokens for block, _ in streamed)
    online = model(x)
    for (block, _), equivalent in zip(streamed, online.blocks, strict=True):
        torch.testing.assert_close(block.codes, equivalent.codes, rtol=0, atol=0)

    budget = 448
    plan = allocate_tiers(model.score_tiers(x), model.config.tiers, budget)
    selected = model.encode_offline(x, budget)
    assert tuple(block.num_tokens for block in selected) == plan
    for block, expected in zip(selected, model.encode(x, plan), strict=True):
        torch.testing.assert_close(block.codes, expected.codes, rtol=0, atol=0)


@torch.inference_mode()
def test_bad_input_does_not_advance_stream_state():
    model = _model(max_tokens_per_block=128).eval()
    cache, router = model.new_cache(), RouterState()
    x = torch.zeros(1, 3, 4, 31, 33)
    with pytest.raises(ValueError, match="tier"):
        model.encode_block(x, 65, cache, router_state=router)
    with pytest.raises(ValueError, match="4 frames"):
        model.encode_block(x.repeat(1, 1, 2, 1, 1), 64, cache)
    with pytest.raises(ValueError, match="one tier per block"):
        model.encode(x, (64, 128))
    assert len(cache) == 0 and router.previous is None


@torch.inference_mode()
def test_short_tier_ignores_haar_high_bands_and_long_tier_penalizes_them():
    model = _model(max_tokens_per_block=256).eval()
    x = torch.zeros(1, 3, 4, 32, 32)
    checkerboard = (torch.arange(32) % 2).float() * 2 - 1
    prediction = x + 0.1 * checkerboard
    objective = MatryoshkaSpectralLoss(lpips_weight=0)
    short = FastHDOutput(prediction, model.encode(x, 128))
    long = FastHDOutput(prediction, model.encode(x, 256))
    torch.testing.assert_close(objective(short, x), torch.tensor(0.0), rtol=0, atol=0)
    assert objective(long, x).item() > 0.1


@pytest.mark.parametrize("quantizer", ["fsq", "bsq"])
def test_two_optimizer_steps_train_all_parameters_and_backpropagate_through_retained_history(quantizer):
    torch.manual_seed(10)
    model = _model(quantizer=quantizer, max_tokens_per_block=256).train()
    objective = MatryoshkaSpectralLoss(lpips_weight=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.rand(2, 3, 12, 35, 51)
    for budgets in ((64, 64, 64), (128, 64, 256)):
        optimizer.zero_grad(set_to_none=True)
        output = model(x, budgets)
        (earlier,) = torch.autograd.grad(
            output.reconstruction[:, :, 4:8].sum(), output.blocks[0].values, retain_graph=True
        )
        assert earlier.isfinite().all() and earlier.abs().sum() > 0
        loss = objective(output, x)
        assert loss.isfinite()
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None and param.grad.isfinite().all(), name
        optimizer.step()

    sampled = model(x)
    assert all(block.num_tokens in model.config.tiers for block in sampled.blocks)
    assert all(block.router_distortion is not None for block in sampled.blocks)


@pytest.mark.gpu
def test_real_lpips_has_gradients_in_bf16_training():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("lpips")
    torch.manual_seed(11)
    model = _model(max_tokens_per_block=256).cuda().train()
    x = torch.rand(1, 3, 8, 64, 64, device="cuda")
    objective = MatryoshkaSpectralLoss().cuda().train()
    perceptual = []
    handle = objective.perceptual.register_forward_hook(lambda _, __, output: perceptual.append(output))
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = model(x, (64, 256))
        loss = objective(output, x)
    loss.backward()
    handle.remove()
    assert len(perceptual) == 1 and perceptual[0].isfinite().all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("downsample", [16, 32])
@torch.inference_mode()
def test_1080p_16_frame_auto_padding_and_crop(downsample):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(12)
    model = FastHDAdapTok(FastHDConfig(spatial_downsample=downsample)).to("cuda", torch.bfloat16).eval()
    x = torch.rand(1, 3, 16, 1080, 1920, device="cuda", dtype=torch.bfloat16)
    stem, _ = model.stem(x[:, :, :4])
    assert stem.shape[-2:] == (1088 // downsample, 1920 // downsample)
    result = model(x, 64)
    assert result.reconstruction.shape == x.shape
    assert result.reconstruction.isfinite().all()
    assert [block.num_tokens for block in result.blocks] == [64] * 4


@pytest.mark.gpu
@pytest.mark.slow
@torch.inference_mode()
def test_1080p_streaming_peak_memory_plateaus_past_the_cache_window():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(13)
    model = FastHDAdapTok().to("cuda", torch.bfloat16).eval()
    x = torch.rand(1, 3, 4, 1080, 1920, device="cuda", dtype=torch.bfloat16)
    tier = 1024

    def peak(block_count):
        cache = StreamingKVCache(4)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(block_count):
            block = model.encode_block(x, tier, cache)
            pixels = model.decode_block(block)
            assert pixels.shape == x.shape
            del pixels, block
        torch.cuda.synchronize()
        assert len(cache) == 4 and cache.num_tokens == 4 * tier
        return torch.cuda.max_memory_allocated()

    _ = peak(6)
    short, long = peak(4), peak(32)
    assert long <= short + 8 * 2**20, (short, long)
