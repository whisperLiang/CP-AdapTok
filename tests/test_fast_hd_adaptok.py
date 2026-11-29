import pytest
import torch
from torch.nn import functional as F

from fast_hd.attention import AsymmetricEncoder, WindowBlock
from fast_hd.cache import StreamingKVCache
from fast_hd.quantization import BSQ, FSQ, VQ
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
