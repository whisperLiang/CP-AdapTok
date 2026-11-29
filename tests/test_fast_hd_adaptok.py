import pytest
import torch
from torch.nn import functional as F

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
