import os
from pathlib import Path

import pytest
import torch

from experiments.pht_tok.permutation import permute_video_state_dict, validate_quadrant_permutation
from third_party.DCVC.src.models.video_model_ht import DMC as HT
from third_party.DCVC.src.models.video_model_ld import DMC as LD
from third_party.DCVC.src.utils.common import ModelStructure, get_state_dict


def test_quadrant_permutation_rejects_cross_quadrant_swaps():
    valid = torch.cat([torch.randperm(64), 64 + torch.randperm(64)])
    assert torch.equal(validate_quadrant_permutation(valid, 128), valid)
    invalid = torch.arange(128)
    invalid[0], invalid[64] = 64, 0
    with pytest.raises(ValueError, match="quadrant"):
        validate_quadrant_permutation(invalid, 128)


@pytest.mark.gpu
@pytest.mark.parametrize(("backend", "ch_y", "delay"), [("ld", 128, 1), ("hts", 256, 8)])
def test_weight_folded_permutation_is_algebraically_exact(backend, ch_y, delay):
    weights = os.environ.get("PHT_WEIGHTS")
    if not weights or not torch.cuda.is_available():
        pytest.skip("requires official checkpoints and CUDA")
    wdir = Path(weights)
    gen = torch.Generator().manual_seed(42)
    blocks = [q + torch.randperm(64, generator=gen) for q in range(0, ch_y, 64)]
    pi = torch.cat(blocks)

    raw_sd = {k: v.double() if v.is_floating_point() else v
              for k, v in get_state_dict(wdir / f"cvpr2026_video_{backend}.pth.tar").items()}
    perm_sd = permute_video_state_dict(raw_sd, pi, backend)

    net_orig = (LD() if backend == "ld" else HT(ModelStructure.HTS)).eval().cuda().double()
    net_perm = (LD() if backend == "ld" else HT(ModelStructure.HTS)).eval().cuda().double()
    net_orig.load_state_dict(raw_sd, strict=True)
    net_perm.load_state_dict(perm_sd, strict=True)

    with torch.no_grad():
        rng = torch.Generator("cuda").manual_seed(99)
        ref = torch.rand((1, 3, 64, 64), device="cuda", dtype=torch.float64, generator=rng) - 0.5
        cur = torch.rand((1, 3 * delay, 64, 64), device="cuda", dtype=torch.float64, generator=rng) - 0.5
        qp = torch.tensor([32], device="cuda", dtype=torch.long)

        for net in (net_orig, net_perm):
            net.clear_dpb()
            net.ref_feature = torch.nn.functional.pixel_unshuffle(ref, 8)

        out_orig = net_orig.forward_one_frame(cur, qp)
        out_perm = net_perm.forward_one_frame(cur, qp)

        orig_x = torch.cat(out_orig["x_hat"], dim=1) if isinstance(out_orig["x_hat"], list) else out_orig["x_hat"]
        perm_x = torch.cat(out_perm["x_hat"], dim=1) if isinstance(out_perm["x_hat"], list) else out_perm["x_hat"]
        assert torch.allclose(orig_x, perm_x, atol=1e-11, rtol=1e-10)
        assert torch.allclose(net_orig.ref_feature, net_perm.ref_feature, atol=1e-11, rtol=1e-10)
