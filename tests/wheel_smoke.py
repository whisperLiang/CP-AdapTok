"""Exercise the installed package with core dependencies and no source checkout imports."""

from importlib.util import find_spec

import torch

from sf_adaptok import SFAdapTok, SFAdapTokConfig, StreamState, TokenPacket


@torch.inference_mode()
def main() -> None:
    assert all(find_spec(name) is None for name in ("lpips", "third_party", "cv2"))
    config = SFAdapTokConfig(
        pretrained_checkpoint=None,
        tile_pixels=32,
        vit_dim=32,
        vit_depth=1,
        vit_heads=2,
        vq_dim=4,
        codebook_size=128,
        lora_rank=0,
        width_f8=16,
        width_f4=16,
        width_f2=8,
        seamless_heads=2,
        pre_context_depth=1,
        dec_fusion_depth=1,
        stage_b_dim=16,
        stage_b_depth=1,
        stage_b_heads=2,
        slice_tokens=2,
        foundation_tokens_per_window=8,
        tier_tokens_per_window=(2, 8, 24, 40),
    )
    torch.manual_seed(5)
    model = SFAdapTok(config, load_pretrained=False).eval()
    video = torch.rand(1, 3, 5, 27, 31)
    outputs = tuple(model.forward_stream(video.split(4, dim=2), tiers=(0, config.max_tier)))
    assert isinstance(outputs[0][0].packet, TokenPacket)
    assert isinstance(outputs[0][1].cache, StreamState)
    assert torch.cat([decoded.reconstruction for _, decoded in outputs], dim=2).shape == video.shape
    assert [encoded.packet.num_tokens for encoded, _ in outputs] == [2, 40]


if __name__ == "__main__":
    main()
