"""Small SF-AdapTok configuration shared by CPU tests and evidence capture."""

from sf_adaptok import SFAdapTokConfig


def tiny_sf_config() -> SFAdapTokConfig:
    # A 64-pixel tile gives an even 8×8 F8 window for shifted attention.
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
