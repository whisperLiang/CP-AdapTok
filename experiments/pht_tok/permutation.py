"""Quadrant-preserving importance permutation folded into DCVC-UF weights."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import Tensor

from pht_tok.config import RESET_INTERVAL, SKIP_THRESHOLD, official_video_filename
from pht_tok.native.adapter import NativeNetworks, frame_input
from pht_tok.native.units import NativeSchedule


def validate_quadrant_permutation(pi: Tensor, channels: int) -> Tensor:
    if pi.ndim != 1 or pi.numel() != channels or channels % 64 != 0:
        raise ValueError(f"expected 1D permutation of length {channels}")
    pi = pi.to(dtype=torch.long, device="cpu")
    for q_start in range(0, channels, 64):
        block = torch.sort(pi[q_start:q_start + 64]).values
        expected = torch.arange(q_start, q_start + 64, dtype=torch.long)
        if not torch.equal(block, expected):
            raise ValueError(f"permutation crosses 64-channel spatial mask quadrant at {q_start}")
    return pi


def permute_video_state_dict(state_dict: dict[str, Tensor], pi: Tensor, backend: str) -> dict[str, Tensor]:
    """Fold quadrant-preserving channel permutation Y' = Y[:, pi] algebraically into weights."""
    if backend not in ("ld", "hts"):
        raise ValueError("backend must be ld or hts")
    ch_y = 128 if backend == "ld" else 256
    pi = validate_quadrant_permutation(pi, ch_y)
    sd = {k: v.clone() for k, v in state_dict.items()}

    # 1. Encoder output: Y' = Y[:, pi]
    sd["encoder.down.weight"] = sd["encoder.down.weight"][pi]
    sd["encoder.down.bias"] = sd["encoder.down.bias"][pi]

    # 2. HyperEncoder entry DepthConvBlock + pixel_unshuffle(2) down-projection -> Z' == Z
    sd["hyper_encoder.conv.0.dc.0.weight"] = sd["hyper_encoder.conv.0.dc.0.weight"][:, pi]
    sd["hyper_encoder.conv.0.dc.3.weight"] = sd["hyper_encoder.conv.0.dc.3.weight"][pi]
    sd["hyper_encoder.conv.0.dc.3.bias"] = sd["hyper_encoder.conv.0.dc.3.bias"][pi]
    sd["hyper_encoder.conv.0.ffn.0.weight"] = sd["hyper_encoder.conv.0.ffn.0.weight"][:, pi]
    sd["hyper_encoder.conv.0.ffn.2.weight"] = sd["hyper_encoder.conv.0.ffn.2.weight"][pi]
    sd["hyper_encoder.conv.0.ffn.2.bias"] = sd["hyper_encoder.conv.0.ffn.2.bias"][pi]

    down_w = sd["hyper_encoder.conv.1.down.weight"]
    out_z = down_w.shape[0]
    sd["hyper_encoder.conv.1.down.weight"] = (
        down_w.view(out_z, ch_y, 4, 1, 1)[:, pi].reshape(out_z, ch_y * 4, 1, 1)
    )

    # 3. PriorFusion output: [quant_step, scales, means_0] each permuted by pi
    pi_3 = torch.cat([pi, ch_y + pi, 2 * ch_y + pi])
    sd["y_prior_fusion.conv.3.weight"] = sd["y_prior_fusion.conv.3.weight"][pi_3]
    sd["y_prior_fusion.conv.3.bias"] = sd["y_prior_fusion.conv.3.bias"][pi_3]

    # 4. SpatialPrior path
    if backend == "ld":
        pi_4 = torch.cat([pi, ch_y + pi, 2 * ch_y + pi, 3 * ch_y + pi])
        sd["y_spatial_prior.conv.0.adaptor.weight"] = sd["y_spatial_prior.conv.0.adaptor.weight"][:, pi_4]
        sd["y_spatial_prior.conv.2.weight"] = sd["y_spatial_prior.conv.2.weight"][pi]
        sd["y_spatial_prior.conv.2.bias"] = sd["y_spatial_prior.conv.2.bias"][pi]
    else:
        sd["y_spatial_prior_reduction.weight"] = sd["y_spatial_prior_reduction.weight"][pi][:, pi_3]
        sd["y_spatial_prior_reduction.bias"] = sd["y_spatial_prior_reduction.bias"][pi]
        pi_2 = torch.cat([pi, ch_y + pi])
        for idx in (1, 2, 3):
            key = f"y_spatial_prior_adaptor_{idx}.adaptor.weight"
            sd[key] = sd[key][:, pi_2]
        sd["y_spatial_prior.conv.3.weight"] = sd["y_spatial_prior.conv.3.weight"][pi]
        sd["y_spatial_prior.conv.3.bias"] = sd["y_spatial_prior.conv.3.bias"][pi]

    # 5. Decoder entry SubpelConv2x: cancels pi so feature_p, x_hat, memory, ctx are invariant at Full
    sd["decoder.up.conv.0.weight"] = sd["decoder.up.conv.0.weight"][:, pi]

    if "pht_prefix_bias" in sd:
        sd["pht_prefix_bias"] = sd["pht_prefix_bias"][:, :, pi]
    return sd


@torch.inference_mode()
def rank_quadrant_channels(
    weights_dir: Path,
    backend: str,
    rgb_clips: list[Tensor],
    qps: tuple[int, ...] = (16, 32, 48),
    skip_threshold: float = SKIP_THRESHOLD,
) -> tuple[Tensor, dict]:
    """Measure leave-one-channel-out marginal RD slope ΔMSE_c / (ΔBits_c + eps) on Train fit clips."""
    nets = NativeNetworks(weights_dir, backend, skip_threshold, video_filename=official_video_filename(backend))
    video = nets.video
    proxy = video.proxy
    ch_y = 128 if backend == "ld" else 256
    delay = 1 if backend == "ld" else 8

    # Estimate bits per (cdf_index, abs_symbol) from GaussianEncoder scale table
    scales_tbl = video.gaussian_encoder.scale_table.cuda().float()
    delta_mse = torch.zeros(ch_y, dtype=torch.float64, device="cuda")
    delta_bits = torch.zeros(ch_y, dtype=torch.float64, device="cuda")
    total_units = 0

    for clip in rgb_clips:
        units = list(NativeSchedule(delay, reset_interval=RESET_INTERVAL).units(len(clip)))
        for qp in qps:
            first_pkt = nets.encode(clip, units[0], qp)
            first_rec = nets.decode(first_pkt)[0].clone()
            video.clear_dpb()
            video.add_ref_feature_from_frame(first_rec, apply_feature_adaptor=False)
            if proxy is None:
                proxy = video.proxy

            for unit in units[1:min(len(units), 5)]:
                x = frame_input(clip, unit)
                h, w = x.shape[-2:]
                pad_b, pad_r = (-h) % 16, (-w) % 16
                proxy.pht_prepare()
                proxy.pht_analyze(x, qp, pad_b, pad_r)
                z_io, y_q, packed, keep = proxy.pht_symbols(True)
                y_q_full = y_q.clone()

                # Compute per-channel actual symbol bits from CDF scale index & quantized integer
                # packed & keep are in flat NHWC order
                _, _, h16, w16 = y_q_full.shape
                idx_nhwc = (packed & 255).view(1, h16, w16, ch_y).permute(0, 3, 1, 2).long()
                keep_nchw = keep.view(1, h16, w16, ch_y).permute(0, 3, 1, 2)
                sigma = scales_tbl[idx_nhwc.clamp(0, len(scales_tbl) - 1)]
                abs_v = y_q_full.float().abs()
                inv_sqrt2 = -float(2 ** -0.5)
                upper = torch.erfc(inv_sqrt2 * (0.5 - abs_v) / sigma)
                lower = torch.erfc(inv_sqrt2 * (-0.5 - abs_v) / sigma)
                prob = (0.5 * (upper - lower)).clamp_min(1e-9)
                bits_map = (-torch.log2(prob)) * keep_nchw.float()
                ch_bits = bits_map.sum(dim=(0, 2, 3)).to(torch.float64)
                delta_bits += ch_bits

                # Full reconstruction reference for this unit
                proxy.pht_prior(z_io.clone(), qp)
                if backend == "hts":
                    for g in range(4):
                        proxy.pht_group(y_q_full, g)
                    full_frames = torch.cat(list(proxy.pht_render(4, qp, True, False)))[:unit.valid, :, :h, :w].float()
                else:
                    proxy.pht_render(y_q_full, qp, False)
                    full_frames = proxy.pht_display()[:unit.valid, :, :h, :w].float()
                target_yuv = x.view(delay, 3, h, w)[:unit.valid].float()
                base_err = (full_frames - target_yuv).square().mean()

                # Leave-one-channel-out distortion delta
                work = y_q_full.clone()
                for c in range(ch_y):
                    if not bool(keep_nchw[0, c].any()):
                        continue
                    saved = work[:, c].clone()
                    work[:, c].zero_()
                    if backend == "hts":
                        for g in range(4):
                            proxy.pht_group(work, g)
                        drop_frames = torch.cat(list(proxy.pht_render(4, qp, True, False)))[:unit.valid, :, :h, :w].float()
                    else:
                        proxy.pht_render(work, qp, False)
                        drop_frames = proxy.pht_display()[:unit.valid, :, :h, :w].float()
                    err_c = (drop_frames - target_yuv).square().mean()
                    delta_mse[c] += (err_c - base_err).clamp_min(0.0).to(torch.float64)
                    work[:, c].copy_(saved)

                # Advance reference using full reconstruction
                if backend == "hts":
                    for g in range(4):
                        proxy.pht_group(y_q_full, g)
                    proxy.pht_render(4, qp, False, unit.reset)
                else:
                    proxy.pht_render(y_q_full, qp, unit.reset)
                ref_tensors = proxy.audit_reference(unit.reset)
                proxy.pht_load_reference(ref_tensors, unit.reset)
                total_units += 1

    # Normalize marginal RD slope ΔMSE_c / (ΔBits_c + smooth_floor) within each 64-ch quadrant
    eps = float(delta_bits.mean().item()) * 0.05 + 1.0
    scores = (delta_mse / (delta_bits + eps)).cpu()
    perm_blocks = []
    for q_start in range(0, ch_y, 64):
        sub_scores = scores[q_start:q_start + 64]
        order = torch.argsort(sub_scores, descending=True) + q_start
        perm_blocks.append(order)
    pi = validate_quadrant_permutation(torch.cat(perm_blocks), ch_y)
    summary = {
        "backend": backend,
        "channels": ch_y,
        "evaluated_p_units": total_units,
        "qps": list(qps),
        "permutation": pi.tolist(),
        "top8_scores_quadrant0": [float(x) for x in scores[pi[:8]].tolist()],
        "bottom8_scores_quadrant0": [float(x) for x in scores[pi[56:64]].tolist()],
        "mean_delta_bits_per_channel": float(delta_bits.mean().item() / max(total_units, 1)),
        "finite": all(math.isfinite(float(x)) for x in scores.tolist()),
    }
    return pi, summary
