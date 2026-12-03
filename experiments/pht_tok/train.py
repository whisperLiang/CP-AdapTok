"""Train the formal PHT-Tok checkpoint for one backend."""

from __future__ import annotations

import argparse
import math
import os
import random
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from io import BytesIO
from itertools import chain, islice
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset

from common.artifacts import write_json
from common.data import AuditedFrames, dataset_path, require_unsealed_path
from common.inputs import PLAN, Clip, frozen_data, inputs, json_at, source_clips
from experiments.pht_tok.checkpoints import (
    copy_checkpoint,
    directory_lock,
    verify_base_weights,
    write_checkpoint,
)
from experiments.pht_tok.permutation import permute_video_state_dict, rank_quadrant_channels
from pht_tok.config import (
    CHECKPOINT_FILENAMES,
    NATIVE_FRAMES,
    SKIP_THRESHOLD,
    load_manifest,
    official_video_filename,
)
from pht_tok.integrity import sha256_file
from third_party.DCVC.src.layers.layers import QuantFunc, mse_8frames_sum
from third_party.DCVC.src.models.image_model import DMCI
from third_party.DCVC.src.models.video_model_ht import DMC as HT
from third_party.DCVC.src.models.video_model_ld import DMC as LD
from third_party.DCVC.src.utils.common import (
    ModelStructure,
    get_state_dict,
    get_training_lambdas,
    set_torch_env,
)
from third_party.DCVC.src.utils.transforms import rgb2ycbcr, ycbcr2rgb


def load_strict_train_sequences(min_frames: int, *, reader: AuditedFrames | None = None) -> list[dict]:
    """Load Train-only sequences from cpat_train.json, strictly excluding Calibration, Validation, and Test."""
    plan = json_at(PLAN)
    holdout_ids = {row["video"] for row in plan["training"]["holdout"]}
    if reader is None:
        reader, _, _ = frozen_data()
    sequences = []
    for cid, rec in reader.catalog("train").items():
        if rec["role"] != "train" or cid in holdout_ids:
            continue
        seq_dir = require_unsealed_path(dataset_path(rec["path"]))
        if not seq_dir.is_dir():
            continue
        files = [seq_dir / frame["file"] for frame in rec["frame_hashes"]]
        if len(files) >= min_frames:
            w, h = rec["resolution"]
            sequences.append({"content_id": cid, "files": files, "width": w, "height": h})
    if not sequences:
        raise RuntimeError("No eligible Train sequences found")
    return sequences


class VideoCropDataset(Dataset):
    """Random spatio-temporal crop dataset strictly restricted to non-holdout Train clips."""

    def __init__(self, sequences: list[dict], seq_len: int, patch_h: int, patch_w: int, steps_per_epoch: int,
                 *, reader: AuditedFrames):
        self.sequences = sequences
        self.seq_len = seq_len
        self.patch_h = patch_h
        self.patch_w = patch_w
        self.steps = steps_per_epoch
        self.reader = reader

    def __len__(self) -> int:
        return self.steps

    def _rgb(self, video: str, index: int) -> np.ndarray:
        raw = self.reader.verified_frame_bytes("train", video, index)
        with Image.open(BytesIO(raw)) as frame:
            return np.asarray(frame.convert("RGB"), dtype=np.uint8)

    def __getitem__(self, idx: int) -> Tensor:
        seq = self.sequences[random.randrange(len(self.sequences))]
        files = seq["files"]
        max_start = len(files) - self.seq_len
        start = random.randint(0, max_start)
        flip = random.random() < 0.5

        first_img = self._rgb(seq["content_id"], start)
        h, w, _ = first_img.shape
        y0 = random.randint(0, max(0, h - self.patch_h))
        x0 = random.randint(0, max(0, w - self.patch_w))

        crops = []
        for offset in range(self.seq_len):
            arr = (
                first_img
                if offset == 0
                else self._rgb(seq["content_id"], start + offset)
            )
            patch = arr[y0:y0 + self.patch_h, x0:x0 + self.patch_w]
            if patch.shape[0] < self.patch_h or patch.shape[1] < self.patch_w:
                pad_b = max(0, self.patch_h - patch.shape[0])
                pad_r = max(0, self.patch_w - patch.shape[1])
                patch = np.pad(patch, ((0, pad_b), (0, pad_r), (0, 0)), mode="edge")
            if flip:
                patch = patch[:, ::-1, :]
            crops.append(torch.from_numpy(np.ascontiguousarray(patch)).permute(2, 0, 1))
        return torch.stack(crops, dim=0)


class SmoothPrefixMod(nn.Module):
    """Smooth 5-basis QP modulation across QPs 0..63 with lossless warm-start materialization."""

    phi: Tensor
    slot_mask: Tensor
    base_bias: Tensor
    base_scale: Tensor

    def __init__(self, init_bias: Tensor, init_scale: Tensor):
        super().__init__()
        _, slots, ch_y = init_bias.shape
        ch_d = init_scale.shape[2]
        u = torch.linspace(0.0, 1.0, 64, dtype=torch.float32)
        phi = torch.stack(
            [torch.ones_like(u), u, u * u, torch.sin(math.pi * u), torch.cos(math.pi * u)], dim=1
        )
        slot_mask = torch.ones((1, slots, 1), dtype=torch.float32)
        slot_mask[:, 15, :] = 0.0
        self.register_buffer("phi", phi)
        self.register_buffer("slot_mask", slot_mask)
        self.register_buffer("base_bias", init_bias.float().clone())
        self.register_buffer("base_scale", init_scale.float().clone())
        self.bias_coef = nn.Parameter(torch.zeros((5, slots, ch_y), dtype=torch.float32))
        self.bias_res = nn.Parameter(torch.zeros((64, slots, ch_y), dtype=torch.float32))
        self.scale_coef = nn.Parameter(torch.zeros((5, slots, ch_d), dtype=torch.float32))
        self.scale_res = nn.Parameter(torch.zeros((64, slots, ch_d), dtype=torch.float32))

    def tables(self) -> tuple[Tensor, Tensor]:
        d_bias = torch.einsum("qb,bsc->qsc", self.phi, self.bias_coef) + 0.25 * self.bias_res
        d_scale = torch.einsum("qb,bsc->qsc", self.phi, self.scale_coef) + 0.25 * self.scale_res
        bias = (self.base_bias + d_bias) * self.slot_mask
        scale = 1.0 + (self.base_scale - 1.0 + d_scale) * self.slot_mask
        return bias, scale


def attach_prefix_mod(net: Any, backend: str) -> None:
    ch_y = 128 if backend == "ld" else 256
    ch_d = 256 if backend == "ld" else 512
    if not hasattr(net, "pht_prefix_bias"):
        bias = torch.zeros((64, 16, ch_y), dtype=torch.float32)
        net.register_parameter("pht_prefix_bias", nn.Parameter(bias))
    if not hasattr(net, "pht_prefix_scale"):
        scale = torch.ones((64, 16, ch_d), dtype=torch.float32)
        net.register_parameter("pht_prefix_scale", nn.Parameter(scale))


def build_stage_band_masks(
    net: Any, backend: str, bsz: int, ch_y: int, h16: int, w16: int, layers: int, device: torch.device
) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...], tuple[Tensor, ...]]:
    """Return (native_masks, group_masks[0..K-1], cumulative_masks[0..K-1]) matching C++ PartitionPlan."""
    if backend == "ld":
        native_masks = tuple(net.get_mask_2x(bsz, ch_y, h16, w16, device))
    else:
        native_masks = tuple(net.get_mask_4x(bsz, ch_y, h16, w16, device))
    m_count = len(native_masks)
    partitions = layers // m_count
    band_width = 64 // partitions
    ch_idx = torch.arange(ch_y, device=device).view(1, ch_y, 1, 1)
    band_of_ch = (ch_idx % 64) // band_width

    group_masks = []
    cum_masks = []
    running = torch.zeros((bsz, ch_y, h16, w16), dtype=torch.float32, device=device)
    for stage in range(layers):
        m_idx, b_idx = divmod(stage, partitions)
        g_mask = (native_masks[m_idx] & (band_of_ch == b_idx)).float()
        running = running + g_mask
        group_masks.append(g_mask)
        cum_masks.append(running.clamp(0.0, 1.0))
    return native_masks, tuple(group_masks), tuple(cum_masks)


def hybrid_distortion(
    net: Any,
    x_yuv: Tensor,
    x_hat_yuv: Tensor,
    rgb_weight: float = 0.6,
    lpips_net: nn.Module | None = None,
    eta_lpips: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Return (mse_dist, lpips_dist) matching DCVC-UF's 3x MSE scaling plus optional LPIPS."""
    d_dcvc = net.get_mse(x_yuv, x_hat_yuv)
    lp_val = torch.zeros_like(d_dcvc)
    if rgb_weight > 0.0 or (lpips_net is not None and eta_lpips > 0.0):
        org_rgb = ycbcr2rgb(x_yuv + 0.5, clamp=True)
        rec_rgb = ycbcr2rgb(x_hat_yuv + 0.5, clamp=True)
        # 1.95 matches DCVC-UF's official get_mse scale while aligning 100% with RGB PSNR
        d_rgb = 1.95 * (org_rgb - rec_rgb).square().mean(dim=(1, 2, 3))
        dist = (1.0 - rgb_weight) * d_dcvc + rgb_weight * d_rgb
        if lpips_net is not None and eta_lpips > 0.0:
            lp_val = lpips_net(org_rgb * 2.0 - 1.0, rec_rgb * 2.0 - 1.0).view(-1)
        return dist, lp_val
    return d_dcvc, lp_val


def forward_ordered_unit(
    net: Any,
    backend: str,
    x_unit: Tensor,
    qp: Tensor,
    lambdas_q: Tensor,
    layers: int,
    k_ref: int,
    k_mids: list[int],
    omega: Tensor,
    weights_3: tuple[float, float, float],
    alphas: tuple[float, ...],
    poc_idx: int,
    skip_thres: float = 0.15,
    rgb_weight: float = 0.6,
    lpips_net: nn.Module | None = None,
    etas: tuple[float, ...] | None = None,
    mono_gamma: float = 0.05,
) -> tuple[Tensor, dict[str, float]]:
    """One encode, exact K-tier analytical rate, multi-prefix decodes + closed-loop ref update."""
    bsz, _, h, w = x_unit.shape
    pixel_num = float(h * w)
    device = x_unit.device

    q_encoder = net.index_select_dim0(net.q_encoder, qp)
    q_decoder = net.index_select_dim0(net.q_decoder, qp)
    q_feature = net.index_select_dim0(net.q_feature, qp)
    net.apply_feature_adaptor()

    y = net.encoder(x_unit, net.ctx, q_encoder)
    z = net.hyper_encoder(y)
    z_hat = QuantFunc.apply(z)
    common_params = net.res_prior_param_decoder(z_hat, net.memory, q_feature)

    q_enc, q_dec, scales, means_0 = net.separate_prior_video(common_params)
    y_scaled = y * q_enc
    _, ch_y, h16, w16 = y.shape
    native_masks, group_masks, cum_masks = build_stage_band_masks(
        net, backend, bsz, ch_y, h16, w16, layers, device
    )

    # Official DCVC-UF straight-through quantization (allows inactive sub-bands to contribute during joint optimization)
    if backend == "ld":
        m0, m1 = native_masks
        y_res_0, y_q_0, y_hat_0, s_hat_0 = net.process_with_mask(y_scaled, scales, means_0, m0)
        means_1 = net.y_spatial_prior(y_hat_0, common_params)
        y_res_1, y_q_1, _, s_hat_1 = net.process_with_mask(y_scaled, scales, means_1, m1)
        y_res = y_res_0 + y_res_1
        y_q_eff = y_q_0 + y_q_1
        scales_hat = s_hat_0 + s_hat_1
        red_params = None
    else:
        m0, m1, m2, m3 = native_masks
        red_params = net.y_spatial_prior_reduction(common_params)
        y_res_0, y_q_0, yh0, s0 = net.process_with_mask(y_scaled, scales, means_0, m0)
        yh_acc = yh0
        means_1 = net.y_spatial_prior(net.y_spatial_prior_adaptor_1(yh_acc, red_params))
        y_res_1, y_q_1, yh1, s1 = net.process_with_mask(y_scaled, scales, means_1, m1)
        yh_acc = yh_acc + yh1
        means_2 = net.y_spatial_prior(net.y_spatial_prior_adaptor_2(yh_acc, red_params))
        y_res_2, y_q_2, yh2, s2 = net.process_with_mask(y_scaled, scales, means_2, m2)
        yh_acc = yh_acc + yh2
        means_3 = net.y_spatial_prior(net.y_spatial_prior_adaptor_3(yh_acc, red_params))
        y_res_3, y_q_3, _, s3 = net.process_with_mask(y_scaled, scales, means_3, m3)
        y_res = (y_res_0 + y_res_1) + (y_res_2 + y_res_3)
        y_q_eff = (y_q_0 + y_q_1) + (y_q_2 + y_q_3)
        scales_hat = (s0 + s1) + (s2 + s3)

    # Analytical cumulative prefix rate across all K groups
    bits_y_map = net.get_y_bits(net.add_noise(y_res), scales_hat)
    bits_z_map = net.get_z_bits(net.add_noise(z), qp)
    bpp_z = bits_z_map.sum(dim=(1, 2, 3)) / pixel_num
    weighted_bpp_y = torch.zeros_like(bpp_z)
    bpp_ref = bpp_z.detach().clone()
    bpp_full = bpp_z.detach().clone()
    for j in range(layers):
        dr_j = (bits_y_map * group_masks[j]).sum(dim=(1, 2, 3)) / pixel_num
        weighted_bpp_y = weighted_bpp_y + omega[j] * dr_j
        if j < k_ref:
            bpp_ref = bpp_ref + dr_j.detach()
        bpp_full = bpp_full + dr_j.detach()
    rate_term = bpp_z + weighted_bpp_y

    def decode_stage(stage: int) -> tuple[Tensor | list[Tensor], Tensor]:
        pi_k = cum_masks[stage - 1]
        yq_k = y_q_eff * pi_k
        if backend == "ld":
            m0, m1 = native_masks
            yh_0 = (yq_k + means_0) * m0
            m1_k = net.y_spatial_prior(yh_0, common_params)
            yh_k = (yh_0 + (yq_k + m1_k) * m1) * q_dec
        else:
            m0, m1, m2, m3 = native_masks
            assert red_params is not None
            yh = (yq_k + means_0) * m0
            m1_k = net.y_spatial_prior(net.y_spatial_prior_adaptor_1(yh, red_params))
            yh = yh + (yq_k + m1_k) * m1
            m2_k = net.y_spatial_prior(net.y_spatial_prior_adaptor_2(yh, red_params))
            yh = yh + (yq_k + m2_k) * m2
            m3_k = net.y_spatial_prior(net.y_spatial_prior_adaptor_3(yh, red_params))
            yh_k = (yh + (yq_k + m3_k) * m3) * q_dec

        slot = (stage * 16) // layers - 1
        if slot < 15:
            if hasattr(net, "prefix_mod_helper"):
                b_tbl, s_tbl = net.prefix_mod_helper.tables()
            else:
                b_tbl, s_tbl = net.pht_prefix_bias, net.pht_prefix_scale
            bias = b_tbl.index_select(0, qp)[:, slot, :, None, None]
            scale = s_tbl.index_select(0, qp)[:, slot, :, None, None]
            yh_in = yh_k + (1.0 - pi_k) * bias
            q_dec_eff = q_decoder * scale
        else:
            yh_in = yh_k
            q_dec_eff = q_decoder
        feat = net.decoder(yh_in, net.ctx, q_dec_eff)
        x_hat = net.recon_head(feat)
        return x_hat, feat

    def unit_dist(x_hat_stage: Tensor | list[Tensor], stage: int) -> tuple[Tensor, Tensor]:
        eta_k = 0.0 if etas is None else etas[stage - 1]
        if backend == "ld":
            assert isinstance(x_hat_stage, Tensor)
            index_map = (0, 1, 0, 2, 0, 2, 0, 2)
            dist_weights = (0.52, 1.33, 0.83)
            dw = dist_weights[index_map[poc_idx % 8]]
            d_m, d_l = hybrid_distortion(net, x_unit, x_hat_stage, rgb_weight, lpips_net, eta_k)
            return d_m * dw, d_l * dw
        assert isinstance(x_hat_stage, list)
        x_split = x_unit.chunk(8, dim=1)
        pairs = [
            hybrid_distortion(net, x_one, xh_one, rgb_weight, lpips_net, eta_k)
            for x_one, xh_one in zip(x_split, x_hat_stage, strict=True)
        ]
        d_m = mse_8frames_sum([p[0] for p in pairs], [1.5, 0.16, 0.4])
        d_l = mse_8frames_sum([p[1] for p in pairs], [1.5, 0.16, 0.4])
        return d_m, d_l

    xh_ref, feat_ref = decode_stage(k_ref)
    xh_mids = [decode_stage(km)[0] for km in k_mids]
    xh_full, _ = decode_stage(layers)

    # Closed-loop temporal state strictly anchored to k_ref!
    net.set_ref_feature(feat_ref, reset_feature_memory=False)

    d_ref, lp_ref = unit_dist(xh_ref, k_ref)
    mid_evals = [unit_dist(xh_m, km) for xh_m, km in zip(xh_mids, k_mids, strict=True)]
    d_full, lp_full = unit_dist(xh_full, layers)

    w_ref, w_mid_total, w_full = weights_3
    w_each_mid = w_mid_total / max(len(k_mids), 1)
    mse_term = lambdas_q * (
        w_ref * alphas[k_ref - 1] * d_ref
        + sum(w_each_mid * alphas[km - 1] * dm for km, (dm, _) in zip(k_mids, mid_evals, strict=True))
        + w_full * alphas[layers - 1] * d_full
    )
    if etas is not None and lpips_net is not None:
        lp_scale = lambdas_q.pow(0.40)
        lp_term = lp_scale * (
            w_ref * etas[k_ref - 1] * lp_ref
            + sum(w_each_mid * etas[km - 1] * lm for km, (_, lm) in zip(k_mids, mid_evals, strict=True))
            + w_full * etas[layers - 1] * lp_full
        )
    else:
        lp_term = torch.zeros_like(mse_term)

    stage_pairs = [
        (k_ref, d_ref),
        *((km, dm) for km, (dm, _) in zip(k_mids, mid_evals, strict=True)),
        (layers, d_full),
    ]
    ordered = sorted(stage_pairs, key=lambda t: t[0])
    mono_term = torch.zeros_like(d_full)
    for (_, d_lo), (_, d_hi) in zip(ordered[:-1], ordered[1:], strict=True):
        mono_term = mono_term + F.relu(d_hi - d_lo)

    total_cost = rate_term + mse_term + lp_term + mono_gamma * lambdas_q * mono_term
    loss = total_cost.mean()
    d_mid_avg = sum(dm.detach().mean().item() for dm, _ in mid_evals) / max(len(mid_evals), 1)
    lp_mid_avg = sum(lm.detach().mean().item() for _, lm in mid_evals) / max(len(mid_evals), 1)
    stats = {
        "loss": float(loss.detach().item()),
        "bpp_ref": float(bpp_ref.mean().item()),
        "bpp_full": float(bpp_full.mean().item()),
        "d_ref": float(d_ref.detach().mean().item()),
        "d_mid": float(d_mid_avg),
        "d_full": float(d_full.detach().mean().item()),
        "lp_mid": float(lp_mid_avg),
    }
    return loss, stats


def configure_trainable_params(
    net: Any, joint: bool, base_lr: float
) -> tuple[list[dict[str, Any]], list[nn.Parameter]]:
    """Use the original decoder-only or joint learning rates."""
    prefixes = (
        ("feature_adaptor_i.", "feature_adaptor_m.", "feature_extractor.",
         "encoder.", "hyper_encoder.", "hyper_decoder.", "temporal_prior_encoder.",
         "y_prior_fusion.", "y_spatial_prior", "decoder.", "recon_head.", "bit_estimator_z."),
        ("q_encoder", "q_decoder", "q_feature"),
    ) if joint else (("decoder.",), ("recon_head.",))
    rates = (1.0, 0.5) if joint else (0.25, 1.0)
    decay = (1e-6, 0.0) if joint else (1e-6, 1e-6)
    net.requires_grad_(False)
    groups: list[dict[str, Any]] = []
    for names, rate, weight_decay in zip((*prefixes, ("prefix_mod_helper.",)), (*rates, 6.0), (*decay, 0.0),
                                          strict=True):
        parameters = [parameter.requires_grad_(True) for name, parameter in net.named_parameters()
                      if name.startswith(names)]
        groups.append({"params": parameters, "lr": base_lr * rate, "weight_decay": weight_decay})
    return groups, [parameter for group in groups for parameter in group["params"]]


def enforce_neutral_full_prefix_mod(net: Any) -> None:
    """Materialize SmoothPrefixMod (if present) and keep slot 15 neutral: bias=0, scale=1."""
    with torch.no_grad():
        if hasattr(net, "prefix_mod_helper"):
            b_tbl, s_tbl = net.prefix_mod_helper.tables()
            net.pht_prefix_bias.data.copy_(b_tbl)
            net.pht_prefix_scale.data.copy_(s_tbl)
        net.pht_prefix_bias.data[:, 15, :].zero_()
        net.pht_prefix_scale.data[:, 15, :].fill_(1.0)


def build_prefix_weights_and_schedule(
    layers: int,
    k_ref: int,
    tau: float,
    w_ref: float = 0.22,
    w_full: float = 0.50,
    eta0: float = 0.0,
    eta_pow: float = 1.2,
    eta_min_ratio: float = 0.0,
) -> tuple[Tensor, tuple[float, float, float], list[int], list[float], tuple[float, ...], tuple[float, ...]]:
    w_mid_total = max(0.0, 1.0 - w_ref - w_full)
    mid_candidates = [k for k in range(1, layers + 1) if k not in (k_ref, layers)]
    raw_mid = np.array([1.0 / math.sqrt(k) for k in mid_candidates], dtype=np.float64)
    mid_probs = (raw_mid / raw_mid.sum()).tolist()

    w_all = np.zeros(layers, dtype=np.float64)
    w_all[k_ref - 1] = w_ref
    w_all[layers - 1] = w_full
    for k, p in zip(mid_candidates, mid_probs, strict=True):
        w_all[k - 1] = w_mid_total * p
    omega = torch.tensor([float(w_all[j:].sum()) for j in range(layers)], dtype=torch.float32)

    alphas = tuple(((k / layers) ** tau) if k < layers else 1.0 for k in range(1, layers + 1))
    eta_min = eta0 * eta_min_ratio
    etas = tuple(
        (eta_min + (eta0 - eta_min) * ((1.0 - (k - 1) / max(layers - 1, 1)) ** eta_pow))
        if k < layers else eta_min
        for k in range(1, layers + 1)
    )
    return omega, (w_ref, w_mid_total, w_full), mid_candidates, mid_probs, alphas, etas


@dataclass(frozen=True, slots=True)
class TrainingPhase:
    name: str
    steps: int
    lr: float
    k_ref: int
    cascade_units: int
    tbptt_chunk: int
    patch_low: int = 256
    patch_high: int = 384
    joint: bool = False
    w_ref: float = 0.20
    w_full: float = 0.60
    tau: float = 1.0
    eta0: float = 0.0
    eta_min_ratio: float = 0.0
    eta_pow: float = 1.1
    seed_offset: int = 0
    layers: int = 16
    num_mids: int = 3
    batch_size: int = 4
    rgb_weight: float = 1.0
    mono_gamma: float = 0.05


def training_phases(backend: str) -> tuple[TrainingPhase, ...]:
    ld = backend == "ld"
    k_ref = 10 if ld else 8
    warmup = TrainingPhase("decoder-warmup", 420, 5e-5, 4, 16 if ld else 3, 4 if ld else 3,
                           w_ref=0.22, w_full=0.50, tau=0.85)
    joint = TrainingPhase("joint-rd", 750, 3.5e-5, k_ref, 16 if ld else 3, 4 if ld else 2,
                          patch_high=384 if ld else 512, joint=True)
    perceptual = TrainingPhase("prefix-perceptual", 450, 4.5e-5, k_ref, 12 if ld else 3, 3 if ld else 1,
                               w_full=0.50, eta0=0.055, eta_min_ratio=0.22)
    if ld:
        return warmup, joint, perceptual
    refinement = TrainingPhase("resolution-refinement", 260, 1.2e-5, k_ref, 3, 2, patch_low=384, patch_high=512,
                               joint=True, w_ref=0.14, w_full=0.72, seed_offset=1)
    return warmup, joint, refinement, perceptual


def save_video_checkpoint(net: Any, target: Path) -> None:
    net.set_use_ckpt(False)
    enforce_neutral_full_prefix_mod(net)
    net.update(SKIP_THRESHOLD)
    state = {
        key: (value.detach().cpu().float() if value.is_floating_point() else value.detach().cpu())
        for key, value in net.state_dict().items()
        if not key.startswith("prefix_mod_helper.")
    }
    write_checkpoint(target, lambda stream: torch.save({"state_dict": state}, stream))


def seed_worker(worker_id: int, *, seed: int) -> None:
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)


def batches(dataset: VideoCropDataset, batch_size: int, num_workers: int, seed: int):
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=True, drop_last=True,
                      worker_init_fn=partial(seed_worker, seed=seed), generator=torch.Generator().manual_seed(seed))


def optimize_phase(
    backend: str,
    phase: TrainingPhase,
    base_weights: Path,
    init_ckpt: Path,
    target: Path,
    *,
    seed: int,
    num_workers: int,
    log_every: int,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda")
    delay = NATIVE_FRAMES[backend]
    seq_len = 1 + phase.cascade_units * delay
    data_reader, _, _ = frozen_data()
    sequences = load_strict_train_sequences(min_frames=seq_len, reader=data_reader)

    i_net = DMCI().to(device).eval().requires_grad_(False)
    i_net.load_state_dict(get_state_dict(base_weights / CHECKPOINT_FILENAMES["image"]), strict=True)

    p_net = LD() if backend == "ld" else HT(ModelStructure.HTS)
    init_sd = get_state_dict(init_ckpt)
    attach_prefix_mod(p_net, backend)
    for k in ("pht_prefix_bias", "pht_prefix_scale"):
        if k not in init_sd:
            init_sd[k] = getattr(p_net, k).detach().clone()
    p_net.load_state_dict(init_sd, strict=True)
    p_net.prefix_mod_helper = SmoothPrefixMod(p_net.pht_prefix_bias.detach(), p_net.pht_prefix_scale.detach())
    p_net = p_net.to(device).float().train()
    enforce_neutral_full_prefix_mod(p_net)

    param_groups, params = configure_trainable_params(p_net, phase.joint, phase.lr)
    optimizer = torch.optim.AdamW(param_groups)
    warmup = min(40, max(1, phase.steps // 10))

    def lr_scale(s: int) -> float:
        if s < warmup:
            return 0.2 + 0.8 * (s / warmup)
        prog = min(max(s - warmup, 0), max(phase.steps - warmup, 1)) / max(phase.steps - warmup, 1)
        return 0.08 + 0.46 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)

    lpips_net = None
    if phase.eta0 > 0.0:
        import lpips

        lpips_net = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)

    all_lambdas = torch.tensor(
        get_training_lambdas([1.0, 768.0], 64), dtype=torch.float32, device=device
    )
    omega, weights_3, mid_cands, mid_probs, alphas, etas = build_prefix_weights_and_schedule(
        phase.layers,
        phase.k_ref,
        tau=phase.tau,
        w_ref=phase.w_ref,
        w_full=phase.w_full,
        eta0=phase.eta0,
        eta_pow=phase.eta_pow,
        eta_min_ratio=phase.eta_min_ratio,
    )
    omega = omega.to(device)
    rng = np.random.default_rng(seed)

    split_step = int(phase.steps * 0.65)
    ds_low = VideoCropDataset(
        sequences, seq_len, phase.patch_low, phase.patch_low, max(split_step, 1) * phase.batch_size,
        reader=data_reader,
    )
    ds_high = VideoCropDataset(
        sequences, seq_len, phase.patch_high, phase.patch_high,
        max(phase.steps - split_step, 1) * max(1, phase.batch_size // 2),
        reader=data_reader,
    )
    high_batch_size = max(1, phase.batch_size // 2)
    loader_low = batches(ds_low, phase.batch_size, num_workers, seed)
    loader_high = batches(ds_high, high_batch_size, num_workers, seed + num_workers + 1)

    history = []
    updates = 0
    t0 = time.time()
    n_mids = min(phase.num_mids, len(mid_cands))
    if lpips_net is not None:
        p_net.set_use_ckpt(True)
    for step, batch in enumerate(chain(islice(loader_low, split_step), loader_high), 1):
        if step == split_step + 1 and phase.patch_high > 384:
            p_net.set_use_ckpt(True)
            torch.cuda.empty_cache()
        rgb_u8 = batch.to(device, non_blocking=True)
        bsz, total_t, _, h, w = rgb_u8.shape
        yuv = rgb2ycbcr(rgb_u8.view(-1, 3, h, w).float().div_(255.0)).view(bsz, total_t, 3, h, w) - 0.5

        qp = torch.randint(0, 64, (bsz,), device=device, dtype=torch.long)
        lambdas_q = all_lambdas.index_select(0, qp)

        with torch.no_grad():
            ref_frame = i_net.forward_one_frame(yuv[:, 0], qp, recon_only=True)

        p_net.clear_dpb()
        p_net.add_ref_feature_from_frame(ref_frame, apply_feature_adaptor=False)

        optimizer.zero_grad(set_to_none=True)
        chunk_losses: list[Tensor] = []
        step_stats: dict[str, float] = {}
        tbptt = max(1, phase.tbptt_chunk)
        for u_idx in range(phase.cascade_units):
            f_start = 1 + u_idx * delay
            x_unit = yuv[:, f_start:f_start + delay].reshape(bsz, 3 * delay, h, w)
            sampled = rng.choice(mid_cands, size=n_mids, replace=False, p=mid_probs)
            k_mids = sorted(int(x) for x in sampled)
            u_loss, u_stats = forward_ordered_unit(
                p_net, backend, x_unit, qp, lambdas_q,
                layers=phase.layers, k_ref=phase.k_ref, k_mids=k_mids,
                omega=omega, weights_3=weights_3, alphas=alphas,
                poc_idx=u_idx + 1, rgb_weight=phase.rgb_weight,
                lpips_net=lpips_net, etas=etas,
                mono_gamma=phase.mono_gamma,
            )
            chunk_losses.append(u_loss)
            for k, v in u_stats.items():
                step_stats[k] = step_stats.get(k, 0.0) + v / phase.cascade_units

            is_chunk_end = ((u_idx + 1) % tbptt == 0) or (u_idx + 1 == phase.cascade_units)
            if is_chunk_end:
                scaled_chunk_loss = torch.stack(chunk_losses).sum() / phase.cascade_units
                scaled_chunk_loss.backward()
                chunk_losses.clear()
                if u_idx + 1 < phase.cascade_units:
                    if p_net.ref_feature is not None:
                        p_net.ref_feature = p_net.ref_feature.detach()
                    if p_net.memory is not None:
                        p_net.memory = p_net.memory.detach()

        grad_norm = float(clip_grad_norm_(params, max_norm=0.3, error_if_nonfinite=False).item())
        if math.isfinite(grad_norm):
            optimizer.step()
            updates += 1
            enforce_neutral_full_prefix_mod(p_net)
        scheduler.step()

        if step == 1 or step % log_every == 0 or step == phase.steps:
            elapsed = time.time() - t0
            record = {
                "step": step,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "grad_norm": grad_norm,
                "elapsed_s": round(elapsed, 2),
                **{k: round(v, 6) for k, v in step_stats.items()},
            }
            history.append(record)
            print(
                f"[{phase.name} {backend}] step {step}/{phase.steps} "
                f"loss={record['loss']:.4f} bpp_ref={record['bpp_ref']:.4f} bpp_full={record['bpp_full']:.4f} "
                f"d_ref={record['d_ref']:.5f} d_mid={record['d_mid']:.5f} d_full={record['d_full']:.5f} "
                f"lp_mid={record['lp_mid']:.4f} lr={record['lr']:.2e} ({elapsed:.1f}s)",
                flush=True,
            )

    if not updates:
        raise RuntimeError(f"{backend}/{phase.name} completed without a finite optimizer update")
    save_video_checkpoint(p_net, target)
    return {
        "recipe": asdict(phase),
        "seed": seed,
        "optimizer_updates": updates,
        "train_sequences": len(sequences),
        "train_pixel_reads": (split_step * phase.batch_size + (phase.steps - split_step) * high_batch_size) * seq_len,
        "test_pixel_reads": data_reader.counts["test"],
        "validation_pixel_reads": data_reader.counts["validation"],
        "calibration_pixel_reads": 0,
        "history": history,
    }


def build_ordered_init(base_weights: Path, backend: str, target: Path) -> dict:
    """Rank and fold channels using only the first six distinct frozen fit clips."""
    reader, plans = inputs()
    unique: dict[str, Clip] = {}
    for clip in plans["fit"]:
        unique.setdefault(clip.video, clip)
    fit_clips = list(unique.values())[:6]
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    try:
        set_torch_env()
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            clips = source_clips(reader, fit_clips)
            permutation, summary = rank_quadrant_channels(base_weights, backend, [clip.rgb for clip in clips])
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)
        if workspace is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace
    state = get_state_dict(base_weights / official_video_filename(backend))
    ordered = permute_video_state_dict(state, permutation, backend)
    write_checkpoint(target, lambda stream: torch.save({"state_dict": ordered}, stream))
    return {
        "fit_videos": [clip.video for clip in fit_clips],
        "permutation": summary,
        "train_pixel_reads": reader.counts["train"],
        "test_pixel_reads": reader.counts["test"],
        "validation_pixel_reads": reader.counts["validation"],
        "calibration_pixel_reads": 0,
    }


def completed_checkpoint(target: Path, identity: dict, run: Callable[[Path], dict]) -> dict:
    receipt_path = target.with_suffix(".json")
    if receipt_path.is_file() and target.is_file():
        receipt = json_at(receipt_path)
        if receipt["input"] == identity and receipt["checkpoint_sha256"] == sha256_file(target):
            print(f"Resuming from {target.stem}", flush=True)
            return receipt
    print(f"Starting {target.stem}", flush=True)
    metadata = run(target)
    receipt = {"input": identity, "checkpoint_sha256": sha256_file(target), "metadata": metadata}
    write_json(receipt_path, receipt)
    return receipt


def publish_training(output: Path, source: Path, base_weights: Path, backend: str, provenance: dict) -> None:
    with directory_lock(output):
        video = output / CHECKPOINT_FILENAMES[backend]
        manifest = load_manifest()
        if manifest["sealed"] and video.is_file():
            expected = manifest["files"][backend]["sha256"]
            if sha256_file(video) == expected != provenance["checkpoint_sha256"]:
                raise ValueError(f"{video} is sealed. Train the new checkpoint to a fresh output directory.")
        image = output / CHECKPOINT_FILENAMES["image"]
        if image.exists() and sha256_file(image) != provenance["base_weights"]["image"]:
            raise ValueError(f"{image}: SHA256 mismatch for the official intra weights")
        if image.is_symlink() or not image.is_file():
            copy_checkpoint(base_weights / image.name, image)
        copy_checkpoint(source, video)
        write_json(output / f"provenance_{backend}.json", provenance)
        if not (output / "manifest.json").exists():
            files = {role: {"filename": filename, "sha256": provenance["base_weights"]["image"] if role == "image" else None}
                     for role, filename in CHECKPOINT_FILENAMES.items()}
            write_json(output / "manifest.json", manifest | {"sealed": False, "files": files})


def run_unified_training(
    backend: str,
    base_weights: Path,
    output: Path,
    work_dir: Path,
    *,
    seed: int = 2026,
    num_workers: int = 4,
    log_every: int = 50,
) -> dict:
    base_hashes = verify_base_weights(base_weights, "image", backend)
    reader, _, _ = frozen_data()
    identity = {"backend": backend, "base_weights": base_hashes, "data": reader.hashes,
                "clip_plan": sha256_file(PLAN)}
    work = work_dir / backend
    with directory_lock(work):
        checkpoint = work / "ordered-latents.pth"
        first = completed_checkpoint(checkpoint, identity, partial(build_ordered_init, base_weights, backend))
        receipts = [first]
        for phase in training_phases(backend):
            previous, checkpoint = checkpoint, work / f"{phase.name}.pth"
            phase_seed = seed + phase.seed_offset
            run = partial(optimize_phase, backend, phase, base_weights, previous,
                          seed=phase_seed, num_workers=num_workers, log_every=log_every)
            receipts.append(completed_checkpoint(checkpoint, identity | {
                "previous_sha256": receipts[-1]["checkpoint_sha256"], "num_workers": num_workers,
                "phase": asdict(phase), "seed": phase_seed,
            }, run))
        phases = [receipt["metadata"] for receipt in receipts]
        provenance = identity | {"seed": seed, "num_workers": num_workers, "phases": phases,
                                 "checkpoint_sha256": receipts[-1]["checkpoint_sha256"]}
        for split in ("train", "validation", "test", "calibration"):
            key = f"{split}_pixel_reads"
            provenance[key] = sum(phase.get(key, 0) for phase in phases)
        if any(provenance[f"{role}_pixel_reads"] for role in ("validation", "test", "calibration")):
            raise RuntimeError("training read outside the frozen Train fit data")
        publish_training(output, checkpoint, base_weights, backend, provenance)
    return provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=NATIVE_FRAMES, required=True)
    parser.add_argument("--base-weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path(".build/pht-tok/train"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()
    if args.seed < 0 or args.num_workers < 0 or args.log_every < 1:
        parser.error("seed and num-workers must be nonnegative and log-every must be positive")
    if not torch.cuda.is_available():
        parser.error("training requires CUDA")
    run_unified_training(
        args.backend, args.base_weights, args.output, args.work_dir,
        seed=args.seed, num_workers=args.num_workers, log_every=args.log_every,
    )


if __name__ == "__main__":
    main()
