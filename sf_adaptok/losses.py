"""Full-spectrum perceptual-adversarial multi-rate loss and perceptual scorer calibration for SF-AdapTok v5."""

import random
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .adversarial import LeCamEMA, PatchVideoDiscriminator, hinge_d_loss, hinge_g_loss
from .config import sf_padded_pixel_size
from .layers import BLOCK_FRAMES, haar2d
from .model import SFAdapTok, SFSupervision
from .tokens import StreamState


def _lpips_frames(x: Tensor, max_side: int) -> Tensor:
    frames = x.transpose(1, 2).flatten(0, 1).float()
    h, w = frames.shape[-2:]
    scale = min(1.0, max_side / max(h, w))
    size = (max(32, round(h * scale)), max(32, round(w * scale)))
    if size != (h, w):
        return F.interpolate(frames, size=size, mode="bilinear", align_corners=False, antialias=True)
    return frames


def _charbonnier(residual: Tensor) -> Tensor:
    return (residual.square() + 1e-6).sqrt().mean() - 1e-3


class _DualLPIPS(nn.Module):
    """Balanced perceptual loss combining AlexNet and VGG LPIPS without overfitting one trunk."""

    def __init__(self) -> None:
        super().__init__()
        self.alex = _load_lpips("alex")
        self.vgg = _load_lpips("vgg")

    def forward(self, pred: Tensor, target: Tensor, *, normalize: bool = True) -> Tensor:
        return 0.5 * (
            self.alex(pred, target, normalize=normalize)
            + self.vgg(pred, target, normalize=normalize)
        )


def _load_lpips(net: Literal["alex", "vgg", "both"]) -> nn.Module:
    if net == "both":
        return _DualLPIPS().eval().requires_grad_(False)
    try:
        import lpips
    except ImportError as exc:
        raise ImportError("install cp-adaptok[eval] to enable LPIPS") from exc
    return lpips.LPIPS(net=net, verbose=False).eval().requires_grad_(False)


def _temporal_diff_loss(prediction: Tensor, target: Tensor) -> Tensor:
    if target.size(2) < 2:
        return prediction.new_zeros(())
    pred_diff = prediction[:, :, 1:].float() - prediction[:, :, :-1].float()
    tgt_diff = target[:, :, 1:].float() - target[:, :, :-1].float()
    return _charbonnier(pred_diff - tgt_diff)


@dataclass(frozen=True)
class SFStepResult:
    loss: float
    d_loss: float
    grad_norm: float
    mean_tokens: float
    min_unique_codes: tuple[int, ...]


def _tile_seam_loss(prediction: Tensor, target: Tensor, tile_pixels: int = 128) -> Tensor:
    """Explicitly penalize brightness/color gradient discontinuities right across 128x128 tile seams."""
    pred = prediction.float()
    tgt = target.float()
    h, w = pred.shape[-2:]
    terms: list[Tensor] = []
    if h > tile_pixels:
        ys = torch.arange(tile_pixels, h, tile_pixels, device=pred.device)
        p_dy1 = pred[..., ys, :] - pred[..., ys - 1, :]
        t_dy1 = tgt[..., ys, :] - tgt[..., ys - 1, :]
        terms.append(_charbonnier(p_dy1 - t_dy1))
        ys2 = ys[(ys + 1) < h]
        if ys2.numel() > 0:
            p_dy2 = pred[..., ys2 + 1, :] - pred[..., ys2 - 2, :]
            t_dy2 = tgt[..., ys2 + 1, :] - tgt[..., ys2 - 2, :]
            terms.append(0.5 * _charbonnier(p_dy2 - t_dy2))
    if w > tile_pixels:
        xs = torch.arange(tile_pixels, w, tile_pixels, device=pred.device)
        p_dx1 = pred[..., :, xs] - pred[..., :, xs - 1]
        t_dx1 = tgt[..., :, xs] - tgt[..., :, xs - 1]
        terms.append(_charbonnier(p_dx1 - t_dx1))
        xs2 = xs[(xs + 1) < w]
        if xs2.numel() > 0:
            p_dx2 = pred[..., :, xs2 + 1] - pred[..., :, xs2 - 2]
            t_dx2 = tgt[..., :, xs2 + 1] - tgt[..., :, xs2 - 2]
            terms.append(0.5 * _charbonnier(p_dx2 - t_dx2))
    if not terms:
        return pred.new_zeros(())
    return torch.stack(terms).mean()


def _multiscale_haar_hf_l1(prediction: Tensor, target: Tensor) -> Tensor:
    diff = prediction.float() - target.float()
    ll1, lh1, hl1, hh1 = haar2d(diff)
    hf1 = (lh1.abs().mean() + hl1.abs().mean() + hh1.abs().mean()) * (1.0 / 3.0)
    if min(ll1.shape[-2:]) < 4:
        return hf1
    _, lh2, hl2, hh2 = haar2d(ll1 * 0.5)
    hf2 = (lh2.abs().mean() + hl2.abs().mean() + hh2.abs().mean()) * (1.0 / 3.0)
    return hf1 + 0.5 * hf2


def sample_sf_mixed_slices(
    batch: int,
    num_windows: int,
    num_chunks: int,
    tier_slices: tuple[int, ...],
    rng: random.Random,
) -> tuple[Tensor, ...]:
    """Sample balanced low-tier, mid-tier, Stage-B1 (0.1083 bpp), and heterogeneous per-window slices."""
    low_choices = tuple(s for s in tier_slices if s <= 4) or (tier_slices[0],)
    mid_a_choices = tuple(s for s in tier_slices if 4 < s <= 16) or tier_slices
    b1_slice = tier_slices[-2] if len(tier_slices) >= 3 else tier_slices[-1]
    chunks: list[Tensor] = []
    for _ in range(num_chunks):
        draw = rng.random()
        if draw < 0.25:
            chosen = rng.choice(low_choices)
            chunks.append(torch.full((batch * num_windows,), chosen, dtype=torch.int64))
        elif draw < 0.45:
            chosen = rng.choice(mid_a_choices)
            chunks.append(torch.full((batch * num_windows,), chosen, dtype=torch.int64))
        elif draw < 0.72:
            # Heavily supervise Stage-B1 full (512 tok/win = 0.1083 bpp, exact Official AdapTok max!)
            chunks.append(torch.full((batch * num_windows,), b1_slice, dtype=torch.int64))
        else:
            vals = [rng.choice(tier_slices[:-1]) for _ in range(batch * num_windows)]
            chunks.append(torch.tensor(vals, dtype=torch.int64))
    return tuple(chunks)


class SFProgressiveLoss(nn.Module):
    """Perceptual-first multi-rate loss supervising sampled Mixed and Full budgets with DualLPIPS at all rates."""

    def __init__(
        self,
        *,
        lpips_weight: float = 0.85,
        lpips_net: Literal["alex", "vgg", "both"] = "both",
        lpips_max_side: int = 1920,
        lpips_crop_size: int | None = None,
        l1_weight: float = 1.0,
        mse_weight: float = 1.2,
        haar_hf_weight: float = 0.45,
        temporal_weight: float = 0.20,
        seam_weight: float = 2.0,
        tile_pixels: int = 128,
        mixed_weight: float = 0.65,
    ):
        super().__init__()
        self.perceptual: nn.Module | None = _load_lpips(lpips_net) if lpips_weight > 0 else None
        self.lpips_weight = lpips_weight
        self.lpips_max_side = lpips_max_side
        self.lpips_crop_size = lpips_crop_size
        self.l1_weight = l1_weight
        self.mse_weight = mse_weight
        self.haar_hf_weight = haar_hf_weight
        self.temporal_weight = temporal_weight
        self.seam_weight = seam_weight
        self.tile_pixels = tile_pixels
        self.mixed_weight = mixed_weight

    def train(self, mode: bool = True) -> "SFProgressiveLoss":
        super().train(mode)
        if self.perceptual is not None:
            self.perceptual.eval()
        return self

    def _crop_pair(self, pred: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
        crop = self.lpips_crop_size
        if crop is not None and (pred.size(-2) > crop or pred.size(-1) > crop):
            ch = min(crop, pred.size(-2))
            cw = min(crop, pred.size(-1))
            y0 = int(torch.randint(0, pred.size(-2) - ch + 1, (1,)).item())
            x0 = int(torch.randint(0, pred.size(-1) - cw + 1, (1,)).item())
            return pred[..., y0 : y0 + ch, x0 : x0 + cw], target[..., y0 : y0 + ch, x0 : x0 + cw]
        return pred, target

    def _tier_rec_loss(self, pred: Tensor, target: Tensor, lpips_scale: float) -> Tensor:
        diff = pred.float() - target.float()
        loss = self.l1_weight * _charbonnier(diff) + self.mse_weight * diff.square().mean()
        if self.haar_hf_weight > 0:
            loss = loss + self.haar_hf_weight * _multiscale_haar_hf_l1(pred, target)
        if self.seam_weight > 0:
            loss = loss + self.seam_weight * _tile_seam_loss(pred, target, self.tile_pixels)
        if self.temporal_weight > 0 and target.size(2) >= 2:
            loss = loss + self.temporal_weight * _temporal_diff_loss(pred, target)
        if self.perceptual is not None and lpips_scale > 0:
            with torch.autocast(target.device.type, enabled=False):
                # Subsample 2 representative frames out of 4 (t_offset + stride 2) to halve VGG16 VRAM & latency!
                if pred.size(2) >= 4:
                    t0 = int(torch.randint(0, 2, (1,)).item())
                    ps, ts = pred[:, :, t0::2], target[:, :, t0::2]
                else:
                    ps, ts = pred, target
                pc, tc = self._crop_pair(ps.clamp(0.0, 1.0), ts)
                lp = self.perceptual(
                    _lpips_frames(pc, self.lpips_max_side),
                    _lpips_frames(tc, self.lpips_max_side),
                    normalize=True,
                ).mean()
                loss = loss + (lpips_scale * self.lpips_weight) * lp
        return loss

    def forward(self, output: SFSupervision, target: Tensor) -> Tensor:
        if output.full.shape != target.shape:
            raise ValueError("target must match SFSupervision output shape")
        # Apply LPIPS at EVERY sampled tier (low, mid, heterogeneous, and full) so all bitrates stay sharp!
        full_loss = self._tier_rec_loss(output.full, target, lpips_scale=1.0)
        mix_loss = self._tier_rec_loss(output.mixed, target, lpips_scale=0.85)
        return full_loss + self.mixed_weight * mix_loss + output.quantization_loss


def _crop_3d_gan(pred_full: Tensor, pred_mix: Tensor, target: Tensor, max_hw: int = 512) -> tuple[Tensor, Tensor, Tensor]:
    h, w = target.shape[-2:]
    if h <= max_hw and w <= max_hw:
        return pred_full, pred_mix, target
    ch, cw = min(max_hw, h), min(max_hw, w)
    y0 = int(torch.randint(0, h - ch + 1, (1,)).item())
    x0 = int(torch.randint(0, w - cw + 1, (1,)).item())
    return (
        pred_full[..., y0 : y0 + ch, x0 : x0 + cw],
        pred_mix[..., y0 : y0 + ch, x0 : x0 + cw],
        target[..., y0 : y0 + ch, x0 : x0 + cw],
    )


def sf_train_step(
    model: SFAdapTok,
    criterion: SFProgressiveLoss,
    optimizer: torch.optim.Optimizer,
    clip: Tensor,
    step: int,
    rng: random.Random,
    *,
    discriminator: PatchVideoDiscriminator | None = None,
    d_optimizer: torch.optim.Optimizer | None = None,
    lecam: LeCamEMA | None = None,
    gan_weight: float = 0.0,
    lecam_weight: float = 0.05,
    diagnostics: bool = False,
    bf16: bool = True,
) -> SFStepResult:
    c = model.config
    size = (clip.size(-2), clip.size(-1))
    windows = c.num_windows(size)
    targets = clip.split(BLOCK_FRAMES, dim=2)
    tier_slices = tuple(t // c.slice_tokens for t in c.tier_tokens_per_window)
    mixed = sample_sf_mixed_slices(clip.size(0), windows, len(targets), tier_slices, rng)

    optimizer.zero_grad(set_to_none=True)
    use_amp = bf16 and clip.is_cuda
    use_gan = discriminator is not None and d_optimizer is not None and gan_weight > 0.0

    if use_gan:
        assert discriminator is not None
        discriminator.requires_grad_(False)

    stream = model.progressive_blocks(
        clip, step=step, mixed_slices=mixed, diagnostics=diagnostics,
    )
    total_g = clip.new_zeros((), dtype=torch.float32)
    used_codes: list[int] = []
    cached_for_d: list[tuple[Tensor, Tensor, Tensor]] = []

    for target in targets:
        scale_t = target.size(2) / float(clip.size(2))
        with torch.autocast(clip.device.type, dtype=torch.bfloat16, enabled=use_amp):
            sup = next(stream)
            loss = criterion(sup, target)
            if use_gan:
                assert discriminator is not None
                pf, pm, tg = _crop_3d_gan(sup.full.clamp(0.0, 1.0), sup.mixed.clamp(0.0, 1.0), target)
                g_adv_full = hinge_g_loss(discriminator(pf))
                g_adv_mix = hinge_g_loss(discriminator(pm)) * (0.4 + 0.6 * sup.mixed_mean_ratio)
                loss = loss + gan_weight * (g_adv_full + 0.5 * g_adv_mix)
                cached_for_d.append((pf.detach(), pm.detach(), tg.detach()))
            scaled_loss = loss * scale_t
        scaled_loss.backward()
        total_g = total_g + scaled_loss.detach()
        if diagnostics:
            used_codes.extend(min(s.unique_codes_per_block) for s in sup.diagnostics)
        del sup, loss, scaled_loss

    grad = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 1.0,
    )
    if not bool(total_g.isfinite()) or not bool(grad.isfinite()):
        raise ValueError(f"nonfinite SF-AdapTok generator loss={float(total_g)} grad={float(grad)}")
    optimizer.step()

    d_val = 0.0
    if use_gan and cached_for_d:
        assert discriminator is not None and d_optimizer is not None
        discriminator.requires_grad_(True)
        d_optimizer.zero_grad(set_to_none=True)
        d_acc = clip.new_zeros((), dtype=torch.float32)
        for pf_d, pm_d, tg_d in cached_for_d:
            with torch.autocast(clip.device.type, dtype=torch.bfloat16, enabled=use_amp):
                real_logits = discriminator(tg_d)
                fake_full = discriminator(pf_d)
                fake_mix = discriminator(pm_d)
                dl = 0.5 * (hinge_d_loss(real_logits, fake_full) + hinge_d_loss(real_logits, fake_mix))
                if lecam is not None:
                    dl = dl + lecam_weight * lecam.loss(real_logits, fake_full)
                    lecam.update(real_logits, fake_full)
                dl_scaled = dl / float(len(cached_for_d))
            dl_scaled.backward()
            d_acc = d_acc + dl_scaled.detach()
        torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
        d_optimizer.step()
        d_val = float(d_acc)

    mean_toks = float(torch.stack(mixed).float().mean().item()) * windows * c.slice_tokens
    return SFStepResult(float(total_g), d_val, float(grad.detach()), mean_toks, tuple(used_codes))


def calibrate_sf_scorer_step(
    model: SFAdapTok,
    optimizer: torch.optim.Optimizer,
    clip: Tensor,
    spatial_lpips: nn.Module | None = None,
    *,
    bf16: bool = True,
) -> float:
    """Calibrate WindowMarginScorer against true per-window L1 + Haar HF + Spatial LPIPS drops."""
    c = model.config
    size = (clip.size(-2), clip.size(-1))
    b = clip.size(0)
    windows = c.num_windows(size)
    w_px = c.tile_pixels
    hp, wp = sf_padded_pixel_size(size, w_px)
    gh, gw = hp // w_px, wp // w_px
    state = StreamState()
    losses: list[Tensor] = []
    use_amp = bf16 and clip.is_cuda

    optimizer.zero_grad(set_to_none=True)
    for chunk in clip.split(BLOCK_FRAMES, dim=2):
        with torch.no_grad(), torch.autocast(clip.device.type, dtype=torch.bfloat16, enabled=use_amp):
            vals_a, vals_b, _, prior_f8, next_state, _, _, scorer_pair, full_dec_a = model._encode_windows(
                chunk, state, c.max_tokens_per_window, alpha=1.0, diagnostics=False, need_scorer_inputs=True,
            )
            assert scorer_pair is not None
            padded_tgt = F.pad(
                chunk.float(), (0, wp - size[1], 0, hp - size[0], BLOCK_FRAMES - chunk.size(2), 0),
                mode="replicate",
            )
            tier_slices = tuple(t // c.slice_tokens for t in c.tier_tokens_per_window)
            bm = vals_a.size(0)
            win_dists: list[Tensor] = []

            for s in tier_slices:
                k = s * c.slice_tokens
                counts = torch.full((bm,), k, dtype=torch.int64, device=clip.device)
                rec = model._reconstruct_from_values(
                    vals_a,
                    vals_b,
                    counts,
                    prior_f8,
                    (hp, wp),
                    BLOCK_FRAMES,
                    b,
                    cached_full_dec_a=full_dec_a if k >= c.foundation_tokens_per_window else None,
                ).clamp(0.0, 1.0)
                diff = rec.float() - padded_tgt
                patch_l1 = (
                    diff.abs()
                    .reshape(b, 3, BLOCK_FRAMES, gh, w_px, gw, w_px)
                    .mean(dim=(1, 2, 4, 6))
                    .reshape(b, windows)
                )
                _, lh, hl, hh = haar2d(diff)
                hf = (lh.abs() + hl.abs() + hh.abs()) * (1.0 / 3.0)
                hf_patch = (
                    hf.reshape(b, 3, BLOCK_FRAMES, gh, w_px // 2, gw, w_px // 2)
                    .mean(dim=(1, 2, 4, 6))
                    .reshape(b, windows)
                )
                dist = patch_l1 + 0.25 * hf_patch
                if spatial_lpips is not None:
                    with torch.autocast(clip.device.type, enabled=False):
                        f_rec = rec.float().transpose(1, 2).reshape(b * BLOCK_FRAMES, 3, hp, wp) * 2.0 - 1.0
                        f_tgt = padded_tgt.transpose(1, 2).reshape(b * BLOCK_FRAMES, 3, hp, wp) * 2.0 - 1.0
                        lp_map = spatial_lpips(f_rec, f_tgt)  # [B*4, 1, Hp, Wp]
                        lp_win = (
                            lp_map.reshape(b, BLOCK_FRAMES, gh, w_px, gw, w_px)
                            .mean(dim=(1, 3, 5))
                            .reshape(b, windows)
                        )
                        dist = dist + 0.35 * lp_win
                win_dists.append(dist)

            per_slice_gains: list[Tensor] = []
            for i in range(len(tier_slices) - 1):
                span = tier_slices[i + 1] - tier_slices[i]
                gain = ((win_dists[i] - win_dists[i + 1]) / float(span)).clamp_min(1e-6)
                per_slice_gains.append(gain.unsqueeze(-1).expand(-1, -1, span))
            oracle_gains = torch.cat(per_slice_gains, dim=-1)
            oracle_norm = oracle_gains / (oracle_gains.mean(dim=(1, 2), keepdim=True) + 1e-6)
            state = next_state

        pre_all, vq_all = scorer_pair
        err = pre_all.float().norm(dim=-1, keepdim=True).to(pre_all.dtype)
        pred_gains = model.scorer(pre_all, vq_all, err).reshape(b, windows, -1)
        pred_norm = pred_gains / (pred_gains.mean(dim=(1, 2), keepdim=True) + 1e-6)
        losses.append(F.smooth_l1_loss(pred_norm, oracle_norm))

    total_loss = torch.stack(losses).mean()
    total_loss.backward()
    optimizer.step()
    return float(total_loss.detach())


__all__ = ["SFProgressiveLoss", "SFStepResult", "calibrate_sf_scorer_step", "sf_train_step"]
