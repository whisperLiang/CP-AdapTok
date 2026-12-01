"""Multi-scale Matryoshka reconstruction, temporal consistency, and MarginScorer training for Win-AdapTok."""

import random
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .loss import _lpips_frames
from .losses import _charbonnier, _spectral
from .stem import BLOCK_FRAMES, haar2d
from .win_config import padded_pixel_size
from .win_gan import LeCamEMA, PatchVideoDiscriminator, hinge_d_loss, hinge_g_loss
from .win_model import WinAdapTok, WinStateCache, WinSupervision


class _DualLPIPS(nn.Module):
    """Balanced perceptual loss combining AlexNet and VGG LPIPS without overfitting one trunk."""

    def __init__(self) -> None:
        super().__init__()
        self.alex = _load_win_lpips("alex")
        self.vgg = _load_win_lpips("vgg")

    def forward(self, pred: Tensor, target: Tensor, *, normalize: bool = True) -> Tensor:
        return 0.5 * (
            self.alex(pred, target, normalize=normalize)
            + self.vgg(pred, target, normalize=normalize)
        )


def _load_win_lpips(net: Literal["alex", "vgg", "both"]) -> nn.Module:
    if net == "both":
        return _DualLPIPS().eval().requires_grad_(False)
    try:
        import lpips
    except ImportError as exc:
        raise ImportError("install cp-adaptok[eval] to enable LPIPS") from exc
    return lpips.LPIPS(net=net, verbose=False).eval().requires_grad_(False)


def _pooled_targets(target: Tensor, window_size: int) -> tuple[Tensor, Tensor]:
    b, c, t, h, w = target.shape
    hp, wp = padded_pixel_size((h, w), window_size)
    frames = target.transpose(1, 2).reshape(b * t, c, h, w).float()
    if (h, w) != (hp, wp):
        frames = F.pad(frames, (0, wp - w, 0, hp - h), mode="replicate")
    t16 = F.avg_pool2d(frames, 16).unflatten(0, (b, t)).transpose(1, 2)
    t4 = F.avg_pool2d(frames, 4).unflatten(0, (b, t)).transpose(1, 2)
    return t16, t4


def _temporal_diff_loss(prediction: Tensor, target: Tensor) -> Tensor:
    if target.size(2) < 2:
        return prediction.new_zeros(())
    pred_diff = prediction[:, :, 1:].float() - prediction[:, :, :-1].float()
    tgt_diff = target[:, :, 1:].float() - target[:, :, :-1].float()
    return _charbonnier(pred_diff - tgt_diff)


class WinProgressiveLoss(nn.Module):
    """Jointly supervises Base Anchor, heterogeneous mixed-window prefixes, and Full 1080p detail."""

    def __init__(
        self,
        *,
        window_size: int = 12,
        lpips_weight: float = 0.06,
        lpips_net: Literal["alex", "vgg", "both"] = "alex",
        lpips_warmup: int = 80,
        lpips_ramp: int = 50,
        lpips_max_side: int = 1920,
        lpips_crop_size: int | None = None,
        base_weight: float = 0.35,
        mixed_weight: float = 0.65,
        coarse_weight: float = 0.25,
        mse_weight: float = 8.0,
        temporal_weight: float = 0.15,
    ):
        super().__init__()
        self.perceptual: nn.Module | None = _load_win_lpips(lpips_net) if lpips_weight else None
        self.lpips_weight = lpips_weight
        self.lpips_net = lpips_net
        self.window_size = window_size
        self.lpips_warmup = lpips_warmup
        self.lpips_ramp = lpips_ramp
        self.lpips_max_side = lpips_max_side
        self.lpips_crop_size = lpips_crop_size
        self.base_weight = base_weight
        self.mixed_weight = mixed_weight
        self.coarse_weight = coarse_weight
        self.mse_weight = mse_weight
        self.temporal_weight = temporal_weight

    def train(self, mode: bool = True) -> "WinProgressiveLoss":
        super().train(mode)
        if self.perceptual is not None:
            self.perceptual.eval()
        return self

    def forward(self, output: WinSupervision, target: Tensor, *, step: int) -> Tensor:
        if output.full.shape != target.shape:
            raise ValueError("target must match WinSupervision output shape")
        t16, t4 = _pooled_targets(target, self.window_size)
        c_base = _charbonnier(output.coarse_base[0].float() - t16) + _charbonnier(
            output.coarse_base[1].float() - t4
        )
        c_full = _charbonnier(output.coarse_full[0].float() - t16) + _charbonnier(
            output.coarse_full[1].float() - t4
        )
        base_loss = _spectral(output.base, target, low=0.5, high=0.15)
        mixed_loss = _spectral(output.mixed, target, low=0.25, high=0.4) + 2.0 * F.mse_loss(
            output.mixed.float(), target.float(),
        )
        full_loss = _spectral(output.full, target, low=0.15, high=0.55)
        full_loss = full_loss + self.mse_weight * F.mse_loss(output.full.float(), target.float())
        if self.temporal_weight > 0 and target.size(2) >= 2:
            full_loss = full_loss + self.temporal_weight * _temporal_diff_loss(output.full, target)
            mixed_loss = mixed_loss + (0.5 * self.temporal_weight) * _temporal_diff_loss(output.mixed, target)

        ramp = min(1.0, max(0.0, (step - self.lpips_warmup) / max(1, self.lpips_ramp)))
        if ramp > 0 and self.perceptual is not None:
            with torch.autocast(target.device.type, enabled=False):
                pred_src = output.full
                ref_src = target
                crop = self.lpips_crop_size
                if crop is not None and pred_src.size(-2) > crop and pred_src.size(-1) > crop:
                    y0 = int(torch.randint(0, pred_src.size(-2) - crop + 1, (1,)).item())
                    x0 = int(torch.randint(0, pred_src.size(-1) - crop + 1, (1,)).item())
                    pred_src = pred_src[..., y0 : y0 + crop, x0 : x0 + crop]
                    ref_src = ref_src[..., y0 : y0 + crop, x0 : x0 + crop]
                pred_lp = _lpips_frames(pred_src, self.lpips_max_side)
                ref_lp = _lpips_frames(ref_src, self.lpips_max_side)
                lp_full = self.perceptual(pred_lp, ref_lp, normalize=True).mean()
                full_loss = full_loss + (ramp * self.lpips_weight) * lp_full

        total = (
            full_loss
            + self.mixed_weight * mixed_loss
            + self.base_weight * base_loss
            + self.coarse_weight * (c_full + 0.5 * c_base)
            + output.quantization_loss
        )
        return total


@dataclass(frozen=True)
class WinStepResult:
    loss: float
    grad_norm: float
    mean_mixed_tokens: float
    unique_codes: tuple[int, ...]
    g_gan_loss: float = 0.0
    d_gan_loss: float = 0.0


def sample_mixed_window_slices(
    batch: int,
    num_windows: int,
    num_chunks: int,
    tier_slices: tuple[int, ...],
    rng: random.Random,
) -> tuple[Tensor, ...]:
    """Sample actual intermediate tiers and heterogeneous per-window budgets."""
    result: list[Tensor] = []
    mid_choices = tier_slices[1:-1] or tier_slices
    for _ in range(num_chunks):
        if rng.random() < 0.6:
            chosen = rng.choice(mid_choices)
            slices = torch.full((batch * num_windows,), chosen, dtype=torch.int64)
        else:
            vals = [tier_slices[rng.randrange(len(tier_slices))] for _ in range(batch * num_windows)]
            slices = torch.tensor(vals, dtype=torch.int64)
        result.append(slices)
    return tuple(result)


def win_train_step(
    model: WinAdapTok,
    criterion: WinProgressiveLoss,
    optimizer: torch.optim.Optimizer,
    clip: Tensor,
    step: int,
    rng: random.Random,
    *,
    diagnostics: bool = False,
    bf16: bool = True,
) -> WinStepResult:
    c = model.config
    size = (clip.size(-2), clip.size(-1))
    windows = c.num_windows(size)
    targets = clip.split(BLOCK_FRAMES, dim=2)
    tier_slices = tuple(t // c.slice_tokens for t in c.tier_tokens_per_window)
    mixed = sample_mixed_window_slices(clip.size(0), windows, len(targets), tier_slices, rng)
    optimizer.zero_grad(set_to_none=True)
    use_amp = bf16 and clip.is_cuda
    stream = model.progressive_blocks(clip, step=step, mixed_slices=mixed, diagnostics=diagnostics)
    total = clip.new_zeros((), dtype=torch.float32)
    used_codes: list[int] = []
    for target in targets:
        with torch.autocast(clip.device.type, dtype=torch.bfloat16, enabled=use_amp):
            sup = next(stream)
            loss = criterion(sup, target, step=step) * (target.size(2) / clip.size(2))
        loss.backward()
        total = total + loss.detach()
        if diagnostics:
            used_codes.extend(min(s.unique_codes_per_block) for s in sup.diagnostics)
        del sup, loss
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not bool(total.isfinite()) or not bool(grad.isfinite()):
        raise ValueError(f"nonfinite Win-AdapTok training loss={float(total)} grad={float(grad)}")
    optimizer.step()
    mean_toks = float(torch.stack(mixed).float().mean().item()) * windows * c.slice_tokens
    return WinStepResult(float(total), float(grad.detach()), mean_toks, tuple(used_codes))


def win_gan_train_step(
    model: WinAdapTok,
    criterion: WinProgressiveLoss,
    optimizer_g: torch.optim.Optimizer,
    discriminator: PatchVideoDiscriminator,
    optimizer_d: torch.optim.Optimizer,
    lecam: LeCamEMA,
    clip: Tensor,
    step: int,
    rng: random.Random,
    *,
    gan_start_step: int = 1000,
    gan_ramp_steps: int = 300,
    gan_weight: float = 0.04,
    lecam_weight: float = 0.01,
    diagnostics: bool = False,
    bf16: bool = True,
) -> WinStepResult:
    """Chunk-streaming generator + spectral-norm PatchGAN + LeCam step (GAN applied to Full & high tiers)."""
    c = model.config
    size = (clip.size(-2), clip.size(-1))
    windows = c.num_windows(size)
    targets = clip.split(BLOCK_FRAMES, dim=2)
    tier_slices = tuple(t // c.slice_tokens for t in c.tier_tokens_per_window)
    mixed = sample_mixed_window_slices(clip.size(0), windows, len(targets), tier_slices, rng)
    gan_active = gan_weight > 0 and step >= gan_start_step
    gan_scale = (
        gan_weight * min(1.0, (step - gan_start_step + 1) / max(1, gan_ramp_steps)) if gan_active else 0.0
    )

    optimizer_g.zero_grad(set_to_none=True)
    if gan_active:
        optimizer_d.zero_grad(set_to_none=True)
    use_amp = bf16 and clip.is_cuda
    stream = model.progressive_blocks(clip, step=step, mixed_slices=mixed, diagnostics=diagnostics)
    total_g = clip.new_zeros((), dtype=torch.float32)
    total_g_gan = clip.new_zeros((), dtype=torch.float32)
    total_d_gan = clip.new_zeros((), dtype=torch.float32)
    used_codes: list[int] = []
    max_s = float(c.max_slices_per_window)

    for target, mix_slice in zip(targets, mixed, strict=True):
        chunk_w = target.size(2) / clip.size(2)
        if gan_active:
            discriminator.requires_grad_(False)
        with torch.autocast(clip.device.type, dtype=torch.bfloat16, enabled=use_amp):
            sup = next(stream)
            rec_loss = criterion(sup, target, step=step)
            g_loss = rec_loss
            if gan_active:
                g_gan = hinge_g_loss(discriminator(sup.full))
                if float(mix_slice.float().mean().item()) >= 0.55 * max_s:
                    g_gan = g_gan + 0.35 * hinge_g_loss(discriminator(sup.mixed))
                g_loss = rec_loss + gan_scale * g_gan
                total_g_gan = total_g_gan + g_gan.detach() * chunk_w
            scaled_g = g_loss * chunk_w
        scaled_g.backward()
        total_g = total_g + scaled_g.detach()
        if diagnostics:
            used_codes.extend(min(s.unique_codes_per_block) for s in sup.diagnostics)
        fake_full = sup.full.detach() if gan_active else None
        del sup, rec_loss, g_loss, scaled_g

        if gan_active and fake_full is not None:
            discriminator.requires_grad_(True)
            with torch.autocast(clip.device.type, dtype=torch.bfloat16, enabled=use_amp):
                d_real = discriminator(target)
                d_fake = discriminator(fake_full)
                d_loss = hinge_d_loss(d_real, d_fake)
                if lecam_weight > 0:
                    d_loss = d_loss + lecam_weight * lecam.loss(d_real, d_fake)
                scaled_d = d_loss * chunk_w
            scaled_d.backward()
            lecam.update(d_real, d_fake)
            total_d_gan = total_d_gan + scaled_d.detach()
            del d_real, d_fake, d_loss, scaled_d, fake_full

    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not bool(total_g.isfinite()) or not bool(grad.isfinite()):
        raise ValueError(f"nonfinite Win-AdapTok GAN training loss={float(total_g)} grad={float(grad)}")
    optimizer_g.step()
    if gan_active:
        d_grad = torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)
        if bool(d_grad.isfinite()) and bool(total_d_gan.isfinite()):
            optimizer_d.step()
    mean_toks = float(torch.stack(mixed).float().mean().item()) * windows * c.slice_tokens
    return WinStepResult(
        float(total_g),
        float(grad.detach()),
        mean_toks,
        tuple(used_codes),
        float(total_g_gan),
        float(total_d_gan),
    )


def calibrate_scorer_step(
    model: WinAdapTok,
    optimizer: torch.optim.Optimizer,
    clip: Tensor,
    *,
    bf16: bool = True,
) -> float:
    """Train WindowMarginScorer against measured per-window F16/RGB marginal distortion drops."""
    c = model.config
    size = (clip.size(-2), clip.size(-1))
    b = clip.size(0)
    windows = c.num_windows(size)
    w_px = 16 * c.window_size
    hp, wp = padded_pixel_size(size, c.window_size)
    gh, gw = hp // w_px, wp // w_px
    state = WinStateCache()
    losses: list[Tensor] = []
    use_amp = bf16 and clip.is_cuda

    optimizer.zero_grad(set_to_none=True)
    for chunk in clip.split(BLOCK_FRAMES, dim=2):
        with torch.no_grad(), torch.autocast(clip.device.type, dtype=torch.bfloat16, enabled=use_amp):
            pre_q, win_values, win_codes, prior, _, _ = model._encode_windows(
                chunk, state, c.max_tokens_per_window, alpha=1.0, diagnostics=False,
            )
            padded_tgt = F.pad(
                chunk.float(), (0, wp - size[1], 0, hp - size[0], BLOCK_FRAMES - chunk.size(2), 0),
                mode="replicate",
            )
            # Measure per-window RGB MSE at the configured tier boundaries (5 decodes instead of S!)
            tier_slices = tuple(t // c.slice_tokens for t in c.tier_tokens_per_window)
            win_mses: list[Tensor] = []
            bm = win_values.size(0)
            grid_hw = (gh * c.window_size, gw * c.window_size)
            next_ref = state.base_ref
            for idx, s in enumerate(tier_slices):
                k = s * c.slice_tokens
                counts = torch.full((bm,), k, dtype=torch.int64, device=clip.device)
                g16 = model._reconstruct_grid(win_values[:, :k], counts, grid_hw, b, prior, state.base_ref)
                rec_full, _ = model.decoder(g16, (hp, wp), BLOCK_FRAMES)
                diff = rec_full.float() - padded_tgt
                sq = diff.square()
                patch_mse = (
                    sq.reshape(b, 3, BLOCK_FRAMES, gh, w_px, gw, w_px)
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
                win_mses.append(patch_mse + 0.15 * hf_patch)
                if idx == 0:
                    next_ref = g16.detach()
            # Expand segment-level marginal MSE drop per slice across slices 1..S-1
            per_slice_gains: list[Tensor] = []
            for i in range(len(tier_slices) - 1):
                span = tier_slices[i + 1] - tier_slices[i]
                gain = ((win_mses[i] - win_mses[i + 1]) / float(span)).clamp_min(1e-6)
                per_slice_gains.append(gain.unsqueeze(-1).expand(-1, -1, span))
            oracle_gains = torch.cat(per_slice_gains, dim=-1)
            oracle_norm = oracle_gains / (oracle_gains.mean(dim=(1, 2), keepdim=True) + 1e-6)
            state = WinStateCache(next_ref)

        err = pre_q.float().norm(dim=-1, keepdim=True).to(pre_q.dtype)
        pred_gains = model.scorer(pre_q, win_values, err).reshape(b, windows, -1)
        pred_norm = pred_gains / (pred_gains.mean(dim=(1, 2), keepdim=True) + 1e-6)
        losses.append(F.smooth_l1_loss(pred_norm, oracle_norm))

    total_loss = torch.stack(losses).mean()
    total_loss.backward()
    optimizer.step()
    return float(total_loss.detach())
