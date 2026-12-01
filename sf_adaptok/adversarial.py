"""Lightweight multi-scale 2.5D/3D spectral-norm PatchGAN discriminator with LeCam regularization."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm


def _sn_conv2d(in_ch: int, out_ch: int, k: int, stride: int, padding: int) -> nn.Module:
    return spectral_norm(nn.Conv2d(in_ch, out_ch, k, stride=stride, padding=padding))


def _sn_conv3d(
    in_ch: int,
    out_ch: int,
    k: tuple[int, int, int],
    stride: tuple[int, int, int],
    padding: tuple[int, int, int],
) -> nn.Module:
    return spectral_norm(nn.Conv3d(in_ch, out_ch, k, stride=stride, padding=padding))


class _PatchBranch25D(nn.Module):
    """Fast 2D spatial strided layers followed by a 3D spatiotemporal patch head."""

    def __init__(self, base_ch: int):
        super().__init__()
        self.spatial = nn.Sequential(
            _sn_conv2d(3, base_ch, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            _sn_conv2d(base_ch, base_ch * 2, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            _sn_conv2d(base_ch * 2, base_ch * 4, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.temporal = nn.Sequential(
            _sn_conv3d(base_ch * 4, base_ch * 4, (3, 4, 4), stride=(1, 2, 2), padding=(1, 1, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            _sn_conv3d(base_ch * 4, 1, (3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)),
        )

    def forward(self, video: Tensor) -> Tensor:
        b, c, t, h, w = video.shape
        frames = video.transpose(1, 2).reshape(b * t, c, h, w).contiguous(memory_format=torch.channels_last)
        feat2d = self.spatial(frames)
        feat3d = feat2d.unflatten(0, (b, t)).transpose(1, 2).contiguous()
        return self.temporal(feat3d)


class PatchVideoDiscriminator(nn.Module):
    """Dual-scale (native + 1/2-res) 2.5D/3D PatchGAN discriminator for crisp 1080p video synthesis."""

    def __init__(self, base_ch: int = 48, multiscale: bool = True):
        super().__init__()
        self.fine = _PatchBranch25D(base_ch)
        self.coarse: _PatchBranch25D | None = _PatchBranch25D(max(32, base_ch // 2)) if multiscale else None

    def forward(self, video: Tensor) -> tuple[Tensor, ...]:
        x = video * 2.0 - 1.0
        outputs: list[Tensor] = [self.fine(x)]
        if self.coarse is not None and min(x.shape[-2:]) >= 64:
            b, c, t, h, w = x.shape
            half = F.avg_pool2d(x.transpose(1, 2).reshape(b * t, c, h, w), 2)
            half_vid = half.unflatten(0, (b, t)).transpose(1, 2)
            outputs.append(self.coarse(half_vid))
        return tuple(outputs)


def hinge_d_loss(real_logits: tuple[Tensor, ...], fake_logits: tuple[Tensor, ...]) -> Tensor:
    terms = [
        0.5 * (F.relu(1.0 - r.float()).mean() + F.relu(1.0 + f.float()).mean())
        for r, f in zip(real_logits, fake_logits, strict=True)
    ]
    return torch.stack(terms).mean()


def hinge_g_loss(fake_logits: tuple[Tensor, ...]) -> Tensor:
    return torch.stack([-f.float().mean() for f in fake_logits]).mean()


class LeCamEMA(nn.Module):
    """LeCam EMA regularization (Tseng et al., 2021) for data-efficient, non-collapsing GAN training."""

    ema_real: Tensor
    ema_fake: Tensor
    initialized: Tensor

    def __init__(self, decay: float = 0.99):
        super().__init__()
        self.decay = decay
        self.register_buffer("ema_real", torch.zeros(()))
        self.register_buffer("ema_fake", torch.zeros(()))
        self.register_buffer("initialized", torch.tensor(False))

    @staticmethod
    def _mean_logit(logits: tuple[Tensor, ...]) -> Tensor:
        return torch.stack([x.float().mean() for x in logits]).mean()

    def loss(self, real_logits: tuple[Tensor, ...], fake_logits: tuple[Tensor, ...]) -> Tensor:
        real_mean = self._mean_logit(real_logits)
        fake_mean = self._mean_logit(fake_logits)
        if not bool(self.initialized.item()):
            return real_mean.new_zeros(())
        reg_real = F.relu(real_mean - self.ema_fake).square()
        reg_fake = F.relu(self.ema_real - fake_mean).square()
        return reg_real + reg_fake

    @torch.no_grad()
    def update(self, real_logits: tuple[Tensor, ...], fake_logits: tuple[Tensor, ...]) -> None:
        real_mean = self._mean_logit(real_logits).detach()
        fake_mean = self._mean_logit(fake_logits).detach()
        if not bool(self.initialized.item()):
            self.ema_real.copy_(real_mean)
            self.ema_fake.copy_(fake_mean)
            self.initialized.fill_(True)
        else:
            self.ema_real.mul_(self.decay).add_(real_mean, alpha=1.0 - self.decay)
            self.ema_fake.mul_(self.decay).add_(fake_mean, alpha=1.0 - self.decay)
