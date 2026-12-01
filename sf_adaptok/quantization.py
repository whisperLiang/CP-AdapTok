"""Gain-shape PolarBSQ, straight-through gradients, and codebook diagnostics."""

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class CodeDiagnostics:
    unique_codes_per_block: tuple[int, ...]
    bit_flip_rate: tuple[tuple[float, ...], ...]
    soft_marginals: tuple[tuple[float, ...], ...]
    pre_quant_std: float
    codebook_perplexity: tuple[float, ...]


class StageQuantized(NamedTuple):
    values: Tensor
    codes: Tensor
    loss: Tensor
    diagnostics: CodeDiagnostics | None


def _straight_through(surrogate: Tensor, discrete: Tensor, dtype: torch.dtype) -> Tensor:
    return (discrete.detach() + (surrogate - surrogate.detach())).to(dtype)


def _entropy(p: Tensor) -> Tensor:
    p = p.clamp(1e-6, 1 - 1e-6)
    return -p * p.log() - (1 - p) * torch.log1p(-p)


def _probabilities(u: Tensor, beta: float) -> Tensor:
    return (u * (beta * math.sqrt(u.size(-1)))).sigmoid()


def bsq_aux_loss(
    u: Tensor,
    q: Tensor,
    *,
    beta: float = 2.0,
    w_commit: float = 0.1,
    w_ent: float = 0.1,
    gamma: float = 2.0,
    w_decorr: float = 0.1,
) -> Tensor:
    with torch.autocast(u.device.type, enabled=False):
        u = u.float()
        p = _probabilities(u, beta)
        entropy = _entropy(p).mean() - gamma * _entropy(p.mean(dim=(0, 1))).mean()
        flat = u.flatten(0, 1)
        standardized = F.normalize(flat - flat.mean(dim=0), dim=0, eps=1e-6)
        correlation = standardized.T @ standardized
        identity = torch.eye(correlation.size(0), device=u.device, dtype=u.dtype)
        decorrelation = (correlation - identity).square().mean()
        commitment = F.mse_loss(u, q.detach().float())
        return w_commit * commitment + w_ent * entropy + w_decorr * decorrelation


@torch.no_grad()
def _diagnostics(
    projected: Tensor, codes: Tensor, bits: Tensor | None = None, p: Tensor | None = None
) -> CodeDiagnostics:
    used, perplexity = [], []
    for row in codes:
        _, counts = row.unique(return_counts=True)
        distribution = counts.float() / row.numel()
        used.append(counts.numel())
        perplexity.append(float((-distribution * distribution.log()).sum().exp()))
    hard = () if bits is None else tuple(map(tuple, bits.float().mean(dim=1).tolist()))
    soft = () if p is None else tuple(map(tuple, p.mean(dim=1).tolist()))
    return CodeDiagnostics(tuple(used), hard, soft, float(projected.float().std(unbiased=False)), tuple(perplexity))


class _SphericalShape(nn.Module):
    """A transport code is the little-endian bit mask of a spherical sign vector."""

    bit_weights: Tensor

    def __init__(
        self,
        width: int,
        dim: int = 14,
        *,
        init_gain: float = 1.5,
        beta: float = 2.0,
        w_commit: float = 0.1,
        w_ent: float = 0.1,
        gamma: float = 2.0,
        w_decorr: float = 0.1,
    ):
        if type(dim) is not int or not 2 <= dim <= 31:
            raise ValueError("BSQ dim must be in [2, 31] for int32 transport")
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-6, elementwise_affine=False)
        self.projection = nn.Linear(width, dim, bias=False)
        self.gain = nn.Parameter(torch.tensor(float(init_gain)))
        self.dim, self.codebook_size = dim, 1 << dim
        self.scale = 1 / math.sqrt(dim)
        self.register_buffer("bit_weights", 1 << torch.arange(dim, dtype=torch.int32), persistent=False)
        self.loss_weights = dict(beta=beta, w_commit=w_commit, w_ent=w_ent, gamma=gamma, w_decorr=w_decorr)

    def forward(
        self, x: Tensor, alpha: float,
    ) -> StageQuantized:
        projected = self.projection(self.norm(x))[:, :] * self.gain.to(x.dtype)
        # The bounded projection keeps the learned gain meaningful after L2 normalization.
        u = F.normalize(projected.float().tanh(), dim=-1, eps=1e-6)
        bits = u >= 0
        q = self._values(bits)
        codes = (bits.to(torch.int32) * self.bit_weights).sum(dim=-1, dtype=torch.int32)
        loss = bsq_aux_loss(u, q, **self.loss_weights) if self.training else u.new_zeros(())
        values = _straight_through(u, q, u.dtype)
        if self.training and alpha != 1.0:
            values = torch.lerp(u, values, alpha)
        return StageQuantized(values.to(projected.dtype), codes, loss, None)

    def _values(self, bits: Tensor) -> Tensor:
        return (2 * bits.float() - 1) * self.scale

    def dequantize(self, codes: Tensor) -> Tensor:
        return self._values((codes[..., None].to(torch.int32) & self.bit_weights) != 0)


class GainShapePolarBSQ(nn.Module):
    """Gain-shape quantization combining a spherical sign vector and scalar amplitude."""

    def __init__(
        self,
        width: int,
        dir_bits: int = 11,
        gain_levels: int = 8,
        *,
        init_gain: float = 1.5,
        beta: float = 2.0,
        w_commit: float = 0.1,
        w_ent: float = 0.1,
        gamma: float = 2.0,
        w_decorr: float = 0.15,
    ):
        super().__init__()
        if not 2 <= dir_bits <= 24 or gain_levels < 2 or (1 << dir_bits) * gain_levels >= 2**31:
            raise ValueError("invalid GainShapePolarBSQ dir_bits or gain_levels")
        self.dir_bits = dir_bits
        self.gain_levels = gain_levels
        self.dim = dir_bits
        self.codebook_size = (1 << dir_bits) * gain_levels
        self.dir_bsq = _SphericalShape(
            width,
            dir_bits,
            init_gain=init_gain,
            beta=beta,
            w_commit=w_commit,
            w_ent=w_ent,
            gamma=gamma,
            w_decorr=w_decorr,
        )
        self.gain_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.gain_proj = nn.Linear(width, 1)
        self.norm_scale = nn.Parameter(torch.tensor(1.0))
        self.max_gain = nn.Parameter(torch.tensor(2.0))

    def forward(
        self, x: Tensor, alpha: float = 1.0, diagnostics: bool = False, *, limit: int | None = None,
    ) -> StageQuantized:
        x_slice = x[:, :limit]
        q_dir = self.dir_bsq(x_slice, alpha=alpha)
        gate_raw = self.gain_proj(self.gain_norm(x_slice))
        with torch.autocast(x.device.type, enabled=False):
            xf = x_slice.float()
            rms = xf.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
            gate = torch.sigmoid(gate_raw.float() + 1.0)
            raw_g = rms * F.softplus(self.norm_scale.float()) * gate
            u = torch.tanh(raw_g * 0.5)
            max_idx = float(self.gain_levels - 1)
            scaled = u * max_idx
            g_idx = scaled.round()
            g_ste = _straight_through(scaled, g_idx, scaled.dtype) if self.training else g_idx
            if self.training and alpha != 1.0:
                g_ste = torch.lerp(scaled, g_ste, alpha)
            gain = (g_ste / max_idx) * F.softplus(self.max_gain.float())
            values = q_dir.values.float() * gain
            codes = q_dir.codes * self.gain_levels + g_idx.squeeze(-1).to(torch.int32)
        stats = _diagnostics(values, codes) if diagnostics else None
        return StageQuantized(values.to(q_dir.values.dtype), codes, q_dir.loss, stats)

    def dequantize(self, codes: Tensor) -> Tensor:
        dir_codes = torch.div(codes, self.gain_levels, rounding_mode="floor")
        g_idx = (codes % self.gain_levels).to(torch.float32)
        with torch.autocast(codes.device.type, enabled=False):
            dir_vals = self.dir_bsq.dequantize(dir_codes).float()
            gain = (g_idx / float(self.gain_levels - 1)).unsqueeze(-1) * F.softplus(self.max_gain.float())
            return dir_vals * gain

    def utilization(self, codes: Tensor) -> dict[str, int | float]:
        used = codes.unique().numel()
        return {"used": used, "size": self.codebook_size, "fraction": used / self.codebook_size}
