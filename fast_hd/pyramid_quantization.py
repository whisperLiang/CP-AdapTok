"""Calibrated binary spherical quantization and per-block diagnostics."""

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .quantization import FSQ, Quantizer, _straight_through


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


class _CalibratedQuantizer(Quantizer):
    def __init__(self, width: int, dim: int, init_gain: float):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-6, elementwise_affine=False)
        self.projection = nn.Linear(width, dim, bias=False)
        self.gain = nn.Parameter(torch.tensor(float(init_gain)))

    def _project(self, x: Tensor, limit: int | None) -> Tensor:
        # Keep the projection shape fixed when cutting within a pass to preserve the original signs.
        return self.projection(self.norm(x))[:, :limit] * self.gain.to(x.dtype)


class AntiCollapseBSQ(_CalibratedQuantizer):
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
        super().__init__(width, dim, init_gain)
        self.dim, self.codebook_size = dim, 1 << dim
        self.scale = 1 / math.sqrt(dim)
        self.register_buffer("bit_weights", 1 << torch.arange(dim, dtype=torch.int32), persistent=False)
        self.beta = beta
        self.loss_weights = dict(beta=beta, w_commit=w_commit, w_ent=w_ent, gamma=gamma, w_decorr=w_decorr)

    def forward(
        self, x: Tensor, alpha: float = 1.0, diagnostics: bool = False, *, limit: int | None = None,
    ) -> StageQuantized:
        projected = self._project(x, limit)
        # The bounded projection keeps the learned gain meaningful after L2 normalization.
        u = F.normalize(projected.float().tanh(), dim=-1, eps=1e-6)
        bits = u >= 0
        q = self._values(bits)
        codes = (bits.to(torch.int32) * self.bit_weights).sum(dim=-1, dtype=torch.int32)
        loss = bsq_aux_loss(u, q, **self.loss_weights) if self.training else u.new_zeros(())
        values = _straight_through(u, q, u.dtype)
        if self.training and alpha != 1.0:
            values = torch.lerp(u, values, alpha)
        stats = _diagnostics(projected, codes, bits, _probabilities(u, self.beta)) if diagnostics else None
        return StageQuantized(values.to(projected.dtype), codes, loss, stats)

    def _values(self, bits: Tensor) -> Tensor:
        return (2 * bits.float() - 1) * self.scale

    def dequantize(self, codes: Tensor) -> Tensor:
        return self._values((codes[..., None].to(torch.int32) & self.bit_weights) != 0)


class CalibratedFSQ(_CalibratedQuantizer):
    def __init__(self, width: int, levels: tuple[int, ...], init_gain: float):
        super().__init__(width, len(levels), init_gain)
        self.fsq = FSQ(levels)
        self.dim, self.codebook_size = self.fsq.dim, self.fsq.codebook_size
        if self.codebook_size > 2**31:
            raise ValueError("FSQ code indices must fit int32")

    def forward(
        self, x: Tensor, alpha: float = 1.0, diagnostics: bool = False, *, limit: int | None = None,
    ) -> StageQuantized:
        projected = self._project(x, limit)
        values, codes, loss = self.fsq(projected)
        codes = codes.to(torch.int32)
        if self.training and alpha != 1.0:
            values = torch.lerp(projected.float().tanh().to(values.dtype), values, alpha)
        stats = _diagnostics(projected, codes) if diagnostics else None
        return StageQuantized(values, codes, loss, stats)

    def dequantize(self, codes: Tensor) -> Tensor:
        return self.fsq.dequantize(codes)
