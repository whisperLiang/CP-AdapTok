"""Anti-collapse SimVQ and BSQ bottlenecks for Win-AdapTok."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .pyramid_quantization import AntiCollapseBSQ, CodeDiagnostics, StageQuantized, _diagnostics
from .quantization import Quantizer, _straight_through

__all__ = [
    "AntiCollapseBSQ",
    "CalibratedSimVQ",
    "CodeDiagnostics",
    "GainShapePolarBSQ",
    "StageQuantized",
    "build_win_quantizer",
]


class CalibratedSimVQ(Quantizer):
    """Reparameterized cosine SimVQ with frozen basis and shared linear projection."""

    codebook_basis: Tensor

    def __init__(
        self,
        width: int,
        dim: int = 16,
        codebook_size: int = 16384,
        *,
        init_gain: float = 1.5,
        inv_temperature: float = 20.0,
        w_commit: float = 0.25,
        w_ent: float = 0.1,
        gamma: float = 2.0,
    ):
        super().__init__()
        if codebook_size >= 2**31:
            raise ValueError("SimVQ codebook_size must fit signed int32")
        self.dim = dim
        self.codebook_size = codebook_size
        self.inv_temperature = inv_temperature
        self.w_commit = w_commit
        self.w_ent = w_ent
        self.gamma = gamma
        self.norm = nn.RMSNorm(width, eps=1e-6, elementwise_affine=False)
        self.projection = nn.Linear(width, dim, bias=False)
        self.gain = nn.Parameter(torch.tensor(float(init_gain)))
        basis = F.normalize(torch.randn(codebook_size, dim), dim=-1, eps=1e-6)
        self.register_buffer("codebook_basis", basis)
        self.codebook_proj = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.codebook_proj.weight)

    def _codebook(self) -> Tensor:
        with torch.autocast(self.codebook_basis.device.type, enabled=False):
            return F.normalize(self.codebook_proj(self.codebook_basis.float()), dim=-1, eps=1e-6)

    def forward(
        self, x: Tensor, alpha: float = 1.0, diagnostics: bool = False, *, limit: int | None = None,
    ) -> StageQuantized:
        projected = self.projection(self.norm(x))[:, :limit] * self.gain.to(x.dtype)
        with torch.autocast(x.device.type, enabled=False):
            u = F.normalize(projected.float(), dim=-1, eps=1e-6)
            codebook = self._codebook()
            logits = torch.einsum("bnd,kd->bnk", u, codebook) * self.inv_temperature
            codes = logits.argmax(dim=-1).to(torch.int32)
            q = F.embedding(codes.long(), codebook)
            if self.training:
                commit = self.w_commit * F.mse_loss(u, q.detach()) + F.mse_loss(q, u.detach())
                probs = logits.softmax(dim=-1)
                sample_ent = -(probs * (probs + 1e-8).log()).sum(dim=-1).mean()
                avg_probs = probs.mean(dim=(0, 1))
                avg_ent = -(avg_probs * (avg_probs + 1e-8).log()).sum()
                ent = (sample_ent - self.gamma * avg_ent) / math.log(self.codebook_size)
                loss = commit + self.w_ent * ent
            else:
                loss = u.new_zeros(())
            values = _straight_through(u, q, u.dtype)
            if self.training and alpha != 1.0:
                values = torch.lerp(u, values, alpha)
        stats = _diagnostics(projected, codes) if diagnostics else None
        return StageQuantized(values.to(projected.dtype), codes, loss, stats)

    def dequantize(self, codes: Tensor) -> Tensor:
        codebook = self._codebook()
        return F.embedding(codes.long(), codebook)


class GainShapePolarBSQ(Quantizer):
    """14-bit Polar (Gain-Shape) BSQ: 11-bit spherical direction x 8-level scalar amplitude (16,384 codes)."""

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
        self.dir_bsq = AntiCollapseBSQ(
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
        q_dir = self.dir_bsq(x_slice, alpha=alpha, diagnostics=False)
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


def build_win_quantizer(
    kind: str,
    width: int,
    dim: int,
    codebook_size: int,
    *,
    init_gain: float,
    beta: float,
    w_commit: float,
    w_ent: float,
    gamma: float,
    w_decorr: float,
    polar_gain_levels: int = 8,
) -> AntiCollapseBSQ | CalibratedSimVQ | GainShapePolarBSQ:
    if kind == "polar_bsq":
        return GainShapePolarBSQ(
            width,
            dim,
            polar_gain_levels,
            init_gain=init_gain,
            beta=beta,
            w_commit=w_commit,
            w_ent=w_ent,
            gamma=gamma,
            w_decorr=w_decorr,
        )
    if kind == "bsq":
        return AntiCollapseBSQ(
            width,
            dim,
            init_gain=init_gain,
            beta=beta,
            w_commit=w_commit,
            w_ent=w_ent,
            gamma=gamma,
            w_decorr=w_decorr,
        )
    if kind == "simvq":
        return CalibratedSimVQ(
            width,
            dim,
            codebook_size,
            init_gain=init_gain,
            w_commit=w_commit,
            w_ent=w_ent,
            gamma=gamma,
        )
    raise ValueError(f"unsupported quantizer kind: {kind!r}")
