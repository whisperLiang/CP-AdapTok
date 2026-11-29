"""Straight-through quantizers with explicit transportable integer codes."""

import math
from itertools import accumulate
from operator import mul
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Quantized(NamedTuple):
    values: Tensor
    codes: Tensor
    loss: Tensor


def _straight_through(surrogate: Tensor, discrete: Tensor, dtype: torch.dtype) -> Tensor:
    return (discrete.detach() + (surrogate - surrogate.detach())).to(dtype)


class Quantizer(nn.Module):
    dim: int
    codebook_size: int

    def dequantize(self, codes: Tensor) -> Tensor:
        raise NotImplementedError

    def utilization(self, codes: Tensor) -> dict[str, int | float]:
        used = codes.unique().numel()
        return {"used": used, "size": self.codebook_size, "fraction": used / self.codebook_size}


class _PackedQuantizer(Quantizer):
    levels: Tensor
    strides: Tensor

    def __init__(self, levels: tuple[int, ...]):
        super().__init__()
        if not levels or any(type(level) is not int or level < 2 for level in levels):
            raise ValueError("each dimension needs at least two integer levels")
        self.dim = len(levels)
        self.codebook_size = math.prod(levels)
        if self.codebook_size > torch.iinfo(torch.long).max:
            raise ValueError("packed codes must fit int64")
        self.register_buffer("levels", torch.tensor(levels, dtype=torch.long), persistent=False)
        strides = tuple(accumulate((1, *levels[:-1]), mul))
        self.register_buffer("strides", torch.tensor(strides, dtype=torch.long), persistent=False)

    def _pack(self, digits: Tensor) -> Tensor:
        return (digits.to(torch.long) * self.strides).sum(dim=-1)

    def _digits(self, codes: Tensor) -> Tensor:
        return (codes[..., None] // self.strides) % self.levels


class FSQ(_PackedQuantizer):
    """Finite scalar quantization with per-channel levels in [-1, 1]."""

    def __init__(self, levels: tuple[int, ...] = (8, 8, 8, 5, 5, 5)):
        super().__init__(levels)

    def _values(self, digits: Tensor) -> Tensor:
        return digits.float() * (2.0 / (self.levels - 1)) - 1.0

    def forward(self, x: Tensor) -> Quantized:
        bounded = x.float().tanh()
        digits = ((bounded + 1) * (self.levels - 1) / 2).round()
        values = _straight_through(bounded, self._values(digits), x.dtype)
        return Quantized(values, self._pack(digits), x.new_zeros(()))

    def dequantize(self, codes: Tensor) -> Tensor:
        return self._values(self._digits(codes))


class BSQ(_PackedQuantizer):
    """Binary spherical quantization with unit-norm code vectors."""

    def __init__(self, dim: int = 16):
        if type(dim) is not int or not 2 <= dim <= 62:
            raise ValueError("BSQ dim must be in [2, 62]")
        super().__init__((2,) * dim)
        self.scale = dim ** -0.5

    def _values(self, digits: Tensor) -> Tensor:
        return (digits.float() * 2 - 1) * self.scale

    def forward(self, x: Tensor) -> Quantized:
        normalized = F.normalize(x.float(), dim=-1, eps=1e-6)
        digits = normalized >= 0
        values = _straight_through(normalized, self._values(digits), x.dtype)
        return Quantized(values, self._pack(digits), x.new_zeros(()))

    def dequantize(self, codes: Tensor) -> Tensor:
        return self._values(self._digits(codes))


class VQ(Quantizer):
    """Optional learned nearest-neighbor codebook with commitment loss."""

    def __init__(self, dim: int = 16, codebook_size: int = 8192):
        super().__init__()
        if dim < 1 or codebook_size < 2:
            raise ValueError("VQ needs a positive dimension and at least two codes")
        self.dim, self.codebook_size = dim, codebook_size
        self.codebook = nn.Embedding(codebook_size, dim)
        nn.init.uniform_(self.codebook.weight, -1 / dim, 1 / dim)

    def forward(self, x: Tensor) -> Quantized:
        with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
            weights = self.codebook.weight.float()
            distance = weights.square().sum(-1) - 2 * (x.float() @ weights.T)
            codes = distance.argmin(dim=-1)
        quantized = self.dequantize(codes)
        commit = F.mse_loss(x.float(), quantized.detach().float())
        codebook_loss = F.mse_loss(quantized.float(), x.detach().float())
        return Quantized(_straight_through(x, quantized, x.dtype), codes, codebook_loss + 0.25 * commit)

    def dequantize(self, codes: Tensor) -> Tensor:
        return self.codebook(codes)
