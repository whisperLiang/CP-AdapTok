"""Signed DCVC rANS records for progressive chunks."""

from typing import Any

import torch
from torch import Tensor


class NativeEntropy:
    def __init__(self, model: Any):
        from pht_entropy_native import SignedBank

        # Expose the official CDFs for downstream diagnostics.
        self.y_tables = y, y_sizes = model.gaussian_encoder.get_cdf_info()
        self.z_tables = z, z_sizes = model.bit_estimator_z.get_cdf_info()
        self.bank = SignedBank(y, y_sizes, z, z_sizes)

    def decode_z(self, payload: bytes, qp: int, shape: tuple[int, ...], device: torch.device) -> Tensor:
        _, channels, height, width = shape
        values = self.bank.decode_z(payload, channels * height * width, qp * channels, channels)
        return torch.from_numpy(values.reshape(1, height, width, channels)).to(device).permute(0, 3, 1, 2)
