"""Per-tile marginal gains, slice budget allocation, and tensor window layout."""

from itertools import pairwise

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def partition_windows_2d(feature: Tensor, window_size: int) -> Tensor:
    """[B, C, H, W] -> [B * Gh * Gw, C, window_size, window_size]."""
    b, c, h, w = feature.shape
    gh, gw = h // window_size, w // window_size
    x = feature.reshape(b, c, gh, window_size, gw, window_size)
    return x.permute(0, 2, 4, 1, 3, 5).reshape(b * gh * gw, c, window_size, window_size)


def unpartition_windows_2d(windows: Tensor, b: int, h: int, w: int, window_size: int) -> Tensor:
    """[B * Gh * Gw, C, window_size, window_size] -> [B, C, H, W]."""
    gh, gw = h // window_size, w // window_size
    c = windows.size(1)
    x = windows.reshape(b, gh, gw, c, window_size, window_size)
    return x.permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)


class WindowMarginScorer(nn.Module):
    """Parallel MLP predicting marginal distortion gain for every progressive slice."""

    slice_prior: Tensor

    def __init__(self, width: int, q_dim: int, slice_tokens: int, max_slices: int):
        super().__init__()
        self.slice_tokens = slice_tokens
        self.max_slices = max_slices
        in_dim = width + q_dim + 1
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, width // 2),
            nn.SiLU(),
            nn.Linear(width // 2, 1),
        )
        self.register_buffer("slice_prior", torch.linspace(0.5, -0.5, max_slices), persistent=False)

    def forward(self, pre_quant: Tensor, quantized_values: Tensor, pre_proj_norm: Tensor) -> Tensor:
        bm, k_max, _ = pre_quant.shape
        slices = k_max // self.slice_tokens
        param_dtype = next(self.net.parameters()).dtype
        joined = torch.cat(
            (pre_quant.detach(), quantized_values.detach(), pre_proj_norm.detach()), dim=-1,
        ).to(param_dtype)
        pooled = joined.reshape(bm, slices, self.slice_tokens, -1).mean(dim=2)
        raw = self.net(pooled).squeeze(-1) + self.slice_prior[:slices].to(param_dtype)
        return F.softplus(raw[:, 1:].float()) + 1e-6


def allocate_window_slices(
    marginal_gains: Tensor,
    total_tokens: int,
    *,
    num_windows: int,
    slice_tokens: int,
    max_slices: int,
    tier_slices: tuple[int, ...] | None = None,
) -> Tensor:
    """Exact O(M*S) GPU marginal-gain allocator; uses whole-segment priority when tier_slices is given."""
    b, m, extra_per_win = marginal_gains.shape
    if m != num_windows or extra_per_win != max_slices - 1:
        raise ValueError("marginal_gains shape does not match window/slice geometry")
    min_tokens = m * slice_tokens
    max_tokens = m * max_slices * slice_tokens
    if total_tokens < min_tokens or total_tokens > max_tokens or total_tokens % slice_tokens:
        raise ValueError(
            f"total_tokens must be a multiple of {slice_tokens} in [{min_tokens}, {max_tokens}]"
        )
    extra_budget = (total_tokens - min_tokens) // slice_tokens
    counts = torch.ones((b, m), dtype=torch.int64, device=marginal_gains.device)
    if extra_budget == 0:
        return counts
    if extra_budget == m * extra_per_win:
        return torch.full((b, m), max_slices, dtype=torch.int64, device=marginal_gains.device)
    if tier_slices is not None and len(tier_slices) >= 2 and tier_slices[0] == 1 and tier_slices[-1] == max_slices:
        # Whole-segment marginal-density greedy allocation: upgrades complete spatial subgrids first
        # and splits at most one boundary window to hit exact total_tokens.
        seg_means: list[Tensor] = []
        seg_costs: list[int] = []
        for s0, s1 in pairwise(tier_slices):
            seg_means.append(marginal_gains[:, :, s0 - 1 : s1 - 1].mean(dim=-1))
            seg_costs.append(s1 - s0)
        num_segs = len(seg_costs)
        scores = torch.stack(seg_means, dim=-1)  # [B, M, num_segs]
        scores = torch.cummin(scores, dim=-1).values
        # Tiny monotonic tie-breaker guarantees earlier segments of a window precede later ones.
        seg_order = torch.arange(num_segs, device=marginal_gains.device, dtype=scores.dtype)
        scores = scores * (1.0 - 1e-6 * seg_order)
        flat_scores = scores.reshape(b, m * num_segs)
        sorted_idx = torch.argsort(flat_scores, dim=-1, descending=True, stable=True)
        win_ids = (
            torch.arange(m, device=marginal_gains.device, dtype=torch.int64)
            .unsqueeze(1)
            .expand(m, num_segs)
            .reshape(1, m * num_segs)
            .expand(b, -1)
        )
        costs = (
            torch.tensor(seg_costs, device=marginal_gains.device, dtype=torch.int64)
            .unsqueeze(0)
            .expand(m, num_segs)
            .reshape(1, m * num_segs)
            .expand(b, -1)
        )
        sorted_win = win_ids.gather(1, sorted_idx)
        sorted_cost = costs.gather(1, sorted_idx)
        cum = sorted_cost.cumsum(dim=-1)
        full_mask = cum <= extra_budget
        full_add = sorted_cost * full_mask.to(torch.int64)
        counts.scatter_add_(1, sorted_win, full_add)
        rem = extra_budget - full_add.sum(dim=-1)
        first_ungranted = full_mask.to(torch.int64).sum(dim=-1).clamp_max(m * num_segs - 1)
        boundary_win = sorted_win.gather(1, first_ungranted[:, None])
        counts.scatter_add_(1, boundary_win, rem[:, None])
        return counts
    monotone = torch.cummin(marginal_gains, dim=-1).values
    flat = monotone.reshape(b, m * extra_per_win)
    _, top_idx = torch.topk(flat, k=extra_budget, dim=-1, largest=True, sorted=False)
    win_idx = top_idx // extra_per_win
    counts.scatter_add_(1, win_idx, torch.ones_like(win_idx, dtype=torch.int64))
    return counts
