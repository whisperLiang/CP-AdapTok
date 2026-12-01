"""Closed-loop multi-grid spatial-1D window bottleneck, AdaLN refinement, and GPU top-k scorer."""

from itertools import pairwise

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .pyramid_backbone import CausalConvNeXt, _dtype
from .win_config import WinAdapTokConfig
from .win_quantization import (
    AntiCollapseBSQ,
    CalibratedSimVQ,
    CodeDiagnostics,
    GainShapePolarBSQ,
    build_win_quantizer,
)


def build_radial_dct_basis(window_size: int, max_tokens: int) -> Tensor:
    """Orthonormal 2D DCT-II basis rows ordered from DC to high radial spatial frequency."""
    import math

    coords = torch.arange(window_size, dtype=torch.float64)
    freqs = torch.arange(window_size, dtype=torch.float64)[:, None]
    dct1d = torch.cos(math.pi * (2.0 * coords + 1.0) * freqs / (2.0 * window_size))
    dct1d[0] *= math.sqrt(1.0 / window_size)
    dct1d[1:] *= math.sqrt(2.0 / window_size)
    modes: list[tuple[int, int, int, Tensor]] = []
    for u in range(window_size):
        for v in range(window_size):
            basis_2d = torch.outer(dct1d[u], dct1d[v]).reshape(-1)
            modes.append((u * u + v * v, u + v, u, basis_2d))
    modes.sort(key=lambda item: item[:3])
    stacked = torch.stack([item[3] for item in modes[:max_tokens]], dim=0)
    return stacked.to(torch.float32)


def _subgrid_shape(seg_len: int, index: int) -> tuple[int, int]:
    """Factor segment token count into an exact integer divisor 2D spatial sub-grid of the macro-window."""
    table: dict[tuple[int, int], tuple[int, int]] = {
        (4, 0): (2, 2),
        (4, 1): (2, 2),
        (8, 0): (2, 4),
        (8, 1): (4, 2),
        (8, 2): (2, 4),
        (12, 1): (3, 4),
        (16, 2): (4, 4),
        (16, 3): (4, 4),
        (32, 3): (4, 8),
        (32, 4): (4, 8),
        (36, 2): (6, 6),
        (64, 4): (8, 8),
        (72, 3): (6, 12),
        (144, 4): (12, 12),
        (144, 5): (12, 12),
    }
    if (seg_len, index) in table:
        return table[(seg_len, index)]
    h = int(seg_len**0.5)
    while h > 1 and seg_len % h != 0:
        h -= 1
    return h, seg_len // h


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


class _BudgetAdaLN2D(nn.Module):
    """Modulates [BM, C, W, W] window features by each window's active token ratio k_m / K_max."""

    freqs: Tensor

    def __init__(self, dim: int):
        super().__init__()
        import math

        half = 16
        self.register_buffer("freqs", 2.0 ** torch.arange(half, dtype=torch.float32) * math.pi, persistent=False)
        out_proj = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(out_proj.weight)
        nn.init.zeros_(out_proj.bias)
        self.mlp = nn.Sequential(nn.Linear(2 * half, dim), nn.SiLU(), out_proj)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)

    def forward(self, x: Tensor, ratio: Tensor) -> Tensor:
        angles = ratio.float().unsqueeze(-1) * self.freqs
        emb = torch.cat((angles.sin(), angles.cos()), dim=-1).to(x.dtype)
        scale, shift = self.mlp(emb).chunk(2, dim=-1)
        y = self.norm(x.permute(0, 2, 3, 1))
        y = y * (1.0 + scale[:, None, None, :]) + shift[:, None, None, :]
        return y.permute(0, 3, 1, 2)


def _active_channel_indices(width: int, index: int) -> Tensor:
    """Route each progressive segment to its Nyquist-resolvable Haar + context channels."""
    if width < 224 or index >= 3:
        return torch.arange(width, dtype=torch.int64)
    if index <= 1:
        # Tiers 0 & 1 (2x2 and 3x4 subgrids): ll16 [0:12] + learned semantic context [192:width]
        return torch.cat((torch.arange(0, 12), torch.arange(192, width)))
    # Tier 2 (6x6 subgrid): ll16 + d16 [0:48] + learned semantic context [192:width]
    return torch.cat((torch.arange(0, 48), torch.arange(192, width)))


class _SpatialSubgridSegment(nn.Module):
    """Closed-loop 1D segment that pools Nyquist-matched residual channels to (sh, sw) and refines."""

    ch_idx: Tensor

    def __init__(self, seg_len: int, subgrid: tuple[int, int], index: int, config: WinAdapTokConfig):
        super().__init__()
        full_width = config.width
        ch_idx = _active_channel_indices(full_width, index)
        seg_width = int(ch_idx.numel())
        self.full_width = full_width
        self.seg_width = seg_width
        self.all_channels = seg_width == full_width
        self.register_buffer("ch_idx", ch_idx, persistent=False)
        self.seg_len = seg_len
        self.subgrid = subgrid
        self.window_size = config.window_size
        self.pre_refine = CausalConvNeXt(seg_width)
        self.quantizer: AntiCollapseBSQ | CalibratedSimVQ | GainShapePolarBSQ = build_win_quantizer(
            config.quantizer,
            seg_width,
            config.quantizer_dim,
            config.simvq_codebook_size,
            init_gain=config.init_gain,
            beta=config.beta,
            w_commit=config.w_commit,
            w_ent=config.w_ent,
            gamma=config.gamma,
            w_decorr=config.w_decorr,
        )
        self.project = nn.Linear(self.quantizer.dim, seg_width, bias=False)
        nn.init.normal_(self.project.weight, std=0.05)
        self.post_refine = CausalConvNeXt(seg_width)
        self.up_embed = (
            nn.Identity() if self.all_channels else nn.Linear(seg_width, full_width, bias=False)
        )
        if not self.all_channels:
            assert isinstance(self.up_embed, nn.Linear)
            with torch.no_grad():
                self.up_embed.weight.zero_()
                self.up_embed.weight[ch_idx, torch.arange(seg_width)] = 1.0

    def encode(
        self, residual: Tensor, batch_size: int, alpha: float, diagnostics: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, CodeDiagnostics | None]:
        """residual: [B * M, C, W, W] -> latent [BM, L, full_C], values, codes, q_loss, stats."""
        bm = residual.size(0)
        windows = bm // batch_size
        sh, sw = self.subgrid
        sub_res = residual if self.all_channels else residual.index_select(1, self.ch_idx)
        pooled = F.adaptive_avg_pool2d(sub_res, (sh, sw))
        refined = self.pre_refine(pooled.unsqueeze(2)).squeeze(2)
        tokens = refined.flatten(2).transpose(1, 2)  # [BM, seg_len, seg_width]
        frame_tokens = tokens.reshape(batch_size, windows * self.seg_len, self.seg_width)
        q_out = self.quantizer(frame_tokens, alpha=alpha, diagnostics=diagnostics)
        values = q_out.values.reshape(bm, self.seg_len, -1)
        codes = q_out.codes.reshape(bm, self.seg_len)
        full_lat = tokens if self.all_channels else self.up_embed(tokens)
        return full_lat, values, codes, q_out.loss, q_out.diagnostics

    def decode(self, values: Tensor, valid_tokens: Tensor | None = None) -> Tensor:
        """values: [BM, seg_len, q_dim] -> [BM, full_C, W, W] residual correction."""
        dtype = _dtype(values, self.project.weight)
        vals = values.to(dtype)
        if valid_tokens is not None:
            vals = vals * valid_tokens.unsqueeze(-1).to(dtype)
        sh, sw = self.subgrid
        grid = self.project(vals).transpose(1, 2).reshape(vals.size(0), self.seg_width, sh, sw)
        refined = self.post_refine(grid.unsqueeze(2)).squeeze(2)
        if valid_tokens is not None:
            valid_grid = valid_tokens.reshape(vals.size(0), 1, sh, sw).to(dtype)
            refined = refined * valid_grid
        if (sh, sw) != (self.window_size, self.window_size):
            refined = F.interpolate(
                refined.contiguous(memory_format=torch.channels_last),
                size=(self.window_size, self.window_size),
                mode="bilinear",
                align_corners=False,
            )
        if not self.all_channels:
            out = refined.new_zeros((vals.size(0), self.full_width, self.window_size, self.window_size))
            out.index_copy_(1, self.ch_idx, refined)
            refined = out
        if valid_tokens is not None:
            active_win = valid_tokens.any(dim=-1)[:, None, None, None].to(dtype)
            refined = refined * active_win
        return refined


class WindowedResidualCodec(nn.Module):
    """Multi-segment closed-loop 1D-Matryoshka spatial-subgrid codec over local F16 windows."""

    def __init__(self, config: WinAdapTokConfig):
        super().__init__()
        self.config = config
        self.window_size = config.window_size
        self.max_tokens = config.max_tokens_per_window
        self.seg_bounds = tuple(pairwise((0, *config.tier_tokens_per_window)))
        segments = [
            _SpatialSubgridSegment(stop - start, _subgrid_shape(stop - start, idx), idx, config)
            for idx, (start, stop) in enumerate(self.seg_bounds)
        ]
        self.segments = nn.ModuleList(segments)
        self.post_adaln = _BudgetAdaLN2D(config.width)
        self.post_conv = CausalConvNeXt(config.width)
        self.post_scale = nn.Parameter(torch.full((config.width, 1, 1), 0.15))
        self.codebook_size = segments[0].quantizer.codebook_size
        self.quantizer_dim = segments[0].quantizer.dim

    def active_segment_count(self, win_tokens_needed: int) -> int:
        count = 0
        for start, _ in self.seg_bounds:
            if start >= win_tokens_needed:
                break
            count += 1
        return count

    def encode(
        self,
        residual_f16: Tensor,
        win_tokens_needed: int,
        alpha: float,
        diagnostics: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, tuple[CodeDiagnostics, ...]]:
        b = residual_f16.size(0)
        target_win = partition_windows_2d(residual_f16, self.window_size)
        num_segs = self.active_segment_count(win_tokens_needed)
        hat = torch.zeros_like(target_win)
        latents, vals_list, codes_list, losses = [], [], [], []
        stats_list: list[CodeDiagnostics] = []
        for idx in range(num_segs):
            seg = self.segments[idx]
            assert isinstance(seg, _SpatialSubgridSegment)
            rem = target_win if idx == 0 else target_win - hat
            lat, vals, codes, q_loss, stats = seg.encode(rem, b, alpha, diagnostics)
            if idx < num_segs - 1:
                hat = hat + seg.decode(vals)
            latents.append(lat)
            vals_list.append(vals)
            codes_list.append(codes)
            losses.append(q_loss)
            if stats is not None:
                stats_list.append(stats)
        return (
            torch.cat(latents, dim=1)[:, :win_tokens_needed],
            torch.cat(vals_list, dim=1)[:, :win_tokens_needed],
            torch.cat(codes_list, dim=1)[:, :win_tokens_needed],
            torch.stack(losses).mean(),
            tuple(stats_list),
        )

    def dequantize_window_codes(self, win_codes: Tensor) -> Tensor:
        k_pad = win_codes.size(1)
        parts: list[Tensor] = []
        for idx, (start, stop) in enumerate(self.seg_bounds):
            if start >= k_pad:
                break
            end = min(stop, k_pad)
            seg = self.segments[idx]
            assert isinstance(seg, _SpatialSubgridSegment)
            parts.append(seg.quantizer.dequantize(win_codes[:, start:end]))
        return torch.cat(parts, dim=1)

    def decode_values(
        self,
        win_values: Tensor,
        counts: Tensor,
        grid_hw: tuple[int, int],
        batch_size: int,
    ) -> Tensor:
        bm, k_pad, _ = win_values.shape
        dtype = _dtype(win_values, self.post_conv.depthwise.weight)
        hat = win_values.new_zeros((bm, self.config.width, self.window_size, self.window_size), dtype=dtype)
        uniform_full = bool((counts == k_pad).all())
        for idx, (start, stop) in enumerate(self.seg_bounds):
            if start >= k_pad:
                break
            seg = self.segments[idx]
            assert isinstance(seg, _SpatialSubgridSegment)
            seg_len = stop - start
            chunk = win_values[:, start : min(stop, k_pad)]
            if chunk.size(1) < seg_len:
                chunk = F.pad(chunk, (0, 0, 0, seg_len - chunk.size(1)))
                valid = torch.arange(start, stop, device=win_values.device)[None, :] < counts[:, None]
            elif uniform_full:
                valid = None
            else:
                valid = torch.arange(start, stop, device=win_values.device)[None, :] < counts[:, None]
            hat = hat + seg.decode(chunk, valid)

        ratio = counts.float() / float(self.max_tokens)
        mod = self.post_adaln(hat, ratio)
        delta = self.post_conv(mod.unsqueeze(2)).squeeze(2) - mod
        refined = hat + delta * self.post_scale.to(dtype)
        return unpartition_windows_2d(refined, batch_size, grid_hw[0], grid_hw[1], self.window_size)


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
