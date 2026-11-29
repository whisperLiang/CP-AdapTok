"""Pyr-AdapTok spatial residuals, prefix transport, and causal block processing."""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import NamedTuple, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .pyramid_backbone import (
    RGB_CHANNELS,
    WIDTHS,
    CausalConvNeXt,
    CausalPyramidDecoder,
    CausalPyramidEncoder,
    _dtype,
    rgb_frames,
    upsample_grid,
)
from .pyramid_config import PyramidConfig, pyramid_size
from .pyramid_quantization import AntiCollapseBSQ, CalibratedFSQ, CodeDiagnostics, StageQuantized
from .routing import allocate_tiers
from .stem import BLOCK_FRAMES

TierPlan = int | Sequence[int] | None


@dataclass(frozen=True)
class TemporalStateCache:
    """One retained F32 reconstruction and the causal convolution's previous input."""

    previous: Tensor | None = None
    left: Tensor | None = None


@dataclass(frozen=True)
class PyramidPacket:
    codes: Tensor
    output_size: tuple[int, int]
    frames: int

    @property
    def num_tokens(self) -> int:
        return self.codes.size(1)


@dataclass(frozen=True)
class EncodedPyramidBlock:
    packet: PyramidPacket
    cache: TemporalStateCache
    quantization_loss: Tensor
    diagnostics: tuple[CodeDiagnostics, ...]

    @property
    def codes(self) -> Tensor:
        return self.packet.codes


class DecodedPyramidBlock(NamedTuple):
    reconstruction: Tensor
    cache: TemporalStateCache


class PyramidOutput(NamedTuple):
    reconstruction: Tensor
    blocks: tuple[EncodedPyramidBlock, ...]


class PyramidSupervision(NamedTuple):
    coarse: tuple[Tensor, Tensor]
    intermediate: Tensor
    full: Tensor
    tier: int
    quantization_loss: Tensor
    diagnostics: tuple[CodeDiagnostics, ...]


class _Path(NamedTuple):
    features: tuple[Tensor, ...]
    parts: tuple[StageQuantized, ...]

    def prefix(self, passes: int) -> "_Path":
        return _Path(self.features[:passes], self.parts[:passes])

    def loss(self) -> Tensor:
        return torch.stack([part.loss for part in self.parts]).mean()

    def diagnostics(self) -> tuple[CodeDiagnostics, ...]:
        return tuple(part.diagnostics for part in self.parts if part.diagnostics is not None)


class _StageDecoder(nn.Module):
    def __init__(self, dim: int, width: int):
        super().__init__()
        self.project = nn.Linear(dim, width, bias=False)
        self.refine = CausalConvNeXt(width)

    def forward(self, grid: Tensor) -> Tensor:
        features = self.project(grid).movedim(-1, 1).unsqueeze(2)
        return self.refine(features).squeeze(2)


class _ResidualPass(nn.Module):
    def __init__(self, stride: int, config: PyramidConfig):
        super().__init__()
        width = WIDTHS[stride]
        self.interleave = stride == 32 and config.interleave
        self.quantizer: AntiCollapseBSQ | CalibratedFSQ
        if config.quantizer == "bsq":
            self.quantizer = AntiCollapseBSQ(
                width, config.quantizer_dim, init_gain=config.init_gain, beta=config.beta,
                w_commit=config.w_commit, w_ent=config.w_ent, gamma=config.gamma, w_decorr=config.w_decorr,
            )
        else:
            self.quantizer = CalibratedFSQ(width, config.fsq_levels, config.init_gain)
        self.decoder = _StageDecoder(self.quantizer.dim, width)

    def encode(self, residual: Tensor, alpha: float, diagnostics: bool, limit: int | None) -> StageQuantized:
        b, c, h, w = residual.shape
        grid = residual.movedim(1, -1)
        if self.interleave:
            grid = grid.reshape(b, h // 2, 2, w // 2, 2, c).permute(0, 2, 4, 1, 3, 5)
        return self.quantizer(grid.reshape(b, h * w, c), alpha, diagnostics, limit=limit)

    def decode(self, values: Tensor, size: tuple[int, int]) -> Tensor:
        b, retained, c = values.shape
        h, w = size
        if retained < h * w:
            values = F.pad(values, (0, 0, 0, h * w - retained))
        if self.interleave:
            values = values.reshape(b, 2, 2, h // 2, w // 2, c).permute(0, 3, 1, 4, 2, 5)
        return self.decoder(values.reshape(b, h, w, c))


class PyrAdapTok(nn.Module):
    """Local RGB video codec with independent coarse-to-fine residual passes."""

    def __init__(self, config: PyramidConfig | None = None):
        super().__init__()
        self.config = config or PyramidConfig()
        self.encoder = CausalPyramidEncoder()
        self.decoder = CausalPyramidDecoder()
        stages = [_ResidualPass(stride, self.config) for stride in self.config.strides]
        self.stages = nn.ModuleList(stages)
        self.codebook_size = stages[0].quantizer.codebook_size
        self.to_f32 = nn.Conv2d(WIDTHS[64], WIDTHS[32], 1, bias=False)
        self.prior = nn.Conv2d(WIDTHS[32], WIDTHS[128], 1, bias=False)
        self.prior_gate = nn.Parameter(torch.tensor(-1.7))
        heads = [nn.Conv2d(WIDTHS[stride], RGB_CHANNELS, 1) for stride in (128, 64)]
        nn.init.normal_(self.to_f32.weight, std=0.002)
        for head in heads:
            nn.init.zeros_(head.weight)
            assert head.bias is not None
            nn.init.zeros_(head.bias)
        self.coarse_rgb = nn.ModuleList(heads)

    def _passes(self, count: int) -> Iterator[_ResidualPass]:
        return islice(cast(Iterable[_ResidualPass], self.stages), count)

    def token_counts(self, output_size: tuple[int, int]) -> tuple[int, ...]:
        return self.config.token_counts(output_size)

    def allocate(self, distortions: Tensor, output_size: tuple[int, int], total_tokens: int) -> tuple[int, ...]:
        counts = self.token_counts(output_size)
        return tuple(counts.index(count) for count in allocate_tiers(distortions, counts, total_tokens))

    def _prediction(self, cache: TemporalStateCache) -> Tensor | None:
        if cache.previous is None:
            return None
        x = F.avg_pool2d(cache.previous, 2, ceil_mode=True, count_include_pad=False)
        x = F.avg_pool2d(x, 2, ceil_mode=True, count_include_pad=False)
        return self.prior(x) * self.prior_gate.sigmoid().to(x.dtype)

    def _up(self, feature: Tensor, stride: int, size: tuple[int, int]) -> Tensor:
        if stride == 32:
            feature = feature[:, :WIDTHS[32]] + self.to_f32(feature)
        return upsample_grid(feature, size)

    def _aligned(
        self, feature: Tensor | None, index: int, size: tuple[int, int]
    ) -> Tensor | None:
        if index == 0 or self.config.strides[index] == self.config.strides[index - 1]:
            return feature
        assert feature is not None
        return self._up(feature, self.config.strides[index], size)

    def _features_at_decoder(
        self, feature: Tensor, stride: int, size: tuple[int, int]
    ) -> tuple[Tensor, Tensor | None]:
        if stride == 16:
            return F.avg_pool2d(feature, 2), feature
        if stride == 128:
            feature = self._up(feature, 64, pyramid_size(size, 64))
        if stride >= 64:
            feature = self._up(feature, 32, pyramid_size(size, 32))
        return feature, None

    def _encode_path(
        self,
        grids: dict[int, Tensor],
        cache: TemporalStateCache,
        tier: int | None,
        alpha: float,
        diagnostics: bool,
        limits: tuple[int, ...] | None = None,
    ) -> _Path:
        count, boundaries = self._pass_plan(tier, limits)
        feature = self._prediction(cache)
        features, parts = [], []
        for i, stage in enumerate(self._passes(count)):
            target = grids[self.config.strides[i]]
            base = self._aligned(feature, i, (target.size(-2), target.size(-1)))
            residual = target if base is None else target - base
            # The prospective residual is already needed by the next pass. The router adds no network.
            if i in boundaries and bool((residual.flatten(1).float().norm(dim=1) < boundaries[i]).all()):
                break
            part = stage.encode(residual, alpha, diagnostics, None if limits is None else limits[i])
            correction = stage.decode(part.values, (target.size(-2), target.size(-1)))
            feature = correction if base is None else base + correction
            parts.append(part)
            features.append(feature)
        return _Path(tuple(features), tuple(parts))

    def _pass_plan(self, tier: int | None, limits: tuple[int, ...] | None) -> tuple[int, dict[int, float]]:
        if limits is not None:
            if tier is not None:
                raise ValueError("choose either a tier or a token prefix")
            return len(limits), {}
        if tier is not None:
            return self.config.pass_counts[self.config.require_tier(tier)], {}
        return len(self.stages), dict(zip(self.config.pass_counts, self.config.energy_thresholds))

    def _encoded(
        self, path: _Path, size: tuple[int, int], frames: int, grid: Tensor, left: Tensor
    ) -> EncodedPyramidBlock:
        codes = torch.cat([part.codes for part in path.parts], dim=1)
        return EncodedPyramidBlock(
            PyramidPacket(codes, size, frames), TemporalStateCache(grid.detach(), left),
            path.loss(), path.diagnostics(),
        )

    @staticmethod
    def _check_video(x: Tensor) -> None:
        if x.ndim != 5 or x.size(1) != 3 or min(x.shape) < 1 or not x.is_floating_point():
            raise ValueError("expected nonempty floating point RGB video in BCTHW layout")

    def encode_block(
        self, x: Tensor, tier: int | None = None, cache: TemporalStateCache | None = None,
        *, prefix_tokens: int | None = None, diagnostics: bool = False,
    ) -> EncodedPyramidBlock:
        """Encode up to four frames and return the state for exactly the transmitted prefix."""
        state = cache or TemporalStateCache()
        path, left = self._analyze_block(x, tier, state, diagnostics, prefix_tokens)
        size = (x.size(-2), x.size(-1))
        grid, _ = self._features_at_decoder(path.features[-1], self.config.strides[len(path.parts) - 1], size)
        return self._encoded(path, size, x.size(2), grid, left)

    def _analyze_block(
        self, x: Tensor, tier: int | None, state: TemporalStateCache, diagnostics: bool,
        prefix_tokens: int | None = None,
    ) -> tuple[_Path, Tensor]:
        self._check_video(x)
        if x.size(2) > BLOCK_FRAMES:
            raise ValueError("encode_block accepts at most four frames")
        size = (x.size(-2), x.size(-1))
        limits = None if prefix_tokens is None else self.config.prefix_sizes(size, prefix_tokens)
        grids, left = self.encoder(x, state.left)
        return self._encode_path(grids, state, tier, 1.0, diagnostics, limits), left

    def _code_features(self, packet: PyramidPacket, cache: TemporalStateCache) -> tuple[Tensor, int]:
        limits = self.config.prefix_sizes(packet.output_size, packet.num_tokens)
        feature = self._prediction(cache)
        offset = 0
        for i, (stage, count) in enumerate(zip(self._passes(len(limits)), limits, strict=True)):
            stride = self.config.strides[i]
            h, w = pyramid_size(packet.output_size, stride)
            end = offset + count
            values = stage.quantizer.dequantize(packet.codes[:, offset:end])
            values = values.to(_dtype(packet.codes, stage.decoder.project.weight))
            base = self._aligned(feature, i, (h, w))
            correction = stage.decode(values, (h, w))
            feature = correction if base is None else base + correction
            offset = end
        assert feature is not None
        return feature, self.config.strides[len(limits) - 1]

    def decode_block(
        self, block: PyramidPacket | EncodedPyramidBlock, cache: TemporalStateCache | None = None,
    ) -> DecodedPyramidBlock:
        """Synthesize a prefix from its transport codes and the decoder's previous state."""
        packet = block.packet if isinstance(block, EncodedPyramidBlock) else block
        state = cache or TemporalStateCache()
        feature, stride = self._code_features(packet, state)
        return self._render(feature, stride, state.left, packet.output_size, packet.frames)

    def decode_codes(
        self, codes: Tensor, output_size: tuple[int, int], frames: int = BLOCK_FRAMES,
        *, cache: TemporalStateCache | None = None,
    ) -> DecodedPyramidBlock:
        if codes.ndim != 2 or codes.size(0) < 1 or codes.dtype != torch.int32:
            raise ValueError("expected int32 codes with shape (batch, tokens)")
        if len(output_size) != 2 or min(output_size) < 1 or not 1 <= frames <= BLOCK_FRAMES:
            raise ValueError("expected positive height and width and between one and four frames")
        codes = codes.to(self.prior.weight.device)
        if bool(((codes < 0) | (codes.to(torch.int64) >= self.codebook_size)).any()):
            raise ValueError("code index outside codebook")
        return self.decode_block(PyramidPacket(codes, output_size, frames), cache)

    @staticmethod
    def _blocks_with_tiers(
        blocks: Iterable[Tensor], tiers: TierPlan,
    ) -> Iterator[tuple[Tensor, int | None]]:
        if tiers is None or isinstance(tiers, int):
            return ((block, tiers) for block in blocks)
        return zip(blocks, tiers, strict=True)

    def encode(self, x: Tensor, tier: TierPlan = None, *, diagnostics: bool = False) -> tuple[EncodedPyramidBlock, ...]:
        self._check_video(x)
        cache = TemporalStateCache()
        result = []
        for block, retained in self._blocks_with_tiers(x.split(BLOCK_FRAMES, dim=2), tier):
            encoded = self.encode_block(block, retained, cache, diagnostics=diagnostics)
            cache = encoded.cache
            result.append(encoded)
        return tuple(result)

    def decode(self, blocks: Iterable[PyramidPacket | EncodedPyramidBlock]) -> Tensor:
        cache = TemporalStateCache()
        pixels = []
        for block in blocks:
            decoded = self.decode_block(block, cache)
            cache = decoded.cache
            pixels.append(decoded.reconstruction)
        return torch.cat(pixels, dim=2)

    def forward(self, x: Tensor, tier: TierPlan = None, *, diagnostics: bool = False) -> PyramidOutput:
        self._check_video(x)
        size = (x.size(-2), x.size(-1))
        encoder = TemporalStateCache()
        decoder_left = None
        blocks, pixels = [], []
        for block, retained in self._blocks_with_tiers(x.split(BLOCK_FRAMES, dim=2), tier):
            path, encoder_left = self._analyze_block(block, retained, encoder, diagnostics)
            decoded = self._finish_path(path, decoder_left, size, block.size(2))
            decoder_left = decoded.cache.left
            grid = decoded.cache.previous
            assert grid is not None
            encoded = self._encoded(path, size, block.size(2), grid, encoder_left)
            encoder = encoded.cache
            blocks.append(encoded)
            pixels.append(decoded.reconstruction)
        return PyramidOutput(torch.cat(pixels, dim=2), tuple(blocks))

    @torch.inference_mode()
    def stream(
        self, blocks: Iterable[Tensor], tiers: TierPlan = None,
    ) -> Iterator[tuple[PyramidPacket, Tensor]]:
        """Consume and yield one block at a time with independent encoder and decoder states."""
        encoder, decoder = TemporalStateCache(), TemporalStateCache()
        for block, tier in self._blocks_with_tiers(blocks, tiers):
            encoded = self.encode_block(block, tier, encoder)
            decoded = self.decode_block(encoded.packet, decoder)
            encoder, decoder = encoded.cache, decoded.cache
            yield encoded.packet, decoded.reconstruction

    def _finish_path(
        self, path: _Path, left: Tensor | None, size: tuple[int, int], frames: int,
    ) -> DecodedPyramidBlock:
        stride = self.config.strides[len(path.parts) - 1]
        return self._render(path.features[-1], stride, left, size, frames)

    def _render(
        self, feature: Tensor, stride: int, left: Tensor | None, size: tuple[int, int], frames: int,
    ) -> DecodedPyramidBlock:
        grid, high = self._features_at_decoder(feature, stride, size)
        pixels, left = self.decoder(grid, high, left, size, frames, fine=stride <= 32)
        return DecodedPyramidBlock(pixels, TemporalStateCache(grid.detach(), left))

    def progressive_blocks(
        self, x: Tensor, tiers: Sequence[int], *, alpha: float, diagnostics: bool = False,
    ) -> Iterator[PyramidSupervision]:
        """Share analysis, while full-rate and mixed-rate passes maintain their own retained history."""
        self._check_video(x)
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        size = (x.size(-2), x.size(-1))
        full_cache, mid_cache = TemporalStateCache(), TemporalStateCache()
        left = None
        for block, tier in zip(x.split(BLOCK_FRAMES, dim=2), tiers, strict=True):
            self.config.require_tier(tier)
            grids, left = self.encoder(block, left)
            full = self._encode_path(grids, full_cache, self.config.max_tier, alpha, diagnostics)
            if full_cache.previous is mid_cache.previous:
                mid = full.prefix(self.config.pass_counts[tier])
                quantization_loss = full.loss()
            else:
                mid = self._encode_path(grids, mid_cache, tier, alpha, False)
                quantization_loss = 0.5 * (full.loss() + mid.loss())
            full_decoded = self._finish_path(full, full_cache.left, size, block.size(2))
            mid_decoded = self._finish_path(mid, mid_cache.left, size, block.size(2))
            full_cache, mid_cache = full_decoded.cache, mid_decoded.cache
            h0, h1 = full.features[:2]
            coarse = (self._preview(h0, 0, block.size(2)), self._preview(h1, 1, block.size(2)))
            yield PyramidSupervision(
                coarse, mid_decoded.reconstruction, full_decoded.reconstruction, tier,
                quantization_loss, full.diagnostics(),
            )

    def _preview(self, feature: Tensor, index: int, frames: int) -> Tensor:
        rgb = feature[:, :RGB_CHANNELS] + self.coarse_rgb[index](feature)
        return 0.5 + rgb_frames(rgb)[:, :, -frames:]
