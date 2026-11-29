"""Block-causal Fast-HD tokenization with explicit per-stream encoder state."""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import AsymmetricDecoder, AsymmetricEncoder, WindowBlock, split_kv
from .cache import StreamingKVCache
from .config import FastHDConfig
from .quantization import BSQ, FSQ, VQ, Quantized, Quantizer
from .routing import RouterState, TemporalTierRouter, TierScorer, allocate_tiers
from .stem import BLOCK_FRAMES, CausalWaveletConvDecoder, CausalWaveletConvEncoder, grid_size

Budget = int | Sequence[int] | None


@dataclass(frozen=True)
class EncodedBlock:
    values: Tensor
    codes: Tensor
    output_size: tuple[int, int]
    frames: int
    quantization_loss: Tensor
    router_distortion: Tensor | None = None
    tier_distortions: Tensor | None = None

    @property
    def num_tokens(self) -> int:
        return self.codes.size(1)


@dataclass(frozen=True)
class FastHDOutput:
    reconstruction: Tensor
    blocks: tuple[EncodedBlock, ...]


class _Route(NamedTuple):
    tier: int
    distortion: Tensor | None
    summary: Tensor | None


class FastHDAdapTok(nn.Module):
    def __init__(self, config: FastHDConfig | None = None):
        super().__init__()
        self.config = config or FastHDConfig()
        c = self.config
        self.stem = CausalWaveletConvEncoder(3, c.width, c.spatial_downsample)
        self.visual_encoder = nn.Sequential(
            *(WindowBlock(c.width, c.heads, c.window_size, shift=bool(i % 2)) for i in range(c.depth))
        )
        self.encoder = AsymmetricEncoder(c.width, c.heads, c.depth, c.tiers, c.group_size)
        self.quantizer = self._make_quantizer()
        self.to_codes = nn.Linear(c.width, self.quantizer.dim)
        self.history_projection = nn.Linear(self.quantizer.dim, 2 * c.width)
        self.decoder = AsymmetricDecoder(
            c.width, c.heads, c.decoder_depth, c.window_size, self.quantizer.dim, c.tiers
        )
        self.upsampler = CausalWaveletConvDecoder(3, c.width, c.spatial_downsample)
        self.router = TemporalTierRouter(c.width, c.tiers, c.router_rate_penalty)
        self.scorer = TierScorer(c.width, self.quantizer.dim, c.tiers[-1])

    def _make_quantizer(self) -> Quantizer:
        c = self.config
        if c.quantizer == "fsq":
            return FSQ(c.fsq_levels)
        if c.quantizer == "bsq":
            return BSQ(c.quantizer_dim)
        return VQ(c.quantizer_dim, c.vq_codebook_size)

    def new_cache(self) -> StreamingKVCache:
        return StreamingKVCache(self.config.max_window_blocks)

    @staticmethod
    def _validate_video(x: Tensor) -> None:
        if x.ndim != 5 or x.size(1) != 3 or min(x.shape) <= 0 or not x.is_floating_point():
            raise ValueError("expected nonempty floating point RGB video in BCTHW layout")

    def _budgets(self, count: int, active_tokens: Budget) -> tuple[int | None, ...]:
        if active_tokens is None:
            if self.training:
                tiers = self.config.tiers
                return tuple(tiers[i] for i in torch.randint(len(tiers), (count,), device="cpu").tolist())
            return (None,) * count
        if isinstance(active_tokens, int):
            return (self.config.require_tier(active_tokens),) * count
        if len(active_tokens) != count:
            raise ValueError("provide one tier per block")
        return tuple(self.config.require_tier(tier) for tier in active_tokens)

    def _route(
        self,
        features: Tensor,
        energy: Tensor | None,
        tier: int | None,
        state: RouterState | None,
    ) -> _Route:
        if energy is None and state is None and tier is not None:
            return _Route(tier, None, None)
        summary = features.detach().mean(dim=(2, 3, 4), dtype=torch.float32).to(features.dtype)
        if energy is None:
            assert tier is not None
            return _Route(tier, None, summary)
        previous = None if state is None else state.previous
        distortions = self.router(summary, previous, energy.detach())
        chosen = self.router.choose(distortions) if tier is None else tier
        return _Route(chosen, distortions[:, self.config.tiers.index(chosen)], summary)

    def _quantize(self, segments: tuple[Tensor, ...]) -> Quantized:
        parts = tuple(self.quantizer(self.to_codes(segment)) for segment in segments)
        values = torch.cat(tuple(part.values for part in parts), dim=1)
        codes = torch.cat(tuple(part.codes for part in parts), dim=1)
        loss = values.new_zeros(())
        if self.training:
            loss = sum(part.loss * part.codes.size(1) for part in parts) / codes.size(1)
        return Quantized(values, codes, loss)

    def _remember(self, cache: StreamingKVCache | None, values: Tensor) -> None:
        if cache is None:
            return
        key, value = split_kv(self.history_projection(values), self.config.heads)
        cache.append((key, value) if self.training else (key.detach(), value.detach()))

    def _encode(
        self,
        x: Tensor,
        tier: int | None,
        cache: StreamingKVCache | None,
        state: RouterState | None,
        score_all: bool = False,
    ) -> EncodedBlock:
        _, _, frames, h, w = x.shape
        if frames < BLOCK_FRAMES:
            x = F.pad(x, (0, 0, 0, 0, BLOCK_FRAMES - frames, 0))
        features, energy = self.stem(x, measure_energy=tier is None or self.training)
        route = self._route(features, energy, tier, state)
        visual = self.visual_encoder(features.squeeze(2).permute(0, 2, 3, 1))
        history = None if cache is None else cache.read()
        segments = self.encoder(visual, route.tier, history)
        tokens = self._quantize(segments)
        scores = None
        if self.training or score_all:
            scored = self.config.tiers if score_all else (route.tier,)
            scores = self.scorer(torch.cat(segments, dim=1), tokens.values, scored)

        self._remember(cache, tokens.values)
        if state is not None:
            state.previous = route.summary
        return EncodedBlock(
            tokens.values, tokens.codes, (h, w), frames, tokens.loss, route.distortion, scores
        )

    def encode_block(
        self,
        x: Tensor,
        active_tokens: int | None = None,
        kv_cache: StreamingKVCache | None = None,
        *,
        router_state: RouterState | None = None,
    ) -> EncodedBlock:
        """Encode at most four frames and commit only the retained quantized prefix."""
        self._validate_video(x)
        if x.size(2) > BLOCK_FRAMES:
            raise ValueError("encode_block accepts at most 4 frames")
        (tier,) = self._budgets(1, active_tokens)
        return self._encode(x, tier, kv_cache, router_state)

    def _encode_clip(
        self, x: Tensor, active_tokens: Budget, score_all: bool = False
    ) -> tuple[EncodedBlock, ...]:
        self._validate_video(x)
        blocks = x.split(BLOCK_FRAMES, dim=2)
        budgets = self._budgets(len(blocks), active_tokens)
        state = RouterState() if self.training or None in budgets else None
        cache = self.new_cache()
        return tuple(
            self._encode(block, tier, cache, state, score_all)
            for block, tier in zip(blocks, budgets, strict=True)
        )

    def encode(self, x: Tensor, active_tokens: Budget = None) -> tuple[EncodedBlock, ...]:
        """Encode a clip using the same history and budget logic as block streaming."""
        return self._encode_clip(x, active_tokens)

    def _decode(self, values: Tensor, size: tuple[int, int], frames: int) -> Tensor:
        grid = self.decoder(values, grid_size(*size, self.config.spatial_downsample))
        pixels = self.upsampler(grid.permute(0, 3, 1, 2).unsqueeze(2), size)
        return pixels[:, :, -frames:]

    def decode_block(self, block: EncodedBlock) -> Tensor:
        values = block.values if self.training else self._decode_values(block.codes)
        return self._decode(values, block.output_size, block.frames)

    def _decode_values(self, codes: Tensor) -> Tensor:
        return self.quantizer.dequantize(codes).to(self.decoder.query.dtype)

    def decode_codes(self, codes: Tensor, output_size: tuple[int, int], frames: int = BLOCK_FRAMES) -> Tensor:
        """Decode stored codes or a valid prefix independently of the encoder and its cache."""
        if codes.ndim != 2 or codes.size(0) < 1 or codes.dtype != torch.long:
            raise ValueError("expected int64 codes with shape (batch, tokens)")
        self.config.require_tier(codes.size(1))
        if len(output_size) != 2 or min(output_size) < 1 or not 1 <= frames <= BLOCK_FRAMES:
            raise ValueError("output size and frame count must describe a nonempty block")
        codes = codes.to(self.decoder.query.device)
        if bool(((codes < 0) | (codes >= self.quantizer.codebook_size)).any()):
            raise ValueError("code index outside codebook")
        return self._decode(self._decode_values(codes), output_size, frames)

    def decode(self, blocks: Sequence[EncodedBlock]) -> Tensor:
        return torch.cat(tuple(self.decode_block(block) for block in blocks), dim=2)

    def forward(self, x: Tensor, active_tokens: Budget = None) -> FastHDOutput:
        blocks = self.encode(x, active_tokens)
        return FastHDOutput(self.decode(blocks), blocks)

    @torch.inference_mode()
    def stream(
        self,
        blocks: Iterable[Tensor],
        active_tokens: int | None = None,
    ) -> Iterator[tuple[EncodedBlock, Tensor]]:
        """Consume one block at a time, retaining only bounded latent history and a router descriptor."""
        if self.training:
            raise ValueError("call eval() before streaming")
        cache = self.new_cache()
        state = RouterState() if active_tokens is None else None
        for frames in blocks:
            block = self.encode_block(frames, active_tokens, cache, router_state=state)
            yield block, self.decode_block(block)

    @torch.inference_mode()
    def score_tiers(self, x: Tensor) -> Tensor:
        """Predict a distortion table with a max-tier look-ahead pass over one video."""
        if self.training or x.size(0) != 1:
            raise ValueError("offline scoring expects one video in eval mode")
        blocks = self._encode_clip(x, self.config.tiers[-1], score_all=True)
        return torch.cat(
            tuple(block.tier_distortions for block in blocks if block.tier_distortions is not None)
        )

    @torch.inference_mode()
    def encode_offline(self, x: Tensor, total_tokens: int) -> tuple[EncodedBlock, ...]:
        plan = allocate_tiers(self.score_tiers(x), self.config.tiers, total_tokens)
        return self.encode(x, plan)
