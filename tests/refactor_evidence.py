"""Capture and compare the strict checkpoint, streaming, and training contracts."""

import argparse
import random
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch
from torch import Tensor, nn

from common.artifacts import environment, write_json
from common.inputs import inputs
from common.integrity import sha256_file, tensor_digest
from common.metrics import MetricSuite, psnr
from sf_adaptok import SFAdapTok, SFAdapTokConfig, StreamState
from sf_adaptok.adversarial import LeCamEMA, PatchVideoDiscriminator
from sf_adaptok.losses import SFProgressiveLoss, calibrate_sf_scorer_step, sf_train_step
from sf_adaptok.quantization import GainShapePolarBSQ
from tests.test_sf_adaptok import _tiny_sf_config

NATIVE = (1080, 1920)
TIERS = (2160, 4320, 8640, 17280, 34560, 69120, 103680)
ADAPTIVE = (4320, 8640, 17280, 34560, 51840, 69120, 86400, 103680)


class Trace:
    def __init__(self) -> None:
        self.discrete: dict[str, Tensor] = {}
        self.values: dict[str, str] = {}

    def ints(self, name: str, tensor: Tensor) -> None:
        self.discrete[name] = tensor.detach().cpu().contiguous().clone()

    def floats(self, name: str, *tensors: Tensor) -> None:
        self.values[name] = tensor_digest(list(tensors))


def _description(model: nn.Module) -> dict:
    state = model.state_dict()
    aliases: dict[int, list[str]] = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(parameter), []).append(name)
    return {
        "state": {k: [list(v.shape), str(v.dtype)] for k, v in state.items()},
        "buffers": {k: [list(v.shape), str(v.dtype), k in state] for k, v in model.named_buffers()},
        "shared_parameters": [group for group in aliases.values() if len(group) > 1],
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "trainable_names": [k for k, p in model.named_parameters() if p.requires_grad],
    }


@torch.inference_mode()
def _integrity(args: argparse.Namespace, trace: Trace) -> tuple[SFAdapTok, dict]:
    from dataclasses import fields

    config = SFAdapTokConfig.from_yaml(args.config)
    assert config.token_counts(NATIVE) == TIERS
    torch.manual_seed(17)
    attrs = {f.name: getattr(config, f.name) for f in fields(config)}
    attrs["pretrained_checkpoint"] = str(args.foundation)
    official = SFAdapTok(SFAdapTokConfig(**attrs), load_pretrained=True)
    frozen = _description(official)
    trace.floats("official.foundation", *official.foundation.state_dict().values())
    del official
    model = SFAdapTok(config, load_pretrained=False)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    model.foundation.configure_trainable_foundation()
    assert _description(model) == frozen
    if args.stage1 is not None:
        model.load_state_dict(torch.load(args.stage1, map_location="cpu", weights_only=True), strict=True)
        model.load_state_dict(state, strict=True)
    first = model.foundation.encoder_blocks[0].qkv
    x = torch.rand(2, 3, config.vit_dim)
    first.train()
    trace.floats("trained.lora.separate", first(x))
    first.eval()
    assert first.lora_a is not None and first.lora_b is not None and bool(first.lora_b.abs().any())
    expected = torch.nn.functional.linear(x, first.weight + (first.lora_b @ first.lora_a) * first.scale, first.bias)
    merged = first(x)
    assert torch.equal(merged, expected) and torch.equal(first(x), merged)
    trace.floats("trained.lora.merged", merged)
    first.train()
    assert first._merged_cache is None
    return model.cuda().eval(), frozen


def _synthetic(size: tuple[int, int], frames: int, seed: int) -> Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.rand((1, 3, frames, *size), device="cuda", generator=generator)


def _video(reader, clip) -> Tensor:
    frames = (reader.read("validation", clip.video, i) for i in range(clip.start, clip.start + clip.length))
    return torch.stack(tuple(frames)).permute(1, 0, 2, 3)[None].cuda().float().div_(255.0)


def _prefixes(model: SFAdapTok, trace: Trace, clip: Tensor) -> dict:
    c = model.config
    sender = model.encode_block(clip[:, :, :4], tier=0).cache
    source = clip[:, :, 4:8]
    full = model.encode_block(source, cache=sender, diagnostics=True)
    budgets = (*TIERS, TIERS[0] + 1, TIERS[4] - 1, TIERS[4] + 1,
               TIERS[5] - 1, TIERS[5] + 1, TIERS[-1] - 1)
    paths: dict[int, list[str]] = {}
    stats: dict[int, list[dict]] = {}
    called: list[str] = []
    tx_rx_delta: dict[int, float] = {}

    def hook(stage: str):
        def record(_module, _args, quantized):
            called.append(stage)
            trace.floats(f"prefix.{budget}.{stage}.values", quantized.values)
        return record

    handles = [quantizer.register_forward_hook(hook(stage)) for stage, quantizer in (
        ("B1", model.stage_b.stage_mean.quantizer), ("B2", model.stage_b.stage_diff.quantizer),
    )]
    try:
        for budget in budgets:
            called.clear()
            early = model.encode_block(source, cache=sender, prefix_tokens=budget, diagnostics=True)
            expected = ["B1", "B2"] if budget > TIERS[5] else ["B1"] if budget > TIERS[4] else []
            assert called == expected, (budget, called)
            paths[budget] = called.copy()
            dropped = model.truncate_encoded(full, prefix_tokens=budget)
            assert torch.equal(early.codes, full.codes[:, :budget])
            assert torch.equal(dropped.codes, early.codes)
            trace.ints(f"prefix.{budget}.codes", early.codes)
            early_rgb = model.decode_block(early.packet, cache=sender)
            late_rgb = model.decode_block(dropped.packet, cache=sender)
            assert torch.equal(early_rgb.reconstruction, late_rgb.reconstruction)
            assert torch.equal(early_rgb.cache.base_ref, late_rgb.cache.base_ref)
            assert torch.equal(early.cache.base_ref, full.cache.base_ref)
            tx_rx_delta[budget] = _max_delta(full.cache.base_ref, early_rgb.cache.base_ref)
            trace.floats(f"prefix.{budget}.rgb_and_reference", early_rgb.reconstruction, early_rgb.cache.base_ref, early.cache.base_ref)
            trace.floats(f"prefix.{budget}.foundation_values", model.foundation.bottleneck.dequantize(early.codes[:, :c.slice_tokens]))
            stats[budget] = [asdict(row) for row in early.diagnostics]
    finally:
        for handle in handles:
            handle.remove()
    return {"budgets": list(budgets), "stages_called": paths, "diagnostics_sha256": _object_digest(stats),
            "max_sender_receiver_anchor_delta": tx_rx_delta}


def _object_digest(data: dict) -> str:
    import hashlib
    import json

    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _adaptive(model: SFAdapTok, trace: Trace, source: Tensor) -> None:
    for budget in ADAPTIVE:
        encoded = model.encode_adaptive(source, total_tokens=budget)
        assert encoded.codes.shape == (1, budget)
        slices = encoded.packet.window_slices
        assert slices is not None and int(slices.sum()) * model.config.slice_tokens == budget
        ar = model.pack_ar_tokens(encoded)
        assert int((ar == model.codebook_size).sum()) == model.config.num_windows(NATIVE)
        restored = model.unpack_ar_tokens(ar, NATIVE)
        assert torch.equal(restored.codes, encoded.codes)
        assert torch.equal(restored.window_slices, slices)
        decoded = model.decode_block(encoded.packet)
        replayed = model.decode_block(restored)
        assert torch.equal(decoded.reconstruction, replayed.reconstruction)
        assert torch.equal(decoded.cache.base_ref, replayed.cache.base_ref)
        trace.ints(f"adaptive.{budget}.codes", encoded.codes)
        trace.ints(f"adaptive.{budget}.slices", slices)
        trace.ints(f"adaptive.{budget}.ar", ar)
        trace.floats(f"adaptive.{budget}.gains", encoded.marginal_gains)
        trace.floats(f"adaptive.{budget}.rgb_and_reference", decoded.reconstruction, decoded.cache.base_ref, encoded.cache.base_ref)


def _max_delta(a: Tensor, b: Tensor) -> float:
    return float((a.float() - b.float()).abs().max())


def _drift(model: SFAdapTok, trace: Trace, label: str, chunks) -> dict:
    tx_full, tx_direct, rx_full, rx_cut, rx_direct = (StreamState() for _ in range(5))
    valid = 0
    deltas: dict[str, float] = {"full_vs_truncated_receiver": 0.0, "full_sender_vs_receiver": 0.0}
    torch.cuda.reset_peak_memory_stats()
    for i, source in enumerate(chunks):
        tier = i % (model.config.max_tier + 1)
        full = model.encode_block(source, cache=tx_full)
        sub = model.truncate_encoded(full, tier=tier)
        direct = model.encode_block(source, tier=tier, cache=tx_direct)
        full_output = model.decode_block(full.packet, cache=rx_full)
        cut = model.decode_block(sub.packet, cache=rx_cut)
        replay = model.decode_block(direct.packet, cache=rx_direct)
        assert torch.equal(sub.codes, direct.codes)
        assert torch.equal(cut.reconstruction, replay.reconstruction)
        assert torch.equal(full.cache.base_ref, direct.cache.base_ref)
        assert torch.equal(cut.cache.base_ref, replay.cache.base_ref)
        assert cut.reconstruction.shape == source.shape
        gaps = {
            "full_vs_truncated_receiver": _max_delta(full_output.cache.base_ref, cut.cache.base_ref),
            "full_sender_vs_receiver": _max_delta(full.cache.base_ref, full_output.cache.base_ref),
        }
        deltas = {name: max(deltas[name], value) for name, value in gaps.items()}
        trace.ints(f"{label}.{i}.full", full.codes)
        trace.ints(f"{label}.{i}.cut", sub.codes)
        trace.floats(f"{label}.{i}.rgb_and_reference",
                     full_output.reconstruction, cut.reconstruction, full.cache.base_ref,
                     full_output.cache.base_ref, cut.cache.base_ref)
        tx_full, tx_direct = full.cache, direct.cache
        rx_full, rx_cut, rx_direct = full_output.cache, cut.cache, replay.cache
        valid += source.size(2)
    return {"frames": valid, "max_direct_vs_posthoc_rgb_diff": 0.0, "max_direct_vs_posthoc_anchor_diff": 0.0,
            "max_other_anchor_diffs": deltas, "peak_bytes": torch.cuda.max_memory_allocated()}


def _quality(model: SFAdapTok, clips: list[Tensor], trace: Trace) -> dict:
    metrics = MetricSuite("cuda", ("psnr", "ms-ssim", "lpips"))
    if metrics.errors:
        raise RuntimeError(metrics.errors)
    rows = []
    budget = 69120
    for clip in clips:
        sender, receiver = StreamState(), StreamState()
        for source in clip.split(4, dim=2):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                encoded = model.encode_adaptive(source, budget, sender)
                decoded = model.decode_block(encoded.packet, receiver)
            sender, receiver = encoded.cache, decoded.cache
            trace.ints(f"adaptive_validation.{len(rows)}.codes", encoded.codes)
            trace.ints(f"adaptive_validation.{len(rows)}.allocation", encoded.packet.window_slices)
            trace.floats(f"adaptive_validation.{len(rows)}.rgb", decoded.reconstruction)
            for x, y in zip(source.unbind(2), decoded.reconstruction.unbind(2), strict=True):
                rows.append(metrics(x, y.float().clamp(0, 1)))
    assert len(rows) == 174
    return {
        "frames": len(rows), "tokens_per_chunk": budget, "global_psnr": psnr(mean(r["mse"] for r in rows)),
        "mean_frame_psnr": mean(r["psnr"] for r in rows), "ms_ssim": mean(r["ms-ssim"] for r in rows),
        "lpips": mean(r["lpips"] for r in rows),
    }


class _NoUpdateAdamW(torch.optim.AdamW):
    def step(self, closure=None):
        pass


def _training(trace: Trace) -> dict:
    torch.manual_seed(29)
    model = SFAdapTok(_tiny_sf_config(), load_pretrained=False)
    model.foundation.configure_trainable_foundation()
    discriminator = PatchVideoDiscriminator(base_ch=16, multiscale=True)
    clip = torch.rand(1, 3, 8, 128, 192)
    losses = sf_train_step(
        model, SFProgressiveLoss(lpips_weight=0.0),
        _NoUpdateAdamW(p for p in model.parameters() if p.requires_grad),
        clip, step=2, rng=random.Random(5), discriminator=discriminator,
        d_optimizer=_NoUpdateAdamW(discriminator.parameters()), lecam=LeCamEMA(),
        gan_weight=0.05, diagnostics=True, bf16=False,
    )

    def gradients(label: str, module: nn.Module) -> list[str]:
        named = {k: p.grad for k, p in module.named_parameters() if p.grad is not None}
        assert named and all(bool(grad.isfinite().all()) for grad in named.values())
        trace.floats(label, *named.values())
        return list(named)

    g = gradients("training.generator", model)
    d = gradients("training.discriminator", discriminator)
    model.eval().requires_grad_(False)
    model.scorer.train().requires_grad_(True)
    scorer = calibrate_sf_scorer_step(model, _NoUpdateAdamW(model.scorer.parameters()), clip, bf16=False)
    s = gradients("training.scorer", model.scorer)

    quantizer = GainShapePolarBSQ(16, dir_bits=11, gain_levels=4)
    x = torch.randn(2, 12, 16, requires_grad=True)
    q = quantizer(x, alpha=1.0)
    q.values.square().mean().backward()
    assert x.grad is not None and bool(x.grad.isfinite().all()) and bool(x.grad.abs().any())
    trace.ints("training.ste_codes", q.codes)
    trace.floats("training.ste_gradient", x.grad)
    return {"losses": asdict(losses), "scorer_loss": scorer, "optimizer_updates": 0,
            "generator_gradients": len(g), "discriminator_gradients": len(d), "scorer_gradients": len(s)}


def _compare(output: Path, reference: Path, result: dict, trace: Trace) -> dict:
    import json

    previous = json.loads(reference.with_suffix(".json").read_text())
    tokens_before = torch.load(reference.with_suffix(".pt"), map_location="cpu", weights_only=True)
    assert tokens_before.keys() == trace.discrete.keys()
    for name, after in trace.discrete.items():
        assert torch.equal(tokens_before[name], after), name
    old = previous["tensor_digests"]
    assert old.keys() == trace.values.keys()
    for name, after in trace.values.items():
        assert old[name] == after, name
    current = json.loads(output.with_suffix(".json").read_text())
    for key in ("model", "uniform_prefixes", "training", "adaptive_174", "checkpoint_sha256", "foundation_sha256"):
        assert current[key] == previous[key], key
    for key in current["stream_drift"]:
        assert current["stream_drift"][key]["max_other_anchor_diffs"] == (
            previous["stream_drift"][key]["max_other_anchor_diffs"]
        )
    return {"integer_tensors_equal": len(trace.discrete), "tensor_digests_equal": len(trace.values),
            "compared_checkpoint_sha256": result["checkpoint_sha256"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "checkpoint", "foundation", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--stage1", type=Path)
    parser.add_argument("--compare-to", type=Path, help="stem of a previous capture")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    trace = Trace()
    training = _training(trace)
    print("Training gradients captured with zero optimizer updates.", flush=True)
    model, description = _integrity(args, trace)
    print("Both trained checkpoints and the official Foundation loaded.", flush=True)
    reader, plans = inputs()
    with torch.inference_mode():
        clips = [_video(reader, clip) for clip in plans["validation"]]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            source = clips[1][:, :, :16]
            uniform = _prefixes(model, trace, source)
            _adaptive(model, trace, source[:, :, :4])
            drift = {"native_16": _drift(model, trace, "native_16", source.split(4, dim=2))}
            print("Uniform prefixes, adaptive budgets and 16-frame stream captured.", flush=True)
            block = _synthetic(NATIVE, 4, seed=42)
            drift["native_128"] = _drift(
                model, trace, "native_128", (block.roll(i, dims=-1) for i in range(32)),
            )
            drift["spatial_and_temporal_tail"] = _drift(
                model, trace, "tail", _synthetic((713, 1191), 7, seed=43).split(4, dim=2),
            )
            for clip, spec in zip(clips, plans["validation"], strict=True):
                drift[spec.video] = _drift(model, trace, spec.video, clip.split(4, dim=2))
        print("128-frame stream, spatial and temporal tails, and all 174 Validation frames captured.", flush=True)
        quality = _quality(model, clips, trace)
    assert reader.counts == {"train": 0, "validation": 174, "test": 0}
    result = {
        "environment": environment(), "checkpoint_sha256": sha256_file(args.checkpoint),
        "foundation_sha256": sha256_file(args.foundation), "model": description,
        "uniform_prefixes": uniform, "adaptive_budgets": list(ADAPTIVE), "stream_drift": drift,
        "adaptive_174": quality, "pixel_reads": reader.counts, "training": training, "tensor_digests": trace.values,
        "discrete_digests": {k: tensor_digest([v]) for k, v in trace.discrete.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(trace.discrete, args.output.with_suffix(".pt"))
    write_json(args.output.with_suffix(".json"), result)
    if args.compare_to:
        write_json(args.output.with_name(args.output.name + "-comparison.json"),
                   _compare(args.output, args.compare_to, result, trace))


if __name__ == "__main__":
    main()
