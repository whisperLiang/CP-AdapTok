"""Capture same-host PHT2 fixtures and pair runtime measurements across Git revisions."""

import argparse
import importlib
import json
from hashlib import sha256
from pathlib import Path

import torch

from common.data import require_unsealed_path
from experiments.pht_tok.evaluate import push_prefixes

try:
    from experiments.pht_tok.replay import Case, Endpoints, exact_tuple
    from experiments.pht_tok.replay import uvg_source as current_uvg_source
except ModuleNotFoundError as error:
    if error.name != "experiments.pht_tok.replay":
        raise
    # Run the same probe with the archived worktree on PYTHONPATH.
    from experiments.pht_tok.study import uvg_source as archived_uvg_source

    from experiments.pht_tok.evaluate import Case, Endpoints, exact_tuple

    uvg_source = archived_uvg_source
else:
    uvg_source = current_uvg_source

from pht_tok.bitstream import Mode
from pht_tok.streaming import network_sizes, select_prefix
from third_party.DCVC.src.utils.common import set_torch_env

# Historical reproduction configurations, independent of production API defaults.
SPECS = (
    ("a3", "hts", Mode.MASK_FINE, 4),
    ("a3", "hts", Mode.MASK_16, 8),
    ("a3", "ld", Mode.LD_MASK, 5),
    ("a3", "ld", Mode.LD_MASK_16, 10),
    ("a4", "hts", Mode.MASK_FINE, 4),
    ("a4", "ld", Mode.LD_MASK, 5),
)
QPS = (16, 32, 48, 63)


def tensor_hash(value):
    array = value.detach().contiguous().cpu().numpy()
    return {"shape": list(array.shape), "dtype": str(array.dtype),
            "sha256": sha256(memoryview(array).cast("B")).hexdigest()}


def fixtures(args, source_reader):
    source = source_reader(require_unsealed_path(args.uvg), 17)
    inputs = {key: tensor_hash(getattr(source, key)) for key in ("rgb", "yuv")}
    entries = {}
    for profile, backend, mode, reference in SPECS:
        endpoint = Endpoints(args.checkpoints / profile, Case(backend, mode, reference))
        units = endpoint.case.units(17 if backend == "hts" else 3)
        case = f"{profile}_{backend}_L{mode.layers}_r{reference}"
        recorded = []

        native_analyze = endpoint.tx.adapter.analyze
        integers = {}

        def capture(frames, qp):
            result = native_analyze(frames, qp)
            for key in ("hyper", "packed", "keep", "residuals"):
                integers[key] = tensor_hash(getattr(result, key))
            return result

        endpoint.tx.adapter.analyze = capture
        for qp in QPS:
            endpoint.reset()
            for unit in units:
                integers.clear()
                packet = endpoint.encode_progressive(source, unit, qp)
                session, output = push_prefixes(endpoint, packet, unit, None)
                encoder_reference = endpoint.tx.adapter.reference.tensors
                decoder_reference = endpoint.rx.adapter.reference.tensors
                exact_tuple(encoder_reference, decoder_reference, "golden fixture reference")
                boundaries = packet.prefix_boundaries
                filename = f"{case}_qp{qp}_start{unit.start}.pht"
                (args.output / filename).write_bytes(packet.data)
                wire_sizes = network_sizes(boundaries)
                recorded.append({
                    "qp": qp, "start": unit.start, "frames": unit.valid, "file": filename,
                    "wire_sha256": sha256(packet.data).hexdigest(), "boundaries": list(boundaries),
                    "prefix_sha256": [sha256(packet.data[:end]).hexdigest() for end in boundaries],
                    "bytes": packet.ledger, "wire_sizes": wire_sizes,
                    "budget_stages": [
                        select_prefix(boundaries, bps, 0.08, 0, 0.01, 0.015)
                        for bps in (0, 250_000, 750_000, 1_500_000, 3_000_000, 10_000_000)
                    ],
                    "sender_integers": dict(integers),
                    "receiver_integers": None if unit.intra else tensor_hash(session.residuals()),
                    "reconstruction": [[tensor_hash(frame) for frame in stage] for stage in output],
                    "reference": [tensor_hash(tensor) for tensor in decoder_reference],
                })
        print(case, len(recorded), flush=True)
        entries[case] = recorded
        del endpoint, output, session
    return {"input": inputs, "fixtures": entries, "test_pixel_reads": 0, "optimizer_updates": 0}


def runtime(args, source_reader):
    try:
        from experiments.pht_tok.profile import runtime_rows, summarize_runtime
    except ModuleNotFoundError as error:
        if error.name != "experiments.pht_tok.profile":
            raise
        from experiments.pht_tok.evaluate import runtime_rows, summarize_runtime

    source = source_reader(require_unsealed_path(args.uvg), 129)
    result = {}
    for profile, backend, mode, reference in SPECS:
        endpoint = Endpoints(args.checkpoints / profile, Case(backend, mode, reference))
        units = endpoint.case.units(len(source.rgb))
        stats = summarize_runtime(runtime_rows(endpoint, source, units, 32, False, args.repetitions))
        case = f"{profile}_{backend}_L{mode.layers}_r{reference}"
        result[case] = stats
        print(case, round(stats["serial_fps"], 2), flush=True)
        # Release the session's back-reference before measuring the next model's peak memory.
        endpoint.reset()
        del endpoint
    return result


def training(args):
    import lpips

    from third_party.DCVC.src.models.image_model import DMCI
    from third_party.DCVC.src.models.video_model_ht import DMC as HT
    from third_party.DCVC.src.models.video_model_ld import DMC as LD
    from third_party.DCVC.src.utils.common import ModelStructure, get_state_dict, get_training_lambdas

    training_module = ("ordered_train" if (Path.cwd() / "experiments/pht_tok/ordered_train.py").is_file()
                       else "train")
    train = importlib.import_module(f"experiments.pht_tok.{training_module}")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    intra = DMCI().to(device).eval().requires_grad_(False)
    intra.load_state_dict(get_state_dict(args.checkpoints / "official/cvpr2026_image.pth.tar"))
    perceptual = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    sequences = train.load_strict_train_sequences(25)
    inputs = {"sequence_ids": [record["content_id"] for record in sequences],
              "sequence_frame_counts": [len(record["files"]) for record in sequences]}
    result = {}

    def deny_optimizer_step(*_):
        raise AssertionError("optimizer updates are forbidden during refactor acceptance")

    from torch.optim.optimizer import register_optimizer_step_pre_hook

    with register_optimizer_step_pre_hook(deny_optimizer_step):
        for label in ("a3", "a4"):
            for backend, ref, delay in (("ld", 10, 1), ("hts", 8, 8)):
                torch.manual_seed(2026)
                model = LD() if backend == "ld" else HT(ModelStructure.HTS)
                train.attach_prefix_mod(model, backend)
                weight = args.checkpoints / label / f"cvpr2026_video_{backend}.pth.tar"
                model.load_state_dict(get_state_dict(weight), strict=True)
                model.prefix_mod_helper = train.SmoothPrefixMod(model.pht_prefix_bias.detach(),
                                                               model.pht_prefix_scale.detach())
                model = model.to(device).float().train()
                train.enforce_neutral_full_prefix_mod(model)
                _, params = train.configure_trainable_params(model, label, 3.5e-5)
                qp = torch.tensor([32], device=device)
                source = torch.rand((1, delay + 1, 3, 128, 128), device=device) - 0.5
                with torch.no_grad():
                    anchor = intra.forward_one_frame(source[:, 0], qp, recon_only=True)
                model.clear_dpb()
                model.add_ref_feature_from_frame(anchor, apply_feature_adaptor=False)
                flags = {"eta0": 0.055, "eta_min_ratio": 0.22, "eta_pow": 1.1}
                omega, weights, mids, _, alphas, etas = train.build_prefix_weights_and_schedule(
                    16, ref, tau=1.0, w_ref=0.2, w_full=0.5 if label == "a4" else 0.6,
                    **(flags if label == "a4" else {}),
                )
                lambdas = torch.tensor(get_training_lambdas([1.0, 768.0], 64), device=device)[qp]
                option = {"lpips_net": perceptual, "etas": etas} if label == "a4" else {}
                loss, details = train.forward_ordered_unit(
                    model, backend, source[:, 1:].reshape(1, 3 * delay, 128, 128),
                    qp, lambdas, 16, ref, list(mids[::5][:3]), omega.to(device),
                    weights, alphas, 1, rgb_weight=1.0, **option,
                )
                gradients = torch.autograd.grad(loss, params, allow_unused=True)
                result[f"{label}_{backend}"] = {"loss_terms": details, "inputs": tensor_hash(source),
                                                "reference": tensor_hash(model.ref_feature),
                                                "gradients": [None if g is None else tensor_hash(g) for g in gradients]}
                del model, gradients, loss
    return {"train_metadata": inputs, "forward_backward": result, "optimizer_updates": 0, "test_pixel_reads": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=("fixtures", "runtime", "training"))
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--uvg", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.check != "training" and args.uvg is None:
        parser.error("--uvg is required for fixtures and runtime")
    args.output.mkdir(parents=True, exist_ok=True)
    set_torch_env()
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.check == "training":
            result = training(args)
        else:
            with torch.inference_mode():
                result = {"fixtures": fixtures, "runtime": runtime}[args.check](args, uvg_source)
    (args.output / f"{args.check}.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
