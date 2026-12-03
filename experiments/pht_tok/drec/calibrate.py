"""Calibrate DREC on audited Train holdouts and seal both PHT-Tok checkpoints."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from common.inputs import inputs, setup
from common.paths import ROOT
from experiments.pht_tok.checkpoints import directory_lock, verify_base_weights
from pht_tok.artifacts import write_json
from pht_tok.config import CHECKPOINT_FILENAMES, official_video_filename
from pht_tok.drec.spec import DrecModelSpec, DrecSpec, save_drec_spec
from pht_tok.drec.tables import (
    INT16_MAX,
    canonical_bit_estimator_cdf,
    canonical_gaussian_cdf,
    scale_lut_u8,
    tensor_bytes_sha256,
    wsilu_lut_q2_13,
)
from pht_tok.integrity import sha256_file
from third_party.DCVC.src.models.image_model import DMCI
from third_party.DCVC.src.models.video_model_ht import DMC as HT
from third_party.DCVC.src.models.video_model_ld import DMC as LD
from third_party.DCVC.src.utils.common import ModelStructure, get_state_dict
from third_party.DCVC.src.utils.transforms import rgb2ycbcr

CALIBRATION_FRAMES = 17
CALIBRATION_QPS = (0, 16, 32, 48, 63)
HEADROOM = 4.0
MIN_BITS = 4
MAX_BITS = 14


def _frac_bits(peak: float, *, headroom: float = HEADROOM) -> int:
    if peak < 1e-6:
        return MAX_BITS
    bits = math.floor(math.log2(INT16_MAX / (headroom * peak)))
    return max(MIN_BITS, min(MAX_BITS, bits))


class RangeRecorder:
    """Attach forward hooks to every submodule in a PyTorch DCVC model."""

    def __init__(self, model: Any, prefixes: tuple[str, ...]):
        self.peaks: dict[str, float] = {}
        self.handles: list[Any] = []
        for name, module in model.named_modules():
            if not name or not any(name == p or name.startswith(p + ".") for p in prefixes):
                continue
            self.handles.append(module.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name: str):
        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            self._record_obj(name, out)

        return _hook

    def _record_obj(self, name: str, obj: Any) -> None:
        if isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                self._record_obj(f"{name}.{idx}", item)
            return
        if hasattr(obj, "detach"):
            val = float(obj.detach().abs().max().item())
            if val > self.peaks.get(name, 0.0):
                self.peaks[name] = val

    def record_tensor(self, name: str, tensor: Any) -> None:
        self._record_obj(name, tensor)

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _load_ckpt_into(model: Any, path: Path) -> dict[str, Any]:
    model.eval().requires_grad_(False)
    sd = get_state_dict(path)
    for extra in ("pht_prefix_bias", "pht_prefix_scale"):
        if extra in sd and not hasattr(model, extra):
            model.register_parameter(extra, torch.nn.Parameter(torch.empty_like(sd[extra]), requires_grad=False))
    model.load_state_dict(sd, strict=True)
    return sd


def _pad_multiple(x: torch.Tensor, mult: int) -> torch.Tensor:
    h, w = x.shape[-2:]
    pb, pr = (-h) % mult, (-w) % mult
    if pb == 0 and pr == 0:
        return x
    return torch.nn.functional.pad(x, (0, pr, 0, pb), mode="replicate")


def _calibrate_intra(
    intra_path: Path, clips: list[np.ndarray], device: str
) -> DrecModelSpec:
    model = DMCI()
    sd = _load_ckpt_into(model, intra_path)
    z_cdf, z_len = canonical_bit_estimator_cdf(
        sd["bit_estimator_z.h"].cpu().numpy(),
        sd["bit_estimator_z.b"].cpu().numpy(),
        sd["bit_estimator_z.a"].cpu().numpy(),
    )
    model = model.to(device=device, dtype=torch.float32)
    prefixes = (
        "hyper_dec",
        "y_prior_fusion",
        "y_spatial_prior_reduction",
        "y_spatial_prior_adaptor_1",
        "y_spatial_prior_adaptor_2",
        "y_spatial_prior_adaptor_3",
        "y_spatial_prior",
        "dec",
    )
    rec = RangeRecorder(model, prefixes)
    with torch.inference_mode():
        for clip in clips:
            for frame_idx in (0, 15):
                rgb = torch.from_numpy(clip[frame_idx : frame_idx + 1]).to(device, dtype=torch.float32) / 255.0
                yuv = _pad_multiple(rgb2ycbcr(rgb) - 0.5, 16)
                for qp in CALIBRATION_QPS:
                    qp_t = torch.tensor([qp], device=device, dtype=torch.int32)
                    q_enc = model.index_select_dim0(model.q_scale_enc, qp_t)
                    q_dec = model.index_select_dim0(model.q_scale_dec, qp_t)
                    qy_enc = model.index_select_dim0(model.q_scale_y_enc, qp_t)
                    qy_dec = model.index_select_dim0(model.q_scale_y_dec, qp_t)
                    y = model.enc(yuv, q_enc)
                    z = model.hyper_enc(_pad_multiple(y, 4))
                    z_hat = torch.round(z).clamp(-64.0, 63.0)
                    rec.record_tensor("z_hat", z_hat)
                    hp = model.hyper_dec(z_hat)
                    params = model.y_prior_fusion(hp)[:, :, : y.shape[2], : y.shape[3]]
                    scales, means = params.chunk(2, 1)
                    rec.record_tensor("prior.scales", scales)
                    rec.record_tensor("prior.means", means)
                    _, y_q, y_hat, _ = model.forward_prior_4x(
                        y, qy_enc, qy_dec, params,
                        model.y_spatial_prior_reduction,
                        model.y_spatial_prior_adaptor_1,
                        model.y_spatial_prior_adaptor_2,
                        model.y_spatial_prior_adaptor_3,
                        model.y_spatial_prior,
                    )
                    rec.record_tensor("y_q", y_q)
                    rec.record_tensor("y_hat_final", y_hat)
                    rec.record_tensor("y_hat_unscaled", y_hat / qy_dec.clamp(min=1e-4))
                    x_hat = model.dec(y_hat, q_dec)
                    rec.record_tensor("x_hat", x_hat)
                    rec.record_tensor("q_scale_dec", q_dec)
                    rec.record_tensor("q_scale_y_dec", qy_dec)
    rec.close()
    act_bits = {k: _frac_bits(v) for k, v in sorted(rec.peaks.items())}
    act_bits["z_hat"] = 8
    act_bits["x_hat_unshuffled"] = 14
    spec = DrecModelSpec(
        kind="intra",
        checkpoint_sha256=sha256_file(intra_path),
        z_cdf_sha256=tensor_bytes_sha256(z_cdf),
        z_lengths_sha256=tensor_bytes_sha256(z_len),
        activation_bits=act_bits,
        observed_max={k: round(v, 6) for k, v in sorted(rec.peaks.items())},
    )
    return spec


def _run_ld_step(model: Any, yuv: torch.Tensor, qp: int, reset: bool, rec: RangeRecorder) -> None:
    qp_t = torch.tensor([qp], device=yuv.device, dtype=torch.int32)
    q_enc = model.index_select_dim0(model.q_encoder, qp_t)
    q_dec = model.index_select_dim0(model.q_decoder, qp_t)
    q_feat = model.index_select_dim0(model.q_feature, qp_t)
    rec.record_tensor("q_decoder", q_dec)
    rec.record_tensor("q_feature", q_feat)
    if model.memory is None:
        model.memory = model.feature_adaptor_i(model.ref_feature)
    else:
        model.memory = model.feature_adaptor_m(model.memory, model.ref_feature)
    rec.record_tensor("memory", model.memory)
    model.ctx = model.feature_extractor(model.memory)
    rec.record_tensor("ctx", model.ctx)
    y = model.encoder(yuv, model.ctx, q_enc)
    z = model.hyper_encoder(_pad_multiple(y, 4))
    z_hat = torch.round(z).clamp(-64.0, 63.0)
    rec.record_tensor("z_hat", z_hat)
    tp = model.temporal_prior_encoder(model.memory)
    rec.record_tensor("temporal_params", tp)
    tp_q = tp * q_feat
    rec.record_tensor("temporal_params_q", tp_q)
    hp = model.hyper_decoder(z_hat)[:, :, : tp.shape[2], : tp.shape[3]]
    common = model.y_prior_fusion.conv(torch.cat((hp, tp_q), dim=1))
    q_step, scales, means = common.chunk(3, 1)
    rec.record_tensor("common.q_dec", q_step)
    rec.record_tensor("common.scales", scales)
    rec.record_tensor("common.means", means)
    q_clamped = torch.clamp(q_step, min=0.5)
    y_norm = y / q_clamped
    m0 = torch.zeros_like(y_norm, dtype=torch.bool)
    m0[:, : y_norm.shape[1] // 2, 0::2, 0::2] = True
    m0[:, : y_norm.shape[1] // 2, 1::2, 1::2] = True
    m0[:, y_norm.shape[1] // 2 :, 0::2, 1::2] = True
    m0[:, y_norm.shape[1] // 2 :, 1::2, 0::2] = True
    m1 = ~m0
    yq0 = torch.round((y_norm - means) * m0).clamp(-128, 127)
    yh0 = (yq0 + means) * m0
    rec.record_tensor("y_hat_part", yh0)
    means1 = model.y_spatial_prior(yh0, common)
    yq1 = torch.round((y_norm - means1) * m1).clamp(-128, 127)
    yh_pre = yh0 + (yq1 + means1) * m1
    rec.record_tensor("y_hat_pre_mul", yh_pre)
    y_hat = yh_pre * q_clamped
    rec.record_tensor("y_hat_final", y_hat)
    feat = model.decoder(y_hat, model.ctx, q_dec)
    rec.record_tensor("feature_p", feat)
    if reset:
        feat_i = model.recon_head(feat, for_reset=True)
        rec.record_tensor("feature_i_reset", feat_i)
        model.ref_feature = feat_i
        model.memory = None
    else:
        model.ref_feature = feat


def _run_hts_step(model: Any, yuv: torch.Tensor, qp: int, reset: bool, rec: RangeRecorder) -> None:
    qp_t = torch.tensor([qp], device=yuv.device, dtype=torch.int32)
    q_enc = model.index_select_dim0(model.q_encoder, qp_t)
    q_dec = model.index_select_dim0(model.q_decoder, qp_t)
    q_feat = model.index_select_dim0(model.q_feature, qp_t)
    rec.record_tensor("q_decoder", q_dec)
    rec.record_tensor("q_feature", q_feat)
    if model.memory is None:
        model.memory = model.feature_adaptor_i(model.ref_feature)
    else:
        model.memory = model.feature_adaptor_m(model.memory, model.ref_feature)
    rec.record_tensor("memory", model.memory)
    model.ctx = model.feature_extractor(model.memory)
    rec.record_tensor("ctx", model.ctx)
    y = model.encoder(yuv, model.ctx, q_enc)
    z = model.hyper_encoder(_pad_multiple(y, 4))
    z_hat = torch.round(z).clamp(-64.0, 63.0)
    rec.record_tensor("z_hat", z_hat)
    t_in = model.memory * q_feat
    rec.record_tensor("temporal_input", t_in)
    tp = model.temporal_prior_encoder(model.memory, q_feat)
    rec.record_tensor("temporal_params", tp)
    hp = model.hyper_decoder(z_hat)[:, :, : tp.shape[2], : tp.shape[3]]
    common = model.y_prior_fusion.conv(torch.cat((hp, tp), dim=1))
    q_step, scales, means0 = common.chunk(3, 1)
    rec.record_tensor("common.q_dec", q_step)
    rec.record_tensor("common.scales", scales)
    rec.record_tensor("common.means", means0)
    q_clamped = torch.clamp(q_step, min=0.5)
    y_norm = y / q_clamped
    reduced = model.y_spatial_prior_reduction(common)
    c4 = y_norm.shape[1] // 4
    base = [
        ((0, 0), (0, 1), (1, 0), (1, 1)),
        ((1, 1), (1, 0), (0, 1), (0, 0)),
        ((1, 0), (1, 1), (0, 0), (0, 1)),
        ((0, 1), (0, 0), (1, 1), (1, 0)),
    ]
    masks = []
    for perm in base:
        m = torch.zeros_like(y_norm, dtype=torch.bool)
        for g, (ry, rx) in enumerate(perm):
            m[:, g * c4 : (g + 1) * c4, ry::2, rx::2] = True
        masks.append(m)
    yq0 = torch.round((y_norm - means0) * masks[0]).clamp(-128, 127)
    yh = (yq0 + means0) * masks[0]
    rec.record_tensor("y_hat_part", yh)
    adaptors = (
        model.y_spatial_prior_adaptor_1,
        model.y_spatial_prior_adaptor_2,
        model.y_spatial_prior_adaptor_3,
    )
    for idx, adaptor in enumerate(adaptors, start=1):
        means_i = model.y_spatial_prior(adaptor(yh, reduced))
        yqi = torch.round((y_norm - means_i) * masks[idx]).clamp(-128, 127)
        yh = yh + (yqi + means_i) * masks[idx]
        rec.record_tensor("y_hat_pre_mul", yh)
    y_hat = yh * q_clamped
    rec.record_tensor("y_hat_final", y_hat)
    feat = model.decoder(y_hat, model.ctx, q_dec)
    rec.record_tensor("feature_p", feat)
    if reset:
        feat_i = model.recon_head(feat, for_reset=True)
        rec.record_tensor("feature_i_reset", feat_i)
        model.ref_feature = feat_i
        model.memory = None
    else:
        model.ref_feature = feat


def _calibrate_video(
    kind: str, video_path: Path, clips: list[np.ndarray], device: str
) -> DrecModelSpec:
    is_ld = kind.endswith("ld")
    model = LD() if is_ld else HT(ModelStructure("hts"))
    sd = _load_ckpt_into(model, video_path)
    z_cdf, z_len = canonical_bit_estimator_cdf(
        sd["bit_estimator_z.h"].cpu().numpy(),
        sd["bit_estimator_z.b"].cpu().numpy(),
        sd["bit_estimator_z.a"].cpu().numpy(),
    )
    model = model.to(device=device, dtype=torch.float32)
    prefixes = (
        "feature_adaptor_i",
        "feature_adaptor_m",
        "feature_extractor",
        "temporal_prior_encoder",
        "hyper_decoder",
        "y_prior_fusion",
        "y_spatial_prior_reduction",
        "y_spatial_prior_adaptor_1",
        "y_spatial_prior_adaptor_2",
        "y_spatial_prior_adaptor_3",
        "y_spatial_prior",
        "decoder",
        "recon_head",
    )
    rec = RangeRecorder(model, prefixes)
    if "pht_prefix_bias" in sd:
        rec.record_tensor("pht_prefix_bias", sd["pht_prefix_bias"])
        rec.record_tensor("pht_prefix_scale", sd["pht_prefix_scale"] * sd["q_decoder"][:, None, :])
    with torch.inference_mode():
        for clip in clips:
            for qp in CALIBRATION_QPS:
                rgb0 = torch.from_numpy(clip[0:1]).to(device, dtype=torch.float32) / 255.0
                yuv0 = _pad_multiple(rgb2ycbcr(rgb0) - 0.5, 16)
                model.clear_dpb()
                model.ref_feature = torch.nn.functional.pixel_unshuffle(yuv0, 8)
                rec.record_tensor("feature_i_input", model.ref_feature)
                if is_ld:
                    for step_idx in range(1, 5):
                        rgbt = torch.from_numpy(clip[step_idx : step_idx + 1]).to(device, dtype=torch.float32) / 255.0
                        yuvt = _pad_multiple(rgb2ycbcr(rgbt) - 0.5, 16)
                        _run_ld_step(model, yuvt, qp, step_idx == 3, rec)
                else:
                    for unit_idx in range(2):
                        s = 1 + unit_idx * 8
                        rgbt = torch.from_numpy(clip[s : s + 8]).to(device, dtype=torch.float32) / 255.0
                        yuvt = _pad_multiple(rgb2ycbcr(rgbt) - 0.5, 16)
                        packed = yuvt.reshape(1, 24, *yuvt.shape[-2:])
                        _run_hts_step(model, packed, qp, unit_idx == 1, rec)
    rec.close()
    act_bits = {k: _frac_bits(v) for k, v in sorted(rec.peaks.items())}
    act_bits["z_hat"] = 8
    act_bits["feature_i_input"] = 14
    spec = DrecModelSpec(
        kind=kind,
        checkpoint_sha256=sha256_file(video_path),
        z_cdf_sha256=tensor_bytes_sha256(z_cdf),
        z_lengths_sha256=tensor_bytes_sha256(z_len),
        activation_bits=act_bits,
        observed_max={k: round(v, 6) for k, v in sorted(rec.peaks.items())},
    )
    return spec


def calibration_inputs() -> tuple[list[np.ndarray], dict]:
    reader, plans = inputs()
    holdouts = plans["calibration"]
    clips = [torch.stack([
        reader.read(clip.split, clip.video, clip.start + index) for index in range(CALIBRATION_FRAMES)
    ]).numpy() for clip in holdouts]
    if reader.counts != {"train": len(holdouts) * CALIBRATION_FRAMES, "validation": 0, "test": 0}:
        raise RuntimeError(f"unexpected DREC calibration reads: {reader.counts}")
    audit = {
        "clips": [{"source": clip.video, "start": clip.start, "frames": CALIBRATION_FRAMES} for clip in holdouts],
        "dataset_sha256": reader.hashes,
        "qps": list(CALIBRATION_QPS),
        "train_pixel_reads": reader.counts["train"],
        "validation_pixel_reads": reader.counts["validation"],
        "test_pixel_reads": reader.counts["test"],
        "optimizer_updates": 0,
    }
    return clips, audit


def checkpoint_record(path: Path) -> dict:
    if not path.is_file():
        raise ValueError(f"{path}: checkpoint file is missing")
    return {"filename": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def calibration_spec(weights: Path, base_weights: Path, device: str) -> DrecSpec:
    clips, audit = calibration_inputs()
    records = [_calibrate_intra(weights / CHECKPOINT_FILENAMES["image"], clips, device)]
    for backend in ("ld", "hts"):
        for kind, path in (
            (f"official_{backend}", base_weights / official_video_filename(backend)),
            (f"pht_tok_{backend}", weights / CHECKPOINT_FILENAMES[backend]),
        ):
            spec = _calibrate_video(kind, path, clips, device)
            records.append(spec)
            print(f"Calibrated {kind} ({spec.checkpoint_sha256[:12]})", flush=True)
    g_cdf, g_len = canonical_gaussian_cdf()
    return DrecSpec(
        version="drec-v1",
        headroom_multiplier=HEADROOM,
        min_frac_bits=MIN_BITS,
        max_frac_bits=MAX_BITS,
        wsilu_lut_sha256=tensor_bytes_sha256(wsilu_lut_q2_13()),
        gaussian_cdf_sha256=tensor_bytes_sha256(g_cdf),
        gaussian_lengths_sha256=tensor_bytes_sha256(g_len),
        scale_lut_sha256={str(bits): tensor_bytes_sha256(scale_lut_u8(bits))
                          for bits in range(MIN_BITS, MAX_BITS + 1)},
        calibration_audit=audit,
        models={record.checkpoint_sha256: record for record in records},
        spec_sha256="",
    )


def seal(weights: Path, base_weights: Path, *, package: Path = ROOT / "pht_tok", device: str = "cuda") -> dict:
    if not weights.is_dir() or not package.is_dir() or package.samefile(weights):
        raise ValueError("provide distinct trained weights and package directories")
    with directory_lock(package), directory_lock(weights):
        records = {role: checkpoint_record(weights / filename) for role, filename in CHECKPOINT_FILENAMES.items()}
        base = verify_base_weights(base_weights, "image", "ld", "hts")
        if records["image"]["sha256"] != base["image"]:
            raise ValueError(f"{weights / CHECKPOINT_FILENAMES['image']}: SHA256 mismatch for official intra weights")
        spec = calibration_spec(weights, base_weights, device)
        expected = {"intra": base["image"]} | {f"pht_tok_{role}": records[role]["sha256"] for role in ("ld", "hts")}
        expected.update({f"official_{role}": base[role] for role in ("ld", "hts")})
        if {item.kind: digest for digest, item in spec.models.items()} != expected:
            raise ValueError("DREC calibration identity differs from the checkpoint files")
        manifest = {"schema_version": 1, "method": "PHT-Tok", "sealed": True, "files": records}
        digest = save_drec_spec(spec, package / "drec_spec_v1.json")
        write_json(weights / "manifest.json", manifest)
        write_json(package / "manifest.json", manifest)
        print(f"Sealed {weights} (DREC spec SHA256 {digest})", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True, help="Trained PHT-Tok bundle")
    parser.add_argument("--base-weights", type=Path, required=True, help="Official DCVC-UF checkpoints")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("DREC calibration requires CUDA")
    setup()
    seal(args.weights, args.base_weights)


if __name__ == "__main__":
    main()
