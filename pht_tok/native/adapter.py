"""Load and run the pinned official DCVC-UF CUDA networks (FP16 or DREC INT16)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from pht_tok.config import CHECKPOINT_FILENAMES
from pht_tok.integrity import sha256_file, tensor_digest
from pht_tok.native.units import Unit, pad_indices
from pht_tok.native.wire import BaseFrame, FrameInfo
from third_party.DCVC.src.models.image_model import DMCI
from third_party.DCVC.src.models.video_model_ht import DMC as HT
from third_party.DCVC.src.models.video_model_ld import DMC as LD
from third_party.DCVC.src.utils.common import ModelStructure, get_state_dict
from third_party.DCVC.src.utils.transforms import rgb2ycbcr, ycbcr2rgb

if TYPE_CHECKING:
    from pht_tok.drec.spec import DrecSpec


def _center_rgb(rgb: Tensor) -> Tensor:
    return rgb2ycbcr(rgb).half() - 0.5


def centered_yuv(video: Tensor, maximum: int, device: torch.device) -> Tensor:
    if video.ndim != 4 or video.shape[1] != 3 or not 1 <= len(video) <= maximum:
        raise ValueError(f"expected 1–{maximum} native RGB frames with shape T,3,H,W")
    if not video.is_floating_point() and video.dtype != torch.uint8:
        raise ValueError("RGB input must be floating point in [0, 1] or unsigned eight-bit")
    rgb = video.to(device=device, dtype=torch.float32)
    if video.dtype == torch.uint8:
        rgb = rgb / 255
    return _center_rgb(rgb)


def pack_centered(frames: Tensor, coded: int) -> Tensor:
    tail = frames[-1:].expand(coded - len(frames), -1, -1, -1)
    planes = torch.cat((frames, tail)).reshape(1, 3 * coded, *frames.shape[-2:])
    return planes.contiguous(memory_format=torch.channels_last)


def frame_input(rgb: Tensor, unit: Unit) -> Tensor:
    frames = rgb[list(pad_indices(unit))]
    planes = _center_rgb(frames).reshape(1, 3 * unit.coded, *frames.shape[-2:])
    return planes.contiguous(memory_format=torch.channels_last)


def restore_native_rgb(yuv: list[Tensor], unit: Unit, height: int, width: int) -> Tensor:
    decoded = torch.cat(yuv[: unit.valid])[..., :height, :width]
    return ycbcr2rgb(decoded + 0.5).float()


def load_weights(net: Any, path: Path, skip_threshold: float) -> Any:
    net.eval().requires_grad_(False)
    sd = get_state_dict(path)
    for extra_key in ("pht_prefix_bias", "pht_prefix_scale"):
        if extra_key in sd and not hasattr(net, extra_key):
            net.register_parameter(
                extra_key, torch.nn.Parameter(torch.empty_like(sd[extra_key]), requires_grad=False)
            )
    net.load_state_dict(sd, strict=True)
    net.update(skip_threshold)
    return net.half().cuda().to(memory_format=torch.channels_last)


def install_intra_reference(video: Any, frame: Tensor, *, apply_feature_adaptor: bool) -> None:
    video.clear_dpb()
    video.add_ref_feature_from_frame(frame, apply_feature_adaptor=apply_feature_adaptor)


def encode_intra(model: Any, frame: Tensor, qp: int, index: int) -> tuple[BaseFrame, Tensor]:
    height, width = frame.shape[-2:]
    right, bottom = model.get_padding_size(height, width, 16)
    encoded = model.compress(frame, qp, bottom, right)
    info = FrameInfo(index, height, width, qp, True, encoded["ec_parallel"], False)
    return BaseFrame(info, encoded["bit_stream"]), encoded["x_hat"]


def decode_intra(model: Any, base: BaseFrame) -> Tensor:
    if model.proxy is None:
        from inference_extensions_cuda import DMCIProxy

        model.proxy = DMCIProxy()
        model.proxy.set_param(model.add_cdf_to_state_dict(model.state_dict()), model.gaussian_encoder.skip_thres)
    info = base.info
    sps = {"height": info.height, "width": info.width}
    return model.decompress(base.payload, sps, info.qp, info.parallel)["x_hat"]


class NativeNetworks:
    """The same model instances used by the official encode-then-decode loop (FP16 or DREC)."""

    def __init__(
        self,
        weights: Path,
        variant: str,
        skip_threshold: float,
        *,
        video_filename: str | None = None,
        precision: str = "fp16",
        weight_hashes: tuple[str, str] | None = None,
        drec_spec: DrecSpec | None = None,
    ) -> None:
        if precision not in ("fp16", "drec"):
            raise ValueError("precision must be fp16 or drec")
        self.precision = precision
        image_path = weights / CHECKPOINT_FILENAMES["image"]
        video_path = weights / (CHECKPOINT_FILENAMES[variant] if video_filename is None else video_filename)
        self.intra = load_weights(DMCI(), image_path, skip_threshold)
        video = LD() if variant == "ld" else HT(ModelStructure(variant))
        self.video = load_weights(video, video_path, skip_threshold)
        if precision == "drec":
            from pht_tok.drec.packer import install_drec_proxies
            from pht_tok.drec.spec import load_drec_spec

            hashes = (sha256_file(image_path), sha256_file(video_path)) if weight_hashes is None else weight_hashes
            spec = load_drec_spec() if drec_spec is None else drec_spec
            install_drec_proxies(self, hashes[0], hashes[1], variant, skip_threshold, spec)

    def encode(self, rgb: Tensor, unit: Unit, qp: int) -> BaseFrame:
        return self._encode(frame_input(rgb, unit), unit, qp)

    def encode_centered(self, frames: Tensor, unit: Unit, qp: int) -> BaseFrame:
        if len(frames) != unit.valid:
            raise ValueError("frames must match the native coding unit")
        return self._encode(pack_centered(frames, unit.coded), unit, qp)

    def _encode(self, source: Tensor, unit: Unit, qp: int) -> BaseFrame:
        if unit.intra:
            packet, frame = encode_intra(self.intra, source, qp, unit.start)
            install_intra_reference(self.video, frame, apply_feature_adaptor=True)
            return packet
        height, width = source.shape[-2:]
        right, bottom = DMCI.get_padding_size(height, width, 16)
        encoded = self.video.compress(source, qp, unit.reset, bottom, right)
        info = FrameInfo(unit.start, height, width, qp, False, encoded["ec_parallel"], unit.reset)
        return BaseFrame(info, encoded["bit_stream"])

    def decode(self, base: BaseFrame) -> list[Tensor]:
        info = base.info
        sps = {"height": info.height, "width": info.width}
        if not info.intra:
            result = self.video.decompress(base.payload, sps, info.qp, info.parallel, info.reset)["x_hat"]
            return result if isinstance(result, list) else [result]
        x = decode_intra(self.intra, base)
        install_intra_reference(self.video, x, apply_feature_adaptor=False)
        return [x]

    def reference_hash(self, unit: Unit) -> str:
        return tensor_digest(self.video.proxy.audit_reference(unit.intra or unit.reset))

    def reference_digest(self, reset_or_intra: bool) -> str:
        proxy = self.video.proxy
        if proxy is None or not hasattr(proxy, "audit_reference"):
            return ""
        return f"{int(reset_or_intra)}:{tensor_digest(proxy.audit_reference(reset_or_intra))}"
