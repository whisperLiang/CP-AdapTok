"""Instrument the pinned official DCVC-UF CUDA codec and NAL path."""

from pathlib import Path

import torch
from torch import Tensor

from baselines.dcvc_uf.frames import BaseFrame, FrameInfo
from baselines.dcvc_uf.official import SKIP_THRESHOLD, OfficialAssets
from baselines.dcvc_uf.units import Unit, pad_indices
from third_party.DCVC.src.models.image_model import DMCI
from third_party.DCVC.src.models.video_model_ht import DMC as HT
from third_party.DCVC.src.models.video_model_ld import DMC as LD
from third_party.DCVC.src.utils.common import ModelStructure, get_state_dict
from third_party.DCVC.src.utils.transforms import rgb2ycbcr, ycbcr2rgb


def frame_input(rgb: Tensor, unit: Unit) -> Tensor:
    frames = rgb[list(pad_indices(unit))]
    yuv = rgb2ycbcr(frames).reshape(1, 3 * unit.coded, *frames.shape[-2:])
    return (yuv.half() - 0.5).contiguous(memory_format=torch.channels_last)


def restore_native_rgb(yuv: list[Tensor], unit: Unit, height: int, width: int) -> Tensor:
    decoded = torch.cat(yuv[:unit.valid])[..., :height, :width]
    return ycbcr2rgb(decoded + 0.5).float()


def load_weights(net, path: Path, skip_threshold: float):
    net.eval().requires_grad_(False)
    net.load_state_dict(get_state_dict(path), strict=True)
    net.update(skip_threshold)
    return net.half().cuda().to(memory_format=torch.channels_last)


class NativeNetworks:
    """Own the stock DMCI and LD or HT-S reference state for one endpoint."""

    def __init__(self, assets: OfficialAssets, skip_threshold: float = SKIP_THRESHOLD, *, decoding: bool = False):
        self.intra = load_weights(DMCI(), assets.intra, skip_threshold)
        video = LD() if assets.variant == "ld" else HT(ModelStructure(assets.variant))
        self.video = load_weights(video, assets.video, skip_threshold)
        if decoding:
            from inference_extensions_cuda import DMCIProxy

            self.intra.proxy = DMCIProxy()
            self.intra.proxy.set_param(self.intra.add_cdf_to_state_dict(self.intra.state_dict()), skip_threshold)

    def encode(self, rgb: Tensor, unit: Unit, qp: int) -> BaseFrame:
        height, width = rgb.shape[-2:]
        right, bottom = DMCI.get_padding_size(height, width, 16)
        source = frame_input(rgb, unit)
        if unit.intra:
            encoded = self.intra.compress(source, qp, bottom, right)
            self.video.clear_dpb()
            self.video.add_ref_feature_from_frame(encoded["x_hat"])
        else:
            encoded = self.video.compress(source, qp, unit.reset, bottom, right)
        info = FrameInfo(unit.start, height, width, qp, unit.intra, encoded['ec_parallel'], unit.reset)
        return BaseFrame(info, encoded['bit_stream'])

    def decode(self, base: BaseFrame) -> list[Tensor]:
        info = base.info
        sps = {'height': info.height, 'width': info.width}
        if not info.intra:
            result = self.video.decompress(base.payload, sps, info.qp, info.parallel, info.reset)["x_hat"]
            return result if isinstance(result, list) else [result]
        x = self.intra.decompress(base.payload, sps, info.qp, info.parallel)["x_hat"]
        self.video.clear_dpb()
        self.video.add_ref_feature_from_frame(x, apply_feature_adaptor=False)
        return [x]
