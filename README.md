# SF-AdapTok

SF-AdapTok v5.2 是本项目维护的视频分词器。它按四帧 Chunk 编解码原生 1920×1080 视频，使用官方 ViT-B Foundation 表示和两级 F8 细节，支持均匀整数 Token 前缀以及按瓦片分配的自适应预算。

| 原生 1080p 档位 | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 每四帧 Chunk 的 Token 数 | 2160 | 4320 | 8640 | 17280 | 34560 | 69120 | 103680 |

安装核心依赖后，可为编码端和解码端分别维护流式状态。输入使用 `B×3×T×H×W` 浮点 RGB，范围为 `[0, 1]`。每个 Chunk 接受一至四帧。

```python
import torch
from sf_adaptok import SFAdapTok, SFAdapTokConfig, StreamState

config = SFAdapTokConfig.from_yaml("configs/sf_adaptok_1080p.yaml")
model = SFAdapTok(config, load_pretrained=False)
model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True), strict=True)
model = model.cuda().eval()
sender, receiver = StreamState(), StreamState()
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    for chunk in video.cuda().split(4, dim=2):
        encoded = model.encode_block(chunk, tier=3, cache=sender)
        decoded = model.decode_block(encoded.packet, cache=receiver)
        sender, receiver = encoded.cache, decoded.cache
        rgb = decoded.reconstruction
```

从仓库根目录安装。评估和测速使用指定的已训练 checkpoint。

```bash
python -m pip install -e '.[train,eval]'
python -m scripts.train --output .build/sf-adaptok/train-replay
python -m scripts.evaluate --checkpoint "$SF_PT" --output .build/sf-adaptok/validation
python -m scripts.benchmark --checkpoint "$SF_PT" --output .build/sf-adaptok/runtime.json
```

真实 v5.2 权重在 174 帧 Validation 上的满档结果为 28.1832 dB Global PSNR、0.935777 MS-SSIM 和 0.142667 LPIPS-Alex，重构前后精确一致。Test 像素读取为 0。七档离散等价性、H100 配对测速和 Base-Anchor 的实测差异见重构报告。 [重构验收](results/sf_adaptok/refactoring_report.md)

SF-AdapTok 的前缀契约建立在整数 Token 上。13-bit Payload 由字典大小推得。实际码流字节与静态率失真由官方 DCVC-UF LD 和 HT-S 单独报告。Original AdapTok 提供等 Token 质量与独立编解码性能对照。动态网络收益需要独立的传输实验。

[架构与接口](docs/architecture.md) · [安装与复现](docs/reproduction.md) · [第三方声明](NOTICE.md)
