# SF-AdapTok

SF-AdapTok v5.2 研究如何用同一个视频分词器在不同 Token 预算下重建原生 1920×1080 视频。模型以四帧为一个 Chunk，使用官方 ViT-B Foundation 表示和两级 F8 细节。

| 原生 1080p 档位 | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 每四帧 Chunk 的 Token 数 | 2160 | 4320 | 8640 | 17280 | 34560 | 69120 | 103680 |

## 使用

从仓库根目录运行 `python -m pip install -e .` 安装核心包。给定已训练权重路径 `checkpoint_path` 和范围为 `[0, 1]` 的 `B×3×T×H×W` 浮点 RGB 视频 `video`，编码端与解码端各自维护流式状态。每个 Chunk 接受一至四帧。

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

训练、评估和测速使用以下入口。将 `SF_PT` 设置为已训练权重路径。训练命令采用 v5.2 记录的三段步数，其余历史参数的证据及当前默认值见复现文档。 [安装与复现](docs/reproduction.md#sf-adaptok)

```bash
python -m pip install -e '.[train,eval]'
python -m scripts.train \
  --config configs/sf_adaptok_1080p.yaml \
  --stage1-steps 1800 --stage2-steps 700 --scorer-steps 120 \
  --output .build/sf-adaptok/train-replay
python -m scripts.evaluate --checkpoint "$SF_PT" --output .build/sf-adaptok/validation
python -m scripts.benchmark --checkpoint "$SF_PT" --output .build/sf-adaptok/runtime.json
```

## 174 帧 Validation 结果

以下结果使用 Base-Anchor 修复后的 v5.2 实现与正式权重。Test 像素读取为 0。 [机器可读验收](results/sf_adaptok/refactoring_verdict.json)

| 模式（每 Chunk 的 Token 数） | Global PSNR (dB) | Mean-frame PSNR (dB) | MS-SSIM | LPIPS-Alex |
| --- | ---: | ---: | ---: | ---: |
| 均匀 103680 | 28.183678 | 28.902558 | 0.935796 | 0.142622 |
| 自适应 69120 | 26.639014 | 27.190237 | 0.897628 | 0.171469 |

## 能力与对照

- 已实现均匀整数 Token 严格前缀与自适应窗口预算分配。已验证同一 H100 BF16 执行配置下跨档及独立收发端的 Base-Anchor 最大绝对差为 `0.0`。 [架构与接口](docs/architecture.md)
- 跨自适应预算的统一严格前缀与真实字节级渐进码流待实现。`Token 数 × 13 bit` 是按字典大小推导的理论 Payload。异构硬件逐位一致性仍待充分验证，动态传输收益仍需独立实验。
- Original AdapTok 提供等 Token 质量和独立编解码性能对照。Native DCVC-UF LD 与 HT-S 提供官方实际码流字节与静态率失真。 [官方对照入口](docs/reproduction.md#官方对照) · [第三方声明](NOTICE.md)
