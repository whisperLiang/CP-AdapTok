# Fast-HD AdapTok

Fast-HD AdapTok 接收 `[B, 3, T, H, W]` 的 RGB 浮点张量，以四帧为一个因果块。空间补齐在右侧和底部完成。默认下采样率 32 将 1920×1080 补到 1920×1088，每块产生 34×60 个视觉位置。下采样率 16 对应 68×120。每个 1D 查询读取当前块的全局视觉网格。视觉自注意力使用带 2D RoPE 的常规与移位窗口。

编码器每组 64 个查询，默认档位为 64、128、256、512、1024。给定同一历史，短档和长档共享相同的前缀计算。编码之后，只有本块实际保留的量化值进入下一块的 K/V 投影。解码器根据保留的整数码恢复量化值，在同一个全局网格重复使用常规和移位两个细化层。五个档位分别执行 2、3、4、5、6 次细化。这样最短档也能训练两层的全部权重。

## 流式与整片接口

```python
import torch
from fast_hd import FastHDAdapTok, FastHDConfig, RouterState

config = FastHDConfig.from_yaml("configs/fast_hd_adaptok.yaml")
model = FastHDAdapTok(config).to("cuda", torch.bfloat16).eval()
cache, router = model.new_cache(), RouterState()

with torch.inference_mode():
    for frames in incoming_rgb_blocks:
        block = model.encode_block(frames, active_tokens=256, kv_cache=cache, router_state=router)
        reconstructed = model.decode_codes(block.codes, block.output_size, block.frames)
```

`active_tokens=None` 在推理时启用在线路由。MLP 在 Transformer 前用相邻两块的池化 CNN 特征差和当前块的 Haar 高频能量预测失真，从候选档位中选择失真加码率惩罚最小的一档。批处理共享一个档位，取样本所选档位的最大值。每条流各自持有 K/V 缓存和路由状态。缓存默认保留最近四块的量化 1D K/V，路由只保留一个池化描述向量。在逐块消费结果时，推理显存与视频长度无关。

`model.stream(incoming_rgb_blocks)` 为一次流自动创建这些状态。`model(video, active_tokens=...)` 提供整片训练和推理，返回重建张量及各块的码。整片接口保留整片输出。末块不足四帧时向左补齐，解码自动裁回原始帧数。可以对单块的 `block.codes[:, :tier]` 独立解码。后续编码所用的历史与发送端已经提交的档位绑定。

`model.encode_offline(video, total_tokens=budget)` 对单视频做一次满档 Scorer 预测，再用离散动态规划最小化预算上限内的预测失真总和。得到档位序列后，编码器以实际档位重编码，确保历史与最终保留的量化前缀一致。分配最优性针对首遍得到的固定预测分数表。

## 训练

训练模式下省略 `active_tokens` 会逐块采样档位。短档使用 Haar LL 重建与时间差损失。长档加入全分辨率 L1、Haar 高频和 LPIPS。两个分配器从当前档实际重建的失真获得监督。`MatryoshkaSpectralLoss` 默认启用 LPIPS，依赖项目的 `eval` 扩展。它把 LPIPS 输入的长边限制为 256，并接受可选的 `patchgan_loss` 回调。

```python
from fast_hd import MatryoshkaSpectralLoss

model = FastHDAdapTok(config).cuda().train()
criterion = MatryoshkaSpectralLoss().cuda()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

optimizer.zero_grad(set_to_none=True)
with torch.autocast("cuda", dtype=torch.bfloat16):
    output = model(video)
    loss = criterion(output, video)
loss.backward()
optimizer.step()
codes = torch.cat(tuple(block.codes.flatten() for block in output.blocks))
print(model.quantizer.utilization(codes))
```

量化器可配置为 `fsq`、`bsq` 或 `vq`。FSQ 与 BSQ 使用混合进制整数码和 STE，利用率统计按需调用。

## 基准复现

基准用 GPU 常驻合成输入，Fast-HD 仅保留一块输入。两种模型均先预热，再用同步 CUDA 计时。官方模型使用冻结的 16 帧、128×128 权重，空间步长 128、分块批量 4。官方时延均摊到四帧。表中峰值为 CUDA 已分配显存，包含模型和输入。速度比按整段的同步编解码耗时计算。

```bash
mkdir -p .build/fast-hd
.venv-adaptok-official/bin/python scripts/benchmark_fast_hd_1080p.py \
  --baseline-only --output .build/fast-hd/official-bf16.json
.venv-native/bin/python scripts/benchmark_fast_hd_1080p.py \
  --baseline .build/fast-hd/official-bf16.json \
  --output .build/fast-hd/benchmark-1080p.md
```

`--compile` 用 Inductor 编译稳定形状的视觉与解码模块，预热时间不计入表格。`--checkpoint` 接受 Fast-HD 的 PyTorch `state_dict`。本轮 Fast-HD 测速使用随机初始化权重。端到端的不变量测试覆盖前缀、因果性和训练梯度。真实视频上的前缀率失真需要训练后的权重和独立验证。

## 改动前的官方基线

在基线提交 `a1c1997` 上用 H100 PCIe、PyTorch 2.5.1+cu121 和官方冻结权重实测。每行取三轮中位数。两种精度均完成 1080p 测量。

| 分辨率 | 帧数 | 精度 | 编码 ms/4 帧 | 编码 FPS | 解码 ms/4 帧 | 解码 FPS | 峰值 GB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 256×256 | 16 | FP32 | 35.555 | 112.50 | 36.436 | 109.78 | 1.766 |
| 256×256 | 16 | BF16 AMP | 8.637 | 463.13 | 9.022 | 443.36 | 1.766 |
| 1920×1080 | 16 | FP32 | 1223.309 | 3.27 | 1232.837 | 3.24 | 3.051 |
| 1920×1080 | 16 | BF16 AMP | 294.705 | 13.57 | 307.556 | 13.01 | 3.038 |
| 1920×1080 | 128 | FP32 | 1238.318 | 3.23 | 1246.297 | 3.21 | 3.051 |
| 1920×1080 | 128 | BF16 AMP | 294.827 | 13.57 | 307.622 | 13.00 | 3.038 |

## 1080p 实测

H100 PCIe、PyTorch 2.9.1+cu130、BF16、下采样率 32。每行取五轮中位数。官方对照使用上表 BF16 AMP 数据，官方串行耗时为 605.401 和 605.553 ms/4 帧。

| 帧数 | Token/块 | 编码 ms/4 帧 | 编码 FPS | 解码 ms/4 帧 | 解码 FPS | 峰值 GB | 较满档提速 | 较官方提速 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 64 | 2.613 | 1531.1 | 3.034 | 1318.4 | 0.276 | 2.11× | 107.14× |
| 16 | 128 | 3.375 | 1185.1 | 3.636 | 1100.2 | 0.277 | 1.70× | 86.29× |
| 16 | 256 | 4.402 | 908.7 | 4.269 | 937.0 | 0.277 | 1.37× | 69.76× |
| 16 | 512 | 5.412 | 739.1 | 4.899 | 816.6 | 0.277 | 1.16× | 58.78× |
| 16 | 1024 | 6.386 | 626.4 | 5.507 | 726.3 | 0.278 | 1.00× | 50.88× |
| 128 | 64 | 2.494 | 1604.0 | 3.018 | 1325.5 | 0.277 | 2.13× | 109.64× |
| 128 | 128 | 3.300 | 1212.1 | 3.656 | 1094.2 | 0.277 | 1.69× | 86.94× |
| 128 | 256 | 4.339 | 921.8 | 4.270 | 936.8 | 0.277 | 1.37× | 70.33× |
| 128 | 512 | 5.285 | 756.8 | 4.887 | 818.5 | 0.277 | 1.16× | 59.53× |
| 128 | 1024 | 6.279 | 637.1 | 5.510 | 725.9 | 0.278 | 1.00× | 51.36× |

可选 Inductor 路径在 16 帧的 64 和 1024 token 档也通过实测，解码分别为 1.911 和 2.997 ms/4 帧。本机通过工作区内的 `libcuda.so` 链接和 `LIBRARY_PATH` 向 Triton 提供 CUDA 驱动链接路径。

## 验证

主环境通过 160 项测试。四项 UF-LD GPU 测试和一项官方 AdapTok 等价测试在各自固定环境通过，合计 165 项。Fast-HD 新增 34 项，涵盖以下门槛。

| 不变量 | 结果 |
| --- | --- |
| 1080p 自动补边和裁剪 | 下采样率 16、32 均重建为 `(1, 3, 16, 1080, 1920)` |
| 严格前缀与早退出 | CPU 和 H100 的 FP32 五档均通过，离散码完全相同，投影仅处理活跃查询 |
| 时间因果性 | CPU FP32 和 H100 BF16 的过去块重建与量化值差值为 0 |
| 流式等价与显存 | FP32 和 BF16 通过整片对照，128 帧长流的峰值显存在门槛内 |
| 训练梯度 | FSQ 和 BSQ 各两次优化器更新，包含全短档和混合档，真实 LPIPS 的 BF16 反传也通过 |
| 分配与解码计算量 | 在线路由先于 1D 编码，离线分配与穷举最优解一致，档位切换只读取保留码 |

`ruff check .`、`mypy` 及 `git diff --check` 通过。Crapper 检查新模型包的最高 CRAP 为 9.7。Dryer 在 0.8 阈值下未发现重复候选。围绕组掩码、Haar、左侧时序填充和离散预算上限的 14 项定向变异均被检出。
