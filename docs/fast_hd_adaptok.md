# Fast-HD AdapTok

## Pyr-AdapTok v2

`arch: v2_pyr_adaptok` 启用空间对齐残差金字塔。模型以 `BCTHW` 格式接收 `[0, 1]` 的浮点 RGB 四帧块，在右侧和底部补到 64 的倍数，再裁回输入尺寸。1080p 的 `F16 / F32 / F64 / F128` 网格为 `68×120 / 34×60 / 17×30 / 9×15`，其中 `17×30` 的底边在下一次下采样前复制一行，回采样后裁去该行。Haar 小波变换、空间与通道重排以及因果深度卷积保留局部结构。每个时间网格单元对应一个四帧块，时间戳取末帧。

| Profile | 每四帧的累计 token 档位 | 细化路径 |
| --- | --- | --- |
| `fast_f32` | 135 / 645 / 2,685 / 4,725 / 8,805 | F128、F64、F32，满档包含四轮 F32 残差 |
| `hd_f16` | 135 / 645 / 2,685 / 10,845 | F128、F64、F32、F16 |

每轮对目标特征减去当前解码特征后的残差做量化，并使用独立的细化模块。默认 BSQ 为 14 位，码 ID 为 `int32`，可切换到校准后的 `fsq`。BSQ 在投影后以增益和 `tanh` 校准连续向量，再做 L2 归一化，使标量增益能影响训练。启用 `interleave` 时，各轮 F32 先按四个 `2×2` 子网格序列化。档位以外的 F32 前缀可用 `prefix_tokens` 编码并同步解码。F32 及以上档位还使用码驱动的局部位置基底和像素重排预测细节。位置基底是跨视频共享的模型参数，可插值到其他尺寸。

```python
import torch
from fast_hd import PyrAdapTok, PyramidConfig, TemporalStateCache

config = PyramidConfig.from_yaml("configs/fast_hd_adaptok_v2.yaml")
model = PyrAdapTok(config).to("cuda", torch.bfloat16).eval()
encoder, decoder = TemporalStateCache(), TemporalStateCache()

with torch.inference_mode():
    for frames, tier in incoming_blocks_with_tiers:
        block = model.encode_block(frames, tier=tier, cache=encoder)
        decoded = model.decode_codes(block.codes, block.packet.output_size, block.packet.frames, cache=decoder)
        encoder, decoder = block.cache, decoded.cache
        reconstructed = decoded.reconstruction
```

编码器和解码器分别保留接收档位对应的 `F32` 重建，以及各自因果卷积的一格左缓冲。1080p BF16 的单个 `F32` 特征约 1.04 MB。给定同一入站状态，早退编码的整数码等于满档码的前缀，后续块以实际保留的特征为条件。`stream()` 执行逐块处理并支持档位序列。`model(video, tier=[4, 0, 2, 1])` 收集整片输出。

`energy_thresholds` 每个非满档配置一个 L2 阈值，`tier=None` 时在编码下一轮前检查当前残差能量。批内所有样本都低于阈值时停止。空阈值列表使默认档位为满档。`allocate(distortions, output_size, total_tokens)` 对给定失真表做离线离散分配，再按返回的档位序列编码。

### 训练和核验命令

每步监督最粗两档的 RGB、逐块独立采样的中间档和满档。1080p 的两个 RGB 预览分别对齐 `34×60` 和 `272×480` 的降采样目标。原生分辨率重建损失含 Charbonnier 和 Haar 子带，满档额外使用 RGB MSE，并在第 100 步后逐渐加入原生分辨率的 AlexNet LPIPS。BSQ 在预热期线性混合连续向量和硬码，配置中的 `quant_anneal_steps` 控制长度。日志按轮记录码利用率、硬位占用、软位边际、量化前标准差和困惑度。

```bash
.venv-native/bin/python scripts/verify_v2_anti_collapse_200steps.py
.venv-native/bin/python scripts/train_fast_hd_adaptok_v2.py --v1
.venv-native/bin/python scripts/train_fast_hd_adaptok_v2.py
.venv-native/bin/python scripts/evaluate_fast_hd_adaptok_v2.py fast \
  --v1-checkpoint .build/fast-hd-v2/v1-replay/fast-hd-short-fit.pt
.venv-adaptok-official/bin/python scripts/evaluate_fast_hd_adaptok_v2.py official
.venv-native/bin/python scripts/evaluate_fast_hd_adaptok_v2.py render
.venv-adaptok-official/bin/python scripts/benchmark_fast_hd_1080p.py \
  --baseline-only --output .build/fast-hd-v2/official-bf16.json
.venv-native/bin/python scripts/benchmark_fast_hd_1080p.py \
  --config configs/fast_hd_adaptok_v2.yaml \
  --checkpoint .build/fast-hd-v2/short-fit/pyr-adaptok.pt \
  --baseline .build/fast-hd-v2/official-bf16.json \
  --output .build/fast-hd-v2/benchmark-1080p.md \
  --metrics-json .build/fast-hd-v2/benchmark-1080p.json
```

### 200 步硬量化门槛

在 H100 PCIe 上以 BF16 AMP 对 `car-roundabout` 的 16 帧原生 1080p 片段过拟合 200 步，随机种子 42。下表为硬码解码后的全片 RGB PSNR。

| Tier | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Token / 四帧 | 135 | 645 | 2,685 | 4,725 | 8,805 |
| RGB PSNR (dB) | 16.20 | 17.16 | 25.84 | 26.88 | 28.03 |

满档比最短档高 11.82 dB。逐档、逐块检查各细化轮次，最少使用 522 种码。满档四轮 F32 的各块最少码数为 522、589、628、570。所有档位、块和位的硬占用范围为 `[0.430, 0.568]`，软位边际范围为 `[0.435, 0.561]`。独立的 768 步训练从随机初始化开始。

两种 profile 均通过原生 1080p 输入形状、H100 FP32 前缀码零差异和保留特征一致性检查。`fast_f32` 的混合档流式等价、未来块扰动和 128 帧显存门槛均通过。188 项 pytest 在各自固定环境中通过。13 个定向变异覆盖时序卷积、截断状态、早退执行、熵和位去相关。`ruff check .`、`mypy` 和 `git diff --check` 通过。Crapper 的 v2 最高分为 8.1，Dryer 在 0.8 阈值未发现候选重复。

### 768 步独立验证

v2 从随机初始化开始，用与 v1 相同的八段 Train-fit、随机种子 42、交替的八帧和四帧样本、364 步原生分辨率和 AdamW 学习率日程完成 768 步。两种验证片段均采用冻结的 16 帧原生 1080p 源。PSNR 用全片 RGB MSE 计算，LPIPS 为 16 帧原生分辨率 AlexNet v0.1 均值。表中 v1 使用原始归档权重。`--v1` 复跑逐步匹配历史档位和尺寸，六项 PSNR 与归档相差均小于 0.12 dB，各块仍只使用一种码。表中码数取四个块的最小值，v2 统计每块整个已发送前缀的唯一整数 ID，逐轮和逐块数据保存在 `.build/fast-hd-v2/reconstruction/reconstruction-metrics.json`。

| 模型 | Token / 四帧 | car-roundabout PSNR | LPIPS | 最少码数 | dog PSNR | LPIPS | 最少码数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast-HD v1 | 64 | 11.90 | 0.9253 | 1 | 11.89 | 0.9136 | 1 |
| Fast-HD v1 | 256 | 11.82 | 0.8836 | 1 | 11.81 | 0.8860 | 1 |
| Fast-HD v1 | 1,024 | 11.86 | 0.8671 | 1 | 11.85 | 0.8699 | 1 |
| Pyr-AdapTok | 135 | 15.05 | 0.8109 | 111 | 19.77 | 0.7701 | 118 |
| Pyr-AdapTok | 645 | 15.78 | 0.8012 | 467 | 20.27 | 0.7329 | 455 |
| Pyr-AdapTok | 2,685 | 17.60 | 0.6267 | 1,879 | 22.20 | 0.5621 | 2,013 |
| Pyr-AdapTok | 4,725 | 18.31 | 0.6043 | 3,254 | 22.93 | 0.5411 | 3,574 |
| Pyr-AdapTok | 8,805 | 19.19 | 0.5634 | 5,852 | 23.77 | 0.5044 | 6,304 |
| 官方预训练 | 69,120 | 24.16 | 0.1614 | 7,508 | 28.43 | 0.2195 | 7,033 |

两段视频的 v2 PSNR 均随档位严格递增。细化轮次在两个片段分别每块至少使用 1,425 和 1,605 种码。与官方预训练满档相比，v2 仍有 4.97 和 4.66 dB 的差距，原像素裁剪中也可见纹理缺失和局部块纹。两段的 `*-comparison-1080p.png` 以及 `*-comparison-pixel-crops.png` 在同一结果目录内，展示第 8 帧。

### H100 PCIe 1080p BF16 基准

Pyr-AdapTok 用 768 步权重和 PyTorch 2.9.1+cu130，取五轮中位数。官方使用冻结权重和 PyTorch 2.5.1+cu121 的 BF16 AMP 历史实测。v1 数据为历史随机初始化测速。显存为 CUDA 已分配字节，含模型与一块常驻输入。Pyr-AdapTok 权重与卷积使用 BF16，RGB 回采样使用 FP32。

| 模型 | Token / 四帧 | 16 帧编码 FPS | 解码 FPS | GB | 128 帧编码 FPS | 解码 FPS | GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast-HD v1 | 1,024 | 626.4 | 726.3 | 0.278 | 637.1 | 725.9 | 0.278 |
| Pyr-AdapTok | 135 | 1,321.6 | 1,177.0 | 0.510 | 1,330.7 | 1,214.9 | 0.510 |
| Pyr-AdapTok | 645 | 1,272.0 | 1,120.4 | 0.511 | 1,279.3 | 1,187.8 | 0.511 |
| Pyr-AdapTok | 2,685 | 1,174.3 | 950.4 | 0.535 | 1,209.9 | 1,007.2 | 0.535 |
| Pyr-AdapTok | 4,725 | 1,095.2 | 917.8 | 0.535 | 1,147.9 | 979.5 | 0.535 |
| Pyr-AdapTok | 8,805 | 965.2 | 777.3 | 0.535 | 1,042.0 | 817.0 | 0.535 |
| 官方预训练 | 69,120 | 13.57 | 13.01 | 3.038 | 13.57 | 13.00 | 3.038 |

v2 各固定档位在 16 帧与 128 帧的峰值字节相同。按整流串行墙钟，16 帧满档为 430.1 FPS，128 帧为 457.9 FPS。Inductor 另对首末档做 16 帧验证，分别为 1,495.0 / 1,255.6 FPS、0.353 GB 和 1,053.6 / 923.3 FPS、0.404 GB，编译与预热时间另计。编译后五档前缀码及保留特征一致，混合档流式重建与整片重建差值为 0。原始计时保存在 `.build/fast-hd-v2/benchmark-1080p.json` 和 `.build/fast-hd-v2/benchmark-compiled.json`。

## Fast-HD v1

Fast-HD AdapTok 接收 `[B, 3, T, H, W]` 的 RGB 浮点张量，以四帧为一个因果块。空间补齐在右侧和底部完成。默认下采样率 32 将 1920×1080 补到 1920×1088，每块产生 34×60 个视觉位置。下采样率 16 对应 68×120。每个 1D 查询读取当前块的全局视觉网格。视觉自注意力使用带 2D RoPE 的常规与移位窗口。

编码器每组 64 个查询，默认档位为 64、128、256、512、1024。给定同一历史，短档和长档共享相同的前缀计算。编码之后，只有本块实际保留的量化值进入下一块的 K/V 投影。解码器根据保留的整数码恢复量化值，在同一个全局网格重复使用常规和移位两个细化层。五个档位分别执行 2、3、4、5、6 次细化。这样最短档也能训练两层的全部权重。

### 流式与整片接口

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

### 训练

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

### 基准复现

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

### 改动前的官方基线

在基线提交 `a1c1997` 上用 H100 PCIe、PyTorch 2.5.1+cu121 和官方冻结权重实测。每行取三轮中位数。两种精度均完成 1080p 测量。

| 分辨率 | 帧数 | 精度 | 编码 ms/4 帧 | 编码 FPS | 解码 ms/4 帧 | 解码 FPS | 峰值 GB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 256×256 | 16 | FP32 | 35.555 | 112.50 | 36.436 | 109.78 | 1.766 |
| 256×256 | 16 | BF16 AMP | 8.637 | 463.13 | 9.022 | 443.36 | 1.766 |
| 1920×1080 | 16 | FP32 | 1223.309 | 3.27 | 1232.837 | 3.24 | 3.051 |
| 1920×1080 | 16 | BF16 AMP | 294.705 | 13.57 | 307.556 | 13.01 | 3.038 |
| 1920×1080 | 128 | FP32 | 1238.318 | 3.23 | 1246.297 | 3.21 | 3.051 |
| 1920×1080 | 128 | BF16 AMP | 294.827 | 13.57 | 307.622 | 13.00 | 3.038 |

### 1080p 实测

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

### 验证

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
