# SF-AdapTok v5.2 架构

`SFAdapTokConfig` 定义四帧 Chunk、128×128 瓦片和训练用的量化退火。1080×1920 补边至 1152×1920，形成 9×15 个瓦片。短 Chunk 复制末帧补齐，解码后恢复输入的空间尺寸和真实帧数。

| 模块 | 职责 |
| --- | --- |
| `foundation` | 官方 ViT-B 权重、冻结策略、LoRA、归一化 VQ 和 Stage-A Token |
| `detail` | 全帧上下文、F8 mean/diff 的逐级量化和多尺度接缝融合 |
| `layers`、`attention` | Haar、通道与空间变换、局部移窗注意力 |
| `temporal` | Base-Anchor 对齐、时序先验与运动融合 |
| `quantization` | GainShapePolarBSQ、STE、码本利用率和量化诊断 |
| `allocation`、`tokens` | 瓦片评分、预算分配、前缀交织、包元数据、AR 分隔符 |
| `losses`、`adversarial` | 多预算重建与感知损失、PatchGAN 和 scorer 校准 |

Stage-A 先提供每瓦片最多 256 个 Foundation Token。Stage-B1 随后提供 256 个 F8 mean Token，Stage-B2 再提供 256 个 F8 diff Token。一个 slice 包含 16 个 Token。均匀序列先跨瓦片交织同一级 slice，最小完整前缀为每瓦片一个 slice。中间的任意合法整数前缀可通过 `prefix_tokens` 编码。只有超过相应阶段边界时才运行细节分支。

自适应预算以全帧 Token 总数指定。各瓦片保留自身的前缀，包中携带 `window_slices`，再按瓦片顺序储存整数码。`pack_ar_tokens` 和 `unpack_ar_tokens` 用分隔符表示瓦片边界，自适应路径的分配由当前预算独立决定。

`encode_block` 和 `encode_adaptive` 产生 `EncodedBlock`，包含可交给解码端的 `TokenPacket` 与本地 `StreamState`。`decode_block` 返回 RGB 和下一状态。`forward_stream` 提供带独立收发状态的迭代接口。`truncate_encoded` 保留均匀包的长度前缀。

Base-Anchor 由每瓦片最先出现的基础 Token 和上个 Chunk 的参考计算。相同预算序列下，独立解码端对直接低档与满档事后截断得到逐元素相同的结果。H100 上满档解码与变档解码的 Base-Anchor 存在由数值路径产生的差异，见配对测试。 [验收记录](../results/sf_adaptok/refactoring_report.md)
