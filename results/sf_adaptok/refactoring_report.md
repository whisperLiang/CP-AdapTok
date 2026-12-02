# SF-AdapTok v5.2 重构验收

## 分阶段裁决

1. 纯工程重构 `ab3ed7c6bd96a70bfcf61ac00195ceb95a173f2c` 与原始基线 `22b847b47605132f38e35f02b99d39c8eb25bc58` 的配对输出逐元素一致。Gate E 在两版均复现，满档与变档解码端的 Base-Anchor 最大绝对差为 `0.00244140625`，其余门禁通过。 [纯重构 FAIL 裁决](https://github.com/whisperLiang/CP-AdapTok/blob/ab3ed7c6bd96a70bfcf61ac00195ceb95a173f2c/results/sf_adaptok/refactoring_verdict.json)
2. Base-Anchor 修复 `8b87f26d427ac32532a1b759045ab568c0fac572` 统一了基础 Token 投影输入的张量布局。Gate E 通过，13 组均匀前缀及 6 条长流的参考差值归零。修复后质量为独立测量值，174 帧 Validation 质量和 H100 性能均通过配对验收。 [修复后测量](refactoring_verdict.json)
3. 最终综合工程裁决为 **PASS**，Gate A–J 全部通过。

## 基线与资产

- 2026-12-01 从远端冻结提交 `22b847b47605132f38e35f02b99d39c8eb25bc58`。审计开始时本地和远端一致，工作树无待提交修改，非忽略的未跟踪文件为 0。临时快照用于运行冻结代码。
- v5.2 最终 checkpoint 和 Stage 1 checkpoint 均按原参数键、形状和 dtype 严格加载。最终权重 SHA-256 为 `2cebc2f5afbb6a54eb995589a87cc08824ffe760ccf2b7612acb3ce08e0978ce`。模型共有 201,729,505 个参数，按现有 Foundation 冻结规则有 49,264,097 个可训练参数。
- AdapTok 子模块固定于 `a72076cf6474f930a181aa78971de70d65289b49`，DCVC 固定于 `cbdae87a5445114cdc7f48816da63ea80bdeac40`。两个上游工作树均通过干净检查。v5.2 checkpoint、官方权重、数据清单与原始记录的哈希见资产清单。 [保留资产及 SHA-256](asset_manifest.json)
- 原始训练记录包含 10,209 个 Train 帧、1,800 个 Stage 1 步、700 个 Stage 2 步和 120 个 scorer 步。原运行的完整命令行和历史测速 Markdown 对应的原始五轮 JSON 未找到。当前五轮数据来自本次重新执行的配对测量。 [训练记录](training.json) · [新测速](runtime.json)
- 约 9.4 GiB 已忽略的旧实验资产移至工作树外的 `/home/whisperliang/CP-AdapTok-local-22b847b.a9RROSdM`。其中的 `moved-paths.txt` 登记原相对路径。旧跟踪文件可以从冻结提交恢复。
- 配对环境为 Python 3.12.13、PyTorch 2.9.1+cu130、CUDA 13.0、cuDNN 9.13、NVIDIA H100 PCIe，驱动 580.159.03。质量与合同配对使用 FP32 权重与 BF16 autocast。性能使用 BF16 权重和输入。

## 清理统计

| 指标 | 重构前 | 重构后 | 变化 |
| --- | ---: | ---: | ---: |
| Git 跟踪文件 | 323 | 100 | −223 |
| 生产 Python 文件 | 95 | 42 | −53 |
| 生产源码行数 | 16043 | 5635 | −10408 |
| 测试文件 | 36 | 16 | −20 |
| 测试源码行数 | 2964 | 1317 | −1647 |
| 自主研发模型实现族 | 6 | 1 | −5 |
| 模型配置文件 | 9 | 1 | −8 |
| 配置文件总数 | 17 | 6 | −11 |
| 主 scripts 文件数 | 10 | 3 | −7 |
| 独立的旧实验结果文件 | 90 | 0 | −90 |
| 结果文件总数 | 130 | 20 | −110 |
| README、NOTICE 与 docs 文件数 | 8 | 4 | −4 |
| 核心直接依赖 | 6 | 2 | −4 |
| 本机工作树占用（含忽略资产，GiB） | 39.09 | 30.82 | −8.27 |

行数按 Git 跟踪的物理行统计。生产统计覆盖 Python、Shell、C++ 和类型声明。Win v3 与 v3.1 共用一个实现族，模型配置计入分支中原有消融配置。核心依赖根据 project.dependencies 计数。工作树占用排除 .git，计入本地数据、虚拟环境、构建产物和验收原始记录。重构前各目录的跟踪条目和占用见本机证据目录。

## 删除与迁移

| 范围 | 完成的迁移 |
| --- | --- |
| Fast-HD v1、Pyr v2、Win v3/v3.1 | 提取 SF 使用的 Haar、ConvNeXt、窗口注意力、参考对齐、STE、GainShapePolarBSQ、Token 交织及损失，移除旧模型及消融配置 |
| PHT-Tok | 移除模型、CLI、专用熵编码、CUDA 补丁、网络模拟、轨迹和实验目录 |
| HLA-Tok-UF-V2 | 移除模型、历史 checkpoint、rANS、records、增量解码及专属测试 |
| SF-AdapTok | 统一为 sf_adapok 包、一份模型配置和三条入口。保留 Foundation、Stage-B、Base-Anchor、分配、Token 及对抗训练 |
| 对照 | Original AdapTok 保留官方权重、两种 1080p 分块、质量与性能。DCVC-UF LD 和 HT-S 保留官方扩展、I/P 原生 QP、真实字节与静态率失真 |
| 工程 | 核心 wheel 直接依赖 PyTorch、PyYAML。数据读取、评估、训练、官方对照和开发依赖通过 extras 安装 |

公开类型包括 SFAdapTok、SFAdapTokConfig、TokenPacket、StreamState、EncodedBlock、DecodedBlock 和 VideoOutput。权重及 buffer 保持原存储格式。移除仅存在于配置中的历史量化选项以及从未参与计算的 low_weight。

## 等价性门禁

| 门禁 | 裁决 | 实测证据 |
| --- | --- | --- |
| A 模型完整性 | PASS | v5.2 最终和 Stage 1 checkpoint 严格加载，参数键、dtype、形状、共享关系、训练集合、buffer 和 LoRA 合并相同 |
| B 离散 Token | PASS | 七档及六个非标准前缀通过 torch.equal，早退码与合法满档截断相同，Stage-B1/B2 按边界执行 |
| C 重建等价 | PASS | RGB、量化表示、参考、长序列和 713×1191 补边裁剪前后相同。合计 290 个整数张量及 184 组浮点张量摘要 |
| D 自适应分配 | PASS | 八个预算的评分、逐瓦片分配、总预算、AR 分隔符往返、重建及参考相同 |
| E 长流零漂移 | PASS | 纯重构 `ab3ed7c` 复现基线满档对变档差 0.00244140625；独立修复 `8b87f26` 后 13 组前缀及 16、128、尾部和完整 174 帧长流的满档、变档与收发 Base-Anchor 差值全部归零（0.0） |
| F 训练语义 | PASS | 合成模型训练前向、多预算损失、GAN、scorer、STE 和有限梯度前后相同。DualLPIPS 独立配对 415 个梯度，正式配对合计 0 次参数更新 |
| G 真实质量 | PASS | 纯重构 `ab3ed7c` 与基线精确一致；修复 `8b87f26` 后 174 帧满档均匀 Global PSNR 28.183678 dB（+0.000514 dB），自适应 69120 Global PSNR 26.639014 dB（+0.000114 dB），Test 像素读取为 0 |
| H H100 性能 | PASS | 纯重构 20 组×5 轮均在阈值内；修复 `8b87f26` 经同进程交替 A/B 配对（128 帧×5 轮）实测编码/解码/串行最大变化 ≤ +0.014%，峰值显存变化 0.0000% |
| I 软件质量 | PASS | 无上游子模块的 CPU 测试 67 项。完整 pytest 70 项。SF 原生环境 69 项通过，1 项由官方环境执行。Ruff、mypy、Wheel、独立安装、推理、CLI help、配置和 diff 检查通过 |
| J 历史清理 | PASS | 42 个生产 Python 模块的 AST 导入图无循环和未解析依赖。历史名称命中位于本报告、基线复现命令及原始训练 JSON |

相同权重、输入、设备和精度下，纯重构里程碑 `ab3ed7c` 与冻结基线 `22b847b4` 逐元素对应。Gate E 另比较同一次运行中不同接收预算的状态。car-roundabout 第一 Chunk 的两种预算得到相同基础整数码和反量化值，输入 Base-Anchor 投影的 stride 分别为 (196608, 768, 1) 和 (12288, 768, 1)。BF16 下 tok_reduce 最大差为 0.00390625，Base-Anchor 最大差为 0.001953125（长流最大 0.00244140625）。独立修复提交 `8b87f26` 在 `_BaseAnchorLatentProjector.forward` 中对 `base_vals_a[:, :self.k_base]` 执行 `.contiguous()`，并补充 CPU 布局一致性与 CUDA BF16 零漂移回归测试。修复后全量 13 组均匀前缀与 6 条长流的收发及满档对变档 Base-Anchor 最大绝对差全部为 `0.0`，且 174 帧质量（均匀 103680：`28.183678 dB / 28.902558 dB / 0.935796 / 0.142622`；自适应 69120：`26.639014 dB / 27.190237 dB / 0.897628 / 0.171469`）及 H100 性能均无退化。 [Token、梯度及参考证据](prefix_validation.json)

冻结源码的初始单元测试在独立随机模型上分别执行了生成器、判别器和 scorer 各一次更新。后续的正式配对及重构后的训练测试均执行零次更新。真实 v5.2 权重始终以只读方式加载。

Original AdapTok 的 16 帧等 Token 质量和两种 stride 的测速通过。DCVC-UF LD 和 HT-S 完成官方 Calibration、原生 QP 和尾部测试。新编译扩展与冻结的官方二进制生成相同的 I/P 字节和 RGB 摘要。 [官方对照复验](baseline_verification.json)

## 174 帧质量

下表记录原始基线与纯重构阶段的配对结果。当前正式结果采用 Base-Anchor 修复后的实测值。 [修复后 174 帧指标](refactoring_verdict.json)

| 模式 | 指标 | 重构前 | 重构后 | 差值 |
| --- | --- | ---: | ---: | ---: |
| 均匀 103680 | Global PSNR (dB) | 28.183164 | 28.183164 | 0 |
| 均匀 103680 | Mean-frame PSNR (dB) | 28.901010 | 28.901010 | 0 |
| 均匀 103680 | MS-SSIM | 0.935777 | 0.935777 | 0 |
| 均匀 103680 | LPIPS-Alex | 0.142667 | 0.142667 | 0 |
| 自适应 69120 | Global PSNR (dB) | 26.638900 | 26.638900 | 0 |
| 自适应 69120 | Mean-frame PSNR (dB) | 27.189425 | 27.189425 | 0 |
| 自适应 69120 | MS-SSIM | 0.897603 | 0.897603 | 0 |
| 自适应 69120 | LPIPS-Alex | 0.171493 | 0.171493 | 0 |

完整序列涵盖 blackswan 50 帧、car-roundabout 64 帧及 dog 60 帧。每次完整序列读取 174 个 Validation 像素帧和 0 个 Test 像素帧。 [逐场景指标及 PNG 哈希](rate_distortion.json)

## H100 性能

以下为 128 帧的代表组。FPS 顺序为编码、解码和串行。显存包含模型和预加载输入。

| 模式与 Token 数 | FPS 重构前 | FPS 重构后 | FPS 差值 | 峰值 GB 前后 |
| --- | --- | --- | --- | ---: |
| 均匀 2160 | 74.43 / 45.01 / 28.05 | 74.22 / 44.90 / 27.98 | −0.21 / −0.11 / −0.07 | 2.3811 / 2.3811 |
| 均匀 103680 | 30.93 / 31.03 / 15.49 | 30.93 / 30.99 / 15.48 | 0.00 / −0.04 / −0.01 | 2.3811 / 2.3811 |
| 自适应 51840 | 30.48 / 31.08 / 15.39 | 30.48 / 31.09 / 15.39 | 0.00 / +0.01 / 0.00 | 2.3811 / 2.3811 |

20 组中位时延的最差变化为编码 +0.4623%、解码 +0.5567%、串行 +0.2986%，峰值显存最大 +0.0110%。按轮次对齐计算的相对变化中位数也低于门槛。实测使用驻留输入、两 Chunk 预热和五轮同步测量。 [全部组别及五轮原始数据](runtime.json)

## 验收过程与复现

1. 冻结提交与子模块版本，记录目录占用、忽略路径与 SHA-256。以 AST、符号、动态导入、引用字符串和测试覆盖圈定保留依赖。
2. 在临时基线捕获真实权重的 Validation、长流与整数包，补充零更新训练梯度和 H100 时延。单独测定接收端预算相关的 Base-Anchor 差异。
3. 迁移核心、入口与官方对照后移除旧方案。重建 CUDA 扩展时补充了由 PyTorch wheel 提供的 CUDA 头文件。现有 2.8 GiB Foundation smoke 改在独立 CUDA 进程测量，避免复用 Original AdapTok 集成测试的进程状态，阈值保持 2.8 GiB。
4. Crapper 的分支覆盖审计查到部分保留的训练编排、分配与解码复杂度超过 10。正式训练入口依赖完整优化流程，本次以零更新配对验证底层语义。分配与解码保留经过真实权重验证的数值顺序。Dryer 在 0.8 阈值无重复候选。Mutator 的五个 AR 边界变异均被测试检出。
5. 完成静态检查、独立 CPU wheel 推理、官方对照复验和资产保全，移除临时基线源码。原始捕获、PNG 和日志位于本机 `.build/sf-adaptok/refactoring-evidence/`。 [复现命令](../../docs/reproduction.md#冻结基线配对)

Gate A–J 全部通过。 [机器可读裁决](refactoring_verdict.json)

## Final Cleanup

2026-12-02 冻结 `SF-AdapTok` 的本地与远端提交 `49c14a0079af65fda2eb6965edaa8e11fc083da9`。工作树干净，冻结提交的 Checks 已成功。清理验收 Gate A–F 均为 **PASS**。 [基线 Checks](https://github.com/whisperLiang/CP-AdapTok/actions/runs/46680920336)

- README 改用修复后的 174 帧 Validation 指标。架构文档记录 H100 BF16 零漂移与布局修复，训练命令显式使用 `1800 / 700 / 120` 步并标注未知的历史参数。纯重构配对从固定提交重放，修复后的验收单独生成测量。 [复现命令](../../docs/reproduction.md)
- 删除 `results/adaptok/benchmarks/checkpoint_manifest.json`。它与保留的清单有相同的 3450 字节、Git blob `00c4c4e5bd445ddf64739b9d63a136547a84a8b4`、SHA-256 `c5bc01994723a4647373fa778b403d4066eba5a9059cc93f7dc1859757629d27` 及 JSON 内容。性能摘要已有输入哈希、权重版本和 stride，独立新实验仍写各自的清单。 [保留的 checkpoint 清单](../adaptok/checkpoint_manifest.json)
- 保留 Original AdapTok 两种 stride 的耗时与质量测量、逐视频指标、输入和权重身份。DCVC-UF 保留 LD、HT-S 各 10 组校准点、781 行率失真点及 ShakeNDry 公开对照源的版本记录。 [官方校准](../dcvc_uf/official_calibration.json)
- 保留 `tests/refactor_evidence.py` 以捕获配对所需的严格加载、张量摘要、梯度和长流状态。共享小模型配置并复用 Validation 帧读取函数。新验证的梯度摘要与已归档结果一致，三个优化器调用由无更新替身验证。
- AST 核验了 59 个第一方 Python 模块的导入和符号引用。Ruff、mypy、diff、Dryer、独立 wheel 安装推理、三个正式入口及历史命令的 `--help` 通过。无子模块的 CPU 测试通过 67 项，H100 上的 SF 回归通过 2 项，官方 AdapTok 回归通过 1 项。既有测试检出 5 个 AR 边界变异。
- 生产源码、模型结构、配置、权重和子模块与冻结基线一致。17 项归档资产的 SHA-256 复核通过，Stage 1 和最终 checkpoint 均严格加载 828 个状态条目。沿用上一轮 Gate A–J 的完整配对证据。正式训练及临时模型优化器更新均为 `0`，Test 像素读取为 `0`。 [资产清单](asset_manifest.json)

| 指标 | 清理前 | 清理后 | 变化 |
| --- | ---: | ---: | ---: |
| Git 跟踪条目（含 2 个子模块） | 100 | 100 | 0 |
| 生产 Python 文件 | 42 | 42 | 0 |
| 生产源码行（Python 和 Shell） | 5635 | 5635 | 0 |
| 测试 Python 源码行 | 1317 | 1326 | +9 |
| 实验结果文件 | 20 | 19 | −1 |
| 实验结果字节 | 1533841 | 1535682 | +1841 |
| 完全重复文件（多余副本） | 1 | 0 | −1 |
| 核心直接依赖 | 2 | 2 | 0 |

结果统计按 Git 跟踪文件计算，包含本报告和机器可读记录。Original AdapTok 从 9 文件、270527 字节变为 8 文件、267077 字节，唯一变化位于 `benchmarks/`（2→1 文件，122191→118741 字节）。DCVC-UF 为 3 文件、999105 字节。SF-AdapTok 为 8 文件，264209→269500 字节。 [本轮机器可读裁决](refactoring_verdict.json)
