# PHT-Tok 统一重构与重训验收

归档基线为 `53a7a20`，标签为 `archive/pht-tok-ordered-final`。两个后端共用 `pht-tok` 发行包和 `weights/pht_tok/` 正式权重目录。默认 8 档，LD 和 HT-S 的参考档分别为 5 和 4。16 档的参考档分别为 10 和 8。

## 一、重训与封板

| 后端 | 优化更新 | Train 像素读取 | Validation / Calibration / Test 像素读取 | 视频权重 SHA256 |
| --- | ---: | ---: | ---: | --- |
| LD | 1,620 | 85,104 | 0 / 0 / 0 | `5d2d8c7abe28f3bbf87db17c0a52f05db7fd9598c019e62434c6b304e3b43e0e` |
| HT-S | 1,880 | 155,242 | 0 / 0 / 0 | `258a75b29e675bae8b268ad104a264896a9d5d37a88e5fbe7c4e9cf494c0b26a` |

两套通道置换均复现归档中的排列，最终检查点的满前缀槽位为 `bias=0`、`scale=1`。DREC 用 4 段冻结 Train 留出片段的 68 帧校准，Validation 和 Test 读取均为 0。包内和权重目录的清单逐字节一致，均为 `sealed: true`。DREC 规格 SHA256 为 `a614b0c5d8de457a19711e947240a0e78c6822a3bb926401c3d5d04a1cba51b3`。 [封板清单](../../weights/pht_tok/manifest.json)

## 二、1080p Validation 质量

以下为 174 帧 Validation 的完整码流。码率、PSNR、LPIPS 和 DISTS 取 QP 32，PSNR 由全体像素的均方误差计算。PSNR BD-Rate 使用 QP 16、32、48、63 的共同质量区间。等 LPIPS 码率变化将 QP 32 的 LPIPS 与官方 Native DCVC-UF 曲线匹配。

| 后端 | 档数 | Mbps | PSNR（dB） | LPIPS-Alex | DISTS | PSNR BD-Rate | 等 LPIPS 码率变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LD | 8 | 1.715 | 30.17 | 0.2320 | 0.1549 | +7.45% | −54.64% |
| LD | 16 | 1.737 | 30.17 | 0.2320 | 0.1549 | +8.47% | −54.05% |
| HT-S | 8 | 1.403 | 27.84 | 0.2760 | 0.1761 | +4.73% | −62.50% |
| HT-S | 16 | 1.406 | 27.84 | 0.2760 | 0.1761 | +4.93% | −62.42% |

相对归档 8 档，LD 的 PSNR 降低 0.125 dB，LPIPS 降低 0.0003。HT-S 的 PSNR 降低 0.001 dB，LPIPS 降低 0.0041。PSNR BD-Rate 分别上升 1.33 和 0.59 个百分点。同一后端的 8 档和 16 档完整重建质量一致。QP 32 下，16 档比 8 档多用 1.29%（LD）和 0.21%（HT-S）的码率。 [归档量化对比](formal_metrics.json) · [8 档账本](validation_curves.csv) · [16 档账本](layers16/validation_curves.csv) · [8 档率失真曲线](figures/rate_distortion.pdf) · [16 档率失真曲线](layers16/figures/rate_distortion.pdf)

## 三、H100 实时性能

UVG ShakeNDry 原生 1080p，QP 32。每种配置运行 3 次，每次取 129 帧中的 96 帧计入稳态统计。下表为编码、解码和串行吞吐及进程峰值 CUDA 分配量。

| 后端 | 档数 | 编码 FPS | 解码 FPS | 串行 FPS | 峰值分配（GB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| LD | 8 | 232.91 | 129.30 | 83.14 | 5.98 |
| LD | 16 | 228.50 | 128.93 | 82.42 | 5.98 |
| HT-S | 8 | 563.41 | 294.46 | 193.39 | 8.11 |
| HT-S | 16 | 545.04 | 289.50 | 189.07 | 8.11 |

两个后端的 8 档均通过原方案的 3% 门槛。HT-S 解码比归档值低 2.09%，串行吞吐低 1.37%。方案将 16 档作为补充测量。 [吞吐门槛](runtime_acceptance.json) · [16 档吞吐](layers16/throughput.csv)

用相同正式权重在同一张 H100 上交替运行原版和当前版。5 组均无 GPU 进程竞争，码流大小一致。串行吞吐的配对中位变化为 LD +0.09%、HT-S −0.52%，峰值显存均相同。 [配对测量](paired_runtime.json)

## 四、动态网络回放

每个后端和策略使用五条冻结网络轨迹，每个策略累计 870 个播放帧。PSNR 将缺帧按 −20 dB 计入，LPIPS 只对按时播放的帧按帧汇总。Full-only 使用同一渐进码流和固定参考档，完整访问单元是它的最小交付单位。

| 后端 | 策略 | 按时帧 / 870 | 缺帧惩罚 PSNR（dB） | 按时 LPIPS |
| --- | --- | ---: | ---: | ---: |
| LD | Native DCVC-UF | 794 | 28.55 | 0.2502 |
| LD | Matched Native | 855 | 31.65 | 0.1753 |
| LD | PHT-Tok Full-only | 853 | 31.41 | 0.1825 |
| LD | PHT-Tok Progressive | 790 | 27.92 | 0.1764 |
| LD | PHT-Tok Oracle | 792 | 28.04 | 0.1763 |
| HT-S | Native DCVC-UF | 718 | 21.73 | 0.3309 |
| HT-S | Matched Native | 703 | 20.72 | 0.2352 |
| HT-S | PHT-Tok Full-only | 711 | 21.10 | 0.2375 |
| HT-S | PHT-Tok Progressive | 625 | 15.37 | 0.2243 |
| HT-S | PHT-Tok Oracle | 636 | 16.36 | 0.2202 |

8 档下，渐进策略的按时帧 LPIPS、按时帧数和缺帧惩罚 PSNR 在两个后端上均低于 Full-only。16 档下，LD 渐进交付与 Full-only 的按时帧数为 852 和 851，缺帧惩罚 PSNR 为 31.37 和 31.26 dB。HT-S 的对应按时帧数为 617 和 710，缺帧惩罚 PSNR 为 15.01 和 21.04 dB。 [8 档网络汇总](dynamic_network.csv) · [16 档网络汇总](layers16/dynamic_network.csv) · [8 档回放图](figures/dynamic_playout.pdf) · [16 档回放图](layers16/figures/dynamic_playout.pdf)

## 五、工程契约与独立部署

归档和当前实现使用完全相同的测试权重。LD 和 HT-S 在两种档数上共比对 20 个访问单元和 152 个前缀重建，码流字节、前缀边界、重建张量和参考摘要全部一致。正式 FP16 权重的每个后端和档数组合各通过 174 帧工程验收，半包拼接、随机预算、匹配 Native 整数均通过，参考状态漂移次数为 0。 [归档对照](phase_i_checks.json) · [8 档工程账本](engineering_verification.json) · [16 档工程账本](layers16/engineering_verification.json)

DREC 的 16 个 CUDA 算子用例与 CPU 整数计算一致。对 LD 和 HT-S 分别测试了独立收发端、重复编码、逐片段接收、I 帧恢复和内存重置。8 档和 16 档的访问单元、整数符号、重建和参考哈希均一致。修复前，新端点注册查找表会使已有 CUDA Graph 保持失效的地址。修复后，各设备拥有地址稳定的查找表。回归用例在旧扩展上复现故障，在新扩展上通过。 [8 档 DREC](drec_verification.json) · [16 档 DREC](layers16/drec_verification.json)

独立 Python 环境使用 `pht_tok-1.0.0` wheel、三份原生扩展和复制的正式权重。FP16 与 DREC 均完成 LD、HT-S 双档数部署，命令行生成了两份 `.pht` 单元。39,012 条文件相关系统调用中，源码仓库路径访问为 0，科研包导入为 0。 [部署账本](deployment.json)

| 纯净性检查 | 验收依据 |
| --- | --- |
| 1. 顶层导出 | `Chunk`、`CodecConfig`、`DecodeResult`、`PHTTok` |
| 2. 公开构造和返回值 | 双后端默认 8 档，`encode` 返回 `Chunk` |
| 3. 命令行输出 | 统一 `pht-tok` 和 `.pht` |
| 4. 正式清单 | 3 个 SHA256 和文件字节数校验通过 |
| 5. 码流模型 ID | 权重字节和封存样本的原始模型 ID 一致 |
| 6. Native 研究对照 | 官方权重和匹配权重均经 `pht_tok.native` 加载 |
| 7. 历史预设清理 | 生产 API、训练 CLI 和实验矩阵使用正式模型 |
| 8. 生产导入边界 | 静态检查通过 |
| 9. Wheel 内容 | 包含正式清单、定点规格、生产模块和固定 DCVC 运行时 |
| 10. 依赖路径 | 独立部署的源码路径与科研导入均为 0 |
| 11. 数据隔离 | 双后端训练、DREC 校准与 Validation 评测的 Test 像素读取为 0 |
| 12. 实现回归 | CPU 122 项、PHT CUDA 24 项、独立 AdapTok CUDA 1 项通过，Ruff 和 mypy 通过 |

CPU 定向变异 9 项、GPU 定向变异 10 项和清单及摘要检查的 16 项变异均有对应失败测试。 [CPU 定向变异](mutations_cpu.json) · [CUDA 定向变异](mutations_gpu.json)

## 六、公开 AdapTok 权重对照

在 4 段 Train 留出视频的 128 帧上，用官方 AdapTok-S128 checkpoint 做 16 帧窗口推理，共评估每段视频的 8 个 token 预算。AdapTok 码率按固定宽度码本索引和 F13W 头部字节计算，PHT-Tok 使用实际 rANS 码流字节。下表仅统计两者码率相差不超过 8% 的逐片段、逐预算样本，差值均为 PHT-Tok Full-only 减 AdapTok 的配对中位数。

| 后端 | 匹配数 / 候选数 | PSNR 差值（dB） | LPIPS 差值 |
| --- | ---: | ---: | ---: |
| LD | 32 / 32 | +7.35 | −0.0403 |
| HT-S | 30 / 32 | +5.20 | −0.0160 |

HT-S 在 `car-turn` 的每组 128 token 档位码率高 0.85%，LPIPS 高 0.0810。逐片段账本保留所有匹配偏差以及 Native DCVC-UF、Matched Native 的结果。校准阶段读取 Train 128 帧，Validation 和 Test 均为 0。 [匹配账本](adaptok-calibration/matched_per_clip.csv) · [单码流逐档账本](adaptok-calibration/single_stream_progressive.csv) · [每组 128 token 裁剪对照](figures/adaptok_K128_comparison.pdf)

独立的 Validation 对照每档覆盖全部 174 帧。AdapTok 每窗每 Tile 使用 512、1,024、2,048 token 时，PSNR 分别为 22.99、25.12、26.00 dB，LPIPS 分别为 0.2625、0.2044、0.1828。该组记录官方分词器的重建质量，物理码流字节栏留空。两轮均通过官方权重哈希与推理前后状态校验。 [Validation 质量](adaptok-validation/adaptok_quality.csv) · [逐窗账本](adaptok-validation/adaptok_validation.json)
