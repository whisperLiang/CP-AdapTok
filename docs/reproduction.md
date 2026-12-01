# 安装和复现

## 环境与资产

核心推理需要 Python 3.10 及以上、PyTorch 和 PyYAML。正式 SF 配对使用 Python 3.12、PyTorch 2.9.1+cu130、CUDA 13.0、单张 H100 PCIe。质量计算用 FP32 权重与 BF16 autocast，测速用 BF16 权重和输入。推荐先安装与设备配套的 PyTorch，再选择项目 extras。

```bash
python -m pip install -e '.[train,eval,dev]'
export SF_PT="$PWD/.build/sf-adaptok/v52-trained/sf-adaptok.pt"
export SF_S1="$PWD/.build/sf-adaptok/v52-trained/sf-adaptok-after-s1.pt"
export FOUNDATION="$PWD/checkpoints/original_adaptok_official/c514b22615a140c06f4c9792e93cbef9e5c79f32/model.safetensors"
export CP_ADAPTOK_DATA_ROOT="$PWD/data"
sha256sum "$SF_PT" "$SF_S1" "$FOUNDATION"
```

权重与视频像素是本地复现资产。冻结的 Train、Validation 和 Test 清单位于 `data/manifests`，原始文件按清单中的 `/data/` 后缀放入数据根。Validation 固定为 blackswan 50 帧、car-roundabout 64 帧、dog 60 帧。每次读取验证帧都会校验原始文件字节的 SHA-256，Test 永久封存。安装 wheel 后从检出目录运行工具，或通过 `CP_ADAPTOK_ROOT` 指定清单所在的仓库根。 [资产及哈希](../results/sf_adaptok/asset_manifest.json)

Foundation 可用以下命令获取官方权重。已训练的 SF-AdapTok 权重使用资产清单中的本地路径和哈希。

```bash
python -m baselines.adaptok.download_checkpoint --output "$(dirname "$FOUNDATION")"
```

## SF-AdapTok

```bash
python -m scripts.train --config configs/sf_adaptok_1080p.yaml --output .build/sf-adaptok/train-replay
python -m scripts.evaluate --checkpoint "$SF_PT" --output .build/sf-adaptok/validation
python -m scripts.benchmark --checkpoint "$SF_PT" --mode both \
  --frames 16 128 --repeats 5 --warmup 2 --adaptive-budgets 4320 51840 86400 \
  --output .build/sf-adaptok/runtime.json
python -m tests.refactor_evidence --config configs/sf_adaptok_1080p.yaml \
  --checkpoint "$SF_PT" --stage1 "$SF_S1" --foundation "$FOUNDATION" \
  --output .build/sf-adaptok/contracts
```

训练读取整个冻结 Train 池、采样连续帧，依次运行 Stage 1、Stage 2 和 scorer 校准。已保留的真实 v5.2 训练记录包含 1800 个 Stage 1 步、700 个 Stage 2 步和 120 个 scorer 步。当前入口保留冻结代码的默认参数。 [原始训练记录](../results/sf_adaptok/training.json)

评估写出三段 16 帧的七档均匀重建、自适应重建、事后截断差值、代表帧 PNG 和完整 174 帧的满档指标。配对验证额外记录 174 帧的 69120 Token 自适应指标，以及 checkpoint 键、量化表示、包、AR 分隔符、尾部和训练梯度。码本大小为 8192，理论 Payload 为 `Token 数 × 13 bit`。独立 FPS、串行 FPS、每 Chunk 延迟与显存分开计量。

## 官方对照

```bash
git submodule update --init third_party/AdapTok third_party/DCVC
bash baselines/adaptok/setup.sh
.venv-adaptok-official/bin/python -m baselines.adaptok.cli verify \
  --checkpoint "$(dirname "$FOUNDATION")"
.venv-adaptok-official/bin/python -m baselines.adaptok.cli evaluate \
  --checkpoint "$(dirname "$FOUNDATION")" --content-ids DAVIS2017:car-roundabout \
  --frames 16 --stride 128 --budgets 512 --output .build/original-adaptok-equal-tokens
.venv-adaptok-official/bin/python -m baselines.adaptok.cli benchmark \
  --checkpoint "$(dirname "$FOUNDATION")" --output .build/original-adaptok-runtime
```

Original AdapTok 以 16 帧为一窗口。128 stride 的 135 个瓦片各取 512 Token 时，每 16 帧合计 69120 Token，与 SF-AdapTok 每四帧 17280 Token 对齐。输出包含质量、瓦片数和实际 Token 账目。上游模型和权重版本固定，重建视频的导出需要 FFmpeg。

DCVC-UF 使用官方 CUDA 扩展、官方 I 帧和 LD 或 HT-S P 单元。用 `configs/baselines/dcvc_uf.json` 中的下载来源、SHA-256 和 CUTLASS 固定提交准备资产。构建在本地目录编译上游源码副本。

```bash
python -m pip install -e '.[dcvc]'
export PYTHON_BIN="$(command -v python)"
export CUDA_HOME=/path/to/cuda-13.0
export CUTLASS_HOME=/path/to/pinned-cutlass
bash baselines/dcvc_uf/build.sh
export PYTHONPATH="$PWD/.build/dcvc-uf/native/site"
python -m baselines.dcvc_uf.evaluate --weights checkpoints \
  --output .build/dcvc-uf/calibration.json --models ld hts
python -m baselines.dcvc_uf.benchmark hts --weights checkpoints --frames 18 \
  --qp 16 24 32 40 --output .build/dcvc-uf/hts.json
```

上面的 HT-S 命令对一个 I 单元和三个 P 单元分别给出原生 QP，包含尾部补帧。静态评估调用微软官方评估脚本，按真实 SPS 与 I/P 字节统计率失真。 [官方校准原始数据](../results/dcvc_uf/official_calibration.json)

## 软件验收

```bash
python -m pytest
ruff check .
mypy
git diff --check
python -m build --wheel
```

默认 CI 在 CPU 环境运行分词器、数据和指标测试并安装独立 wheel。官方权重集成用 `integration` 标记，GPU 用 `gpu` 标记。完整配对命令见重构报告。 [配对数据与验收](../results/sf_adaptok/refactoring_report.md)

## 冻结基线配对

从当前仓库根目录运行。先设置环境与资产变量，并选用同一支持 CUDA 的 Python 环境。冻结代码解包至临时目录。

```bash
export OMP_NUM_THREADS=4
repo="$PWD"
base=22b847b47605132f38e35f02b99d39c8eb25bc58
pair="$(mktemp -d)"
mkdir -p "$pair/base/checkpoints"
git archive "$base" | tar -x -C "$pair/base"
rmdir "$pair/base/third_party/DCVC"
ln -s "$repo/third_party/DCVC" "$pair/base/third_party/DCVC"
ln -s "$repo/checkpoints/original_adaptok_official" "$pair/base/checkpoints/original_adaptok_official"

sed -e 's/from sf_adaptok import SFAdapTok, SFAdapTokConfig, StreamState/from fast_hd import SFAdapTok, SFAdapTokConfig, WinStateCache as StreamState/' \
    -e 's/from sf_adaptok.adversarial/from fast_hd.win_gan/' \
    -e 's/from sf_adaptok.losses/from fast_hd.sf_losses/' \
    -e 's/from sf_adaptok.quantization/from fast_hd.win_quantization/' \
    tests/refactor_evidence.py > "$pair/base/tests/refactor_evidence.py"
sed -e 's/from sf_adaptok import SFAdapTok, SFAdapTokConfig, StreamState/from fast_hd import SFAdapTok, SFAdapTokConfig, WinStateCache as StreamState/' \
    -e 's/from sf_adaptok.layers import BLOCK_FRAMES/from fast_hd.stem import BLOCK_FRAMES/' \
    scripts/benchmark.py > "$pair/base/scripts/bench_pair.py"

(
  cd "$pair/base"
  python -m tests.refactor_evidence --config configs/sf_adaptok_1080p.yaml \
    --checkpoint "$SF_PT" --stage1 "$SF_S1" --foundation "$FOUNDATION" --output "$pair/before"
  python -m scripts.evaluate_sf_adaptok --checkpoint "$SF_PT" --output "$pair/before-eval"
  python -m scripts.bench_pair --checkpoint "$SF_PT" --adaptive-budgets 4320 51840 86400 \
    --output "$pair/before-runtime.json"
)
python -m tests.refactor_evidence --config configs/sf_adaptok_1080p.yaml \
  --checkpoint "$SF_PT" --stage1 "$SF_S1" --foundation "$FOUNDATION" \
  --output "$pair/after" --compare-to "$pair/before"
python -m scripts.evaluate --checkpoint "$SF_PT" --output "$pair/after-eval"
python -m scripts.benchmark --checkpoint "$SF_PT" --adaptive-budgets 4320 51840 86400 \
  --output "$pair/after-runtime.json"
```

保持单卡 H100 独占并依序执行两组测速。每个时长和预算都使用两 Chunk 预热、五轮同步测量和固定随机种子。`after-comparison.json` 记录实际相等的整数张量与逐元素摘要数量。前后报告的 `scenes_16f` 和 `cohort_174f` 字段可以直接比较。
