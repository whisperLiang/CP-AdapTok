# Production decoupling reproduction

The Git archive `archive/pht-tok-pre-production-research-decoupling` points to the frozen baseline. The tested production and research code is `b2756fc175bc0e8dd309c87511e593182b67b950`. Use the [native source pins](../../native/dependencies.json) and the [reference environment](../../reproduction_commands.md). Point `CKPT` to the frozen `a3`, `a4` and `official` bundles and `PHT_UVG` to the published UVG sequence.

## Native builds and regression

~~~sh
export REPO="$(git rev-parse --show-toplevel)"
export RUN="$(mktemp -d)"
export PHT_WEIGHTS="$CKPT/official"
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
export PYTORCH_ALLOC_CONF=expandable_segments:True TORCH_CUDA_ARCH_LIST=9.0
git worktree add --detach "$RUN/before" archive/pht-tok-pre-production-research-decoupling
git -C "$RUN/before" submodule update --init third_party/DCVC
for mode in cpu official dual; do
  (cd "$RUN/before" && PHT_BUILD_ROOT="$RUN/before-native" bash experiments/pht_tok/native/build.sh "$mode")
  PHT_BUILD_ROOT="$RUN/after-native" bash native/build.sh "$mode"
done

for side in before after; do
  tree="$REPO"
  if [ "$side" = before ]; then tree="$RUN/before"; fi
  (
    cd "$tree"
    export PYTHONPATH="$RUN/$side-native/dual/site:$tree"
    python "$REPO/scripts/pht_tok_acceptance.py" fixtures --checkpoints "$CKPT" \
      --uvg "$PHT_UVG" --output "$RUN/$side-fixtures"
    python "$REPO/scripts/pht_tok_acceptance.py" training --checkpoints "$CKPT" \
      --output "$RUN/$side-training"
  )
done
diff -qr "$RUN/before-fixtures" "$RUN/after-fixtures"
cmp "$RUN/before-training/training.json" "$RUN/after-training/training.json"

export H100_CORES=32-63
taskset -c "$H100_CORES" python scripts/pht_tok_paired_runtime.py --before "$RUN/before" --after "$REPO" \
  --before-site "$RUN/before-native/dual/site" --after-site "$RUN/after-native/dual/site" \
  --checkpoints "$CKPT" --uvg "$PHT_UVG" --lock /tmp/cp-adaptok-h100.lock \
  --output "$RUN/h100" --pairs 5 --repetitions 3 --wait-seconds 7200

export PYTHONPATH="$RUN/after-native/dual/site:$REPO"
python -m benchmarks evaluate --base-weights "$PHT_WEIGHTS" --ckpt-root "$CKPT" \
  --qps 16 32 48 63 --engineering --output "$RUN/rd"
python -m benchmarks network --base-weights "$PHT_WEIGHTS" --ckpt-root "$CKPT" \
  --timings results/pht_tok/ordered/throughput_ordered.csv --output "$RUN/network"
for mode in official dual; do
  PYTHONPATH="$RUN/after-native/$mode/site:$REPO" python -m benchmarks evaluate --official-control \
    --base-weights "$PHT_WEIGHTS" --qps 32 --output "$RUN/control-$mode"
done
cmp "$RUN/control-official/native_stock_wire.json" "$RUN/control-dual/native_stock_wire.json"

ruff check .
mypy
mypy scripts/pht_tok_acceptance.py scripts/pht_tok_deployment.py scripts/pht_tok_paired_runtime.py
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$RUN/after-native/cpu/site:$REPO" python -m pytest -q -m 'not gpu'
python -m pytest -q
python -m benchmarks mutations --output "$RUN/mutations-cpu.json"
python -m benchmarks mutations --gpu --output "$RUN/mutations-gpu.json"
for suite in train evaluate runtime network compare figures mutations dcvc adaptok adaptok-latency; do
  python -m benchmarks "$suite" --help
done
~~~

Compare the new Validation curves, per-unit ledgers and all prefixes against the frozen hashes and unrounded metrics in the [previous equivalence report](../cleanup/equivalence_report.json). Use `nvidia-smi topo -m` to select the same GPU-local CPU cores for both revisions. The runtime probe checks each half of alternating pairs for other GPU processes. Schedule the other GPU commands serially on the same device.

## Independent production build and execution

Prepare the build from `pht_tok/`, `native/`, `pyproject.toml`, `NOTICE.md` and a clean local clone of pinned `third_party/DCVC`. The isolated run uses an ordinary wheel installation and the resulting native extensions. The media, checkpoints and extensions are local copies. Generate the RGB fixture from the frozen Train Calibration holdout before entering the deployment directory.

~~~sh
mkdir -p "$RUN/production-source/third_party" "$RUN/deploy/media/cli" "$RUN/probes"
cp -r pht_tok native pyproject.toml NOTICE.md "$RUN/production-source/"
git clone --no-local --no-checkout "$REPO/third_party/DCVC" "$RUN/production-source/third_party/DCVC"
git -C "$RUN/production-source/third_party/DCVC" checkout --detach "$(git rev-parse HEAD:third_party/DCVC)"
for mode in cpu official dual; do
  (cd "$RUN/production-source" && PHT_BUILD_ROOT="$RUN/production-native" bash native/build.sh "$mode")
done
python -m pip wheel --no-deps --wheel-dir "$RUN/wheels" "$RUN/production-source"

python - "$RUN/deploy/media/rgb.npy" <<'PY'
import sys
import numpy as np
import torch
from common.inputs import inputs

reader, plan = inputs()
clip = next(row for row in plan["calibration"] if row.video == "DAVIS2017:car-turn")
rgb = torch.stack([reader.read(clip.split, clip.video, clip.start + n) for n in range(clip.length)])
assert reader.counts == {"train": 32, "validation": 0, "test": 0}
np.save(sys.argv[1], rgb.numpy())
PY

for bundle in a3 a4; do
  mkdir -p "$RUN/deploy/weights/$bundle"
  cp -L "$CKPT/$bundle/"*.pth.tar "$RUN/deploy/weights/$bundle/"
done
mkdir -p "$RUN/deploy/weights/official"
cp -L "$PHT_WEIGHTS/cvpr2026_image.pth.tar" "$PHT_WEIGHTS/cvpr2026_video_hts.pth.tar" "$RUN/deploy/weights/official/"
cp scripts/pht_tok_deployment.py "$RUN/probes/"
python -m venv "$RUN/deploy/.venv"
(
  cd "$RUN/deploy"
  unset PYTHONPATH CP_ADAPTOK_DATA_ROOT PHT_WEIGHTS
  .venv/bin/python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130
  .venv/bin/python -m pip install "$RUN/wheels/cp_adaptok-0.2.0-py3-none-any.whl[cli]"
  cp "$RUN/production-native/dual/site/"*.so \
    "$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/"
  strace -f -yy -s 4096 -e trace=openat,openat2 -o isolation-open.log \
    .venv/bin/python -I "$RUN/probes/pht_tok_deployment.py" deployment \
    --checkpoints weights --rgb media/rgb.npy --output deployment.json
  .venv/bin/python -I - <<'PY'
import cv2
import numpy as np

for index, rgb in enumerate(np.load("media/rgb.npy")[:9]):
    assert cv2.imwrite(f"media/cli/{index:04}.png", rgb[::-1].transpose(1, 2, 0))
PY
  for item in ld:3 hts:9; do
    backend="${item%:*}"
    strace -f -yy -s 4096 -e trace=openat,openat2 -o "cli-$backend-open.log" \
      .venv/bin/pht-tok --backend "$backend" --profile psnr --checkpoint weights/a3 \
      --input media/cli --frames "${item#*:}" --qp 32 --output "cli-$backend"
  done
  strace -f -yy -s 4096 -e trace=openat,openat2 -o cli-native-open.log \
    .venv/bin/pht-tok --mode native --backend hts --checkpoint weights/official \
    --input media/cli --frames 9 --qp 32 --output cli-native
)
python scripts/pht_tok_deployment.py deployment --checkpoints "$CKPT" \
  --rgb "$RUN/deploy/media/rgb.npy" --output "$RUN/source-deployment.json"
~~~

Compare the `input` and `cases` JSON fields across both runs and compare CLI output directories by file content. Inspect loaded modules and CUDA libraries in the deployed JSON and resolved file opens in the traces. For initialization, use the probe's `initialization` check with each `--backend` and `--profile`. Run a fresh process with `--cool-cache --role both` and subsequent warm `sender`, `receiver` and `both` processes. Let the sender produce the `--packet` for the receiver. Record wall time separately from I/O tracing. Trace `openat,openat2,read,pread64,readv,preadv,preadv2,mmap` with `strace -f -yy -s 0`. Filter path annotations for the two checkpoint files and sum successful read return values.

## AdaptiveTokStream

Use a disposable worktree at `27e5d83`. Bump its Ordered gitlink and `ORDERED` constant to the tested code commit. In the Ordered backend, load `NativeNetworks` from `pht_tok.native.adapter`. Map `a3` to `psnr` and `a4` to `perceptual`. Use `checkpoint_filenames`, `resolve_checkpoint` and `profile_hashes` from `pht_tok.config` to validate the weights and assemble the same identity fields. In the fixed-reference benchmark, import `Source` from `experiments.pht_tok.replay` and `evaluate_progressive_method` from `experiments.pht_tok.evaluate`. The original CP-AdapTok main pin still supplies Native DCVC.

Set `ATS_CP_ORDERED` to a clean checkout of the tested CP-AdapTok commit and `ATS_CP_MAIN` to the pinned main checkout. Point `ATS_GPU_FIXTURE` to the prepared Calibration clip, `ATS_PREDICTIVE_WEIGHTS` to the frozen bundle root, and both `PYTHONPATH` and `ATS_EXTENSION_DIR` to the new dual build's site. Include the downstream `src/` on `PYTHONPATH` when running from its checkout.

~~~sh
python -m pytest -q tests/contracts tests/streaming tests/test_socket_e2e.py -m 'not model'
ATS_TEST_FAMILY=ordered python -m pytest -q tests/integration/test_predictive_cuda.py -k ordered
python scripts/fixed_reference_study.py --backend pht_hts --checkpoint "$CKPT/a3" \
  --native "$PHT_WEIGHTS" --prepared /path/to/prepared/validation/blackswan --output "$RUN/fixed-reference"
~~~

For the Native tests, switch the extension path to the stock `official/site`, set `ATS_TEST_FAMILY=native` and point `ATS_PREDICTIVE_WEIGHTS` at the official bundle. Run `python -m pytest -q tests/integration/test_predictive_cuda.py -k native_dcvc` in a separate process.

<details>
<summary>Verified downstream patch</summary>

~~~diff
diff --git a/README.md b/README.md
index 8651f0c..f8a3def 100644
--- a/README.md
+++ b/README.md
@@ -24,12 +24,12 @@ uv pip install --python .venv/bin/python -e '.[dev]'
 | 进程环境 | 固定依赖 | 推理配置 |
 | --- | --- | --- |
 | AdapTok | CP-AdapTok main `a1c1997c2117321d26ffbedcbe2d433d560904df` | Python 3.10，PyTorch 2.5.1+cu121，FP32 |
-| Ordered PHT | CP-AdapTok Ordered `73946752f8f8b6fe2c93a9954faa7140c1e3c458` | Python 3.12，PyTorch 2.9.1+cu130，dual CUDA 与 rANS，FP16 |
+| Ordered PHT | CP-AdapTok Ordered `b2756fc175bc0e8dd309c87511e593182b67b950` | Python 3.12，PyTorch 2.9.1+cu130，dual CUDA 与 rANS，FP16 |
 | Native DCVC | CP-AdapTok main，DCVC `cbdae87a5445114cdc7f48816da63ea80bdeac40` | Python 3.12，PyTorch 2.9.1+cu130，official CUDA，FP16 |

 AdapTok 环境可用 [主分支锁文件](third_party/CP-AdapTok-main/baselines/adaptok/requirements-lock.txt) 安装依赖。固定 Hugging Face revision `c514b22615a140c06f4c9792e93cbef9e5c79f32` 的 `config.json` 与 `model.safetensors` 用 `scripts/fetch_weights.py` 下载，加载时会调用上游官方校验。Ordered L8/L16 复用训练完成的 A3/A4 目录，目录需包括官方 I 帧权重和对应 LD / HT-S 权重。Native 目录使用官方 I、LD、HT-S 权重。权重身份由加载时计算的 SHA256 校验。

-Ordered 和 Native 分别构建扩展。在临时工作目录按 [Ordered 构建脚本](third_party/CP-AdapTok-ordered/experiments/pht_tok/native/build.sh) 构建 `dual` 与 `official`，Ordered 另运行 `build_entropy.sh dual`。校验 CUTLASS `4370102f9dacab813282e1d67722fceb0b90a019`，CUDA 13.0 与 PyTorch C++11 ABI。将相应的 `site` 同时加入 `PYTHONPATH` 和 `ATS_EXTENSION_DIR`。同一解释器选择一个后端环境。
+Ordered 和 Native 分别构建扩展。在临时工作目录按 [Ordered 构建脚本](third_party/CP-AdapTok-ordered/native/build.sh) 构建 `dual` 与 `official`，Ordered 另运行 `build_entropy.sh dual`。校验 CUTLASS `4370102f9dacab813282e1d67722fceb0b90a019`，CUDA 13.0 与 PyTorch C++11 ABI。将相应的 `site` 同时加入 `PYTHONPATH` 和 `ATS_EXTENSION_DIR`。同一解释器选择一个后端环境。

 ## 编码与运行

diff --git a/scripts/fixed_reference_study.py b/scripts/fixed_reference_study.py
index 9c82d97..92191b6 100644
--- a/scripts/fixed_reference_study.py
+++ b/scripts/fixed_reference_study.py
@@ -39,8 +39,8 @@ def measure(args):
     locks = read_json(checkout("adaptok") / "configs/baselines/dcvc_uf.json")["weights"]
     native_hashes = [verify_hash(args.native / locks[key]["filename"], locks[key]["sha256"])
                      for key in ("intra", family)]
-    study = upstream_import("experiments.pht_tok.study")
-    experiment = upstream_import("experiments.pht_tok.ablation_eval")
+    study = upstream_import("experiments.pht_tok.replay")
+    experiment = upstream_import("experiments.pht_tok.evaluate")
     color = upstream_import("third_party.DCVC.src.utils.transforms")
     with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
         rgb = torch.from_numpy(video.frames).cuda().float().div_(255)
diff --git a/src/adaptivetokstream/backends/pht_tok.py b/src/adaptivetokstream/backends/pht_tok.py
index f848bce..8033c4b 100644
--- a/src/adaptivetokstream/backends/pht_tok.py
+++ b/src/adaptivetokstream/backends/pht_tok.py
@@ -21,7 +21,7 @@ from .contracts import (
     make_unit,
 )
 from .predictive import CudaLane, PredictiveRuntime, PredictiveTimeline, weight_directory
-from .upstream import ORDERED, read_json, upstream_import, verify_hash
+from .upstream import ORDERED, upstream_import


 class PHTTokBackend(PredictiveRuntime):
@@ -35,19 +35,19 @@ class PHTTokBackend(PredictiveRuntime):
         self.color = upstream_import("third_party.DCVC.src.utils.transforms")
         self.codec = upstream_import("pht_tok.codec")
         self.stream = upstream_import("pht_tok.bitstream")
-        self.networks = upstream_import("baselines.dcvc_uf.native").NativeNetworks
+        self.networks = upstream_import("pht_tok.native.adapter").NativeNetworks
+        config = upstream_import("pht_tok.config")
         self.to_yuv = api.centered_yuv
         self.mode = api.PHTTok._mode(self.mode_name, capabilities.layers)
-        manifest = read_json(self.root / "results/pht_tok/ordered/checkpoint_manifest.json")
-        video = f"cvpr2026_video_{self.mode_name}.pth.tar"
-        self.weights = weight_directory(checkpoint, video)
-        lock = manifest["bundles"][variant]["files"]
-        hashes = tuple(verify_hash(self.weights / file, lock[file]["sha256"])
-                       for file in ("cvpr2026_image.pth.tar", video))
+        profile_name = {"a3": "psnr", "a4": "perceptual"}[variant]
+        filenames = config.checkpoint_filenames(self.mode_name)
+        directory = weight_directory(checkpoint, filenames[1])
         settings = api.official_settings()
         self.reset_interval = settings["reset_interval"]
         self.skip = settings["skip_threshold"]
-        self.native_id = self.codec.model_identifier(self.weights, self.skip, self.mode_name)
+        self.weights, self.native_id = config.resolve_checkpoint(directory, self.mode_name, profile_name, self.skip)
+        digests = config.profile_hashes(self.mode_name, profile_name)
+        hashes = tuple(digests[name] for name in filenames)
         profile = f"pht2-l{self.mode.layers}-r{capabilities.reference_stage}-s{self.skip}"
         self.identity = CodecIdentity(name, variant, ORDERED, hashes, profile)

diff --git a/src/adaptivetokstream/backends/upstream.py b/src/adaptivetokstream/backends/upstream.py
index 67093f1..266af00 100644
--- a/src/adaptivetokstream/backends/upstream.py
+++ b/src/adaptivetokstream/backends/upstream.py
@@ -14,7 +14,7 @@ from types import ModuleType

 ROOT = Path(__file__).resolve().parents[3]
 MAIN = "a1c1997c2117321d26ffbedcbe2d433d560904df"
-ORDERED = "73946752f8f8b6fe2c93a9954faa7140c1e3c458"
+ORDERED = "b2756fc175bc0e8dd309c87511e593182b67b950"
 ADAPTOK = "a72076cf6474f930a181aa78971de70d65289b49"
 DCVC = "cbdae87a5445114cdc7f48816da63ea80bdeac40"
 SWIFT = "622d125e0af04a45622312361a91ee79849d47c6"
diff --git a/third_party/CP-AdapTok-ordered b/third_party/CP-AdapTok-ordered
index 7394675..b2756fc 160000
--- a/third_party/CP-AdapTok-ordered
+++ b/third_party/CP-AdapTok-ordered
@@ -1 +1 @@
-Subproject commit 73946752f8f8b6fe2c93a9954faa7140c1e3c458
+Subproject commit b2756fc175bc0e8dd309c87511e593182b67b950
~~~

</details>

### 已发布的下游预测分支

同样的标准 LD/HT-S 验收在下游 `576b5ba8cb96c977755fa627bb626fa6272089dd` 上复跑，上游使用已推送的 `c607b5de6249c090e19ddc023691cac94b96a22b`。应用对应补丁后沿用上面的环境与测试命令。该补丁也更新可选 DREC 消费者的权重资源、原生路径以及补丁位置。实测范围为标准 Ordered、官方 Native 和固定参考评测。

<details>
<summary>适用于 576b5ba 的迁移补丁</summary>

~~~diff
diff --git a/README.md b/README.md
index 8651f0c..5f86d5d 100644
--- a/README.md
+++ b/README.md
@@ -24,12 +24,12 @@ uv pip install --python .venv/bin/python -e '.[dev]'
 | 进程环境 | 固定依赖 | 推理配置 |
 | --- | --- | --- |
 | AdapTok | CP-AdapTok main `a1c1997c2117321d26ffbedcbe2d433d560904df` | Python 3.10，PyTorch 2.5.1+cu121，FP32 |
-| Ordered PHT | CP-AdapTok Ordered `73946752f8f8b6fe2c93a9954faa7140c1e3c458` | Python 3.12，PyTorch 2.9.1+cu130，dual CUDA 与 rANS，FP16 |
+| Ordered PHT | CP-AdapTok Ordered `c607b5de6249c090e19ddc023691cac94b96a22b` | Python 3.12，PyTorch 2.9.1+cu130，dual CUDA 与 rANS，FP16 |
 | Native DCVC | CP-AdapTok main，DCVC `cbdae87a5445114cdc7f48816da63ea80bdeac40` | Python 3.12，PyTorch 2.9.1+cu130，official CUDA，FP16 |

 AdapTok 环境可用 [主分支锁文件](third_party/CP-AdapTok-main/baselines/adaptok/requirements-lock.txt) 安装依赖。固定 Hugging Face revision `c514b22615a140c06f4c9792e93cbef9e5c79f32` 的 `config.json` 与 `model.safetensors` 用 `scripts/fetch_weights.py` 下载，加载时会调用上游官方校验。Ordered L8/L16 复用训练完成的 A3/A4 目录，目录需包括官方 I 帧权重和对应 LD / HT-S 权重。Native 目录使用官方 I、LD、HT-S 权重。权重身份由加载时计算的 SHA256 校验。

-Ordered 和 Native 分别构建扩展。在临时工作目录按 [Ordered 构建脚本](third_party/CP-AdapTok-ordered/experiments/pht_tok/native/build.sh) 构建 `dual` 与 `official`，Ordered 另运行 `build_entropy.sh dual`。校验 CUTLASS `4370102f9dacab813282e1d67722fceb0b90a019`，CUDA 13.0 与 PyTorch C++11 ABI。将相应的 `site` 同时加入 `PYTHONPATH` 和 `ATS_EXTENSION_DIR`。同一解释器选择一个后端环境。
+Ordered 和 Native 分别构建扩展。在临时工作目录按 [Ordered 构建脚本](third_party/CP-AdapTok-ordered/native/build.sh) 构建 `dual` 与 `official`，Ordered 另运行 `build_entropy.sh dual`。校验 CUTLASS `4370102f9dacab813282e1d67722fceb0b90a019`，CUDA 13.0 与 PyTorch C++11 ABI。将相应的 `site` 同时加入 `PYTHONPATH` 和 `ATS_EXTENSION_DIR`。同一解释器选择一个后端环境。

 ## 编码与运行

diff --git a/scripts/build_portable_extensions.py b/scripts/build_portable_extensions.py
index f1a9aec..dfb8377 100644
--- a/scripts/build_portable_extensions.py
+++ b/scripts/build_portable_extensions.py
@@ -106,7 +106,7 @@ def _harden_rans_cpp(rans_cpp: Path, rans_h: Path) -> None:

 def _patch_inference_tree(proxy_dir: Path) -> None:
     """Apply PHT patches and inject DREC C++/CUDA files into copied inference tree."""
-    patches_dir = ORDERED / "experiments/pht_tok/native"
+    patches_dir = ORDERED / "native/patches"
     for patch_name in ("native_state_audit.patch", "hts_adapter.patch", "ld_adapter.patch"):
         p = patches_dir / patch_name
         subprocess.run(["patch", "--batch", "-p1", "--fuzz=0", "-i", str(p)], cwd=str(proxy_dir), check=True)
@@ -213,7 +213,7 @@ def main() -> None:
         if ent_dir.exists():
             shutil.rmtree(ent_dir)
         ent_dir.mkdir(parents=True, exist_ok=True)
-        shutil.copy2(ORDERED / "experiments/pht_tok/native/entropy.cpp", ent_dir / "entropy.cpp")
+        shutil.copy2(ORDERED / "native/entropy.cpp", ent_dir / "entropy.cpp")
         (ent_dir / "setup.py").write_text(
             """from setuptools import setup
 from torch.utils.cpp_extension import BuildExtension, CppExtension
diff --git a/scripts/fixed_reference_study.py b/scripts/fixed_reference_study.py
index 9c82d97..92191b6 100644
--- a/scripts/fixed_reference_study.py
+++ b/scripts/fixed_reference_study.py
@@ -39,8 +39,8 @@ def measure(args):
     locks = read_json(checkout("adaptok") / "configs/baselines/dcvc_uf.json")["weights"]
     native_hashes = [verify_hash(args.native / locks[key]["filename"], locks[key]["sha256"])
                      for key in ("intra", family)]
-    study = upstream_import("experiments.pht_tok.study")
-    experiment = upstream_import("experiments.pht_tok.ablation_eval")
+    study = upstream_import("experiments.pht_tok.replay")
+    experiment = upstream_import("experiments.pht_tok.evaluate")
     color = upstream_import("third_party.DCVC.src.utils.transforms")
     with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
         rgb = torch.from_numpy(video.frames).cuda().float().div_(255)
diff --git a/src/adaptivetokstream/backends/native_dcvc.py b/src/adaptivetokstream/backends/native_dcvc.py
index f31e185..86239f7 100644
--- a/src/adaptivetokstream/backends/native_dcvc.py
+++ b/src/adaptivetokstream/backends/native_dcvc.py
@@ -24,18 +24,17 @@ from .contracts import (
     make_unit,
 )
 from .predictive import CudaLane, PredictiveRuntime, PredictiveTimeline, weight_directory
-from .upstream import MAIN, ORDERED, checkout, read_json, upstream_import, verify_hash
+from .upstream import MAIN, ORDERED, read_json, upstream_import, verify_hash


 def _native_weights(root: Path, mode: str, checkpoint: Path, variant: str | None) -> tuple[Path, tuple[str, ...]]:
     if variant in ("a3-drec", "a4-drec"):
-        base = variant.removesuffix("-drec")
-        manifest = read_json(checkout("ordered") / "results/pht_tok/ordered/checkpoint_manifest.json")
-        video = f"cvpr2026_video_{mode}.pth.tar"
-        weights = weight_directory(checkpoint, video)
-        lock = manifest["bundles"][base]["files"]
-        hashes = tuple(verify_hash(weights / f, lock[f]["sha256"]) for f in ("cvpr2026_image.pth.tar", video))
-        return weights, hashes
+        config = upstream_import("pht_tok.config")
+        profile = {"a3-drec": "psnr", "a4-drec": "perceptual"}[variant]
+        filenames = config.checkpoint_filenames(mode)
+        weights = config.checkpoint_directory(weight_directory(checkpoint, filenames[1]), mode, profile)
+        digests = config.profile_hashes(mode, profile)
+        return weights, tuple(digests[name] for name in filenames)
     lock = read_json(root / "configs/baselines/dcvc_uf.json")["weights"]
     weights = weight_directory(checkpoint, lock[mode]["filename"])
     hashes = tuple(verify_hash(weights / lock[x]["filename"], lock[x]["sha256"]) for x in ("intra", mode))
@@ -52,11 +51,18 @@ class NativeDCVCBackend(PredictiveRuntime):
         self.use_drec = variant is not None and variant.endswith("drec")
         self.drec_spec: DrecSpec | None = load_drec_spec() if self.use_drec else None
         self.capabilities = capabilities
-        self.native = upstream_import("baselines.dcvc_uf.native")
-        self.nal_type = upstream_import("baselines.dcvc_uf.official").NativeNAL
-        self.unit_type = upstream_import("baselines.dcvc_uf.units").Unit
+        if family == "ordered":
+            self.native = upstream_import("pht_tok.native.adapter")
+            self.nal_type = upstream_import("pht_tok.native.wire").NativeNAL
+            self.unit_type = upstream_import("pht_tok.native.units").Unit
+            api = upstream_import("pht_tok.api")
+            spec = {**api.official_settings(), "temporal_delay": api.NATIVE_FRAMES}
+        else:
+            self.native = upstream_import("baselines.dcvc_uf.native")
+            self.nal_type = upstream_import("baselines.dcvc_uf.official").NativeNAL
+            self.unit_type = upstream_import("baselines.dcvc_uf.units").Unit
+            spec = read_json(self.root / "configs/baselines/dcvc_profiles.json")["official"]
         self.weights, self.hashes = _native_weights(self.root, self.mode, checkpoint, variant)
-        spec = read_json(self.root / "configs/baselines/dcvc_profiles.json")["official"]
         self.skip = spec["skip_threshold"]
         self.reset_interval = spec["reset_interval"]
         if spec["temporal_delay"][self.mode] != capabilities.frames_per_unit:
diff --git a/src/adaptivetokstream/backends/pht_tok.py b/src/adaptivetokstream/backends/pht_tok.py
index 9fbc824..76c3d0a 100644
--- a/src/adaptivetokstream/backends/pht_tok.py
+++ b/src/adaptivetokstream/backends/pht_tok.py
@@ -24,7 +24,7 @@ from .contracts import (
     make_unit,
 )
 from .predictive import CudaLane, PredictiveRuntime, PredictiveTimeline, weight_directory
-from .upstream import ORDERED, read_json, upstream_import, verify_hash
+from .upstream import ORDERED, upstream_import


 def _drec_native_id(base_id: bytes, spec_sha256: str) -> bytes:
@@ -45,19 +45,19 @@ class PHTTokBackend(PredictiveRuntime):
         self.color = upstream_import("third_party.DCVC.src.utils.transforms")
         self.codec = upstream_import("pht_tok.codec")
         self.stream = upstream_import("pht_tok.bitstream")
-        self.networks = upstream_import("baselines.dcvc_uf.native").NativeNetworks
+        self.networks = upstream_import("pht_tok.native.adapter").NativeNetworks
         self.to_yuv = api.centered_yuv
         self.mode = api.PHTTok._mode(self.mode_name, capabilities.layers)
-        manifest = read_json(self.root / "results/pht_tok/ordered/checkpoint_manifest.json")
-        video = f"cvpr2026_video_{self.mode_name}.pth.tar"
-        self.weights = weight_directory(checkpoint, video)
-        lock = manifest["bundles"][base_variant]["files"]
-        self.hashes = tuple(verify_hash(self.weights / file, lock[file]["sha256"])
-                            for file in ("cvpr2026_image.pth.tar", video))
+        config = upstream_import("pht_tok.config")
+        profile_name = {"a3": "psnr", "a4": "perceptual"}[base_variant]
+        filenames = config.checkpoint_filenames(self.mode_name)
+        directory = weight_directory(checkpoint, filenames[1])
         settings = api.official_settings()
         self.reset_interval = settings["reset_interval"]
         self.skip = settings["skip_threshold"]
-        base_id = self.codec.model_identifier(self.weights, self.skip, self.mode_name)
+        self.weights, base_id = config.resolve_checkpoint(directory, self.mode_name, profile_name, self.skip)
+        digests = config.profile_hashes(self.mode_name, profile_name)
+        self.hashes = tuple(digests[name] for name in filenames)
         if self.drec_spec is not None:
             self.native_id = _drec_native_id(base_id, self.drec_spec.spec_sha256)
             profile = (f"pht2-l{self.mode.layers}-r{capabilities.reference_stage}"
diff --git a/src/adaptivetokstream/backends/upstream.py b/src/adaptivetokstream/backends/upstream.py
index 67093f1..0811e78 100644
--- a/src/adaptivetokstream/backends/upstream.py
+++ b/src/adaptivetokstream/backends/upstream.py
@@ -14,7 +14,7 @@ from types import ModuleType

 ROOT = Path(__file__).resolve().parents[3]
 MAIN = "a1c1997c2117321d26ffbedcbe2d433d560904df"
-ORDERED = "73946752f8f8b6fe2c93a9954faa7140c1e3c458"
+ORDERED = "c607b5de6249c090e19ddc023691cac94b96a22b"
 ADAPTOK = "a72076cf6474f930a181aa78971de70d65289b49"
 DCVC = "cbdae87a5445114cdc7f48816da63ea80bdeac40"
 SWIFT = "622d125e0af04a45622312361a91ee79849d47c6"
diff --git a/third_party/CP-AdapTok-ordered b/third_party/CP-AdapTok-ordered
index 7394675..c607b5d 160000
--- a/third_party/CP-AdapTok-ordered
+++ b/third_party/CP-AdapTok-ordered
@@ -1 +1 @@
-Subproject commit 73946752f8f8b6fe2c93a9954faa7140c1e3c458
+Subproject commit c607b5de6249c090e19ddc023691cac94b96a22b
~~~

</details>
