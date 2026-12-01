# Reproduction commands

## Build the pinned environment

Run from the repository root. The reference environment uses Python 3.12, PyTorch 2.9.1+cu130, CUDA 13.0 and CUTLASS at `4370102f9dacab813282e1d67722fceb0b90a019`. Initialize the DCVC and AdapTok submodules before building. Use the [official weight checksums](configs/baselines/dcvc_uf.json) and the [A1–A4 bundle manifest](results/pht_tok/ordered/checkpoint_manifest.json) to validate checkpoint paths.

~~~sh
git submodule update --init --recursive
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r configs/baselines/native-requirements.txt ninja psutil
python -m pip install -e '.[dev,eval]'
export PYTHON_BIN="$(command -v python)"
export CUDA_HOME=/path/to/cuda-13.0
export CUTLASS_HOME=/path/to/cutlass
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
export PYTORCH_ALLOC_CONF=expandable_segments:True
bash experiments/pht_tok/native/build.sh dual
export PYTHONPATH="$PWD/.build/pht-tok/dual/site:$PWD"
~~~

CPU-only CI builds use `build.sh cpu` with CPU PyTorch and set `PYTHONPATH="$PWD/.build/pht-tok/cpu/site:$PWD"`. Build the stock CUDA control with `build.sh official`, then use its `official/site` in a separate process. A clean build can set `PHT_BUILD_ROOT` to an empty output directory.

## Zero-update evaluation

~~~sh
export CP_ADAPTOK_DATA_ROOT=/path/to/data
export PHT_WEIGHTS=/path/to/official/checkpoints
export CKPT=/path/to/frozen/bundles
export PHT_UVG="$CP_ADAPTOK_DATA_ROOT/uvg/ShakeNDry_1920x1080_120fps_420_8bit_YUV.yuv"
export OUT="$PWD/.build/pht-tok/results"

python -m benchmarks evaluate --base-weights "$PHT_WEIGHTS" --ckpt-root "$CKPT" \
  --output "$OUT" --qps 16 32 48 63 --engineering
python -m benchmarks evaluate --base-weights "$PHT_WEIGHTS" --ckpt-root "$CKPT" \
  --output "$OUT/ablation-sweep" --ablation --qps 16 32 48 63
python -m benchmarks runtime --base-weights "$PHT_WEIGHTS" --ckpt-root "$CKPT" \
  --uvg "$PHT_UVG" --output "$OUT" --repetitions 3 --diagnostics
python -m benchmarks network --base-weights "$PHT_WEIGHTS" --ckpt-root "$CKPT" \
  --output "$OUT" --timings results/pht_tok/ordered/throughput_ordered.csv
python -m benchmarks figures --results "$OUT" --output "$OUT/figures" --formats pdf png svg
python -m benchmarks figures --results results/pht_tok/ordered --output "$OUT/published-figures"

python -m pytest -q
python -m benchmarks mutations --output "$OUT/mutations_cpu.json"
python -m benchmarks mutations --gpu --output "$OUT/mutations_gpu.json"
~~~

The network command uses a supplied timing table. Use the published timing CSV for the frozen network regression and the new runtime output for a new timing scenario. CUDA kernel diagnosis uses PyTorch profiler. Optional CUDA API interception uses the existing driver shim.

~~~sh
c++ -std=c++17 -shared -fPIC -O2 experiments/pht_tok/native/count_cuda_calls.cpp \
  -ldl -o "$PWD/.build/pht-tok/count_cuda_calls.so"
LD_PRELOAD="$PWD/.build/pht-tok/count_cuda_calls.so" python -m benchmarks runtime \
  --base-weights "$PHT_WEIGHTS" --ckpt-root "$CKPT" --uvg "$PHT_UVG" \
  --output "$OUT/runtime-diagnostics" --diagnostics
~~~

The official AdapTok environment is described by [its dependency lock](baselines/adaptok/requirements-lock.txt). For the combined CUDA comparison, use the PHT-Tok PyTorch version and install the official AdapTok Python imports at their locked versions. The official checkpoint folder must contain the published `model.safetensors` and `config.json`.

~~~sh
export ADAPTOK_OFFICIAL_CHECKPOINT=/path/to/released/adaptok
python -m benchmarks compare validation --checkpoint "$ADAPTOK_OFFICIAL_CHECKPOINT" --output "$OUT/adaptok-validation"
python -m benchmarks compare calibration --checkpoint "$ADAPTOK_OFFICIAL_CHECKPOINT" \
  --base-weights "$PHT_WEIGHTS" --ckpt-root "$CKPT" --output "$OUT/adaptok-calibration"
python -m benchmarks figures --results "$OUT" --visuals "$OUT/adaptok-calibration" --output "$OUT/figures"
~~~

The historical 4-stage A0 command, predecessor results and archived sensitivity tests are available from `archive/pht-tok-ordered-pre-cleanup`. The current bridge to AdaptiveTokStream is described in the [architecture guide](experiments/pht_tok/architecture.md).

## Original training recipes

Stage 0 ranks and folds channels on Train fit clips. A1–A4 run the original optimization schedules below and write new bundles. The cleanup acceptance uses existing bundles and performs zero optimizer updates.

~~~sh
export CKPT="$PWD/.build/pht-tok/reproduced-weights"
"$PYTHON_BIN" -m benchmarks train --mode stage0 --base-weights "$PHT_WEIGHTS" --out-dir "$CKPT/stage0"

# 3. 训练 A1（仅解冻 Decoder + ReconHead + SmoothPrefixMod）
"$PYTHON_BIN" -m benchmarks train --mode a1 --backend hts --base-weights "$PHT_WEIGHTS" \
  --init-ckpt "$CKPT/stage0/cvpr2026_video_hts.pth.tar" --out-dir "$CKPT/a1" \
  --layers 16 --k-ref 4 --num-mids 3 --steps 420 --batch-size 4 --cascade-units 3 --tbptt-chunk 3 \
  --patch-low 256 --patch-high 384 --lr 5e-5 --tau 0.85 --rgb-weight 1.0
"$PYTHON_BIN" -m benchmarks train --mode a1 --backend ld --base-weights "$PHT_WEIGHTS" \
  --init-ckpt "$CKPT/stage0/cvpr2026_video_ld.pth.tar" --out-dir "$CKPT/a1" \
  --layers 16 --k-ref 4 --num-mids 3 --steps 420 --batch-size 4 --cascade-units 16 --tbptt-chunk 4 \
  --patch-low 256 --patch-high 384 --lr 5e-5 --tau 0.85 --rgb-weight 1.0

# 4. 训练 A2（固定 lambda_q 对照, tau=0.0）与 A3（完整有序潜变量表示, tau=1.0）
"$PYTHON_BIN" -m benchmarks train --mode a3 --backend hts --base-weights "$PHT_WEIGHTS" \
  --init-ckpt "$CKPT/a1/cvpr2026_video_hts.pth.tar" --out-dir "$CKPT/a3_stage2" \
  --layers 16 --k-ref 8 --num-mids 3 --w-ref 0.20 --w-full 0.60 --tau 1.0 \
  --steps 750 --batch-size 4 --cascade-units 3 --tbptt-chunk 2 --patch-low 256 --patch-high 512 --lr 3.5e-5 --rgb-weight 1.0
"$PYTHON_BIN" -m benchmarks train --mode a3 --backend hts --base-weights "$PHT_WEIGHTS" \
  --init-ckpt "$CKPT/a3_stage2/cvpr2026_video_hts.pth.tar" --out-dir "$CKPT/a3" \
  --layers 16 --k-ref 8 --num-mids 3 --w-ref 0.14 --w-full 0.72 --tau 1.0 \
  --steps 260 --batch-size 4 --cascade-units 3 --tbptt-chunk 2 --patch-low 384 --patch-high 512 --lr 1.2e-5 --rgb-weight 1.0 --seed 2027
"$PYTHON_BIN" -m benchmarks train --mode a3 --backend ld --base-weights "$PHT_WEIGHTS" \
  --init-ckpt "$CKPT/a1/cvpr2026_video_ld.pth.tar" --out-dir "$CKPT/a3" \
  --layers 16 --k-ref 10 --num-mids 3 --w-ref 0.20 --w-full 0.60 --tau 1.0 \
  --steps 750 --batch-size 4 --cascade-units 16 --tbptt-chunk 4 --patch-low 256 --patch-high 384 --lr 3.5e-5 --rgb-weight 1.0
"$PYTHON_BIN" -m benchmarks train --mode a2 --backend hts --base-weights "$PHT_WEIGHTS" \
  --init-ckpt "$CKPT/a1/cvpr2026_video_hts.pth.tar" --out-dir "$CKPT/a2" \
  --layers 16 --k-ref 8 --num-mids 3 --w-ref 0.20 --w-full 0.60 --tau 0.0 \
  --steps 750 --batch-size 4 --cascade-units 3 --tbptt-chunk 2 --patch-low 256 --patch-high 512 --lr 3.5e-5 --rgb-weight 1.0
"$PYTHON_BIN" -m benchmarks train --mode a2 --backend ld --base-weights "$PHT_WEIGHTS" \
  --init-ckpt "$CKPT/a1/cvpr2026_video_ld.pth.tar" --out-dir "$CKPT/a2" \
  --layers 16 --k-ref 10 --num-mids 3 --w-ref 0.20 --w-full 0.60 --tau 0.0 \
  --steps 750 --batch-size 4 --cascade-units 16 --tbptt-chunk 4 --patch-low 256 --patch-high 384 --lr 3.5e-5 --rgb-weight 1.0

# 5. 训练 A4（PHT-Tok-Perceptual，前缀衰减 LPIPS）
"$PYTHON_BIN" -m benchmarks train --mode a4 --backend hts --base-weights "$PHT_WEIGHTS" \
  --init-ckpt "$CKPT/a3/cvpr2026_video_hts.pth.tar" --out-dir "$CKPT/a4" \
  --layers 16 --k-ref 8 --num-mids 3 --w-ref 0.20 --w-full 0.50 --tau 1.0 \
  --eta0 0.055 --eta-min-ratio 0.22 --eta-pow 1.1 --steps 450 --batch-size 4 --cascade-units 3 --tbptt-chunk 1 \
  --patch-low 256 --patch-high 384 --lr 4.5e-5 --rgb-weight 1.0
"$PYTHON_BIN" -m benchmarks train --mode a4 --backend ld --base-weights "$PHT_WEIGHTS" \
  --init-ckpt "$CKPT/a3/cvpr2026_video_ld.pth.tar" --out-dir "$CKPT/a4" \
  --layers 16 --k-ref 10 --num-mids 3 --w-ref 0.20 --w-full 0.50 --tau 1.0 \
  --eta0 0.055 --eta-min-ratio 0.22 --eta-pow 1.1 --steps 450 --batch-size 4 --cascade-units 12 --tbptt-chunk 3 \
  --patch-low 256 --patch-high 384 --lr 4.5e-5 --rgb-weight 1.0
~~~
