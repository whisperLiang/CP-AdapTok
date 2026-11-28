# Ordered PHT-Tok 复现命令清单

所有命令在 `/home/whisperliang/.codex/worktrees/pht-tok/CP-AdapTok`（分支 `experiment/pht-tok`）下执行：

```bash
export PYTHON_BIN=/home/whisperliang/CP-AdapTok/.venv-native/bin/python
export CUDA_HOME=/home/whisperliang/CP-AdapTok/.build/cuda-packages/nvidia/cu13
export CUTLASS_HOME=/home/whisperliang/CP-AdapTok/.build/cutlass
export PHT_WEIGHTS=/home/whisperliang/CP-AdapTok/checkpoints
export CP_ADAPTOK_DATA_ROOT=/home/whisperliang/CP-AdapTok/data
export PHT_UVG="$CP_ADAPTOK_DATA_ROOT/uvg/ShakeNDry_1920x1080_120fps_420_8bit_YUV.yuv"
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD/.build/pht-tok/dual/site:$PWD"

# 1. 构建 C++ OpenMP 8/16 档 PartitionPlan rANS 与 CUDA Graph Prefix-Mod 扩展
bash experiments/pht_tok/native/build_entropy.sh "$PWD/.build/pht-tok/dual"
bash experiments/pht_tok/native/build_dual.sh "$PWD/.build/pht-tok/dual"

# 2. 生成 Stage 0 零训练象限内重要性置换权重
CKPT="$PWD/.build/pht-tok/checkpoints"
"$PYTHON_BIN" -m experiments.pht_tok.ablation_eval stage0 --base-weights "$PHT_WEIGHTS" --out-dir "$CKPT/stage0"

# 3. 训练 A1（仅解冻 Decoder + ReconHead + SmoothPrefixMod）
"$PYTHON_BIN" -m experiments.pht_tok.ordered_train --mode a1 --backend hts --base-weights "$PHT_WEIGHTS" \
  --init-ckpt "$CKPT/stage0/cvpr2026_video_hts.pth.tar" --out-dir "$CKPT/a1" \
  --layers 16 --k-ref 4 --num-mids 3 --steps 420 --batch-size 4 --cascade-units 3 --tbptt-chunk 3 \
  --patch-low 256 --patch-high 384 --lr 5e-5 --tau 0.85 --rgb-weight 1.0
"$PYTHON_BIN" -m experiments.pht_tok.ordered_train --mode a1 --backend ld --base-weights "$PHT_WEIGHTS" \
  --init-ckpt "$CKPT/stage0/cvpr2026_video_ld.pth.tar" --out-dir "$CKPT/a1" \
  --layers 16 --k-ref 4 --num-mids 3 --steps 420 --batch-size 4 --cascade-units 16 --tbptt-chunk 4 \
  --patch-low 256 --patch-high 384 --lr 5e-5 --tau 0.85 --rgb-weight 1.0

# 4. 训练 A2（固定 lambda_q 对照, tau=0.0）与 A3（完整有序潜变量表示, tau=1.0）
"$PYTHON_BIN" -m experiments.pht_tok.ordered_train --mode a3 --backend hts --base-weights "$PHT_WEIGHTS" \
  --init-ckpt "$CKPT/a1/cvpr2026_video_hts.pth.tar" --out-dir "$CKPT/a3_stage2" \
  --layers 16 --k-ref 8 --num-mids 3 --w-ref 0.20 --w-full 0.60 --tau 1.0 \
  --steps 750 --batch-size 4 --cascade-units 3 --tbptt-chunk 2 --patch-low 256 --patch-high 512 --lr 3.5e-5 --rgb-weight 1.0
"$PYTHON_BIN" -m experiments.pht_tok.ordered_train --mode a3 --backend hts --base-weights "$PHT_WEIGHTS" \
  --init-ckpt "$CKPT/a3_stage2/cvpr2026_video_hts.pth.tar" --out-dir "$CKPT/a3" \
  --layers 16 --k-ref 8 --num-mids 3 --w-ref 0.14 --w-full 0.72 --tau 1.0 \
  --steps 260 --batch-size 4 --cascade-units 3 --tbptt-chunk 2 --patch-low 384 --patch-high 512 --lr 1.2e-5 --rgb-weight 1.0 --seed 2027
"$PYTHON_BIN" -m experiments.pht_tok.ordered_train --mode a3 --backend ld --base-weights "$PHT_WEIGHTS" \
  --init-ckpt "$CKPT/a1/cvpr2026_video_ld.pth.tar" --out-dir "$CKPT/a3" \
  --layers 16 --k-ref 10 --num-mids 3 --w-ref 0.20 --w-full 0.60 --tau 1.0 \
  --steps 750 --batch-size 4 --cascade-units 16 --tbptt-chunk 4 --patch-low 256 --patch-high 384 --lr 3.5e-5 --rgb-weight 1.0
"$PYTHON_BIN" -m experiments.pht_tok.ordered_train --mode a2 --backend hts --base-weights "$PHT_WEIGHTS" \
  --init-ckpt "$CKPT/a1/cvpr2026_video_hts.pth.tar" --out-dir "$CKPT/a2" \
  --layers 16 --k-ref 8 --num-mids 3 --w-ref 0.20 --w-full 0.60 --tau 0.0 \
  --steps 750 --batch-size 4 --cascade-units 3 --tbptt-chunk 2 --patch-low 256 --patch-high 512 --lr 3.5e-5 --rgb-weight 1.0
"$PYTHON_BIN" -m experiments.pht_tok.ordered_train --mode a2 --backend ld --base-weights "$PHT_WEIGHTS" \
  --init-ckpt "$CKPT/a1/cvpr2026_video_ld.pth.tar" --out-dir "$CKPT/a2" \
  --layers 16 --k-ref 10 --num-mids 3 --w-ref 0.20 --w-full 0.60 --tau 0.0 \
  --steps 750 --batch-size 4 --cascade-units 16 --tbptt-chunk 4 --patch-low 256 --patch-high 384 --lr 3.5e-5 --rgb-weight 1.0

# 5. 训练 A4（PHT-Tok-Perceptual，前缀衰减 LPIPS）
"$PYTHON_BIN" -m experiments.pht_tok.ordered_train --mode a4 --backend hts --base-weights "$PHT_WEIGHTS" \
  --init-ckpt "$CKPT/a3/cvpr2026_video_hts.pth.tar" --out-dir "$CKPT/a4" \
  --layers 16 --k-ref 8 --num-mids 3 --w-ref 0.20 --w-full 0.50 --tau 1.0 \
  --eta0 0.055 --eta-min-ratio 0.22 --eta-pow 1.1 --steps 450 --batch-size 4 --cascade-units 3 --tbptt-chunk 1 \
  --patch-low 256 --patch-high 384 --lr 4.5e-5 --rgb-weight 1.0
"$PYTHON_BIN" -m experiments.pht_tok.ordered_train --mode a4 --backend ld --base-weights "$PHT_WEIGHTS" \
  --init-ckpt "$CKPT/a3/cvpr2026_video_ld.pth.tar" --out-dir "$CKPT/a4" \
  --layers 16 --k-ref 10 --num-mids 3 --w-ref 0.20 --w-full 0.50 --tau 1.0 \
  --eta0 0.055 --eta-min-ratio 0.22 --eta-pow 1.1 --steps 450 --batch-size 4 --cascade-units 12 --tbptt-chunk 3 \
  --patch-low 256 --patch-high 384 --lr 4.5e-5 --rgb-weight 1.0

# 6. 运行完整 Validation + 工程门禁 + H100 吞吐 + 动态网络回放 + 图表 + 变异测试
"$PYTHON_BIN" -m experiments.pht_tok.ordered_validation --base-weights "$PHT_WEIGHTS" \
  --ckpt-root "$CKPT" --uvg "$PHT_UVG" --output "$PWD/results/pht_tok/ordered" --qps 16 32 48 63 --repetitions 3
"$PYTHON_BIN" -m experiments.pht_tok.ordered_figures --results "$PWD/results/pht_tok/ordered"
"$PYTHON_BIN" -m pytest -q
"$PYTHON_BIN" -m experiments.pht_tok.mutations --output "$PWD/results/pht_tok/ordered/quality/mutations_cpu.json"
"$PYTHON_BIN" -m experiments.pht_tok.mutations --gpu --output "$PWD/results/pht_tok/ordered/quality/mutations_gpu.json"
```
