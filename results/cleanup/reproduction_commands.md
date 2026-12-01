# Zero-update cleanup acceptance

Use the build, asset and dependency pins in the [project reproduction commands](../../reproduction_commands.md). Create a separate worktree at the archive tag for the baseline. Build the dual extension in both trees using the same compiler, PyTorch, CUDA and CUTLASS. The archived build uses its independent entropy command.

~~~sh
git worktree add --detach /path/to/pht-baseline archive/pht-tok-ordered-pre-cleanup
(cd /path/to/pht-baseline && bash experiments/pht_tok/native/build.sh dual)
(cd /path/to/pht-baseline && bash experiments/pht_tok/native/build_entropy.sh dual)
bash experiments/pht_tok/native/build.sh dual
~~~

Set the recovered asset directories explicitly. Run fixtures and the gradient probe in separate processes for each worktree.

~~~sh
export BASE=/path/to/pht-baseline
export CURRENT="$PWD"
export BASE_SITE="$BASE/.build/pht-tok/dual/site"
export CURRENT_SITE="$CURRENT/.build/pht-tok/dual/site"
export EVIDENCE="$CURRENT/.build/cleanup"
export CKPT=/path/to/verified/bundles
export PHT_WEIGHTS="$CKPT/official"
export ADAPTOK_OFFICIAL_CHECKPOINT=/path/to/verified/adaptok/checkpoint
export PHT_UVG="$CP_ADAPTOK_DATA_ROOT/uvg/ShakeNDry_1920x1080_120fps_420_8bit_YUV.yuv"
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
export PYTORCH_ALLOC_CONF=expandable_segments:True

(
  cd "$BASE"
  export PYTHONPATH="$BASE_SITE:$BASE"
  python "$CURRENT/scripts/pht_tok_acceptance.py" fixtures --checkpoints "$CKPT" --uvg "$PHT_UVG" \
    --output "$EVIDENCE/before-fixtures"
  python "$CURRENT/scripts/pht_tok_acceptance.py" training --checkpoints "$CKPT" \
    --output "$EVIDENCE/before-training"
)
export PYTHONPATH="$CURRENT_SITE:$CURRENT"
python scripts/pht_tok_acceptance.py fixtures --checkpoints "$CKPT" --uvg "$PHT_UVG" \
  --output "$EVIDENCE/after-fixtures"
python scripts/pht_tok_acceptance.py training --checkpoints "$CKPT" --output "$EVIDENCE/after-training"
diff -qr "$EVIDENCE/before-fixtures" "$EVIDENCE/after-fixtures"
cmp "$EVIDENCE/before-training/training.json" "$EVIDENCE/after-training/training.json"

python scripts/pht_tok_paired_runtime.py --before "$BASE" --before-site "$BASE_SITE" \
  --after "$CURRENT" --after-site "$CURRENT_SITE" --checkpoints "$CKPT" --uvg "$PHT_UVG" \
  --lock /tmp/cp-adaptok-h100.lock --pairs 5 --repetitions 3 --output "$EVIDENCE/h100-pairs"
~~~

The paired harness monitors compute processes and discards competing runs. It reports medians, paired median ratios and MAD. The memory comparison measures peak CUDA bytes allocated during each case. The tail-latency check uses a one-sided paired test for increases beyond 3%.

For the frozen replay use the published timing CSV. Compare per-unit fields from the resulting JSON with the published 7,000-unit ledger, and check aggregate rows against the raw CSV.

~~~sh
python -m benchmarks network --base-weights "$PHT_WEIGHTS" --ckpt-root "$CKPT" \
  --timings results/pht_tok/ordered/throughput_ordered.csv --output "$EVIDENCE/after-network"
python -m benchmarks evaluate --base-weights "$PHT_WEIGHTS" --ckpt-root "$CKPT" --qps 16 32 48 63 \
  --engineering --output "$EVIDENCE/after-rd"

export STOCK_SITE="$CURRENT/.build/pht-tok/official/site"
bash experiments/pht_tok/native/build.sh official
PYTHONPATH="$STOCK_SITE:$CURRENT" python -m benchmarks evaluate --official-control \
  --base-weights "$PHT_WEIGHTS" --qps 32 --output "$EVIDENCE/official-control"
python -m benchmarks evaluate --official-control --base-weights "$PHT_WEIGHTS" \
  --qps 32 --output "$EVIDENCE/dual-control"
cmp "$EVIDENCE/official-control/native_stock_wire.json" "$EVIDENCE/dual-control/native_stock_wire.json"
python -m benchmarks compare validation --checkpoint "$ADAPTOK_OFFICIAL_CHECKPOINT" \
  --output "$EVIDENCE/adaptok-validation"

ruff check .
mypy
mypy scripts/pht_tok_acceptance.py scripts/pht_tok_paired_runtime.py
python -m pytest -q
python -m benchmarks mutations --output "$EVIDENCE/mutations-cpu.json"
python -m benchmarks mutations --gpu --output "$EVIDENCE/mutations-gpu.json"
(cd results/pht_tok/ordered && sha256sum -c SHA256SUMS)
(cd results/cleanup && sha256sum -c SHA256SUMS)
~~~

The historical HT-S four-layer A0 remains reproducible in the archive worktree with its dual extension and its original evaluator.

~~~sh
cd "$BASE"
export PYTHONPATH="$BASE_SITE:$BASE"
python -m experiments.pht_tok.ablation_eval eval --base-weights "$PHT_WEIGHTS" --weights "$PHT_WEIGHTS" \
  --label a0_pht1 --backend hts --layers 4 --k-ref 2 --split validation --qps 16 32 48 63 \
  --out-dir "$EVIDENCE/archive-a0"
~~~
