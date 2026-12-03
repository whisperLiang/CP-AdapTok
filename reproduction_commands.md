# PHT-Tok reproduction

## Build the production environment

Use Python 3.12, PyTorch 2.9.1 with its matching CUDA ABI, and the DCVC and CUTLASS revisions in [native/dependencies.json](native/dependencies.json). Set `CUDA_HOME` and `CUTLASS_HOME` to the corresponding toolchain and source checkout.

~~~sh
git submodule update --init --recursive
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r native/requirements.txt
python -m pip install -e '.[cli,train,eval,dev]'
export PHT_BUILD_ROOT="$PWD/.build/pht-tok"
bash native/build.sh dual
export PYTHONPATH="$PHT_BUILD_ROOT/dual/site:$PWD"
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
export PYTORCH_ALLOC_CONF=expandable_segments:True
~~~

For CPU-only verification, install the CPU PyTorch variant, run `bash native/build.sh cpu`, and select `$PHT_BUILD_ROOT/cpu/site` on `PYTHONPATH`. The `official` build is available for original DCVC-UF comparisons.

For an independent deployment, build the wheel and install it with the `cli` extra in an environment with the matched PyTorch. Copy the `dual/site` shared libraries into that environment's site-packages. Run the CLI from the deployment directory with the exported weight files.

~~~sh
python -m pip wheel --no-deps --wheel-dir "$PHT_BUILD_ROOT/dist" .
python -m pip install "$PHT_BUILD_ROOT/dist/pht_tok-1.0.0-py3-none-any.whl[cli]"
pht-tok --backend hts --checkpoint /path/to/weights/pht_tok \
  --input /path/to/video.mp4 --qp 32 --frames 9 --output /path/to/access-units
~~~

## Train and seal

Prepare the frozen data referenced by `configs/sequence_manifest.json`. Set `CP_ADAPTOK_DATA_ROOT` when it is outside `data/`. Put the three pinned official checkpoints in `checkpoints/`.

~~~sh
python -m benchmarks train --backend ld --base-weights checkpoints --output weights/pht_tok
python -m benchmarks train --backend hts --base-weights checkpoints --output weights/pht_tok
python -m benchmarks seal --weights weights/pht_tok --base-weights checkpoints
~~~

The default training workspace is `.build/pht-tok/train`. Rerun the same command after interruption to reuse completed phase checkpoints. `--work-dir`, `--seed`, `--num-workers`, and `--log-every` control the training environment. Sealing publishes the DREC specification and byte-identical package and bundle manifests.

## Measure the sealed model

~~~sh
export WEIGHTS="$PWD/weights/pht_tok"
export OUT="$PWD/results/pht_tok"
export UVG="$PWD/data/uvg/ShakeNDry_1920x1080_120fps_420_8bit_YUV.yuv"

python -m benchmarks evaluate --weights "$WEIGHTS" --base-weights checkpoints --output "$OUT" --engineering
python -m benchmarks runtime --weights "$WEIGHTS" --base-weights checkpoints --uvg "$UVG" --output "$OUT"
python -m benchmarks paired-runtime --weights "$WEIGHTS" --uvg "$UVG" --output "$OUT/paired_runtime.json"
python -m benchmarks network --weights "$WEIGHTS" --base-weights checkpoints \
  --timings "$OUT/throughput.csv" --output "$OUT"
python -m benchmarks drec-verify --weights "$WEIGHTS" --output "$OUT/drec_verification.json"
python -m benchmarks figures --results "$OUT" --output "$OUT/figures"
~~~

Use `--layers 16` and a separate output directory to measure the finer layer configuration. The reference layers are selected from the backend geometry. The deployment probe accepts a native-resolution RGB array in `T,3,H,W` order and produces a ledger of fragmented decode, independent I-frame recovery and loaded modules.

~~~sh
strace -f -e trace=file -o deployment.strace \
  python /path/to/pht_tok_deployment.py --weights "$WEIGHTS" \
  --rgb /path/to/frames.npy --output deployment.json
~~~

For the combined AdapTok comparison, install the released tokenizer's imports in the PHT-Tok environment. Keep the same PyTorch and CUDA ABI used to build the native extensions. Set `ADAPTOK_DIR` to the checkpoint directory containing the verified configuration and weights.

~~~sh
python -m pip install timm==1.0.15 transformers==4.50.0 huggingface-hub==0.30.2 \
  safetensors==0.5.3 einops==0.8.2 easydict==1.14 decord==0.6.0 \
  pandas==2.3.3 requests tensorboard pulp==3.3.2
python -m benchmarks compare validation --checkpoint "$ADAPTOK_DIR" --output "$OUT/adaptok-validation"
python -m benchmarks compare calibration --checkpoint "$ADAPTOK_DIR" --base-weights checkpoints \
  --weights "$WEIGHTS" --output "$OUT/adaptok-calibration"
python -m benchmarks figures --results "$OUT" --visuals "$OUT/adaptok-calibration" --output "$OUT/figures"
~~~

## Check the implementation

~~~sh
python -m pytest -q -m 'not gpu'
PHT_WEIGHTS="$PWD/checkpoints" python -m pytest -q -m gpu tests/pht_tok tests/dcvc_uf
python -m benchmarks drec-verify --ops
ruff check .
mypy
~~~

The external AdapTok integration test takes `ADAPTOK_OFFICIAL_CHECKPOINT` and `ADAPTOK_OFFICIAL_VIDEO`. The directed mutation suite can be run through `python -m benchmarks mutations --help`.
