# PHT-Tok

PHT-Tok uses ordered regions of the quantized DCVC-UF latent to encode a video unit once and progressively reconstruct it from real byte prefixes. The decoder processes newly arrived entropy records and anchors the next unit to a fixed, negotiated prefix. Independent CUDA sender and receiver instances can switch display budgets without changing that reference.

## Production

### Backends and weights

| Backend | Coded prediction unit | PSNR profile (A3) | Perceptual profile (A4) |
|---|---:|---:|---:|
| LD | 1 frame | 8 stages, reference 5 | 8 stages, reference 5 |
| HT-S | 8 frames | 16 stages, reference 8 | 8 stages, reference 4 |

Both backends support 8 and 16 stages. The 16-stage reference is 10 for LD and 8 for HT-S. The 16-stage A4 runs remain exploratory. Native 1920×1080 inputs have no spatial resizing. HT-S may pad the final unit and return its valid frames only.

### Install and build

Build from a Git checkout with the pinned DCVC submodule. Use the reference CUDA toolkit, CUTLASS checkout and PyTorch wheel in the [reproduction commands](reproduction_commands.md).

~~~sh
git submodule update --init third_party/DCVC
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r native/requirements.txt
python -m pip install '.[cli]'
export CUDA_HOME=/path/to/cuda-13.0
export CUTLASS_HOME=/path/to/pinned/cutlass
bash native/build.sh dual
export PYTHONPATH="$PWD/.build/pht-tok/dual/site"
~~~

For an independent deployment, install the Python wheel and place the extensions from the matching build's `dual/site` in the deployment environment's site-packages. The wheel includes the pinned DCVC Python runtime and the [production profile checksums](pht_tok/profiles.json). Use the `cli` extra for image sequences and video containers. See the [wheel and clean-build commands](reproduction_commands.md#build-the-production-environment).

Put the official `cvpr2026_image.pth.tar` and the selected `cvpr2026_video_ld.pth.tar` or `cvpr2026_video_hts.pth.tar` in the same directory. Point `psnr` at the A3 bundle or `perceptual` at A4. The runtime verifies both files and computes the original model ID in one scan. For an explicit research or official bundle, omit the profile.

~~~sh
python -m pht_tok --backend ld --profile psnr --layers 8 --reference-layers 5 \
  --checkpoint /path/to/a3 --input /path/to/video.mp4 --qp 32 --device cuda \
  --output .build/pht-tok/demo
~~~

~~~python
from pht_tok import PHTTok

sender = PHTTok(backend="hts", mode="progressive", precision="drec", profile="psnr", layers=16, reference_layers=8, checkpoint="/path/to/a3")
receiver = PHTTok(backend="hts", mode="progressive", precision="drec", profile="psnr", layers=16, reference_layers=8, checkpoint="/path/to/a3")

receiver.decode(sender.encode(rgb[:1], qp=32).data)
chunk = sender.encode(rgb[1:9], qp=32)
end = chunk.prefix_boundaries[sender.reference_layers - 1]
preview = receiver.decode(chunk.data[:end])
full = receiver.decode(chunk.data[end:], new_unit=False, offset=end)
~~~

`rgb` has shape `T,3,H,W`. Use `uint8` or floating point RGB in [0, 1]. `mode` selects `"progressive"` (PHT2) or `"native"` (DCVC-UF NAL); `precision` selects `"fp16"` or deterministic cross-GPU `"drec"` (INT16 fixed-point reference & entropy core). Native DCVC-UF CLI control uses `--mode native` with `--profile official` (or `psnr`/`perceptual` for matched controls).

## Research

- Stage 0 and A1–A4 use `python -m benchmarks train`. The six production evaluation configurations share `evaluate`, `runtime`, `network`, `compare` and `figures`. [Experiment guide](experiments/pht_tok/README.md)
- Published full PSNR BD-Rate on 174 native Validation frames was −0.25% and −0.04% for A3 HT-S L8/L16, +1.56% and +2.58% for A3 LD L8/L16, and +4.14% / +6.12% for A4 HT-S / LD L8. [Published A0–A4 evidence](results/pht_tok/ordered/final_report.md)
- The cleanup report records the same-host byte, reconstruction, reference, rate–distortion and timing gates. [Cleanup acceptance](results/cleanup/final_report.md)

Research inputs are selected from the frozen Train fit, Calibration holdout and Validation manifests. Test paths and frame identities are sealed by the research readers before pixel decoding. Rate–distortion, dynamic replay and figure generation run from the research checkout. [Reproduction commands](reproduction_commands.md#zero-update-evaluation)

## Compatibility

The PHT2 mode values and the original HT-S PHT1 I-frame marker remain valid. The decoder accepts incremental fragments at their original offsets and commits the negotiated reference prefix before using it for prediction. Same-host reference equivalence was measured at zero tolerance on the pinned stack. Cross-GPU floating-point equivalence depends on the native runtime and remains outside that guarantee. The AdaptiveTokStream pin migration uses `pht_tok.native`, the packaged profile API and `native/build.sh`. [Wire and downstream contract](experiments/pht_tok/architecture.md)
