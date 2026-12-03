# PHT-Tok

Progressive Hierarchical Tokenization for Real-Time Video Streaming uses ordered regions of the quantized DCVC-UF latent to encode each video unit once. The decoder processes newly arrived entropy records and anchors the next unit to a fixed reference prefix. Sender and receiver can vary the displayed prefix without changing the reference.

## Backends

| Model | Backend | Predicted frames per unit | Reference at 8 layers | Reference at 16 layers |
|---|---|---:|---:|---:|
| PHT-Tok-LD | `ld` | 1 | 5 | 10 |
| PHT-Tok-HT-S | `hts` | 8 | 4 | 8 |

Both backends default to eight layers. HT-S pads a short final coding unit and returns its valid frames. The input and reconstruction retain their spatial resolution.

## Install and run

Build the native extensions against the deployment PyTorch and CUDA ABI. Install the `pht-tok` wheel with the `cli` extra for video or image-sequence input. The wheel includes the pinned DCVC-UF Python runtime, the [weight manifest](pht_tok/manifest.json), and the [DREC specification](pht_tok/drec_spec_v1.json). [Build and deployment instructions](reproduction_commands.md#build-the-production-environment)

Place `cvpr2026_image.pth.tar` and either `pht_tok_ld.pth.tar` or `pht_tok_hts.pth.tar` in `weights/pht_tok/`. The runtime verifies their contents against the packaged manifest and derives the wire model ID in the same scan. The `drec` precision additionally requires a calibration entry for each checkpoint digest.

~~~sh
pht-tok --backend hts --checkpoint weights/pht_tok \
  --input /path/to/video.mp4 --qp 32 --output /path/to/access-units
~~~

~~~python
from pht_tok import PHTTok

sender = PHTTok("hts", "weights/pht_tok")
receiver = PHTTok("hts", "weights/pht_tok")

receiver.decode(sender.encode(rgb[:1], qp=32).data)
unit = sender.encode(rgb[1:9], qp=32)
end = unit.prefix_boundaries[sender.reference_layers - 1]
preview = receiver.decode(unit.data[:end])
full = receiver.decode(unit.data[end:], new_unit=False, offset=end)
~~~

Use `uint8` or floating-point RGB in [0, 1] with shape `T,3,H,W`. The default precision is `fp16`. Pass `precision="drec"` for the INT16 reference and entropy core. [Wire and application integration](experiments/pht_tok/architecture.md)

## Training and evaluation

~~~sh
python -m benchmarks train --backend ld --base-weights checkpoints --output weights/pht_tok
python -m benchmarks train --backend hts --base-weights checkpoints --output weights/pht_tok
python -m benchmarks seal --weights weights/pht_tok --base-weights checkpoints
~~~

Training resumes from the last completed internal phase. Sealing calibrates DREC on frozen Train holdouts and writes matching weight manifests. Evaluation reports Native DCVC-UF, Matched Native, PHT-Tok Full-only, and PHT-Tok Progressive. Dynamic replay adds the Oracle reference policy and records both deadline-penalized PSNR and the LPIPS of frames presented on time. [Experiment guide](experiments/pht_tok/README.md)

The original ablation artifacts and checkpoints ledger are versioned at `archive/pht-tok-ordered-final`. Current ledgers are generated under `results/pht_tok/`. [Reproduction commands](reproduction_commands.md)

## Sealed 1080p results

QP 32 on 174 Validation frames with all eight layers delivered. Equal-LPIPS rate and PSNR BD-Rate use official Native DCVC-UF as the reference.

| Model | Physical Mbps | Pooled PSNR (dB) | LPIPS-Alex | DISTS | PSNR BD-Rate | Equal-LPIPS rate |
|---|---:|---:|---:|---:|---:|---:|
| PHT-Tok-LD | 1.715 | 30.17 | 0.2320 | 0.1549 | +7.45% | −54.64% |
| PHT-Tok-HT-S | 1.403 | 27.84 | 0.2760 | 0.1761 | +4.73% | −62.50% |

On H100 at the same layer count, LD and HT-S reached 83.14 and 193.39 serial frames per second on UVG ShakeNDry. In five dynamic traces, the progressive policy lowered on-time LPIPS relative to Full-only while presenting fewer frames by their deadlines. [Acceptance report](results/pht_tok/final_report.md) · [Validation curves](results/pht_tok/validation_curves.csv) · [Dynamic replay](results/pht_tok/dynamic_network.csv)
