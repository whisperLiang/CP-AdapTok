# PHT-Tok

PHT-Tok uses ordered regions of the quantized DCVC-UF latent to encode a video unit once and progressively reconstruct it from real byte prefixes. The decoder processes newly arrived entropy records and anchors the next unit to a fixed, negotiated prefix. Independent CUDA sender and receiver instances can switch display budgets without changing that reference.

## Backends and weights

| Backend | Coded prediction unit | PSNR profile (A3) | Perceptual profile (A4) |
|---|---:|---:|---:|
| LD | 1 frame | 8 stages, reference 5 | 8 stages, reference 5 |
| HT-S | 8 frames | 16 stages, reference 8 | 8 stages, reference 4 |

Both backends support 8 and 16 stages. The 16-stage reference is 10 for LD and 8 for HT-S. The 16-stage A4 runs remain exploratory. Native 1920×1080 inputs have no spatial resizing. HT-S may pad the final unit and return its valid frames only.

## Install and build

Use a Git checkout with recursive submodules. Install the pinned PyTorch, CUDA, CUTLASS and Python dependencies listed in the [reproduction commands](reproduction_commands.md). The editable installation resolves the pinned upstream sources, checkpoint manifest and dataset locks from the checkout.

~~~sh
git submodule update --init --recursive
python -m pip install -e '.[dev,eval]'
bash experiments/pht_tok/native/build.sh dual
export PYTHONPATH="$PWD/.build/pht-tok/dual/site:$PWD"
~~~

Use the published image checkpoint and the selected backend checkpoint in the same directory. The [checkpoint manifest](results/pht_tok/ordered/checkpoint_manifest.json) records the SHA256 values for A3 and A4. Setting a profile verifies both files. The API also accepts an explicit bundle without a profile for official-weight controls and research checkpoints.

~~~sh
python -m pht_tok --backend ld --profile psnr --layers 8 --reference-layers 5 \
  --checkpoint /path/to/a3 --input /path/to/video.mp4 --qp 32 --device cuda \
  --output .build/pht-tok/demo
~~~

~~~python
from pht_tok import PHTTok

sender = PHTTok(backend="hts", profile="psnr", checkpoint="/path/to/a3")
receiver = PHTTok(backend="hts", profile="psnr", checkpoint="/path/to/a3")

receiver.decode(sender.encode(rgb[:1], qp=32).data)
chunk = sender.encode(rgb[1:9], qp=32)
end = chunk.prefix_boundaries[sender.reference_layers - 1]
preview = receiver.decode(chunk.data[:end])
full = receiver.decode(chunk.data[end:], new_unit=False, offset=end)
~~~

`rgb` has shape `T,3,H,W`. Use `uint8` or floating point RGB in [0, 1]. Native DCVC-UF CLI control uses `--mode native` with official weights.

## Reproduce and inspect

- Stage 0 and A1–A4 use `python -m benchmarks train`. The six production evaluation configurations share `evaluate`, `runtime`, `network`, `compare` and `figures`. [Experiment guide](experiments/pht_tok/README.md)
- Published full PSNR BD-Rate on 174 native Validation frames was −0.25% and −0.04% for A3 HT-S L8/L16, +1.56% and +2.58% for A3 LD L8/L16, and +4.14% / +6.12% for A4 HT-S / LD L8. [Published A0–A4 evidence](results/pht_tok/ordered/final_report.md)
- The cleanup report records the same-host byte, reconstruction, reference, rate–distortion and timing gates. [Cleanup acceptance](results/cleanup/final_report.md)

Reference consistency was evaluated on the same hardware and software stack. Some adjacent display stages have local quality reversals. AdapTok comparisons use fixed-width token accounting. Dynamic results come from packet-level replay of five traces with a 500 ms playout buffer. Test pixels remain sealed. [Codec and wire contract](experiments/pht_tok/architecture.md)
