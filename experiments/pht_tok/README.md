# PHT-Tok experiments

`python -m benchmarks` dispatches training, sealing, measurement and figure generation. [Commands and dependencies](../../reproduction_commands.md)

- `train` ranks channels on six frozen fit clips, warms the decoder and prefix modulator, jointly optimizes reference-anchored rate–distortion, and fine-tunes the decoder with prefix-decayed LPIPS. HT-S also runs the high-resolution joint refinement. Each completed phase has a hash-verified checkpoint and receipt.
- `seal` uses 17 frames from each frozen Train holdout at QPs 0, 16, 32, 48, and 63. It calibrates the official I-frame checkpoint, both trained backends and both original DCVC-UF video backends.
- `evaluate` uses 174 native Validation frames and reports physical bytes, pooled PSNR, LPIPS-Alex, DISTS, and MS-SSIM. The engineering gate independently decodes each legal prefix and checks fragmented arrival, budget changes, full native symbols and reference state.
- `runtime` measures 129 frames of the frozen UVG ShakeNDry input. Steady-state throughput uses frames 33–128. The suite also records per-prefix render latency and peak allocated GPU memory.
- `paired-runtime` alternates the archived and current codecs on the same checkpoint bytes and measures median H100 throughput and memory ratios.
- `network` replays the frozen bandwidth traces with causal rate estimates and a 500 ms playout budget. Full-only sends whole units. Progressive and Oracle can send prefixes while preserving the negotiated reference. The playout score assigns −20 dB to a missing frame and reports LPIPS over on-time frames.
- `compare` evaluates released AdapTok on Validation and matches its fixed-width token rate on Calibration to the closest measured physical bitrate.
- `drec-verify` checks CUDA operators against CPU integer arithmetic and independent sealed-model peers for exact wire bytes, entropy symbols, and references.
- `figures` reads the measured protocol ledgers and can also render the matched-rate visual comparisons.

Frozen Test content stays sealed. Training and calibration receipts record the split and frame counts for each run.
