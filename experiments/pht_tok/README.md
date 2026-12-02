# PHT-Tok experiments

Run `python -m benchmarks` from the research checkout after building the pinned extensions with `native/build.sh`. Experiments and official DCVC-UF comparisons use the same native adapter as production. Use the separate [production install](../../README.md#production) for deployment.

| Command | Operation | Input role |
|---|---|---|
| `train --mode stage0` | Fold the quadrant-preserving importance permutation into official weights | Train fit clips |
| `train --mode a1/a2/a3/a4` | Reproduce the frozen initialization, prefix losses, cascade and TBPTT | Train excluding the Calibration holdout |
| `evaluate` | Native and progressive RD, per-unit metrics and physical bytes | Validation or Calibration |
| `evaluate --ablation` | Include A0, Stage 0, A1, A2 and the exploratory A4 L16 sweep | Validation or Calibration |
| `runtime` | Full and incremental synchronized CUDA measurements | 129-frame UVG ShakeNDry |
| `network` | Five traces with native dynamic QP, fixed reference delivery and Oracle | Calibration rate models and Validation replay |
| `compare validation` | Official AdapTok fixed-budget native RGB quality | Validation |
| `compare calibration` | Match fixed-width AdapTok rates to physical PHT-Tok bytes | Calibration only |
| `figures` | Regenerate PDF, PNG or SVG from experiment ledgers | Existing results |
| `mutations` | Directed CPU or GPU mutations in disposable directories | Synthetic test inputs |

Research readers verify the frozen Train, Calibration and Validation identities. They reject Test paths and copied Test frame content before decoding. The archived training manifest records A1–A4 provenance. Runtime checksum validation uses the bundled production profiles.

The retained Validation JSON per configuration contains the curves, byte totals, equal-quality extra rates and adjacent-prefix reversals. Run `evaluate --engineering` for the independent receive, random budgets and full-reference native checks. Fresh runs also emit per-unit frame metrics. Calibration comparisons use the [official 64-point RD table](../../results/dcvc_uf/native_rd.csv). Validation BD-Rate integrates only the measured shared quality interval.

The [full commands](../../reproduction_commands.md) distinguish evaluation and training. For four-stage A0, PRECISION and the original visual comparisons, check out `archive/pht-tok-ordered-pre-cleanup`. The historical executable and evidence remain available at that revision.
