# PHT-Tok architecture

`CodecConfig` resolves backend, partition size and reference cut. `PHTTok` converts RGB, manages independent native endpoints and returns immutable byte boundaries. It supports explicit checkpoint directories and verifies the published bundle when a profile is selected.

A prediction unit uses the official DCVC-UF encoder, hyperprior, spatial prior and native quantized symbols. `Layout` orders each native mask by dyadic channel bands within its 64-channel quadrant. The native `PartitionPlan` and signed rANS bank pack a hyperprior record followed by 8 or 16 independent records. The decoder processes complete records as they arrive and can keep rendering later prefixes after committing the reference once.

| Record | LD | HT-S |
|---|---:|---:|
| PHT2 8 stages | 4 | 6 |
| PHT2 16 stages | 7 | 8 |
| Independent I-frame | 5 (PHT2) | 3 (original PHT1 refresh marker) |

The wire preserves the 32-byte header, its 4-byte CRC, each record's length and CRC, and the checkpoint-dependent model ID rule. PHT2 CRCs include the record index. Unused prediction IDs 1 and 2 are retired. The HT-S refresh marker and model identifier salt are kept for existing streams.

A complete I-frame can establish or refresh a peer's reference. A prediction header identifies the required parent chunk, reference version, geometry and cut. Receiver and sender commit the same reference at the negotiated prefix, with optional display refinement above and below that cut. A receiver that missed the reference needs an independent refresh before resuming. The code exercises loss recovery, arbitrary fragment boundaries and duplicate fragments at a known offset.

Reference equivalence is defined at zero tolerance for the same software and GPU. HT-S encodes one jointly available chunk of up to eight frames. The experiment path uses the same production codec for A0–A4. The profiles select weights, and the training objectives stay in the experiment package.

## Downstream

AdaptiveTokStream's checked-out submodule pins `73946752f8f8b6fe2c93a9954faa7140c1e3c458`. Its production adapter uses explicit 8/16-stage modes and fixed reference cuts. Private imports used by that checkout are `PHTTok._mode`, `centered_yuv`, `official_settings`, `PHTEncoder`, `PHTDecoder`, `ChunkHeader` and `NativeEntropy.y_tables/z_tables`. The checkpoint manifest and native CUDA patch paths are stable.

When bumping the pin, take `Source`, `load_cohort_sources("calibration")` and `Quality` from `experiments.pht_tok.replay`. Take `evaluate_progressive_method` and `summarize_evaluation` from `experiments.pht_tok.evaluate`. Set `layers` and `reference_layers` explicitly for reproducibility. PHT1 prediction or PRECISION reproduction requires the archive tag.
