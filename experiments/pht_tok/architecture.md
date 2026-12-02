# PHT-Tok architecture

`CodecConfig` resolves backend, partition size and reference cut. `PHTTok` converts RGB, manages independent native endpoints and returns immutable byte boundaries. It supports explicit checkpoint directories and verifies the published bundle when a profile is selected.

## Runtime and research boundaries

`pht_tok.native.adapter` owns the pinned DCVC-UF model loading, color conversion, I-frame operations, reference installation and native P-frame calls. `pht_tok.native.wire` owns native NAL parsing and writing. `pht_tok.native.units` plans native access units. The stock reference harness shares the NAL reader and invokes Microsoft's independent entry point for its control. `pht_tok.official_adapter` handles progressive latent analysis, synthesis and reference snapshots on the same native models.

The `native/` build scripts read `native/dependencies.json` and apply the same ordered patches to a copy of the official extension sources. The CUDA call-count shim belongs to the experiment tooling. The Python wheel contains the codec, `pht_tok/profiles.json` and the pinned DCVC Python runtime. Profile verification updates the original salted model identifier and the per-file SHA256 from the same sequential reads. PyTorch loads each endpoint's model separately when needed.

Training, evaluation, official baselines and replay import the runtime. Research readers handle the dataset manifests and enforce the Test seal. The archived checkpoint manifest records how the weights were obtained.

## Wire and reference state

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

The audited AdaptiveTokStream worktree pins Ordered CP-AdapTok at `73946752f8f8b6fe2c93a9954faa7140c1e3c458` and Native DCVC at the CP-AdapTok main pin. When moving Ordered to this branch, update its gitlink and runtime pin together. Import `NativeNetworks` from `pht_tok.native.adapter`. Use `pht_tok.config.resolve_checkpoint` and `profile_hashes` with `psnr` for A3 or `perceptual` for A4. Build the Ordered environment via `native/build.sh dual` and the stock environment via `native/build.sh official`. The Native DCVC consumer on the original main pin uses that revision's baseline paths.

The production API and the probed private interfaces remain available. These include `PHTTok._mode`, `centered_yuv`, `official_settings`, `PHTEncoder`, `PHTDecoder`, `ChunkHeader` and `NativeEntropy.y_tables/z_tables`. Standalone native NAL and unit types are in `pht_tok.native.wire` and `pht_tok.native.units`.

For downstream research, import `Source`, `load_cohort_sources("calibration")` and `Quality` from `experiments.pht_tok.replay`, and `evaluate_progressive_method` and `summarize_evaluation` from `experiments.pht_tok.evaluate`. Specify layers and reference cuts explicitly in comparisons. The archive tag retains PHT1 prediction and PRECISION reproduction.
