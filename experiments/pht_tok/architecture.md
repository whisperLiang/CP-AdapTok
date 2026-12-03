# PHT-Tok wire and integration contract

An encoder accepts one RGB I frame followed by prediction units of up to one LD frame or eight HT-S frames. Each prediction unit has one hyperprior and independently framed entropy records for its ordered latent groups. The fixed prefix boundaries count complete records in physical bytes. PHT2 carries both prediction backends and LD refreshes. HT-S refreshes retain the PHT1 marker.

The `Chunk` header identifies the backend, layer count, reference position, frame geometry, model and parent unit. Its model identity derives from the image and video checkpoint bytes, the backend and skip threshold. DREC additionally incorporates the calibration specification hash. Both peers must use the same precision and sealed bundle.

Call `decode(data, new_unit=True, offset=0)` to start a unit. Append fragments using `new_unit=False` and their original offsets. A fragment that ends inside a record leaves the display stage unchanged. When the reference prefix arrives, the decoder commits the reference once. Further records improve display while the committed reference stays fixed. A receiver missing a parent can resume on an independent I frame.

The installed runtime uses `pht_tok`, the DCVC runtime shipped with the wheel, and the compiled native extensions. `pht_tok.native` supplies network loading, I-frame coding and original NAL I/O. Research control paths choose official or matched weights in the benchmark layer.

AdaptiveTokStream can forward `Chunk.data` and `Chunk.prefix_boundaries` through its transport and append received fragments through the same public decode call. Configure `ld` or `hts`, the weights directory, the precision and the negotiated layer budget.
