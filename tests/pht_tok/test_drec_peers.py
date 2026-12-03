"""DREC peers can initialize and use independent graphs in the same process."""

import os
from pathlib import Path

import pytest
import torch

from experiments.pht_tok.drec.verify import verify_stream
from third_party.DCVC.src.utils.common import set_torch_env


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ("ld", "hts"))
def test_drec_graph_remains_valid_after_another_peer_initializes(backend):
    weights = os.environ.get("PHT_SEALED_WEIGHTS")
    if not weights or not torch.cuda.is_available():
        pytest.skip("requires the sealed PHT-Tok bundle and dual CUDA extension")
    set_torch_env()
    video = torch.randint(0, 256, (19, 3, 80, 96), dtype=torch.uint8,
                          generator=torch.Generator().manual_seed(2026))
    report = verify_stream(Path(weights), backend, video, layers=8, qp=32)
    assert report["references_match"] and report["symbols_match"]
