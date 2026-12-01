"""CUDA-synchronized wall measurements and latency percentiles."""

from time import perf_counter
from typing import Any

import torch


def timed(call, *args: Any):
    torch.cuda.synchronize()
    begin = perf_counter()
    result = call(*args)
    torch.cuda.synchronize()
    return result, (perf_counter() - begin) * 1000


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def measured(call, device):
    synchronize(device)
    cuda = torch.device(device).type == "cuda"
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)] if cuda else None
    begin = perf_counter()
    if cuda:
        events[0].record()
    value = call()
    if cuda:
        events[1].record()
    synchronize(device)
    wall_ms = (perf_counter() - begin) * 1000
    return value, {"wall_ms": wall_ms, "cuda_ms": events[0].elapsed_time(events[1]) if cuda else None}
