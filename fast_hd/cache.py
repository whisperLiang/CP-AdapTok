"""An encoder-owned history of projected, retained quantized tokens."""

from collections import deque

from .attention import KV, concatenate_kv


class StreamingKVCache:
    def __init__(self, max_window_blocks: int = 4):
        if type(max_window_blocks) is not int or max_window_blocks < 1:
            raise ValueError("max_window_blocks must be a positive integer")
        self._blocks: deque[KV] = deque(maxlen=max_window_blocks)

    def __len__(self) -> int:
        return len(self._blocks)

    @property
    def num_tokens(self) -> int:
        return sum(k.size(-2) for k, _ in self._blocks)

    def append(self, kv: KV) -> None:
        self._blocks.append(kv)

    def read(self) -> KV | None:
        return concatenate_kv(tuple(self._blocks)) if self._blocks else None

    def clear(self) -> None:
        self._blocks.clear()
