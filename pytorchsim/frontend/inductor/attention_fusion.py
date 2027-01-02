"""Which steps of an attention XLA computes again and which it writes, as TpuPriorityFusionQueue decides on a v6e: the
scores S, the differences D from their rows' maxima, the sums T of exp(D), and the product V of exp(D) / T with the
values. The cycles are its CostModel's (matmul_fusion.py), read from libtpu 0.0.54 and its log. Pure arithmetic."""

import math
from collections import Counter

from pytorchsim.frontend.inductor.matmul_fusion import CHUNK, LATENCY, SUBLANES, _longest, _transfer, ceildiv

LOOP_BUDGET = 1638
def _cycles(slots, count):
    """The cycles of `count` windows of `slots`: the first one's reads, all but one, and the last."""
    first = Counter({name: slots[name] for name in ("in", "in_bytes")})
    rest = Counter({name: n * (count - 1) for name, n in slots.items()})
    last = Counter({name: n for name, n in slots.items() if name not in first})
    return sum(map(_longest, (rest, first, last)))


class Attention:
    """[heads, rows, width] by [groups, keys, width], and its kernels: sizes in chunks of a head's, or a group's.
    shared: one matrix of keys whatever heads a window has. turned: the matmul can transpose the keys itself. swaps: the
    matmul rotates the keys, not the queries, over the batch."""

    def __init__(self, heads, groups, rows, keys, width, masked):
        self.groups, self.keys, self.width, self.masked = groups, keys, width, masked
        self.repeats = heads // groups
        self.batch = (groups, self.repeats) if groups > 1 and self.repeats > 1 else (heads,)
        self.shared = groups == 1 and self.repeats > 1
        size = lambda m, n: ceildiv(m, SUBLANES) * ceildiv(n, CHUNK)
        least = lambda m, n: min(size(m, n), size(n, m))
        over = size(rows, keys) <= size(keys, rows)
        self.down, self.lanes = (ceildiv(rows if over else keys, SUBLANES), ceildiv(keys if over else rows, CHUNK))
        self.sums = ceildiv(rows, CHUNK)
        self.scores = self.down * self.lanes
        self.query, self.key = least(rows, width), least(keys, width)
        self.swaps = bool(heads % SUBLANES and SUBLANES % heads and rows % CHUNK == width % CHUNK == 0)
        turns = size(keys, width) <= size(width, keys)
        self.turned = (SUBLANES % groups == 0 or groups % SUBLANES == 0) and turns

    def difference(self):
        """The cycles of the loop D is at first, which reads the scores and their maxima, in windows of
        LOOP_BUDGET chunks, a fifth of the memory (a022a70)."""
        inner = self.scores * math.prod(self.batch[1:])
        heads = min(self.batch[0], max(1, LOOP_BUDGET // inner))
        x = heads * inner
        return _cycles(Counter({"in": LATENCY, "in_bytes": 2 * _transfer(x, 2), "out": LATENCY,
                                "out_bytes": _transfer(x, 2), "alu1": x, "alu": 3 * x}), ceildiv(self.batch[0], heads))
