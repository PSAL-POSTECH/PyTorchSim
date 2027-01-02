"""Which steps of an attention XLA computes again and which it writes, as TpuPriorityFusionQueue decides on a v6e: the
scores S, the differences D from their rows' maxima, the sums T of exp(D), and the product V of exp(D) / T with the
values. The cycles are its CostModel's (matmul_fusion.py), read from libtpu 0.0.54 and its log. Pure arithmetic."""

import math
from collections import Counter

from pytorchsim.frontend.inductor.matmul_fusion import (
    BUDGET, CHUNK, GRANULE_COST, LATENCY, SUBLANES, _longest, _transfer, ceildiv)

LOOP_BUDGET = 1638
SCORE = 2 * CHUNK * SUBLANES * 4 / 2 / 32 * GRANULE_COST
SELECT = SCORE - 4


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

    def _window(self, held, area, kept=0, widens=False):
        """The heads (ComputeWindow a020960) of a window that holds held(heads read, heads written) chunks, `area` a
        head read or written and `kept` of what the outermost dimension steps by: the innermost dimension first."""
        read, made = [1] * len(self.batch), [1] * len(self.batch)
        room = lambda left: max(0, left - math.ceil(held(read, made)))
        left = room(BUDGET)
        for i in reversed(range(len(self.batch))):
            of = area * math.prod(read[i + 1:])
            step = of + (area * math.prod(made[i + 1:]) if widens else kept * (i == 0 and not self.shared))
            more = min(left // (i + 1) // step, self.batch[i] - 1)
            read[i], made[i], left = read[i] + more, made[i] + more, left - more * step
            if widens:
                read[i] = min(self.batch[i], read[i] + min(1, left // of))
            left = room(left)
        return read, made, math.prod(map(ceildiv, self.batch, made))

    def _groups(self, heads):
        return 1 if self.shared else heads[0]

    def _twice(self, heads):
        return 1 if tuple(heads) == self.batch else 2

    def _operands(self, heads, turns):
        """The chunks a window of the scores' matmul holds of its operands; turns: it transposes the keys itself, and
        holds them as they come, [keys, groups, width], too."""
        query, key, twice = math.prod(heads) * self.query, self._groups(heads) * self.key, self._twice(heads)
        if not turns:
            return twice * (query + key)
        return twice * (query + self.keys * ceildiv(self.groups, SUBLANES) * ceildiv(self.width, CHUNK)) + key

    def _matmul(self, heads, turns):
        """The slots of the scores' matmul for a window."""
        query, key, groups = math.prod(heads) * self.query, self._groups(heads) * self.key, self._groups(heads)
        a, b = (key, query) if self.swaps else (query, key)
        slots = Counter(push=b * (0.5 if self.width > 64 else 1), mul=math.prod(heads) * self.scores / 2)
        slots.update({"in": LATENCY, "in_bytes": _transfer(query + key, 2), "alu": a * (1 - 1 / groups)})
        if turns:
            slots.update(load=key, alu=key * (2 if self.swaps else 2.5))
        return slots

    def rows_maximum(self, selects, constant=False, matmul=False, turns=False, writes=True):
        """The cycles of the kernel of the rows' maxima and D, which computes the scores too where `matmul`. selects:
        how many times it masks them; constant: from a tensor of the mask's constant; writes: D, which it else folds."""
        sites = 1 if selects == 1 else 2
        size = lambda heads: self._twice(heads) * math.prod(heads) * self.scores

        def held(read, made):
            of = self._operands(read, turns) if matmul else size(read)
            return sites * (of + size(read) * constant) + size(made)

        read, made, count = self._window(held, self.scores, widens=True)
        x, out = (math.prod(heads) * self.scores for heads in (read, made))
        slots = Counter(alu=3 * x * (selects > 0), load=x * (selects > 0))
        for _ in range(constant + (not matmul)):
            slots.update(in_bytes=_transfer(x, 2), load=x, alu=x)
        slots.update(self._matmul(read, turns) if matmul else {"in": LATENCY})
        slots.update(alu1=out, alu=out * (1 + 4 / self.down + 3 * (selects == 2)))
        slots.update({"out": LATENCY, "out_bytes": _transfer(out, 2), "store": out / 2, "alu": out / 2} if writes
                     else {"alu": 2 * out})
        return _cycles(slots, count)

    def difference(self):
        """The cycles of the loop D is at first, which reads the scores and their maxima, in windows of
        LOOP_BUDGET chunks, a fifth of the memory (a022a70)."""
        inner = self.scores * math.prod(self.batch[1:])
        heads = min(self.batch[0], max(1, LOOP_BUDGET // inner))
        x = heads * inner
        return _cycles(Counter({"in": LATENCY, "in_bytes": 2 * _transfer(x, 2), "out": LATENCY,
                                "out_bytes": _transfer(x, 2), "alu1": x, "alu": 3 * x}), ceildiv(self.batch[0], heads))

    def values(self, selects=None, matmul=False, turns=False):
        """The cycles of V's kernel, which reads D, or computes it from scores it masks `selects` times, or from the
        operands of their matmul. The cost model counts the reads of D's kernel inside V's as of one row of chunks."""
        def held(heads, _):
            n, twice = math.prod(heads), self._twice(heads)
            of = self._operands(heads, turns) if matmul else twice * n * self.scores
            return twice * (self.key * self._groups(heads) + n * self.query) + of + n * self.scores / 4

        heads, _, count = self._window(held, self.scores + self.query, self.key)
        n, groups = math.prod(heads), self._groups(heads)
        p, out, value = n * self.scores, n * self.query, groups * self.key
        sums = math.prod(heads[:-1]) * ceildiv(heads[-1], SUBLANES) * self.sums
        pack = SUBLANES // min(SUBLANES, 1 << (self.batch[-1] - 1).bit_length())
        slots = Counter({"in": LATENCY, "in_bytes": _transfer(value, 2) + _transfer(sums, pack), "out": LATENCY,
                         "out_bytes": _transfer(out, 2)})
        slots.update(load=sums, store=out / 2, push=p / 2, mul=p / 2, eup=p, alu0=3 * p,
                     alu1=2 * p + out * (self.lanes - 1), alu=10 * p + out / 2 + value * (1 - 1 / groups))
        if selects is None:
            slots.update(in_bytes=_transfer(p, 2), load=p, alu=p)
            return _cycles(slots, count)
        row = p / self.down
        slots.update(alu=p + 4 * row, alu1=p)
        if matmul:
            slots.update({name: x for name, x in self._matmul(heads, turns).items() if name != "in"})
        else:
            slots.update(in_bytes=_transfer(row, 2), load=row if selects else p, alu=row if selects else p)
        if selects:
            slots.update(load=p, alu=3 * row + 3 * p * (selects == 2))
        return _cycles(slots, count)

    def fusions(self):
        """(whether V's kernel computes D again and T's is one of its own, whether T's computes the matmul of the scores
        too). The queue's order: the mask's selects, one for all readers where the maxima went into D first; then the
        largest of D into V, S into D and the transposition of the keys into S, each as last scored: S into D under
        a mask while the mask's constant was a tensor. The queue runs twice."""
        scores, selects = self.scores * math.prod(self.batch), 0
        if self.masked:
            selects = 1 if self.difference() > SELECT * scores else 2
        read = self.rows_maximum(selects)
        saves = lambda turns: read - self.rows_maximum(selects, matmul=True, turns=turns)
        whole = self.values()
        again = whole - self.values(selects)
        matmul = saves(False)
        if self.masked:
            matmul = self.rows_maximum(selects, True) - self.rows_maximum(selects, True, True)
        keys = SCORE * self.key * (1 if self.shared else self.groups) if self.turned else -1
        in_values = in_sums = turns = False
        for last in (False, True):
            matmul = saves(turns) if last and not turns else matmul
            while True:
                left = {"values": -1 if in_values else again, "sums": -1 if in_sums else matmul,
                        "keys": -1 if turns else keys}
                what = max(left, key=lambda name: (round(left[name], 3), name != "keys"))
                if left[what] < 0:
                    break
                if what == "values":
                    in_values, matmul = True, saves(turns)
                elif what == "sums":
                    in_sums = True
                    if not in_values:
                        again = whole - self.values(selects, True, turns)
                else:
                    turns, matmul = True, saves(True) if in_values or selects < 2 else -1
        if in_values and not in_sums:
            in_sums = self.rows_maximum(selects, writes=False) >= self.rows_maximum(
                selects, matmul=True, turns=turns, writes=False)
        return in_values, in_sums
