"""The blocks of a kernel ending in a reduce, by XLA's window for such a fusion on a TPU: the fewest cycles by
EstimateTotalCycles, in chunks of 8 rows by 128 lanes, then powers of two. The constants are tpu-reversing-notes';
SPAD_BYTES_PER_CYCLE is its LWN-14, LANE_REDUCE_CYCLES a chunk folded over the lanes by two units of four cycles."""

import itertools
import math

from torch._inductor.runtime.runtime_utils import ceildiv, next_power_of_2
from torch._inductor.utils import prefix_is_reduction
from torch._inductor.virtualized import V
from triton._utils import TRITON_MAX_TENSOR_NUMEL

from pytorchsim import config
from pytorchsim.frontend.inductor import memory_space_assignment

logger = config.setup_logger()

GRANULE_BYTES = 32
CHUNK = 128
DEFAULT_SCOPED_BYTES = 32 << 20
RESERVED_BYTES = 512 << 10
DRAM_BYTES_PER_SECOND = 1.638e12
DMA_LATENCY_SECONDS = 1200e-9
SPAD_BYTES_PER_CYCLE = 2 * 4096
LOOP_CYCLES = 16
LANE_REDUCE_CYCLES = 2
CHUNKS_IN_FLIGHT, CHUNKS_IN_FLIGHT_MANY, MANY_PARAMETERS = 1024, 128, 13
MAX_BOUND_CHUNKS = 1024
FAST_REDUCTION_KEPT = 128

ALU = {"load": 0, "store": 0, "store_reduction": 0, "get_index": 0, "constant": 0, "to_dtype": 0, "neg": 0, "sqrt": 0,
       "reduction": 2, "exp": 2, "tanh": 2, "rsqrt": 2, "truediv": 3, "div": 3, "log": 3, "pow": 3, "floor": 3,
       "ceil": 3, "round": 3, "sigmoid": 5, "erf": 21}
ADJUSTED = {"reduction", "exp", "tanh", "rsqrt", "log", "pow", "floor", "ceil", "round", "sigmoid"}


class Fusion:
    """What the search reads. sizes, reduced: each axis' length and whether it is reduced, major to minor; loads:
    {(buffer, axes its index takes): (elements a 4-byte word holds, whether in the scratchpad)}; ops: (ALU cost, axes of
    the broadcast alone feeding it, or None); outputs: elements a word of each full one holds; reduces: how many."""

    def __init__(self, sizes, reduced, loads, ops, outputs, reduces, core_hz):
        self.latency, self.bytes_per_cycle = DMA_LATENCY_SECONDS * core_hz, DRAM_BYTES_PER_SECOND / core_hz
        self.sizes, self.reduced, self.loads, self.ops = sizes, reduced, loads, ops
        self.outputs, self.reduces = outputs, reduces
        rank = len(sizes)
        self.units = [1024] if rank == 1 else [1] * (rank - 2) + [8, 128]
        self.counts = [ceildiv(n, u) for n, u in zip(sizes, self.units)]
        kept = [n for n, r in zip(sizes, reduced) if not r]
        fast = len(kept) == 1 and kept[0] < FAST_REDUCTION_KEPT
        self.lane_reduce = rank >= 2 and reduced[-1] and not fast
        self.sublane_tiles = self.lane_reduce and not reduced[-2]

    def cost(self, window):
        """(estimated cycles, granules of scratchpad at two copies) of `window`, in chunks an axis; where no output is
        as wide as the f32 accumulator, a window of 4-byte elements more holds it."""
        chunks, last = math.prod(window), len(window) - 1
        trips = [ceildiv(c, w) for c, w in zip(self.counts, window)]
        moved = compute = held = 0
        for (_, axes), (pack, on_chip) in self.loads.items():
            own = chunks
            if len(axes) == len(window):
                compute += chunks // 4
                held += 2 * (chunks * CHUNK // pack)
            else:
                own, over = self._own_chunks(window, axes), math.prod(window[a] for a in axes)
                compute += over * (1 if axes[-1] == last else 8)
                held += CHUNK * over + 2 * (CHUNK // pack) * own
            if own == chunks:
                read = chunks * CHUNK // pack
                moved += max(1, round(read * self.bytes_per_cycle / SPAD_BYTES_PER_CYCLE / pack)) if on_chip else read
        alu = sum(a * (min(1, math.prod(window[x] for x in axes) / chunks) if axes else 1) for a, axes in self.ops)
        compute += int(alu * chunks) // 4
        for pack in self.outputs:
            compute += pack * (chunks // 4)
            moved += chunks * CHUNK // pack
            held += 2 * (chunks * CHUNK // pack)
        if 1 not in self.outputs:
            moved += chunks * CHUNK
            held += chunks * CHUNK
        held += self.reduces * CHUNK * math.prod(1 if r else w for w, r in zip(window, self.reduced))
        padded = sum(max(0, min(w, w * n - c)) * (chunks // w) for w, n, c in zip(window, trips, self.counts))
        compute += self.reduces * padded
        if self.lane_reduce:
            compute = max(compute, LANE_REDUCE_CYCLES * chunks // window[-1])
        transfer = int(self.latency + moved * GRANULE_BYTES / self.bytes_per_cycle) if moved else 0
        bound = max(transfer, compute)
        most = CHUNKS_IN_FLIGHT_MANY if len(self.loads) >= MANY_PARAMETERS else CHUNKS_IN_FLIGHT
        if chunks > most:
            bound = bound * chunks // most
        n = math.prod(trips)
        return transfer + compute + LOOP_CYCLES * n + (n - 1) * bound, held

    def _own_chunks(self, window, axes):
        """The chunks a broadcast operand's window takes in the operand's own shape."""
        own = [1024] if len(axes) == 1 else [1] * (len(axes) - 2) + [8, 128]
        out = 1
        for a, unit in zip(axes, own):
            elements, mine = window[a] * self.units[a], self.units[a]
            pad = 0 if window[a] == self.counts[a] or elements % unit == 0 else max(0, unit - mine)
            out *= max(1, ceildiv(elements + pad, unit))
        return out

    def _bounds(self, axis):
        """The window bounds of an axis: the least chunks of each trip count, whole tiles of 16 where a reduce over the
        lanes keeps the rows."""
        count, out = self.counts[axis], []
        for w in range(1, min(count, MAX_BOUND_CHUNKS) + 1):
            if self.sublane_tiles and axis == len(self.counts) - 2:
                if w != count and (w % 16 and 16 % w or ceildiv(ceildiv(count, 16) * 16, ceildiv(count, w)) != w):
                    continue
            elif ceildiv(count, ceildiv(count, w)) != w:
                continue
            out.append(w)
        return out

    def window(self, limit):
        """The window of fewest cycles within `limit` granules; of equals the smaller, then the wider over the lanes."""
        best = None
        bounds = map(self._bounds, range(len(self.counts)))
        for w in itertools.chain([(1,) * len(self.counts)], itertools.product(*bounds)):
            cycles, held = self.cost(w)
            key = (cycles, held, -w[-1])
            if best is None or held <= limit and key < best[0]:
                best = key, w
        return best[1]

    def tile(self, window, most):
        """`window` as block sizes: each side the power of two over it, then halved, each time the side whose half costs
        fewest cycles, until the tile has at most `most` elements; none below a chunk, which the cost counts whole."""
        tile = [next_power_of_2(min(w * u, n)) for w, u, n in zip(window, self.units, self.sizes)]

        def cycles(t):
            return self.cost([min(ceildiv(b, u), c) for b, u, c in zip(t, self.units, self.counts)])

        while math.prod(tile) > most:
            tile = min((tile[:i] + [b // 2] + tile[i + 1:] for i, (b, u) in enumerate(zip(tile, self.units))
                        if b > u), key=cycles)
        return tile


def _read(features, lengths):
    """(the kernel's Fusion, its axes major to minor), or None where it is no loop fusion of XLA's: an axis of unknown
    length, a node whose ranges are not the kernel's axes, one that takes a reduce's result back over its axis, or a load
    of rows an index picks along the axes, which the v6e gathers in a loop of its own."""
    if not all(isinstance(n, int) for n in lengths.values()):
        return None
    nodes = list(features.scheduler_nodes())
    scheduler = V.graph.scheduler
    on_chip, real = memory_space_assignment.read_in_scratchpad(scheduler.current_node), scheduler.mutation_real_name
    reduces = {name for n in nodes if n.is_reduction() for name in n.get_operation_names()}
    made = {name for n in nodes for name in n.get_buffer_names()}
    axes = [p for p, n in lengths.items() if n != 1]
    whole = [lengths[p] for p in axes]
    loads, orders, ops, outputs = {}, {}, [], []
    for node in nodes:
        body = node._body.merge_loops()
        sizes = [int(s) for part in body.sizes for s in part]
        if [s for s in sizes if s != 1] != whole:
            if node.is_reduction() or math.prod(sizes) == math.prod(whole):
                return None
            continue
        if not node.is_reduction():
            if node.ancestors & reduces:
                return None
            outputs += [_pack(b.get_name()) for b in node.get_outputs() if any(u.node not in nodes for u in b.users)]
        at = {v: p for v, s, p in _axes_of(body, sizes, axes)}
        fed = {}
        for fx in body.get_nodes():
            if fx.op != "call_method":
                continue
            if fx.target == "load":
                index = body.indexing_exprs[fx.args[2].args[0]]
                if any(not memory_space_assignment.is_steady(body, symbol, at)
                       for symbol in index.free_symbols & set(body.indirect_vars)):
                    return None
                taken = tuple(p for v, p in at.items() if index.has(v))
                fed[fx] = taken if len(taken) < len(axes) else None
                if taken and fx.args[1] not in made:
                    loads[fx.args[1], taken] = _pack(fx.args[1]), real.get(fx.args[1], fx.args[1]) in on_chip
                    steps = sorted(((abs(index.expand().coeff(v)), p) for v, p in at.items() if p in taken),
                                   key=lambda t: -t[0])
                    orders[fx.args[1], taken] = _minor_on_lanes(steps, fx.args[1], loads[fx.args[1], taken][1])
                continue
            sources = {fed.get(a) for a in fx.all_input_nodes if a.target not in ("constant", "get_index", "ops")
                       and a.op == "call_method"}
            fed[fx] = next(iter(sources)) if len(sources) == 1 else None
            cost = ALU.get(fx.target, 1)
            if cost:
                ops.append((cost, fed[fx] if fx.target in ADJUSTED else None))
    if not orders:
        return None
    order = max(orders.values(), key=lambda taken: math.prod(lengths[p] for p in taken))
    for before, p in zip([None, *axes], axes):
        if p not in order:
            order.insert(order.index(before) + 1 if before else 0, p)
    order = [p for p in lengths if p not in order] + order
    place = {p: i for i, p in enumerate(order)}

    def placed(taken):
        whole_window = len(taken) == len(axes)
        return tuple(range(len(order))) if whole_window else tuple(sorted(place[p] for p in taken))

    return Fusion([lengths[p] for p in order], [prefix_is_reduction(p) for p in order],
                  {(name, placed(taken)): load for (name, taken), load in loads.items()},
                  [(cost, placed(taken) if taken else None) for cost, taken in ops], outputs,
                  sum(n.is_reduction() for n in nodes), config.CONFIG_MACHINE.core_freq_mhz * 1e6), order


def _minor_on_lanes(steps, name, on_chip):
    """The axes of `steps`, (elements a step moves the load of buffer `name` by, axis) major to minor, as XLA orders them:
    the one over the lanes last, which a slot's layout says and in DRAM is the least step's."""
    slot = memory_space_assignment.slot_layout(name) if on_chip else None
    over = [p for step, p in steps if slot is not None and slot.step <= step < slot.step * slot.columns]
    return [p for _, p in steps if p not in over[-1:]] + over[-1:]


def _axes_of(body, sizes, axes):
    """(variable, size, kernel axis) of each loop of `body` longer than one."""
    real = [(v, s) for v, s in zip([*body.iter_vars, *body.reduce_vars], sizes) if s != 1]
    return [(v, s, p) for (v, s), p in zip(real, axes)]


def _pack(buffer):
    return max(4 // V.graph.get_dtype(buffer).itemsize, 1)


def blocks(features, lengths):
    """{prefix: block} of a reduction kernel's axes `lengths` by XLA's window, or None where the search does not
    apply."""
    got = _read(features, lengths)
    if got is None:
        return None
    fusion, order = got
    machine = config.CONFIG_MACHINE
    scoped = machine.spad_scoped * machine.vector_lanes or DEFAULT_SCOPED_BYTES
    window = fusion.window((scoped - RESERVED_BYTES) // GRANULE_BYTES)
    tile = fusion.tile(window, TRITON_MAX_TENSOR_NUMEL)
    logger.info("[window] %s: chunks %s of %s, %s cycles; blocks %s", dict(zip(order, fusion.sizes)), window,
                fusion.counts, fusion.cost(window)[0], dict(zip(order, tile)))
    return {p: b for p in lengths for q, b in zip(order, tile) if p == q}
