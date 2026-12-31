"""The mm tiles this machine takes: every (tile_M, tile_N, tile_K) whose blocks Triton accepts and the
scratchpad holds, the GemmConfigs of them an mm or conv template is offered, cheapest first, and how many matrices
of a batch one program holds in such a tile."""

from torch._inductor.heuristics.template.triton import GemmConfig
from torch._inductor.runtime.runtime_utils import ceildiv, next_power_of_2
from triton._utils import TRITON_MAX_TENSOR_NUMEL as TRITON_NUMEL

from pytorchsim import config
from pytorchsim.frontend.inductor.memory_space_assignment import FREE_OPS, Side
from pytorchsim.frontend.inductor.reduction_window import (
    ALU, CHUNK, DEFAULT_SCOPED_BYTES, DMA_LATENCY_SECONDS, DRAM_BYTES_PER_SECOND, GRANULE_BYTES, RESERVED_BYTES,
    SPAD_BYTES_PER_CYCLE)

OPERAND_LATENCY = 1200


def gemm_tile_candidates(M, N, K, c_bytes, precision_bytes, held=None, windows=False):
    """Every (tile_M, tile_N, tile_K) whose A, B and C are blocks Triton accepts and that fits the spad_budget, C
    beside `held` (template_tiles', or A's and B's), largest first. Each side is a lane multiple times a power of two
    (TTGIR's layouts need them), the tail masked."""
    lanes = int(config.CONFIG_MACHINE.vector_lanes)

    def sides(dim):
        pad = lanes if dim > lanes else 8
        top = next_power_of_2(ceildiv(dim, pad) * pad)
        if dim <= lanes:
            return [top]
        if windows:
            chunks = ceildiv(dim, lanes)
            return [lanes * n for n in sorted({ceildiv(chunks, trips) for trips in range(1, chunks + 1)})]
        return [lanes << i for i in range((top // lanes).bit_length())]

    tiles = []
    for tk in sides(max(K, 8)):
        for tm in sides(M):
            for tn in sides(N):
                used = (tm * tk + tk * tn) * precision_bytes + tm * tn * c_bytes
                if _is_held(1, (tm, tn, tk), (M, N, K), c_bytes, precision_bytes, held):
                    tiles.append((used, (tm, tn, tk)))
    tiles.sort(key=lambda x: x[0], reverse=True)
    return [t for _, t in tiles]


def _is_held(batches, tile, gemm, c_bytes, precision_bytes, held=None):
    """Whether the A, B and C of `tile`, the window a program steps by, for `batches` matrices of the (M, N, K) `gemm`
    are blocks Triton accepts, each side the next power of two, and C fits a lane's budget beside `held`
    (template_tiles', or A's and B's)."""
    (tm, tn, tk), lanes = map(next_power_of_2, tile), int(config.CONFIG_MACHINE.vector_lanes)
    held = [(precision_bytes, *sides, False) for sides in ("mk", "kn")] if held is None else held
    side, whole = dict(zip("mnk1", (tm, tn, tk, 1))), {s: t >= d for s, t, d in zip("mnk", tile, gemm)}
    per_lane = lambda rows, cols: max(rows * ceildiv(cols, lanes), 2)
    copies = lambda sides: 1 if whole["k"] or "k" not in sides else 2
    used = per_lane(tm, tn) * c_bytes + sum(
        per_lane(side[rows], side[columns]) * size * copies(rows + columns) for size, rows, columns, in_slot in held
        if not (in_slot and batches == 1 and whole[rows] and whole[columns]))
    return (batches * max(tm * tk, tk * tn, tm * tn) <= TRITON_NUMEL
            and batches * used < int(config.CONFIG_MACHINE.spad_budget))


def _c_bytes(size, bias, held):
    """Bytes held per element of C, in int32 for int8 operands: before what is fused is known (`held` None), twice when
    stored at another width than summed at (fp32 halves), and a bias's."""
    acc = {1: 4, 2: 4}.get(size, size)
    return acc if held is not None else (acc + size if size == 2 else acc) + (size if bias else 0)


def batches_a_tile(batch, tile, gemm, dtype_size, bias=False, held=None):
    """How many of `batch` products `gemm` a program makes in `tile` at once: the most, a power of two, _is_held has."""
    size, batches = int(dtype_size), next_power_of_2(int(batch))
    while batches > 1 and not _is_held(batches, tile, gemm, _c_bytes(size, bias, held), size, held):
        batches //= 2
    return batches


def fitting_tiles(m, n, k, size, bias=False, held=None, windows=False):
    """The gemm_tile_candidates of [m, k] @ [k, n], beside `held` once what is fused is known."""
    return gemm_tile_candidates(m, n, k, _c_bytes(size, bias, held), size, held, windows)


def gemm_tiles(m, n, k, dtype_size, bias=False, a_on_chip=False):
    """This machine's mm tiles for [m, k] @ [k, n] as GemmConfigs: per (tile_M, tile_N) the cheapest of the
    fitting_tiles by window_cost, nothing fused, B read from DRAM, and A too but `a_on_chip`."""
    m, n, k, size = int(m), int(n), int(k), int(dtype_size)
    a, b = (Side({}, [(size, far, True, True)], [], over) for far, over in ((not a_on_chip, False), (True, True)))
    best, out = {}, Side({}, [], [(size, False, True, True)])
    for t in sorted(fitting_tiles(m, n, k, size, bias), key=window_cost(m, n, k, size, a, b, out)):
        best.setdefault(t[:2], t)
    return [GemmConfig(tm, tn, tk, 1, 4) for tm, tn, tk in best.values()]


def placed_tile(gemm, size, bias, held, a, b, out, windows=False, whole=False):
    """The cheapest tile of the (M, N, K) `gemm` that fits beside `held` (template_tiles'), now that the Sides `a`, `b`
    and `out` (template_sides') are known, with `whole` of those of whole rows of the output; None where none fits."""
    tiles = [t for t in fitting_tiles(*gemm, size, bias, held, windows) if t[1] >= gemm[1] or not whole]
    return min(tiles, key=window_cost(*gemm, size, a, b, out), default=None)


def window_cost(m, n, k, size, a, b, out):
    """The order XLA takes a dot's windows in: those its scoped memory holds first, then the fewest estimated cycles,
    the fewest of a window, the least held (tpu-reversing-notes, window-selection-conv-full.md, whose constants and
    names these are). `a`, `b`, `out`: the Sides, each with its rows or its columns over the lanes."""
    machine = config.CONFIG_MACHINE
    lanes, hz = int(machine.vector_lanes), machine.core_freq_mhz * 1e6
    rate, limit = DRAM_BYTES_PER_SECOND / hz, (machine.spad_scoped * lanes or DEFAULT_SCOPED_BYTES) - RESERVED_BYTES
    a_rows, b_columns, out_rows = a.rows_over_lanes, not b.rows_over_lanes, out.rows_over_lanes
    packed = size == 2 and k > 8 and (
        out_rows or m > 8 if a_rows else (k % CHUNK == 0 or b_columns) and m > 8 and not (out_rows and b_columns))

    def operand(granules, side):
        share = sum(far for _, far, *_ in side.reads) / max(len(side.reads), 1)
        size = granules * GRANULE_BYTES
        return int(OPERAND_LATENCY + size * share / rate + size * (1 - share) / SPAD_BYTES_PER_CYCLE) if granules else 0

    def in_place(side):
        return len(side.reads) == 1 and not side.reads[0][1]

    def cost(tile):
        tm, tn, tk = (min(t, d) for t, d in zip(tile, (m, n, k)))
        trips_m, trips_n, trips_k = (ceildiv(d, t) for d, t in zip((m, n, k), tile))
        (ms, mt), (ns, nt), (ks, kt) = ((ceildiv(side, 8), ceildiv(side, CHUNK)) for side in (tm, tn, tk))
        all_k, product = trips_k == 1, ns * mt if out_rows else ms * nt
        if out_rows:
            u, t, v = ns, mt if a_rows else kt, ks if a_rows else ms
        else:
            u, t, v = max(ms, 8 * ceildiv(ms, 16)) if a_rows else ms, nt if b_columns else kt, ks if b_columns else ns
        latches, turns = 2 * ceildiv(ceildiv(v, 16), 2), 2 * ceildiv(t, 2)
        passes, dense = ceildiv(latches * turns, 4), 2 if (b_columns if not out_rows else packed) else 1
        reused = nt if a_rows and b_columns else 1
        mxu = (ceildiv(u * passes, (2 if packed else 1) * reused) + 2 * v // dense * (t // 4)
               + u * turns * (latches - all_k)) // 3
        floor = 1024 + ceildiv(max(4 * min(16, v) // dense, 4 * u) * passes, 2)
        in_a, fused_a, held_a = _side_cost(a, (ms, mt), (ks, kt), 2)
        in_b, fused_b, held_b = _side_cost(b, (ks, kt), (ns, nt), 1 if all_k and trips_n == 1 else 2)
        moved, fused, held_out = _side_cost(out, (ms, mt), (ns, nt), 1 if trips_m == trips_n == 1 else 2)
        if all(bytes_ < 4 for bytes_, *_ in out.writes):
            moved, held_out = moved + product * CHUNK, held_out + product * CHUNK
        block_a = (ks * mt if a_rows else ms * kt) * CHUNK // (2 if packed else 1)
        block_b = (ks * nt if b_columns else ns * kt) * CHUNK
        held = held_a + block_a + held_b + block_b + held_out
        part_b, part_out = trips_k > 1 or trips_n > 1, trips_m > 1 or trips_n > 1
        blocks = ((block_a << (part_b or part_out)) * (not in_place(a)) + (block_b << part_b) * (not in_place(b))
                  + (product * CHUNK << part_out) * bool(out.writes and out.writes[0][1]))
        read_a, read_b = operand(in_a, a), operand(in_b, b)
        write = int(DMA_LATENCY_SECONDS * hz + moved * GRANULE_BYTES / rate) if moved else 0
        seen = write if out.writes and out.writes[0][1] else 0
        trips = trips_m * trips_n * trips_k
        if all_k:
            step = max(mxu + fused_a + fused_b + fused, floor)
            cycles = read_a + read_b + seen + step + (trips_n - 1) * max(
                step, seen + read_b + (read_a if trips_m > 1 else 0)) + (trips - trips_n) * max(step, write + read_a)
        else:
            step, products = max(mxu + fused_a + fused_b, floor), trips_m * trips_n
            last = fused + product
            cycles = read_a + read_b + seen + last + step + (products - 1) * max(
                step + last, write + read_a + read_b) + (trips - products) * max(step, read_a + read_b)
        return held * GRANULE_BYTES > limit or blocks * GRANULE_BYTES >= limit, cycles, step, held
    return cost


def _side_cost(side, rows, columns, copies):
    """(granules moved to or from DRAM, cycles, granules held) of what is fused to a window of `rows` by `columns`,
    each as (8-element rows, lane rounds), `copies` of each buffer held. One read as it is on chip costs nothing, a
    broadcast of one on chip along the lanes holds nothing."""
    over = side.rows_over_lanes
    chunks, moved, cycles, held = columns[0] * rows[1] if over else rows[0] * columns[1], 0, 0, 0
    for size, far, down, across in side.reads:
        if down and across:
            part = chunks * CHUNK * size // 4
            cycles += chunks // 4 if far or side.ops else 0
        else:
            in_lanes = down == over if down or across else True
            window = (rows if down else columns)[in_lanes] if down or across else 1
            part = ceildiv(window, 8 if in_lanes else 128) * CHUNK * size // 4
            cycles += window * (1 if in_lanes else 8)
            held += CHUNK * window * (far or not in_lanes or not (down or across))
        moved, held = moved + part * far, held + copies * part * far
    for size, far, *_ in side.writes:
        cycles += (4 // size) * chunks // 4
        moved, held = moved + chunks * CHUNK * size // 4 * far, held + copies * (chunks * CHUNK * size // 4)
    work = sum(n * ALU.get(op, 0 if op in FREE_OPS else 1) for op, n in side.ops.items())
    return moved, cycles + int(work * chunks / 4), held
