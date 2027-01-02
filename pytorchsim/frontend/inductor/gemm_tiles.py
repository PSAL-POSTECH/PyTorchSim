"""The mm tiles this machine takes: every (tile_M, tile_N, tile_K) whose blocks Triton accepts and the
scratchpad holds, and the GemmConfigs of them an mm or conv template is offered, XLA's window first, whose matrices
of a batch are the most a program holds in such a tile."""

from torch._inductor.heuristics.template.triton import GemmConfig
from torch._inductor.runtime.hints import TRITON_MAX_TENSOR_NUMEL
from torch._inductor.runtime.runtime_utils import ceildiv, next_power_of_2
from triton._utils import TRITON_MAX_TENSOR_NUMEL as TRITON_NUMEL

from pytorchsim import config
from pytorchsim.frontend.inductor.matmul_window import Load, Matmul, Side, window_bytes


def gemm_tile_candidates(M, N, K, c_bytes, precision_bytes, held=None):
    """Every (tile_M, tile_N, tile_K) whose A, B and C are blocks Triton accepts and that fits the spad_budget, C beside
    `held` (template_tiles', or A's and B's), largest first. Each side is a lane multiple times a power of two (TTGIR's
    layouts need them), the tail masked."""
    lanes = int(config.CONFIG_MACHINE.vector_lanes)
    max_spad_per_lane = int(config.CONFIG_MACHINE.spad_budget)
    max_spad = max_spad_per_lane * lanes

    def per_lane(rows, cols):
        return max(rows * ceildiv(cols, lanes), 2)

    def sides(dim):
        pad = lanes if dim > lanes else 8
        top = next_power_of_2(ceildiv(dim, pad) * pad)
        if dim <= lanes:
            return [top]
        return [lanes << i for i in range((top // lanes).bit_length())]

    tiles = []
    for tk in sides(max(K, 8)):
        for tm in sides(M):
            for tn in sides(N):
                used = (tm * tk + tk * tn) * precision_bytes + tm * tn * c_bytes
                used_per_lane = ((per_lane(tk, tn) + per_lane(tm, tk)) * precision_bytes
                                 + per_lane(tm, tn) * c_bytes)
                if (max(tm * tk, tk * tn, tm * tn) <= TRITON_MAX_TENSOR_NUMEL
                        and used < max_spad and used_per_lane < max_spad_per_lane):
                    tiles.append((used, (tm, tn, tk)))
    tiles.sort(key=lambda x: x[0], reverse=True)
    return [t for _, t in tiles]


def is_held(batches, tile, gemm, c_bytes, precision_bytes, held=None):
    """Whether the A, B and C of `tile` for `batches` matrices of the (M, N, K) `gemm` are blocks Triton accepts and C
    fits a lane's budget beside `held` (template_tiles', or A's and B's): of a block, which is a power of two, the part
    inside the matrix, as the compiler cuts it; whole matrices views of a slot, a tile along a K that a program loops
    over held twice, as the compiler loads one trip's while it multiplies another's, but once along "K", one the program
    makes. A side of `held` that no dimension of the tile is, is its number of elements."""
    (tm, tn, tk), lanes = tile, int(config.CONFIG_MACHINE.vector_lanes)
    held = [(precision_bytes, *sides, False) for sides in ("mk", "kn")] if held is None else held
    names = {"m": 0, "n": 1, "k": 2, "K": 2}
    side = lambda s: min(tile[names[s]], gemm[names[s]]) if s in names else int(s)
    whole = lambda s: s not in names or tile[names[s]] >= gemm[names[s]]
    per_lane = lambda rows, cols: max(rows * ceildiv(cols, lanes), 2)
    copies = lambda *sides: 1 if whole("k") or "k" not in sides else 2
    used = per_lane(side("m"), side("n")) * c_bytes + sum(
        per_lane(side(rows), side(columns)) * size * copies(rows, columns) for size, rows, columns, in_slot in held
        if not (in_slot and batches == 1 and whole(rows) and whole(columns)))
    tm, tn, tk = map(next_power_of_2, tile)
    return (next_power_of_2(batches) * max(tm * tk, tk * tn, tm * tn) <= TRITON_NUMEL
            and batches * used < int(config.CONFIG_MACHINE.spad_budget))


def _c_bytes(size, bias, held):
    """Bytes held per element of C, in int32 for int8 operands: before what is fused is known (`held` None), twice when
    stored at another width than summed at (fp32 halves), and a bias's."""
    acc = {1: 4, 2: 4}.get(size, size)
    return acc if held is not None else (acc + size if size == 2 else acc) + (size if bias else 0)


def batches_a_tile(matmul, tile, gemm, dtype_size, bias=False, held=None):
    """How many of the matrices of `matmul` a program makes in `tile` of the (M, N, K) `gemm` at once: those of XLA's
    window, all where none fits, in a power of two that is_held has."""
    size = int(dtype_size)
    *_, batches = matmul.window(window_bytes()) or (matmul.batch,)
    batches = next_power_of_2(min(batches, matmul.batch))
    while batches > 1 and not is_held(batches, tile, gemm, _c_bytes(size, bias, held), size, held):
        batches //= 2
    return batches


def fits(window, gemm, size, bias=False, held=None):
    """Whether a program can hold the A, B and C of a (m, n, k, matrices) `window` of the (M, N, K) `gemm`, each side in
    the block over it."""
    *tile, batches = window
    return is_held(batches, tile, gemm, _c_bytes(size, bias, held), size, held)


def fitting_tiles(m, n, k, size, bias=False, held=None):
    """The gemm_tile_candidates of [m, k] @ [k, n], beside `held` once what is fused is known."""
    return gemm_tile_candidates(m, n, k, _c_bytes(size, bias, held), size, held)


def gemm_tiles(m, n, k, dtype_size, bias=False, matmul=None, held=None, takes=lambda tile: True, matrices=None):
    """This machine's mm tiles for [m, k] @ [k, n] as GemmConfigs, of the fitting_tiles that `takes` takes: the one of
    XLA's window of `matmul` (operands and output in DRAM where None), of `matrices` of its batch where given, then per
    (tile_M, tile_N) the one of fewest cycles, of equals one within Inductor's limit."""
    m, n, k, size = int(m), int(n), int(k), int(dtype_size)
    pack = max(4 // size, 1)
    matmul = matmul or Matmul(m, n, k, a=Side((Load(pack, False),)), b=Side((Load(pack, False),)),
                              outputs=((pack, False),))
    tiles = [t for t in fitting_tiles(m, n, k, size, bias, held) if takes(t)]
    largest = lambda t: max(t[0] * t[2], t[2] * t[1], t[0] * t[1]) > TRITON_MAX_TENSOR_NUMEL
    window = matmul.window(window_bytes())
    if window and matrices:
        window = (*window[:3], matrices)
    if window:
        window, matmul = matmul.flat_window(window), matmul.flat
    taken = set(tiles)
    first = window and matmul.tile(window, lambda t: t[:3] in taken and fits(t, (m, n, k), size, bias, held))
    best = {}
    for t in gemm_tile_candidates(m, n, k, c_bytes, size):
        if t[2] > best.get(t[:2], (0, 0, 0))[2]:
            best[t[:2]] = t
    tiles = sorted(best.values(), key=lambda t: gemm_tile_cost(m, n, k, *t))
    return [GemmConfig(tm, tn, tk, 1, 4) for tm, tn, tk in tiles]


def gemm_tile_cost(m, n, k, tm, tn, tk):
    """(elements read from memory, MXU work padded to whole tiles): A is read once per column of tiles and
    B once per row of them, so a block of M that splits M reads all of B again; the larger tile breaks a tie."""
    read = m * k * ceildiv(n, tn) + k * n * ceildiv(m, tm)
    work = ceildiv(m, tm) * tm * ceildiv(n, tn) * tn * ceildiv(k, tk) * tk
    return read, work
