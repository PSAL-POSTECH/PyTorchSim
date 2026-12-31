"""The mm tiles this machine takes: every (tile_M, tile_N, tile_K) whose blocks Triton accepts and the
scratchpad holds, the GemmConfigs of them an mm or conv template is offered, XLA's window first, and how many
matrices of a batch one program holds in such a tile."""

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
                if _is_held(1, (tm, tn, tk), (M, N, K), c_bytes, precision_bytes, held):
                    tiles.append((used, (tm, tn, tk)))
    tiles.sort(key=lambda x: x[0], reverse=True)
    return [t for _, t in tiles]


def _is_held(batches, tile, gemm, c_bytes, precision_bytes, held=None):
    """Whether the A, B and C of `tile` for `batches` matrices of the (M, N, K) `gemm` are blocks Triton accepts and C
    fits a lane's budget beside `held` (template_tiles', or A's and B's): of a block, which is a power of two, the part
    inside the matrix, as the compiler cuts it; whole matrices views of a slot, a tile along a K that a program loops
    over held twice, as the compiler loads one trip's while it multiplies another's."""
    (tm, tn, tk), lanes = tile, int(config.CONFIG_MACHINE.vector_lanes)
    held = [(precision_bytes, *sides, False) for sides in ("mk", "kn")] if held is None else held
    side, whole = dict(zip("mnk1", (*map(min, tile, gemm), 1))), {s: t >= d for s, t, d in zip("mnk", tile, gemm)}
    per_lane = lambda rows, cols: max(rows * ceildiv(cols, lanes), 2)
    copies = lambda sides: 1 if whole["k"] or "k" not in sides else 2
    used = per_lane(side["m"], side["n"]) * c_bytes + sum(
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


def fitting_tiles(m, n, k, size, bias=False, held=None):
    """The gemm_tile_candidates of [m, k] @ [k, n], beside `held` once what is fused is known."""
    return gemm_tile_candidates(m, n, k, _c_bytes(size, bias, held), size, held)


def gemm_tiles(m, n, k, dtype_size, bias=False, matmul=None, held=None, takes=lambda tile: True):
    """This machine's mm tiles for [m, k] @ [k, n] as GemmConfigs, of the fitting_tiles that `takes` takes: the one of
    XLA's window of `matmul` (operands and output in DRAM where None), then per (tile_M, tile_N) the one of fewest
    cycles, of equals one within Inductor's limit."""
    m, n, k, size = int(m), int(n), int(k), int(dtype_size)
    pack = max(4 // size, 1)
    matmul = matmul or Matmul(m, n, k, a=Side((Load(pack, False),)), b=Side((Load(pack, False),)),
                              outputs=((pack, False),))
    tiles = [t for t in fitting_tiles(m, n, k, size, bias, held) if takes(t)]
    largest = lambda t: max(t[0] * t[2], t[2] * t[1], t[0] * t[1]) > TRITON_MAX_TENSOR_NUMEL
    window = matmul.window(window_bytes())
    first = window and matmul.tile(window, set(tiles).__contains__)
    best = {}
    for t in sorted(tiles, key=lambda t: (t != first, matmul.cycles(t), largest(t))):
        best.setdefault(t[:2], t)
    return [GemmConfig(tm, tn, tk, 1, 4) for tm, tn, tk in best.values()]
