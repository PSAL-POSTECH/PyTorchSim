"""The mm tiles this machine takes: every (tile_M, tile_N, tile_K) whose blocks Triton accepts and the
scratchpad holds, and the GemmConfigs of them an mm or conv template is offered, cheapest first."""

from torch._inductor.heuristics.template.triton import GemmConfig
from torch._inductor.runtime.hints import TRITON_MAX_TENSOR_NUMEL
from torch._inductor.runtime.runtime_utils import ceildiv, next_power_of_2

from pytorchsim import config


def per_lane(rows, cols):
    """The elements a lane holds of a rows x cols tile."""
    return max(rows * ceildiv(cols, int(config.CONFIG_MACHINE.vector_lanes)), 2)


def tile_sides(dim):
    """The block sides an axis of `dim` is cut by, smallest first: a lane multiple times a power of two (TTGIR's
    layouts need them) up to the one covering it, that one alone when `dim` is within the lanes."""
    lanes = int(config.CONFIG_MACHINE.vector_lanes)
    pad = lanes if dim > lanes else 8
    top = next_power_of_2(ceildiv(dim, pad) * pad)
    if dim <= lanes:
        return [top]
    return [lanes << i for i in range((top // lanes).bit_length())]


def output_bytes(dtype_size, bias=False):
    """The bytes C takes per element: held twice when stored at another width than summed at (fp32 halves); an
    addmm's bias is a C-sized tile more."""
    size = int(dtype_size)
    acc = 4 if size == 2 else size
    return (acc if size == acc else acc + size) + (size if bias else 0)


def gemm_tile_candidates(M, N, K, c_bytes, precision_bytes):
    """Every (tile_M, tile_N, tile_K) of tile_sides whose A, B and C are blocks Triton accepts and fit the machine's
    spad_budget, largest first, the tail masked."""
    max_spad_per_lane = int(config.CONFIG_MACHINE.spad_budget)
    max_spad = max_spad_per_lane * int(config.CONFIG_MACHINE.vector_lanes)

    tiles = []
    for tk in tile_sides(max(K, 8)):
        for tm in tile_sides(M):
            for tn in tile_sides(N):
                used = (tm * tk + tk * tn) * precision_bytes + tm * tn * c_bytes
                used_per_lane = ((per_lane(tk, tn) + per_lane(tm, tk)) * precision_bytes
                                 + per_lane(tm, tn) * c_bytes)
                if (max(tm * tk, tk * tn, tm * tn) <= TRITON_MAX_TENSOR_NUMEL
                        and used < max_spad and used_per_lane < max_spad_per_lane):
                    tiles.append((used, (tm, tn, tk)))
    tiles.sort(key=lambda x: x[0], reverse=True)
    return [t for _, t in tiles]


def gemm_tiles(m, n, k, dtype_size, bias=False):
    """This machine's mm tiles for [m, k] @ [k, n] as GemmConfigs: per (tile_M, tile_N) the largest tile_K,
    ordered by gemm_tile_cost, C counted by output_bytes."""
    size, c_bytes = int(dtype_size), output_bytes(dtype_size, bias)
    m, n, k = int(m), int(n), int(k)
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
