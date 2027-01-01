"""The mm tiles this machine takes: every (tile_M, tile_N, tile_K) whose blocks Triton accepts and the
scratchpad holds, and the GemmConfigs of them an mm or conv template is offered, cheapest first."""

from torch._inductor.heuristics.template.triton import GemmConfig
from torch._inductor.runtime.hints import TRITON_MAX_TENSOR_NUMEL
from torch._inductor.runtime.runtime_utils import ceildiv, next_power_of_2

from pytorchsim import config


def gemm_tile_candidates(M, N, K, c_bytes, precision_bytes, most=TRITON_MAX_TENSOR_NUMEL):
    """Every (tile_M, tile_N, tile_K) whose A, B and C are blocks of at most `most` elements and fit the machine's
    spad_budget, largest first. Each side is a lane multiple times a power of two (TTGIR's layouts
    need them), the tail masked."""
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
                if (max(tm * tk, tk * tn, tm * tn) <= most
                        and used < max_spad and used_per_lane < max_spad_per_lane):
                    tiles.append((used, (tm, tn, tk)))
    tiles.sort(key=lambda x: x[0], reverse=True)
    return [t for _, t in tiles]


def gemm_tiles(m, n, k, dtype_size, bias=False, most=TRITON_MAX_TENSOR_NUMEL):
    """This machine's mm tiles for [m, k] @ [k, n] as GemmConfigs: per (tile_M, tile_N) the largest tile_K,
    ordered by gemm_tile_cost. C is held twice when stored at another width than summed at (fp32 halves), once in
    int32 for int8 operands; an addmm's bias is a C-sized tile more."""
    size = int(dtype_size)
    c_bytes = {1: 4, 2: 4 + 2}.get(size, size) + (size if bias else 0)
    m, n, k = int(m), int(n), int(k)
    best = {}
    for t in gemm_tile_candidates(m, n, k, c_bytes, size, most):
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
