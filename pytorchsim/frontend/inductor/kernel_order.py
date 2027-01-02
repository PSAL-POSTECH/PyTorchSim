"""The order XLA runs a graph's kernels in: its DefaultMemoryScheduler (xla/service/hlo_memory_scheduler.cc), the list
schedule, the depth-first one or the graph's own post-order, whichever has the lowest peak."""

import math


def _tile(n, least, most):
    """The elements a tile has on a side of `n`: `most`, or on a shorter one the next power of two, `least` at least."""
    return most if n > most else max(least, 1 << (n - 1).bit_length())


def tiled_bytes(sizes, strides, itemsize):
    """The bytes a v6e tensor takes: its last two dimensions fill tiles of 8 rows by 128 lanes, one alone of 1024, a
    shorter side the next power of two (the T(8,128), T(2,128), T(1024) and T(128) of its HLO layouts), but no fewer
    rows than fill a word of 32 bits in each lane."""
    return tiled_elements(sizes, strides, max(4 // itemsize, 1)) * itemsize


def tiled_elements(sizes, strides, word=1):
    """The elements tiled_bytes counts, `word` of them to a word of a lane."""
    dims = [n for _, n in sorted((stride, n) for n, stride in zip(sizes, strides) if n != 1)] or [1]
    return _up(dims[0], _tile(dims[0], 128 * word, 1024)) if len(sizes) == 1 else _in_tiles(dims, word)


def _up(n, tile):
    """`n` rounded up to a multiple of `tile`."""
    return -(-n // tile) * tile


def _in_tiles(dims, word):
    """The elements in the tiles of a tensor of `dims`, the innermost first."""
    rows = dims[1] if len(dims) > 1 else 1
    return _up(dims[0], 128) * _up(rows, _tile(rows, word, 8)) * math.prod(dims[2:])
