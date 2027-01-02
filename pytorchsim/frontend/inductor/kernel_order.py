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


def slice_bytes(sizes, strides, itemsize):
    """The bytes XLA counts of a slice: tiled_bytes', but a dimension it takes one index of stays one of its tiles', as in
    bf16[1024,128,32,1]{0,3,2,1:T(2,128)(2,1)}, the first elements of 32 pairs."""
    word = max(4 // itemsize, 1)
    return (_in_tiles([n for _, n in sorted(zip(strides, sizes))], word) if len(sizes) > 1
            else tiled_elements(sizes, strides, word)) * itemsize


def picked_bytes(rows, sizes, strides, at, itemsize):
    """The bytes XLA counts of a table whose dimension `at` an index picks `rows`, a list of sizes, of: the result's, in
    whole tiles, and where a tile holds several rows of the table one of 8 rows for each. None for picked elements."""
    order = [d for _, d in sorted((stride, d) for d, stride in enumerate(strides) if sizes[d] != 1)]
    place = order.index(at)
    if not place:
        return None
    result = [*(sizes[d] for d in order[:place]), *reversed(rows), *(sizes[d] for d in order[place + 1:])]
    return tiled_bytes(result, range(1, len(result) + 1), itemsize) * (8 if place == 1 else 1)


def element_bytes(sizes, itemsize):
    """The bytes XLA counts of a table of which an index picks, or writes, each element of a tensor of `sizes`: a tile
    of 8 by 128 for each, those that pad the tensor too."""
    return tiled_bytes(sizes, range(len(sizes), 0, -1), itemsize) * 1024
