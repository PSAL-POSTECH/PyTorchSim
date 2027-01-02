"""The order XLA runs a graph's kernels in: its DefaultMemoryScheduler (xla/service/hlo_memory_scheduler.cc), the list
schedule, the depth-first one or the graph's own post-order, whichever has the lowest peak."""

import math


def _tile(n, least, most):
    """The elements a tile has on a side of `n`: `most`, or on a shorter one the next power of two, `least` at least."""
    return most if n > most else max(least, 1 << (n - 1).bit_length())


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
