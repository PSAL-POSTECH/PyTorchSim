"""Which steps of an attention XLA computes again and which it writes, as TpuPriorityFusionQueue decides on a v6e: the
scores S, the differences D from their rows' maxima, the sums T of exp(D), and the product V of exp(D) / T with the
values. The cycles are its CostModel's (matmul_fusion.py), read from libtpu 0.0.54 and its log. Pure arithmetic."""



class Attention:
    """[heads, rows, width] by [groups, keys, width], and its kernels: sizes in chunks of a head's, or a group's.
    shared: one matrix of keys whatever heads a window has. turned: the matmul can transpose the keys itself. swaps: the
    matmul rotates the keys, not the queries, over the batch."""
