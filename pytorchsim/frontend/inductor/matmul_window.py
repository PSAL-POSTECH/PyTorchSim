"""The cycles XLA expects of a matmul's window on a TPU, by which it picks one: the convolution rule of
tpu-reversing-notes (CWN-12 to CWN-37), of a window of m x n elements of the output and k of the summed dimension."""

from typing import NamedTuple



class Load(NamedTuple):
    """A tensor a side of the matmul is computed from: elements a 4-byte word holds, whether it is in the scratchpad,
    whether it has every element of a matrix (else it is broadcast), whether its elements are over the lanes (None: it
    has one a matrix), whether it has others for each matrix of a batch (else it is spread over them), and, where it is
    joined to others along k, its (first element, elements) there; turned: whether it lies in another order than read."""
    pack: int
    on_chip: bool
    whole: bool = True
    over_lanes: bool = True
    each: bool = True
    part: tuple = None
    turned: bool = False

    @property
    def full(self):
        """Whether it has every element of the operand."""
        return self.whole and self.each
