"""The graph passes after AOTAutograd, run as npu's device_custom_pass (graphs that hold an npu tensor):

    assign_layouts.py             the slot of every tensor in the scratchpad, and copies where a reader wants another
    attention_in_parts.py         an SDPA of concatenated queries and keys reads their parts
    complex_to_real.py            npu complex values as real [..., 2] pairs, inputs as two planes
    compute_dot_operands.py       the elementwise ops a dot reads, computed in the dot's own kernel
    copy_held.py                  what a loop over a gather holds, copied in a kernel of its own first
    divide_once.py                a quotient divided again, as one divide by the product of the divisors
    int8_matmul.py                an int8 matmul widened to int32 as aten._int_mm, which has an mm template
    move_conversions.py           a conversion or a repeat on the side of its neighbor XLA's movers put it
    narrow_convolution.py         a slice of a convolution as a smaller one, and one output position as its taps
    split_int64.py                arithmetic on 64-bit integers in steps of 32 bits (long_steps.py)
    separate_scatters.py          a tile cut by a scatter or a repeat, a slice a broadcast repeats, a reduced cat's parts
    subtract_once.py              a softmax's input less a value it loses again, without it
    strided_pointwise_conv.py     a strided conv2d of one pixel as stride 1 of the pixels it reads, a matmul
    should_reinplace_scatter.py   replaces Inductor's reinplace rule for a scatter chain
"""

from pytorchsim.frontend import GraphModulePasses
from pytorchsim.frontend.postgrad import should_reinplace_scatter
from pytorchsim.frontend.postgrad.attention_in_parts import attention_in_parts
from pytorchsim.frontend.postgrad.assign_layouts import assign_layouts, open_calls, sort_whole_rows
from pytorchsim.frontend.postgrad.complex_to_real import complex_to_real
from pytorchsim.frontend.postgrad.compute_dot_operands import compute_dot_operands
from pytorchsim.frontend.postgrad.copy_held import copy_held
from pytorchsim.frontend.postgrad.divide_once import divide_once
from pytorchsim.frontend.postgrad.int8_matmul import int8_matmul
from pytorchsim.frontend.postgrad.move_conversions import move_conversions
from pytorchsim.frontend.postgrad.narrow_convolution import narrow_convolution, write_folded
from pytorchsim.frontend.postgrad.separate_scatters import separate_scatters
from pytorchsim.frontend.postgrad.split_int64 import split_int64
from pytorchsim.frontend.postgrad.strided_pointwise_conv import strided_pointwise_conv
from pytorchsim.frontend.postgrad.subtract_once import subtract_once

PASSES = GraphModulePasses(
    __file__, [complex_to_real, divide_once, subtract_once, move_conversions, int8_matmul, narrow_convolution,
               strided_pointwise_conv, attention_in_parts, separate_scatters, sort_whole_rows, split_int64,
               assign_layouts, write_folded, compute_dot_operands, copy_held],
    opens=open_calls, cleanup=True)


def install():
    """Patch the reinplace rule; PASSES is registered with npu's scheduling (inductor/scheduling.py)."""
    should_reinplace_scatter.install()
