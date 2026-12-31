"""The graph passes after AOTAutograd, run as npu's device_custom_pass (graphs that hold an npu tensor):

    complex_to_real.py            npu complex values as real [..., 2] pairs
    compute_dot_operands.py       the elementwise ops a dot reads, computed in the dot's own kernel
    int8_matmul.py                an int8 matmul widened to int32 as aten._int_mm, which has an mm template
    strided_pointwise_conv.py     a strided conv2d of one pixel as stride 1 of the pixels it reads, a matmul
    should_reinplace_scatter.py   replaces Inductor's reinplace rule for a scatter chain
"""

from pytorchsim.frontend import GraphModulePasses
from pytorchsim.frontend.postgrad import should_reinplace_scatter
from pytorchsim.frontend.postgrad.complex_to_real import complex_to_real
from pytorchsim.frontend.postgrad.compute_dot_operands import compute_dot_operands
from pytorchsim.frontend.postgrad.int8_matmul import int8_matmul
from pytorchsim.frontend.postgrad.strided_pointwise_conv import strided_pointwise_conv

PASSES = GraphModulePasses(
    __file__, [complex_to_real, int8_matmul, strided_pointwise_conv, compute_dot_operands], cleanup=True)


def install():
    """Patch the reinplace rule; PASSES is registered with npu's scheduling (inductor/scheduling.py)."""
    should_reinplace_scatter.install()
