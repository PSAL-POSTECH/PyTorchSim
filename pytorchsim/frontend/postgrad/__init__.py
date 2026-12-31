"""The graph passes after AOTAutograd, run as npu's device_custom_pass (graphs that hold an npu tensor):

    attention_in_parts.py         an SDPA of concatenated queries and keys reads their parts
    complex_to_real.py            npu complex values as real [..., 2] pairs
    compute_dot_operands.py       the elementwise ops a dot reads, computed in the dot's own kernel
    int8_matmul.py                an int8 matmul widened to int32 as aten._int_mm, which has an mm template
    should_reinplace_scatter.py   replaces Inductor's reinplace rule for a scatter chain
"""

from pytorchsim.frontend import GraphModulePasses
from pytorchsim.frontend.postgrad import should_reinplace_scatter
from pytorchsim.frontend.postgrad.attention_in_parts import attention_in_parts
from pytorchsim.frontend.postgrad.complex_to_real import complex_to_real
from pytorchsim.frontend.postgrad.compute_dot_operands import compute_dot_operands
from pytorchsim.frontend.postgrad.int8_matmul import int8_matmul

PASSES = GraphModulePasses(__file__, [complex_to_real, int8_matmul, attention_in_parts, compute_dot_operands], cleanup=True)


def install():
    """Patch the reinplace rule; PASSES is registered with npu's scheduling (inductor/scheduling.py)."""
    should_reinplace_scatter.install()
