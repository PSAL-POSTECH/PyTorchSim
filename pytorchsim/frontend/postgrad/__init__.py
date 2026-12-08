"""The graph passes after AOTAutograd, Inductor's post_grad_custom_post_pass:

    complex_to_real.py   npu complex values as real [..., 2] pairs
"""

from pytorchsim.frontend import GraphPasses, append_pass
from pytorchsim.frontend.postgrad.complex_to_real import complex_to_real

PASSES = GraphPasses(__file__, [complex_to_real], cleanup=True)


def install():
    """Add PASSES to post_grad_custom_post_pass, after any pass already there."""
    append_pass("post_grad_custom_post_pass", PASSES)
