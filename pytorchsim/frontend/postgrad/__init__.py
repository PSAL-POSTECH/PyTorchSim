"""The graph passes after AOTAutograd, Inductor's post_grad_custom_post_pass:

    complex_to_real.py            npu complex values as real [..., 2] pairs
    should_reinplace_scatter.py   replaces Inductor's reinplace rule for a scatter chain
"""

from pytorchsim.frontend import GraphPasses, append_pass
from pytorchsim.frontend.postgrad import should_reinplace_scatter
from pytorchsim.frontend.postgrad.complex_to_real import complex_to_real

PASSES = GraphPasses(__file__, [complex_to_real], cleanup=True)


def install():
    """Add PASSES to post_grad_custom_post_pass, after any pass already there, and patch the reinplace rule."""
    append_pass("post_grad_custom_post_pass", PASSES)
    should_reinplace_scatter.install()
