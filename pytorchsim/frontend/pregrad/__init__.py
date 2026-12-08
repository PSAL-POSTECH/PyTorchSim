"""The graph passes before AOTAutograd, Inductor's pre_grad_custom_pass:

    remove_kv_copies.py    repeat_kv's copies of the key and value heads go; the npu SDPA reads the shared ones
"""

from pytorchsim.frontend import GraphPasses, append_pass
from pytorchsim.frontend.pregrad.remove_kv_copies import remove_kv_copies

PASSES = GraphPasses(__file__, [remove_kv_copies])


def install():
    """Add PASSES to pre_grad_custom_pass, after any pass already there."""
    append_pass("pre_grad_custom_pass", PASSES)
