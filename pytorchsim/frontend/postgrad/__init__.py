"""The graph passes after AOTAutograd, run as npu's device_custom_pass (graphs that hold an npu tensor):

    complex_to_real.py            npu complex values as real [..., 2] pairs
    should_reinplace_scatter.py   replaces Inductor's reinplace rule for a scatter chain
"""

from pytorchsim.frontend import GraphModulePasses
from pytorchsim.frontend.postgrad import should_reinplace_scatter
from pytorchsim.frontend.postgrad.complex_to_real import complex_to_real

PASSES = GraphModulePasses(__file__, [complex_to_real], cleanup=True)


def install():
    """Patch the reinplace rule; PASSES is registered with npu's scheduling (inductor/scheduling.py)."""
    should_reinplace_scatter.install()
