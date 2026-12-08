"""npu's Inductor backend: upstream's Triton scheduling and Python wrapper as they are, no-op device overrides, and
the post-grad passes as its custom pass."""

from torch._inductor.codegen.common import (
    NoOpDeviceOpOverrides,
    register_backend_for_device,
    register_device_op_overrides,
)
from torch._inductor.codegen.triton import TritonScheduling
from torch._inductor.codegen.wrapper import PythonWrapperCodegen


def install():
    """Register npu with Inductor: upstream's scheduling and wrapper, no-op device overrides, the post-grad passes
    for npu graphs."""
    from pytorchsim.frontend.postgrad import PASSES

    register_backend_for_device("npu", TritonScheduling, PythonWrapperCodegen, device_custom_pass=PASSES)
    register_device_op_overrides("npu", NoOpDeviceOpOverrides())
