"""What npu registers with TorchDynamo: its DeviceInterface."""

import torch
import torch_openreg._C
from torch._dynamo.device_interface import DeviceInterface, register_interface_for_device
from torch.utils._triton import has_triton


class NPUDeviceInterface(DeviceInterface):
    """npu's answers to the device questions torch.compile asks."""

    device = torch.npu.device
    current_device = staticmethod(torch.npu.current_device)
    set_device = staticmethod(torch.npu.set_device)
    exchange_device = staticmethod(torch_openreg._C._exchangeDevice)
    maybe_exchange_device = staticmethod(torch_openreg._C._exchangeDevice)
    device_count = staticmethod(torch.npu.device_count)
    is_available = staticmethod(torch.npu.is_available)

    @staticmethod
    def is_triton_capable(device=None):
        return True


def install():
    """Register npu, and drop the has_triton answer cached without it."""
    register_interface_for_device("npu", NPUDeviceInterface)
    has_triton.cache_clear()
