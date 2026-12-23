"""npu's DeviceInterface: what Dynamo and Inductor ask of the device, registered from Inductor's hook."""

import torch
import torch_openreg._C
from torch._dynamo.device_interface import DeviceInterface, register_interface_for_device
from torch._inductor.custom_graph_pass import get_hash_for_files
from torch.utils._triton import has_triton

from pytorchsim import config


class NPUDeviceProperties:
    """What Inductor reads of the device: a core of the simulated machine is a multiprocessor."""

    @property
    def multi_processor_count(self):
        return config.machine_cores()


class NPUDeviceInterface(DeviceInterface):
    """npu's answers to the device questions torch.compile asks."""

    device = torch.npu.device
    current_device = staticmethod(torch.npu.current_device)
    set_device = staticmethod(torch.npu.set_device)
    exchange_device = staticmethod(torch_openreg._C._exchangeDevice)
    maybe_exchange_device = staticmethod(torch_openreg._C._exchangeDevice)
    device_count = staticmethod(torch.npu.device_count)
    is_available = staticmethod(torch.npu.is_available)

    class Worker:
        @staticmethod
        def get_device_properties(device=None):
            return NPUDeviceProperties()

    @staticmethod
    def get_raw_stream(device_idx=None):
        """0: a launch runs to its end inside the launcher, on no stream PTB's driver reads."""
        return 0

    synchronize = staticmethod(torch.npu.synchronize)

    @classmethod
    def get_cache_system_info(cls):
        """The machine file's digest, in Inductor's system key: timings and picks cached for one machine are not
        handed to another stated in the same file."""
        return {"machine": get_hash_for_files((config.CONFIG_MACHINE_FILE,)).hex()}

    @staticmethod
    def is_bf16_supported(including_emulation=False):
        """Whether the machine's isa states zvfbfmin: its vector ops then take bf16 through conversions to f32,
        and its MXU takes bf16 words."""
        return "zvfbfmin" in config.CONFIG_MACHINE.isa

    @staticmethod
    def get_compute_capability(device=None):
        return 0

    @staticmethod
    def is_triton_capable(device=None):
        return True

    @staticmethod
    def is_gpu():
        return True


def install():
    """Register npu, rescan Inductor's GPU types in place (snapshotted when torch._inductor.utils was imported),
    and drop the has_triton answer cached without it."""
    from torch._inductor.utils import _gpu_types, GPU_TYPES

    register_interface_for_device("npu", NPUDeviceInterface)
    GPU_TYPES[:] = _gpu_types()
    has_triton.cache_clear()
