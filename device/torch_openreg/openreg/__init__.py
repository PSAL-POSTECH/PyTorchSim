import torch

import torch_openreg._C  # type: ignore[misc]
from . import meta
from .amp import get_amp_supported_dtype


_initialized = False
_SESSION = ("get_tog_simulator", "set_tog_simulator", "synchronize", "launch_kernel", "TOGSimulator",
            "get_launch_context", "launch_context", "launch_model")
_is_in_bad_fork = getattr(torch_openreg._C, "_isInBadFork", lambda: False)


class device:
    r"""Context-manager that changes the selected device.

    Args:
        device (torch.device or int): device index to select. It's a no-op if
            this argument is a negative integer or ``None``.
    """

    def __init__(self, device):
        self.idx = torch.accelerator._get_device_index(device, optional=True)
        self.prev_idx = -1

    def __enter__(self):
        self.prev_idx = torch_openreg._C._exchangeDevice(self.idx)

    def __exit__(self, type, value, traceback):
        self.idx = torch_openreg._C._set_device(self.prev_idx)
        return False


def is_available():
    return True


def device_count() -> int:
    return torch_openreg._C._get_device_count()


def current_device():
    return torch_openreg._C._get_device()


# LITERALINCLUDE START: PYTHON SET DEVICE FUNCTION
def set_device(device) -> None:
    if device >= 0:
        torch_openreg._C._set_device(device)


# LITERALINCLUDE END: PYTHON SET DEVICE FUNCTION


def init():
    _lazy_init()


def is_initialized():
    return _initialized and not _is_in_bad_fork()


def _lazy_init():
    global _initialized
    if is_initialized():
        return
    if _is_in_bad_fork():
        raise RuntimeError(
            "Cannot re-initialize OpenReg in forked subprocess. To use OpenReg with "
            "multiprocessing, you must use the 'spawn' start method"
        )
    torch_openreg._C._init()
    _initialized = True


def sim_address(tensor):
    """The simulated DRAM address of `tensor`'s first element: its storage's range, given when the storage was
    allocated and returned when it is freed, plus the tensor's byte offset in it. TOGSim places it there."""
    if tensor.device.type != "npu":
        raise ValueError(f"sim_address: a {tensor.device} tensor has no simulated DRAM address, only an npu one")
    return torch_openreg._C._sim_address(tensor.data_ptr())


def sim_address_alignment():
    """Alignment in bytes of every storage's simulated DRAM range; a view's address may be less aligned."""
    return torch_openreg._C._sim_address_alignment()


def __getattr__(name):
    """torch.npu's TOGSim session API, pytorchsim.simulator.timing.session's, imported at its first use."""
    if name in _SESSION:
        from pytorchsim.simulator.timing import session

        return getattr(session, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _inductor_backend_init():
    """Inductor's hook, called at the first Inductor compile."""
    from pytorchsim import frontend

    frontend.install()


from .random import *  # noqa: F403


__all__ = [
    "device",
    "device_count",
    "current_device",
    "set_device",
    "initial_seed",
    "is_available",
    "init",
    "is_initialized",
    "random",
    "manual_seed",
    "manual_seed_all",
    "get_rng_state",
    "set_rng_state",
    "sim_address",
    "sim_address_alignment",
]
