# Registers the npu device; torch.compile's part waits for _dynamo_init and openreg._inductor_backend_init.
import os
import sys

import torch


if sys.platform == "win32":
    from ._utils import _load_dll_libraries

    _load_dll_libraries()
    del _load_dll_libraries

import torch_openreg._C  # type: ignore[misc]
import torch_openreg.openreg
from torch_openreg import _dynamo_init


torch.utils.rename_privateuse1_backend("npu")
torch._register_device_module("npu", torch_openreg.openreg)
torch.utils.generate_methods_for_privateuse1_backend(for_storage=True)

sys.modules["torch.npu"] = torch_openreg.openreg
sys.path.append(os.environ.get("TORCHSIM_DIR", "/workspace/PyTorchSim"))
_dynamo_init.register_import_hook()

# LITERALINCLUDE START: OCCL BACKEND REGISTRATION
if torch.distributed.is_available():
    try:
        from torch_openreg._C import ProcessGroupOCCL

        def _create_occl_backend(store, rank, size, timeout):
            return ProcessGroupOCCL(store, rank, size, timeout)

        torch.distributed.Backend.register_backend(
            "occl", _create_occl_backend, devices=["npu"]
        )
    except Exception as e:
        raise RuntimeError("Failed to register 'occl' process group backend.") from e
# LITERALINCLUDE END: OCCL BACKEND REGISTRATION


# LITERALINCLUDE START: AUTOLOAD
def _autoload():
    # It is a placeholder function here to be registered as an entry point.
    pass


# LITERALINCLUDE END: AUTOLOAD
