"""The host: the compiler's launcher (its runtime/host.py) run over a launch's whole grid on the kernel
object's host_binary, leaving what QEMU leaves. A kernel object built without the host lowering is refused."""

from pytorchsim.backend import compiler_bridge

TAG = "host"
EXECUTABLE = "host_binary"


def launch(obj_dir, manifest, runtime, raw_paths, log, scalar_values=None, grid=None):
    """Run the whole launch grid on the host binary, leaving each written argument in its .raw."""
    ko = compiler_bridge.compiler_contract("kernel_object")
    try:
        binary = ko.artifact(obj_dir, EXECUTABLE, manifest=manifest)
    except ko.ObjectError as e:
        raise error()(f"{e} The host device needs a kernel compiled with pytorchsim_lowering=host") from None
    return launcher().launch(binary, manifest, runtime, raw_paths, log=log, scalar_values=scalar_values, grid=grid)


def error():
    return launcher().HostError


def launcher():
    """The compiler's host launcher module, from the checkout TORCHSIM_COMPILE_DIR names."""
    return compiler_bridge.compiler_module("runtime.host")
