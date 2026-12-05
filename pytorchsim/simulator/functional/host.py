"""The host: the compiler's launcher (its runtime/host.py) run over a launch's whole grid on the kernel
object's host_binary, leaving what QEMU leaves. A kernel object built without the host codegen is refused."""

from pytorchsim.backend import compiler_bridge
from pytorchsim.simulator.functional import qemu


def launch(obj_dir, manifest, runtime, raw_paths, log, scalar_values=None, grid=None):
    """Run the whole launch grid on the host binary, leaving each written argument in its .raw."""
    error = launcher().HostError
    try:
        binary = qemu.artifact(obj_dir, manifest, "host_binary", error)
    except error as e:
        raise error(f"{e} The host device needs a kernel compiled with pytorchsim_codegen=host "
                    f"(a cached QEMU-built kernel needs a fresh dump path)") from None
    return launcher().launch(binary, manifest, runtime, raw_paths, log=log, scalar_values=scalar_values,
                             grid=grid)


def launcher():
    """The compiler's host launcher module, from the checkout TORCHSIM_COMPILE_DIR names."""
    return compiler_bridge.compiler_module("runtime.host")
