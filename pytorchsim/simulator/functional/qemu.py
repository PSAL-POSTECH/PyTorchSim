"""QEMU: the compiler's launcher (its runtime/qemu.py) run over a launch's whole grid, under the
options the kernel object was compiled for, with the compiler's qemu-riscv64."""

from pytorchsim import config
from pytorchsim.backend import compiler_bridge


def launch(obj_dir, manifest, runtime, raw_paths, log, scalar_values=None, grid=None):
    """Run the whole launch grid with the compiler's launcher, under the options the object was
    compiled for, leaving each written argument in its .raw."""
    ko = compiler_bridge.compiler_contract("kernel_object")
    elf = artifact(obj_dir, manifest, "elf", launcher().QemuError)
    try:
        run = compiler_bridge.run_options(obj_dir, manifest, ko.QEMU_OPTIONS)
    except compiler_bridge.NoTarget as e:
        raise launcher().QemuError(str(e)) from None
    tools = compiler_bridge.toolchain()
    return launcher().launch(elf, manifest, runtime, raw_paths, run, qemu=tools.QEMU, log=log,
                             want_jobs=config.CONFIG_QEMU_JOBS, scalar_values=scalar_values, grid=grid)


def artifact(obj_dir, manifest, kind, error):
    """The path of the manifest's `kind` artifact; a kernel object without it raises `error`."""
    ko = compiler_bridge.compiler_contract("kernel_object")
    try:
        return ko.artifact(obj_dir, kind, manifest=manifest)
    except ko.ObjectError as e:
        raise error(str(e)) from None


def launcher():
    """The compiler's QEMU launcher module, from the checkout TORCHSIM_COMPILE_DIR names."""
    return compiler_bridge.compiler_module("runtime.qemu")
