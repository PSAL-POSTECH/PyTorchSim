"""QEMU: the compiler's launcher (its runtime/qemu.py) run over a launch's whole grid, under the
options the kernel object was compiled for, with the compiler's qemu-riscv64."""

from pytorchsim import config
from pytorchsim.backend import compiler_bridge

TAG = "QEMU"
EXECUTABLE = "elf"


def launch(obj_dir, manifest, runtime, raw_paths, log, scalar_values=None, grid=None):
    """Run the whole launch grid with the compiler's launcher, under the options the object was
    compiled for, leaving each written argument in its .raw."""
    elf, run = riscv_inputs(obj_dir, manifest, error())
    tools = compiler_bridge.toolchain()
    return launcher().launch(elf, manifest, runtime, raw_paths, run, qemu=tools.QEMU, log=log,
                             want_jobs=config.CONFIG_QEMU_JOBS, scalar_values=scalar_values, grid=grid)


def riscv_inputs(obj_dir, manifest, err):
    """The ELF's path and the run options (model, machine config) of the kernel object in `obj_dir`, which QEMU
    and Spike both run; a missing artifact or machine raises `err`."""
    ko = compiler_bridge.compiler_contract("kernel_object")
    try:
        return (ko.artifact(obj_dir, EXECUTABLE, manifest=manifest),
                compiler_bridge.run_options(obj_dir, manifest, ko.QEMU_OPTIONS))
    except (ko.ObjectError, compiler_bridge.NoTarget) as e:
        raise err(str(e)) from None


def error():
    return launcher().QemuError


def launcher():
    """The compiler's QEMU launcher module, from the checkout TORCHSIM_COMPILE_DIR names."""
    return compiler_bridge.compiler_module("runtime.qemu")
