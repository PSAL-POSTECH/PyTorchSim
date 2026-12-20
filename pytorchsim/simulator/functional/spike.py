"""Spike: the compiler's Spike launcher (its runtime/spike.py) run over a launch's whole grid on the ELF QEMU
runs, under the same options, with the compiler's Spike and pk."""

from pytorchsim import config
from pytorchsim.backend import compiler_bridge
from pytorchsim.simulator.functional import qemu

TAG = "Spike"
EXECUTABLE = qemu.EXECUTABLE


def launch(obj_dir, manifest, runtime, raw_paths, log, scalar_values=None, grid=None):
    """Run the whole launch grid on Spike and pk, leaving each written argument in its .raw."""
    elf, run = qemu.riscv_inputs(obj_dir, manifest, error())
    tools = compiler_bridge.toolchain()
    return launcher().launch(elf, manifest, runtime, raw_paths, run, spike=tools.SPIKE, pk=tools.PK, log=log,
                             want_jobs=config.CONFIG_QEMU_JOBS, scalar_values=scalar_values, grid=grid)


def error():
    return launcher().SpikeError


def launcher():
    """The compiler's Spike launcher module, from the checkout TORCHSIM_COMPILE_DIR names."""
    return compiler_bridge.compiler_module("runtime.spike")
