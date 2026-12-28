"""A graph's inputs read from DRAM ahead of the kernel that wants them (graph_memory plans them), as v6e XLA's
copy-start and copy-done: TOGSim runs the copy beside the kernels launched after it, and its reader waits for it."""

import os
import subprocess

from pytorchsim import config, contract
from pytorchsim.backend import compiler_bridge
from pytorchsim.simulator import placement, timing

logger = config.setup_logger()

NAME = "copy_ahead"
_UNDER_WAY = {}


def start(tensors):
    """The generated wrapper's line before the kernel these copies start with: on the open TOGSimulator one copy a
    tensor, beside what follows; without one each is simulated alone, as every launch is."""
    import torch

    if not config.pytorchsim_timing_mode:
        return
    sim = torch.npu.get_tog_simulator()
    for t in tensors:
        tog = os.path.join(_launch_files(t), "tile_graph.onnx")
        if sim is None:
            result = timing.simulate_standalone(_workdir(), os.path.dirname(tog), "")
            logger.info("[TOGSim] %s of %s simulated: %d cycles", NAME, list(t.shape), result["total_cycles"])
            continue
        stream, timestamp = torch.npu.get_launch_context()
        _UNDER_WAY[id(sim), t.data_ptr()] = sim.launch_kernel_async(torch.npu.current_device(), stream, tog, timestamp)


def wait(sim, args):
    """Hold the open simulator's stream until the copies of the tensors in `args` still under way have ended."""
    import torch

    for a in args:
        copy = _UNDER_WAY.pop((id(sim), a.data_ptr()), None) if torch.is_tensor(a) else None
        if copy is not None:
            sim.join_kernel(torch.npu.current_device(), torch.npu.get_launch_context()[0], copy)


def _launch_files(tensor):
    """The launch directory of one copy: the shared tile graph, its shape, and `tensor`'s bytes and address."""
    from torch._prims_common import compute_required_storage_length

    ko = compiler_bridge.compiler_contract("kernel_object")
    size = tensor.dtype.itemsize
    span = compute_required_storage_length(tensor.shape, tensor.stride(), 0)
    record = {"param": None, "name": NAME, "shape": list(tensor.shape), "data_ptr": tensor.data_ptr()}
    mine = contract.new_launch_dir(_workdir(), timing.SHARED, {"kernel": NAME, "args": [record]})
    addr, most = _get_address(tensor)
    line = ko.tensor_addr_line("tensor", addr, span * size, min(addr & -addr or most, most), "in")
    for name, text in ((timing.SHAPE_TXT, f"{span}\n{size * 8}\n{compiler_bridge.target().vector_lanes}\n"),
                       (timing.TENSORS_TXT, f"{span * size}\n"), (timing.TENSOR_SHAPES_TXT, f"1 {span} {size}\n"),
                       (placement.tensor_addrs_file(), line)):
        with open(os.path.join(mine, name), "w") as f:
            f.write(text)
    return mine


def _get_address(tensor):
    """(address, largest alignment) of `tensor` in simulated DRAM, the device allocator's."""
    import torch
    return torch.npu.sim_address(tensor), torch.npu.sim_address_alignment()


def _workdir():
    """The directory of the copies' tile graph under the dump path, built once: it computes nothing, so its cycle and
    unit tables are empty."""
    from filelock import FileLock

    d = os.path.join(config.get_dump_path(), NAME)
    os.makedirs(d, exist_ok=True)
    with FileLock(os.path.join(d, timing.LOCK_NAME), timeout=timing.LOCK_TIMEOUT):
        if not os.path.exists(os.path.join(d, timing.TOG_SO)):
            source = os.path.join(os.path.dirname(os.path.abspath(__file__)), NAME + ".cpp")
            for table in (timing.CYCLE_TSV, timing.UNITS_TSV):
                open(os.path.join(d, table), "w").close()
            tools, built = compiler_bridge.toolchain(), os.path.join(d, timing.TOG_SO + ".tmp")
            subprocess.run([tools.HOST_CXX, "-shared", "-fPIC", "-std=gnu++20", "-O2", "-I", tools.TOGSIM_INCLUDE,
                            source, "-o", built], check=True)
            os.replace(built, os.path.join(d, timing.TOG_SO))
    return d
