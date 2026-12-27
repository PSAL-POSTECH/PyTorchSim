"""The runner PTB's Triton driver launches a compiled kernel through (driver.set_launcher): the binary and
kernel.json it is handed become a workdir, and the launch runs on the functional device and, in timing mode,
TOGSim. Inductor's benchmarker for npu (benchmark) times a choice's launch on TOGSim alone."""

import base64
import hashlib
import json
import math
import os
import threading

from filelock import FileLock

from pytorchsim import config
from pytorchsim.simulator import functional, timing, wallclock
from pytorchsim.simulator.timing import session

logger = config.setup_logger()

LOCK_TIMEOUT = 600
_AXES = ("x", "y", "z")
META_JSON = "meta.json"
_MEASURED = threading.local()
_named = []


def install():
    """Register run_launch as the runner of PTB's Triton driver, and benchmark as Inductor's benchmarker for npu."""
    from torch._inductor.runtime.benchmarking import register_benchmarker
    from triton.backends.pytorchsim.driver import set_launcher

    set_launcher(run_launch)
    register_benchmarker("npu", benchmark, override=True)


def benchmark(benchmarker, fn, *, warmup, rep, **kwargs):
    """fn's launches, each run once on TOGSim alone: their cycles, as Inductor's ms (only the order is read); inf
    when nothing was timed. One call: a simulated launch takes the same cycles every time."""
    _MEASURED.cycles = []
    try:
        fn()
        cycles = _MEASURED.cycles
    finally:
        _MEASURED.cycles = None
    return sum(cycles) * 1e-6 if cycles else float("inf")


def name_launch(names, cross_program_prefetch=False, asynchronous=None):
    """The generated wrapper's line before a Triton kernel's call: {parameter: buffer} of the launch that follows,
    whether it loads what the program finds on chip, so its cycles are counted apart from the program's, and, where it
    runs beside the launches after it, the name join_launch waits for it by."""
    _named[:] = [(names, cross_program_prefetch, asynchronous)]


def join_launch(name):
    """The generated wrapper's line before the call of a kernel that needs asynchronous launch `name` done: TOGSim's
    session waits for it. Outside a session every launch has ended when it returns."""
    if config.pytorchsim_timing_mode and session.get_tog_simulator() is not None:
        session.join_kernel(name)


def run_launch(binary, kernel_object, grid, args, artifacts=None):
    """One launch over `grid`: the functional device first, so the tensors hold real values even if TOGSim fails,
    then (timing mode) TOGSim; returns TOGSim's result, None otherwise or when the launch is queued on the open
    simulator."""
    manifest = json.loads(kernel_object)
    workdir = _get_workdir(binary, kernel_object, manifest, artifacts)
    args = _by_value(args)
    meta = _get_meta(manifest, grid, args)
    if getattr(_MEASURED, "cycles", None) is not None:
        _MEASURED.cycles.append(_measure(workdir, meta, args))
        return None
    named, cross_program_prefetch, asynchronous = _named.pop() if _named else ({}, False, None)
    names = [named.get(p) for p in meta["call_params"]]
    kernel_name = manifest["name"]
    if config.pytorchsim_functional_mode:
        with wallclock.span(wallclock.FUNCTIONAL, kernel_name):
            written = functional.run(workdir, meta, args)
        logger.info("[%s] %s wrote %s", functional.device().TAG, kernel_name, written)
    else:
        logger.warning("[%s] %s: functional mode is off, so the output tensors keep "
                       "whatever they held", functional.device().TAG, kernel_name)

    if not config.pytorchsim_timing_mode:
        logger.warning("[timing] %s: timing mode is off, so no cycles are reported", kernel_name)
        return None
    _store_meta(workdir, meta, args, names)
    with session.launch_apart(cross_program_prefetch), session.launch_asynchronous(asynchronous):
        result = timing.run(workdir, meta, args, names)
    if result is None:
        logger.info("[TOGSim] %s queued on the open TOGSimulator; the stream's cycles are reported "
                    "when the simulator closes", kernel_name)
    else:
        logger.info("[TOGSim] %s simulated: %d cycles", kernel_name, result["total_cycles"])
    return result


def _measure(workdir, meta, args):
    """The cycles of a launch being benchmarked: timing.run as a benchmark (TOGSim alone, never queued on an open
    session, no log or npuwattch entry), no functional run (its operands are random); inf when it does not simulate."""
    try:
        return timing.run(workdir, meta, args, benchmark=True)["total_cycles"]
    except (RuntimeError, FileNotFoundError) as e:
        logger.warning("[select] %s not timed: %s", meta["kernel_name"], e)
        return float("inf")


def _store_meta(workdir, meta, args, names):
    """workdir/meta.json, once: the launch's meta with each tensor's sizes and buffer, which npuwattch reads."""
    import torch

    path = os.path.join(workdir, META_JSON)
    if os.path.exists(path):
        return
    tensors = [(i, a) for i, a in enumerate(args) if torch.is_tensor(a)]
    stored = dict(meta, args=[dict(m, sizes=list(t.shape), buffer=names[i] if names else None)
                              for m, (i, t) in zip(meta["args"], tensors)])
    with open(path + ".tmp", "w") as f:
        json.dump(stored, f)
    os.replace(path + ".tmp", path)


def _get_workdir(binary, kernel_object, manifest, artifacts):
    """The directory of this binary's kernel object, one per (ELF, kernel.json) under the dump path, written
    once, with the other files its object names beside it."""
    key = hashlib.sha256(bytes(binary) + kernel_object.encode()).hexdigest()[:11]
    workdir = os.path.join(config.get_dump_path(), f"triton_{key}")
    os.makedirs(workdir, exist_ok=True)
    arts = manifest["artifacts"]
    files = {arts[functional.device().EXECUTABLE]: bytes(binary), "kernel.json": kernel_object.encode()}
    for item in json.loads(artifacts).values() if artifacts else ():
        files[item["name"]] = base64.b64decode(item["data"])
    with FileLock(os.path.join(workdir, ".launch.lock"), timeout=LOCK_TIMEOUT):
        for name, data in files.items():
            path = os.path.join(workdir, name)
            if not os.path.exists(path):
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path + ".tmp", "wb") as f:
                    f.write(data)
                os.chmod(path + ".tmp", 0o755)
                os.replace(path + ".tmp", path)
    return workdir


def _by_value(args):
    """`args` with each CPU scalar tensor as its Python number: Inductor passes one by value, and the kernel
    object lists it among the scalars."""
    import torch
    return tuple(a.item() if torch.is_tensor(a) and a.device.type == "cpu" and a.dim() == 0 else a for a in args)


def _get_meta(manifest, grid, args):
    """The launch's meta, as the functional and timing runners read it: the manifest's tensors by role,
    dtype and storage span, its scalars ({name, ctype, default}), the constexprs it was built with, each
    argument's parameter name in order, the launch's extents per axis."""
    import torch

    tensors = iter(manifest["args"])
    scalars = iter(manifest.get("scalars", ()))
    call_params = [next(tensors)["name"] if torch.is_tensor(a) else next(scalars)["name"] for a in args]
    axes = manifest["abi"]["parallel_axes"]
    return {
        "kernel_name": manifest["name"],
        "args": [{"name": a["name"], "role": a["role"], "dtype": a["dtype"],
                  "numel": math.prod(a["shape"]), "sizes": None} for a in manifest["args"]],
        "call_params": call_params,
        "launch_grid": tuple(int(g) for g in grid),
        "launch_extents": [int(grid[_AXES.index(a)]) for a in axes],
        "scalars": [dict(x) for x in manifest.get("scalars", ())],
        "constexprs": dict(manifest.get("constexprs", {})),
    }
