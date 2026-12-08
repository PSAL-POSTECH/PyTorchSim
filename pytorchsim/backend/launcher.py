"""The runner PTB's Triton driver launches a compiled kernel through (driver.set_launcher): the ELF and
kernel.json it is handed become a workdir, and the launch runs on Spike and, in timing mode, TOGSim."""

import base64
import hashlib
import json
import math
import os

from filelock import FileLock

from pytorchsim import config
from pytorchsim.backend import compiler_input
from pytorchsim.simulator import functional, timing, wallclock

logger = config.setup_logger()

LOCK_TIMEOUT = 600
_AXES = ("x", "y", "z")


def install():
    """Register run_launch as the runner of PTB's Triton driver."""
    from triton.backends.pytorchsim.driver import set_launcher

    set_launcher(run_launch)


def run_launch(binary, kernel_object, grid, args, artifacts=None):
    """One launch over `grid`: Spike first, so the tensors hold real values even if TOGSim fails, then (timing
    mode) TOGSim; returns TOGSim's result, None otherwise or when the launch is queued on the open simulator."""
    manifest = json.loads(kernel_object)
    workdir = _get_workdir(binary, kernel_object, manifest, artifacts)
    meta = _get_meta(manifest, grid, args)
    kernel_name = manifest["name"]
    if config.pytorchsim_functional_mode:
        with wallclock.span(wallclock.SPIKE, kernel_name):
            written = functional.run(workdir, meta, args)
        logger.info("[Spike] %s wrote %s", kernel_name, written)
    else:
        logger.warning("[Spike] %s: functional mode is off, so the output tensors keep "
                       "whatever they held", kernel_name)

    if not config.pytorchsim_timing_mode:
        logger.warning("[timing] %s: timing mode is off, so no cycles are reported", kernel_name)
        return None
    result = timing.run(workdir, meta, args, None)
    if result is None:
        logger.info("[TOGSim] %s queued on the open TOGSimulator; the stream's cycles are reported "
                    "when the simulator closes", kernel_name)
    else:
        logger.info("[TOGSim] %s simulated: %d cycles", kernel_name, result["total_cycles"])
    return result


def _store_meta(workdir, meta, args, names):
    """workdir/meta.json, once: the launch's meta with each tensor's sizes and buffer, which npuwattch reads."""
    import torch

    path = os.path.join(workdir, compiler_input.META_JSON)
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
    files = {arts["elf"]: bytes(binary), "kernel.json": kernel_object.encode()}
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
        "numels": {},
        "template_grid": None,
        "launch_grid": tuple(int(g) for g in grid),
        "launch_extents": [int(grid[_AXES.index(a)]) for a in axes],
        "scalars": [dict(x) for x in manifest.get("scalars", ())],
        "constexprs": dict(manifest.get("constexprs", {})),
    }
