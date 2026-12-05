"""The functional path: a launch's tensors -> runtime/*.raw -> QEMU (qemu.py) or the host (host.py), by
pytorchsim_functional_device -> its tensors. run writes the inputs, runs QEMU and reads the outputs back; a launch whose shapes differ from the
compiled ones is refused; replay returns a saved run's outputs, opt-in (TORCHSIM_TRITON_REPLAY=1)."""

import os

from pytorchsim import config, contract
from pytorchsim.backend import compiler_bridge
from pytorchsim.contract import storage_span
from pytorchsim.simulator.functional import host, qemu
from pytorchsim.simulator.placement import ShapeMismatch, tensor_args, write_tensor_addrs  # noqa: F401

logger = config.setup_logger()

REPLAY_DIR = ".triton_replay"


def device():
    """The launcher module of the functional device the run asks for: qemu or host. No fallback between them."""
    return {"qemu": qemu, "host": host}[config.pytorchsim_functional_device]


def run(workdir, meta, args):
    """Execute the kernel on the launch's tensors. Returns the names written. Takes no lock: every
    file it writes is in this process's runtime_dir. Replay is off by default."""
    runtime = write_inputs(workdir, meta, args)

    key = None
    if os.environ.get("TORCHSIM_TRITON_REPLAY", "0") == "1":
        key = _replay_key(workdir, meta, runtime)
        if key and _replay(workdir, meta, runtime, key):
            logger.info("[%s] %s replayed %s (same ELF, same inputs)", tag(),
                        meta["kernel_name"], key)
            return read_outputs(workdir, meta, args)

    manifest = contract.kernel_object(workdir)
    if manifest is None:
        raise FileNotFoundError(
            f"{workdir} has no kernel.json -- compile the kernel first")
    raw_paths = {a["name"]: os.path.join(runtime, f"{a['name']}.raw")
                 for a in manifest["args"]}
    values = dict(zip(meta.get("call_params", ()), args))
    launcher = device()
    if launcher is host and config.pytorchsim_timing_mode:
        raise RuntimeError("TORCHSIM_FUNCTIONAL_DEVICE=host is functional only: run it with pytorchsim_timing_mode off "
                           "(TORCHSIM_TIMING_MODE=0), as the host build produces no TOG for TOGSim.")
    try:
        launcher.launch(workdir, manifest, runtime, raw_paths, logger.debug, scalar_values=values,
                        grid=meta.get("launch_grid"))
    except launcher.launcher().LaunchError as e:
        raise RuntimeError(f"[{tag()}] {meta['kernel_name']} failed:\n{e}") from None

    if key:
        _save_replay(workdir, meta, runtime, key)
    return read_outputs(workdir, meta, args)


def tag():
    """The log tag of the functional device: QEMU or host."""
    return "host" if config.pytorchsim_functional_device == "host" else "QEMU"


def write_inputs(workdir, meta, args):
    """Write every arg as runtime/<name>.raw, and placement's tensor addresses beside them. Returns
    the runtime directory. Inputs are scattered to the addresses the kernel computes; outputs are zeros."""
    import numpy as np
    import torch

    pairs = tensor_args(meta, args)
    _check(meta, pairs)

    runtime = contract.runtime_dir(workdir)
    write_tensor_addrs(workdir, meta, args)
    for m, t in pairs:
        path = os.path.join(runtime, f"{m['name']}.raw")
        if m["role"] not in ("in", "inout"):
            np.zeros(m["numel"], dtype=_np_dtype(m["dtype"])).tofile(path)
            continue
        _as_carrier(flat_input(m, t)).numpy().tofile(path)
    return runtime


def flat_input(m, t):
    """The launch tensor `t` of arg `m` as the kernel sees it: m's numel elements of t's storage from t's offset,
    what its .raw file holds -- the storage's own bytes between t's elements, so args that are views of one
    storage, placed overlapping, agree wherever the wrapper copies their .raw files over each other."""
    span = t.detach().as_strided((m["numel"],), (1,), t.storage_offset())
    return span.to("cpu").clone()


def read_outputs(workdir, meta, args):
    """Copy the .raw files QEMU wrote back into the launch's output tensors, gathered through
    their strides as they were scattered."""
    import numpy as np
    import torch

    runtime = contract.runtime_dir(workdir)
    written = []
    for m, t in tensor_args(meta, args):
        if m["role"] not in ("out", "inout"):
            continue
        path = os.path.join(runtime, f"{m['name']}.raw")
        flat = np.fromfile(path, dtype=_np_dtype(m["dtype"]))
        if flat.size != m["numel"]:
            raise RuntimeError(
                f"{path} holds {flat.size} element(s), expected {m['numel']} "
                f"-- the functional device did not write the whole tensor")
        stored = torch.from_numpy(flat)
        if stored.dtype != t.dtype:
            stored = stored.view(t.dtype)
        t.copy_(stored.as_strided(t.shape, t.stride()))
        written.append(m["name"])
    return written


def _check(meta, pairs):
    for m, t in pairs:
        if _storage_numel(t) != m["numel"]:
            raise ShapeMismatch(
                f"{meta['kernel_name']}: '{m['name']}' spans "
                f"{_storage_numel(t)} element(s) of storage, but the binary was "
                f"compiled for {m['numel']}. "
                f"the compiler bakes the extents and the grid into the kernel, so a "
                f"dynamic-shape graph reuses an ELF that does not fit. The timing "
                f"path does handle this (it takes the grid at run time); set "
                f"TORCHSIM_FUNCTIONAL_MODE=0 to study cycles alone, or keep "
                f"shapes static to check values.")
        if str(t.dtype).removeprefix("torch.") != m["dtype"]:
            raise ShapeMismatch(
                f"{meta['kernel_name']}: '{m['name']}' is {t.dtype}, but the "
                f"binary was compiled for {m['dtype']}")


def _storage_numel(t):
    """How many elements of storage `t` spans, to its last addressable one (not t.numel()):
    the length of its .raw file, as the compile side defines it."""
    return storage_span(t.shape, t.stride())


def _np_name(name):
    """The numpy dtype a .raw file holds `name`'s bits in, as the compiler's contract states it
    (kernel_object.NP_DTYPE: bf16 rides as uint16, bool as int8)."""
    table = compiler_bridge.compiler_contract("kernel_object").NP_DTYPE
    if name not in table:
        raise ShapeMismatch(f"{name} has no .raw form in the compiler's contract "
                            f"(it carries {sorted(table)})")
    return table[name]


def _np_dtype(name):
    import numpy as np
    return np.dtype(_np_name(name))


def _as_carrier(t):
    """`t` retyped to the dtype its .raw file holds, bit for bit: a view, never a conversion."""
    import torch

    name = str(t.dtype).removeprefix("torch.")
    carrier = _np_name(name)
    return t if carrier == name else t.view(getattr(torch, carrier))


def _replay(workdir, meta, runtime, key):
    """Put a saved run's outputs, and its runtime attributes, back in runtime/, or say they are not
    there: a saved run without the attributes a kernel declares is a miss."""
    import shutil

    saved = os.path.join(_replay_root(workdir), key)
    names = _outputs_of(meta)
    if not all(os.path.isfile(os.path.join(saved, f"{n}.raw")) for n in names):
        return False
    attributes = compiler_bridge.runtime_attribute_dir(workdir)
    attributes = attributes and os.path.basename(attributes)
    if attributes and not os.path.isdir(os.path.join(saved, attributes)):
        return False
    for n in names:
        shutil.copyfile(os.path.join(saved, f"{n}.raw"),
                        os.path.join(runtime, f"{n}.raw"))
    if attributes:
        shutil.rmtree(os.path.join(runtime, attributes), ignore_errors=True)
        shutil.copytree(os.path.join(saved, attributes), os.path.join(runtime, attributes))
    return True


def _save_replay(workdir, meta, runtime, key):
    import shutil

    saved = os.path.join(_replay_root(workdir), key)
    os.makedirs(saved, exist_ok=True)
    for n in _outputs_of(meta):
        shutil.copyfile(os.path.join(runtime, f"{n}.raw"),
                        os.path.join(saved, f"{n}.raw"))
    attributes = compiler_bridge.runtime_attribute_dir(workdir)
    attributes = attributes and os.path.basename(attributes)
    if attributes:
        shutil.rmtree(os.path.join(saved, attributes), ignore_errors=True)
        shutil.copytree(os.path.join(runtime, attributes), os.path.join(saved, attributes))


def _replay_key(workdir, meta, runtime):
    """What this launch's outputs are a function of: the ELF's bytes and every input's bytes."""
    import hashlib

    h = hashlib.sha256()
    elf = [f for f in sorted(os.listdir(workdir)) if f.endswith(".elf")]
    if not elf:
        return None
    with open(os.path.join(workdir, elf[0]), "rb") as f:
        h.update(f.read())
    for m in meta["args"]:
        h.update(("%s|%s|%s|%s;" % (m["name"], m["role"], m["dtype"],
                                    m["numel"])).encode())
        if m["role"] in ("in", "inout"):
            with open(os.path.join(runtime, f"{m['name']}.raw"), "rb") as f:
                h.update(f.read())
    return h.hexdigest()[:32]


def _replay_root(workdir):
    """The replay cache's directory, beside the workdirs so deleting outputs/triton_* keeps it."""
    return os.path.join(os.path.dirname(os.path.abspath(workdir)), REPLAY_DIR)


def _outputs_of(meta):
    return [m["name"] for m in meta["args"] if m["role"] in ("out", "inout")]
