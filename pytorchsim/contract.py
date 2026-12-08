"""What the stages share, so none imports another for it; nothing here imports torch or the compiler: the
compiler's kernel object in a workdir, and each process's launch directories."""

import atexit
import hashlib
import itertools
import json
import os
import shutil
import tempfile


class KernelObjectMismatch(RuntimeError):
    """The kernel object in a workdir is not in the format this reader knows."""


KERNEL_MANIFEST = "kernel.json"


KERNEL_FORMAT = 10


def kernel_object(workdir):
    """The manifest the compiler left in `workdir`, or None if it did not get that far; a format other than
    KERNEL_FORMAT (the compiler's schema, contract/kernel_object.py) is refused."""
    path = os.path.join(workdir, KERNEL_MANIFEST)
    try:
        with open(path) as fh:
            got = json.load(fh)
    except (OSError, ValueError):
        return None
    if got.get("format") != KERNEL_FORMAT:
        raise KernelObjectMismatch(
            f"{path}: kernel object format {got.get('format')!r}, this reader "
            f"knows {KERNEL_FORMAT}. Another compiler or frontend wrote it; "
            f"delete the workdir (scripts/clear_codegen_cache.sh) to rebuild it.")
    return got


def artifact(workdir, kind):
    """One compiler output by the name the manifest gives it, or None; stage numbers are no interface."""
    got = kernel_object(workdir)
    if got is None:
        return None
    rel = got.get("artifacts", {}).get(kind)
    if not rel:
        return None
    full = os.path.join(workdir, rel)
    return full if os.path.exists(full) else None


LAUNCH_DIR_PREFIX = "launch"
LAUNCH_RECORD = "launch.json"
_LAUNCHES = itertools.count()
_MADE = {}
KEEP_LAUNCHES_ENV = "TORCHSIM_KEEP_LAUNCHES"


def dir_for(workdir):
    """Create and return this process's launch directory inside `workdir`."""
    d = os.path.join(workdir, f"{LAUNCH_DIR_PREFIX}-{os.getpid()}")
    os.makedirs(d, exist_ok=True)
    return d


def workdir_of(path):
    """The kernel workdir `path` is in: the one holding the launch directory `path` is in, or whose copy-node
    directory it is in (launch-*/copy_node_1/), else `path`'s own directory."""
    d = os.path.dirname(os.path.abspath(path))
    for up in (d, os.path.dirname(d)):
        if os.path.basename(up).startswith(f"{LAUNCH_DIR_PREFIX}-"):
            return os.path.dirname(up)
    return d


RUNTIME_ROOT_ENV = "TORCHSIM_RUNTIME_DIR"


def runtime_dir(workdir):
    """Create and return this process's directory of `.raw` launch tensors, launch-<pid>/runtime; with env
    TORCHSIM_RUNTIME_DIR (a node-local disk) that is a link to a directory of its own under it."""
    d = os.path.join(dir_for(workdir), "runtime")
    root = os.environ.get(RUNTIME_ROOT_ENV)
    target = os.path.join(os.path.abspath(root), _runtime_key(d)) if root else None
    if os.path.islink(d) and (target is None or os.readlink(d) != target or not os.path.isdir(target)):
        os.remove(d)
    if target and not os.path.islink(d):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(target, exist_ok=True)
        os.symlink(target, d)
    os.makedirs(d, exist_ok=True)
    return d


def _runtime_key(d):
    return hashlib.sha256(os.path.abspath(d).encode()).hexdigest()[:24]


def new_launch_dir(workdir, names, record):
    """One launch's own directory, launch-<pid>-<n>-<unique>, `names` linked from the workdir and `record`
    written as launch.json; removed at process exit unless TORCHSIM_KEEP_LAUNCHES=1 keeps it to read."""
    if not _MADE and os.environ.get(KEEP_LAUNCHES_ENV, "0") in ("", "0"):
        atexit.register(_remove_launches)
    n = next(_LAUNCHES)
    d = tempfile.mkdtemp(prefix=f"{LAUNCH_DIR_PREFIX}-{os.getpid()}-{n}-", dir=workdir)
    _MADE.setdefault(os.path.abspath(workdir), []).append(d)
    _link(workdir, d, names)
    with open(os.path.join(d, LAUNCH_RECORD), "w") as f:
        json.dump({"launch": n, **record}, f, indent=1)
    return d


def remove_launch_dir(workdir):
    """Remove this process's launch directory, the runtime directory it links to, and its launches'."""
    d = dir_for(workdir)
    rt = os.path.join(d, "runtime")
    if os.path.islink(rt):
        shutil.rmtree(os.path.realpath(rt), ignore_errors=True)
    shutil.rmtree(d)
    for own in _MADE.pop(os.path.abspath(workdir), []):
        shutil.rmtree(own, ignore_errors=True)


def _remove_launches():
    for made in _MADE.values():
        for d in made:
            shutil.rmtree(d, ignore_errors=True)
    _MADE.clear()


def _link(workdir, d, names):
    for name in names:
        src, dst = os.path.join(workdir, name), os.path.join(d, name)
        if os.path.lexists(dst):
            os.remove(dst)
        if os.path.exists(src):
            os.symlink(os.path.relpath(src, d), dst)
