"""The TOGSim session, which torch.npu re-exports: TOGSimulator, one process for a block, the launches queued on it
at launch_context's stream and timestamp (each launch is simulated alone outside one); synchronize, which asks it."""

import contextlib
import os
import threading

import torch

_tog_simulator = None
_launch_context = threading.local()


def get_tog_simulator():
    """The TOGSim process launches are queued on, None when each launch is simulated alone."""
    return _tog_simulator


def set_tog_simulator(simulator):
    """Set the TOGSim process launches are queued on (or None)."""
    global _tog_simulator
    _tog_simulator = simulator


def synchronize(device=None):
    """Wait for the device's work: a launch outside a TOGSim session has finished when it returns; inside one,
    the session synchronizes the current device in TOGSim."""
    sim = get_tog_simulator()
    if sim is not None:
        sim.device_synchronize(torch.npu.current_device())


def launch_kernel(tog_path, attribute_path):
    """Queue a launch of `tog_path` on the open TOGSim session, on the current device, at the launch context's
    stream index and timestamp; beside those queued after it inside launch_asynchronous."""
    sim = get_tog_simulator()
    if sim is None:
        raise RuntimeError("[torch.npu] no TOGSim session is open: launch inside `with torch.npu.TOGSimulator()`")
    stream_index, timestamp = get_launch_context()
    name = getattr(_launch_context, "asynchronous", None)
    kernel_id = sim.launch_kernel(torch.npu.current_device(), stream_index, tog_path, attribute_path, timestamp,
                                  asynchronous=name is not None)
    if name is not None:
        sim.asynchronous[name] = kernel_id
    if getattr(_launch_context, "apart", False):
        sim.apart.add(kernel_id)


def join_kernel(name):
    """Hold what is queued next on the launch context's stream of the open session until the launch made inside
    launch_asynchronous(name) has ended."""
    sim = get_tog_simulator()
    sim.join_kernel(torch.npu.current_device(), get_launch_context()[0], sim.asynchronous.pop(name))


@contextlib.contextmanager
def launch_asynchronous(name):
    """Launches of the block run beside those queued after them until join_kernel(name); None: they do not."""
    before, _launch_context.asynchronous = getattr(_launch_context, "asynchronous", None), name
    try:
        yield
    finally:
        _launch_context.asynchronous = before


@contextlib.contextmanager
def launch_apart(apart=True):
    """Launches of the block are made before the program they serve: the session counts their cycles apart."""
    before, _launch_context.apart = getattr(_launch_context, "apart", False), apart
    try:
        yield
    finally:
        _launch_context.apart = before


class TOGSimulator:
    """One TOGSim process for the block: every timed launch inside it is queued on it, and its machine file is
    TORCHSIM_TARGET while the block is open, so kernels compile for the machine TOGSim times on."""

    def __init__(self, config_path=None, togsim_path=None):
        self.config_path = config_path
        self.togsim_path = togsim_path
        self._backend = None

    def __enter__(self):
        from pytorchsim.simulator.timing.togsim import TOGSimProcess

        self._backend = TOGSimProcess(config_path=self.config_path, togsim_path=self.togsim_path)
        self._old_target = os.environ.get("TORCHSIM_TARGET")
        os.environ["TORCHSIM_TARGET"] = os.path.abspath(self._backend.config_path)
        self._old_simulator = get_tog_simulator()
        set_tog_simulator(self._backend)
        return self._backend

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Synchronize the device in TOGSim, shut it down, then print the session's cycles, and the
        program's without those of its launches made apart."""
        try:
            self._backend.device_synchronize(torch.npu.current_device())
            self._backend.shutdown()
        finally:
            set_tog_simulator(self._old_simulator)
            if self._old_target is None:
                os.environ.pop("TORCHSIM_TARGET", None)
            else:
                os.environ["TORCHSIM_TARGET"] = self._old_target
        if exc_type is None:
            result = self._backend.read_result(self._backend.result_path)
            print(f"[TOGSim] session simulated: {result['total_cycles']} cycles, "
                  f"{len(result.get('kernels', []))} launches ({self._backend.result_path})", flush=True)
            apart = [k["finished"] - k["started"] for k in result.get("kernels", ())
                     if k["kernel_id"] in self._backend.apart]
            if apart:
                print(f"[TOGSim] program: {result['total_cycles'] - sum(apart)} cycles without the {sum(apart)} of "
                      f"{len(apart)} launches before it, its cross-program prefetch", flush=True)
        return False


def get_launch_context():
    """(stream index, timestamp in ns) the launches of this thread are queued at."""
    return getattr(_launch_context, "stream_index", 0), getattr(_launch_context, "timestamp", 0)


class launch_context:
    """Queue the block's launches on TOGSim stream `stream_index` at `timestamp` ns, e.g.
    `with torch.npu.launch_context(stream_index=1, timestamp=1000): model(input)`."""

    def __init__(self, stream_index=0, timestamp=0):
        self.stream_index = stream_index
        self.timestamp = timestamp

    def __enter__(self):
        self._prev = get_launch_context()
        _launch_context.stream_index, _launch_context.timestamp = self.stream_index, self.timestamp
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        _launch_context.stream_index, _launch_context.timestamp = self._prev
        return False


def launch_model(model, *args, stream_index=0, timestamp=0, **kwargs):
    """Run `model` with its launches queued on `stream_index` at `timestamp` ns; returns its output."""
    with launch_context(stream_index=stream_index, timestamp=timestamp):
        return model(*args, **kwargs)
