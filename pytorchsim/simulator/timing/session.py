"""The TOGSim session, which torch.npu re-exports: TOGSimulator, one process for a block, the launches queued on it
at launch_context's stream and timestamp (each launch is simulated alone outside one); synchronize, which asks it."""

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
    stream index and timestamp."""
    sim = get_tog_simulator()
    if sim is None:
        raise RuntimeError("[torch.npu] no TOGSim session is open: launch inside `with torch.npu.TOGSimulator()`")
    stream_index, timestamp = get_launch_context()
    sim.launch_kernel(torch.npu.current_device(), stream_index, tog_path, attribute_path, timestamp)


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
        """Synchronize the device in TOGSim, shut it down, then print the session's cycles in one line."""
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
