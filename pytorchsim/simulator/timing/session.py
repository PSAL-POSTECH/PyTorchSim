"""The TOGSim session launches are queued on, which torch.npu re-exports: None when each launch is simulated
alone; the device's synchronize, which asks it."""

import torch

_tog_simulator = None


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
