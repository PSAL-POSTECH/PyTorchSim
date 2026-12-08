"""The TOGSim session launches are queued on, which torch.npu re-exports: None when each launch is simulated
alone."""

_tog_simulator = None


def get_tog_simulator():
    """The TOGSim process launches are queued on, None when each launch is simulated alone."""
    return _tog_simulator


def set_tog_simulator(simulator):
    """Set the TOGSim process launches are queued on (or None)."""
    global _tog_simulator
    _tog_simulator = simulator
