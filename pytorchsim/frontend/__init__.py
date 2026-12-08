"""What PyTorchSim plugs into torch.compile, one package per layer it meets."""


def install():
    """Plug npu into Inductor, once."""
    global _installed
    if _installed:
        return
    _installed = True


_installed = False
