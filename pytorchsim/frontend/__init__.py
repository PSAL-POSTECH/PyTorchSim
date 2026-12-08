"""What PyTorchSim plugs into torch.compile, one package per layer it meets:

    dynamo/      npu's DeviceInterface: the device questions Dynamo and Inductor ask
"""


def install():
    """Plug npu into Inductor, once."""
    global _installed
    if _installed:
        return
    from pytorchsim.frontend import dynamo

    dynamo.install()
    _installed = True


_installed = False
