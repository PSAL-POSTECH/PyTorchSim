"""What PyTorchSim plugs into torch.compile, one package per layer it meets:

    dynamo.py    npu's DeviceInterface, registered when torch._dynamo is first imported
    inductor/    npu as an Inductor backend: post-grad pass, choices and codegen
    dispatcher/  ops with a Triton kernel of their own, registered at the npu dispatch keys
    tiling.py    the block and mm tile sizes this machine takes, which both read

What compiles and runs a kernel after Inductor is pytorchsim/backend and pytorchsim/simulator.
"""


def install():
    """Plug npu into every layer, once; no layer is registered yet."""
    global _installed
    if _installed:
        return
    _installed = True


_installed = False
