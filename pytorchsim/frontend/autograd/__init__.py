"""What npu adds around AOTAutograd: pregrad.py before it, decomposition.py the ops it keeps whole,
postgrad.py after it."""


def install():
    """Register all three with Inductor, in the order torch.compile meets them."""
    from pytorchsim.frontend.autograd import decomposition, postgrad, pregrad

    pregrad.install()
    decomposition.install()
    postgrad.install()
