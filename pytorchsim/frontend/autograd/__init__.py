"""The graph passes npu adds around AOTAutograd: pregrad.py runs before it, postgrad.py after it."""


def install():
    """Register both with Inductor."""
    from pytorchsim.frontend.autograd import postgrad, pregrad

    pregrad.install()
    postgrad.install()
