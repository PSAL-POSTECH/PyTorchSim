"""What npu adds inside Inductor: extern.py, the extern calls it refuses."""


def install():
    """Register it with Inductor."""
    from pytorchsim.frontend.inductor import extern

    extern.install()
