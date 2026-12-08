"""What npu adds inside Inductor: extern.py, the extern calls it refuses; lowering.py and triton_kernels/, the ops
it lowers itself."""


def install():
    """Register both with Inductor."""
    from pytorchsim.frontend.inductor import extern, triton_kernels

    extern.install()
    triton_kernels.install()
