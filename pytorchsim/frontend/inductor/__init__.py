"""What npu adds inside Inductor: scheduling.py, its backend registration; extern.py, the extern calls it refuses;
lowering.py and triton_kernels/, the ops it lowers itself; templates/, the one config each of its mm and conv
templates is offered."""


def install():
    """Register them with Inductor; offer the gemm templates and take conv's aten choice off, and turn off the
    reductions whose kernels hard-code the x/r0_ axes (process-wide settings)."""
    from torch._inductor import config

    from pytorchsim.frontend.inductor import extern, scheduling, templates, triton_kernels

    scheduling.install()
    extern.install()
    triton_kernels.install()
    templates.install()
    config.max_autotune_gemm = True
    config.max_autotune_conv_backends = "TRITON"
    config.triton.mix_order_reduction = False
    config.triton.cooperative_reductions = False
