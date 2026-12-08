"""What npu adds inside Inductor: extern.py, the extern calls it refuses; lowering.py and triton_kernels/, the ops
it lowers itself; templates/, the one config each of its mm and conv templates is offered."""


def install():
    """Register them with Inductor; offer the gemm templates and take conv's aten choice off (process-wide
    settings; mm's aten choice goes per call, in templates' NPUChoices)."""
    from torch._inductor import config

    from pytorchsim.frontend.inductor import extern, templates, triton_kernels

    extern.install()
    triton_kernels.install()
    templates.install()
    config.max_autotune_gemm = True
    config.max_autotune_conv_backends = "TRITON"
