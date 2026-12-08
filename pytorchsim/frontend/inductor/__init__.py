"""What npu adds inside Inductor: scheduling.py, its backend registration and NpuScheduling, which plans each
generated kernel; kernel.py, NpuKernel, that kernel; backend_options.py, what a kernel tells PTB; extern.py, the
extern calls it refuses; lowering.py and triton_kernels/, the ops it lowers itself; templates/, the one config each
of its mm and conv templates is offered."""


def install():
    """Register them with Inductor and the launcher with PTB's Triton driver; offer the gemm templates and take
    conv's aten choice off, and turn off the reductions whose kernels have other axes than NpuScheduling plans:
    mix-order, cooperative, nested (process-wide settings)."""
    from torch._inductor import config

    from pytorchsim.backend import launcher
    from pytorchsim.frontend.inductor import extern, scheduling, templates, triton_kernels

    scheduling.install()
    launcher.install()
    extern.install()
    triton_kernels.install()
    templates.install()
    config.max_autotune_gemm = True
    config.max_autotune_conv_backends = "TRITON"
    config.triton.mix_order_reduction = False
    config.triton.cooperative_reductions = False
    config.triton.nested_reduction = False
