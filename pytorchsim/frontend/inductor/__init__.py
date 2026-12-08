"""What npu adds inside Inductor: scheduling.py, NpuScheduling and its registration; kernel.py, NpuKernel; wrapper.py,
NpuWrapperCodegen (a wrap_triton kernel's spec); backend_options.py, what a kernel tells PTB; extern.py; lowering.py
and triton_kernels/, the ops it lowers itself; templates/, the mm and conv configs."""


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
