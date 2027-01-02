"""What npu adds inside Inductor: scheduling.py, kernel.py and wrapper.py (NpuScheduling, NpuKernel, NpuWrapperCodegen),
backend_options.py (what a kernel tells PTB), memory_space_assignment.py (where values live between kernels), extern.py,
complex_input.py (complex inputs as two real planes), lowering.py, gelu.py and
triton_kernels/ (the ops it lowers itself), templates/ (mm and conv configs), gemm_tiles.py (mm tiles)."""


def install():
    """Register them with Inductor and the launcher with PTB's Triton driver; process-wide: offer the gemm templates,
    take conv's aten choice off, turn off the reductions with other axes than NpuScheduling plans (mix-order,
    cooperative, nested) and decompose-K, which has no npu configs, so the mm template takes M, N << K, pick a
    template's tile at lowering, not with fusions timed at scheduling, and fuse the loop behind a template first."""
    from torch._inductor import config

    from pytorchsim.backend import launcher
    from pytorchsim.frontend.inductor import (
        complex_input, extern, gelu, scheduling, templates, triton_kernels, weight_layout)

    scheduling.install()
    launcher.install()
    extern.install()
    complex_input.install()
    triton_kernels.install()
    gelu.install()
    templates.install()
    weight_layout.install()
    config.max_autotune_gemm = True
    config.max_autotune_conv_backends = "TRITON"
    config.triton.mix_order_reduction = False
    config.triton.cooperative_reductions = False
    config.triton.nested_reduction = False
    config.triton.num_decompose_k_splits = 0
    config.assert_indirect_indexing = False
    config.benchmark_template_fusion = False
    config.unroll_reductions_threshold = 1
    config.epilogue_fusion_first = True
