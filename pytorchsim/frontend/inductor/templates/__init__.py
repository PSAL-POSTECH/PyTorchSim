"""The configs npu's templates are offered: mm.py (mm, bmm, addmm, baddbmm), this machine's first tile or its top k
for upstream's selection to time, and no aten choice on npu; mm_read_ahead.py (npu's own template, in the mm template's
place where that one would not read a GEMM's tiles ahead); conv.py (conv, through NPUChoices' config heuristic), the
first tile."""

import os

from torch._inductor.choices import InductorChoices, register_inductor_choices
from torch._inductor.custom_graph_pass import get_hash_for_files
from torch._inductor.select_algorithm import ExternKernelCaller, add_preprocessing_fn

from pytorchsim import config
from pytorchsim.frontend.inductor.templates import conv, mm, mm_read_ahead


class NPUChoices(InductorChoices):
    """Inductor's choices on npu: the read-ahead mm where it takes a GEMM, and the conv config of this machine."""

    def uuid(self):
        """The hash of the files that decide the configs, the machine file they are for and its contents, the timing
        mode and functional device a kernel's backend_options state, and the mapping strategy and top k: Inductor's
        cache must not hand a kernel built without a TOG to a timed run, a RISC-V build to the host, nor a tile picked
        for another machine or by another strategy."""
        here = os.path.dirname(__file__)
        files = [os.path.join(os.path.dirname(here), "gemm_tiles.py")]
        files += [os.path.join(here, f) for f in sorted(os.listdir(here)) if f.endswith(".py")]
        files.append(config.CONFIG_MACHINE_FILE)
        said = (f"{config.CONFIG_MACHINE_FILE} timing={config.pytorchsim_timing_mode} "
                f"device={config.pytorchsim_functional_device} "
                f"strategy={config.codegen_mapping_strategy} topk={config.codegen_autotune_template_topk}")
        return ("npu_choices", get_hash_for_files(tuple(files), said).hex())

    def get_template_configs(self, kernel_inputs, templates, op_name, kwarg_overrides=None):
        """Upstream's, for the templates mm_read_ahead.templates_for answers."""
        templates = mm_read_ahead.templates_for(kernel_inputs, templates, op_name)
        return super().get_template_configs(kernel_inputs, templates, op_name, kwarg_overrides)

    def get_config_heuristics(self, device_type="cuda"):
        """On npu, NPUConvConfigHeuristic, whose conv configs upstream's get_conv_configs asks for."""
        if device_type == "npu":
            return conv.NPUConvConfigHeuristic()
        return super().get_config_heuristics(device_type)


def install():
    """Register the mm heuristics, NPUChoices and the selection's filter of extern choices on npu, and answer
    is_big_gpu True on npu: Inductor offers a Triton template only on 68 multiprocessors or more, with no hook."""
    from torch._inductor import utils

    mm.install()
    mm_read_ahead.install()
    register_inductor_choices("npu", NPUChoices)
    upstream = utils.is_big_gpu
    if getattr(upstream, "npu", False):
        return

    def is_big_gpu(index_or_device=0):
        """True on npu whatever its core count, else upstream's answer."""
        return getattr(index_or_device, "type", None) == "npu" or upstream(index_or_device)

    is_big_gpu.npu = True
    utils.is_big_gpu = is_big_gpu
    add_preprocessing_fn(no_extern_on_npu)


def no_extern_on_npu(choices):
    """The choices a selection times, less an extern one (aten, or conv's 1x1 as a CPU matmul) for npu: it runs on
    the CPU, outside the generated code, where nothing is timed."""
    return [c for c in choices if not (isinstance(c, ExternKernelCaller) and c.layout.device.type == "npu")]
