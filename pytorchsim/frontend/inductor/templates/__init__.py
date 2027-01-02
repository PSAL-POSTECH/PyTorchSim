"""The configs npu's templates are offered: mm.py (mm, bmm, addmm, baddbmm), this machine's first tile, and no aten
choice on npu; conv.py (conv, through NPUChoices' config heuristic), the first tile."""

import os

from torch._inductor import config as inductor_config
from torch._inductor.choices import InductorChoices, register_inductor_choices
from torch._inductor.custom_graph_pass import get_hash_for_files
from torch._inductor.select_algorithm import ExternKernelCaller, add_preprocessing_fn

from pytorchsim import config
from pytorchsim.frontend.inductor.templates import (
    conv, epilogue_loads, mm, offer, pick_mm, strips_conv2d, template_indices)
from pytorchsim.frontend.inductor.templates.common import tog_takes_masked_rows


class NPUChoices(InductorChoices):
    """Inductor's choices on npu: the conv config of this machine, and the fusion of loops that read one buffer at
    different indices, as XLA fuses siblings, which Inductor's min_overlap_ratio turns off."""

    def uuid(self):
        """The hash of the files that decide the configs, the machine file they are for and its contents, the timing
        mode and functional device a kernel's backend_options state, what the compiler takes, and the
        mapping strategy and top k: Inductor's cache must not hand a kernel built without a TOG to a timed run, a RISC-V
        build to the host, nor a tile picked for another machine or strategy."""
        here = os.path.dirname(__file__)
        files = [os.path.join(os.path.dirname(here), f) for f in (
            "attention_fusion.py", "gather_window.py", "gemm_tiles.py", "matmul_fusion.py", "matmul_window.py",
            "memory_space_assignment.py", "reduction_window.py")]
        files += [os.path.join(here, f) for f in sorted(os.listdir(here)) if f.endswith(".py")]
        files.append(config.CONFIG_MACHINE_FILE)
        said = (f"{config.CONFIG_MACHINE_FILE} timing={config.pytorchsim_timing_mode} "
                f"device={config.pytorchsim_functional_device} "
                f"masked_rows={tog_takes_masked_rows()} "
                f"strategy={config.codegen_mapping_strategy} topk={config.codegen_autotune_template_topk}")
        return ("npu_choices", get_hash_for_files(tuple(files), said).hex())

    def get_config_heuristics(self, device_type="cuda"):
        """On npu, NPUConvConfigHeuristic, whose conv configs upstream's get_conv_configs asks for."""
        if device_type == "npu":
            return conv.NPUConvConfigHeuristic()
        return super().get_config_heuristics(device_type)

    @staticmethod
    def can_fuse(scheduler, node1, node2, shared_data_score):
        """Upstream's answer for the bytes _shared_data counts."""
        score = _shared_data(scheduler, node1, node2, shared_data_score)
        return InductorChoices.can_fuse(scheduler, node1, node2, score)

    @staticmethod
    def can_fuse_horizontal(scheduler, node1, node2, shared_data_score):
        """Upstream's answer for the bytes _shared_data counts."""
        score = _shared_data(scheduler, node1, node2, shared_data_score)
        return InductorChoices.can_fuse_horizontal(scheduler, node1, node2, score)

    @staticmethod
    def score_fusion(scheduler, node1, node2):
        """Upstream's score, the buffers read at different indices counted."""
        with inductor_config.patch(min_overlap_ratio=0):
            return InductorChoices.score_fusion(scheduler, node1, node2)


def _shared_data(scheduler, node1, node2, score):
    """`score`, the bytes two nodes share, or, for none, those of the buffers both read, whatever the indices: at least
    what upstream asks for where a kernel makes one of them, as XLA fuses siblings however small what they share is; a
    scalar the graph is given, as an index, is no tensor of the v6e's."""
    if not score:
        with inductor_config.patch(min_overlap_ratio=0):
            score = scheduler.score_fusion_memory(node1, node2, allow_mix_order_reduction=False)
    read = [{dep.name for dep in node.read_writes.reads} for node in (node1, node2)]
    if any(name in scheduler.name_to_buf for name in read[0] & read[1]):
        score = max(score, inductor_config.score_fusion_memory_threshold)
    return score


def install():
    """Register the mm heuristics, NPUChoices and the selection's filter of extern choices on npu, and answer
    is_big_gpu True on npu: Inductor offers a Triton template only on 68 multiprocessors or more, with no hook."""
    from torch._inductor import utils

    mm.install()
    pick_mm.install()
    strips_conv2d.install()
    epilogue_loads.install()
    template_indices.install()
    offer.install()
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
