"""The one config each of npu's templates is offered: mm.py (mm, bmm, addmm, baddbmm) and conv.py (conv, through
NPUChoices' config heuristic); this machine's first tile, and for mm no aten choice on npu."""

import os

from torch._inductor.choices import InductorChoices, register_inductor_choices
from torch._inductor.custom_graph_pass import get_hash_for_files
from torch._inductor.select_algorithm import ExternKernelChoice

from pytorchsim import config
from pytorchsim.frontend.inductor.templates import conv, mm


class NPUChoices(InductorChoices):
    """Inductor's choices on npu: the conv config of this machine, and an mm only its Triton template can take."""

    def uuid(self):
        """The hash of the files that decide the configs, the machine they are for, and the timing mode, which a
        kernel's backend_options state: Inductor's cache must not hand a kernel built without a TOG to a timed run."""
        here = os.path.dirname(__file__)
        files = [os.path.join(os.path.dirname(here), "gemm_tiles.py")]
        files += [os.path.join(here, f) for f in sorted(os.listdir(here)) if f.endswith(".py")]
        said = f"{config.CONFIG_MACHINE_FILE} timing={config.pytorchsim_timing_mode}"
        return ("npu_choices", get_hash_for_files(tuple(files), said).hex())

    def get_config_heuristics(self, device_type="cuda"):
        """On npu, NPUConvConfigHeuristic, whose conv configs upstream's get_conv_configs asks for."""
        if device_type == "npu":
            return conv.NPUConvConfigHeuristic()
        return super().get_config_heuristics(device_type)

    def _finalize_template_configs(self, template_choices, kernel_inputs, templates, op_name, kwarg_overrides=None):
        """On npu, the choices without the extern aten one."""
        if kernel_inputs.device_type == "npu":
            extern = {t.uid for t in templates if isinstance(t, ExternKernelChoice)}
            template_choices = {uid: gen for uid, gen in template_choices.items() if uid not in extern}
        return super()._finalize_template_configs(template_choices, kernel_inputs, templates, op_name,
                                                  kwarg_overrides)


def install():
    """Register the mm heuristics and NPUChoices, and answer is_big_gpu True on npu: Inductor offers a Triton
    template only on 68 multiprocessors or more, and has no hook for it."""
    from torch._inductor import utils

    mm.install()
    register_inductor_choices("npu", NPUChoices)
    upstream = utils.is_big_gpu
    if getattr(upstream, "npu", False):
        return

    def is_big_gpu(index_or_device=0):
        """True on npu whatever its core count, else upstream's answer."""
        return getattr(index_or_device, "type", None) == "npu" or upstream(index_or_device)

    is_big_gpu.npu = True
    utils.is_big_gpu = is_big_gpu
