"""A template's epilogue on npu reads an operand in the axes its index moves along: Inductor widens every index and mask
to the output tile, which on this machine makes a channel vector a tile of copies, its arithmetic done on each. Its own
convolution templates' stay as they are."""

import sympy

from pytorchsim.frontend.inductor.templates.common import is_npu


def install():
    """Wrap TritonTemplateKernel's load and indexing and give templates `epilogue_inputs`."""
    from torch._inductor.select_algorithm import TritonTemplateKernel
    upstream_load, upstream_indexing = TritonTemplateKernel.load, TritonTemplateKernel.indexing
    upstream_init, upstream_buffer = TritonTemplateKernel.__init__, TritonTemplateKernel.get_load_buffer

    def __init__(self, *args, **kwargs):
        """Inductor's, with `epilogue_inputs` in scope of the template."""
        upstream_init(self, *args, **kwargs)
        self._npu_inputs = None
        self._register_extra_template_env_fns(self.epilogue_inputs)

    def epilogue_inputs(self, *names):
        """Where an epilogue's loads that move along template indices `names` alone are written, once for every copy
        of the epilogue after it."""
        from torch._inductor.utils import IndentedBuffer
        self._npu_inputs = set(names), IndentedBuffer(initial_indent=1)
        return self._register_hook("<EPILOGUE_INPUTS>", lambda: self._npu_inputs[1].getvalue().strip())

    def get_load_buffer(self, indexing):
        """The template's `epilogue_inputs` for a load under its indices alone, else Inductor's."""
        if self._npu_inputs is not None and getattr(self, "_npu_loading", False):
            used = {str(s) for s in sympy.sympify(indexing.index).free_symbols}
            if used and used <= self._npu_inputs[0]:
                return self._npu_inputs[1]
        return upstream_buffer(self, indexing)

    def load(self, name, index):
        """Inductor's load, its indexing told that it is one."""
        self._npu_loading = _takes(self)
        try:
            return upstream_load(self, name, index)
        finally:
            self._npu_loading = False

    def indexing(self, index, **options):
        """A load's index as it is, under the bounds of the output axes it moves along, where those are fewer than the
        output's; else Inductor's."""
        got = upstream_indexing(self, index, **options)
        bounds = _bounds(self, sympy.sympify(index)) if getattr(self, "_npu_loading", False) else None
        if bounds is None:
            return got
        from torch._inductor.codegen.triton import IndexingOptions
        from torch.utils._ordered_set import OrderedSet
        return IndexingOptions(self.index_to_str(index), OrderedSet(bounds), None, False, index, got.expand_shape)

    upstream_store = TritonTemplateKernel.store_output

    def store_output(self, *args, **kwargs):
        """Inductor's, the template's sum handed to a fused epilogue as it is, not rounded to the output's dtype."""
        if not _takes(self):
            return upstream_store(self, *args, **kwargs)
        kept = {k: v for k, v in self.meta.items() if k == "ACC_TYPE"}
        self.meta["ACC_TYPE"] = f"tl.{str(self.output_node.get_dtype()).removeprefix('torch.')}"
        try:
            return upstream_store(self, *args, **kwargs)
        finally:
            self.meta.update(kept) if kept else self.meta.pop("ACC_TYPE")

    TritonTemplateKernel.store_output = store_output
    TritonTemplateKernel.load, TritonTemplateKernel.indexing = load, indexing
    TritonTemplateKernel.__init__, TritonTemplateKernel.get_load_buffer = __init__, get_load_buffer
    TritonTemplateKernel.epilogue_inputs = epilogue_inputs


def _takes(kernel):
    """Whether the epilogue of the template kernel `kernel` is one of these: npu's, but for Inductor's convolutions."""
    grid = getattr(kernel.grid_fn, "fn", kernel.grid_fn)
    return is_npu(kernel.output_node.get_device()) and grid.__module__ != "torch._inductor.kernel.conv"


def _bounds(kernel, index):
    """The masks of a load at `index`, one a template index it moves along; None where Inductor's stands."""
    from torch._inductor.codegen.triton import texpr
    names, used = getattr(kernel, "template_indices", None), {str(s) for s in index.free_symbols}
    if not names or not used or not used <= set(names) or kernel.template_mask is None:
        return None
    moving = {n: size for n, size in zip(names, kernel.output_node.get_size()) if size != 1}
    if used >= set(moving):
        return None
    return [f"({n} < {texpr(kernel.rename_indexing(moving[n]))})" for n in names if n in used and n in moving]
