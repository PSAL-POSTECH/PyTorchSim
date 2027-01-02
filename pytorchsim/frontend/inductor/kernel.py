"""NpuKernel: upstream's TritonKernel on a one-dimensional fixed grid, a program a core's work. Each pointwise axis
starts at its piece of the split, decoded from the program id once, and loops when its block is under the piece."""

import math

from torch._inductor.codegen.triton import TritonKernel
from torch._inductor.runtime import triton_heuristics
from torch._inductor.utils import Placeholder
from torch._inductor.virtualized import V

from pytorchsim.frontend.inductor import first_fit
from pytorchsim.frontend.inductor.backend_options import backend_options


class NpuKernel(TritonKernel):
    """npu_split: {pointwise prefix: (programs, piece)}, outermost first, from NpuScheduling; the blocks are the
    fixed config's, the powers of two that hold npu_steps {prefix: elements a trip takes}. npu_past: {prefix: (elements,
    step)} of an axis whose loop goes on past its length, masked. smaller: the same kernel at smaller blocks."""

    def __init__(self, tiling, *args, npu_split=None, **kwargs):
        self.npu_split = npu_split or {}
        self.smaller = []
        super().__init__(tiling, *args, **kwargs)

    def codegen_kernel(self, name=None):
        """Upstream's source; with smaller kernels, the module that builds the first source that fits."""
        sources = [super().codegen_kernel(name)]
        for other in self.smaller:
            with V.set_kernel_handler(other):
                sources.append(other.codegen_kernel(name))
        return first_fit.source(str(Placeholder.KERNEL_NAME), sources) if len(sources) > 1 else sources[0]

    def want_no_x_dim(self):
        """Never: every axis keeps its tensor dim, an XBLOCK of 1 too."""
        return False

    def _get_grid_type(self):
        return triton_heuristics.FixedGrid if self.npu_split else super()._get_grid_type()

    def inductor_meta_per_kernel(self):
        """Upstream's, and the grid: the programs of every split axis folded into one dimension. At upstream's
        second call, the kernel's triton_meta set, PTB's options join it: that grid over x, which no axis'
        blocks cover (grid_rule false), and each range tree's numel."""
        meta = super().inductor_meta_per_kernel()
        if self.npu_split:
            meta["fixed_grid"] = [math.prod(programs for programs, _ in self.npu_split.values()), 1, 1]
            if self.triton_meta is not None:
                hint = V.graph.sizevars.optimization_hint
                self.triton_meta["backend_options"] = backend_options(
                    self, meta["fixed_grid"], ["x"], False, self.inductor_meta["mutated_arg_names"],
                    {f"{tree.prefix}numel": int(hint(tree.numel)) for tree in self.active_range_trees()})
        return meta

    def iteration_ranges_get_pid(self, entry):
        """The piece of this axis the program has: its digit of the program id, the later split axes below it."""
        if entry.prefix not in self.npu_split:
            return super().iteration_ranges_get_pid(entry)
        programs = [programs for programs, _ in self.npu_split.values()]
        i = list(self.npu_split).index(entry.prefix)
        later = math.prod(programs[i + 1:])
        pid = "tl.program_id(0)" + (f" // {later}" if later > 1 else "")
        if math.prod(programs[:i]) > 1:
            pid = f"({pid} % {programs[i]})"
        return pid if self.index_dtype == "tl.int32" else f"({pid}).to({self.index_dtype})"

    def _looped(self, entry):
        """Whether the axis' block is under its piece (a piece of unknown length always is)."""
        piece = self.npu_split[entry.prefix][1]
        return not isinstance(piece, int) or self.max_block(entry.prefix) < piece

    def _has_constant_mask(self, tree):
        """A pointwise axis needs no mask when its pieces are whole and the block divides the piece."""
        if tree.prefix not in self.npu_split:
            return super()._has_constant_mask(tree)
        piece = self.npu_split[tree.prefix][1]
        return (self.optimize_mask and tree.supports_constant_mask() and isinstance(piece, int)
                and int(tree.numel) % piece == 0 and piece % self.max_block(tree.prefix) == 0)

    def iteration_ranges_codegen_header(self, entry, code):
        """A pointwise axis: its offset is the piece's start, or steps through the piece in a loop left open for
        the rest of the body. Its mask is the block's own positions under the piece's length, which no program
        changes, or the index under the axis' end where the last piece is short. Another axis is upstream's."""
        if entry.prefix not in self.npu_split or entry.has_custom_codegen_header():
            return super().iteration_ranges_codegen_header(entry, code)
        x, block, ranges = entry.prefix, f"{entry.prefix.upper()}BLOCK", self.iteration_ranges_ranges_code(entry)
        programs, piece = self.npu_split[x]
        looped = self._looped(entry)
        if programs == 1:
            mask = f"{entry.name} < {x}numel"
            if looped:
                code.writeline(f"for {x}offset in range(0, {x}numel, {block}):")
            else:
                code.writeline(f"{x}offset = 0")
        else:
            start = f"{self.iteration_ranges_get_pid(entry)} * {piece}"
            mask = f"{x}step + {ranges} < {piece}" if looped else f"{ranges} < {piece}"
            short = int(entry.numel) % piece
            if short:
                mask = f"{entry.name} < min({x}start + {piece}, {x}numel)"
            if short or looped:
                code.writeline(f"{x}start = {start}")
                start = f"{x}start"
            if looped:
                code.writeline(f"for {x}step in range(0, {piece}, {block}):")
        if looped:
            code.do_indent()
        if programs > 1:
            code.writeline(f"{x}offset = {start} + {x}step" if looped else f"{x}offset = {start}")
        code.writeline(f"{entry.name} = {x}offset + {ranges}")
        code.writeline(self.create_constant_mask(entry) if self._has_constant_mask(entry)
                       else f"{entry.mask_name()} = {mask}")
