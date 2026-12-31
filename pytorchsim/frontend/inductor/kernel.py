"""NpuKernel: upstream's TritonKernel on a one-dimensional fixed grid, a program a core's work. Each pointwise axis
starts at its piece of the split, decoded from the program id once, and loops when its block is under the piece.
NpuTemplateKernel: upstream's TritonTemplateKernel, which reduces the rows of its output too."""

import math

import sympy
import torch
from torch._inductor import ir
from torch._inductor.codegen.common import DeferredLine
from torch._inductor.codegen.simd import constant_repr
from torch._inductor.codegen.triton import TritonKernel, get_triton_reduction_function, low_precision_fp
from torch._inductor.runtime import triton_heuristics
from torch._inductor.select_algorithm import TritonTemplateKernel
from torch._inductor.utils import (
    Placeholder, sympy_dot, sympy_index_symbol, sympy_product, sympy_subs, triton_type)
from torch._inductor.virtualized import V

from pytorchsim.frontend.inductor import first_fit
from pytorchsim.frontend.inductor.backend_options import backend_options


class NpuKernel(TritonKernel):
    """npu_split: {pointwise prefix: (programs, piece)}, outermost first, from NpuScheduling; the blocks are the
    fixed config's. smaller: the same kernel at smaller blocks, largest first, for a scratchpad this one overflows."""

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


# How two partial results of a reduction become one.
COMBINE = {"sum": "{} + {}", "prod": "{} * {}", "max": "tl.maximum({}, {})", "min": "tl.minimum({}, {})"}


class NpuTemplateKernel(TritonTemplateKernel):
    """Upstream's, generating a reduction fused behind the template (NpuScheduling.can_fuse_reduction_epilogue): of each
    row of its output, or of each equal part of one, in a tile that holds whole rows, or, where the template steps
    through a row's tiles (rows_start, rows_end), of each row over the steps."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rows = None
        self._merged = {}
        self._register_extra_template_env_fns(self.rows_start, self.rows_end)

    def rows_start(self):
        """Before the loop over a row's tiles: each reduction's identity. Filled once the reductions are generated."""
        self.rows = [], []
        return self._register_hook("<ROWS_START>", lambda: "\n".join(self.rows[0]))

    def rows_end(self):
        """Behind the loop: the store of each reduction."""
        return self._register_hook("<ROWS_END>", lambda: "\n".join(self.rows[1]))

    def _setup_contiguous_index_state(self, indices, index_symbols, lengths, *args, **kwargs):
        """Upstream's; what an index over several dimensions next to each other, as a fused node that merged them has, is
        in the template's own indices."""
        index = super()._setup_contiguous_index_state(indices, index_symbols, lengths, *args, **kwargs)
        strides, ends = ir.FlexibleLayout.contiguous_strides(lengths), range(len(lengths) + 1)
        for first, end in ((i, j) for i in ends for j in ends if 1 < j - i < len(lengths)):
            step = strides[end - 1]
            self._merged[step, sympy_product(lengths[first:end])] = sympy_dot(
                [stride / step for stride in strides[first:end]], index_symbols[first:end])
        return index

    def codegen_iteration_ranges_entry(self, entry):
        """Upstream's, which divides the template's one index; an index over whole dimensions from theirs instead."""
        merged = self._merged.get((entry.divisor, entry.length)) if entry.root is self.range_trees[0] else None
        if merged is None:
            return super().codegen_iteration_ranges_entry(entry)
        self.body.writeline(f"{entry.name} = {self.kexpr(self.rename_indexing(merged))}")

    def split_and_set_ranges(self, lengths):
        """Upstream's; the ranges a reduction keeps and those it folds are together those of the template's output."""
        kept, folded = lengths
        if not folded:
            return super().split_and_set_ranges(lengths)
        positions, _ = super().split_and_set_ranges([[*kept, *folded], []])
        return [positions[:len(kept)], positions[len(kept):]]

    def _part(self):
        """(the elements the current reduction folds into one, those of a row of the template's output)."""
        _, (_, folded) = self.current_node.group
        return int(folded), int(self.output_node.get_size()[-1])

    def reduction(self, dtype, src_dtype, reduction_type, value):
        """The rows of the tile, or their parts, reduced: the elements past the output's end as the reduction's
        identity, and in float32 for a narrower float, as upstream's."""
        part, row = self._part()
        wide = torch.float32 if low_precision_fp(value.dtype) else value.dtype
        value = V.ops.to_dtype(value, wide) if wide != value.dtype else value
        rows, columns = self.template_out_shape
        identity = constant_repr(ir.Reduction.default_value(reduction_type, wide))
        code = f"tl.where({self.template_mask}, {value}, {identity})"
        fold = get_triton_reduction_function(reduction_type)
        if part == row:
            code, shape = f"{fold}({code}, 1)[:, None]", (rows, "1")
        else:
            code = f"{fold}(tl.reshape({code}, ({rows}, {columns} // {part}, {part})), 2)"
            shape = (rows, f"{columns} // {part}")
        if self.rows is not None and part == row:
            total = f"row_total{len(self.rows[0])}"
            self.rows[0].append(f"{total} = tl.full(({rows}, 1), {identity}, {triton_type(wide)})")
            self.compute.writeline(f"{total} = {COMBINE[reduction_type].format(total, code)}")
            return self.cse.namedvar(total, dtype=wide, shape=shape)
        out = self.cse.generate(self.compute, code, dtype=wide, shape=shape)
        return V.ops.to_dtype(out, dtype) if dtype != wide else out

    def store_reduction(self, name, index, value):
        """Store what `reduction` left, at `index` of the first element of each row, or part of one."""
        part, row = self._part()
        sizes = self.output_node.get_size()
        first = [sympy_index_symbol(i) for i in self.template_indices[:-1]]
        inside = [f"({i} < {n})" for i, n in zip(self.template_indices[:-1], sizes)]
        if part == row:
            first.append(sympy.S.Zero)
        else:
            parts = f"{self.template_out_shape[-1]} // {part}"
            at = self.cse.generate(self.compute, f"tl.arange(0, {parts})[None, :]", dtype=torch.int32,
                                   shape=("1", parts))
            first.append(part * sympy_index_symbol(str(at)))
            inside.append(f"({at} < {row // part})")
        index = sympy_subs(index, {position: entry.expr for position, entry in self.range_tree_nodes.items()})
        index = sympy_subs(index, {self.range_trees[0].symbol(): sympy_dot(
            ir.FlexibleLayout.contiguous_strides(sizes), first)})
        store = f"tl.store({self.args.output(name)} + ({self.index_to_str(index)}), {value}, {' & '.join(inside)})"
        if self.rows is not None and part == row:
            self.rows[1].append(store)
        else:
            self.stores.writeline(DeferredLine(name, store))
