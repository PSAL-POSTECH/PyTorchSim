"""NpuKernel: upstream's TritonKernel on a one-dimensional fixed grid, a program a core's work. Each pointwise axis
starts at its piece of the split, decoded from the program id once, and loops when its block is under the piece.
NpuTemplateKernel: upstream's TritonTemplateKernel, which reduces the rows of its output too."""

import math
import unittest.mock

import sympy
import torch
from torch._inductor import ir
from torch._inductor.codegen.common import DeferredLine
from torch._inductor.codegen.simd import IterationRangesRoot, constant_repr
from torch._inductor.codegen.triton import TritonKernel, get_triton_reduction_function, low_precision_fp
from torch._inductor.runtime import triton_heuristics
from torch._inductor.select_algorithm import TritonTemplateKernel
from torch._inductor.sizevars import join_dimensions
from torch._inductor.utils import (
    ModularIndexing,
    Placeholder,
    sympy_dot,
    sympy_index_symbol,
    sympy_product,
    sympy_subs,
    triton_type,
)
from torch._inductor.virtualized import V

from pytorchsim.frontend.inductor import first_fit
from pytorchsim.frontend.inductor.backend_options import backend_options


class NpuKernel(TritonKernel):
    """npu_split: {pointwise prefix: (programs, piece)}, outermost first, from NpuScheduling; the blocks are the
    fixed config's, the powers of two that hold npu_steps {prefix: elements a trip takes}. npu_past: {prefix: (elements,
    step)} of an axis whose loop goes on past its length, masked. smaller: the same kernel at smaller blocks."""

    def __init__(self, tiling, *args, npu_split=None, npu_steps=None, npu_past=None, **kwargs):
        self.npu_split = npu_split or {}
        self.npu_steps = npu_steps or {}
        self.npu_past = npu_past or {}
        self.smaller = []
        super().__init__(tiling, *args, **kwargs)

    def codegen_kernel(self, name=None):
        """Upstream's source; with smaller kernels, the module that builds the first source that fits."""
        sources = [super().codegen_kernel(name)]
        for other in self.smaller:
            with V.set_kernel_handler(other):
                sources.append(other.codegen_kernel(name))
        return first_fit.source(str(Placeholder.KERNEL_NAME), sources) if len(sources) > 1 else sources[0]

    def construct_range_trees(self, pid_cache, inside_reduction, is_reduction, numels, no_x_dim):
        """Upstream's for its three pointwise axes, and one outside them, "w", for a tile of four."""
        trees = super().construct_range_trees(
            pid_cache, inside_reduction, is_reduction, {p: n for p, n in numels.items() if p != "w"}, no_x_dim)
        if "w" in numels:
            for tree in trees:
                if tree.tensor_dim is not None:
                    tree.tensor_dim += 1
            trees.insert(0, IterationRangesRoot("windex", numels["w"], "w", len(trees), self, pid_cache=pid_cache,
                                                is_loop=False, tensor_dim=0, grid_dim=None, has_zdim=True))
        return trees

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

    def _step(self, prefix):
        """The elements a trip of the axis takes: its block, or fewer of it."""
        return min(self.npu_steps.get(prefix, math.inf), self.max_block(prefix))

    def _looped(self, entry):
        """Whether the axis' step is under its piece (a piece of unknown length always is)."""
        piece = self.npu_split[entry.prefix][1]
        return not isinstance(piece, int) or self._step(entry.prefix) < piece

    def _steps_short(self, tree):
        """Whether a loop over the axis `tree` steps by less than its block."""
        looped = self._looped(tree) if tree.prefix in self.npu_split else tree.is_loop
        return looped and self._step(tree.prefix) < self.max_block(tree.prefix)

    def codegen_body(self):
        """Upstream's, its loops over the reduced axes by their steps."""
        super().codegen_body()
        for tree in self.range_trees:
            if tree.is_loop and self._steps_short(tree):
                p, lines = tree.prefix, self.body.get_lines_ref()
                lines[:] = [line.replace(f"{p}numel, {p.upper()}BLOCK)", f"{p}numel, {self._step(p)})")
                            if isinstance(line, str) else line for line in lines]

    def _has_constant_mask(self, tree):
        """A pointwise axis needs no mask when its pieces are whole and the block divides the piece; one a loop steps by
        less than its block has one."""
        if self._steps_short(tree) or tree.prefix in self.npu_past:
            return False
        if tree.prefix not in self.npu_split:
            return super()._has_constant_mask(tree)
        piece = self.npu_split[tree.prefix][1]
        return (self.optimize_mask and tree.supports_constant_mask() and isinstance(piece, int)
                and int(tree.numel) % piece == 0 and piece % self.max_block(tree.prefix) == 0)

    def iteration_ranges_codegen_header(self, entry, code):
        """A pointwise axis: its offset is the piece's start, or steps through the piece in a loop left open for
        the rest of the body. Its mask is the block's own positions under the piece's length, which no program
        changes, or the index under the axis' end where the last piece is short. Another axis is upstream's. A block
        longer than its step is masked to it too."""
        x, short_step = entry.prefix, self._steps_short(entry)
        if x not in self.npu_split or entry.has_custom_codegen_header():
            super().iteration_ranges_codegen_header(entry, code)
            if short_step:
                code.writeline(f"{entry.mask_name()} = {entry.mask_name()} & ({x}base < {self._step(x)})")
            return
        ranges, block = self.iteration_ranges_ranges_code(entry), self._step(x) if short_step else f"{x.upper()}BLOCK"
        programs, piece = self.npu_split[x]
        looped = self._looped(entry) or x in self.npu_past
        if programs == 1:
            mask = f"{entry.name} < {x}numel"
            if x in self.npu_past:
                more, step = self.npu_past[x]
                code.writeline(f"for {x}offset in range(0, {x}numel + {more}, {step}):")
            elif looped:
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
        if short_step:
            whole = isinstance(piece, int) and int(entry.numel) % piece == 0 and piece % block == 0
            mask = f"{ranges} < {block}" if whole else f"({ranges} < {block}) & ({mask})"
        code.writeline(self.create_constant_mask(entry) if self._has_constant_mask(entry)
                       else f"{entry.mask_name()} = {mask}")


# How two partial results of a reduction become one.
COMBINE = {"sum": "{} + {}", "prod": "{} * {}", "max": "tl.maximum({}, {})", "min": "tl.minimum({}, {})"}


class NpuTemplateKernel(TritonTemplateKernel):
    """Upstream's, generating a reduction fused behind the template (NpuScheduling.can_fuse_reduction_epilogue): of each
    row of its output, or of each equal part of one, in a tile that holds whole rows, or, where the template steps
    through a row's tiles or a batch's matrices (totals_start, totals_end), over the steps; of each whole matrix, its
    rows in a tile, likewise; or of each whole column.
    One that makes its A of another matmul (chained_mm.fit) has `made_a`, inner, that matmul's kernel, and epilogues,
    the loops behind each."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.totals = None
        self.folds_batch = False
        self.inner = self.made_name = self.epilogues = None
        self._register_extra_template_env_fns(self.totals_start, self.totals_end, self.made_a)

    def made_a(self, name, *args, **kwargs):
        """`store_output` of the matmul before this one, with its own loops, into the variable `name`."""
        inner, self.made_as = self.inner, name
        numels = {"x": sympy_product(inner.output_node.get_size()), "r0_": sympy.S.One}
        trees = self.construct_range_trees(
            pid_cache=None, inside_reduction=False, is_reduction=False, numels=numels, no_x_dim=False)
        with unittest.mock.patch.multiple(
                self, output_node=inner.output_node, input_nodes=inner.input_nodes, prefix_args=inner.prefix_args,
                epilogue_fn=inner.epilogue_fn, range_trees=trees, range_tree_nodes={}, numels=numels):
            return self.store_output(*args, **kwargs)

    def codegen_prologues_in_subgraphs(self, groups, preserves_zeros):
        """Upstream's; a prologue that reads nothing, zeros too, is masked: a constant alone is of one element in one
        dimension, which cannot be broadcast to a tile, and takes the tile's shape from the mask."""
        super().codegen_prologues_in_subgraphs(
            groups, lambda node: bool(node.read_writes.reads) and preserves_zeros(node))

    def _compute_fusion_metadata(self, scheduling, epilogue_nodes, *args):
        """Upstream's, the loops behind each of two matmuls at its own store."""
        super()._compute_fusion_metadata(scheduling, epilogue_nodes, *args)
        if self.epilogues:
            self._epilogue_nodes_by_subgraph = dict(enumerate(self.epilogues))

    def store(self, name, index, value, mode=None):
        """Upstream's; of the A that the kernel makes, the variable it is read from, zero outside the matrix."""
        if name != self.made_name:
            return super().store(name, index, value, mode)
        dtype = triton_type(V.graph.get_dtype(name))
        self.stores.writeline(f"{self.made_as} = tl.where({self.template_mask}, {value}, 0.0).to({dtype})")

    def totals_start(self):
        """Before the loop over the steps: each reduction's identity. Filled once the reductions are generated."""
        self.totals = [], []
        return self._register_hook("<TOTALS_START>", lambda: "\n".join(self.totals[0]))

    def totals_end(self):
        """Behind the loop: the store of each reduction."""
        return self._register_hook("<TOTALS_END>", lambda: "\n".join(self.totals[1]))

    def split_and_set_ranges(self, lengths):
        """Upstream's; the ranges a reduction keeps and those it folds are together those of the template's output."""
        kept, folded = lengths
        if not folded:
            return super().split_and_set_ranges(lengths)
        if self.folds_batch:
            positions, _ = super().split_and_set_ranges([[*folded, *kept], []])
            return [positions[len(folded):], positions[:len(folded)]]
        if self._folds_columns():
            positions, _ = super().split_and_set_ranges([[*kept[:-1], *folded, kept[-1]], []])
            return [[*positions[:len(kept) - 1], positions[-1]], positions[len(kept) - 1:-1]]
        positions, _ = super().split_and_set_ranges([[*kept, *folded], []])
        return [positions[:len(kept)], positions[len(kept):]]

    def _folds_columns(self):
        """Whether the kernel's reduction folds the columns of the template's output."""
        from pytorchsim.frontend.inductor.templates import mm

        return mm.reduces_columns(V.graph.scheduler.current_node.get_nodes())

    def _folds_matrices(self):
        """Whether the kernel's reduction folds each matrix of the template's output."""
        from pytorchsim.frontend.inductor.templates import mm

        return mm.reduces_matrices(V.graph.scheduler.current_node.get_nodes())

    def _part(self):
        """(the elements the current reduction folds into one, those of a row of the template's output)."""
        _, (_, folded) = self.current_node.group
        return int(folded), int(self.output_node.get_size()[-1])

    def _adds_up(self):
        """Whether the current reduction takes the steps of the template's loop together: all but that of whole
        columns or of parts of a row, which one step holds."""
        part, row = self._part()
        return self.totals is not None and (
            self.folds_batch or self._folds_matrices() or part == row and not self._folds_columns())

    def reduction(self, dtype, src_dtype, reduction_type, value):
        """The rows of the tile, or their parts, or its matrix as it is, reduced: the elements past the output's end as
        the reduction's identity, and in float32 for a narrower float, as upstream's."""
        part, row = self._part()
        folds_columns, steps = self._folds_columns(), self._adds_up()
        wide = torch.float32 if low_precision_fp(value.dtype) else value.dtype
        value = V.ops.to_dtype(value, wide) if wide != value.dtype else value
        *batch, rows, columns = self.template_out_shape
        axis, each, batch = len(batch), ":, " * len(batch), "".join(f"{n}, " for n in batch)
        identity = constant_repr(ir.Reduction.default_value(reduction_type, wide))
        code = f"tl.where({self.template_mask}, {value}, {identity})"
        fold = get_triton_reduction_function(reduction_type)
        if folds_columns:
            out = self.cse.generate(self.compute, f"{fold}({code}, {axis})[{each}None, :]", dtype=wide,
                                    shape=(*self.template_out_shape[:-2], "1", columns))
            return V.ops.to_dtype(out, dtype) if dtype != wide else out
        if self.folds_batch:
            code, shape = f"{fold}({code}, 0)[None]" if batch else code, (*["1"] * axis, rows, columns)
        elif self._folds_matrices():
            code = f"{fold}({fold}({code}, {axis + 1}), {axis})[{each}None, None]"
            shape = (*self.template_out_shape[:-2], "1", "1")
        elif part == row:
            code, shape = f"{fold}({code}, {axis + 1})[{each}:, None]", (*self.template_out_shape[:-1], "1")
        else:
            code = f"{fold}(tl.reshape({code}, ({batch}{rows}, {columns} // {part}, {part})), {axis + 2})"
            shape = (*self.template_out_shape[:-1], f"{columns} // {part}")
        if steps:
            total = f"total{len(self.totals[0])}"
            self.totals[0].append(f"{total} = tl.full(({', '.join(shape)}), {identity}, {triton_type(wide)})")
            self.compute.writeline(f"{total} = {COMBINE[reduction_type].format(total, code)}")
            return self.cse.namedvar(total, dtype=wide, shape=shape)
        out = self.cse.generate(self.compute, code, dtype=wide, shape=shape)
        return V.ops.to_dtype(out, dtype) if dtype != wide else out

    def store_reduction(self, name, index, value):
        """Store what `reduction` left, at `index` of the first element of each row, or part of one, column or matrix, where
        the axes of the tile are inside the output: a program that holds one matrix of a batch has none past the last."""
        (part, row), folds_columns, steps = self._part(), self._folds_columns(), self._adds_up()
        sizes, kept = self.output_node.get_size(), self.template_indices[:-1]
        if self.folds_batch:
            sizes, kept = sizes[1:], self.template_indices[1:]
        first = [sympy_index_symbol(i) for i in kept]
        tiled = 1 - len(self.template_out_shape)
        inside = ["row_mask", "column_mask"] if self.folds_batch else [
            f"({i} < {n})" for i, n in zip(kept[tiled:], sizes[:len(kept)][tiled:])]
        if folds_columns:
            first[-1:] = [sympy.S.Zero, sympy_index_symbol(self.template_indices[-1])]
            inside[-1] = f"({self.template_indices[-1]} < {row})"
        elif self._folds_matrices():
            first[-1:] = [sympy.S.Zero, sympy.S.Zero]
            inside = ["matrix_mask"] if steps and inside[:-1] else inside[:-1]
        elif not self.folds_batch and part == row:
            first.append(sympy.S.Zero)
        elif not self.folds_batch:
            parts, start = f"{self.template_out_shape[-1]} // {part}", ""
            ones = len(self.template_out_shape) - 1
            if self.totals is not None:
                start = f"n_idx * (WINDOW_N // {part}) + "
                inside.append(f"(tl.arange(0, {parts})[{'None, ' * ones}:] < WINDOW_N // {part})")
            at = self.cse.generate(self.compute, f"{start}tl.arange(0, {parts})[{'None, ' * ones}:]", dtype=torch.int32,
                                   shape=("1",) * ones + (parts,))
            first.append(part * sympy_index_symbol(str(at)))
            inside.append(f"({at} < {row // part})")
        index = sympy_subs(index, {position: entry.expr for position, entry in self.range_tree_nodes.items()})
        index = sympy_subs(index, {self.range_trees[0].symbol(): sympy_dot(
            ir.FlexibleLayout.contiguous_strides(sizes), first)})
        if self.folds_batch:
            whole = sizes[0] * sizes[1]
            index = index.replace(lambda e: isinstance(e, ModularIndexing) and e.args[1:] == (1, whole),
                                  lambda e: e.args[0])
        at = self.index_to_str(join_dimensions(index))
        if not inside:
            at = f"tl.full([{', '.join('1' * len(self.template_out_shape))}], {at}, tl.int32)"
        store = f"tl.store({self.args.output(name)} + ({at}), {value}, {' & '.join(inside) or None})"
        if steps:
            self.totals[1].append(store)
        else:
            self.stores.writeline(DeferredLine(name, store))
