"""npu's Inductor wrapper: upstream's Python wrapper, with the spec of each user-written Triton kernel (a wrap_triton
launch: the ops npu lowers itself, a model's own kernel) handed to PTB as the generated kernels' is, and a line
before each Triton kernel's call naming the buffer each parameter is, which the launch records (launch.json)."""

import sympy
from torch._inductor import ir
from torch._inductor.codegen.wrapper import PythonWrapperCodegen
from torch._inductor.virtualized import V

from pytorchsim import config
from pytorchsim.frontend.inductor import memory_space_assignment, weight_layout
from pytorchsim.frontend.inductor.backend_options import options, tensor_arg
from pytorchsim.frontend.inductor.triton_kernels import prefetch


class NpuWrapperCodegen(PythonWrapperCodegen):
    cross_program_prefetched = False
    prefetches_launched, under_way = 0, ()

    @staticmethod
    def create(is_subgraph, subgraph_name, parent_wrapper, partition_signatures=None):
        """Upstream's choice, with this class for a graph's own wrapper (a subgraph's stays upstream's)."""
        if is_subgraph:
            return PythonWrapperCodegen.create(is_subgraph, subgraph_name, parent_wrapper, partition_signatures)
        return NpuWrapperCodegen()

    def write_args(self, input_names):
        """Unpack the inputs as Inductor does, those the graph was compiled for laid out or folded (weight_layout)."""
        super().write_args(input_names)
        meta = getattr(getattr(V.graph, "module", None), "meta", {})
        lines = [f"{input_names[i]} = laid_out({input_names[i]}, {order})"
                 for i, order in meta.get(weight_layout.META, {}).items()]
        if lines:
            lines.insert(0, "from pytorchsim.frontend.inductor.weight_layout import laid_out")
        if folded := meta.get(weight_layout.FOLDED):
            lines.append("from pytorchsim.frontend.inductor.fold import Fold, folded, spread")
            lines += [f"{input_names[i]} = {copy}({input_names[i]}, {fold})" for i, (copy, fold) in folded.items()]
        for line in lines:
            self.prefix.writeline(line)

    def define_user_defined_triton_kernel(self, kernel, configs, kwargs, restore_value_args, reset_to_zero_args,
                                          grids, epilogue_fusion, launch_kwargs):
        """Upstream's, PTB's options joining the launch kwargs it filters into backend_options: a tensor the launch
        writes (upstream's analysis of the kernel's TTIR) inout, else in; the launch's grid over z, y, x, the largest
        of its configs' (grid_rule true, as Triton's grids are); its integer scalars. Its tensors are in DRAM: what
        tiles it accesses them by is not known before it is compiled (memory_space_assignment._takes_in_dram)."""
        hint = V.graph.sizevars.optimization_hint
        writes = {dep.name for dep in V.graph.scheduler.current_node.node.arg_accesses.read_writes.writes}
        args, scalars = [], {}
        for param in kernel.params:
            arg = kwargs.get(param.name)
            if isinstance(arg, (ir.Buffer, ir.ReinterpretView)):
                role = "inout" if param.name in writes else "in"
                args.append(tensor_arg(role, arg.get_layout(), view=True))
            elif not param.is_constexpr and isinstance(arg, (int, sympy.Expr)):
                scalars[param.name] = int(hint(arg))
        grid = [max(int(hint(([*g] + [1, 1, 1])[i])) for g in grids) for i in range(3)]
        spec = options(args, grid, ["z", "y", "x"], True, scalars)
        return super().define_user_defined_triton_kernel(
            kernel, configs, {**kwargs, **spec}, restore_value_args, reset_to_zero_args, grids, epilogue_fusion,
            (*launch_kwargs, *spec))

    def generate_kernel_call(self, kernel_name, call_args, *, triton=True, raw_keys=None, raw_args=None,
                             triton_meta=None, cross_program_prefetch=False, asynchronous=None, **kwargs):
        """Upstream's call, after `name_launch({parameter: buffer})`: parameters from the user kernel's raw_keys, else
        the order of triton_meta's signature, which is the call's. In timing mode the prefetches due come before it,
        themselves launched `cross_program_prefetch`, or `asynchronous` under that name."""
        if triton and config.pytorchsim_timing_mode and not cross_program_prefetch and asynchronous is None:
            self._generate_prefetches()
        if triton:
            params = raw_keys if raw_keys is not None else list((triton_meta or {}).get("signature", ()))
            raws = raw_args if raw_args is not None else [None] * len(call_args)
            names = {p: n for p, a, r in zip(params, call_args, raws) if (n := _buffer_name(a, r))}
            self.add_import_once("from pytorchsim.backend.launcher import name_launch")
            how = ", cross_program_prefetch=True" if cross_program_prefetch else ""
            how += f", asynchronous={asynchronous!r}" if asynchronous else ""
            self.writeline(f"name_launch({names!r}{how})")
        super().generate_kernel_call(kernel_name, call_args, triton=triton, raw_keys=raw_keys,
                                     raw_args=raw_args, triton_meta=triton_meta, **kwargs)

    def _generate_prefetches(self):
        """What comes before the call of the kernel being generated: before the graph's first, the launch of its
        cross-program prefetch; the launch of each prefetch due by now (a kernel without such a call may have passed);
        and a wait for each one this kernel is the first to read."""
        if not self.cross_program_prefetched:
            self.cross_program_prefetched = True
            name = memory_space_assignment.cross_program_prefetch()
            if name is not None:
                prefetch.launch(self, name, cross_program_prefetch=True)
        planned, at = memory_space_assignment.prefetches_due()
        while self.prefetches_launched < len(planned) and planned[self.prefetches_launched].launched <= at:
            piece = planned[self.prefetches_launched]
            self.prefetches_launched += 1
            launch = f"{piece.name}+{piece.start}"
            prefetch.launch(self, piece.name, piece.start, piece.bytes, asynchronous=launch)
            self.under_way = (*self.under_way, (piece.used, launch))
        for launch in (launch for used, launch in self.under_way if used == at):
            self.add_import_once("from pytorchsim.backend.launcher import join_launch")
            self.writeline(f"join_launch({launch!r})")
        self.under_way = tuple((used, launch) for used, launch in self.under_way if used != at)


def _buffer_name(arg, raw):
    """The buffer a call argument is: its IR node's name (a view's is its buffer's), or the argument itself when
    the graph has an input, buffer or constant of that name; None for a number or an expression."""
    if isinstance(raw, ir.IRNode):
        try:
            return raw.get_name()
        except NotImplementedError:
            return None
    if isinstance(arg, str) and V.graph.try_get_buffer(arg) is not None:
        return arg
    return None
