"""npu's Inductor wrapper: upstream's Python wrapper, with the spec of each user-written Triton kernel (a wrap_triton
launch: the ops npu lowers itself, a model's own kernel) handed to PTB as the generated kernels' is, and a line
before each Triton kernel's call naming the buffer each parameter is, which the launch records (launch.json)."""

import sympy
from torch._inductor import ir
from torch._inductor.codegen.wrapper import PythonWrapperCodegen
from torch._inductor.virtualized import V

from pytorchsim.frontend.inductor import graph_memory, weight_layout
from pytorchsim.frontend.inductor.backend_options import options, tensor_arg


class NpuWrapperCodegen(PythonWrapperCodegen):
    @staticmethod
    def create(is_subgraph, subgraph_name, parent_wrapper, partition_signatures=None):
        """Upstream's choice, with this class for a graph's own wrapper (a subgraph's stays upstream's)."""
        if is_subgraph:
            return PythonWrapperCodegen.create(is_subgraph, subgraph_name, parent_wrapper, partition_signatures)
        return NpuWrapperCodegen()

    def write_args(self, input_names):
        """Unpack the inputs as Inductor does, the weights the graph was compiled for laid out so (weight_layout)."""
        super().write_args(input_names)
        meta = getattr(getattr(V.graph, "module", None), "meta", {})
        lines = [f"{input_names[i]} = channels_last({input_names[i]})" for i in meta.get(weight_layout.META, ())]
        lines += [f"{input_names[i]} = columns({input_names[i]}, *{how})"
                  for i, how in meta.get(weight_layout.COLUMNS, {}).items()]
        if lines:
            lines.insert(0, "from pytorchsim.frontend.inductor.weight_layout import channels_last, columns")
        for line in lines:
            self.prefix.writeline(line)

    def define_user_defined_triton_kernel(self, kernel, configs, kwargs, restore_value_args, reset_to_zero_args,
                                          grids, epilogue_fusion, launch_kwargs):
        """Upstream's, PTB's options joining the launch kwargs it filters into backend_options: a tensor the launch
        writes (upstream's analysis of the kernel's TTIR) inout, else in; the launch's grid over z, y, x, the largest
        of its configs' (grid_rule true, as Triton's grids are); its integer scalars."""
        hint = V.graph.sizevars.optimization_hint
        writes = {dep.name for dep in V.graph.scheduler.current_node.node.arg_accesses.read_writes.writes}
        args, scalars = [], {}
        for param in kernel.params:
            arg = kwargs.get(param.name)
            if isinstance(arg, (ir.Buffer, ir.ReinterpretView)):
                args.append(tensor_arg("inout" if param.name in writes else "in", arg.get_layout(), view=True))
            elif not param.is_constexpr and isinstance(arg, (int, sympy.Expr)):
                scalars[param.name] = int(hint(arg))
        grid = [max(int(hint(([*g] + [1, 1, 1])[i])) for g in grids) for i in range(3)]
        spec = options(args, grid, ["z", "y", "x"], True, scalars)
        return super().define_user_defined_triton_kernel(
            kernel, configs, {**kwargs, **spec}, restore_value_args, reset_to_zero_args, grids, epilogue_fusion,
            (*launch_kwargs, *spec))

    def generate_kernel_call(self, kernel_name, call_args, *, triton=True, raw_keys=None, raw_args=None,
                             triton_meta=None, **kwargs):
        """Upstream's call, after `name_launch({parameter: buffer})`: parameters from the user kernel's
        raw_keys, else the order of triton_meta's signature, which is the call's."""
        if triton:
            params = raw_keys if raw_keys is not None else list((triton_meta or {}).get("signature", ()))
            raws = raw_args if raw_args is not None else [None] * len(call_args)
            names = {p: n for p, a, r in zip(params, call_args, raws) if (n := _buffer_name(a, r))}
            self.add_import_once("from pytorchsim.backend.launcher import name_launch")
            self.writeline(f"name_launch({names!r})")
            self._start_copies()
        super().generate_kernel_call(kernel_name, call_args, triton=triton, raw_keys=raw_keys,
                                     raw_args=raw_args, triton_meta=triton_meta, **kwargs)

    def _start_copies(self):
        """The line that starts the copies graph_memory plans to run beside the kernel whose call follows."""
        node = getattr(V.graph.scheduler, "current_node", None)
        inputs = graph_memory.copies_with(node) if node is not None else []
        if inputs:
            self.add_import_once("from pytorchsim.simulator.timing import copy_ahead")
            self.writeline(f"copy_ahead.start([{', '.join(inputs)}])")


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
