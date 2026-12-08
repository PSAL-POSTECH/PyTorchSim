"""npu's Inductor wrapper: upstream's Python wrapper, with the spec of each user-written Triton kernel (a wrap_triton
launch: the ops npu lowers itself, a model's own kernel) handed to PTB as the generated kernels' is."""

import sympy
from torch._inductor import ir
from torch._inductor.codegen.wrapper import PythonWrapperCodegen
from torch._inductor.virtualized import V

from pytorchsim.frontend.inductor.backend_options import options, tensor_arg


class NpuWrapperCodegen(PythonWrapperCodegen):
    @staticmethod
    def create(is_subgraph, subgraph_name, parent_wrapper, partition_signatures=None):
        """Upstream's choice, with this class for a graph's own wrapper (a subgraph's stays upstream's)."""
        if is_subgraph:
            return PythonWrapperCodegen.create(is_subgraph, subgraph_name, parent_wrapper, partition_signatures)
        return NpuWrapperCodegen()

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
