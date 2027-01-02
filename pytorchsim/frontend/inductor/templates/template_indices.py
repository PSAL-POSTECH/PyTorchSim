"""The operands a template fuses are read at its own indices. Inductor renames those of its loop variables that are one
index each, after it gave them their ranges; a loop over several indices is left a quotient of the element's number, and
an operand repeated along one of them is read at a remainder of that."""

import sympy


def install():
    """Wrap TritonTemplateKernel's set-up of a contiguous index and its prepare_indexing."""
    from torch._inductor.ir import FlexibleLayout
    from torch._inductor.select_algorithm import TritonTemplateKernel
    from torch._inductor.utils import sympy_dot, sympy_index_symbol
    upstream_setup = TritonTemplateKernel._setup_contiguous_index_state
    upstream_prepare = TritonTemplateKernel.prepare_indexing

    def _setup_contiguous_index_state(self, indices, index_symbols, lengths, *args, **kwargs):
        """Inductor's, the element's number in the indices and their ranges kept on the range tree they belong to."""
        got = upstream_setup(self, indices, index_symbols, lengths, *args, **kwargs)
        symbols = [sympy_index_symbol(name) for name in indices]
        self.range_trees[0]._npu_indices = (
            sympy_dot(FlexibleLayout.contiguous_strides(lengths), symbols), dict(zip(symbols, lengths)))
        return got

    def prepare_indexing(self, index):
        """Inductor's index, each loop variable that is a sum of whole template indices written as that sum."""
        return _in_template_indices(self, upstream_prepare(self, index))

    TritonTemplateKernel._setup_contiguous_index_state = _setup_contiguous_index_state
    TritonTemplateKernel.prepare_indexing = prepare_indexing


def _in_template_indices(kernel, index):
    """`index` with every loop variable over several template indices as their sum, simplified under their ranges; as it
    is where it has none."""
    from torch._inductor import virtualized
    from torch.utils._sympy.functions import FloorDiv, ModularIndexing
    root = kernel.range_trees[0] if kernel.range_trees else None
    element, ranges = getattr(root, "_npu_indices", (None, {}))
    simplify = virtualized.V.graph.sizevars.simplify_with_ranges
    sums = {}
    for symbol in sympy.sympify(index).free_symbols - ranges.keys() if ranges else ():
        entry = kernel.range_tree_nodes.get(symbol)
        if entry is None or entry.root is not root or entry.divisor == 1 and entry.length == root.numel:
            continue
        by_index = simplify(entry.expr.subs(root.index_sym(), element), ranges)
        if not by_index.has(FloorDiv, ModularIndexing):
            sums[symbol] = by_index
    return simplify(index.subs(sums), ranges) if sums else index
