"""A softmax as TorchTPU lowers it. XLA turns a reduce whose result is broadcast back over what it folds into a
reduce-window, whose every element is its row's maximum (torchsim.row_max): each kernel that reads it computes it, in
that of the matmul that makes the rows too where with_matmul; one over another dimension than the last is stored."""

import torch
from torch._prims_common import ELEMENTWISE_TYPE_PROMOTION_KIND, elementwise_dtypes

_lib = torch.library.Library("torchsim", "FRAGMENT")
_lib.define("row_max(Tensor self, bool with_matmul=False, int dim=-1) -> Tensor", tags=torch.Tag.pt2_compliant_tag)


def _row_max(x, with_matmul=False, dim=-1):
    return x.amax(dim, keepdim=True).expand_as(x).contiguous()


torch.library.impl("torchsim::row_max", "CompositeExplicitAutograd", lib=_lib)(_row_max)
torch.library.register_fake("torchsim::row_max", lib=_lib)(
    lambda x, with_matmul=False, dim=-1: torch.empty_like(x))

ROW, ROW_MAX = 1024, torch.ops.torchsim.row_max.default


def maximum(x, dim, with_matmul=False):
    """The maximum over `dim`, kept: a row_max along the last of several rows of several matrices, or along another of
    two more dimensions, that a kernel holds whole, else a reduce, which is a buffer. XLA makes no reduce-window of the
    rows of one matrix."""
    dim %= x.dim()
    row, axes, is_last = x.shape[dim], sum(n != 1 for d, n in enumerate(x.shape) if d != dim), dim == x.dim() - 1
    if axes > 1 and isinstance(row, int) and 1 < row <= ROW and not (is_last and x.shape[-2] == 1):
        return ROW_MAX(x, with_matmul) if is_last else ROW_MAX(x, False, dim)
    return x.amax(dim, keepdim=True)


def softmax(x, dim, half_to_float):
    """exp(x - maximum) times the reciprocal of its sum, as TorchTPU lowers it: upstream divides by the sum."""
    wide, result = elementwise_dtypes(x, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT)
    x = x.contiguous().to(wide)
    raised = torch.exp(x - maximum(x, dim))
    return (raised * raised.sum(dim, keepdim=True).reciprocal()).to(wide if half_to_float else result)


def folded(n):
    """The dimension that the row_max `n` of a graph is over."""
    return n.args[2] if len(n.args) > 2 else -1


def row_loop(body):
    """The loop variable of LoopBody `body`, which has a row_max, that walks the rows it is over: the last of more than
    one element, where the row_max names none."""
    for block in [body.root_block, *body.subblocks.values()]:
        for n in block.graph.nodes:
            if n.target == "row_max" and len(n.args) > 3 and n.args[3] is not None:
                row, = body.indexing_exprs[n.args[3].args[1].args[0]].free_symbols
                return row
    return [v for vs, ns in zip(body.vars, body.sizes) for v, n in zip(vs, ns) if n != 1][-1]


def reads_rows(node):
    """Whether scheduler node `node` computes a row_max, in blocks of whole rows then."""
    body = getattr(node, "_body", None)
    return body is not None and hasattr(body, "op_counts") and "row_max" in body.op_counts


def joins_matmul(node):
    """Whether every row_max that scheduler node `node` computes is one for the kernel of the matmul before it."""
    body = getattr(node, "_body", None)
    blocks = [body.root_block, *body.subblocks.values()] if body is not None and hasattr(body, "root_block") else []
    return all(n.args[2] for block in blocks for n in block.graph.nodes if n.target == "row_max")


def _code(x, with_matmul, at=None):
    """The maximum of each row of the tile, the elements past its end left out: the mask of a template's operand, or of
    a kernel's last axis, or of that along which the place `at` changes."""
    from torch._inductor.virtualized import V

    kernel = V.kernel
    mask, axis = getattr(kernel, "template_mask", None), len(x.shape) - 1
    if at is not None:
        axis, = (d for d, n in enumerate(at.shape) if str(n) != "1")
    if mask is None and not hasattr(kernel, "template_out_shape"):
        tree = [tree for tree in kernel.range_trees if tree.numel != 1][axis - len(x.shape)]
        mask = None if kernel._has_constant_mask(tree) else tree.mask_name()
    value = x if mask in (None, "None") else f"tl.where({mask}, {x}, float('-inf'))"
    return f"tl.max({value}, {axis}, keep_dims=True)"


def install():
    """Lower torchsim.row_max to an op of the loop bodies, which the kernels' code generators have as `_code`."""
    from torch._inductor import ir, ops_handler
    from torch._inductor.codegen.triton import TritonOverrides
    from torch._inductor.dtype_propagation import DtypePropagationOpsHandler
    from torch._inductor.lowering import lowerings, register_lowering
    from torch._inductor.virtualized import ops

    if ROW_MAX in lowerings:
        return
    ops_handler.OpsHandler.row_max = lambda self, x, with_matmul, at=None: NotImplemented
    ops_handler.DefaultHandler.row_max = ops_handler.DefaultHandler._call_default("row_max")
    DtypePropagationOpsHandler.row_max = lambda self, x, with_matmul, at=None: x.dtype
    TritonOverrides.row_max = staticmethod(_code)

    @register_lowering(ROW_MAX, type_promotion_kind=None)
    def row_max(x, with_matmul=False, dim=-1):
        load, is_last = x.data.make_loader(), dim % len(x.get_size()) == len(x.get_size()) - 1
        at = lambda index: () if is_last else (ops.index_expr(index[dim], torch.int32),)
        made = ir.Pointwise.create(device=x.get_device(), dtype=x.get_dtype(), ranges=x.get_size(),
                                   inner_fn=lambda index: ops.row_max(load(index), with_matmul, *at(index)))
        if not is_last:
            made.realize()
        return made


DECOMPOSITIONS = {torch.ops.aten._softmax.default: softmax}
