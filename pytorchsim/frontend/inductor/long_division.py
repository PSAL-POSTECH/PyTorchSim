"""torchsim.long_division: one 32-bit half of what a 64-bit magnitude divided by a constant gives, by the 64 rounds
XLA writes out for a TPU (long_steps.py). It is one node of the graph, and the rounds stand in the
kernel that computes it, where its loop body has the one op."""

import functools

import torch
from torch._inductor.virtualized import V, ops

from pytorchsim.frontend.inductor.long_steps import Step, rounds, write_out

HALF = torch.uint32
NAMES = {"shl": "bitwise_left_shift", "shr": "bitwise_right_shift", "or": "bitwise_or", "and": "bitwise_and",
         "xor": "bitwise_xor", "not": "logical_not", "select": "where"}

_lib = torch.library.Library("torchsim", "FRAGMENT")
_lib.define("long_division(Tensor low, Tensor? high, int divisor, int part) -> Tensor",
            tags=[torch.Tag.pt2_compliant_tag, torch.Tag.pointwise])
LONG_DIVISION = torch.ops.torchsim.long_division.default


def _divide(low, high, divisor, part):
    """Result `part`, the low or high half of the quotient or of the remainder, of the magnitude of halves `low` and
    `high`, None for 0, by `divisor`."""
    def emit(op, *operands):
        operands = [x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.bool if type(x) is bool else HALF)
                    for x in operands]
        return getattr(torch, NAMES.get(op, op))(*operands)
    return write_out(rounds(divisor, high is None), part, {0: low, 1: high}, emit)


torch.library.impl("torchsim::long_division", "CompositeExplicitAutograd", lib=_lib)(_divide)
torch.library.register_fake("torchsim::long_division", lib=_lib)(
    lambda low, high, divisor, part: torch.empty_like(low if high is None else torch.add(low, high)))


def result(n):
    """The place of the step that node `n`, a long_division of a graph, is the result of."""
    return rounds(n.args[2], n.args[1] is None).results[n.args[3]].at


def needed(n):
    """{place: step} of the steps that node `n`, a long_division of a graph or a loop body, takes."""
    _, high, divisor, part = n.args[-4:]
    made = rounds(divisor, high is None)
    return {at: made.steps[at - 2] for at in made.needed([part])}


def count(n):
    """How many steps of node `n`, a long_division, are no selects, and how many of their results selects read."""
    steps = needed(n)
    computed = {at for at, (op, *_) in steps.items() if op != "select"}
    read = {x.at for op, *operands in steps.values() if op == "select" for x in operands if isinstance(x, Step)}
    return len(computed), len(read & computed)


def install():
    """Lower torchsim.long_division to an op of a loop body, which a kernel writes out, and have Inductor count it as the
    steps it is where it asks whether a loop is too large to compute again."""
    from torch._inductor import ir, ops_handler
    from torch._inductor.codegen.triton import TritonOverrides
    from torch._inductor.dtype_propagation import DtypePropagationOpsHandler
    from torch._inductor.lowering import lowerings, make_pointwise, register_lowering

    if LONG_DIVISION in lowerings:
        return

    def emit(op, *operands):
        return getattr(ops, NAMES.get(op, op))(*(x if not isinstance(x, int) else ops.constant(
            x, torch.bool if type(x) is bool else HALF) for x in operands))

    def write(low, high, divisor, part):
        """Write the steps of a result into the kernel, those another result took before once: as long as the kernel
        still holds all it computed since, its table of values being the same."""
        cse = V.kernel.cse
        if getattr(cse, "npu_rounds", (None,))[0] is not cse._cache:
            cse.npu_rounds = cse._cache, {}
        values = cse.npu_rounds[1].setdefault((str(low), str(high), divisor), {0: low, 1: high})
        return write_out(rounds(divisor, high is None), part, values, emit)

    upstream = ir.Loops.inner_fn_opcount

    @functools.wraps(upstream)
    def inner_fn_opcount(self):
        made = upstream(self)
        return made if "long_division" not in made.used_ops else made._replace(
            num_ops=made.num_ops + len(rounds(3, True).steps))

    ir.Loops.inner_fn_opcount = inner_fn_opcount
    ops_handler.OpsHandler.long_division = lambda self, low, high, divisor, part: NotImplemented
    ops_handler.DefaultHandler.long_division = ops_handler.DefaultHandler._call_default("long_division")
    DtypePropagationOpsHandler.long_division = lambda self, low, high, divisor, part: HALF
    TritonOverrides.long_division = staticmethod(write)

    @register_lowering(LONG_DIVISION, broadcast=True, type_promotion_kind=None)
    def long_division(low, high, divisor, part):
        return make_pointwise(lambda x, y=None: ops.long_division(x, y, divisor, part))(
            *((low,) if high is None else (low, high)))
