"""The ops npu preserves, so our lowering handles each one in one place instead of meeting its pieces.

An entry is wrapped, never removed: the wrapper returns NotImplemented for an npu call, which leaves the op in
the graph (torch/fx/experimental/proxy_tensor.py:1386), and defers to upstream's decomposition for every other
device, so a cpu or cuda compile in this process is unchanged.

Upstream's share of this: Inductor loads the device backends before it snapshots the table and says a backend
may register decompositions there (torch/_inductor/compile_fx.py:3379), NotImplemented is how its own
decompositions decline (decomposition.py:167, and aten.mm declines by device at :576), and torch.export calls
an op left in the graph "preserved" (export/exported_program.py:223). Ours: the table is a private module
global with no API to amend an entry, and wrapping a function someone else registered is this file's own doing.
remove_decompositions() would drop the entry for every device instead, which is why it is not used here."""

import functools

import torch
from torch._inductor.decomposition import decompositions, fast_random_decomps

aten = torch.ops.aten

#: What the accelerator runs as one kernel. Upstream decomposes only some of them today; an op it preserves
#: already is listed all the same, so the set says what our lowering owns and a decomposition added upstream
#: later is held by this list. Which SDPA variant the graph holds is _fused_sdp_choice's answer, not this set's.
#: The normalizations are not here: timed on main, their decomposed form reads the row once and lands within
#: 0.83 to 1.13 of the Pallas measurement, so holding them would only hand our lowering six ops upstream has
#: no lowering for.
PRESERVED_OPS = (
    aten.scaled_dot_product_attention.default,
    aten._scaled_dot_product_attention_math.default,
    aten._scaled_dot_product_fused_attention_overrideable.default,
    aten.mm.default,
    aten.bmm.default,
    aten.addmm.default,
    aten._grouped_mm.default,
    aten.convolution.default,
    aten.convolution_backward.default,
    aten.sort.default,
    aten.sort.stable,
    aten.topk.default,
)


def install():
    """Wrap every PRESERVED_OPS decomposition, then drop the table Inductor cached without them."""
    for op in PRESERVED_OPS:
        decomposition = decompositions.get(op)
        if decomposition is None or getattr(decomposition, "_npu_preserved", False):
            continue
        decompositions[op] = _preserve(decomposition)
    fast_random_decomps.cache_clear()


def _preserve(decomposition):
    """NotImplemented when any argument is an npu tensor, upstream's answer otherwise."""
    @functools.wraps(decomposition)
    def wrapper(*args, **kwargs):
        if any(isinstance(a, torch.Tensor) and a.is_npu for a in (*args, *kwargs.values())):
            return NotImplemented
        return decomposition(*args, **kwargs)

    wrapper._npu_preserved = True
    return wrapper
