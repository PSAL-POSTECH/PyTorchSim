"""What XLA's loop over a large gather holds for all its trips, copied to the scratchpad in a kernel of its own."""

import torch

from pytorchsim.frontend.inductor import gather_window
from pytorchsim.frontend.postgrad.assign_layouts import SLOT

aten = torch.ops.aten


def copy_held(graph):
    """Have each such loop of an npu `graph` read a copy of what it holds (gather_window.held_by). How many copies. XLA
    makes them behind its fusions, so each reads the result of a kernel and computes none of it."""
    picks = [n for n in graph.nodes if gather_window.is_row_pick(n) and n.meta["val"].is_npu]
    held = [item for pick in picks for item in gather_window.held_by(pick).items()]
    for read, readers in held:
        gather_window.viewed(read).meta["inductor_realize_to_strides"] = True
        with graph.inserting_before(min(readers)):
            made = graph.call_function(aten.clone.default, (read,))
        made.meta.update({key: read.meta[key] for key in (SLOT,) if key in read.meta}, val=read.meta["val"].clone(),
                         inductor_realize_to_strides=True, npu_own_kernel=True, **{gather_window.STAGED: True})
        for reader in readers:
            reader.replace_input_with(read, made)
    for pick in picks:
        pick.meta.pop("gather_loop", None)
    return len(held)
