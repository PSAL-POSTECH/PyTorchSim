"""torchsim.pack_places and torchsim.pick_places: a gather along the columns of rows in two steps, as XLA has it. Each
place becomes one integer, the column above the row, and a list of such integers picks the elements."""

import torch

_lib = torch.library.Library("torchsim", "FRAGMENT")
_lib.define("pack_places(Tensor index, int rows, int columns) -> Tensor", tags=torch.Tag.pt2_compliant_tag)
_lib.define("pick_places(Tensor self, Tensor places) -> Tensor", tags=torch.Tag.pt2_compliant_tag)
PACK, PICK = torch.ops.torchsim.pack_places.default, torch.ops.torchsim.pick_places.default


def row_bits(rows):
    """How many low bits of a packed place hold its row."""
    return (rows - 1).bit_length()


def _pack(index, rows, columns):
    row = torch.arange(rows, device=index.device).unsqueeze(1)
    return (index.clamp(0, columns - 1) << row_bits(rows) | row).to(torch.int32)


def _pick(x, places):
    low = row_bits(x.shape[0])
    return x[places & (1 << low) - 1, places >> low]


torch.library.impl("torchsim::pack_places", "CompositeExplicitAutograd", lib=_lib)(_pack)
torch.library.impl("torchsim::pick_places", "CompositeExplicitAutograd", lib=_lib)(_pick)
torch.library.register_fake("torchsim::pack_places", lib=_lib)(
    lambda index, rows, columns: index.new_empty(index.shape, dtype=torch.int32))
torch.library.register_fake("torchsim::pick_places", lib=_lib)(lambda x, places: x.new_empty(places.shape))
