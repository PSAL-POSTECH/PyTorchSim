"""torchsim.pack_places and torchsim.pick_places: a gather along the columns of rows in two steps, as XLA has it. Each
place becomes one integer, the column above the row, and a list of such integers picks the elements."""

import torch

PACK, PICK = torch.ops.torchsim.pack_places.default, torch.ops.torchsim.pick_places.default
