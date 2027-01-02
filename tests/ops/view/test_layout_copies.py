"""What is written between two kernels because a reader wants another order: a reshape before a permute is a kernel of
its own, but one that a copy of the permute does as well, and a copy to another layout that only fp32 ops broadcast
writes fp32, once for all of them."""
import os
import sys
import torch
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))

aten = torch.ops.aten
