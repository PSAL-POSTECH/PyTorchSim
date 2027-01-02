"""A convolution of one image computed on 8 runs of its columns side by side in a lane, as XLA folds it (_fold_columns):
what it computes, in which programs, and which convolutions are left as they are."""
import os
import sys
import torch
import torch.nn.functional as F
from torch._inductor.utils import run_and_get_code
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result


def _folds(device, name, program, *shapes):
    """Whether `program`, its result on inputs of `shapes` being the CPU's, is a convolution of strips."""
    torch._dynamo.reset()
    torch.manual_seed(0)
    args = [torch.randn(shape, dtype=torch.bfloat16) for shape in shapes]
    with torch.no_grad():
        got, (code, *_) = run_and_get_code(torch.compile(program, dynamic=False), *(a.to(device) for a in args))
        want = program(*(a.float() for a in args))
        check_result(name, got.float(), want, rtol=2e-2, atol=2e-2 * float(want.abs().max()))
    return "torchsim.strips_conv2d" in code


def test_strips(device):
    """Kernels of one and three columns, by one and by two, in images whose columns are whole strips and not."""
    for kernel, stride, padding, channels, out, size in (
            (3, 1, 1, 64, 64, (32, 32)), (1, 1, 0, 64, 64, (32, 32)), (3, 2, 1, 64, 64, (64, 64)),
            (3, 1, 1, 12, 12, (115, 115)), (3, 2, 1, 12, 16, (115, 115))):
        assert _folds(device, f"k{kernel} s{stride} {channels} to {out} {size}",
                      lambda x, w, b: F.conv2d(x, w, b, stride, padding),
                      (1, channels, *size), (out, channels, kernel, kernel), (out,))


def test_group_norm_behind(device):
    """What follows is computed on the strips too: the columns past the image are zeros there. Channels that are less
    than the lanes, and more, where a tile of them runs past the image's last one."""
    for channels, size in (64, (32, 32)), (320, (16, 128)), (1280, (8, 32)):
        assert _folds(device, f"group norm of {channels}", lambda x, w, b: F.group_norm(F.conv2d(x, w, b), 8).relu(),
                      (1, channels, *size), (channels, channels, 1, 1), (channels,))


def test_sum_of_some_channels(device):
    """An image's sum over some of the dimensions its channels are cut into, which folds those too."""
    assert _folds(device, "sum over a part of the channels",
                  lambda x, w: F.conv2d(x, w, None, 1, 1).view(1, 8, 8, 32, 32).sum([2, 3, 4]),
                  (1, 64, 32, 32), (64, 64, 3, 3))


def test_left_whole(device):
    """Images of fewer than 16 columns with their padding, as XLA has it, and what the template reads no tile of:
    several images, and channels that lie in the rows of a lane."""
    for images, channels, size in (1, 64, (12, 12)), (3, 64, (32, 32)), (1, 3, (32, 32)):
        assert not _folds(device, f"{images} images of {channels}", lambda x, w: F.conv2d(x, w, None, 1, 1),
                          (images, channels, *size), (64, channels, 3, 3))


if __name__ == "__main__":
    device = torch.device("npu:0")
    test_strips(device)
    test_group_norm_behind(device)
    test_sum_of_some_channels(device)
    test_left_whole(device)
