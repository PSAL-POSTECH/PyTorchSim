"""Complex values in the ops of a rotary embedding: an input, read as its real pair in place, whole and as a strided
view at an offset, and a table made in the graph."""
import os
import sys

import torch
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result


def rotate(x, freqs):
    pairs = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(pairs * freqs[:, :, None, :]).flatten(3)


def test_rotary(device):
    g = torch.Generator().manual_seed(0)
    x, table = torch.randn(1, 16, 4, 64, generator=g), torch.randn(2, 40, 64, 2, generator=g)
    table = torch.view_as_complex(table)
    for name, view in (("whole", lambda t: t[:1, :16, :32].contiguous()), ("strided", lambda t: t[1:, 3:35:2, 1::2])):
        got = torch.compile(dynamic=False)(rotate)(x.to(device), view(table.to(device)))
        check_result(f"ComplexInput {name}", got, rotate(x, view(table)))


def test_laid_out(device):
    """The table copied into other strides and expanded in the graph, as a transposed one is."""
    def rotate_laid_out(x, freqs):
        laid = torch.empty_strided(freqs.shape, (1024, 1, 16), dtype=freqs.dtype, device=freqs.device)
        return rotate(x, laid.copy_(freqs).expand(x.shape[0], -1, -1))

    g = torch.Generator().manual_seed(0)
    x, table = torch.randn(3, 16, 4, 64, generator=g), torch.randn(1, 16, 32, 2, generator=g)
    table = torch.view_as_complex(table)
    got = torch.compile(dynamic=False)(rotate_laid_out)(x.to(device), table.to(device))
    check_result("ComplexInput laid out", got, rotate_laid_out(x, table))


def test_polar(device):
    """A table the graph makes itself, scaled by a real number and by a real tensor."""
    def rotate_polar(x, angles, scale):
        return rotate(x, torch.polar(torch.ones_like(angles), angles) * 0.5 * scale)

    g = torch.Generator().manual_seed(0)
    inputs = [torch.randn(*size, generator=g) for size in ((1, 16, 4, 64), (1, 16, 32), (1, 16, 1))]
    got = torch.compile(dynamic=False)(rotate_polar)(*(t.to(device) for t in inputs))
    check_result("Complex polar", got, rotate_polar(*inputs))


def test_eager_view_as_real(device):
    """view_as_real of an npu tensor is a view of its memory."""
    z = torch.view_as_complex(torch.randn(6, 8, 2)).to(device)[1:, ::2]
    pair = torch.view_as_real(z)
    assert pair.untyped_storage().data_ptr() == z.untyped_storage().data_ptr()
    assert (pair.shape, pair.stride(), pair.storage_offset()) == ((5, 4, 2), (16, 4, 1), 16)


if __name__ == "__main__":
    device = torch.device("npu:0")
    test_eager_view_as_real(device)
    test_rotary(device)
    test_laid_out(device)
    test_polar(device)
