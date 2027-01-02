"""64-bit integers are held as two buffers of 32 bits: an input's are written by a kernel each, and both halves of
what a loop computes, a sort moves or an index_put writes by one. Checks the values, past 32 bits too, and the count
of kernels. What computes on such integers does so on their halves (split_int64)."""
import os
import sys
import torch
from torch._inductor.async_compile import AsyncCompile
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result


def _check(device, name, fn, args, kernels):
    made, upstream = [], AsyncCompile.triton
    AsyncCompile.triton = lambda self, kernel_name, *rest, **kwargs: (
        made.append(kernel_name), upstream(self, kernel_name, *rest, **kwargs))[1]
    try:
        out = torch.compile(dynamic=False)(fn)(*(a.to(device=device) for a in args))
    finally:
        AsyncCompile.triton = upstream
    made = {n for n in made if not n.startswith("_prefetch")}
    print(name, len(made), "kernels")
    assert kernels in (None, len(made)), (name, made)
    assert out.dtype.is_floating_point or torch.equal(out.cpu(), fn(*args)), (name, out.cpu(), fn(*args))
    check_result(name, out, fn(*args))


def test_wide_inputs(device):
    wide = torch.tensor([0, 1, -1, 2**31 - 1, 2**31, -2**31, -2**31 - 1, 2**32, 2**40 + 7, -2**45 - 3, 2**62, -2**63])
    _check(device, "int64 input", lambda x: (x >> 1) + 5, (wide.repeat(16),), 3)
    _check(device, "one int64 element", lambda x, y: y + (x >> 33), (torch.tensor(2**40), torch.randn(256)), 3)


def _numbers():
    """512 numbers over the whole range of 64 bits, its ends and those next to 2**31 and 2**32 among them."""
    near = [sign * (2**bits + step) for bits in (0, 31, 32, 62) for step in (-1, 0, 1) for sign in (1, -1)]
    ends = torch.tensor([*near, 2**63 - 1, -2**63])
    torch.manual_seed(0)
    return torch.cat([ends, torch.randint(-2**63, 2**63 - 1, (512 - len(ends),))])


def test_computed(device):
    x, at = _numbers(), torch.randperm(512)
    _check(device, "gathered remainder", lambda x, at: torch.fmod(x, 96)[at] + 1, (x, at), 11)
    _check(device, "product gathered through a view",
           lambda x, at: torch.gather((x * 3).view(8, 64), 1, at.view(8, 64) % 64) >> 1, (x, at), 17)


def test_sorted(device):
    _check(device, "sorted numbers and their places", lambda x: torch.stack(torch.sort(x * 3, stable=True)),
           (_numbers(),), 7)


def test_written(device):
    def write(x, at):
        out = torch.empty_like(x)
        out[at] = x * 3
        return out.view(8, 64).t().contiguous() >> 1
    _check(device, "index_put read through a view", write, (_numbers(), torch.randperm(512)), 10)


def test_position(device):
    cache, row = torch.randn(1, 64, 256), torch.randn(1, 1, 256)
    _check(device, "row written at an int64 position", lambda c, p, r: c.index_copy(1, p.view(1), r),
           (cache, torch.tensor(63), row), 6)


def test_divided(device):
    """Quotients and remainders by an int of any size and sign, a power of two or not."""
    for by in (8, 96, -7, 2**33 + 1):
        for name, op in (("//", lambda x: x // by), ("%", lambda x: x % by), ("fmod", lambda x: torch.fmod(x, by)),
                         ("trunc", lambda x: torch.div(x, by, rounding_mode="trunc"))):
            _check(device, f"{name} {by}", op, (_numbers(),), None)


def test_compared(device):
    def compare(x, y):
        truths = torch.stack((x < y, x <= y, x == y, x != y, x > y, x >= y, x < 5, x == -1))
        return truths.long() + torch.where(x < y, x, -y)
    x = _numbers()
    _check(device, "compared and selected", compare, (x, torch.where(torch.arange(512) % 3 == 0, x, x.flip(0))), None)


def test_narrowed(device):
    _check(device, "low 32 bits", lambda x: (x + 1).to(torch.int32), (_numbers(),), None)

    def write(places, rows):
        out = torch.zeros(64, 128)
        return out.to(rows.device).index_put((places + 3,), rows)
    _check(device, "rows written at computed places", write, (torch.randperm(61)[:32], torch.randn(32, 128)), None)


if __name__ == "__main__":
    device = torch.device("npu:0")
    test_wide_inputs(device)
    test_computed(device)
    test_sorted(device)
    test_written(device)
    test_position(device)
    test_divided(device)
    test_compared(device)
    test_narrowed(device)
