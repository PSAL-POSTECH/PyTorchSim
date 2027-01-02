"""A graph's complex input held as its real plane, then its imaginary one: values against the CPU's, the inputs that
stay complex, the copy kept between calls, and eager complex tensors."""
import contextlib
import os
import sys

import torch
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result

from pytorchsim.frontend.inductor import complex_input


def product(z, w):
    return torch.view_as_real(z * w)


def complex_of(*shape, seed=0):
    return torch.view_as_complex(torch.randn(*shape, 2, generator=torch.Generator().manual_seed(seed)))


@contextlib.contextmanager
def recorded():
    """The planes the compiled functions are given."""
    made, upstream = [], complex_input.planes

    def planes(x, order):
        made.append(upstream(x, order))
        return made[-1]

    complex_input.planes = planes
    try:
        yield made
    finally:
        complex_input.planes = upstream


def compiled(fn, **kwargs):
    """fn compiled anew: past its limit of recompilations Dynamo would run a function eagerly."""
    torch._dynamo.reset()
    return torch.compile(fn, **{"dynamic": False, **kwargs})


def test_views(device):
    """Each view of an input, the second factor contiguous."""
    z = complex_of(64, 128)
    cases = {
        "whole": lambda t: t,
        "offset": lambda t: t[3:35, 5:69],
        "strided": lambda t: t[1::2, 3:99:3],
        "transposed": lambda t: t.t(),
        "expanded": lambda t: t[:1].expand(32, -1),
        "expanded last": lambda t: t[:, 7:8].expand(-1, 32),
    }
    for name, view in cases.items():
        x = view(z)
        w = complex_of(*x.shape, seed=1)
        with recorded() as made:
            got = compiled(product)(view(z.to(device)), w.to(device))
        assert len(made) == 2, (name, len(made))
        check_result(f"ComplexPlanes {name}", got, product(x, w))


def test_strides(device):
    """The planes of 64 values start 128 elements apart, those of 1024 x 64 follow each other, a transposed input keeps
    its order."""
    for name, view, want in (("64", lambda: complex_of(64).to(device), (128, 1)),
                             ("1024x64", lambda: complex_of(1024, 64).to(device), (65536, 64, 1)),
                             ("transposed", lambda: complex_of(64, 1024).to(device).t(), (65536, 1, 1024))):
        x = view()
        with recorded() as made:
            compiled(product)(x, x)
        assert made and all(p.stride() == want and p.shape == (2, *x.shape) for p in made), (
            name, [(p.shape, p.stride()) for p in made])


def test_conjugated(device):
    """A conjugated input reaches the graph with a clone, which has no rule for complex values: right or refused."""
    z, w = complex_of(32, 64), complex_of(32, 64, seed=1)
    try:
        got = compiled(product)(z.to(device).conj(), w.to(device))
    except Exception as error:
        assert "no npu lowering" in str(error), error
        print("ComplexPlanes conjugated refused: no npu lowering")
        return
    check_result("ComplexPlanes conjugated", got, product(z.conj(), w))


def test_returned(device):
    """A returned input is the caller's own tensor, which the graph only reads."""
    z, w = complex_of(32, 64), complex_of(32, 64, seed=1)
    x = z.to(device)
    for name, fn in (("pairs", lambda z, w: (z, torch.view_as_real(z) + 1)),
                     ("product", lambda z, w: (z, product(z, w)))):
        got = compiled(fn)(x, w.to(device))
        assert got[0] is x, name
        check_result(f"ComplexPlanes returned {name}", got[1], fn(z, w)[1])


def test_view_as_real(device):
    def pairs(z):
        return torch.view_as_real(z), torch.view_as_real(z) * 2, torch.view_as_real(z.unsqueeze(0)) * 3

    z = complex_of(32, 64)
    got = compiled(pairs)(z.to(device))
    for i, (out, want) in enumerate(zip(got, pairs(z))):
        check_result(f"ComplexPlanes view_as_real {i}", out, want)


def test_kept_copy(device):
    """The copy of one tensor is kept while its values are, and made again after a write; each view has its own."""
    fn = compiled(product)
    z, w = complex_of(64, 64), complex_of(32, 64, seed=1)
    table, factor = z.to(device), w.to(device)
    first = table[:32]
    with recorded() as made:
        for i in range(2):
            check_result(f"ComplexPlanes kept {i}", fn(first, factor), product(z[:32], w))
        assert made[0] is made[2] and made[1] is made[3]
        table.mul_(2)
        z = z * 2
        check_result("ComplexPlanes written", fn(first, factor), product(z[:32], w))
        assert made[4] is not made[0] and made[5] is made[1]
        check_result("ComplexPlanes other view", fn(table[32:], factor), product(z[32:], w))
        first.transpose_(0, 1)
        check_result("ComplexPlanes turned in place", compiled(product)(first, factor.t()),
                     product(z[:32].t(), w.t()))


def test_stays_complex(device):
    """An input the graph writes or gives an op without a rule is not copied; the graph runs right or is refused."""
    def write(z, w):
        z.mul_(w)
        return torch.view_as_real(z) * 2

    def write_pairs(z, w):
        torch.view_as_real(z).add_(1)
        return product(z, w)

    def magnitude(z, w):
        return (z * w).abs()

    for fn in (write, write_pairs, magnitude):
        z, w = complex_of(32, 64), complex_of(32, 64, seed=1)
        x, factor = z.to(device), w.to(device)
        with recorded() as made:
            try:
                got = compiled(fn)(x, factor)
            except Exception as error:
                assert "no npu lowering" in str(error), (fn.__name__, error)
                print(f"ComplexPlanes {fn.__name__} refused: no npu lowering")
                got = None
        assert not made, fn.__name__
        if got is None:
            continue
        want = fn(z, w)
        check_result(f"ComplexPlanes {fn.__name__}", got, want)
        check_result(f"ComplexPlanes {fn.__name__} input", torch.view_as_real(x.cpu()), torch.view_as_real(z))


def test_eager(device):
    """An eager complex tensor stays complex in place."""
    z = complex_of(16, 32)
    x = z.to(device)
    assert x.dtype == torch.complex64 and x.stride() == (32, 1)
    for name, view in (("whole", lambda t: t), ("slice", lambda t: t[2:9, 1::3]), ("transposed", lambda t: t.t())):
        check_result(f"ComplexEager {name}", torch.view_as_real(view(x).cpu()), torch.view_as_real(view(z)))
        copy = torch.empty_like(view(x))
        copy.copy_(view(x))
        check_result(f"ComplexEager {name} npu to npu", torch.view_as_real(copy.cpu()), torch.view_as_real(view(z)))
    assert x[3, 4].item() == z[3, 4].item()
    check_result("ComplexEager fallback sub", torch.view_as_real((x - x[:1]).cpu()), torch.view_as_real(z - z[:1]))


if __name__ == "__main__":
    device = torch.device("npu:0")
    test_views(device)
    test_conjugated(device)
    test_returned(device)
    test_strides(device)
    test_view_as_real(device)
    test_kept_copy(device)
    test_stays_complex(device)
    test_eager(device)
