"""Every n-th element of the rows of a tensor, which a dot with a matrix of ones and zeros computes: any bits come out as
they went in."""
import torch
from torch._inductor.async_compile import AsyncCompile
from torch._subclasses import FakeTensorMode

from pytorchsim.frontend.postgrad.assign_layouts import SLOT, _pick_by_dots

aten = torch.ops.aten
BITS = {torch.float32: torch.int32, torch.bfloat16: torch.int16}


def _bits(shape, dtype):
    """Random bits, with the infinities, a NaN, both zeros and the denormals next to them among the first."""
    info, seed = torch.iinfo(BITS[dtype]), torch.Generator().manual_seed(0)
    bits = torch.randint(info.min, info.max, shape, dtype=BITS[dtype], generator=seed)
    some = torch.tensor([float("inf"), float("-inf"), float("nan"), 0.0, -0.0], dtype=dtype).view(BITS[dtype])
    bits.view(-1)[:12] = torch.cat([some, some, torch.tensor([1, info.min + 1], dtype=BITS[dtype])])
    return bits.view(dtype)


def test_bits(shape, step, is_dot, dtype, device="npu:0"):
    made, upstream = [], AsyncCompile.triton
    AsyncCompile.triton = lambda self, name, *rest, **kwargs: (made.append(name), upstream(self, name, *rest, **kwargs))[1]
    x = _bits(shape, dtype)
    torch._dynamo.reset()
    try:
        for start in (0, step - 1):
            pick = lambda x: x[:, start::step].view(BITS[dtype]) ^ 1
            assert torch.equal(torch.compile(pick, dynamic=False)(x.to(device)).cpu(), pick(x))
    finally:
        AsyncCompile.triton = upstream
    assert any(name.startswith("triton_tem_") for name in made) == is_dot and made, made


def test_computed_operand(device="npu:0"):
    """The dot computes its operand, and what reads two of them is one kernel with one."""
    def f(x, p, q):
        a, b = x.float()[:, ::2], x.float()[:, 1::2]
        return a * p - b * q, a * q + b * p
    args = torch.randn(40, 128).bfloat16(), torch.randn(64), torch.randn(64)
    for got, want in zip(torch.compile(f, dynamic=False)(*(x.to(device) for x in args)), f(*args)):
        assert torch.allclose(got.cpu(), want, rtol=1e-5, atol=1e-6)


def test_negative_start(device="npu:0"):
    """A slice whose start counts from the end, of a part of a split and of a slice."""
    def f(x):
        y = x * 2
        return y.split([10, 10], -1)[1][..., -4::2] + 1, y[:, 4:14][:, -7::3] + 1
    x = torch.randn(40, 20)
    torch._dynamo.reset()
    for got, want in zip(torch.compile(f, dynamic=False)(x.to(device)), f(x)):
        assert torch.equal(got.cpu(), want), (got.cpu() - want).abs().max()


def test_rows_over_the_lanes(slot, is_dot, device="npu:0"):
    """Where the rows lie over the lanes the slice stays."""
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    part = graph.call_function(aten.slice.Tensor, (x, 1, 0, 128, 2))
    with FakeTensorMode():
        x.meta["val"] = torch.empty(40, 128, device=device)
        part.meta.update({"val": x.meta["val"][:, ::2], SLOT: slot})
    graph.output(graph.call_function(aten.neg.default, (part,)))
    assert _pick_by_dots(graph) == is_dot


if __name__ == "__main__":
    device = torch.device("npu:0")
    for dtype in (torch.float32, torch.bfloat16):
        for shape, step, is_dot in [
                ((1, 128), 2, False), ((5, 128), 2, False), ((8, 128), 2, True), ((40, 128), 2, True),
                ((8, 256), 4, True), ((40, 100), 2, True), ((16, 512), 2, True), ((8, 1024), 2, True),
                ((8, 2048), 2, False)]:
            test_bits(shape, step, is_dot, dtype, device)
    test_computed_operand(device)
    test_negative_start(device)
    for slot, is_dot in [(((40, 0, 1), (64, 1, 1)), True), (((64, 1, 1), (40, 0, 1)), False)]:
        test_rows_over_the_lanes(slot, is_dot, device)
