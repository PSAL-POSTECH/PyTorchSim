"""A value that stays in memory is computed in the kernel of the last of its readers, in post-order from the results, as
by XLA's multi-output fusion on a TPU; the others read it."""

from unittest import mock

import torch

from pytorchsim.frontend.inductor import scheduling


def _shared(x):
    """A value dearer to compute than to read."""
    for _ in range(8):
        x = torch.erf(x) * 3
    return x


def _product(p, a):
    return p * a + 1


def _places(p, a):
    return (p * 7).to(torch.int32) + 5


def test_the_last_reader_takes_a_value():
    kernels, upstream = [], scheduling.NpuScheduling.create_kernel_choices

    def kept(self, kernel_features, kernel_args, kernel_kwargs):
        nodes = list(kernel_features.scheduler_nodes())
        kernels.append({(str(b.node.get_dtype()), "erf" in n._body.op_counts) for n in nodes for b in n.get_outputs()})
        return upstream(self, kernel_features, kernel_args, kernel_kwargs)

    x, a = torch.randn(1024, 512), torch.randn(1024, 512)
    for readers, last in (((_product, _places), "torch.int32"), ((_places, _product), "torch.float32")):
        def both(x, a):
            p = _shared(x)
            return tuple(read(p, a) for read in readers)

        torch._dynamo.reset()
        kernels.clear()
        with mock.patch.object(scheduling.NpuScheduling, "create_kernel_choices", kept):
            out = torch.compile(both, dynamic=False)(x.to("npu:0"), a.to("npu:0"))
        for got, want in zip(out, both(x, a)):
            torch.testing.assert_close(got.cpu(), want, rtol=1e-3, atol=1 if want.dtype == torch.int32 else 1e-3)
        made = {frozenset(k) for k in kernels}
        takes = [k for k in made if any(erf for _, erf in k)]
        assert len(made) == 2 and len(takes) == 1 and (last, False) in takes[0], made


if __name__ == "__main__":
    test_the_last_reader_takes_a_value()
