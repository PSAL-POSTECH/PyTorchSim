"""Loops are fused into one kernel however many they are, as in XLA, whose fusions have up to 1,778 instructions on a TPU."""

from unittest import mock

import torch

from pytorchsim.frontend.inductor import scheduling

STEPS = 300


def test_a_long_chain_is_one_kernel():
    nodes, upstream = [], scheduling.NpuScheduling.create_kernel_choices

    def kept(self, kernel_features, kernel_args, kernel_kwargs):
        nodes.append(len(list(kernel_features.scheduler_nodes())))
        return upstream(self, kernel_features, kernel_args, kernel_kwargs)

    def chain(x, y):
        for _ in range(STEPS):
            x, y = y, ((x ^ y) + (y & 255)) * (y | 1) ^ (x >> 3)
        return x, y

    torch._dynamo.reset()
    x, y = (torch.arange(1024, dtype=torch.int32) * n for n in (3, 7))
    with mock.patch.object(scheduling.NpuScheduling, "create_kernel_choices", kept):
        out = torch.compile(chain, dynamic=False)(x.to("npu:0"), y.to("npu:0"))
    assert all(torch.equal(a.cpu(), b) for a, b in zip(out, chain(x, y)))
    assert nodes and len({*nodes}) == 1 and nodes[0] > 64, nodes


if __name__ == "__main__":
    test_a_long_chain_is_one_kernel()
