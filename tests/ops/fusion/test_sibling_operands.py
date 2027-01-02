"""The tensors that count for a kernel's siblings are those it reads from memory, as in XLA, and no value made in it."""

from unittest import mock

import torch

from pytorchsim.frontend.inductor import scheduling

STEPS = 100


def test_values_made_in_a_kernel_are_no_operands_of_it():
    operands, upstream = [], scheduling.NpuScheduling.create_kernel_choices

    def counted(self, kernel_features, kernel_args, kernel_kwargs):
        operands.append(scheduling._operands([*kernel_features.scheduler_nodes()]))
        return upstream(self, kernel_features, kernel_args, kernel_kwargs)

    def chain(x, y):
        for _ in range(STEPS):
            x, y = y, (x ^ y) + (y & 255)
        return y

    torch._dynamo.reset()
    x, y = (torch.arange(1024, dtype=torch.int32) * n for n in (3, 7))
    with mock.patch.object(scheduling.NpuScheduling, "create_kernel_choices", counted):
        out = torch.compile(chain, dynamic=False)(x.to("npu:0"), y.to("npu:0"))
    assert torch.equal(out.cpu(), chain(x, y))
    assert operands and {*operands} == {2}, operands


if __name__ == "__main__":
    test_values_made_in_a_kernel_are_no_operands_of_it()
