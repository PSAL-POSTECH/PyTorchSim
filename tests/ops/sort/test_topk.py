"""topk between other kernels of a graph, its operand and results where the memory plan has them: fewer than a
register, whole registers and a part of the last one."""
import os
import sys

import torch
sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result


def test_topk(device):
    g = torch.Generator().manual_seed(0)
    x = torch.stack([torch.randperm(128, generator=g) for _ in range(256)]).float()
    for k in (1, 2, 5, 8, 11):
        def fn(x):
            values, indices = torch.topk(x * 2, k)
            return values + 1, indices + 1, values.sum(-1)

        made = torch.compile(dynamic=False)(fn)(x.to(device))
        for name, got, want in zip(("values", "indices", "sums"), made, fn(x)):
            check_result(f"TopK {k} {name}", got, want, rtol=0, atol=0)


def test_topk_of_one_in_the_order_of_its_rows(device):
    """The largest of each row and its place, which lie a row after another in one lane, read over the lanes."""
    def fn(x):
        values, at = torch.topk(x * 2, 1)
        return values.sigmoid(), at + 1, (values.squeeze(-1) * 2).float().cumsum(0)

    g = torch.Generator().manual_seed(0)
    for rows, columns in ((1024, 128), (90, 70), (300, 256)):
        for dtype in (torch.bfloat16, torch.float32):
            x = torch.stack([torch.randperm(columns, generator=g) for _ in range(rows)]).to(dtype) / 128
            torch._dynamo.reset()
            made = torch.compile(dynamic=False)(fn)(x.to(device))
            for name, got, want in zip(("values", "places", "sums"), made, fn(x)):
                check_result(f"Top1 of {rows}x{columns} {dtype} {name}", got, want, rtol=1e-2, atol=0)


def test_topk_read_reshaped_and_by_a_gather(device):
    """The places of rows sorted whole (128 elements) and of a prefix (256), in one dimension and by row."""
    def fn(x):
        values, at = torch.topk(x, 8)
        return at.reshape(-1).sort(stable=True).values, x.gather(1, at), values / values.sum(-1, keepdim=True)

    g = torch.Generator().manual_seed(0)
    for rows, columns in ((512, 128), (512, 256), (300, 384), (1, 128)):
        x = torch.stack([torch.randperm(columns, generator=g) for _ in range(rows)]).float()
        torch._dynamo.reset()
        made = torch.compile(dynamic=False)(fn)(x.to(device))
        for name, got, want in zip(("places", "gathered", "shares"), made, fn(x)):
            check_result(f"TopK of {rows}x{columns} {name}", got, want, rtol=1e-4, atol=0)


if __name__ == "__main__":
    test_topk(torch.device("npu:0"))
    test_topk_of_one_in_the_order_of_its_rows(torch.device("npu:0"))
    test_topk_read_reshaped_and_by_a_gather(torch.device("npu:0"))
