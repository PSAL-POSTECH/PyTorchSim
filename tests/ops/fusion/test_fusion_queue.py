"""Which kernel computes what lies between matmuls, as XLA's fusion queue decides (matmul_fusion.py): where v6e's compiler
(libtpu 0.0.54) puts it, and the cycles its log gives."""
import os
import sys

import torch
from torch._dynamo.utils import counters
from torch._inductor.decomposition import select_decomp_table
from torch.fx.experimental.proxy_tensor import make_fx

sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result  # noqa: E402

from pytorchsim.frontend.inductor import fusion_order, matmul_fusion  # noqa: E402
from pytorchsim.frontend.inductor.matmul_fusion import Operand, Product, Read, lanes_last  # noqa: E402


def test_windows_of_a_fused_matmul(device):
    """The cycles of a matmul with a product behind it, in the windows it has without."""
    logged = {(160, 4096): 37236.1, (256, 4096): 38809.8, (320, 4096): 39960.7, (512, 4096): 58584.2,
              (256, 7168): 69895.4, (512, 7168): 73286.8}
    for (m, h), cycles in logged.items():
        columns = lanes_last(m, h), lanes_last(2048, h), lanes_last(m, 2048)
        kernel = lambda *behind: Product(m, h, 2048, columns, Operand((Read("x"),)), Operand((Read("w"),)),
                                         Operand(*(behind or ((), ())), bool(behind)), 2, bool(behind))
        found = kernel((Read("made"),), (("mul", 1),)).cycles(kernel())
        assert abs(found - cycles) < 0.1, f"[{m}, {h}]: {found} cycles, not {cycles}"


def test_kernel_of_a_product_of_two_matmuls(device):
    """silu(x @ g) * (x @ u) goes to the kernel of the second matmul for short x, to that of the reader for longer."""
    takes = lambda m, h: matmul_fusion.takes_product(m, h, 2048, False, (("sigmoid", 1), ("mul", 1)), (("mul", 1),))
    for h in (4096, 7168):
        found = [takes(m, h) for m in (160, 256, 320, 384, 512)]
        assert found == ["second"] * 2 + ["reader"] * 3, f"{h}: {found}"


def test_sum_or_rounding_first(device):
    """A matmul joins its sum with a reduction's result before that is rounded for up to 256 rows."""
    for n in (4096, 7168):
        found = [matmul_fusion.joins_a_sum_first(m, 2048, n) for m in (128, 256, 320, 384, 512)]
        assert found == [True, True, False, False, False], f"{n}: {found}"


def test_matmul_or_reduction_first(device):
    """A matmul goes into the reduction behind it after what the f32 loop between them reads for more than 256 rows."""
    found = [matmul_fusion.joins_a_sum_first(rows, 4096, 512, 1) for rows in (256, 512, 1024, 2048, 4096)]
    assert found == [True, False, False, False, False], found
    found = [matmul_fusion.joins_a_sum_first(rows * 64, 128, rows // 4, 1) for rows in (256, 1024, 2048, 4096)]
    assert found == [True, False, False, False], found


def test_product_of_clamped_matmuls(device):
    """The clamps of the two matmuls' results do not change where their product is computed."""
    def layer(x, gate, up, down):
        return (torch.nn.functional.silu((x @ gate).clamp(max=10.0)) * (x @ up).clamp(-10.0, 10.0)) @ down
    torch.manual_seed(0)
    for rows, copied in ((256, 0), (1024, 1)):
        inputs = [torch.randn(n, dtype=torch.bfloat16) * 0.1 for n in ((rows, 2048), (2048, 512), (2048, 512), (512, 2048))]
        counters["inductor"].pop("npu_dot_operands", None)
        res = torch.compile(dynamic=False)(layer)(*(x.to(device=device) for x in inputs))
        found = counters["inductor"]["npu_dot_operands"]
        assert found == copied, f"{rows} rows: {found} operands are computed in the matmul that reads them, not {copied}"
        check_result("Product of Clamped Matmuls", res, layer(*(x.float() for x in inputs)), rtol=5e-2, atol=5e-2)


def _steps_computed_again(shape):
    """The longest chain of plain steps on a tensor of `shape` that the queue computes in each of its two readers."""
    def is_computed_again(steps):
        def chain(x, a, b):
            for i in range(steps):
                x = x.abs() if i % 2 else x - (0.3 + i / 64)
            return x * a + 1, x.to(torch.int32) * b + 5
        x = torch.empty(shape)
        graph = make_fx(chain, select_decomp_table(), tracing_mode="fake")(x, x.clone(), x.to(torch.int32)).graph
        shared = next(n for n in graph.nodes if len(n.users) == 2)
        return not fusion_order.stays(graph)[0][shared]
    return max(steps for steps in range(2, 130) if is_computed_again(steps))


def test_chunks_of_a_vector(device):
    """A vector fills the rows of a chunk as well as its lanes: within one step of what v6e computes again."""
    logged = {(512,): 52, (1024,): 105, (1025,): 105, (2049,): 105, (4096,): 105, (24576,): 105, (8, 128): 105,
              (1024, 512): 105, (1, 4096): 13, (4096, 1): 13}
    found = {shape: _steps_computed_again(shape) for shape in logged}
    assert all(abs(found[shape] - steps) <= 1 for shape, steps in logged.items()), found


if __name__ == "__main__":
    device = torch.device("npu:0")
    test_windows_of_a_fused_matmul(device)
    test_kernel_of_a_product_of_two_matmuls(device)
    test_sum_or_rounding_first(device)
    test_matmul_or_reduction_first(device)
    test_product_of_clamped_matmuls(device)
    test_chunks_of_a_vector(device)
