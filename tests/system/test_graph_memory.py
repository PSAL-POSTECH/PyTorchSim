"""Graph-level memory placement and its statement in the compiled kernels' specs. Direct and transposed
matrix views stay in the scratchpad. A fused gather and unsupported lane layouts must use DRAM."""
import json
import os
import sys
from unittest import mock

sys.path.insert(0, os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"))

import torch  # noqa: E402
from torch._inductor import config as inductor_config  # noqa: E402
from torch._inductor.virtualized import V  # noqa: E402

from pytorchsim.backend import compiler_bridge  # noqa: E402
from pytorchsim.frontend.inductor import backend_options, graph_memory, kernel  # noqa: E402

K = graph_memory.Kernel


def test_a_chain_keeps_each_output_for_the_next_kernel():
    ks = [K("a", ("b0",), ("x",)), K("b", ("b1",), ("b0", "w")), K("c", ("b2",), ("b1",))]
    plan = graph_memory.assign(ks, {"b0": 10, "b1": 10, "b2": 10}, 100, {"b2"})
    assert plan.held == {0: {"b0"}, 1: {"b0", "b1"}, 2: {"b1"}}, plan


def test_a_graph_output_or_what_an_extern_kernel_reads_is_in_dram_for_all():
    ks = [K("a", ("t", "u"), ("x",)), K("ext", ("v",), ("t",), frozenset({"t", "v"})), K("c", ("o",), ("t", "u", "v"))]
    plan = graph_memory.assign(ks, {"t": 10, "u": 10, "v": 10, "o": 10}, 100, {"u", "o"})
    assert not plan.held and not plan.intervals, plan


def test_a_buffer_that_does_not_fit_throughout_is_in_dram_for_all():
    ks = [K("a", ("t",), ("x",)), K("b", ("m",), ("t",)), K("c", ("n",), ("m",)), K("d", ("o",), ("t", "n"))]
    plan = graph_memory.assign(ks, {"t": 25, "m": 70, "n": 10, "o": 10}, 100, {"o"})
    assert plan.intervals == {"m": (1, 2), "n": (2, 3)}, plan.intervals
    assert plan.held == {1: {"m"}, 2: {"m", "n"}, 3: {"n"}}, plan


def test_a_multirow_slot_needs_whole_lane_rounds_beyond_one_round():
    slot = compiler_bridge.compiler_contract("scratchpad").ScratchpadLayout
    for columns, fits in [(64, True), (128, True), (192, False), (256, True), (8400, False)]:
        layout = slot(rows=4, columns=columns, lanes=128)
        for axes in ([(4, columns), (columns, 1), (16, 0)], [(16, 0), (4, columns), (columns, 1)]):
            assert graph_memory.is_view(axes, 0, layout) == fits, axes


def test_a_repeated_column_group_is_not_a_lane_view():
    slot = compiler_bridge.compiler_contract("scratchpad").ScratchpadLayout(128, 1024, 128)
    assert graph_memory.is_view([(4, 256), (1, 0), (128, 1024), (256, 1)], 0, slot)
    assert not graph_memory.is_view([(4, 256), (2, 0), (128, 1024), (256, 1)], 0, slot)


def test_a_prologue_only_needs_to_be_linear_within_the_template_axis():
    assert graph_memory._linear_over([(8, 1024), (4, 128), (128, 1)], 512)
    assert graph_memory._linear_over([(8, 128), (4, 1024), (128, 1)], 128)
    assert not graph_memory._linear_over([(8, 128), (4, 1024), (128, 1)], 512)


def test_a_compiled_chain_states_the_scratchpad():
    _chain(lambda y: y)


def test_a_compiled_chain_that_turns_the_result_states_the_scratchpad():
    _chain(lambda y: y.T)


def _compile(fn, *inputs):
    """Return the functional result and the specs from the final schedule."""
    specs = []
    real = backend_options.backend_options

    def record(*args, **kwargs):
        options = real(*args, **kwargs)
        if V.graph.scheduler is not None:
            specs.append(json.loads(options["pytorchsim_spec"]))
        return options

    torch._dynamo.reset()
    with mock.patch.object(kernel, "backend_options", record), \
            mock.patch.object(backend_options, "backend_options", record), \
            inductor_config.patch(force_disable_caches=True):
        got = torch.compile(fn, dynamic=False)(*[t.to("npu:0") for t in inputs])
    return got.cpu(), specs


def _chain(view):
    """relu(x @ w1), seen through `view`, times w2: its values, and the memories its two kernels state."""
    g = torch.Generator().manual_seed(0)
    x, w1, w2 = (torch.randn(128, 128, generator=g, dtype=torch.bfloat16) for _ in range(3))
    got, specs = _compile(lambda x, w1, w2: view(torch.relu(x @ w1)) @ w2, x, w1, w2)
    want = (view(torch.relu(x.float() @ w1.float()).bfloat16().float()) @ w2.float()).bfloat16()
    torch.testing.assert_close(got, want, rtol=5e-2, atol=5e-2)
    kept = [{a["role"] for a in s["args"] if a["memory"] == "scratchpad"} for s in specs]
    assert {"out"} in kept and {"in"} in kept and kept[-1] == {"in"}, kept


def test_a_transpose_flattened_into_an_mm_prologue_uses_dram():
    def fn(x, y, w):
        return torch.bmm(x, y).transpose(0, 1).reshape(128, -1) @ w.T

    g = torch.Generator().manual_seed(0)
    # The first product of these small integers is exactly representable in bf16.
    x, y, w = (torch.randint(-1, 2, shape, generator=g).bfloat16() for shape in
               [(8, 128, 128), (8, 128, 256), (2304, 2048)])
    got, specs = _compile(fn, x, y, w)
    torch.testing.assert_close(got, fn(x.float(), y.float(), w.float()).bfloat16(), rtol=0, atol=0)
    uses = {(arg["role"], arg["memory"]) for s in specs for arg in s["args"] if arg["sizes"] == [8, 128, 256]}
    assert uses == {("out", "dram"), ("in", "dram")}, specs


def test_rows_a_tile_passes_use_dram():
    def fn(x, w1, w2):
        return torch.relu(x @ w1) @ w2

    g = torch.Generator().manual_seed(0)
    for rows, memory in [(1, "dram"), (100, "dram"), (64, "scratchpad")]:
        x, w1, w2 = (torch.randint(-1, 2, shape, generator=g).bfloat16() for shape in
                     [(rows, 128), (128, 64), (64, 128)])
        got, specs = _compile(fn, x, w1, w2)
        torch.testing.assert_close(got, fn(x.float(), w1.float(), w2.float()).bfloat16(), rtol=0, atol=0)
        uses = {(a["role"], a["memory"]) for s in specs for a in s["args"] if a["sizes"] == [rows, 64]}
        assert uses == {("out", memory), ("in", memory)}, (rows, specs)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
