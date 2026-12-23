"""Graph-level memory (pytorchsim/frontend/inductor/graph_memory.py): the plan `assign` makes of a schedule, and a
compiled mm -> mm chain whose first kernel leaves its output on chip for the second, stated as on_chip in both
specs, with no operand prefetched and the values unchanged. Breaks when the plan or its statement drifts."""
import json
import os
import sys
from unittest import mock

sys.path.insert(0, os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"))

import torch  # noqa: E402
from torch._inductor import config as inductor_config  # noqa: E402
from torch._inductor.virtualized import V  # noqa: E402

from pytorchsim.frontend.inductor import backend_options, graph_memory, kernel  # noqa: E402

K = graph_memory.Kernel


def test_a_chain_keeps_each_output_for_the_next_kernel():
    ks = [K("a", ("b0",), ("x",)), K("b", ("b1",), ("b0", "w")), K("c", ("b2",), ("b1",))]
    plan = graph_memory.assign(ks, {"b0": 10, "b1": 10, "b2": 10}, 100, {"b2"})
    assert plan.reads == {1: {"b0"}, 2: {"b1"}} and plan.writes == {0: {"b0"}, 1: {"b1"}}, plan


def test_a_graph_output_or_an_extern_reader_still_gets_its_dram_write():
    ks = [K("a", ("t", "u"), ("x",)), K("ext", ("v",), ("t",), on_chip=False), K("c", ("o",), ("t", "u", "v"))]
    plan = graph_memory.assign(ks, {"t": 10, "u": 10, "v": 10, "o": 10}, 100, {"u", "o"})
    assert plan.reads == {2: {"t", "u"}} and not plan.writes, plan


def test_an_interval_that_does_not_fit_is_cut_to_the_readers_that_do():
    ks = [K("a", ("t",), ("x",)), K("b", ("m",), ("t",)), K("c", ("n",), ("m",)), K("d", ("o",), ("t", "n"))]
    plan = graph_memory.assign(ks, {"t": 25, "m": 70, "n": 10, "o": 10}, 100, {"o"})
    assert plan.intervals["t"] == (0, 1) and plan.intervals["m"] == (1, 2), plan.intervals
    assert "t" not in plan.writes.get(0, ()) and plan.reads[1] == {"t"}, plan


def test_a_compiled_chain_states_on_chip():
    specs = []
    real = backend_options.backend_options

    def record(*args, **kwargs):
        options = real(*args, **kwargs)
        if V.graph.scheduler is not None:
            specs.append(json.loads(options["pytorchsim_spec"]))
        return options

    g = torch.Generator().manual_seed(0)
    x, w1, w2 = (torch.randn(128, 128, generator=g, dtype=torch.bfloat16) for _ in range(3))
    fn = lambda x, w1, w2: torch.relu(x @ w1) @ w2  # noqa: E731
    torch._dynamo.reset()
    with mock.patch.object(kernel, "backend_options", record), \
            mock.patch.object(backend_options, "backend_options", record), \
            inductor_config.patch(force_disable_caches=True):
        got = torch.compile(fn, dynamic=False)(*[t.to("npu:0") for t in (x, w1, w2)])
    want = (torch.relu(x.float() @ w1.float()).bfloat16().float() @ w2.float()).bfloat16()
    torch.testing.assert_close(got.cpu(), want, rtol=5e-2, atol=5e-2)
    kept = [{s["args"][i]["role"] for i in s.get("on_chip", ())} for s in specs]
    assert all("graph_prefetch" not in s for s in specs), specs
    assert {"out"} in kept and {"in"} in kept and kept[-1] == {"in"}, kept


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
