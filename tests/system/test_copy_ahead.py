"""A graph's inputs copied ahead of their readers (graph_memory.copy_inputs, simulator/timing/copy_ahead.py): what the
plan copies and when, and a compiled mm -> mm chain whose second weight is copied beside the first kernel where the
Simulator takes asynchronous kernels and is left in DRAM where it does not, the values unchanged."""
import os
import sys
from unittest import mock

sys.path.insert(0, os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"))
os.environ["TORCHSIM_TIMING_MODE"] = "1"

import torch  # noqa: E402

from pytorchsim.frontend.inductor import graph_memory, templates  # noqa: E402
from pytorchsim.simulator.timing import togsim  # noqa: E402

K = graph_memory.Kernel
CHAIN = [K("a", ("b0",), ("x", "w0")), K("b", ("b1",), ("b0", "w1")), K("c", ("b2",), ("b1", "w2"))]
BYTES = {"b0": 10, "b1": 10, "b2": 10, "x": 10, "w0": 10, "w1": 10, "w2": 10}


def _plan(kernels, sizes, capacity, inputs, ahead=2):
    return graph_memory.copy_inputs(kernels, graph_memory.assign(kernels, sizes, capacity, {"b2"}), sizes, capacity,
                                    inputs, ahead)


def test_an_input_is_copied_ahead_of_its_reader_but_not_the_first_kernels():
    plan = _plan(CHAIN, BYTES, 100, {"x", "w0", "w1", "w2"})
    assert plan.copies == {0: ["w1", "w2"]} and plan.reads == {1: {"b0", "w1"}, 2: {"b1", "w2"}}, plan
    assert _plan(CHAIN, BYTES, 100, {"w1", "w2"}, 1).copies == {0: ["w1"], 1: ["w2"]}


def test_a_copy_that_does_not_fit_beside_what_is_held_stays_in_dram():
    plan = _plan(CHAIN, dict(BYTES, w1=95), 100, {"w1", "w2"})
    assert plan.copies == {0: ["w2"]} and "w1" not in plan.reads[1], plan


def test_an_input_an_extern_kernel_reads_stays_in_dram():
    kernels = [CHAIN[0], K("ext", ("b1",), ("b0", "w1"), on_chip=False), CHAIN[2]]
    assert _plan(kernels, BYTES, 100, {"w1"}).copies == {}


def test_a_compiled_chain_starts_the_copy_and_waits_for_it():
    g = torch.Generator().manual_seed(0)
    x, w1, w2 = (torch.randn(256, 256, generator=g, dtype=torch.bfloat16) for _ in range(3))
    fn = lambda x, w1, w2: torch.relu(x @ w1) @ w2  # noqa: E731
    torch._dynamo.reset()
    with torch.npu.TOGSimulator() as sim:
        got = torch.compile(fn, dynamic=False)(*[t.to("npu:0") for t in (x, w1, w2)])
    want = (torch.relu(x.float() @ w1.float()).bfloat16().float() @ w2.float()).bfloat16()
    torch.testing.assert_close(got.cpu(), want, rtol=5e-2, atol=5e-2)
    said = [line.split(",")[0] for line in sim.trace_log.splitlines() if not line.startswith("#")]
    copied = ["LAUNCH_KERNEL_ASYNC", "LAUNCH_KERNEL", "JOIN_KERNEL", "LAUNCH_KERNEL", "DEVICE_SYNC"]
    plain = ["LAUNCH_KERNEL", "LAUNCH_KERNEL", "DEVICE_SYNC"]
    want = copied if togsim.takes("LAUNCH_KERNEL_ASYNC") else plain
    assert said == want, said


def test_a_simulator_that_does_not_list_its_commands_is_sent_no_copy():
    old = mock.Mock(returncode=1, stdout="")
    with mock.patch.object(togsim, "_COMMANDS", {}), mock.patch.object(togsim.subprocess, "run", return_value=old):
        assert togsim.takes("LAUNCH_KERNEL") and not togsim.takes("LAUNCH_KERNEL_ASYNC")


def test_the_cache_key_states_whether_inputs_are_copied():
    keys = []
    for takes in (True, False):
        with mock.patch.object(togsim, "takes", return_value=takes):
            keys.append(templates.NPUChoices().uuid())
    assert keys[0] != keys[1], keys


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
