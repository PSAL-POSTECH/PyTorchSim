"""Two launches of one kernel in a session (an mm on two weights) get a directory each, whose launch.json names the
call's tensors by their IR buffers; an input copied ahead is a launch of few, large tiles. Breaks when launches share a
directory, when names are read off strings or the caller's frame, or when a copy's tile is what divides its rows."""
import json
import os
import sys
from unittest import mock

os.environ["TORCHSIM_TIMING_MODE"] = "1"
sys.path.insert(0, os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"))

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402
from torch.library import triton_op, wrap_triton  # noqa: E402


@triton.jit
def _add_one_kernel(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=offs < n, other=0.0) + 1.0, mask=offs < n)


@triton_op("torchsim_launch_record::add_one", mutates_args=())
def _add_one(x: torch.Tensor) -> torch.Tensor:
    o = torch.empty_like(x)
    wrap_triton(_add_one_kernel)[(x.numel() // 128, 1, 1)](x, o, x.numel(), 128)
    return o


def _launch_dirs(trace_path):
    """The launch directory of each launch in a session's trace, in order."""
    out = []
    with open(trace_path) as f:
        for line in f:
            if line.startswith("LAUNCH_KERNEL"):
                d = os.path.dirname(line.split(",")[4])
                while d != "/" and not os.path.basename(d).startswith("launch-"):
                    d = os.path.dirname(d)
                if d not in out:
                    out.append(d)
    return out


def test_each_launch_keeps_its_own_record():
    """The product's two launches, beside those that prefetch an input into the scratchpad."""
    device = torch.device("npu:0")
    g = torch.Generator().manual_seed(0)
    x, w1, w2 = (torch.randn(*s, generator=g, dtype=torch.bfloat16).to(device) for s in ((64, 256), (256, 128), (256, 128)))
    f = torch.compile(lambda x, w: x @ w, dynamic=False)
    with torch.no_grad(), torch.npu.TOGSimulator() as sim:
        out1, out2 = f(x, w1), f(x, w2)
    torch.testing.assert_close(out1.cpu().float(), x.cpu().float() @ w1.cpu().float(), rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(out2.cpu().float(), x.cpu().float() @ w2.cpu().float(), rtol=5e-2, atol=5e-2)
    launched = _records(sim.trace_path)
    records = [r for r in launched if r["kernel"] == launched[-1]["kernel"]]
    assert len(records) == 2, f"one kernel launched twice left {[r['kernel'] for r in launched]}"
    ptrs = [{a.get("data_ptr") for a in r["args"]} for r in records]
    assert w1.data_ptr() in ptrs[0] and w2.data_ptr() not in ptrs[0], records[0]
    assert w2.data_ptr() in ptrs[1] and w1.data_ptr() not in ptrs[1], records[1]
    assert all(a["name"] for r in records for a in r["args"] if "data_ptr" in a), records


def test_an_input_is_copied_ahead_in_the_largest_blocks_of_rows():
    """The second product's weight has 1000 rows, more than a tile holds: two tiles of 512, not 125 of 8."""
    from torch._inductor.codegen.wrapper import PythonWrapperCodegen
    copies, define = [], PythonWrapperCodegen.define_user_defined_triton_kernel

    def record(wrapper, kernel, configs, kwargs, *rest):
        copies.append((kwargs["ROWS"], kwargs["ROW_BLOCK"]))
        return define(wrapper, kernel, configs, kwargs, *rest)

    g = torch.Generator().manual_seed(0)
    inputs = [torch.randint(-1, 2, s, generator=g).bfloat16() for s in ((64, 2048), (2048, 2048), (1000, 2048))]
    fn = lambda x, w1, w2: torch.relu(x @ w1).clamp(max=1) @ w2.T
    torch._dynamo.reset()
    with mock.patch.object(PythonWrapperCodegen, "define_user_defined_triton_kernel", record), \
            torch.no_grad(), torch.npu.TOGSimulator():
        out = torch.compile(fn, dynamic=False)(*(t.to("npu:0") for t in inputs))
    torch.testing.assert_close(out.cpu(), fn(*(t.float() for t in inputs)).bfloat16(), rtol=0, atol=0)
    assert (1000, 512) in copies, copies


def _records(trace_path):
    out = []
    for d in _launch_dirs(trace_path):
        with open(os.path.join(d, "launch.json")) as fh:
            out.append(json.load(fh))
    return out


def test_an_inline_view_is_named_by_its_buffer():
    from torch._inductor.utils import run_and_get_code
    x = torch.arange(512, dtype=torch.float32).to(torch.device("npu:0"))
    torch._dynamo.reset()
    with torch.no_grad(), torch.npu.TOGSimulator() as sim:
        out, code = run_and_get_code(torch.compile(lambda x: _add_one(x[128:384]), dynamic=False), x)
    torch.testing.assert_close(out.cpu(), x.cpu()[128:384] + 1)
    assert any("(reinterpret_tensor(arg0_1" in line for c in code for line in c.splitlines()), code
    (record,) = _records(sim.trace_path)
    first = record["args"][0]
    assert first["name"] == "arg0_1" and first["data_ptr"] == x.data_ptr() + 128 * 4, record


def test_addrs_file_and_record_name_each_argument():
    """tog_tensor_addrs.txt lines are `name addr bytes align role` with the kernel's parameter as the name, and
    launch.json says which buffer each parameter is: an add of two inputs reads arg0_1 and arg1_1, writes buf0."""
    device = torch.device("npu:0")
    x, y = torch.randn(64, 256).to(device), torch.randn(64, 256).to(device)
    with torch.no_grad(), torch.npu.TOGSimulator() as sim:
        out = torch.compile(lambda a, b: a * 2 + b, dynamic=False)(x, y)
    torch.testing.assert_close(out.cpu(), x.cpu() * 2 + y.cpu())
    (d,) = _launch_dirs(sim.trace_path)
    with open(os.path.join(d, "tog_tensor_addrs.txt")) as f:
        lines = [line.split() for line in f]
    with open(os.path.join(d, "launch.json")) as f:
        args = json.load(f)["args"]
    assert [(n, r) for n, _, _, _, r in lines] == [("in_ptr0", "in"), ("in_ptr1", "in"), ("out_ptr0", "out")], lines
    assert [(a["param"], a["name"]) for a in args if "data_ptr" in a] == [
        ("in_ptr0", "arg0_1"), ("in_ptr1", "arg1_1"), ("out_ptr0", "buf0")], args


if __name__ == "__main__":
    test_addrs_file_and_record_name_each_argument()
    test_each_launch_keeps_its_own_record()
    test_an_inline_view_is_named_by_its_buffer()
    test_an_input_is_copied_ahead_in_the_largest_blocks_of_rows()
    print("PASS")
