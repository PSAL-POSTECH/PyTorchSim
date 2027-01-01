"""The Triton kernels Inductor generates on an npu of 4 cores, read as source: a fixed grid of at most 4 programs,
the program id decoded before the first access, no // or % but in that decode, power-of-two blocks, a mask where a
block is over its piece; blocks of a large broadcast held within a lane's scratchpad, compiled and checked against
cpu. The 4-core machine file sits in TOGSim's configs, where its DRAM config resolves; Inductor's cached device
properties are dropped around the swap."""
import ast
import os
import re
import sys
import tempfile

import yaml

sys.path.insert(0, os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"))

import torch
import torch._dynamo
from torch._inductor import config as inductor_config
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.runtime.hints import DeviceProperties

from pytorchsim import config
from pytorchsim.frontend.inductor.scheduling import blocks


class Generated(Exception):
    """Raised where Inductor hands a kernel's source to Triton, to stop the compile there."""


def _source(fn, *args):
    sources = []

    def triton(self, kernel_name, source_code, *rest, **kwargs):
        sources.append(source_code)
        raise Generated(kernel_name)

    upstream = AsyncCompile.triton
    AsyncCompile.triton = triton
    torch._dynamo.reset()
    try:
        with inductor_config.patch(force_disable_caches=True):
            torch.compile(fn)(*args)
    except Exception:
        if not sources:
            raise
    finally:
        AsyncCompile.triton = upstream
    return sources[0].split('"""')[1] if "FirstFit" in sources[0] else sources[0]


def _matches(fn, *args):
    torch._dynamo.reset()
    with inductor_config.patch(force_disable_caches=True):
        got = torch.compile(fn)(*[a.to("npu:0") for a in args])
    torch.testing.assert_close(got.cpu(), fn(*args))


def _check(source, programs, blocks, masks):
    body = source[source.index("@triton.jit"):].splitlines()
    assert "'grid_type': 'FixedGrid'" in source and f"'fixed_grid': [{programs}, 1, 1]" in source, source
    assert ast.literal_eval(re.search(r"config=(\{.*?\})", source).group(1)) == blocks, source
    assert all(b & (b - 1) == 0 for b in blocks.values()), blocks
    assert not re.search(r"program_id\([12]\)", source), source
    accesses = [i for i, line in enumerate(body) if "tl.load" in line or "tl.store" in line]
    assert accesses and all("program_id" not in line for line in body[accesses[0]:]), source
    assert all("//" not in line and "%" not in line for line in body if "program_id" not in line), source
    for mask in masks:
        assert any(line.strip() == mask for line in body), (mask, source)


def test_generated_kernel_axes():
    device = torch.device("npu:0")
    with open(config.CONFIG_MACHINE_FILE) as f:
        machine = yaml.safe_load(f)
    said = os.environ.get("TORCHSIM_TARGET")
    fd, four = tempfile.mkstemp(suffix=".yml", dir=config.CONFIG_TOGSIM_CONFIG_DIR)
    os.environ["TORCHSIM_TARGET"] = four
    with os.fdopen(fd, "w") as f:
        yaml.safe_dump({**machine, "num_cores": 4}, f)
    DeviceProperties.create.cache_clear()
    try:
        r = lambda *shape: torch.randn(*shape, device=device)
        _check(_source(lambda x: x * 2 + 1, r(4, 6, 128)), 4, {"XBLOCK": 1024},
               ["xoffset = tl.program_id(0) * 768", "xmask = tl.arange(0, XBLOCK)[:] < 768"])
        _check(_source(lambda a, b: torch.relu(a + b), r(4, 6, 128), r(6, 128)), 4, {"YBLOCK": 1, "XBLOCK": 1024},
               ["yoffset = tl.program_id(0) * 1", "xmask = xindex < xnumel"])
        _check(_source(lambda a, b: torch.relu(a + b), r(2, 6, 128), r(6, 1)), 4,
               {"ZBLOCK": 1, "YBLOCK": 4, "XBLOCK": 128},
               ["zoffset = tl.program_id(0) // 2 * 1", "yoffset = (tl.program_id(0) % 2) * 3",
                "ymask = tl.arange(0, YBLOCK)[None, :, None] < 3"])
        _check(_source(lambda x: (x * 2 + 1).sum(-1), r(8, 1000)), 4, {"XBLOCK": 2},
               ["xoffset = tl.program_id(0) * 2", "r0_mask = r0_index < r0_numel"])
        add = lambda a, b: torch.relu(a + b)
        big = torch.randn(16, 300, 1000), torch.randn(300, 1)
        _check(_source(add, *[a.to(device) for a in big]), 4, {"ZBLOCK": 1, "YBLOCK": 512, "XBLOCK": 1024},
               ["zstart = tl.program_id(0) * 4", "ymask = yindex < ynumel"])
        _matches(add, *big)
        wide = torch.randn(4, 300000), torch.randn(4, 1)
        _check(_source(add, *[a.to(device) for a in wide]), 4, {"YBLOCK": 1, "XBLOCK": 524288},
               ["yoffset = tl.program_id(0) * 1", "xmask = xindex < xnumel"])
        _matches(add, *wide)
    finally:
        os.remove(four)
        if said is None:
            del os.environ["TORCHSIM_TARGET"]
        else:
            os.environ["TORCHSIM_TARGET"] = said
        DeviceProperties.create.cache_clear()


def test_the_lane_axis_leaves_the_fewest_blocks_then_the_fewest_idle_lanes():
    for lengths, want in [((8, 4096, 1024), (1, 1024, 1024)), ((8, 512, 1024), (1, 512, 1024)),
                          ((8, 256, 1024), (8, 64, 1024)), ((1, 64, 1024), (1, 64, 1024)), ((1, 1, 7), (1, 1, 8))]:
        got = blocks(dict(zip("zyx", lengths)), 1 << 16, 128)
        assert got == dict(zip("zyx", want)), (lengths, got)


if __name__ == "__main__":
    test_generated_kernel_axes()
    test_the_lane_axis_leaves_the_fewest_blocks_then_the_fewest_idle_lanes()
    print("PASS")
