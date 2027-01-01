"""The kernels Inductor generates on an npu of 4 cores (a file in TOGSim's configs), read as source: a grid of at most
4 programs, the program id decoded first, power-of-two blocks within a lane's scratchpad, a mask where one is over its
piece; and an mm template's epilogue, a pool's and a convolution's tiles, the lanes on a copy's long axis."""
import ast
import os
import re
import sys
import tempfile

import yaml

sys.path.insert(0, os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"))

import torch
import torch._dynamo
from torch._dynamo.utils import counters
from torch._inductor import config as inductor_config
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.runtime.hints import DeviceProperties

from pytorchsim import config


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


def _loops(source):
    """The lengths of a pointwise kernel's axes, outermost first."""
    said = dict(re.findall(r"^    ([xyz])numel = (\d+)$", source, re.M))
    return [int(said[p]) for p in "zyx" if p in said]


def _constant(source, name):
    """The integer a kernel's source gives the constant `name`."""
    return int(re.search(rf"^\s*{name}\b[^=\n]*= *(\d+)", source, re.M).group(1))


def _images(n, channels, side):
    """`n` bf16 images of `channels` x `side` x `side` on npu, channels last."""
    return torch.randn(n, channels, side, side, dtype=torch.bfloat16, device="npu:0").to(
        memory_format=torch.channels_last)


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
        _check(_source(add, *[a.to(device) for a in big]), 4, {"ZBLOCK": 4, "YBLOCK": 32, "XBLOCK": 1024},
               ["zoffset = tl.program_id(0) * 4", "ymask = yindex < ynumel"])
        _matches(add, *big)
        wide = torch.randn(4, 300000), torch.randn(4, 1)
        _check(_source(add, *[a.to(device) for a in wide]), 4, {"YBLOCK": 1, "XBLOCK": 524288},
               ["yoffset = tl.program_id(0) * 1", "xmask = xindex < xnumel"])
        _matches(add, *wide)
        image = torch.randn(1, 3, 600, 200)
        last = lambda x: x.contiguous(memory_format=torch.channels_last)
        assert _loops(_source(last, image.to(device))) == [600 * 200, 3]
        _matches(last, image)
    finally:
        os.remove(four)
        if said is None:
            del os.environ["TORCHSIM_TARGET"]
        else:
            os.environ["TORCHSIM_TARGET"] = said
        DeviceProperties.create.cache_clear()


def test_an_mm_epilogue_loads_a_channel_vector_once_a_column():
    r = lambda *shape: torch.randn(*shape, dtype=torch.bfloat16, device="npu:0")
    source = _source(lambda x, w, v: (x @ w) * v, r(64, 128), r(128, 256), r(256))
    vector, = [line for line in source.splitlines() if "tl.load(in_ptr" in line]
    assert "broadcast_to" not in vector and source.count("acc.to(tl.bfloat16)") == 1, source


def test_inductor_caches_a_graph_on_npu():
    torch._dynamo.reset()
    counters.clear()
    torch.compile(lambda x: x * 2)(torch.randn(128, device="npu:0"))
    assert not counters["inductor"]["fxgraph_cache_bypass"], counters["inductor"]


def test_a_max_pool_is_one_program_of_the_rows_it_has():
    source = _source(lambda x: torch.nn.functional.max_pool2d(x, 3, 2, 1), _images(1, 64, 112))
    assert _constant(source, "BLOCK_H") == 64, source


def _convolution(channels, kernel):
    """A bf16 convolution on npu of `channels` to as many, whose graph holds its weights in the order it reads."""
    conv = torch.nn.Conv2d(channels, channels, kernel, padding=kernel // 2, bias=False)
    return conv.to(torch.bfloat16).to("npu:0").requires_grad_(False).eval()


def test_a_convolution_of_wide_channels_is_a_dot_a_tap():
    source = _source(_convolution(64, 3), _images(1, 64, 56))
    assert source.count("tl.dot(") == 9, source


def test_a_convolution_of_several_images_is_one_tile_of_all_their_pixels():
    source = _source(_convolution(64, 1), _images(8, 64, 56))
    assert _constant(source, "BLOCK_M") >= 8 * 56 * 56, source


if __name__ == "__main__":
    test_generated_kernel_axes()
    test_an_mm_epilogue_loads_a_channel_vector_once_a_column()
    test_inductor_caches_a_graph_on_npu()
    test_a_max_pool_is_one_program_of_the_rows_it_has()
    test_a_convolution_of_wide_channels_is_a_dot_a_tap()
    test_a_convolution_of_several_images_is_one_tile_of_all_their_pixels()
    print("PASS")
