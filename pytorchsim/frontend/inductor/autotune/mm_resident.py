"""The resident mm, as v6e XLA runs a GEMM: one program loads whole the operand the graph prefetches, then
streams the other by output tiles, each read while the one before it is multiplied, K whole, an epilogue fused
per tile. Offered alone, for mm and addmm, to the one GEMM per graph holding graph_prefetch.py's input."""

import torch
from torch._inductor.select_algorithm import TritonTemplate

from pytorchsim import config
from pytorchsim.frontend.inductor.autotune import graph_prefetch

logger = config.setup_logger()

_LOAD = {"A": "a{n} = tl.load(A + rm{n}[:, None] * stride_am + rk[None, :] * stride_ak,\n"
              "    mask=(rm{n}[:, None] < M) & (rk[None, :] < K), other=0.0)",
         "B": "b{n} = tl.load(B + rk[:, None] * stride_bk + rn{n}[None, :] * stride_bn,\n"
              "    mask=(rk[:, None] < K) & (rn{n}[None, :] < N), other=0.0)"}
_AXIS = {"A": ("rm", "M", "BLOCK_M"), "B": ("rn", "N", "BLOCK_N")}


def _indented(text, width):
    return "".join(" " * width + line + "\n" for line in text.splitlines())


def _read(streamed, n, tile, width):
    """Lines that load the streamed operand's output tile `tile` into its buffer `n`."""
    r, _ext, blk = _AXIS[streamed]
    return _indented(f"{r}{n} = ({tile}) * {blk} + tl.arange(0, {blk}).to(INDEX_DTYPE)\n"
                     + _LOAD[streamed].format(n=n), width)


def _multiply(streamed, n, tile, width):
    """Lines that multiply the streamed operand's buffer `n`, output tile `tile`, by the held one and store it."""
    r, _ext, blk = _AXIS[streamed]
    m, k = ("rm", f"rn{n}") if streamed == "B" else (f"rm{n}", "rn")
    ab = f"a, b{n}" if streamed == "B" else f"a{n}, b"
    return _indented(f"{r}{n} = ({tile}) * {blk} + tl.arange(0, {blk}).to(INDEX_DTYPE)\n"
                     f"acc = tl.dot({ab}, allow_tf32=ALLOW_TF32, out_dtype=ACC_TYPE)\n"
                     f"out_m = {m}[:, None]\nout_n = {k}[None, :]\nmask = (out_m < M) & (out_n < N)\n"
                     '{{store_output(("out_m", "out_n"), "acc", "mask", indent_width=%d, '
                     'val_shape=("BLOCK_M", "BLOCK_N"))}}' % width, width)


def _stream(held, streamed):
    """The kernel body: `held` ("A" or "B") loaded, then the other's STREAM_TILES output tiles in two buffers, a
    tile read before the one ahead of it is multiplied; one at a time where their count is not known (0)."""
    r, _ext, blk = _AXIS[held]
    _r, ext, tile = _AXIS[streamed]
    ahead = (_read(streamed, 0, "0", 4)
             + "{% if STREAM_TILES > 2 %}\n    for t in range(0, (STREAM_TILES - 1) // 2):\n"
             + _read(streamed, 1, "2 * t + 1", 8) + _multiply(streamed, 0, "2 * t", 8)
             + _read(streamed, 0, "2 * t + 2", 8) + _multiply(streamed, 1, "2 * t + 1", 8)
             + "{% endif %}\n{% if STREAM_TILES % 2 == 0 %}\n"
             + _read(streamed, 1, "STREAM_TILES - 1", 4) + _multiply(streamed, 0, "STREAM_TILES - 2", 4)
             + _multiply(streamed, 1, "STREAM_TILES - 1", 4)
             + "{% else %}\n" + _multiply(streamed, 0, "STREAM_TILES - 1", 4) + "{% endif %}\n")
    serial = (f"    for t in range(0, tl.cdiv({ext}, {tile})):\n"
              + _read(streamed, 0, "t", 8) + _multiply(streamed, 0, "t", 8))
    return (f"    {r} = tl.arange(0, {blk}).to(INDEX_DTYPE)\n" + _indented(_LOAD[held].format(n=""), 4)
            + "{% if STREAM_TILES > 0 %}\n" + ahead + "{% else %}\n" + serial + "{% endif %}\n")


SOURCE = """{{def_kernel("A", "B")}}
    M = {{size("A", 0)}}
    N = {{size("B", 1)}}
    K = {{size("A", 1)}}
    stride_am = {{stride("A", 0)}}
    stride_ak = {{stride("A", 1)}}
    stride_bk = {{stride("B", 0)}}
    stride_bn = {{stride("B", 1)}}
    rk = tl.arange(0, BLOCK_K).to(INDEX_DTYPE)
{% if RESIDENT == 0 %}
""" + _stream("A", "B") + "{% else %}\n" + _stream("B", "A") + "{% endif %}\n"


def grid(m, n, meta, *, cdiv=None):
    """One program: it walks every output tile itself, whatever the launch."""
    return (1, 1, 1)


mm_resident_template = TritonTemplate(name="mm_resident", grid=grid, source=SOURCE)


def _copy_node():
    """The compiler's contract/copy_node."""
    from pytorchsim.backend import compiler_bridge
    return compiler_bridge.compiler_contract("copy_node")


def best_tile(held, m, n, k, in_bytes, out_bytes):
    """The compiler's copy_node.best_tile of [m, k] @ [k, n] holding operand `held` (0 A, 1 B) on this
    machine: the streamed tile, None where none fits beside it."""
    return _copy_node().best_tile(held, m, n, k, in_bytes, 4, out_bytes, *_machine())


def _machine():
    """(the compiler's target, the most elements a block takes): what copy_node's plan and tiles read."""
    from pytorchsim.backend import compiler_bridge
    from pytorchsim.frontend import tiling
    return compiler_bridge.target(), tiling.triton_max_numel()


def blocks(m, n, k, got):
    """BLOCK_M, BLOCK_N, BLOCK_K of a plan: the held operand's whole extents, the streamed one's tile, K
    whole."""
    from pytorchsim.backend import compiler_bridge
    pad = compiler_bridge.compiler_contract("copy_node").block
    lanes = int(config.CONFIG_MACHINE.vector_lanes)
    held_m = got.resident == 0
    return dict(BLOCK_M=pad(m, lanes) if held_m else got.tile, BLOCK_N=got.tile if held_m else pad(n, lanes),
                BLOCK_K=pad(k, lanes))


DOT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def templates_for(kernel_inputs, templates, op_name):
    """`templates` for one npu mm or addmm: only the resident mm where it holds the graph's prefetch
    (decline), else as offered; the decision and why are logged."""
    from torch._inductor.kernel.mm import mm_template
    if op_name not in GEMMS or kernel_inputs.device_type != "npu" or mm_template not in templates:
        return templates
    why, got = decline(kernel_inputs)
    if why is not None:
        logger.info("[mm_resident] %s: the mm template, %s", _label(kernel_inputs), why)
        return templates
    logger.info("[mm_resident] %s: %s", _label(kernel_inputs), got.why)
    return [mm_resident_template]


def decline(kernel_inputs):
    """(why the resident mm does not take this GEMM, or None; its Plan): where copy_node.plan holds one, it
    holds the graph's prefetch (graph_prefetch.held_operand), streaming the other by best_tile."""
    from torch._inductor.virtualized import V
    dtypes = [n.get_dtype() for n in kernel_inputs.nodes()]
    if len(set(dtypes)) != 1 or dtypes[0] not in DOT_DTYPES:
        return f"operands {dtypes}", None
    if kernel_inputs.out_dtype() != dtypes[0]:
        return f"out_dtype {kernel_inputs.out_dtype()}", None
    try:
        m, n, k = _mnk(kernel_inputs)
    except (TypeError, ValueError) as e:
        return f"a size that is not static ({e})", None
    got = _copy_node().plan(m, n, k, dtypes[0].itemsize, 4, kernel_inputs.out_dtype().itemsize, *_machine())
    if got.resident is None:
        return got.why, None
    held = graph_prefetch.held_operand(V.graph, V.graph.current_node)
    if held is None:
        return f"no operand is the graph's prefetch ({sorted(graph_prefetch.elected(V.graph))})", None
    tile = best_tile(held, m, n, k, dtypes[0].itemsize, kernel_inputs.out_dtype().itemsize)
    if tile is None:
        return f"{'AB'[held]} is the graph's prefetch and no tile fits beside it", None
    why = f"{'AB'[held]}, the graph's prefetch, held; the other streamed by {tile}"
    return None, _copy_node().Plan(held, tile, why)


def held_nodes(kernel_inputs):
    """The index, among the nodes of this mm or addmm (its bias first), of the operand its configs hold; empty
    where the resident mm does not take it."""
    why, got = decline(kernel_inputs)
    return () if why is not None else (len(kernel_inputs.nodes()) - 2 + got.resident,)


GEMMS = {"mm": torch.ops.aten.mm.default, "addmm": torch.ops.aten.addmm.default}


@graph_prefetch.form(*GEMMS.values())
def held_buffer(kernel):
    """The buffer the resident mm `kernel` loads whole (its RESIDENT operand), None for any other kernel."""
    if getattr(kernel, "grid_fn", None) is not grid:
        return None
    return kernel.named_input_nodes["AB"[kernel.meta["RESIDENT"]]].get_name()


@graph_prefetch.choice_form
def held_input(ktc):
    """The buffer a resident mm choice `ktc` loads whole (A and B are its last two inputs, after an addmm's
    bias), None for a choice of another template."""
    if ktc.template is not mm_resident_template:
        return None
    return ktc.inputs.nodes()[ktc.params.to_kwargs()["RESIDENT"] - 2].get_name()


def _stream_tiles(kernel_inputs, resident, tile):
    """How many output tiles of `tile` the streamed operand has, 0 where its extent is not static."""
    import sympy
    m, n, _k = kernel_inputs.mnk_symbolic()
    extent = n if resident == 0 else m
    return -(-int(extent) // tile) if isinstance(extent, (int, sympy.Integer)) else 0


def _mnk(kernel_inputs):
    """m, n, k as integers: a static size as it is, else the graph's hint for it."""
    import sympy
    from torch._inductor.virtualized import V
    return [int(s) if isinstance(s, (int, sympy.Integer)) else int(V.graph.sizevars.optimization_hint(s))
            for s in kernel_inputs.mnk_symbolic()]


def _label(kernel_inputs):
    try:
        m, n, k = _mnk(kernel_inputs)
        return f"{m}x{k}x{n}"
    except (TypeError, ValueError):
        return str(kernel_inputs.mnk_symbolic())


def configs(kernel_inputs):
    """The resident mm's configs for this mm: its held operand, fp32 accumulation, and the first
    codegen_autotune_template_topk of the compiler's copy_node.tiles, the first alone where it does not
    autotune. Timed on TOGSim with any epilogue fused, a tile the compiler refuses is never picked."""
    from pytorchsim.backend import template_record
    why, got = decline(kernel_inputs)
    if why is not None:
        return
    m, n, k = _mnk(kernel_inputs)
    in_bytes, out_bytes = kernel_inputs.nodes()[0].get_dtype().itemsize, kernel_inputs.out_dtype().itemsize
    topk = config.codegen_autotune_template_topk if template_record.autotunes() else 1
    for tile in _copy_node().tiles(got.resident, m, n, k, in_bytes, 4, out_bytes, *_machine())[:topk]:
        yield dict(RESIDENT=got.resident, STREAM_TILES=_stream_tiles(kernel_inputs, got.resident, tile),
                   ACC_TYPE="tl.float32", ALLOW_TF32=False, num_stages=1, num_warps=4,
                   **blocks(m, n, k, got._replace(tile=tile)))
