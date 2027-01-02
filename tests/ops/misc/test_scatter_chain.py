"""A chain of view scatters, the delta rule's `attn[..., i, :i] = ...` loop, is written in place on the npu:
only attn's producer and the copies into and out of its layout cover all of attn; each write writes its own row.
What reads a value after a part of it was written sees the write, though it could compute the value again."""

import importlib
import math
import os
import re
import sys
from unittest import mock

import torch
from torch._inductor import config as inductor_config
from torch._inductor.utils import run_and_get_code

sys.path.insert(0, os.path.join(os.environ.get("TORCHSIM_DIR", default="/workspace/PyTorchSim"), "tests"))
from result_check import check_result

B, L, STEPS = 4, 16, 8


def _delta_rule(x):
    attn = x * 2
    for i in range(1, STEPS):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    return attn


def _full_size_kernels(src):
    """The kernel calls in a wrapper, `name.run(buffers, sizes, stream=...)`, whose sizes are all of attn."""
    sizes = [[int(x) for x in re.findall(r"\b\d+\b", call)] for call in re.findall(r"\.run\(([^()]*), stream=", src)]
    assert sizes, "no kernel call in the wrapper"
    return [of for of in sizes if math.prod(of) == B * L * L]


def test_scatter_chain_in_place(device):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(B, L, L, generator=g) * 0.1
    cpu_out = _delta_rule(x)
    torch._dynamo.reset()
    npu_out, code = run_and_get_code(torch.compile(_delta_rule, dynamic=False), x.to(device))
    check_result("delta-rule scatter chain", npu_out, cpu_out)
    full = _full_size_kernels(code[0])
    assert 1 <= len(full) <= 3, f"{len(full)} kernels over all of attn, want its producer and at most 2 copies: {full}"


def _carried_state(new, kept):
    """A window of scores of which the first half is carried over from the last step, as DeepSeek-V4's compressor's."""
    scores = torch.full((*new.shape[:2], 2 * new.shape[2], new.shape[3]), -5.0, device=new.device)
    scores[:, :, new.shape[2]:] = new + 1
    scores[:, -1, :new.shape[2]] = kept
    return torch.softmax(scores, 2), scores[:, -1, 1:].sum(-1)


def test_read_after_write(device):
    g = torch.Generator().manual_seed(0)
    for groups in (1, 3):
        new, kept = torch.randn(1, groups, 4, 128, generator=g), torch.randn(1, 4, 128, generator=g)
        torch._dynamo.reset()
        out = torch.compile(_carried_state, dynamic=False)(new.to(device), kept.to(device))
        for name, x, expected in zip(("softmax", "sum"), out, _carried_state(new, kept)):
            check_result(f"{name} of a carried state, {groups} groups", x, expected)


def _parts(x, w):
    """A row, some lanes and rows that fill no tile, of every matrix of x, written in place: each a kernel over windows."""
    x = x * 2
    x[:, :, 7] = w[:, :, 0] - 1
    x[:, :, 8:24, :5] = w[:, :, :16, :5].exp()
    x[:, :, 29:40] = w[:, :, 16:27].tanh()
    return x


def test_parts_written_in_windows(device):
    g = torch.Generator().manual_seed(0)
    x, w = torch.randn(16, 32, 64, 64, generator=g), torch.randn(16, 32, 27, 64, generator=g)
    torch._dynamo.reset()
    out = torch.compile(_parts, dynamic=False)(x.to(device), w.to(device))
    check_result("parts written in windows", out, _parts(x, w))


def _parts_changed(x, a):
    x, y = x.clone(), x.clone()
    x[:, :64] -= a
    x[:, 64:128] += a * 2
    y[:, 64:128] -= a
    y[:, 96:160] += a
    return x, y


def test_parts_changed_in_place(device):
    """A kernel that reads and writes a part of one buffer takes it as two arguments, which are one slot."""
    g = torch.Generator().manual_seed(0)
    x, a = torch.randn(8, 192, 128, generator=g), torch.randn(8, 64, 128, generator=g)
    torch._dynamo.reset()
    out = torch.compile(_parts_changed, dynamic=False)(x.to(device), a.to(device))
    for name, got, expected in zip(("parts apart", "parts that overlap"), out, _parts_changed(x, a)):
        check_result(name, got, expected)


def _put_back(at, x, y):
    return tuple(torch.zeros(at.numel(), v.shape[1], dtype=v.dtype, device=v.device).index_put((at,), v) for v in (x, y))


def test_places_converted_once(device):
    """Two kernels that write rows at one list of 64-bit places read one conversion of it."""
    g = torch.Generator().manual_seed(0)
    for rows, columns in ((256, 128), (1024, 64)):
        at, x, y = torch.randperm(rows, generator=g), *(torch.randn(rows, columns, generator=g) for _ in range(2))
        torch._dynamo.reset()
        out, code = run_and_get_code(torch.compile(_put_back, dynamic=False), *(t.to(device) for t in (at, x, y)))
        for name, got, expected in zip(("first", "second"), out, _put_back(at, x, y)):
            check_result(f"{name} rows put back, {rows}x{columns}", got, expected)
        places = re.findall(r"filled_rows_kernel_\d+\.run\((\w+),", code[0])
        assert len(places) == 2 and len(set(places)) == 1, f"places read from {places}, want one buffer"


def _halves(x, a):
    """Half of a dimension or more written in the middle of a result, at the end of a fill, and over a concatenation, a
    slice along the joined dimension and one across it, whose rest lies in one part."""
    middle, filled = x * 2, torch.full_like(x, 3.0)
    middle[:, 32:96] = a + 1
    filled[:, 64:] = a
    joined = torch.cat([a, x], 1)
    along, across = joined[:, 32:160].clone(), joined[..., :64].clone()
    joined[:, 64:] = x.tanh()
    along[:, :96] = x[:, :96] * 3
    across[:, :128] = x[..., :64] - 1
    return middle, filled, joined, along, across


def test_half_of_a_dimension_written(device):
    """An update of half a dimension or more is a concatenation with what is left of the tensor it is written to."""
    g = torch.Generator().manual_seed(0)
    x, a = torch.randn(8, 128, 128, generator=g), torch.randn(8, 64, 128, generator=g)
    torch._dynamo.reset()
    out = torch.compile(_halves, dynamic=False)(x.to(device), a.to(device))
    for name, got, expected in zip(("middle", "fill", "concatenation", "along", "across"), out, _halves(x, a)):
        check_result(f"half written: {name}", got, expected)


def _rewrites(fn, device, *args):
    """`fn` compiled, held against the CPU's result; what separate_scatters made of each of its scatters: a pad, a
    concatenation, or a write it leaves, each (scatter, dimension, first element, how many)."""
    module = importlib.import_module("pytorchsim.frontend.postgrad.separate_scatters")
    seen = {"_pad_update": [], "_join_rest": [], "_cuts_tile": []}

    def record(name, real):
        def call(*a):
            node = a[-1]
            seen[name].append((node.target.overloadpacket.__name__, *module.span_of(node)))
            return real(*a)
        return mock.patch.object(module, name, call)

    torch._dynamo.reset()
    with record("_pad_update", module._pad_update), record("_join_rest", module._join_rest), \
            record("_cuts_tile", module._cuts_tile), inductor_config.patch(force_disable_caches=True):
        out = torch.compile(fn, dynamic=False)(*(x.to(device) for x in args))
    for i, (got, expected) in enumerate(zip(out, fn(*args))):
        check_result(f"{fn.__name__} {i}", got, expected)
    return seen["_pad_update"], seen["_join_rest"], seen["_cuts_tile"]


def _rows_into_zeros(a):
    out = torch.zeros(8, 64, 128, device=a.device)
    out[:, 8:24] = a
    return (out,)


def _row_into_zeros(b):
    out = torch.zeros(8, 64, 128, device=b.device)
    out[:, 5] = b
    return (out,)


def _rows_into_value(a):
    out = torch.full((8, 64, 128), 3.0, device=a.device)
    out[:, 32:48] = a
    return (out,)


def _into_computed(a, x):
    x = x * 2
    x[:, 8:24] = a
    return (x,)


def _half_into_zeros(a):
    out = torch.zeros(8, 64, 128, device=a.device)
    out[:, 16:48] = a
    return (out,)


def test_small_update_of_one_value_padded(device):
    """Less than half of a dimension written into a tensor of one value is the update padded with it, as XLA has it;
    into a computed tensor it stays a write, and half of a dimension stays a concatenation."""
    g = torch.Generator().manual_seed(0)
    a, b, x = (torch.randn(*n, generator=g) for n in ((8, 16, 128), (8, 128), (8, 64, 128)))
    for fn, x_in, pad in ((_rows_into_zeros, a, ("slice_scatter", 1, 8, 16)),
                          (_row_into_zeros, b, ("select_scatter", 1, 5, 1)),
                          (_rows_into_value, a, ("slice_scatter", 1, 32, 16))):
        pads, joins, writes = _rewrites(fn, device, x_in)
        assert pads == [pad] and not joins and not writes, (pads, joins, writes)
    pads, joins, writes = _rewrites(_into_computed, device, a[..., :16, :], x)
    assert not pads and not joins and writes == [("slice_scatter", 1, 8, 16)], (pads, joins, writes)
    pads, joins, _ = _rewrites(_half_into_zeros, device, x[:, :32])
    assert not pads and joins == [("slice_scatter", 1, 16, 32)], (pads, joins)


def _chain_into_zeros(a, b, c):
    """Rows of a zeros tensor written one after another, by select_scatter, slice_scatter and copy_."""
    out = torch.zeros(8, 64, 128, device=a.device)
    out[:, 3] = a
    out[:, 8:16] = b
    out[:, 40:48].copy_(c)
    return (out,)


def _twice_into_one_fill(a, b):
    zeros = torch.zeros(8, 64, 128, device=a.device)
    return zeros.slice_scatter(a, 1, 8, 16), zeros.slice_scatter(b, 1, 40, 48)


def _heads_into_zeros(q, w):
    """A product per head, each written into its head of zeros, as Qwen3-Next's linear attention loop does."""
    out = torch.zeros(4, 16, 64, 128, device=q.device)
    for head in range(16):
        out[:, head] = q[:, head] @ w[head]
    return out, torch.softmax(out.transpose(1, 2).reshape(4, 64, 2048), -1)


def test_a_fill_written_more_than_once(device):
    """Only the write into the fill is a pad: the ones behind it write into that pad, a kernel of its own."""
    g = torch.Generator().manual_seed(0)
    a, b, c = (torch.randn(8, *n, generator=g) for n in ((128,), (8, 128), (8, 128)))
    pads, joins, writes = _rewrites(_chain_into_zeros, device, a, b, c)
    assert pads == [("select_scatter", 1, 3, 1)] and not joins, (pads, joins)
    assert writes == [("slice_scatter", 1, 8, 8), ("slice_scatter", 1, 40, 8)], writes
    pads, joins, writes = _rewrites(_twice_into_one_fill, device, b, c)
    assert pads == [("slice_scatter", 1, 8, 8), ("slice_scatter", 1, 40, 8)] and not joins, (pads, joins)
    assert not writes, writes
    q, w = (torch.randint(-2, 3, n, generator=g).float() for n in ((4, 16, 64, 32), (16, 32, 128)))  # exact in bf16
    pads, _, writes = _rewrites(_heads_into_zeros, device, q, w)
    assert pads == [("select_scatter", 1, 0, 1)] and len(writes) == 15, (pads, writes)


def _half_over_a_pad(new, k):
    scores = torch.full((2, 4, 256, 256), -5.0, device=new.device)
    scores[:, :, 128:] = new + 1
    scores[..., :128] = k
    return scores


def test_half_written_over_a_pad(device):
    """A part padded to the whole is no kernel of its own for what writes half of the result."""
    g = torch.Generator().manual_seed(0)
    new, k = torch.randn(2, 4, 128, 256, generator=g), torch.randn(2, 4, 256, 128, generator=g)
    torch._dynamo.reset()
    out, code = run_and_get_code(torch.compile(_half_over_a_pad, dynamic=False), new.to(device), k.to(device))
    check_result("half written over a pad", out, _half_over_a_pad(new, k))
    assert (n := code[0].count(".run(")) == 3, f"{n} kernels"


def _nested(a, b, c):
    joined = torch.cat([torch.cat([a, b], 3), c], 2)
    return (joined * 2).sum(-1), joined + 1


def test_nested_parts_joined_apart(device):
    """The inner of two concatenations is a kernel of its own for a reduction of the outer one."""
    g = torch.Generator().manual_seed(0)
    a, b, c = (torch.randn(1, 4, 64, n, generator=g) for n in (64, 64, 128))
    torch._dynamo.reset()
    out, code = run_and_get_code(torch.compile(_nested, dynamic=False), *(t.to(device) for t in (a, b, c)))
    for name, got, expected in zip(("sum", "sum of one"), out, _nested(a, b, c)):
        check_result(f"nested parts: {name}", got, expected)
    assert "triton_unk_fused_cat_0.run(" in code[0], "the inner parts are joined in no kernel of their own"


def _graph_of(f, *args, before=False):
    """What `f` of `args` returns, and the targets and concatenated tensors of its graph after npu's passes, or `before`
    the first of them."""
    from pytorchsim.frontend.postgrad import PASSES

    seen = []

    def look(graph):
        seen.extend((n.target, n.args[0] if n.target is torch.ops.aten.cat.default else ()) for n in graph.nodes)
        return 0
    torch._dynamo.reset()
    passes = [look, *PASSES.passes] if before else [*PASSES.passes, look]
    with mock.patch.object(PASSES, "passes", passes):
        out = torch.compile(f, dynamic=False)(*args)
    assert seen, "the passes ran on no graph"
    return out, seen


def _joined_in_steps(a, b, c):
    inner = torch.cat([b * 2, c + 1], -1)
    return torch.cat([a, inner], -1) * 3, inner - 1


def test_nested_parts_joined_once(device):
    """A concatenation joins the parts of one along its own dimension, which another op reads too."""
    g = torch.Generator().manual_seed(0)
    a, b, c = (torch.randn(4, 64, 32, generator=g) for _ in range(3))
    out, seen = _graph_of(_joined_in_steps, *(t.to(device) for t in (a, b, c)))
    for name, got, expected in zip(("outer", "inner"), out, _joined_in_steps(a, b, c)):
        check_result(f"parts joined in steps: {name}", got, expected)
    joined = [part for _, parts in seen for part in parts]
    assert joined, "nothing is concatenated"
    assert not any(part.target is torch.ops.aten.cat.default for part in joined), "a concatenation of a concatenation"


def test_attention_opened_before_the_passes(device):
    """The passes meet the ops of an attention that has no kernel of its own, its exponentials twice, as written: XLA's
    fusion computes them in each of their readers."""
    from pytorchsim.frontend.postgrad.assign_layouts import CALLS

    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(1, 4, n, 64, generator=g) for n in (1, 128, 128))
    attention = torch.nn.functional.scaled_dot_product_attention
    out, seen = _graph_of(lambda *x: attention(*x), *(t.to(device) for t in (q, k, v)), before=True)
    check_result("attention opened", out, attention(q, k, v))
    assert not any(target in CALLS for target, _ in seen), "a closed attention"
    assert [target for target, _ in seen].count(torch.ops.aten.exp.default) == 2, "exponentials made one"


def _places_hidden(at, x, rows, columns):
    """A mask with 0 at several places a row, whose last column is cut off, and elements put at places of each row."""
    hidden = torch.full((1, 1, rows, columns + 1), float("-inf"), dtype=x.dtype, device=x.device)
    hidden = hidden.scatter(-1, at[None, None], 0.0)[..., :columns]
    put = torch.full((rows, columns + 1), 2.0, dtype=x.dtype, device=x.device).scatter(1, at, x)
    across = torch.full((columns + 1, rows), 3.0, dtype=x.dtype, device=x.device).scatter(0, at.t(), x.t())
    return hidden, put + 1, across * 2


def test_scatter_at_places_of_rows(device):
    """Several places a row, the first and the last column among them, of one row and of several."""
    g = torch.Generator().manual_seed(0)
    for rows, columns, places in ((1, 1024, 512), (4, 128, 8), (256, 1024, 64), (300, 200, 16)):
        at = torch.stack([torch.randperm(columns + 1, generator=g)[:places] for _ in range(rows)])
        at[0, :2] = torch.tensor([0, columns])
        at[0, 2:] = 1 + torch.randperm(columns - 1, generator=g)[:places - 2]
        x = torch.randn(rows, places, generator=g)
        torch._dynamo.reset()
        out = torch.compile(_places_hidden, dynamic=False)(at.to(device), x.to(device), rows, columns)
        for name, got, expected in zip(("mask", "rows", "columns"), out, _places_hidden(at, x, rows, columns)):
            check_result(f"scatter at {places} places of {rows} rows: {name}", got, expected)


def test_ones_at_places_of_zeros(device):
    """A constant at several places of each row of a fill: one kernel fills the tensor and writes the places."""
    def mask(x, at):
        return torch.zeros(64, 1025, dtype=x.dtype, device=x.device).scatter(1, at, 1.0)[:, :1024] * x

    g = torch.Generator().manual_seed(0)
    x, at = torch.rand(64, 1024, generator=g), torch.randint(0, 1024, (64, 16), generator=g)
    torch._dynamo.reset()
    out, code = run_and_get_code(torch.compile(mask, dynamic=False), x.to(device), at.to(device))
    check_result("ones at places of zeros", out, mask(x, at))
    runs = re.findall(r"filled_rows_kernel_\d+\.run\(", code[0])
    assert len(runs) == 1, f"{len(runs)} kernels fill and write, want one"
    loops = re.findall(r"triton_\w+\.run\(", code[0])
    assert len(loops) == 11, f"{len(loops)} loops: the sizes, the strides or the rows' numbers have a kernel more"


def test_one_place_a_row(device):
    """One element written in each of several rows, its 64-bit place compared by halves and not clamped."""
    def put(at, x):
        return torch.full((64, 128), float("-inf"), device=x.device).scatter(1, at, x).sigmoid()

    g = torch.Generator().manual_seed(0)
    at, x = torch.randint(0, 128, (64, 1), generator=g), torch.randn(64, 1, generator=g)
    at[:2, 0] = torch.tensor([0, 127])
    torch._dynamo.reset()
    out, code = run_and_get_code(torch.compile(put, dynamic=False), at.to(device), x.to(device))
    check_result("one place a row", out, put(at, x))
    assert "tl.maximum" not in code[0] and ".to(tl.uint32)" in code[0], "the places are made signed 32-bit integers"


def test_rows_put_from_the_end(device):
    """An index_put into a fill counts a negative index from the end, and a list of places leaves out one outside."""
    g = torch.Generator().manual_seed(0)
    at, x = torch.tensor([3, -1, 0, -7]), torch.randn(4, 64, generator=g)
    put = lambda at, x: torch.full((16, 64), 5.0, device=x.device).index_put((at,), x) * 2
    torch._dynamo.reset()
    check_result("rows put from the end", torch.compile(put, dynamic=False)(at.to(device), x.to(device)), put(at, x))
    filled = torch.ops.torchsim.filled_rows
    left = lambda at, x: filled(at, x, 16, 5.0, False) * 2
    at = torch.tensor([3, -1, 16, 15], dtype=torch.int32)
    expected = torch.full((16, 64), 5.0)
    expected[3], expected[15] = x[0], x[3]
    torch._dynamo.reset()
    check_result("places outside", torch.compile(left, dynamic=False)(at.to(device), x.to(device)), expected * 2)


def test_a_scatter_of_several_tiles(device):
    """Places and elements of more than one tile, the last of each in part: their kernel loops over the tiles, so that
    its code does not grow with them."""
    g = torch.Generator().manual_seed(0)
    at, x = torch.rand(1025, 256, generator=g).argsort(0)[:600], torch.randn(600, 256, generator=g).bfloat16()
    put = lambda at, x: torch.full((1025, 256), 2.0, dtype=x.dtype, device=x.device).scatter(0, at, x) * 2
    torch._dynamo.reset()
    out, code = run_and_get_code(torch.compile(put, dynamic=False), at.to(device), x.to(device))
    check_result("a scatter of several tiles", out, put(at, x))
    made = dict(re.findall(r"'(N|BN|R|BR)': (\d+)", re.search(r"'constants': ({'BITS'[^}]*})", code[0])[1]))
    assert int(made["R"]) > int(made["BR"]) and int(made["N"]) > int(made["BN"]), made
    assert "static_range" not in code[0], "a copy of the loop's body for each tile"


if __name__ == "__main__":
    device = torch.device("npu:0")
    test_scatter_chain_in_place(device)
    test_read_after_write(device)
    test_parts_written_in_windows(device)
    test_parts_changed_in_place(device)
    test_places_converted_once(device)
    test_half_of_a_dimension_written(device)
    test_small_update_of_one_value_padded(device)
    test_a_fill_written_more_than_once(device)
    test_half_written_over_a_pad(device)
    test_nested_parts_joined_apart(device)
    test_nested_parts_joined_once(device)
    test_attention_opened_before_the_passes(device)
    test_scatter_at_places_of_rows(device)
    test_ones_at_places_of_zeros(device)
    test_one_place_a_row(device)
    test_rows_put_from_the_end(device)
    test_a_scatter_of_several_tiles(device)
