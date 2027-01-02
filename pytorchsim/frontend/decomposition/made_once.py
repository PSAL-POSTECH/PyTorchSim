"""torchsim.made_once: a value written to a buffer of its own, which its readers read instead of making it again."""

import torch

_lib = torch.library.Library("torchsim", "FRAGMENT")
_lib.define("made_once(Tensor self) -> Tensor", tags=torch.Tag.pt2_compliant_tag)


def _in_its_own_order(x):
    """`x` in a buffer whose elements lie in the order of its dimensions, as XLA's result of a fusion, not in that of
    the tensor it is a view of."""
    return x.clone(memory_format=torch.contiguous_format)


torch.library.impl("torchsim::made_once", "CompositeExplicitAutograd", lib=_lib)(_in_its_own_order)
torch.library.register_fake("torchsim::made_once", lib=_lib)(_in_its_own_order)


def install():
    """Lower torchsim.made_once: its input written to a buffer, which its readers read; a view in its own shape, where its
    realize would write, or keep, what it views, but one that differs in axes of length one alone, which keeps it. No
    reduction joins the kernel that makes what a view shows (V.graph.npu_viewed): XLA's reshape stands between. A
    constant too is one value, written Alone: what XLA expands an op into behind its fusion stays as written. A slice
    that fills the tiles of what it is cut from is read there (is_whole_tiles), but where a reshape stands before it or
    all its readers reshape it: XLA takes the slice before the reshape and fuses the two, a kernel."""
    from torch._inductor.fx_passes.fusion_regions import is_view_node
    from torch._inductor.ir import BaseView, ComputedBuffer, Pointwise, ReinterpretView, SliceView, StorageBox, TensorBox
    from torch._inductor.lowering import clone, lowerings, register_lowering
    from torch._inductor.virtualized import V

    if torch.ops.torchsim.made_once.default in lowerings:
        return

    @register_lowering(torch.ops.torchsim.made_once.default, type_promotion_kind=None)
    def made_once(x):
        from pytorchsim.frontend.inductor.scheduling import Alone, is_whole_tiles

        cut, whole = V.current_node.args[0], x.data.data if isinstance(x.data, (ReinterpretView, SliceView)) else None
        if isinstance(whole, StorageBox) and cut.target is torch.ops.aten.slice.Tensor and _has_as_many_tiles(
                x, whole) and not _is_reshaped(cut) and not all(is_view_node(user) for user in V.current_node.users):
            whole.realize()
            part = x if isinstance(x.data, ReinterpretView) else TensorBox(SliceView.create(whole, *cut.args[1:]))
            if is_whole_tiles(part, whole):
                return part
        made = x.data.data if isinstance(x.data, StorageBox) else None
        if isinstance(made, (ComputedBuffer, Pointwise)) and not made.num_reads():
            x = Alone.create(device=x.get_device(), dtype=x.get_dtype(), inner_fn=x.make_loader(), ranges=x.get_size())
        is_view = isinstance(x.data, BaseView)
        if is_view and _long_axes(x) != _long_axes(x.data.unwrap_view()):
            x = clone(x)
            x.realize()
            x.freeze_layout()
        x.realize()
        if is_view:
            vars(V.graph).setdefault("npu_viewed", set()).add(x.get_name())
        return x


def _long_axes(x):
    """The sizes of `x` other than one."""
    return [n for n in x.get_size() if n != 1]


def _is_reshaped(cut):
    """Whether what node `cut` slices is a reshape, or a copy of one."""
    from torch._inductor.fx_passes.fusion_regions import is_view_node

    source = cut.args[0]
    while source.target is torch.ops.aten.clone.default:
        source = source.args[0]
    return is_view_node(source)


def _has_as_many_tiles(x, whole):
    """Whether `x` fills as many tiles on the v6e as `whole`, in the order of its dimensions."""
    from torch._inductor.ir import FlexibleLayout

    from pytorchsim.frontend.inductor.kernel_order import tiled_elements

    sizes = [[int(n) if str(n).isdigit() else None for n in t.get_size()] for t in (x, whole)]
    if None in sizes[0] + sizes[1]:
        return False
    strides = FlexibleLayout.contiguous_strides(sizes[1])
    return tiled_elements(sizes[0], strides) == tiled_elements(sizes[1], strides)
