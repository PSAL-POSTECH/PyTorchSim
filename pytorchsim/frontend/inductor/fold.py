"""A strided convolution of few channels, with the eval batch norm, ReLU and max pool behind it, as products over its
image folded: the plan (Fold), the copies of the image and the weights the products read, made outside the simulated
time, and an inference graph's convolutions that take one. A NaN of the image reaches every line of its group."""

import contextlib
import operator
from typing import NamedTuple

import torch
from torch._guards import detect_fake_mode
from torch.utils.weak import WeakIdKeyDictionary

from pytorchsim import config

logger = config.setup_logger()

aten, prims = torch.ops.aten, torch.ops.prims

_SPREAD = WeakIdKeyDictionary()
"""{a weight: (its Fold, its values, the copy spread made of them)}"""


class Fold(NamedTuple):
    """`lines` output lines a group, a lane tile of N each, `groups` of them; `taps` lane tiles of image columns, a
    stride's a tile; `planes`, the pool's stride, of `places` output columns a line; `rows` a plane's product has, whole
    registers, behind `lead` rows of zeros, the line above the first group's."""
    kernel: tuple
    stride: tuple
    padding: tuple
    image: tuple
    lanes: int
    lines: int
    groups: int
    taps: int
    planes: int
    places: int
    rows: int
    lead: int

    @property
    def output(self):
        """The convolution's output lines and columns."""
        return tuple((n + 2 * p - k) // s + 1
                     for n, p, k, s in zip(self.image[2:], self.padding, self.kernel, self.stride))

    @property
    def folded_rows(self):
        """The rows of the image's copy, as far as a tap reads."""
        return max(self.tap(f, i) for f in range(self.planes) for i in range(self.taps)) + self.rows

    def tap(self, f, i):
        """The first row of the image's copy that tap `i` of plane `f` reads: the tiles go round the planes."""
        return (f + i) % self.planes * self.groups * self.image[0] * self.places + (f + i) // self.planes


class Pool(NamedTuple):
    """A max pool's window by its lines and columns, and its output's."""
    kernel: tuple
    stride: tuple
    padding: tuple
    output: tuple


def plan(image, weight, stride, padding, pool):
    """The Fold of a convolution of `image` by `weight` (their sizes) under `pool`, of the most output lines whose image
    lines a lane tile holds; a ValueError that says why there is none."""
    lanes, register = int(config.CONFIG_MACHINE.vector_lanes), int(config.CONFIG_MACHINE.vlen_bits) // 16
    (n, c, *_), (channels, _, kh, kw), (sh, sw) = image, weight, stride
    lines = 1
    while lanes % sw == 0 and ((2 * lines - 1) * sh + kh) * c <= lanes // sw:
        lines *= 2
    if lines < 2 or lines % pool.stride[0] or channels > lanes:
        raise ValueError(f"{lines} output lines of {channels} channels to {lanes} lanes")
    fold = Fold((kh, kw), tuple(stride), tuple(padding), tuple(image), lanes, lines, 0, -(-kw // sw), pool.stride[1], 0,
                0, 0)
    out_h, out_w = fold.output
    groups = -(-out_h // lines)
    places = -(-out_w // fold.planes) + (fold.planes + fold.taps - 2) // fold.planes
    places += places % 2
    rows, lead = (-(-size // register) * register for size in (groups * n * places, n * places))
    return fold._replace(groups=groups, places=places, rows=rows, lead=lead if pool.padding[0] else 0)


def folded(image, fold):
    """The copy of `image` its products read: [plane, group, image, place] rows of a stride's columns, each its slot of
    the lanes: the lines the group's output lines read, a pixel's channels together; zeros off the image."""
    (n, c, h, w), (sh, sw), (ph, pw) = fold.image, fold.stride, fold.padding
    span = (fold.lines - 1) * sh + fold.kernel[0]
    line = torch.arange(fold.groups)[:, None] * fold.lines * sh - ph + torch.arange(span)
    tile = torch.arange(fold.places) * fold.planes + torch.arange(fold.planes)[:, None]
    column = tile[..., None] * sw - pw + torch.arange(sw)
    padded = torch.nn.functional.pad(image.cpu(), (0, 1, 0, 1))
    line, column = (torch.where((at >= 0) & (at < size), at, size) for at, size in ((line, h), (column, w)))
    rows = padded[:, :, line][..., column].permute(4, 2, 0, 5, 6, 3, 1).reshape(-1, sw, span * c)
    rows = torch.nn.functional.pad(rows, (0, fold.lanes // sw - span * c)).reshape(-1, fold.lanes)
    return torch.nn.functional.pad(rows, (0, 0, 0, fold.folded_rows - len(rows))).to(image.device)


def spread(weight, fold):
    """_spread's copy of `weight`: the one an earlier call made while the weight is what it was then, else a new one."""
    made, seen, copy = _SPREAD.get(weight, (None, None, None))
    if made != fold or not torch.equal(seen, weight):
        copy = _spread(weight, fold)
        _SPREAD[weight] = fold, weight.detach().clone(), copy
        logger.info("[fold] weights of %s spread, outside the simulated time", list(weight.shape))
    return copy


def _spread(weight, fold):
    """The copy of `weight` its products read, [taps x lanes, lines x lanes]: in an output line's lane tile the kernel
    at the image lines it reads, zeros elsewhere."""
    (channels, c, kh, kw), (sh, sw) = weight.shape, fold.stride
    turned = weight.detach().cpu().permute(3, 2, 1, 0).reshape(kw, kh * c, channels)
    out = turned.new_zeros((fold.taps * sw, fold.lanes // sw, fold.lines, fold.lanes))
    for j in range(fold.lines):
        out[:kw, j * sh * c:(j * sh + kh) * c, j, :channels] = turned
    return out.reshape(fold.taps * fold.lanes, -1).to(weight.device)


def fold_convolutions(gm, example_inputs):
    """{index: (the function of this module that copies the input, its Fold)} of the graph inputs read folded, each such
    input among `example_inputs` its copy and the convolution's nodes in `gm`, to the pool, folded_conv's templates."""
    from pytorchsim.frontend.inductor.templates.folded_conv import fits, folded_conv, folded_max_pool

    copies, inputs = {}, gm.graph.find_nodes(op="placeholder")
    for target in (aten.max_pool2d_with_indices.default, prims._low_memory_max_pool_with_offsets.default):
        for node in gm.graph.find_nodes(op="call_function", target=target):
            try:
                (image, weight, *norm), eps, fold, pool = _match(node, inputs)
                fits(fold, pool, weight.meta["val"].shape[0])
            except ValueError as e:
                logger.info("[fold] %s: %s", node, e)
                continue
            channels, (out,) = weight.meta["val"].shape[0], node.users
            with detect_fake_mode(example_inputs) or contextlib.nullcontext():
                for x, name, copy in ((image, "folded", folded), (weight, "spread", _spread)):
                    i = inputs.index(x)
                    copies[i] = name, fold
                    example_inputs[i] = x.meta["val"] = copy(example_inputs[i], fold)
            with gm.graph.inserting_before(out):
                y = gm.graph.call_function(folded_conv, (image, weight, *norm, eps, fold))
                pooled = gm.graph.call_function(folded_max_pool, (y, channels, fold, pool))
            y.meta["val"], pooled.meta = folded_conv(*(v.meta["val"] for v in y.args[:6]), eps, fold), dict(out.meta)
            out.replace_all_uses_with(pooled)
    if copies:
        gm.graph.eliminate_dead_code()
        gm.recompile()
    return copies


def _match(pool, inputs):
    """((the image, the weights, the batch norm's weight, bias, mean and variance), its eps, the Fold, the Pool) of the
    max pool node `pool`; a ValueError that says why it ends no convolution that folds."""
    x, kernel, stride, padding, dilation, _ = (*pool.args, *(None, None, None, 0, 1, False)[len(pool.args):])
    if len(pool.users) != 1 or any(u.target is not operator.getitem or u.args[1] for u in pool.users):
        raise ValueError("its indices are read")
    narrow, = _args(x, aten.relu.default)
    shifted, _ = _args(narrow, prims.convert_element_type.default)
    scaled, shift = _args(shifted, aten.add.Tensor)
    conv, scale = _args(scaled, aten.mul.Tensor)
    image, weight, bias, conv_stride, conv_padding, conv_dilation, transposed, _, groups = _args(
        conv, aten.convolution.default)
    scale, _ = _args(scale, aten.view.default, users=None)
    shift, _ = _args(shift, aten.view.default)
    gamma, inverse = _args(scale, aten.mul.Tensor, users=None)
    added, = _args(inverse, aten.rsqrt.default)
    var, eps = _args(added, aten.add.Tensor)
    beta, centre = _args(shift, aten.sub.Tensor)
    mean, by = _args(centre, aten.mul.Tensor)
    norm = [_args(v, prims.convert_element_type.default)[0] for v in (gamma, beta, mean, var)]
    if by is not scale or bias is not None or transposed or groups != 1 or {*conv_dilation, *_pair(dilation)} != {1}:
        raise ValueError("another convolution or batch norm")
    tensors = [image, weight, *norm]
    if any(v not in inputs or len(v.users) != 1 for v in (image, weight)):
        raise ValueError("its image or weights are no input it reads alone")
    if any(v.meta["val"].dtype != torch.bfloat16 or not _is_static(v.meta["val"].shape) for v in tensors):
        raise ValueError("an input that is not bf16 or of no static size")
    window = _pair(kernel), _pair(stride or kernel), _pair(padding)
    window = Pool(*window, tuple(next(iter(pool.users)).meta["val"].shape[2:]))
    fold = plan(tuple(image.meta["val"].shape), tuple(weight.meta["val"].shape), _pair(conv_stride),
                _pair(conv_padding), window)
    return tensors, eps, fold, window


def _args(node, target, users=1):
    """The arguments of a call of `target` with that many users (any for None); a ValueError for another node."""
    if getattr(node, "target", None) is not target or users not in (None, len(node.users)):
        raise ValueError(f"{node} is no {target} of its own")
    return node.args


def _is_static(size):
    return all(type(n) is int for n in size)


def _pair(value):
    value = [value] if isinstance(value, int) else list(value)
    return tuple(value * 2 if len(value) == 1 else value)
