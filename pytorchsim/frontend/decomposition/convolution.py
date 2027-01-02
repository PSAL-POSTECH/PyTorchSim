"""torchsim.strips_conv2d: a convolution over the strips XLA's space-to-batch-converter cuts an image's columns into,
each read with the first columns of the next."""

import torch

_lib = torch.library.Library("torchsim", "FRAGMENT")
_lib.define("strips_conv2d(Tensor strips, Tensor? edge, Tensor weight, int[] stride, int padding) -> Tensor",
            tags=(torch.Tag.pt2_compliant_tag, torch.Tag.flexible_layout))


def _sizes(strips, edge, weight, stride, padding):
    """The sizes of the result, [rows, images x strips, columns of a strip, channels]."""
    _, rows, images, count, columns = strips.shape
    reach = 0 if edge is None else edge.shape[-1]
    size = [(n - k) // step + 1 for n, k, step in zip((rows + 2 * padding, columns + reach), weight.shape[2:], stride)]
    return size[0], images * count, size[1], weight.shape[0]


def _strips_conv2d(strips, edge, weight, stride, padding):
    """`strips`, [channels, rows, images, strips, columns], each joined with the columns `edge` has of the next, zeros
    behind an image's last, and convolved with `weight` after `padding` rows of zeros on both sides."""
    if edge is not None:
        strips = torch.cat([strips, torch.nn.functional.pad(edge, [0, 0, 0, 1])], -1)
    strips = strips.flatten(2, 3).permute(2, 0, 1, 3)
    return torch.nn.functional.conv2d(strips, weight, None, stride, [padding, 0]).permute(2, 0, 3, 1).contiguous()


torch.library.impl("torchsim::strips_conv2d", "CompositeExplicitAutograd", lib=_lib)(_strips_conv2d)
torch.library.register_fake("torchsim::strips_conv2d", lib=_lib)(
    lambda strips, *args: strips.new_empty(_sizes(strips, *args)))
