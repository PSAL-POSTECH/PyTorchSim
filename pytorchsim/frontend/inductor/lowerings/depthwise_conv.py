"""A depthwise conv (one channel a group; 1-D as 2-D over a height of 1) as one Triton kernel on the vector
unit: a program is BC channels of one output row, the taps a loop in it, each tap one load of the input row it
reads, so the kernel reads the same whatever the kernel size. Its npu_fallback is the taps as aten ops."""

import torch
import triton
import triton.language as tl
from torch.library import wrap_triton
from torch._inductor.runtime.runtime_utils import next_power_of_2

from pytorchsim import config
from pytorchsim.frontend import tiling
from pytorchsim.frontend.inductor.lowerings import autotuned, fits_scratchpad
from pytorchsim.frontend.inductor.lowering import NpuLowering, Decline

aten = torch.ops.aten


class DepthwiseConv2d(NpuLowering):
    name = "depthwise_conv2d"
    ops = (aten.convolution.default,)

    def arguments(self, op, x, w, bias, stride, padding, dilation, transposed, output_padding, groups):
        """The convolution as plan takes it: a 1-D one (a 3-D input) a 2-D one over a height of 1, the
        stride, padding and dilation a pair each."""
        one_d = x.dim() == 3
        if one_d:
            x, w = x.unsqueeze(-2), w.unsqueeze(-2)
        pair = lambda v, fill: [fill, v[0]] if one_d else (list(v) * 2 if len(v) == 1 else list(v))
        return (x, w, bias, pair(stride, 1), pair(padding, 0), pair(dilation, 1), transposed, groups, one_d)

    def plan(self, x, w, bias, stride, padding, dilation, transposed, groups, one_d):
        """None unless the call is a depthwise 2-D conv. BC channels a program: the lanes, doubled toward the
        channels' cover while a row's tiles fit the scratchpad budget, else halved until they do; the launch
        offers it and its halves as configs."""
        if transposed or x.dim() != 4 or not _is_depthwise(x, w, groups):
            return None
        if not x.is_floating_point() or x.dtype != w.dtype:
            return Decline(f"input {x.dtype}, weight {w.dtype}")
        wo = _out_size(x.shape[3], w.shape[3], stride[1], padding[1], dilation[1])
        if wo <= 0 or _out_size(x.shape[2], w.shape[2], stride[0], padding[0], dilation[0]) <= 0:
            return Decline("an empty output")
        bw = next_power_of_2(wo)
        bc = int(config.CONFIG_MACHINE.vector_lanes)
        while bc < next_power_of_2(x.shape[1]) and fits_scratchpad(_tiles(2 * bc, bw, x.element_size())):
            bc *= 2
        while bc > 1 and not fits_scratchpad(_tiles(bc, bw, x.element_size())):
            bc //= 2
        if not fits_scratchpad(_tiles(bc, bw, x.element_size())):
            return Decline(f"an output row of {wo} overruns the scratchpad budget")
        return {"BC": bc, "BW": bw}

    def impl(self, plan, x, w, bias, stride, padding, dilation, transposed, groups, one_d):
        n, c, h, wd = x.shape
        kh, kw = w.shape[2], w.shape[3]
        ho = _out_size(h, kh, stride[0], padding[0], dilation[0])
        wo = _out_size(wd, kw, stride[1], padding[1], dilation[1])
        out = x.new_empty(n, c, ho, wo)
        b = bias if bias is not None else w.new_zeros(c)
        kernel = autotuned(_depthwise_kernel, [{"BC": s} for s in tiling.candidate_sizes(plan["BC"])])
        wrap_triton(kernel)[lambda meta: (n * triton.cdiv(c, meta["BC"]), ho, 1)](
            x.contiguous(), w.contiguous(), b, out, c, h, wd, ho, wo, kh, kw, stride[0], stride[1],
            padding[0], padding[1], dilation[0], dilation[1], BW=plan["BW"])
        return out

    def npu_fallback(self, x, w, bias, stride, padding, dilation, transposed, groups, one_d):
        return depthwise_taps(x, w, bias, stride, padding, dilation)

    def outputs(self, op, out, x, w, bias, stride, padding, dilation, transposed, groups, one_d):
        """The convolution's output, a 1-D one back to its length axis."""
        return out.squeeze(-2) if one_d else out


DEPTHWISE = DepthwiseConv2d()


def _is_depthwise(x, weight, groups):
    """One channel a group, in and out: the conv is a per-channel stencil, not a matmul."""
    return (groups > 1 and x.shape[1] == groups and weight.shape[0] == groups
            and weight.shape[1] == 1)


def depthwise_taps(x, w, bias, stride, padding, dilation):
    """A depthwise 2-D conv as aten ops: each tap a strided slice of the padded input times its weight,
    summed. The npu_fallback: a call the kernel declines."""
    (sh, sw), (ph, pw), (dh, dw) = stride, padding, dilation
    g, _, kh, kw = w.shape
    x = aten.constant_pad_nd.default(x, [pw, pw, ph, ph])
    h_out = (x.shape[2] - dh * (kh - 1) - 1) // sh + 1
    w_out = (x.shape[3] - dw * (kw - 1) - 1) // sw + 1
    out = None
    for i in range(kh):
        for j in range(kw):
            tap = x[:, :, i * dh:i * dh + sh * (h_out - 1) + 1:sh,
                    j * dw:j * dw + sw * (w_out - 1) + 1:sw]
            term = tap * w[:, 0, i, j].reshape(1, g, 1, 1)
            out = term if out is None else out + term
    return out if bias is None else out + bias.reshape(1, g, 1, 1)


def _out_size(size, k, s, p, d):
    return (size + 2 * p - d * (k - 1) - 1) // s + 1


def _tiles(bc, bw, esize):
    """[rows, cols, bytes] of one program: an input row, the fp32 sum, the output row, a tap's weights."""
    return [(bc, bw, esize), (bc, bw, 4), (bc, bw, esize), (bc, 1, esize)]


@triton.jit
def _depthwise_kernel(x_ptr, w_ptr, b_ptr, o_ptr, C, H: tl.constexpr, W: tl.constexpr, HO: tl.constexpr,
                      WO: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr, SH: tl.constexpr,
                      SW: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr, DH: tl.constexpr,
                      DW: tl.constexpr, BC: tl.constexpr, BW: tl.constexpr):
    """Output row oh of BC channels of image n: for each tap (i, j), the input row it reads, shifted by
    j * DW, times the channels' weight of that tap, summed in fp32; a row or column past the input is 0."""
    pid = tl.program_id(0)
    oh = tl.program_id(1)
    cblocks = tl.cdiv(C, BC)
    n = pid // cblocks
    cc = (pid % cblocks) * BC + tl.arange(0, BC)
    ow = tl.arange(0, BW)
    live_c = cc < C
    live_w = ow < WO
    acc = tl.zeros((BC, BW), dtype=tl.float32)
    for i in range(KH):
        ih = oh * SH + i * DH - PH
        for j in range(KW):
            iw = ow * SW + j * DW - PW
            ok = live_c[:, None] & (live_w & (iw >= 0) & (iw < W))[None, :] & (ih >= 0) & (ih < H)
            xv = tl.load(x_ptr + (n * C + cc[:, None]) * (H * W) + ih * W + iw[None, :], mask=ok, other=0.0)
            wv = tl.load(w_ptr + cc * (KH * KW) + i * KW + j, mask=live_c, other=0.0)
            acc += xv.to(tl.float32) * wv.to(tl.float32)[:, None]
    acc += tl.load(b_ptr + cc, mask=live_c, other=0.0).to(tl.float32)[:, None]
    tl.store(o_ptr + (n * C + cc[:, None]) * (HO * WO) + oh * WO + ow[None, :],
             acc.to(o_ptr.dtype.element_ty), mask=live_c[:, None] & live_w[None, :])
