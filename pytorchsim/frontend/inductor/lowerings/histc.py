"""histc on the npu: aten.histc, which Inductor leaves to aten on the CPU (lowering.py:3818), counted on the
device, each value's bin compared with every bin and the hits summed."""

import torch

from pytorchsim.frontend.inductor.lowering import Decline, NpuLowering


class Histc(NpuLowering):
    name = "histc"
    ops = (torch.ops.aten.histc.default,)

    def arguments(self, op, x, bins=100, min=0, max=0):
        """(x, bins, min, max) with aten's defaults."""
        return x, int(bins), min, max

    def plan(self, x, bins, lo, hi):
        """Taken, but for a floating input with min == max: its range comes from its values, and aten
        refuses a range that is not finite, which ops on the device cannot refuse."""
        if lo == hi and x.is_floating_point():
            return Decline("min == max over a floating input")
        return {}

    def impl(self, plan, x, bins, lo, hi):
        """aten's histc: bin (x - lo) * bins / (hi - lo), integral in int64 and floating in x's dtype, the
        top edge in the last bin, outside [lo, hi] dropped; lo == hi takes x's range, widened by 1 if one."""
        integral = not x.is_floating_point()
        flat = x.reshape(-1).to(torch.int64 if integral else x.dtype)
        if lo == hi and x.numel():
            lo, hi = flat.amin(0), flat.amax(0)
            one = lo == hi
            lo, hi = torch.where(one, lo - 1, lo), torch.where(one, hi + 1, hi)
        else:
            if lo == hi:
                lo, hi = lo - 1, hi + 1
            if integral:
                lo, hi = int(lo), int(hi)
            if hi <= lo:
                raise RuntimeError(f"torch.histc: max must be larger than min (min {lo}, max {hi})")
        scaled = (flat - lo) * bins
        if integral:
            pos = torch.div(scaled, hi - lo, rounding_mode="floor")
        else:
            pos = (scaled / (hi - lo)).to(torch.int64)
        pos = pos.clamp_max(bins - 1)
        inside = (flat >= lo) & (flat <= hi)
        seats = torch.arange(bins, dtype=torch.int64, device=x.device)
        hits = (pos.reshape(-1, 1) == seats.reshape(1, -1)) & inside.reshape(-1, 1)
        return hits.sum(0).to(x.dtype)


HISTC = Histc()
