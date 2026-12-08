"""histc as aten ops on npu, where Inductor would send it to aten on the CPU."""

import torch

aten = torch.ops.aten


def histc(self, bins=100, min=0, max=0):
    """aten's histc as ops on the device: each value's bin compared with every bin, the hits summed. A float
    with min == max stays whole: aten refuses a non-finite range, ops cannot. An integer is int32 unless
    (max - min) * bins can overflow it, it is wider, or its range is the data's: then int64."""
    integral = not self.is_floating_point()
    if min == max and not integral:
        return NotImplemented
    bins = int(bins)
    wide = integral and (self.element_size() > 4 or min == max or not -(2**31) <= min <= max < 2**31
                         or (max - min) * bins >= 2**31)
    flat = self.reshape(-1).to(torch.int64 if wide else torch.int32 if integral else self.dtype)
    lo, hi = _bin_range(flat, min, max, integral)
    return _count_per_bin(flat, lo, hi, bins, integral).to(self.dtype)


def _bin_range(flat, lo, hi, integral):
    """The range [lo, hi] to count over, by aten's rules. Taken from the data it comes back as tensors, so no
    value has to leave the device; given by the caller it stays as Python numbers and is checked here: a point
    is widened by one, an integer range is cast to int, and hi <= lo raises."""
    if lo == hi and flat.numel():
        lo, hi = flat.amin(0), flat.amax(0)
        one = lo == hi
        return torch.where(one, lo - 1, lo), torch.where(one, hi + 1, hi)
    if lo == hi:
        lo, hi = lo - 1, hi + 1
    if integral:
        lo, hi = int(lo), int(hi)
    if hi <= lo:
        raise RuntimeError(f"torch.histc: max must be larger than min (min {lo}, max {hi})")
    return lo, hi


def _count_per_bin(flat, lo, hi, bins, integral):
    """How many values of flat fall in each of bins equal-width bins over [lo, hi], by int32 bins and seats.
    Values outside the range, and NaN, are not counted; a value equal to hi goes in the last bin. Integers
    take the floor of an exact division, floats aten's formula."""
    scaled = (flat - lo) * bins
    if integral:
        pos = torch.div(scaled, hi - lo, rounding_mode="floor").to(torch.int32)
    else:
        pos = (scaled / (hi - lo)).to(torch.int32)
    pos = pos.clamp_max(bins - 1)
    inside = (flat >= lo) & (flat <= hi)
    seats = torch.arange(bins, dtype=torch.int32, device=flat.device)
    hits = (pos.reshape(-1, 1) == seats.reshape(1, -1)) & inside.reshape(-1, 1)
    return hits.sum(0)


DECOMPOSITIONS = {aten.histc.default: histc}
