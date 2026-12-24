// A tensor of a kernel launched later, read whole from DRAM into the scratchpad: one work-item, one load of its
// elements in their order, and the wait for the last of them. Shape: its elements, their bits, the vector lanes.
#include "togsim.hpp"
using namespace togsim;

struct CopyAhead : Tog<CopyAhead> {
  struct Of {
    int64_t elements, bits;
  };

  void entry(Kernel& k) const {
    const auto [elements, bits, lanes] = shape<3>(k, {.kernel = "copy_ahead", .names = "elements bits lanes", .example = {1, 16, 1}});
    dispatch<&CopyAhead::read>(k, {.spad = (elements * bits / 8 + lanes - 1) / lanes, .args = Of{elements, bits}});
  }

  void read(Item& w, const Of& of) const {
    Semaphore whole = semaphore(w);
    load(w, {.src = {.ptr = 0, .type = {(int32_t)of.bits, 0}, .offset = 0, .dims = {of.elements}, .strides = {1}}, .sem = whole});
    wait(w, {.sem = whole});
  }
};
