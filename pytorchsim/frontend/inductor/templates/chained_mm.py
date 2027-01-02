"""Two matmuls in one kernel, the first the A of the second (an MLP's up and down projections) with the loops between
them, where XLA fuses both: `fuse`, which runs behind Inductor's fusion, asks matmul_fusion.py; `fit` gives the kernel
the template that makes A inside the loop over K, in the window XLA takes for the pair."""


from torch._inductor.custom_graph_pass import CustomSchedulerPass


class FuseChained(CustomSchedulerPass):
    """`fuse`, as Inductor's pass behind its fusion."""
