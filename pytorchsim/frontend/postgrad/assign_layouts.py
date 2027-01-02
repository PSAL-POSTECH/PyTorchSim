"""The post-grad pass assign_layouts: the slot each tensor of an npu graph takes in the scratchpad, and a copy of its
own kernel wherever a reader wants another, as XLA assigns layouts before it fuses (the compiler's
contract.layout_assignment holds the rules; here a graph is told to it). A convolution's kernel lays its own result."""



from pytorchsim.frontend.decomposition import made_once  # noqa: F401

SLOT = "npu_slot"
