"""torchsim.made_once: a value written to a buffer of its own, which its readers read instead of making it again."""

import torch

_lib = torch.library.Library("torchsim", "FRAGMENT")
_lib.define("made_once(Tensor self) -> Tensor", tags=torch.Tag.pt2_compliant_tag)
torch.library.impl("torchsim::made_once", "CompositeExplicitAutograd", lib=_lib)(torch.clone)
torch.library.register_fake("torchsim::made_once", lib=_lib)(torch.clone)


def install():
    """Lower torchsim.made_once: its input written to a buffer, which its readers read; a view in its own shape, where
    its realize would write, or keep, what it views."""
    from torch._inductor.ir import BaseView
    from torch._inductor.lowering import clone, lowerings, register_lowering

    if torch.ops.torchsim.made_once.default in lowerings:
        return

    @register_lowering(torch.ops.torchsim.made_once.default, type_promotion_kind=None)
    def made_once(x):
        if isinstance(x.data, BaseView):
            x = clone(x)
        x.realize()
        return x
