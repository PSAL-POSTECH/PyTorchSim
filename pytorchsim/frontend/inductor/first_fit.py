"""A generated kernel offered at several block sizes, each a source of its own (a reduction over more than its block
loops, one within it does not), and built at the first the scratchpad holds."""

from torch._inductor.codecache import _load_triton_kernel_from_source
from torch._inductor.runtime.triton_heuristics import CachingAutotuner, NoTritonConfigsError

from pytorchsim import config

logger = config.setup_logger()

#: What a CachingAutotuner holds of its launch and not of its source.
_LAUNCH_STATE = ("lock", "_reload_kernel", "compile_id", "is_backward")


def source(kernel_name, sources):
    """The module Inductor compiles for `sources`, largest blocks first: the source itself when there is one.
    Inductor writes it inside ''' and submits it as it stands, so it may hold no backslash."""
    if len(sources) == 1:
        return sources[0]
    assert not any("\\" in s or '"""' in s for s in sources), sources
    texts = "".join(f'"""{s}""",\n' for s in sources)
    return (f"from pytorchsim.frontend.inductor.first_fit import FirstFit\n"
            f"{kernel_name} = FirstFit('{kernel_name}', [\n{texts}])\n")


class FirstFit(CachingAutotuner):
    """Upstream's autotuner of the first source; where every config of it is out of resources, of the next one,
    in the process that compiles it. What launches is the autotuner of the source that fit."""

    def __init__(self, kernel_name, sources):
        self.kernel_name = kernel_name
        self._take(sources)

    def _take(self, sources):
        tuner = _load_triton_kernel_from_source(self.kernel_name, sources[0])
        kept = {k: self.__dict__[k] for k in _LAUNCH_STATE if k in self.__dict__}
        self.__dict__.update({**tuner.__dict__, **kept})
        self.smaller = sources[1:]

    def _precompile_worker(self):
        while True:
            try:
                return super()._precompile_worker()
            except NoTritonConfigsError as e:
                if not self.smaller:
                    raise
                logger.info("[first_fit] %s, blocks %s: %s; the next smaller blocks", self.kernel_name,
                            [c.kwargs for c in self.configs], e)
                self._take(self.smaller)
