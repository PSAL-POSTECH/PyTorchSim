"""Calls pytorchsim.frontend.dynamo.install right after torch._dynamo is first imported."""
import importlib.abc
import importlib.util
import sys


_TARGET = "torch._dynamo"


def _install():
    from pytorchsim.frontend import dynamo

    dynamo.install()


class _DynamoFinder(importlib.abc.MetaPathFinder):
    _finding = False

    def find_spec(self, fullname, path=None, target=None):
        """torch._dynamo's own spec, its loader also running _install once the module has loaded."""
        if fullname != _TARGET or self._finding:
            return None
        self._finding = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._finding = False
        if spec is None:
            return None
        exec_module = spec.loader.exec_module

        def exec_and_install(module):
            exec_module(module)
            sys.meta_path.remove(self)
            _install()

        spec.loader.exec_module = exec_and_install
        return spec


def register_import_hook():
    if _TARGET in sys.modules:
        _install()
    else:
        sys.meta_path.insert(0, _DynamoFinder())
