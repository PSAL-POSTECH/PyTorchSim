"""What can watch a launch: a callback per user-defined Triton kernel, at every launch, with every
launch's inputs, and at every call Inductor leaves to aten (the generated wrapper's torchsim_extern)."""

_USER_KERNEL_NAMES = {}
_EVERY_LAUNCH = []
_EVERY_LAUNCH_INPUTS = []
_EVERY_EXTERN = []
_CALL_NAMES = []


def user_kernel_id(kernel):
    """A user-defined Triton kernel's name in its launch meta: its module and qualified name."""
    return f"{kernel.__module__}.{kernel.__qualname__}"


def user_kernel_of(kernel_name):
    """The id of the user-defined Triton kernel that compiled as `kernel_name`, or None."""
    return _USER_KERNEL_NAMES.get(kernel_name)


def name_user_kernel(kernel_name, kernel):
    """Record that `kernel_name` is the compile of the user-defined Triton kernel `kernel`."""
    _USER_KERNEL_NAMES[kernel_name] = user_kernel_id(kernel)


def observe_every_launch(callback):
    """Call `callback(launcher)` at every launch of any kernel."""
    _EVERY_LAUNCH.append(callback)


def observe_every_launch_inputs(callback):
    """Call `callback(launcher, args)` at every launch of any kernel, before it runs: `args` are the
    launch's own arguments, the tensors holding what the kernel will read."""
    _EVERY_LAUNCH_INPUTS.append(callback)


def observe_every_extern(callback):
    """Call `callback(call)` at every call Inductor leaves to aten (an extern kernel or a fallback):
    `call` is its op, e.g. "aten.sort.stable". It runs as aten does, not on the simulator."""
    _EVERY_EXTERN.append(callback)


def torchsim_extern(call):
    """The generated wrapper's note before an extern call; see observe_every_extern."""
    for callback in _EVERY_EXTERN:
        callback(call)


def torchsim_call(names):
    """The generated wrapper's note before a Triton kernel's call: the buffer each argument is, taken by the
    launch that follows it (a kernel's variable in the wrapper is not the name its binary carries)."""
    _CALL_NAMES[:] = [names]


def take_call_names(count):
    """The buffer names of the first `count` arguments the wrapper noted for this launch, once (a template's
    call also lists its grid), or None when it noted none (a launch made while Inductor benchmarks)."""
    names = _CALL_NAMES.pop() if _CALL_NAMES else None
    return names[:count] if names is not None and len(names) >= count else None


def notify_launch(launcher, args):
    """Call, before `launcher` runs, every launch's observer and every launch's with its inputs."""
    for callback in _EVERY_LAUNCH:
        callback(launcher)
    for callback in _EVERY_LAUNCH_INPUTS:
        callback(launcher, args)
