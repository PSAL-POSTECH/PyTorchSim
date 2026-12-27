"""The settings the environment gives (.claude/CLAUDE.md lists them): the repository and the compiler and TOGSim
checkouts, the machine, the run modes. KVCACHE_LAYOUT is "headwise" ([B, H, S, D], a program a KV head) or
"tokenwise" (ragged pages [S, K and V of every head, D] read in place, a program a sequence)."""

import os
import sys
import yaml
import logging

from torch._inductor.runtime.cache_dir_utils import default_cache_dir

CONFIG_TORCHSIM_DIR = os.environ.get('TORCHSIM_DIR', default='/workspace/PyTorchSim')
CONFIG_QEMU_JOBS = os.environ.get("TORCHSIM_QEMU_JOBS", "").strip()
CONFIG_KVCACHE_LAYOUT = os.environ.get("TORCHSIM_KVCACHE_LAYOUT", "headwise").strip() or "headwise"
if CONFIG_KVCACHE_LAYOUT not in ("headwise", "tokenwise"):
    raise ValueError(f"TORCHSIM_KVCACHE_LAYOUT={CONFIG_KVCACHE_LAYOUT!r}: headwise or tokenwise")
CONFIG_TORCHSIM_COMPILE_DIR = os.environ.get(
    "TORCHSIM_COMPILE_DIR", default=os.path.join(CONFIG_TORCHSIM_DIR, "pytorchsim-triton-compiler"))
CONFIG_TORCHSIM_COMPILE_PYTHON = os.environ.get("TORCHSIM_COMPILE_PYTHON", default=sys.executable)


def _togsim_dir():
    """The TOGSim repository root: TOGSIM_DIR, else the checkout the compiler carries as third_party/TOGSim."""
    return os.environ.get("TOGSIM_DIR") or os.path.join(
        CONFIG_TORCHSIM_COMPILE_DIR, "third_party", "TOGSim")


CONFIG_TOGSIM_DIR = _togsim_dir()
CONFIG_TOGSIM_CONFIG_DIR = os.path.join(CONFIG_TOGSIM_DIR, "configs")


def get_dump_path():
    """TORCHSIM_DUMP_PATH (default $TORCHSIM_DIR/outputs), read on every call; it never moves Inductor's cache dir."""
    return os.environ.get("TORCHSIM_DUMP_PATH", default=os.path.join(CONFIG_TORCHSIM_DIR, "outputs"))


def _set_inductor_cache_dir():
    """Inductor's cache dir under the dump path, once at import, unless the user set it: Inductor reads it at every
    lookup and save, so moving it mid-compile saves a graph where no later lookup looks."""
    said = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if said is None or os.path.abspath(said) == os.path.abspath(default_cache_dir()):
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(get_dump_path(), ".torchinductor")


_set_inductor_cache_dir()


RUN_SETTINGS = {
    "pytorchsim_functional_mode": ("TORCHSIM_FUNCTIONAL_MODE", 1, int),
    "pytorchsim_functional_device": ("TORCHSIM_FUNCTIONAL_DEVICE", "qemu", str),
    "pytorchsim_timing_mode": ("TORCHSIM_TIMING_MODE", 0, int),
    "codegen_mapping_strategy": ("TORCHSIM_CODEGEN_MAPPING_STRATEGY", "heuristic", str),
    "codegen_autotune_template_topk": ("TORCHSIM_CODEGEN_AUTOTUNE_TEMPLATE_TOPK", 4, int),
}

MAPPING_STRATEGIES = ("heuristic", "autotune")

FUNCTIONAL_DEVICES = ("qemu", "host", "spike")

_machine_file_cache = {}


def _machine_file():
    """(the machine file TORCHSIM_TARGET names, decoded; its path), read again when the file changes."""
    from pytorchsim.backend import compiler_bridge
    path = compiler_bridge.target().file
    mtime = os.path.getmtime(path)
    got = _machine_file_cache.get(path)
    if got is None or got[0] != mtime:
        with open(path) as f:
            got = (mtime, yaml.safe_load(f) or {})
        _machine_file_cache[path] = got
    return got[1], path


def machine_settings():
    """({run setting: value}, path) of the machine file TORCHSIM_TARGET names: a run setting is its
    environment variable, else this key, else its default. The compiler and TOGSim read no such key."""
    raw, path = _machine_file()
    return {k: raw[k] for k in RUN_SETTINGS if raw.get(k) is not None}, path


def machine_cores():
    """The machine's cores, TOGSim's num_cores key (1 when unsaid): the programs one kernel's grid may have."""
    return int(_machine_file()[0].get("num_cores", 1))


def machine_dram_bandwidth():
    """The machine's peak DRAM bytes a second, as TOGSim reads it from the Ramulator file the machine file names: the
    transfer rate (timing[0], MT/s) by the width of every channel, each of an HBM's holding its pseudo channels."""
    raw, path = _machine_file()
    with open(os.path.join(os.path.dirname(path), raw["ramulator_config_path"])) as f:
        dram = yaml.safe_load(f)["memory_system"]["controllers"][0]["dram"]
    channels = raw["dram_channels"] * (dram["org"]["count"][1] if dram["impl"] in ("HBM2", "HBM3") else 1)
    return dram["timing"][0] * 1e6 * dram["channel_width"] / 8 * channels


def run_setting_source(name):
    """Where a run setting's value comes from: "env", "machine" or "default"."""
    env = RUN_SETTINGS[name][0]
    if os.environ.get(env, "") != "":
        return "env"
    return "machine" if name in machine_settings()[0] else "default"


def _run_setting(name):
    env, default, kind = RUN_SETTINGS[name]
    source = run_setting_source(name)
    if source == "env":
        return kind(os.environ[env])
    if source == "machine":
        return kind(machine_settings()[0][name])
    return default


def _mapping_strategy():
    """How a template's tile is chosen: "heuristic", the first tile; "autotune", the top k timed on TOGSim."""
    got = _run_setting("codegen_mapping_strategy")
    if got not in MAPPING_STRATEGIES:
        raise ValueError(f"codegen_mapping_strategy {got!r} ({run_setting_source('codegen_mapping_strategy')}) "
                         f"is none of {', '.join(MAPPING_STRATEGIES)}")
    return got


def _functional_device():
    """What runs a launch's values: "qemu" (the default), "host" (the kernel's native build, functional only: it
    has no TOG, so timing mode refuses it) or "spike" (Spike and pk, on the ELF QEMU runs)."""
    got = _run_setting("pytorchsim_functional_device")
    if got not in FUNCTIONAL_DEVICES:
        raise ValueError(f"pytorchsim_functional_device {got!r} ({run_setting_source('pytorchsim_functional_device')}) "
                         f"is none of {', '.join(FUNCTIONAL_DEVICES)}")
    if got == "host" and _run_setting("pytorchsim_timing_mode"):
        raise ValueError("pytorchsim_functional_device host is functional only, as the host build has no TOG for "
                         "TOGSim: run it with pytorchsim_timing_mode 0 (TORCHSIM_TIMING_MODE=0)")
    return got


def __getattr__(name):
    """The settings read on each access: TORCHSIM_TARGET names a TOGSim machine file
    ($TOGSIM_DIR/configs/<name>.yml) or a path to one, which the compiler compiles for and TOGSim times on."""
    if name == "CONFIG_TORCHSIM_TARGET":
        return os.environ.get("TORCHSIM_TARGET") or "tpuv6e"
    if name == "CONFIG_MACHINE":
        from pytorchsim.backend import compiler_bridge
        return compiler_bridge.target()
    if name == "CONFIG_MACHINE_FILE":
        from pytorchsim.backend import compiler_bridge
        return compiler_bridge.target().file

    if name == "codegen_mapping_strategy":
        return _mapping_strategy()
    if name == "pytorchsim_functional_device":
        return _functional_device()
    if name in RUN_SETTINGS:
        return _run_setting(name)

    if name == "CONFIG_TOGSIM_DEBUG_LEVEL":
        return os.environ.get("TOGSIM_DEBUG_LEVEL", "")
    if name == "CONFIG_TORCHSIM_LOG_PATH":
        return os.environ.get('TORCHSIM_LOG_PATH', default = os.path.join(CONFIG_TORCHSIM_DIR, "togsim_results"))

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

CONFIG_DEBUG_MODE = int(os.environ.get('TORCHSIM_DEBUG_MODE', default=0))


def togsim_simulator(togsim_dir=None):
    """The Simulator a TOGSim checkout builds in its own tree; CONFIG_TOGSIM_DIR's unless another is named."""
    return os.path.join(togsim_dir or CONFIG_TOGSIM_DIR, "build", "bin", "Simulator")


def setup_logger(name=None, level=None):
    """The logger `name` (the calling module's by default), formatted alike across modules, at `level` (DEBUG in
    debug mode, else INFO); its own handler prints, so a parent's does not repeat it."""
    if name is None:
        import inspect
        frame = inspect.currentframe().f_back
        name = frame.f_globals.get('__name__', 'PyTorchSim')

    name = name.lower()
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt='[%(asctime)s.%(msecs)03d] [%(levelname)s] [%(name)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False

        if level is None:
            level = logging.DEBUG if CONFIG_DEBUG_MODE else logging.INFO
        logger.setLevel(level)

    return logger