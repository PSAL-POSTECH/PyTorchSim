# CLAUDE.md — PyTorchSim

A map for development sessions; user-facing docs are `README.md`.

## What this repo is

PyTorchSim simulates an NPU under `torch.compile`. The `npu` device (PrivateUse1, `device/`) takes the graph,
PyTorchSim's frontend (`pytorchsim/frontend/`) plugs npu into Dynamo, AOTAutograd and Inductor, and
PyTorchSim-Triton-Backend (the compiler, a separate repository pinned in `third_party/`) lowers each Triton
kernel to a RISC-V ELF and a tile-operation graph (TOG). A launch then runs on QEMU (values) and, with
`TORCHSIM_TIMING_MODE=1`, gem5 (tile cycles) and TOGSim (the machine's timeline).

## State of the frontend

The PyTorch side runs on torch 2.15: the device and its DeviceInterface, the pre-grad pass, the preserved ops and
npu's own decompositions, the post-grad passes (npu's `device_custom_pass`), the extern refusal, the ops npu lowers
itself, the configs its mm and conv templates are offered and the choice among mm's tiles, the scheduling and
generated kernel (`NpuScheduling`, `NpuKernel`; `NpuWrapperCodegen`), and the path from a compiled graph to a run:
each generated, template and `wrap_triton` kernel's spec to the compiler, with the buffers its graph keeps on chip,
the launcher, and a TOGSim session (`torch.npu.TOGSimulator`). A generated kernel takes one fixed block per axis:
nothing chooses among its blocks.

## From a compiled graph to a run

A kernel reaches the compiler through Inductor's own channel, `triton_meta["backend_options"]`, which
`CachingAutotuner` merges into `triton.compile`'s options. `inductor/backend_options.py` builds them while the graph
is live: `pytorchsim_spec` (JSON: each tensor's role, dtype and storage span, the grid, `grid_rule`, the launch
axes, the scalars and `on_chip`), `pytorchsim_tog` (timing mode) and `pytorchsim_target` (the
machine file).

- **Generated kernel.** `NpuKernel.inductor_meta_per_kernel`, at the call upstream makes once `triton_meta` is set:
  its fixed grid over `x`, `grid_rule` false (a program starts at its piece of the split, not at `pid * block`).
- **Template kernel** (mm, bmm, addmm, baddbmm, conv). `NpuScheduling._codegen_single_template` presets the kernel's
  `triton_meta` with a `TemplateMeta`, which adds the options when `jit_lines` updates it, the fused epilogue's
  and prologue's arguments known: the template's own grid over `z`, `y`, `x`, `grid_rule` true. Its programs are
  the template's blocks, not a core's work each.
- **User kernel** (a `wrap_triton` launch: the ops npu lowers itself, a model's own kernel).
  `NpuWrapperCodegen.define_user_defined_triton_kernel` adds the options to the launch kwargs upstream filters into
  `backend_options`: a tensor the launch writes (upstream's `arg_accesses`) inout, else in; the launch's grid over
  `z`, `y`, `x` (the largest of its configs'), `grid_rule` true; its integer scalars. A kernel in a subgraph's
  wrapper (upstream's) has none.
- **Launch.** `inductor.install()` registers `pytorchsim.backend.launcher.run_launch` with the compiler's Triton
  driver; the wrapper's `kernel.run(...)` ends there: the functional device (QEMU by default), then (timing mode)
  gem5 tile cycles and TOGSim.
  A launch's npu tensors sit in simulated DRAM where the device allocated their storage (`torch.npu.sim_address`).
- **Session.** Inside `with torch.npu.TOGSimulator()` one TOGSim process times the whole block: each timed launch
  is queued on it (`torch.npu.launch_kernel`, at `torch.npu.launch_context`'s stream and timestamp), and the block
  prints `[TOGSim] session simulated: N cycles, K launches` when it closes. Outside one, each launch runs TOGSim alone.
- **Launch record.** `NpuWrapperCodegen` writes `name_launch({parameter: buffer})` before each Triton kernel's call
  (the buffer of an inline view is its base's); the launch takes it, and its `launch.json` names each argument.
  A timed launch also leaves its kernel's `meta.json` once (each tensor's sizes and buffer), which npuwattch reads.
- **Graph-level memory.** `inductor/graph_memory.py` plans, once per graph from the
  scheduler's final nodes, which buffers one npu kernel writes and later ones read stay in the scratchpad (XLA's
  memory space assignment): taken by saved DMAs over interval length while the lane bytes held at every kernel fit
  the compiler's resident budget (`contract/scratchpad.resident_lane_bytes`, `resident_budget`). Readers state such
  a buffer in `on_chip`, and its producer too unless a reader moves DRAM (an extern call, a `wrap_triton` kernel,
  another device) or the graph returns it; the TOG moves none of it, the binary still does. A choice benchmarked
  while lowering states none.
- **Inputs read ahead.** In timing mode the same plan copies a graph's inputs (its weights) into what is left of the
  budget, `KERNELS_AHEAD` kernels before their first reader, which states them in `on_chip`: the wrapper calls
  `simulator/timing/copy_ahead.start` before that kernel, a tile graph that only loads, sent to TOGSim as
  `LAUNCH_KERNEL_ASYNC` to run beside the kernels after it, and the reader's launch waits for it (`JOIN_KERNEL`). Only
  where the Simulator lists those commands (`togsim.takes`, `Simulator --commands`: TOGSim 2.3.0 on); with any other,
  inputs stay in DRAM.
- **Laid-out weights.** `inductor/weight_layout.py` compiles an inference graph over channels-last copies of its
  convolutions' weights, made on the host at the first call and outside simulated time, again where a weight changed.

A kernel with no fixed grid (a split scan) carries no spec and stops at its launch. The options are part of the
generated source, so `NPUChoices.uuid` (Inductor's cache key) states the machine file, its contents and the timing
mode.

## Template tiles: upstream's selection, timed on TOGSim

`templates/mm.py` offers mm, bmm, addmm and baddbmm this machine's `gemm_tiles`, cheapest first: the first only
(`codegen_mapping_strategy` `heuristic`, the default, and in functional mode), or the top
`codegen_autotune_template_topk` when the strategy is `autotune` in timing mode. With one choice upstream's
`AlgorithmSelectorCache` returns it uncompiled; with several it compiles each, drops what does not compile, times
the rest and builds the fastest. Upstream's conv template keeps its first tile (upstream's conv lowering never asks the
heuristic's `get_extra_kwargs`, so a conv choice would have no spec).

`templates/offer.py` puts npu's own templates where Inductor lowers the op, each leaving what it has no tile for to
upstream: `conv_channels_last.py` (a channels-last conv2d, a kernel row's taps in one load), `conv_columns.py` (a
conv2d of few channels, several output columns a dot row) and `max_pool.py`. In timing mode a conv tile of part of
an image's rows is offered only where the compiler states `TOG_MASKED_ROWS` (`common.tog_takes_masked_rows`): any other
builds no tile graph for it.

- **A choice's spec.** A choice is compiled before its final kernel exists, so `get_extra_kwargs` gives every
  choice the same `backend_options` (`backend_options.options`): the inputs' and output's spans, the largest grid of
  the offered tiles. The kernel built from the pick gets its own through `TemplateMeta`.
- **Timing.** `launcher.install()` registers `launcher.benchmark` with `register_benchmarker("npu", ...)`; it calls
  the choice once, and `run_launch` then simulates it alone (`launcher._measure`: `timing.run` as a
  benchmark; no functional run, never queued on an open session, TOGSim's results left in the launch directory, not in
  `togsim_results/` or npuwattch, and the names
  `name_launch` left stay for the real launch), its cycles returned as Inductor's ms. A launch that does not
  simulate is inf.
- **Settings.** `benchmark_template_fusion = False` (`inductor/__init__.py`, process-wide): the tile is picked at
  lowering, and fusion follows `can_fuse`. `NPUDeviceInterface` answers `get_raw_stream` (0), `synchronize`
  (`torch.npu.synchronize`: the open session's device sync, else nothing to wait for), and `get_cache_system_info`
  (the machine file's digest), so upstream's autotune cache, kept per system hash, does not hand one machine's
  timings to another; `NPUChoices.uuid` adds the strategy and top k. The system hash is computed once a process:
  it holds npu's digest only if nothing asked it before npu registered at the first compile (creating Inductor's
  `AlgorithmSelectorCache`, e.g. `add_feedback_saver`, asks it).
- A pick minimises TOGSim cycles, which can move a kernel off the tile the TPU ran; `heuristic` keeps functional
  and timed runs on the same kernels.

## Generated kernels: a program is a core's work

`NpuScheduling.create_kernel_choices` plans each kernel Inductor generates, as one fixed config a source (no autotune):

- **Split.** The grid is `(programs, 1, 1)`, programs at most the machine's cores (the device's
  `multi_processor_count` in Inductor's `DeviceProperties`, the machine file's `num_cores`). Pointwise axes are
  split outermost first: an axis takes `min(len, cores left)` programs in pieces of `cdiv(len, programs)`.
  Reduction axes and axes of unknown length are not split.
- **Blocks.** Every axis keeps one block, as PTB places it: the lanes on the outermost axis of length (or piece)
  above one, the axes outside it 1. A lane holds `spad_budget` over the bytes an element of each of the kernel's
  buffers takes. The axes inside the lane axis fill one lane innermost-out: the next power of two over the axis
  while it holds them, else the largest power of two left, and the axis loops inside the program. The lane axis
  takes what is left of a lane times `vector_lanes`; every block is within Triton's `TRITON_MAX_TENSOR_NUMEL`.
  A reduction is persistent when its axes fit whole.
- **Smaller blocks.** The buffers the compiler adds (a scan's, a cast's) are not in that count, so a kernel can
  overflow. Its source is also generated at the blocks of half a lane, a quarter, and so on (`block_plans`), and
  `inductor/first_fit.py` builds the first that fits, in the process that compiles it. They are sources, not
  configs: a reduction over more than its block loops, one within it does not. Only an overflow moves on.
- **Kernel.** `NpuKernel` decodes `tl.program_id(0)` into each split axis' offset in the kernel's header; an
  address is a sum of axis indices times strides, no `//` or `%`. A block over its piece is masked.
- **Fusion.** `NpuScheduling.can_fuse` adds to upstream's rule: one node's merged ranges must be axes every other
  node's ranges take one each, else the nodes stay separate kernels.

Process-wide Inductor settings behind it: `triton.prefer_nd_tiling`, `max_tiles = 3`, `tile_reductions` (set in
`inductor/scheduling.py`), mix-order, cooperative and nested reductions off. npu has no foreach kernel (`BackendFeature.FOREACH`
is dropped): its programs are every tensor's blocks side by side. `is_big_gpu` is patched to answer True on npu.

## Every op runs on the NPU

Work that runs on the host is absent from the TOG, so it is timed at zero and the functional device never checks it; a model
with such an op has not run on this NPU. On npu an extern call (an op Inductor would hand to aten) is refused
while lowering (`pytorchsim/frontend/inductor/extern.py`, `ExternOnNpu`), so it cannot pass silently. The fix
is an `NpuLowering` in `pytorchsim/frontend/inductor/triton_kernels/`: a Triton kernel of its own launched through
`wrap_triton`, or aten ops Inductor lowers, with `npu_fallback()` for what the kernel declines. Never let an op
reach the CPU to make a test pass; if one cannot be removed, say so and name it.

## Repo layout

| Path | Purpose |
|---|---|
| `device/` | The `npu` device: torch_openreg of PyTorch 2.15 (C++ backend, `torch_openreg/` Python package), installed with `pip install -e device`. `torch_openreg/openreg/__init__.py` holds `_inductor_backend_init`, Inductor's hook into the frontend, and what the simulator asks of the device: `sim_address` and `sim_address_alignment` (a storage's range in simulated DRAM, `SimDram` in `third_party/openreg/csrc/memory.cpp`), `torch.npu`'s TOGSim session (`TOGSimulator`, `launch_kernel`, `launch_context`, `launch_model`, `get_tog_simulator` / `set_tog_simulator`, `synchronize`) is `pytorchsim/simulator/timing/session.py`'s, imported at first use |
| `pytorchsim/frontend/` | One package per layer npu plugs into; `install()` applies them in order (the floor `__init__.py` holds only `install()`, `append_pass`, `GraphPasses` and `GraphModulePasses`): `dynamo/` (`device_interface.py`, npu's DeviceInterface: a core is a multiprocessor), `pregrad/` (one file per pass before AOTAutograd), `decomposition/` (`preserved.py`, the ops npu preserves; `histc.py`, `zero_size_matmul.py`, `batch_norm.py` and `row_matmul.py`, the decompositions only npu has), `postgrad/` (one file per pass after it, run as npu's `device_custom_pass`: `complex_to_real.py`, `should_reinplace_scatter.py`), `inductor/` (`scheduling.py`, the `register_backend_for_device` call and `NpuScheduling`; `kernel.py`, `NpuKernel`; `wrapper.py`, `NpuWrapperCodegen`; `backend_options.py`, the spec and options a kernel hands the compiler; `graph_memory.py`, the buffers a graph keeps on chip between kernels; `extern.py`; `lowering.py`, `NpuLowering` and `Decline`; `triton_kernels/`, one module per op family: attention headwise and tokenwise, sort, topk, grouped_mm, depthwise conv; `templates/`, the configs the mm and conv templates are offered: `mm.py`, `conv.py`, and npu's own conv and max pool templates; `weight_layout.py`, an inference graph's conv weights laid out once; `gemm_tiles.py`, the mm tiles this machine takes) |
| `pytorchsim/backend/` | Building and launching a kernel: `compiler_bridge.py` (the compiler's contract modules, the target machine), `launcher.py` (the runner PTB's Triton driver launches through, its `name_launch`, and npu's benchmarker) |
| `pytorchsim/simulator/` | What runs a kernel object: `functional/` (the functional devices QEMU, host and Spike, `.raw` tensors, the TOGSim input files from the run's records, replay), `timing/` (gem5 tile tables, TOGSim and its session, NPUWattch counters), `placement.py` (where a launch's tensors sit in simulated DRAM), `wallclock.py` (where the run's time went) |
| `pytorchsim/contract.py`, `config.py` | What the stages share (the kernel workdir and its launch directories); the settings reader |
| `tests/` | `ops/<family>/`, `models/<name>/`, `system/`; `scripts/ci/triton_route_passing.txt` lists which pass |
| `scripts/` | `build_from_source.sh`, `util_viewer.py`, `trace_timeline.py`, `clear_codegen_cache.sh`, `setup_worktree.sh`; `ci/` for the workflows |
| `docker/`, `third_party/` | CI images (`Dockerfile.base`, `Dockerfile`); version pins (the compiler commit, which also pins TOGSim) |
| `experiments/` | Paper reproduction scripts and the TPU validation runner |

## Settings

Read in `pytorchsim/config.py` unless noted:

| Var | Default | Purpose |
|---|---|---|
| `TORCHSIM_DIR` | `/workspace/PyTorchSim` | repo root |
| `TORCHSIM_TARGET` | `tpuv6e` | the machine: a name under `$TOGSIM_DIR/configs` or a YAML path; the compiler and TOGSim both read it |
| `TORCHSIM_TIMING_MODE` | `0` | `1` times each launch on gem5 + TOGSim |
| `TORCHSIM_FUNCTIONAL_MODE` | `1` | `0` skips the functional device (outputs are not computed) |
| `TORCHSIM_FUNCTIONAL_DEVICE` | `qemu` | what computes the values: `qemu`; `host`, the kernel's native build (the Triton option `pytorchsim_lowering=host`; functional only, an error with `TORCHSIM_TIMING_MODE=1`); `spike`, Spike and pk on the ELF QEMU runs. No fallback between them |
| `TORCHSIM_CODEGEN_MAPPING_STRATEGY` | `heuristic` | a template's tile: `heuristic` the first; `autotune` the top k timed on TOGSim (timing mode) |
| `TORCHSIM_CODEGEN_AUTOTUNE_TEMPLATE_TOPK` | `4` | the tiles `autotune` offers |
| `TORCHSIM_KVCACHE_LAYOUT` | `headwise` | `tokenwise` takes the tokenwise decode attention kernel |
| `TORCHSIM_DUMP_PATH` | `$TORCHSIM_DIR/outputs` | per-kernel workdirs; Inductor's cache (`.torchinductor`) when `TORCHINDUCTOR_CACHE_DIR` is unset, fixed at import |
| `TORCHSIM_LOG_PATH` | `$TORCHSIM_DIR/togsim_results` | TOGSim results, logs and traces |
| `TORCHSIM_RUNTIME_DIR` | unset | node-local directory for launch tensors (`contract.runtime_dir`) |
| `TORCHSIM_QEMU_JOBS` | unset | QEMU or Spike processes a launch's grid is split across |
| `TORCHSIM_DEBUG_MODE` | `0` | DEBUG log level |
| `TORCHSIM_COMPILE_DIR`, `TORCHSIM_COMPILE_PYTHON` | compiler checkout, `sys.executable` | the compiler and its interpreter |
| `TOGSIM_DIR`, `TOGSIM_DEBUG_LEVEL` | the compiler's `third_party/TOGSim`, unset | TOGSim's checkout; its `--log_level` |
| `TORCHSIM_NPUWATTCH` | `0` | `1` writes NPUWattch counters beside the TOGSim results (`simulator/timing/npuwattch.py`) |
| `TORCHSIM_BREAKDOWN` | `0` | `1` reports where the run's wall clock went (`simulator/wallclock.py`) |
| `TORCHSIM_TRITON_REPLAY` | `0` | `1` returns a saved run's outputs instead of running the functional device (`simulator/functional`) |

`COPROCESSOR_ENV_ROOT` (default `/opt/coprocessor-env`) is the compiler's: where it finds the RISC-V toolchain,
QEMU, gem5 and, for the Spike device, Spike and pk.

## Tests and CI

`.github/workflows/docker-image.yml` builds the base image from the compiler's published image at the pin
(`docker/Dockerfile.base`) and runs `pytorchsim_test.yml`, a matrix of test files mirrored by hand from
`scripts/ci/triton_route_passing.txt`. `pytorchsim_triton_backend.yml` runs when the compiler pin moves: the
compiler's smoke kernels and the coverage sweep (`scripts/ci/triton_route_sweep.py`). Clear
`outputs/triton_*` and `outputs/.torchinductor` between runs, or a cached artifact replays.

To read the IR a kernel went through: `$TORCHSIM_DUMP_PATH/triton_<hash>/` holds every compiler stage
(`01-ttir.mlir` ... `09-custom.mlir`) and the ELF; the stage a failure did not reach owns it.

## Where to look

- **An op Inductor cannot lower on npu, or lowers to the wrong kernel:** an `NpuLowering` in
  `pytorchsim/frontend/inductor/triton_kernels/` stating its `ops`, `arguments()`, `plan()` (a plan, `None` to leave
  the op to Inductor, or a `Decline`), `impl()` and `npu_fallback()`, added to the list in its `__init__.py`;
  `topk.py` is the smallest.
- **A PyTorch device op:** `device/csrc/aten/` (the Minimal/Extra split of torch_openreg).
- **TOGSim's hardware model:** the TOGSim repository (`src/`, `include/`); it reaches this repo through the
  compiler pin. Machine files are its `configs/*.yml`.
- **Per-run results:** `togsim_results/<timestamp>_<hash>.json`, `.log`, `.trace`; `scripts/util_viewer.py`
  builds a utilization page from them.

## Gotchas

- Python 3.10+, `torch==2.15.0`, torchvision `0.29.1`, triton `3.8.0` (pinned in `docker/Dockerfile.base`);
  the device builds as C++20.
- `_C.cpython-*.so` and `torch_openreg/lib/` are build artifacts.
- Parallel runs sharing a dump path share each kernel's workdir (a function of source and machine); each
  process launches in its own `<workdir>/launch-<pid>/` (`contract.py`).
- TOGSim uses a FIFO per process under `/tmp/togsim_fifo_<pid>`; a crashed run can leave orphan processes.

## Comments: a docstring of at most three lines, and nothing else

A function or module gets a docstring of at most three lines saying what it does. No inline `#` commentary,
block comments, measurements, before/after numbers or TODOs: that material goes in the commit message, where
`git log -S` finds it. Rewriting a function rewrites its docstring; do not carry old comments forward.
A package's `__init__` may list its modules, one line each.

## Helpers: upstream first

Use PyTorch's own functions (`torch._inductor.fx_utils`, `torch._dynamo.utils.counters`, `OpOverload` comparisons,
Tensor properties) instead of writing helpers. A helper of our own is added only when upstream has none, and lives
in the one file that uses it unless several layers need it.

## Git

- Branch and open a pull request into `pytorchsim-triton-backend`; never push to it directly. A change spanning
  repositories is one commit per repository.
- Commit messages are plain text: no Markdown, ASCII where it works (`->`, `--`).
- "Verified" means the test ran; say what ran, and push nothing whose verification failed or was skipped.
