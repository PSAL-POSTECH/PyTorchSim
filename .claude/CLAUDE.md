# CLAUDE.md — PyTorchSim quick reference

Reference notes for working in this repo. The canonical user-facing docs live in `README.md`; this file is a short, opinionated map for development sessions.

## What this repo is

PyTorchSim is a cycle-accurate NPU simulation framework. It plugs into the PyTorch 2 `torch.compile` stack via a custom `npu:0` device (PrivateUse1 backend) and runs three coupled simulators per compiled kernel:

1. **Gem5** (RISC-V) — produces compute-latency tables for the TOG
2. **QEMU** — functional simulator that validates generated code correctness
3. **TOGSim** — the project's own cycle-accurate Tile-Operation-Graph simulator that models DRAM (Ramulator2), NoC (BookSim2), L2, systolic arrays, VPU lanes

QEMU runs on every compiled kernel; gem5 and TOGSim run only with `TORCHSIM_TIMING_MODE=1` (off by default). With timing on you'll see the three banners (`[Gem5]`, `[QEMU]`, `[TOGSim]`) in the log when something is right.

## Every operation runs on the NPU — a CPU fallback is a defect

An op with no `npu` kernel does not fail. It **falls back to the CPU**, quietly, and
the model still produces a number. That is the worst shape a defect can have here,
because the run looks like a pass:

- **It is not the thing we are measuring.** Work that ran on the host is absent
  from the TOG, so Gem5/TOGSim price it at zero and QEMU never validates it.
  A model whose expert matmuls ran on the CPU has not been run on this NPU, and
  reporting it as supported is reporting someone else's arithmetic.
- **It hides which half is wrong.** When the numbers come out wrong, a graph
  split between device kernels and host calls gives no answer to "where did it
  diverge" — the host half is always right, so every bisect points at us whether
  or not we are at fault.
- **It is silent.** Nothing in the log says "this ran on the CPU". You have to go
  and look.

**HOW TO LOOK.** The generated wrapper names every call it does not compile. Take
the path from `Wrapper Codegen Path` in the log — there is one per graph, so read
them all, not the last one — and count the assignment lines that are not kernels:

```bash
grep -E '^\s+buf[0-9]+ = (torch\.ops|extern_kernels)' "$WRAPPER"   # must be empty
```

**MEASURED, and it is not hypothetical.** Qwen2-MoE, `--preset 2-moe`, same tree
and same device, two transformers:

```
4.51.3   12 graphs   48 npu kernels   0 cpu fallbacks     Test Passed
5.15.0    1 graph    23 npu kernels   4 cpu fallbacks     Max abs diff 1.370
                                      aten.topk, aten.histc,
                                      transformers.grouped_mm_fallback x2
```

5.x rewrote the MoE block to remove the graph breaks (12 graphs -> 1), and paid
for it in fallbacks. The wrong number came with them.

**WHAT TO DO INSTEAD.** A rewrite in `pytorchsim/frontend/inductor/postgrad/` (one module per op family),
the npu's `device_custom_pass`, written in aten ops Inductor lowers as they are
(the pass runs after decomposition), so the work stays in the graph. Casting an
operand until the CPU kernel accepts it is only half the job: histc, for one, is
counted there with aten's own bin rule, so no histc leaves the device. An op
with a Triton kernel of its own (topk, grouped_mm, SDPA) registers it through
torch.library instead, in its own file under `pytorchsim/frontend/dispatcher/`.

**IF YOU CANNOT REMOVE ONE,** say so in those words and name it. A fallback left
in place is a known hole in what "this model runs" means, and it belongs in the
report next to the number it produced — never folded into a pass.

## Repo layout (the parts that actually matter)

| Path | Purpose |
|---|---|
| `pytorchsim/config.py` | The central settings reader, shared by every stage |
| `pytorchsim/frontend/` | The graph side, where the framework is met, one folder per layer npu plugs into; `install()` applies them all: `tiling.py` (the block and mm tile sizes this machine takes, which both layers read), `dispatcher/` (ops with a Triton kernel of their own through torch.library: `custom_fused_kernel.py`, `CustomFusedKernel`, the one form each takes, and the scratchpad budget; `topk.py`, `grouped_mm.py`, `sort.py` (a bitonic network per row; needs PTB #335's `tl.gather`), `attention.py`, SDPA's fused kernels; `convolution.py`, a depthwise conv2d as a stencil, before AOTAutograd), `inductor/` (`registration.py`, everything npu registers with Inductor, one section per registry: NPUDeviceInterface (Dynamo's registry, read by Inductor; the SM count is the vector lanes), GPU_TYPES and Triton's backend hash (patches), scheduling/wrapper/post-grad pass, NPUDeviceOpOverrides, NPUChoices, the mm/bmm template heuristics; `is_npu` and `is_lowering_npu` in `inductor/__init__.py`; `postgrad/`, the npu's `device_custom_pass`: rewrites (`register_rewrite`) so ops with no `npu` kernel stay on the device, one module per op family (`histc.py`, `gemm.py`, `convolution.py`, `complex.py`), the pass and its helpers in `__init__.py`; `autotune/`, how each kernel's sizes are chosen: `template_kernel_configs.py` (the configs mm/bmm/conv templates are offered, the conv's groups and grid), `mm_resident.py` (the resident mm, as v6e XLA runs a GEMM: offered alone where the compiler's copy_node.plan holds an operand), `template_kernel_selection.py` (which config a template takes: TOGSim cycles in timing mode), `generated_kernel_blocks.py` (the blocks of every non-template kernel, `pinned_blocks`, and its reductions' persistence and split); `codegen/`) |
| `pytorchsim/contract.py` | What the stages share, so none of them imports another for it: the axes and programs of a launch, how far a strided layout reaches in storage, and the kernel workdir (the manifest and artifacts the compiler left, and each process's launch directory) |
| `pytorchsim/frontend/inductor/codegen/` | What runs while Inductor generates code: `scheduling.py` (the scheduling and wrapper classes registered for `npu`; Inductor writes the Triton source, these wrap it), `kernel_metadata.py` (what the compile step needs from an Inductor kernel, a template's grid among it), `verify.py` (the per-kernel CPU cross-check, both the lines put in the wrapper and the check they call) |
| `pytorchsim/backend/` | Building a kernel and having it run: `codecache.py` (the compile entry point, `torchsim_compile`, and the launcher), `build_identity.py` (what a cached kernel was built with, stamped beside it, and what admits it), `launch_hooks.py` (what can watch a launch or an extern call), `template_timing.py` (a template's configs timed in TOGSim cycles), `template_record.py` (where a choice came from, and the recorded picks), `retile.py` (smaller pinned blocks when the compiler says too big), `compiler_input.py` (what the compiler is handed: the rewritten Triton source and the KernelSpec file), `compiler_bridge.py` (PyTorchSim-Triton-Backend in a subprocess, the target description) |
| `pytorchsim/simulator/` | What runs a kernel object, one package per path and one file per tool: `functional/` (`__init__.py`: tensors to `.raw` and back, replay; `qemu.py`: QEMU processes, the grid split across them), `timing/` (`__init__.py`: the cycle tables beside the TOG, the per-launch files, TOGSim's run; `gem5.py`: gem5 over the sampled tiles and the tables from its dumps; `togsim.py`: `TOGSimProcess`), `wallclock.py` (where the run's own time went) |
| `device/` | C++ PyTorch backend registering the `npu` device. Built as a pip-installed package via `setup.py`. Based on `torch_openreg` (PrivateUse1 example). Produces `_C.cpython-*.so` |
| `$TOGSIM_DIR` (not in this repo) | TOGSim, the repository PSAL-POSTECH/TOGSim, as the compiler checkout carries it: `$TORCHSIM_COMPILE_DIR/third_party/TOGSim`. C++ source in `src/` and `include/` (`include/togsim_runtime.h` is the C ABI a TOG is compiled against), the built `build/bin/Simulator`, and `configs/` |
| `$TOGSIM_DIR/configs/` | TOGSim machine files (YAML); `config.CONFIG_TOGSIM_CONFIG_DIR`. `TORCHSIM_TARGET` names one (`tpuv6e` by default, i.e. `tpuv6e.yml`) |
| `tests/` | Op- and model-level tests organized under `ops/<family>/` (elementwise, reduce, gemm, conv, attention, view, sort, misc, fusion), `models/<name>/` (Llama, Mixtral8x7B, DeepSeek, Diffusion, MoE, MLP, MobileNet, Yolov5) plus single-file model tests (test_resnet, test_transformer, test_vit, test_mlp, test_single_perceptron), and `system/` (eager, vectorops, TOGSim session and result, selection). Shared helper: `tests/result_check.py` (`check_result`). **Which of them pass is `scripts/ci/triton_route_passing.txt`**; the rest are known gaps, swept and reported by `scripts/ci/triton_route_sweep.py --all` |
| `experiments/artifact/` | Paper reproduction scripts (`cycle_validation/run_cycle.sh`, `speedup/run_speedup.sh`) |
| `scripts/` | Dev tools (`util_viewer.py`, `trace_timeline.py`, `clear_codegen_cache.sh`, `setup_worktree.sh`) and CI helpers (`ci/`). `build_from_source.sh` builds the compiler and its simulators through PTB |
| `docker/` | CI's images: `Dockerfile.base` (the compiler's published image at the pin plus the test stack) and `Dockerfile` (this tree on top of it), each with its own `.dockerignore`. The build context is the repository root |
| `third_party/` | Version pins, no code: `pytorchsim-triton-backend.json` (the compiler commit, which is also what pins TOGSim) and `github-releases.json` |
| `togsim_results/` | TOGSim log + trace dump directory (per-run) |
| `outputs/` | Per-run hashed output dirs |

## Running tests

Most tests follow the same pattern: build CPU reference, compile via `torch.compile` on `npu:0`, compare with `torch.allclose` (rtol=atol=1e-4). They all have `if __name__ == "__main__"` blocks.

```bash
python tests/ops/elementwise/test_add.py        # vector add (smoke test, fastest)
python tests/ops/gemm/test_matmul.py     # GEMM
python tests/models/test_mlp.py        # MLP forward + backward (training path)
python tests/system/test_eager.py      # eager-fallback registration
```

Run a model from `tests/models/Llama/`, `tests/models/DeepSeek/`, etc. similarly.

**CI coverage:** `.github/workflows/docker-image.yml` is the PR gate. It builds the base image FROM the compiler's own published image at the pinned commit (`ghcr.io/psal-postech/pytorchsim-triton-backend:<ref>`, one tag per commit from PyTorchSim-Triton-Backend's `images.yml`: Ubuntu 22.04 + python3.11, the Coprocessor environment with the RISC-V toolchain, QEMU and gem5, LLVM, Triton with the torchsim backend, the compiler and its extension) plus PyTorch and the test stack (`docker/Dockerfile.base`, rebuilt only when `scripts/ci/third_party_base_pin.sh` changes), then the app image, and calls `.github/workflows/pytorchsim_test.yml` once per hardware config. That workflow is a matrix of test files **mirrored by hand from `scripts/ci/triton_route_passing.txt`**, one Docker container per test file, and not identical to it (a file the allowlist runs as several entries, Gemma's `--preset`, runs once without arguments; `test_compiler_failure`, `test_reduction_tiling` and `test_select`, and `test_patch_scope`, `test_npuwattch_json`, `test_togsim_exit`, `test_togsim_result` and `test_bundle_where`, which emit no kernel, run there but are not on the allowlist) -- so adding a test file gates PRs only once it is in that matrix. Regenerate the allowlist with `python scripts/ci/triton_route_sweep.py --all --update-allowlist` and mirror its files into the workflow.

`.github/workflows/pytorchsim_triton_backend.yml` runs when the compiler pin itself moves: the compiler's own smoke kernels end to end, plus the full coverage sweep (allowlist *and* the rest, all reported; an allowlisted test that fails, or stops emitting a kernel, fails the job, the rest do not). Neither workflow needs a token: the compiler's package grants this repository read access, and the default Actions token pulls it. Nothing of the compiler, Triton, QEMU or gem5 is built in this repository's CI.

**For fast iteration** (skip functional check):
```bash
export TORCHSIM_FUNCTIONAL_MODE=0   # skips QEMU; outputs are not computed, so result checks fail
```

**To read the IR a kernel went through:** every stage is left in
`$TORCHSIM_DUMP_PATH/triton_<hash>/` — `01-ttir.mlir`, `07-regularized.mlir`,
`08-transformed.mlir`, `09-custom.mlir`, then the ELF (`11-<kernel>.elf`). The stage a failure did not
reach is the one that owns it.

**To find which op a wrong result first diverges at** (per-kernel CPU cross-check;
sub-option of functional mode, `pytorchsim/frontend/inductor/codegen/verify.py`). Set `TORCHSIM_FUNCTIONAL_VERIFY_PER_KERNEL=1`,
clear the codegen cache, and re-run: each compiled kernel's
output is compared to a CPU golden and the run stops at the first divergent
kernel, naming the op and offending indices.

## Key environment variables

Read in `pytorchsim/config.py`:

| Var | Default | Purpose |
|---|---|---|
| `TORCHSIM_DIR` | `/workspace/PyTorchSim` | repo root |
| `TORCHSIM_TARGET` | `tpuv6e` | the machine: a name under `$TOGSIM_DIR/configs` or a path to a YAML; the compiler compiles for it and TOGSim times on it |
| `TORCHSIM_TIMING_MODE` | `0` | `1` times each kernel on gem5 + TOGSim |
| `TORCHSIM_FUNCTIONAL_MODE` | `1` | `0` skips QEMU (outputs are not computed) |
| `TORCHSIM_FUNCTIONAL_DEVICE` | `qemu` | `host` runs the kernel's host binary instead of QEMU (builds with the Triton option `pytorchsim_codegen=host`; a failure is an error; functional only, an error with `TORCHSIM_TIMING_MODE=1`) |
| `TORCHSIM_FUNCTIONAL_VERIFY_PER_KERNEL` | `0` | `1` checks each kernel against a CPU golden (needs functional mode) |
| `TORCHSIM_CODEGEN_AUTOTUNE_TEMPLATE_TOPK` | `4` | GEMM tiles offered to the selection |
| `TORCHSIM_CODEGEN_MAPPING_STRATEGY` | `autotune` | `heuristic`, `autotune`, `external-then-heuristic` or `external-then-autotune` |
| `TORCHSIM_CODEGEN_EXTERNAL_MAPPING_FILE` | unset | the external mapping file (relative: the working directory's) |
| `COPROCESSOR_ENV_ROOT` | `/opt/coprocessor-env` | the Coprocessor environment: the RISC-V toolchain, QEMU and gem5, which the compiler's `toolchain` finds there |
| `TORCHSIM_QEMU_JOBS` | unset | QEMU processes a launch's grid is split across (unset: the launcher chooses) |
| `TORCHSIM_LOG_PATH` | `$TORCHSIM_DIR/togsim_results` | where TOGSim logs go |
| `TORCHSIM_DUMP_PATH` | `$TORCHSIM_DIR/outputs` | per-kernel workdirs and Inductor's cache (`.torchinductor`) |
| `TORCHSIM_RUNTIME_DIR` | unset | a node-local directory for the launch tensors (`.raw`): each process's `launch-<pid>/runtime` becomes a link into it (`contract.runtime_dir`), so the inputs QEMU reads are not written to a network dump path |
| `TORCHSIM_DEBUG_MODE` | `0` | extra debug; also shows Inductor's autotune tables, which `TORCHINDUCTOR_AUTOTUNE_NUM_CHOICES_DISPLAYED` / `TORCHINDUCTOR_MAX_AUTOTUNE_REPORT_CHOICES_STATS` set instead when given |
| `TORCHSIM_NPUWATTCH` | `0` | `1` writes `npuwattch_<YYYYMMDD_HHMMSS>_<hash>.json` beside the TOGSim results: each standalone launch's counters, totalled by its TOG's rows, in the `pytorchsim.run_stats` 1.1 form NPUWattch reads (`pytorchsim/simulator/timing/npuwattch.py`) |
| `TORCHSIM_BREAKDOWN` | `0` | `1` prints where the run's wall clock went (compile per stage/pass, QEMU, gem5, TOGSim) at exit, and writes `breakdown_<YYYYMMDD_HHMMSS>_<hash>.json` into the dump path — stamped like `togsim_results/`, so parallel runs sharing a dump path each keep their own |
| `TORCHSIM_COMPILE_DIR` | `$TORCHSIM_DIR/pytorchsim-triton-compiler` | compiler checkout (stages 1-6) |
| `TORCHSIM_COMPILE_PYTHON` | `sys.executable` | interpreter the compiler runs under |
| `TOGSIM_DIR` | `$TORCHSIM_COMPILE_DIR/third_party/TOGSim` | TOGSim repository root: the header is `$TOGSIM_DIR/include/togsim_runtime.h`, the binary `$TOGSIM_DIR/build/bin/Simulator`. Also handed to the compiler subprocess |
| `TOGSIM_DEBUG_LEVEL` | unset | passed to TOGSim `--log_level` |

Read where they are used:

| Var | Default | Purpose |
|---|---|---|
| `TORCHSIM_FUNCTIONAL_VERIFY_RTOL`, `_ATOL` | `1e-4` | the per-kernel check's tolerances (`codegen/verify.py`) |
| `TORCHSIM_FUNCTIONAL_VERIFY_TRACE` | unset | set: log every buffer's error instead of stopping at the first divergent kernel |
| `TORCHSIM_TRITON_REPLAY` | `0` | `1` returns a saved run's outputs instead of running QEMU (`simulator/functional`) |

Note: `TORCHSIM_TARGET` is **overwritten** while inside a `with torch.npu.TOGSimulator(config_path=...)` block (and restored on exit). Compilation reads the same YAML as TOGSim that way.

## TOGSim YAML knobs (the ones I edit most)

Located under `$TOGSIM_DIR/configs/*.yml` (the TOGSim repository; a change there reaches this one through the compiler pin):

- `num_cores`, `core_freq_mhz`, `num_systolic_array_per_core`
- `sa_weight_buffer_depth` (per-SA resident weight slots; **must be > 0** — the simulator errors on 0. Raise it to effectively disable the preload run-ahead throttle. Defaults to 2 if the key is absent.)
- `vpu_num_lanes`, `vpu_spad_size_kb_per_lane`, `isa`, `vcix`, `address_map` (the compiler refuses a machine without them)
- `dram_type` (`ramulator2` | `simple`), `dram_channels`, `dram_freq_mhz`, `ramulator_config_path`
- `icnt_type` (`simple` | `booksim2`), `icnt_latency_cycles`, `icnt_freq_mhz`, `booksim_config_path`
- `l2d_type` (e.g., `datacache`), `l2d_config` (AccelSim-format cache config string)
- `num_partition` + `partition: {core_0: 0, core_1: 1}` for multi-tenant `stream_index` mapping

## Multi-tenant API (torch.npu.TOGSimulator, torch.npu.launch_model)

```python
with torch.npu.TOGSimulator(config_path=...):
    torch.npu.launch_model(opt_model, x, stream_index=0, timestamp=0)  # timestamp in ns
    torch.npu.synchronize()  # barrier
```

`stream_index` must be a valid queue id from the YAML's `partition` map. `timestamp` is nanoseconds; the README's example generates Poisson arrival times in milliseconds (× 1e6).

## Build

- **Docker (recommended):** `docker run -it --ipc=host --name torchsim -w /workspace/PyTorchSim ghcr.io/psal-postech/torchsim-ci:v1.0.1 bash`
- **TOGSim from source:** the compiler's `setup/toolchain.sh togsim` builds the one it carries (`third_party/TOGSim/build/bin/Simulator`); `scripts/build_from_source.sh` runs it. For another checkout, build it there as its README says and set `TOGSIM_DIR`.
- **device (Python package):** `cd device && python -m pip install --no-build-isolation -e .`
- **Compiler + QEMU / gem5 / TOGSim from source:** `bash scripts/build_from_source.sh` (checks out PyTorchSim-Triton-Backend at the commit pinned in `third_party/pytorchsim-triton-backend.json`, the same pin as the CI docker image, and runs its `setup/toolchain.sh`; QEMU and gem5 land in `$COPROCESSOR_ENV_ROOT`, and the TOGSim it carries is built in its `third_party/TOGSim/build`, which needs conan 1.56 and cmake on PATH).

## Where to look for X

- **Adding a new op:** nothing here, usually — Inductor's own Triton lowerings emit the kernel and PyTorchSim-Triton-Backend lowers it. What lives here is the npu's post-grad pass, `inductor/postgrad/`, for ops with no `npu` kernel (histc, polar, a row times a matrix, complex arithmetic), and ops with a Triton kernel of their own in `pytorchsim/frontend/dispatcher/`: a fused op is a `CustomFusedKernel` subclass (`custom_fused_kernel.py`) stating the ops it takes, `kernels()`, `plan()` (blocks or a `Decline`), `launch()` and an aten `fallback()`; `topk.py` is the smallest example, and `docs/fused_kernel.md` (Korean: `docs/fused_kernel.ko.md`) is the guide. **Keep the extension modules' form** (`tests/system/test_module_form.py` fails otherwise): a new rewrite goes in its op family's module under `inductor/postgrad/`, under a `# <name>: <what>` section comment, and in the package docstring's list in registration order; a new registration in `inductor/registration.py` is a `_register_<registry>()` called from `install()` in file order, under its own section comment, with one line in the docstring's list. GEMM/BMM tile selection: `pytorchsim/frontend/tiling.py` (`gemm_tile_candidates`). Kernel source fixups before the compiler sees them: `pytorchsim/backend/compiler_input.py`.
- **Adding a PyTorch device op:** `device/csrc/aten/native/*` (Minimal/Extra split mirrors `torch_openreg`).
- **TOGSim hardware model changes:** in the TOGSim repository, `src/{Core,Dram,Interconnect,L2Cache,Tile,TileGraph}.cc` + matching `include/*.h`. They reach this repository when the compiler pins that TOGSim commit and this repository pins that compiler commit.
- **TOG generation:** the compiler emits the tile-operation-graph (TOG) as C++, compiles it to `tog.so` against TOGSim's `togsim_runtime.h` and records the compute type of each tile (`pytorchsim_triton_compiler/lowering/tog/`; `tog_cpp`, `tog_so` and `tile_types` in `kernel.json`); this repo measures the tiles under gem5 and writes `tog_cycles.tsv` and `tog_units.tsv` beside the TOG (`pytorchsim/simulator/timing/__init__.py`); TOGSim replays the TOG into a TileGraph (`tog_to_tilegraph`).
- **Eager fallback registration:** `torch.npu.register_eager_to_compile([...])` — see `tests/system/test_eager.py`.
- **Per-run results:** `togsim_results/<YYYYMMDD_HHMMSS_<hash>>.json` (the results TOGSim writes with `--result`, which the frontend reads), `.log` (its output) and `.trace` (the commands it was sent). The path is also printed at the end of every run.
- **Utilization of a run:** `python scripts/util_viewer.py togsim_results -o util.html` builds a self-contained page from the info-level logs already on disk (vector unit / DMA / DRAM over cycles, per kernel, one lane each so overlap is visible). Add `--timing <dump path>` for the compile clock (`timing.json`, joined by `triton_<hash>`) and `--breakdown <dump path>` for the whole-run split across compile / QEMU / gem5 / TOGSim (`breakdown.json`, written by `TORCHSIM_BREAKDOWN=1`). For per-instruction Gantt detail instead, re-run with `TOGSIM_DEBUG_LEVEL=trace` and pipe through `scripts/trace_timeline.py` into Perfetto.
- **Wrapper codegen path:** printed as `Wrapper Codegen Path = /tmp/torchinductor_<user>/<hash>/...py` — useful for inspecting generated kernel code.

## Gotchas / things I've already learned

- The repo expects `python` to be a Python 3.10+ binary with `torch==2.14.0` (torchvision `0.29.0`, triton `3.8.0`). The frontend extends the PyTorch 2 Inductor stack — pin to this version: 2.14's Inductor targets triton 3.8, the version PyTorchSim-Triton-Backend is built against. The device extension builds as C++20, which 2.14's headers require. The pins live in `docker/Dockerfile.base`, and editing that file changes the base-image tag automatically (the tag is `thirdparty-<sha256 of third_party/github-releases.json + docker/Dockerfile.base>`, see `scripts/ci/third_party_base_pin.sh`).
- gem5 and QEMU are the compiler's `toolchain` (`compiler_bridge.toolchain()`): the Coprocessor environment's, under `COPROCESSOR_ENV_ROOT`. Both load the accelerator model the kernel names from `$PYTORCHSIM_COPROCESSOR_BUILD`, else `$PYTORCHSIM_PREFIX/coprocessor-build/`. To run another build, point `COPROCESSOR_ENV_ROOT` at its environment.
- `_C.cpython-311-*.so` and `torch_openreg/lib/` are build artifacts — already in `.gitignore`, don't commit.
- **Parallel runs sharing a `TORCHSIM_DUMP_PATH`** share every per-kernel workdir, and that is deliberate: the workdir holds what compiling produced, which is a function of the source and the machine. A **launch** is not, so each process gets `<workdir>/launch-<pid>/` (`pytorchsim/contract.py`) holding its own `runtime/*.raw`, its own `tog_shape.txt` and symlinks to the shared TOG — TOGSim resolves the cycle table and the shape from the directory of the TOG it is handed, so linking is enough. What is left locked is only *building* the shared thing, once: `.compile.lock` (compile) and `.timing.lock` (the gem5 cycle and unit tables of `tog.so`). Launches take no lock. Measured on a warm cache, two `test_add.py` in parallel: 40s when launches were locked, **31s** now, against 30s for one run alone.
- TOGSim creates a per-PID FIFO under `/tmp/togsim_fifo_<pid>` for command/event comm; if a previous run crashed and left stale FIFOs, they get cleaned up on the next start, but watch for orphaned processes if you Ctrl-C mid-run.
- Multi-tenant runs **must** use the `with torch.npu.TOGSimulator(...)` context manager — otherwise compile-time `TORCHSIM_TARGET` and runtime config can diverge.
- "No CUDA runtime is found" warnings on `import torch` are expected — this is a CPU + simulated-NPU environment, not real CUDA.
- **Codegen changes are sticky across runs because of caches.** When iterating on `pytorchsim/*` or the compiler, clear `$TORCHSIM_DUMP_PATH` (default `$TORCHSIM_DIR/outputs/`) before re-running — it holds Inductor's compile cache (`.torchinductor/`, set via `TORCHINDUCTOR_CACHE_DIR` inside `config.get_dump_path()`) and the per-kernel artifacts (`triton_<hash>/`). A compiler-side fix does NOT move the Inductor hash, so `triton_*` is the one that most often needs deleting; `scripts/clear_codegen_cache.sh` does both. Otherwise a buggy graph compiled before your fix is replayed verbatim. `togsim_results/` (TOGSim run logs) is cosmetic and not part of the codegen replay path. For parallel worktrees see `docs/worktrees.md`.

## Comments: a three-line docstring per function, and nothing else

The only comment this repo accepts is a docstring of **at most three lines** saying
what the function does. Everything else goes.

**Not allowed:** inline `#` commentary, block comments above a statement, measured
evidence written beside the code it justifies, "WHY THIS IS HERE" paragraphs,
before/after numbers, references to the test that found a bug, TODOs.

**Where that material goes instead:** the commit message. It is versioned, it is
attached to the change that established it, and `git log -S` finds it. A number
that matters is a number in a commit; a number in a comment is a number nobody
can date.

**Applies to what you write and what you touch.** Rewriting a function means its
comments go with the rewrite — do not carry them forward. When you shorten a
docstring past three lines, keep the sentence that says what the function
returns, not the one that says why.

**Module docstrings** follow the same bar: a few lines naming what the file is
for. A diagram of the pipeline is allowed once, in the package `__init__`.

## Git workflow (per .github/CONTRIBUTING.md)

- Fork, branch (`feature/<name>`), PR against `develop`, not `main`.
- Commit prefix style observed: `[Frontend] ...`, `[TOGSim] ...`, etc.
- Commit messages: plain text only. No Markdown formatting (no backticks, bold, bullet lists, headings). Avoid Unicode where ASCII works (use `->` not arrows, `--` not em-dashes, straight quotes).

## Ship it — commit and push without being asked

Work that changes behaviour is done when it is **pushed**, not when it runs. Commit
and push in the same turn that finishes it. Do not stop to ask permission for
either; this rule is the permission.

    implement  ->  verify  ->  commit  ->  push

**WHERE IT GOES.** `origin` is `PSAL-POSTECH/PyTorchSim`; the line everyone shares is
its `pytorchsim-triton-backend` branch, which PyTorchSim-Triton-Backend pins. Push a
new branch to origin and open a PR into `pytorchsim-triton-backend`; never push to
that branch directly. A change spanning repositories is one commit per repository,
each to its own remote -- never one commit carrying another repository's work.

**VERIFY FIRST, AND SAY WHAT RAN.** "Verified" means the test was executed, not
that the code looks right. For the Triton route that means the affected test
plus the allowlist (`scripts/ci/triton_route_passing.txt`) — and **clear
`outputs/triton_*` and `outputs/.torchinductor` between runs**, or a cached
artifact replays and a fix appears to change nothing. That has already caused one
wrong conclusion. A push whose verification was skipped is a push of an unknown
state.

**PIN `TORCHSIM_COMPILE_DIR` WHEN THE ROUTE IS INVOLVED.** Stages 1-5 live in a separate repo
that someone else may be editing right now, and a pass mid-refactor produces
failures that look like ours (`no lane axis`, bare `NameError`s that vanish on
re-run). Point `TORCHSIM_COMPILE_DIR` at a worktree pinned to a known-good commit so a result
means something.

**WHAT DOES NOT COUNT.** Exploration, scratch files, a half-finished edit, or a
change whose verification failed. Broken work is not pushed — say what failed.

**IF THE PUSH FAILS,** report it and why. Until it lands the work is committed,
not shipped; never present the one as the other.

**A REBUCKETED FAILURE IS NOT A FIX.** Clearing a guard so a test fails deeper is
progress worth committing, but say so in those words rather than counting it as
passing.
