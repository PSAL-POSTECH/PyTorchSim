#!/usr/bin/env python3
"""Run the existing test suite through the Triton codegen route.

Produces a gate (triton_route_passing.txt), a report bucketed by cause and
stage, and per-failure artifacts for reporting upstream.

  python scripts/ci/triton_route_sweep.py                  # the allowlist, gating
  python scripts/ci/triton_route_sweep.py --list scripts/ci/triton_route_basic.txt   # the basic operations, gating
  python scripts/ci/triton_route_sweep.py --all            # every test and allowlist entry; still gates
  python scripts/ci/triton_route_sweep.py --all --artifacts triton-failures
  python scripts/ci/triton_route_sweep.py --all --order-from results.json

An entry is a test file, or a test file and its arguments when the allowlist runs one file as
several entries (`tests/models/Gemma/test_gemma.py --preset 7b`): each is its own process, so a
long file does not hold the last slot alone.
"""

import argparse
import concurrent.futures as cf
import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time

import joblib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pytorchsim import contract  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
PASSING = os.path.join(HERE, "triton_route_passing.txt")

#: The memory the largest tests take, in GB, by the start of their entry. Any other test counts as an even share of
#: the limit, so tests of that size alone run --jobs at a time.
MEMORY_GB = {"tests/models/Llama/test_llama4.py": 24, "tests/models/Mixtral8x7B/": 12, "tests/models/Qwen/": 6}
#: The limit when the container has none of its own: what the runner's job asks for.
DEFAULT_MEMORY_GB = 64

#: Each step and the IR file it writes last. A kernel stopped in the first step whose file is missing.
STAGES = [
    ("01-ttir.mlir",        "1 triton-compile: frontend"),
    ("07-regularized.mlir", "1 triton-compile: TTGIR -> linalg"),
    ("08-transformed.mlir", "2 torchsim-compile: transform"),
    ("10-lowered.mlir",     "2 torchsim-compile: lower (DMA, lanes, spad)"),
]
#: The steps after those, finished when the manifest (kernel.json) names their output.
OUTPUTS = [("elf", "2 torchsim-compile: binary"), ("tog_so", "TOG")]

#: First match wins. Each bucket names the layer that owns the fix.
BUCKETS = [
    ("missing_dep",    r"ModuleNotFoundError|No module named"),
    ("device_op",      r"\w+_overrideable not implemented|not implemented\. .*privateuse"),
    ("triton_helpers", r"triton_helpers"),
    ("spec_incomplete", r"SpecIncomplete"),
    ("compiler_stage",     r"CompilerError|the compiler pipeline failed|triton-shared-opt|"
                       r"\[stage\d\]|\[(transform|lower|binary)\]|failed to legalize"),
    ("reduction",      r"lane-aware|linalg\.reduce|no reduction path"),
    ("dynamic_shape",  r"ShapeMismatch|dynamic shape|size_hint returned None"),
    ("matmul_timing",  r"vcix\.iv|sf\.vc\.|no compute node"),
    ("togsim",         r"TOGSim|tog\.so|SIGSEGV|Signals\.SIG"),
    ("wrong_values",   r"VALUES WRONG|allclose|Test Failed"),
    ("timeout",        r"^__timeout__$"),
]

#: Lines torch prints alongside an error that are not the error.
NOISE = re.compile(
    r"TORCHDYNAMO_VERBOSE|torch\._dynamo|You can suppress this|set TORCH_LOGS|"
    r"^During handling|^The above exception|for more information|^\s*\^+\s*$")


def discover(allow):
    """Every test file, each one the allowlist runs as entries with arguments replaced by those."""
    split = {}
    for entry in allow:
        file, *argv = shlex.split(entry)
        if argv:
            split.setdefault(file, []).append(entry)
    out = []
    for dirpath, _dirs, files in os.walk(os.path.join(ROOT, "tests")):
        for f in files:
            if f.startswith("test_") and f.endswith(".py"):
                path = os.path.relpath(os.path.join(dirpath, f), ROOT)
                out.extend(split.get(path, [path]))
    return sorted(out)


def regressions(results, allow):
    """The allowlisted results that fail the gate: failed, or passed without emitting a kernel,
    which is no longer passing through the route."""
    return [r for r in results if r["test"] in allow and not (r["ok"] and r["exercised"])]


def _why(r):
    """Why a regressed result fails the gate, for the report."""
    return f"**{r['stage']}** [{r['bucket']}]" if not r["ok"] else \
        "**passed without emitting a kernel** [route not exercised]"


def _slug(entry):
    """A directory name for an entry."""
    return re.sub(r"[^\w.-]+", "_", entry.removesuffix(".py"))


def load_allowlist(path=PASSING):
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        return [l.strip() for l in f
                if l.strip() and not l.lstrip().startswith("#")]


def write_allowlist(tests, path=PASSING):
    """Rewrite the allowlist's entries as `tests`, keeping the comment block above its first entry (a header
    when there is none); returns the entries it had that `tests` drops."""
    head, old = [], []
    if os.path.isfile(path):
        with open(path) as f:
            for line in f:
                if line.strip() and not line.lstrip().startswith("#"):
                    old.append(line.strip())
                elif not old:
                    head.append(line)
    if not head:
        head = ["# Tests that pass THROUGH the Triton codegen route. One that fails, or stops emitting a kernel, in\n",
                "# the route job's sweep (pytorchsim_triton_backend.yml) fails that job; a test off this list only "
                "reports. Regenerate with\n",
                "#   python scripts/ci/triton_route_sweep.py --all --update-allowlist\n"]
    with open(path, "w") as f:
        f.writelines(head)
        f.writelines(t + "\n" for t in tests)
    return [t for t in old if t not in set(tests)]


def longest_first(tests, path):
    """Order by a previous run's results.json: longest first, a test it has not
    seen before those, ties by path. Path order when it cannot be read."""
    try:
        with open(path) as f:
            prev = {r["test"]: float(r["seconds"]) for r in json.load(f)}
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"--order-from {path}: {e!r}; keeping path order")
        return tests
    known = sum(t in prev for t in tests)
    print(f"--order-from {path}: longest first, {known} of {len(tests)} tests "
          f"have a previous duration")
    return sorted(tests, key=lambda t: (-prev.get(t, float("inf")), t))


def memory_limit_gb():
    """Nine tenths of the container's limit: Slurm sets a job's 10% above what it asked for, and a job that comes
    near it swaps."""
    try:
        with open("/sys/fs/cgroup/memory.max") as f:
            limit = f.read().strip()
    except OSError:
        limit = "max"
    return DEFAULT_MEMORY_GB if limit == "max" else 0.9 * int(limit) / 2**30


class MemoryBudget:
    """Holds a test back until its memory fits beside that of the tests running; one alone always runs."""

    def __init__(self, limit, jobs):
        self.limit, self.share = limit, limit / jobs
        self.used, self.running, self.freed = 0, 0, threading.Condition()

    def need(self, test):
        return next((gb for start, gb in MEMORY_GB.items() if test.startswith(start)), self.share)

    def run(self, test, fn):
        gb = self.need(test)
        with self.freed:
            self.freed.wait_for(lambda: not self.running or self.used + gb <= self.limit + 1e-6)
            self.used, self.running = self.used + gb, self.running + 1
        try:
            return fn()
        finally:
            with self.freed:
                self.used, self.running = self.used - gb, self.running - 1
                self.freed.notify_all()


def classify(output, timed_out):
    if timed_out:
        return "timeout"
    for name, pat in BUCKETS:
        if re.search(pat, output, re.I | re.M):
            return name
    return "other"


def first_error(output):
    """The exception line, skipping torch's boilerplate around it."""
    lines = [l.strip() for l in output.strip().splitlines() if l.strip()]
    for l in reversed(lines):
        if NOISE.search(l):
            continue
        if re.match(r"^\w*(Error|Exception|Failure)\b.*:", l) or \
           re.match(r"^(assert|AssertionError)", l):
            return l[:200]
    for l in reversed(lines):
        if not NOISE.search(l):
            return l[:200]
    return ""


def stopped_in(workdir, timing):
    """The step the kernel in `workdir` did not finish, or None when it finished all the run asks for.
    The compiler starts stage.log, so without one the kernel never reached it."""
    if not os.path.isfile(os.path.join(workdir, "stage.log")):
        return "0 kernel generated, not accepted"
    for fname, label in STAGES:
        if not os.path.isfile(os.path.join(workdir, fname)):
            return label
    for kind, label in OUTPUTS[:None if timing else 1]:
        try:
            done = contract.artifact(workdir, kind)
        except contract.KernelObjectMismatch:
            done = None
        if done is None:
            return label
    return None


def failed_kernel(workdirs, timing, timed_out):
    """(stage, workdir) of a failed test: the kernel whose compile did not finish, the last one
    touched if several did not. No workdir when every kernel finished: the failure came after them.
    """
    unfinished = sorted((wd for wd in workdirs if stopped_in(wd, timing)),
                        key=os.path.getmtime)
    wd = unfinished[-1] if unfinished else None
    if timed_out:
        return (f"timed out in {stopped_in(wd, timing)}" if wd else "timed out"), wd
    if wd:
        return stopped_in(wd, timing), wd
    return ("3 compiled, failed after the compiler" if workdirs
            else "0 nothing emitted"), None


def collect(test, dump_dir, out_root, output, bucket, stage, workdir):
    """One directory per failing test: the kernel, the last IR, the error."""
    dest = os.path.join(out_root, _slug(test))
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, "error.txt"), "w") as f:
        f.write(f"test:   {test}\nbucket: {bucket}\nstage:  {stage}\n\n")
        f.write("\n".join(output.strip().splitlines()[-60:]))
    if workdir:
        # The kernel to hand over, and the IR saying where it stopped.
        for name in ("kernel.py", "stage.log", *(s[0] for s in STAGES)):
            src = os.path.join(workdir, name)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(dest, name))
    return dest


def run_one(test, timeout, artifacts, scratch):
    # Private per test: a shared dump lets one test's cached kernel answer for
    # another's.
    dump = os.path.join(scratch, _slug(test))
    shutil.rmtree(dump, ignore_errors=True)
    os.makedirs(dump, exist_ok=True)
    env = dict(os.environ, TORCHSIM_DUMP_PATH=dump)
    # What this sweep checks is values, so it does not pay for cycles (mobilenet_v2 does not
    # finish inside 1800s with timing on). A caller that wants cycles sets TORCHSIM_TIMING_MODE.
    env.setdefault("TORCHSIM_TIMING_MODE", "0")

    t0, timed_out = time.time(), False
    try:
        p = subprocess.run([sys.executable, *shlex.split(test)], cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=timeout)
        out, code = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        pre = (e.stdout or "") if isinstance(e.stdout, str) else ""
        out, code, timed_out = pre + "\n__timeout__", 124, True

    ok = code == 0
    workdirs = glob.glob(os.path.join(dump, "triton_*"))
    stage, workdir = (None, None) if ok else failed_kernel(
        workdirs, int(env["TORCHSIM_TIMING_MODE"]), timed_out)
    r = {"test": test, "ok": ok, "returncode": code,
         "seconds": round(time.time() - t0, 1),
         "bucket": None if ok else classify(out, timed_out),
         "stage": stage,
         # No kernel emitted = the route was never used (CPU-only, eager
         # fallback, extern call), so it is not coverage.
         "exercised": bool(workdirs),
         "error": "" if ok else first_error(out)}
    if not ok and artifacts:
        r["artifacts"] = os.path.relpath(
            collect(test, dump, artifacts, out, r["bucket"], stage, workdir), ROOT)
    shutil.rmtree(dump, ignore_errors=True)
    return r


def write_markdown(results, path, regressed=()):
    """The report a human reads: the allowlisted tests that regressed (what fails the job), counts
    by cause, then every failure."""
    passed = [r for r in results if r["ok"]]
    failed = [r for r in results if not r["ok"]]
    by = {}
    for r in failed:
        by.setdefault(r["bucket"], []).append(r)

    real = [r for r in passed if r["exercised"]]
    L = ["# Triton route coverage", "",
         f"**{len(real)}/{len(results)} pass through the Triton route.** "
         f"({len(passed)-len(real)} more pass without exercising it -- CPU-only, "
         f"eager fallback, or a path that bypasses Inductor.)", ""]
    if regressed:
        L += [f"## REGRESSION: {len(regressed)} allowlisted test(s) failed or left the route", ""]
        L += [f"- `{r['test']}` — {_why(r)}" for r in regressed] + [""]
    if failed:
        L += ["| cause | count | owner |", "|---|---|---|"]
        OWNER = {
            "device_op": "device -- op not registered for npu",
            "triton_helpers": "pytorchsim/frontend/inductor -- needs a vendored copy",
            "spec_incomplete": "pytorchsim/contract -- a field the compiler requires is missing",
            "compiler_stage": "the compiler lowering passes",
            "reduction": "the compiler -- no lane-aware reduction",
            "dynamic_shape": "pytorchsim/frontend/inductor -- shape-specialised launch",
            "matmul_timing": "build_tog -- compute node lookup",
            "togsim": "TOGSim / the TOG",
            "wrong_values": "numerics -- investigate",
            "missing_dep": "test environment (present in the CI image)",
            "timeout": "too slow, or hung",
            "other": "unclassified",
        }
        for b, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
            L.append(f"| {b} | {len(rs)} | {OWNER.get(b, '')} |")
        L += ["", "## Failures", ""]
        for b, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
            L.append(f"### {b} ({len(rs)})")
            L.append("")
            for r in sorted(rs, key=lambda r: r["test"]):
                L.append(f"- `{r['test']}` — **{r['stage']}**")
                if r["error"]:
                    L.append(f"  - `{r['error'][:160]}`")
                if r.get("artifacts"):
                    L.append(f"  - artifacts: `{r['artifacts']}`")
            L.append("")
    if real:
        L += ["## Passing through the route", ""]
        L += [f"- `{r['test']}`" for r in real] + [""]
    other = [r for r in passed if not r["exercised"]]
    if other:
        L += ["## Passing without exercising the route", ""]
        L += [f"- `{r['test']}`" for r in other] + [""]
    with open(path, "w") as f:
        f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true",
                    help="run every test, not just the passing allowlist")
    ap.add_argument("--list", metavar="FILE", default=PASSING,
                    help="the allowlist to run and gate on")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--allowlist-timeout", type=int, metavar="SECONDS",
                    help="the timeout of a test on the allowlist, when it is "
                         "to differ from --timeout")
    ap.add_argument("-j", "--jobs", type=int,
                    default=max(1, min(8, joblib.cpu_count() // 2)),
                    help="tests in flight at once; each may itself use several "
                         "cores (gem5, TOGSim), so this is half the box by "
                         "default")
    ap.add_argument("--order-from", metavar="RESULTS_JSON",
                    help="a previous run's --json: start the tests that took "
                         "longest first, so the last one to finish is not one "
                         "that was started last")
    ap.add_argument("--json", help="write the full result list here")
    ap.add_argument("--artifacts", metavar="DIR",
                    help="per-failure kernel + stage IR + error, for reporting")
    ap.add_argument("--markdown", help="write the human-readable report here")
    ap.add_argument("--update-allowlist", action="store_true",
                    help="rewrite the allowlist from what passed (use with --all)")
    args = ap.parse_args()

    allow = load_allowlist(args.list)
    tests = sorted(set(discover(allow)) | set(allow)) if args.all else allow
    if not tests:
        print("no tests selected; the allowlist is empty and --all was not given")
        return 1
    if args.order_from:
        tests = longest_first(tests, args.order_from)

    scratch = os.path.join(ROOT, ".triton_sweep")
    shutil.rmtree(scratch, ignore_errors=True)
    os.makedirs(scratch, exist_ok=True)
    if args.artifacts:
        shutil.rmtree(args.artifacts, ignore_errors=True)
        os.makedirs(args.artifacts, exist_ok=True)

    limit = {t: args.allowlist_timeout or args.timeout for t in allow}
    print(f"Triton route sweep: {len(tests)} tests, {args.jobs} at a time"
          f"{'' if args.all else ' (allowlist)'}\n")
    results, done = [], 0

    def report(r):
        nonlocal done
        done += 1
        mark = ("ok  " if r["exercised"] else "ok- ") if r["ok"] else "FAIL"
        extra = ("" if r["exercised"] else "  (route not exercised)") if r["ok"] \
            else f"  [{r['bucket']}] @{r['stage']}  {r['error'][:70]}"
        print(f"  {done:3d}/{len(tests)}  {mark} {r['seconds']:7.1f}s  "
              f"{r['test']}{extra}", flush=True)

    if args.jobs == 1:
        for t in tests:
            r = run_one(t, limit.get(t, args.timeout), args.artifacts, scratch)
            results.append(r)
            report(r)
    else:
        # Threads: run_one only waits on a subprocess, and dump dir, Inductor
        # cache and TOGSim FIFO are all already per-test.
        budget = MemoryBudget(memory_limit_gb(), args.jobs)
        with cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futs = {pool.submit(budget.run, t, lambda t=t: run_one(
                t, limit.get(t, args.timeout), args.artifacts, scratch)): t for t in tests}
            for fut in cf.as_completed(futs):
                r = fut.result()
                results.append(r)
                report(r)
    results.sort(key=lambda r: r["test"])
    shutil.rmtree(scratch, ignore_errors=True)

    passed = [r for r in results if r["ok"]]
    failed = [r for r in results if not r["ok"]]
    real = [r for r in passed if r["exercised"]]
    regressed = regressions(results, allow)

    print(f"\n{'='*72}\npassed {len(passed)}/{len(results)}"
          f"  ({len(real)} through the Triton route, "
          f"{len(passed)-len(real)} without exercising it)")
    if failed:
        by = {}
        for r in failed:
            by.setdefault(r["bucket"], []).append(r)
        print("\nfailures by cause:")
        for b, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
            print(f"  {b:16s} {len(rs):3d}")
        print("\nwhere they stopped:")
        st = {}
        for r in failed:
            st[r["stage"]] = st.get(r["stage"], 0) + 1
        for s, n in sorted(st.items()):
            print(f"  {s:40s} {n:3d}")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nwrote {args.json}")
    if args.markdown:
        write_markdown(results, args.markdown, regressed)
        print(f"wrote {args.markdown}")
    if args.artifacts and failed:
        print(f"wrote {args.artifacts}/ ({len(failed)} failure dirs)")

    if args.update_allowlist:
        dropped = write_allowlist([r["test"] for r in real])
        print(f"wrote {PASSING} ({len(real)} tests)")
        for t in dropped:
            print(f"  dropped: {t}")
        return 1 if dropped else 0

    if regressed:
        print(f"\nREGRESSION: {len(regressed)} allowlisted test(s) failed or left the route")
        for r in regressed:
            print(f"  {r['test']}  " + (f"[{r['bucket']}] {r['error']}" if not r["ok"]
                                        else "passed without emitting a kernel"))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
