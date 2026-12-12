#!/usr/bin/env python3
"""Cross-language benchmark harness: Neuro vs C++, Rust, Python, NumPy and PyTorch.

Each benchmark is a set of programs (`programs/<name>.nr`, and any of `<name>.cpp`,
`<name>.rs`, `<name>.py`, `<name>_numpy.py` and `<name>_torch.py`) that compute the
same result and print it identically. The plain Python row measures the language; the
NumPy row measures what a Python programmer would actually write where the work
vectorizes, and the PyTorch row what they would write for a GPU. C++ and Rust are
built at the same `-O` levels as Neuro, so every compiled row runs the same LLVM
pipeline level. The harness builds the compiled ones, checks they all agree on stdout,
then times each and reports wall time relative to the fastest.

Agreement is checked before any timing: a benchmark that has drifted apart
between languages measures nothing, so a mismatch is a failure, not a footnote.

Usage, from `benchmarks/` (uv builds `.venv` with NumPy and PyTorch from `pyproject.toml`):
    uv run python run.py                  # every benchmark, default levels
    uv run python run.py mandelbrot       # one benchmark
    uv run python run.py --reps 9         # more repetitions (min is reported)
    uv run python run.py --levels 0,2,3   # which -O levels to build Neuro, C++ and Rust at

A `gpu_*` benchmark also prints each row net of start-up: its time minus the same
side's `gpu_startup` program (process start, imports, CUDA context, one tiny kernel).

Requires `neuroc` (built with `cargo build --release`) and python3. A language whose
toolchain is missing (a C++ compiler, rustc, NumPy, PyTorch with CUDA) is skipped with
a note rather than failing the run, as is a `gpu_*` benchmark when neuroc cannot compile
`@gpu` (off Linux) or the machine has no usable GPU.
"""

import argparse
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROGRAMS = Path(__file__).resolve().parent / "programs"
BUILD = Path(__file__).resolve().parent / "build"

# The minimum of several runs, not the mean: the fastest observed time is the
# one least polluted by scheduling noise, and noise only ever adds.
DEFAULT_REPS = 5

# The CPU every compiled row targets: neuroc's own default on x86-64, named for C++ and Rust
# too, so all three may use the same instructions (AVX2, FMA) and none `-march=native`.
# Elsewhere each compiler's generic CPU.
X86_64 = platform.machine().lower() in ("x86_64", "amd64")
TARGET_CPU = "x86-64-v3" if X86_64 else "generic"


def neuroc() -> Path | None:
    """The release `neuroc`, which is the only build worth benchmarking with."""
    candidate = ROOT / "target" / "release" / ("neuroc.exe" if sys.platform == "win32" else "neuroc")
    return candidate if candidate.exists() else None


def cxx() -> str | None:
    for name in ("clang++", "g++"):
        if shutil.which(name):
            return name
    return None


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def build_neuro(name: str, level: int) -> tuple[str, Path] | None:
    compiler = neuroc()
    if compiler is None:
        return None
    out = BUILD / f"{name}.neuro.O{level}"
    result = run([str(compiler), "compile", str(PROGRAMS / f"{name}.nr"), "-O", str(level), "--target-cpu", TARGET_CPU, "-o", str(out)])
    if result.returncode != 0:
        print(f"  ! neuroc -O{level} failed: {result.stderr.strip().splitlines()[-1:]}")
        return None
    return (f"neuro -O{level}", out)


def build_native(name: str, ext: str, level: int) -> tuple[str, Path] | None:
    """C++ or Rust at `-O{level}`, the same LLVM pipeline level Neuro is built at, for
    `TARGET_CPU`. C++ is told not to fuse `a * b + c`, which Neuro and Rust never do."""
    source = PROGRAMS / f"{name}.{ext}"
    if not source.exists():
        return None
    out = BUILD / f"{name}.{ext}.O{level}"
    if ext == "cpp":
        compiler = cxx()
        march = [f"-march={TARGET_CPU}"] if X86_64 else []
        cmd = [compiler, f"-O{level}", *march, "-ffp-contract=off", str(source), "-o", str(out)] if compiler else None
    else:
        compiler = "rustc" if shutil.which("rustc") else None
        cmd = ["rustc", "--edition", "2024", "-C", f"opt-level={level}", "-C", f"target-cpu={TARGET_CPU}", str(source), "-o", str(out)]
    if compiler is None:
        print(f"  ({ext} compiler not found, skipping its rows)")
        return None
    result = run(cmd)
    if result.returncode != 0:
        print(f"  ! {compiler} -O{level} failed: {result.stderr.strip().splitlines()[-1:]}")
        return None
    return (f"{compiler} -O{level}", out)


def importable(check: str) -> bool:
    return run([sys.executable, "-c", check]).returncode == 0


def measure(cmd: list[str], reps: int) -> tuple[float, str] | None:
    """Fastest wall time over `reps` runs, plus the stdout every run produced, or
    None for a GPU program on a machine with no usable GPU."""
    best = float("inf")
    output = ""
    for _ in range(reps):
        start = time.perf_counter()
        result = subprocess.run(cmd, capture_output=True, text=True)
        best = min(best, time.perf_counter() - start)
        if result.returncode != 0 and "GPU, and none is usable" in result.stdout + result.stderr:
            return None
        if result.returncode != 0:
            raise SystemExit(f"{cmd[0]} exited {result.returncode}: {result.stderr}")
        output = result.stdout
    return best, output


# Measured first whenever a GPU benchmark runs: each side's start-up alone (process,
# imports, CUDA context, one tiny kernel). GPU rows also print their time net of it.
STARTUP = "gpu_startup"


def bench(name: str, reps: int, levels: list[int], startup: dict[str, float] | None = None) -> dict[str, float]:
    print(f"\n{name}")
    BUILD.mkdir(exist_ok=True)

    entries: list[tuple[str, list[str]]] = []
    for level in levels:
        built = build_neuro(name, level)
        if built:
            entries.append((built[0], [str(built[1])]))
    for ext in ("cpp", "rs"):
        for level in levels:
            built = build_native(name, ext, level)
            if built:
                entries.append((built[0], [str(built[1])]))
    script = PROGRAMS / f"{name}.py"
    if script.exists():
        entries.append(("python3", [sys.executable, str(script)]))
    script = PROGRAMS / f"{name}_numpy.py"
    if script.exists():
        if importable("import numpy"):
            entries.append(("numpy", [sys.executable, str(script)]))
        else:
            print("  (numpy not installed, skipping its row)")
    script = PROGRAMS / f"{name}_torch.py"
    if script.exists():
        if importable("import torch; assert torch.cuda.is_available()"):
            entries.append(("pytorch", [sys.executable, str(script)]))
        else:
            print("  (pytorch with a usable CUDA GPU not found, skipping its row)")

    if not entries:
        print("  (no runnable implementation)")
        return {}

    results: list[tuple[str, float]] = []
    outputs: dict[str, str] = {}
    for label, cmd in entries:
        measured = measure(cmd, reps)
        if measured is None:
            print(f"  ({label}: no usable GPU, skipping its row)")
            continue
        results.append((label, measured[0]))
        outputs[label] = measured[1]

    # Every implementation must agree, or the numbers below compare different work.
    distinct = set(outputs.values())
    if len(distinct) > 1:
        print("  ! implementations disagree on output:")
        for label, output in outputs.items():
            print(f"      {label}: {output.strip()[:60]!r}")
        raise SystemExit(1)

    if not results:
        return {}
    fastest = min(elapsed for _, elapsed in results)
    for label, elapsed in results:
        line = f"  {label:<15}{elapsed * 1000:9.1f} ms   {elapsed / fastest:5.2f}x"
        if startup and label in startup:
            line += f"   net of start-up {(elapsed - startup[label]) * 1000:8.1f} ms"
        print(line)
    return dict(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="benchmarks to run (default: all)")
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS)
    parser.add_argument("--levels", default="0,3", help="comma-separated -O levels for Neuro, C++ and Rust")
    args = parser.parse_args()

    if neuroc() is None:
        print("neuroc not found; run `cargo build --release` first", file=sys.stderr)
        raise SystemExit(1)

    names = args.names or sorted({p.stem for p in PROGRAMS.glob("*.nr")})
    levels = [int(level) for level in args.levels.split(",")]
    startup: dict[str, float] = {}
    if any(name.startswith("gpu_") for name in names):
        startup = bench(STARTUP, args.reps, levels)
    for name in names:
        if name != STARTUP:
            bench(name, args.reps, levels, startup if name.startswith("gpu_") else None)


if __name__ == "__main__":
    main()
