# Benchmarks

A cross-language harness comparing Neuro against C++, Rust, Python, NumPy and PyTorch on
the same program, so a claim about speed can be checked rather than asserted.

## Running

```bash
cargo build --release          # the harness benchmarks the release neuroc
cd benchmarks
uv run python run.py           # every benchmark
uv run python run.py mandelbrot --reps 9 --levels 0,2,3
```

`uv run` builds `benchmarks/.venv` from `pyproject.toml` on first use: Python 3.14, NumPy
and PyTorch, all PyPI wheels. That matters for NumPy, whose rows are only as fast as the BLAS
library it links. A distribution package may link the reference BLAS, about a hundred times
slower at a large matrix product; the wheel bundles OpenBLAS. PyTorch's Linux wheel bundles
CUDA, so it needs only the NVIDIA driver.

The harness builds each benchmark with `neuroc`, the system C++ compiler (`clang++`, else
`g++`) and `rustc`, runs every implementation, and **fails if their output differs**. A
benchmark whose implementations have drifted apart is measuring different work. It reports the
fastest of several runs, since noise only ever adds time. A missing toolchain is skipped with a
note, so the harness still runs where only some of them are installed.

The `gpu_*` benchmarks run their Neuro side as `@gpu` kernels, which needs a Linux `neuroc` and
an NVIDIA GPU. Without them the Neuro rows are skipped with a note. They have no C++ or Rust row:
a CPU loop says nothing about a GPU kernel. Their comparisons are PyTorch on the same GPU and
NumPy on the CPU.

## Adding a benchmark

Drop the files in `programs/`: `<name>.nr`, and any of `<name>.cpp`, `<name>.rs`,
`<name>.py`, `<name>_numpy.py` and `<name>_torch.py`. They must compute the same thing and
print it identically. Write each one the way a programmer of that language would write it for
speed: the i-k-j loop order in a C++ matrix product, a `BufWriter` around Rust's bulk output,
builtins over index loops in Python. The plain `.py` is the language itself; add a
`_numpy.py` where the work vectorizes, since that is what a Python programmer would write
there, and a `_torch.py` for a GPU benchmark, moving the same data between host and device as
the Neuro side does. Prefer a program whose result depends on every iteration. A loop the
optimizer can fold into a constant measures the optimizer, not the language.

## Reading the results

The `x` column is time relative to the fastest implementation of that benchmark. Neuro, C++
and Rust are built at the same `-O` levels, so `neuro -O3`, `clang++ -O3` and `rustc -O3` all
run LLVM's `-O3` pipeline, for the same CPU: `x86-64-v3` (neuroc's default) on an x86-64 host,
the generic CPU elsewhere. C++ is built with `-ffp-contract=off`, since Neuro and Rust never fuse
`a * b + c` on their own. `neuro -O0` is expected to be
slow: it selects trapping arithmetic and runs no optimization pipeline, much like `rustc -O0`
with its debug assertions.

Every row is a whole-program wall time, startup included. A `gpu_*` row also prints its time
net of start-up: the same side's `gpu_startup` program (process start, imports, CUDA context,
one tiny kernel) is timed first and subtracted. Start-up is about 200 ms for a Neuro program,
most of it the CUDA driver, and about 1000 ms for PyTorch's import and CUDA setup, which is most
of each whole-program PyTorch row.

The GPU rows measure code that keeps the host's bits. A reduction folds in the language's lane
order (32 lanes and a halving tree, a run past 4096 in 4096 lanes first), one GPU thread per lane,
in the order the host folds in too, so the two agree bit for bit. Each GPU thread
computes a block of up to 4 × 4 elements of a matrix product, every element summed in order. There
is no shared-memory staging, and tensor cores serve only half-precision and FP8 products, which
these rows do not have.

Run on an idle machine. The compiled rows barely notice other work, but the NumPy rows that call
BLAS do: OpenBLAS starts a thread per logical CPU, and a busy browser on the same machine put
`gpu_mlp`'s NumPy row 55% over its idle time. Pinning the row to some of the performance cores
(`taskset`, with `OPENBLAS_NUM_THREADS`) tells that apart from a real change. GPU rows move about
10% from run to run, so compare two builds interleaved, not from separate runs.
