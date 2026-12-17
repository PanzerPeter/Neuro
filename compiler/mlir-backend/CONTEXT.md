# mlir-backend

## Purpose
Compute every tensor operation, on the CPU and as NVIDIA or AMD GPU kernels: the LLVM backend has
no tensor loops of its own. It consumes `neuro_hir::HirProgram`, in which lowering has outlined each
tensor operation into a function of its own, and builds each one's body from the `linalg`, `tensor`
and `memref` dialects. The module carries on through bufferization and the `llvm` dialect into a
verified inkwell LLVM module, handed to the driver as linkable LLVM IR, which `neuroc` links into
every compile. `lower_program` still emits the debugging view: a `func.func` declaration per
function, or a definition where the body is one this crate builds.

## Toolchain
Every build compiles the crate, so every build needs MLIR 23 in the LLVM 23 prefix (see
Notes, toolchain pinning). CI provisions it on all three OSes: apt.llvm.org on Linux,
Homebrew's `llvm` on macOS, and on Windows a static source build the `setup-llvm` action
caches.

## Entry Points
- `lower_program(&HirProgram) -> Result<String, MlirError>`: walks the typed HIR and returns
  the textual form of a verified module of `func.func` declarations.
- `translate_to_llvm_ir(&HirProgram) -> Result<String, MlirError>`: the same module carried on
  through a bufferization and conversion pipeline into the `llvm` dialect, translated into an
  inkwell LLVM module, LLVM-verified, and returned as textual LLVM IR.
- `lower_for_link(&HirProgram, Overflow, vector_bytes: u64) -> Result<LinkableBodies, MlirError>`: the driver's
  entry. The host body of every outlined function (`HirTarget::FollowsOperands` or
  `HostOperation`) and of every `@gpu(fallback: true)` function's host copy, each defined as
  `__neuro_mlir_<function>`, carried through the same pipeline and returned as LLVM IR with its
  `(function, symbol)` pairs and each checked symbol's `Guard`s (see Notes, integer checks).
  `Overflow::Checked` is the debug tier, where integer overflow is a failed check; `Wrapping` the
  release tier. Empty IR and no pairs when nothing qualifies. A symbol with a tensor result has
  `noalias` on its pointer parameters: it only reads its operands and writes a buffer its caller
  has just allocated, and saying so lets LLVM keep an accumulator in a register once the body is
  inlined. A compound assignment's symbol writes its target in place and has none.
- `lower_for_gpu(&HirProgram, &GpuTarget, Overflow) -> Result<LinkableBodies, MlirError>`: every `@gpu`
  function, `fallback: true` ones included, with the pairs and symbol signatures `lower_for_link` would give it, each symbol
  named `__neuro_gpu_<function>` so a host body and a device body link side by side, but each symbol
  launches its `linalg` ops as GPU kernels for `GpuTarget::Nvidia { chip }` (`nvvm`, PTX) or
  `GpuTarget::Amd { chip }` (`rocdl`, a code object). A `@gpu` body that would not reach
  `lower_for_link` is
  `GpuBodiesNotLowered` with every such function's name and span: running it on the host is what
  `@gpu` forbids. Every buffer a symbol is handed must be device memory, and it allocates a buffer
  between two kernels through `_mlir_memref_to_llvm_alloc` / `_mlir_memref_to_llvm_free`, which
  the caller defines. It also admits every `FollowsOperands` function (a tensor operation lowering
  outlined out of host code) the same way, but leniently: one it cannot lower keeps its host body
  alone and is no error. A half-precision body runs on every chip: where a chip has no `f16` or
  `bf16` conversion, LLVM's NVPTX backend rounds in software, correctly. A `bool` tensor is one `i1` per byte on a
  device as on the host, so a mask runs on either. A float `%` is a device library call too: the
  vendor conversion turns `arith.remf` into the library's exact `fmod`. One whose body is a compound assignment or a `.map` / `.zip` / `.reduce` becomes a
  per-thread launcher instead (`kernel/body/traversal.rs`), as leniently. It lowers every
  `@kernel` function (`HirTarget::Kernel`) to a symbol of the same shape that returns nothing and
  launches the body once per thread. A `<<` checks its amount against the operand's width on the
  debug tier (`GuardKind::ShiftOverflow`, the host's `shift overflow`) and masks it from `-O1` up,
  and so does `.shr(n)`; `.wrapping_*`, `.saturating_*`, a signed integer's `.abs()` and
  `.is_nan()` are the LLVM backend's arithmetic (`scalar_method`). A local `const` is a scalar
  local, and a scalar module constant read by name lowers to its value (`module_constant`). A
  `for` walks `.rev()` and `.step(n)` as the host does: an ascending induction mirrored onto the
  binding, the exit tested on the distance left, and a stride that is not positive failing on
  every tier (`GuardKind::RangeStep`, the host's `range step must be positive`). A `loop` with a
  value and a `match` on an integer, `bool` or `char` store their value through a slot; a `char`
  is an `i32` local (`value_type`), never a parameter. A call to a function, method, closure or
  `@kernel` function is inlined into the calling thread (`kernel/body/calls.rs`); a recursive one
  is refused. A body construct the kernel lowering lacks
  is `KernelBodiesNotLowered`, a `KernelRefusal` (function, construct span, what it is) per
  function. A body calling a math function links the vendor's device math library, which the
  crate embeds (see Notes), so it lowers on every machine; `DeviceLibrariesUnwritten` reports a
  temporary directory the library cannot be written to. `neuroc` calls it for a
  program with a `@gpu`, `@kernel` or `FollowsOperands` function. `build_smoke_module` is
  `pub(crate)` and compiled only under `test`. It builds `func.func @neuro_smoke(index, index) ->
  index` with a single `arith.addi` body, and `bridge`'s tests carry that module across to LLVM
  IR, because it is the one module with a real body rather than only declarations.

## Shared Kernel
- `neuro-hir`: the typed HIR contract `lower_program` consumes.
- `ast-types`: `BinaryOp`, which the HIR's `Binary` expression carries rather than redeclaring.
- `shared-types`: `Span`, which `GpuBodiesNotLowered` carries per refused function.

The crate adds no business logic of its own beyond the lowering; it otherwise uses only
third-party `melior` + `mlir-sys` + `inkwell` + `thiserror` + `tempfile` (the directory the
embedded device math libraries are written to).

`syntax-parsing` and `hir-lowering` are `[dev-dependencies]` only: the `@kernel` tests build
their HIR from source. Never a production dependency.

## Notes
**The MLIR → LLVM crossing.** `translate_to_llvm_ir` runs `llvm_lowering_pipeline()`, named in
text (its two halves, the `BUFFERIZE` constant and `llvm_descent`, are shared with the GPU pipeline, which passes the descent its own `finalize-memref-to-llvm` spelling) and parsed by `melior::utility::parse_pass_pipeline`: melior's typed `one-shot-bufferize`
constructor takes no options, and `buffer-deallocation-pipeline` is a pipeline with no
constructor at all. `bridge::fuse` runs first, as a pass manager of its own between two Rust
rewrites (**Integer checks** below): `linalg-fuse-elementwise-ops` folds an operation whose one
use is the next into it, so `(a + b) * c` is one loop nest (one kernel on a GPU) with no buffer for
the sum; the fused body runs the same operations in the same order, and neither backend contracts a
multiply and an add without fast-math flags, so the bits do not change. The pipeline's entries are
what carry a `linalg` body: `one-shot-bufferize` (with
`bufferize-function-boundaries=true`, or a `func.func` keeps `tensor` in its signature and never
converts, and `function-boundary-type-conversion=identity-layout-map`, so a parameter is a plain
row-major `memref` and a copy into one lowers to `llvm.memcpy` rather than to a runtime-library
call nothing links) rewrites tensor values into `memref` buffers, `buffer-results-to-out-params`
(`modify-public-functions`, since every definition is public, and `hoist-static-allocs`, so a
static result is written straight into the caller's buffer) turns each returned buffer into a
trailing parameter, `buffer-deallocation-pipeline` gives every buffer still allocated inside an
owner, and only then does `convert-linalg-to-loops` (nested under `func.func`, which is
what it is anchored on) produce `scf` loops; run before bufferization it silently leaves the op
alone. The rest is the descent those loops land in: a scheduled contraction's vector transfers
unrolled (`convert-vector-to-scf`) and its tile subviews turned into index arithmetic
(`expand-strided-metadata`, `lower-affine`), then `convert-scf-to-cf`, `convert-vector-to-llvm`,
`finalize-memref-to-llvm`, then `math` / `func` / `arith` / `cf` / `index` / `ub` to LLVM (`convert-math-to-llvm` emits the
`llvm.exp` / `llvm.log` / `llvm.tanh` / `llvm.sin` / `llvm.cos` / `llvm.pow` / `llvm.sqrt` / `llvm.fabs`
intrinsics, and `convert-math-to-libm`, before `convert-func-to-llvm` so its declarations lower too,
turns `math.erf` into an `erff` / `erf` call; the LLVM backend points each of these calls but `sqrt`
and `fabs` at its own host math library, the one a scalar call uses, so host math keeps its bits) and `reconcile-unrealized-casts` last by necessity,
since each conversion leaves `unrealized_conversion_cast` ops at its boundary with the dialects the
others own and the translation rejects any that survive. Pass names in a textual pipeline must be in
the process-global registry, so `new_context` calls `register_all_passes` behind a `Once`.

It then calls `mlirTranslateModuleToLLVMIR`
**directly through `mlir-sys`**: melior does not wrap it, and `mlir-sys` is pinned to
the exact version melior itself depends on so both reach one crate instance and their
`MlirOperation` / `LLVMContextRef` types unify.

The `LLVMContext` the translation builds into is **inkwell's**, and the returned `LLVMModuleRef`
is wrapped by `inkwell::module::Module` (sole owner, disposes on drop) and put through LLVM's
verifier. That is the whole point of the entry point: `mlir-sys` and `llvm-sys` are independent
bindings, and a build where they resolve to different `libLLVM` copies fails at this handoff
rather than miscompiling later. Each binding declares its own opaque `LLVMContextRef` /
`LLVMModuleRef` alias over the same C type, so the pointers are cast across.

`register_all_llvm_translations` runs in `new_context()` for every path, not only the translating
one: the translation interfaces have to be on the context that *built* the module.

**Toolchain pinning.** The root `Cargo.toml` pins the `melior` line built on MLIR 23, through `mlir-sys`. `mlir-sys` carries no `llvm-sys` dependency and no Cargo
`links` key clashing with inkwell's. It finds MLIR by running
`$MLIR_SYS_230_PREFIX/bin/llvm-config`, so MLIR has to be installed into the same prefix as the
LLVM that `LLVM_SYS_231_PREFIX` names; `TABLEGEN_230_PREFIX` names that prefix too. One prefix
means both bindings load one `libLLVM` 23, which the crossing above depends on. On Ubuntu,
apt.llvm.org's `libmlir-23-dev` installs MLIR beside LLVM under `/usr/lib/llvm-23`. Homebrew's
`llvm` builds MLIR in. Arch has no package that fits (`aur/mlir` builds no `libMLIR-C`) and no
Windows release carries MLIR, so on both it is a static source build of LLVM with MLIR in one
prefix. `mlir-sys` uses Rust 2024 let-chains in its build script, which the workspace MSRV
covers.

**The GPU pipeline.** `lower_for_gpu` builds the `lower_for_link` module and swaps the middle of
the CPU pipeline: `scf-forall-to-parallel` (a scheduled contraction's per-thread blocks),
`convert-linalg-to-parallel-loops`, `convert-vector-to-scf`, `scf-parallel-loop-tiling` (guarded rather
than clamped, so the outer loop maps to blocks and the inner to threads), `gpu-map-parallel-loops`,
`convert-parallel-loops-to-gpu`, `gpu-kernel-outlining`,
`gpu-async-region` (a body's launches chain on one stream with a single wait at its end, instead
of a stream created, waited on and destroyed per launch), then
`nvvm-attach-target` / `rocdl-attach-target` with the chip and `convert-gpu-to-nvvm` /
`convert-gpu-to-rocdl` inside each `gpu.module`, after `expand-strided-metadata`, `lower-affine`
and `convert-vector-to-llvm` there, since the vendor conversion handles neither a block's subviews
nor its vectors. `lower-affine` is added for the index arithmetic
the GPU mapping writes; `gpu-to-llvm` turns each launch into calls to MLIR's GPU runtime ABI
(`mgpuModuleLoad[JIT]`, `mgpuLaunchKernel`, `mgpuStream*`), which the IR declares and nothing in
this crate defines. `fuse`, then bufferization (`BUFFERIZE`), run as pipelines of their own first, then
`tensor_mma::define` adds the tensor-core kernels' bodies (**Tensor cores** below), then the rest.
A module with an FP8 kernel attaches its target with `features=+ptx84` below sm_100
(`target_features`): LLVM's default PTX version for sm_89 and sm_90 has no FP8 `mma.sync`, and
instruction selection aborts.

**Dynamic results are hoisted too.** `buffer-results-to-out-params` runs with
`hoist-dynamic-allocs`, so a result with a run-time extent is written straight into the caller's
out-param, which the LLVM backend sizes from the same operand extents (`result_extents`). Without
it the body allocated its own buffer and copied it out with a host `llvm.memcpy`, which a device
body cannot run; `assert_launches_on_gpu` checks no such copy is left. So a body with a dynamic
result runs on the device like any other `linalg` body, its launches sized at run time. Verified
bit-exact against the host on an RTX 5070 for an operator, a slice, a contraction, elementwise
math, an axis reduction, a sort and an argsort, as well as the earlier dynamic-input cases (a sum
and mean of dynamic length, a dynamic contraction, a top-k). The per-thread launchers
(`kernel/mod.rs`) size their grid at compile time, so `follows_operands` keeps the host body for
any signature with a run-time extent (`has_dynamic_tensor`).

**Tiling, per function.** Tile sizes are read by loop axis from the outermost, so one list fits one
rank; `tiling` picks a function's from its widest tensor and functions that differ lower as
separate modules. Ranks 1 to 3 take `mapping-policy=innermost-first` (absent from LLVM 20), which puts
the innermost axis on thread x, 32 wide, so a warp reads 128 contiguous bytes: `256`, `8,32` and
`1,8,32`, 256 threads a block. The default policy put the outermost axis on x, so a warp strode
across rows, and a wide tensor asked grid y for more than its 65,535 blocks. An outer axis too long
for grid y or z in those tiles, and any rank past 3 (whose innermost axis no policy maps), keep
the old `16,16` outermost-first tiling, where the long axis sits on grid x. A loop of lower rank
than its function's tiling (a reduction's result) still launches, with fewer threads a block. `gpu-module-to-binary` runs as a second pass manager so a missing `ld.lld` is
`GpuSerializationFailed` and a lowering bug stays `PassPipelineFailed`. NVIDIA embeds PTX (`isa`),
which the CUDA driver JITs for its GPU, so a compile needs no CUDA toolkit. AMD embeds a code
object (`bin`): HIP cannot load assembly, and linking one runs `$ROCM_PATH/llvm/bin/ld.lld`. The
chip must be one LLVM 23 has a processor model for (`NVIDIA_CHIPS` / `AMD_CHIPS`), or it is
`InvalidGpuChip`: LLVM only warns about an unknown one and then crashes selecting AMD
instructions, and the list also keeps anything but a plain name out of the pipeline text the
chip is spliced into. The host symbol keeps `lower_for_link`'s exploded-descriptor signature, so one
LLVM-backend wrapper serves either path; the pointers it passes must be device memory, which the
wrapper stages.

**`@kernel` launchers.** `kernel/mod.rs` writes each `@kernel` function as MLIR text, parsed
with `Module::parse`: a `func.func` taking `memref`s for its tensors, the grid (per axis,
`ceil(extent / threads)` blocks over the first `&mut` tensor's extents, 1 past its rank; no launch
at all for a zero extent), and a `gpu.launch` whose region `kernel/body.rs` emits. Text rather
than builders because `gpu.launch` has segmented operands and a twelve-argument region. This is
device code the LLVM backend cannot emit, so it is not a second host scalar codegen. Locals and
the values of `if` / `&&` / `||` / blocks are `memref.alloca` slots hoisted to the region's
entry; control flow is `cf` branches, so loops carry nothing in SSA and `break` / `continue` /
`return` are branches (`return` to the block holding `gpu.terminator`). Every tensor index is
widened to `i64` (sign-extended when signed, so a negative one fails the same `ult` test) and
bounds-checked. Integer arithmetic has the host's checks (`checked_int`): a zero divisor on every
tier, and an overflow (through LLVM's `with.overflow` intrinsics) and `MIN / -1` on the debug
tier, where the release tier wraps; a failed one stops the kernel (`Failure::Stop`). The guard is `cf.assert` on NVIDIA and a trap block on AMD, whose ROCDL lowering
has no `cf.assert`; the trap block branches on, since `gpu.launch` wants every exiting block to
end in `gpu.terminator`. `thread_id` is `block_id * threads[axis] + gpu.thread_id` with the block
size as a constant, cast from `index` to the `i64` its `u64` reads as, because `gpu.block_dim` lowers to a ROCm device-library call. Float to integer
casts saturate through `llvm.call_intrinsic "llvm.fptosi.sat..."`, as on the host. A `KernelPartition` runs its body in each thread whose global position is
inside the grid tensor; the thread's number is that position read row-major, and its run of
`out` starts at `number * chunk`, `chunk` being `out`'s element count over the grid tensor's (a
count the grid cannot share is a refusal, which reaches only a generic instance, the checker
having caught the rest). `slice` is a `Binding::Slice`: `slice[i]` is checked against `chunk`
and then turned from `base + i` back into one index per axis with `divui` / `remui` by constant
strides (no `memref.collapse_shape`), and `slice.len()` is the constant `chunk`. The body's
`return` branches to the block after the partition. A slice view's length is an SSA value, so
`slice.slice(a..b)` (checked against the view), a view bound to a local and one passed to a
function are views too, and `for x in slice` walks one.

**Kernel values and calls.** A struct, tuple, array or enum local is a `Place` over a `Store`
(`kernel/body/values.rs`): one `memref.alloca` per scalar leaf, an array stored struct of arrays
with its extent as a leading axis, an enum as its `i32` tag plus one slot per (payload position,
type). A whole value moves leaf by leaf. A value-producing construct writes into a `Sink`, a slot
or a place. A call (`kernel/body/calls.rs`) is inlined: the callee's parameters bound to the
arguments (an aggregate copied, a `&` one aliased, a `KernelOut` or slice passed as itself), its
`return` a branch to the code after the call, its value stored into the caller's sink. Inlining
leaves no call ABI and no local-memory frame. A callee already being inlined is a recursive
call, refused. A `@kernel` callee runs in the caller's threads, with the caller's grid. A computed
tensor (`tensor_binding` on anything but a parameter) is refused as `WHOLE_TENSOR`. A closure
local is a `Binding::Closure` inlined at each call. `match` (`kernel/body/matches.rs`) tests a
scalar, tuple, struct or enum subject pattern by pattern, and `val ... else` takes the same tests.
`for` over an array, a slice or `.enumerate()` is `kernel/body/iteration.rs`. A whole grid position
is a tuple of three `u64` in HIR, a value like any other. `f16` and `bf16` locals compute in `f32`
and round back, as the host does. The launchers run a pipeline of their own (`kernel_lowering_pipeline`: outline,
async region, vendor attach and conversion, the shared descent) with no bufferization prefix,
because `buffer-deallocation-pipeline` refuses unstructured loops and `gpu.launch_func`; the
`@gpu` module and the kernel module are translated separately and linked in one LLVM context
(`translate_llvm_dialects`).

**GPU memory.** The descent runs `finalize-memref-to-llvm{use-generic-functions=true}`, so a buffer
bufferization allocates between two kernels (the product in `(a @ b) * c`, since a contraction
does not fuse into its consumer) calls `_mlir_memref_to_llvm_alloc` / `_mlir_memref_to_llvm_free`
instead of `malloc` / `free`, and the LLVM backend defines those as its device allocator. Only the kernels read or write these buffers.
An operation writing a rank-0 buffer has no parallel axis, so the GPU mapping would leave it in
the launcher, on the host against device buffers. `one_thread_scalars` runs on the bufferized
module and puts each such top-level `linalg` operation in an `scf.parallel` of one iteration,
which maps to one GPU thread computing it in the host's order. The admission rule
`build_linkable_module` takes admits every outlined and `GpuOrHost` function on the CPU path and
every `Gpu`, `GpuOrHost` and `FollowsOperands` one on the GPU path, and `refused_bodies` turns a
`@gpu` function left out into the error.

**Reductions.** `tensor_reduce::build_reduce` lowers `.sum()` / `.mean()` / `.max()` / `.min()`,
for the host and a GPU alike. A dynamic run's length is multiplied out at run time (`run_length`),
and a mean divides by it (`count_of`). A half-precision source is widened to `f32` first
(`cast_elements`), folded there and the result rounded back once, so a long sum does not stall
where a 16-bit total stops growing. A rank-0 result (a rank-1 axis reduction) folds its lanes'
partials in one GPU thread (`one_thread_scalars`). A whole-tensor reduction arrives boxed in a one-element
`TensorLiteral` (a GPU body returns buffers only) and becomes a reduction into `tensor<1xT>` with
one parallel axis of extent 1.

A float run folds in the language's order, the same on every side, so the host and a GPU give the
same bits. A run of at most `neuro_hir::REDUCE_LANES` folds in `neuro_hir::SHORT_LANES` (32) lanes,
each starting at the fold's identity (`-0.0` for a sum, a NaN for `.max()` / `.min()`, which every
number replaces), lane `l` folding run positions `l + k * 32`; `build_tree` then combines the 32
lanes by halving in one all-parallel generic per result element that reads them with
`tensor.extract`. On a GPU, and on the host for a dynamic run, a run shorter than 32 or one whose
kept axes are dynamic, `build_lanes` writes the partials (the result's axes, then the lanes) in one
all-parallel generic whose body runs an `scf.for` over the lane's rows, a position past the run's
end keeping the accumulator. On the host otherwise, `build_host_short` fills the partials (the
source's shape with 32 lanes in the reduced axis's place, a whole tensor collapsed to rank 1),
reshapes the run's whole rows into (row, lane) with `tensor.extract_slice` and
`tensor.expand_shape`, folds them in one generic with the row axis `reduction` and the lane loop
innermost, which vectorizes, and folds a ragged tail row in one more pass. A run longer than
`REDUCE_LANES` first folds in 4096 lanes, lane `l` over `l + k * REDUCE_LANES`, the lane's own
first element seeding it; the partials' lane axis is then the run the 32 lanes fold. On a GPU
`build_lanes` writes those partials too, one thread per lane, the lane axis innermost so a warp
reads contiguous memory; the generic has no input, so `linalg-fuse-elementwise-ops` cannot fold it
into the next one and put it back on one thread. The host (`build_host_lanes`) runs the same
per-lane order with the loops nested the other way: a first generic seeds every lane from row 0
and folds row 1, an `scf.for` over the remaining full rows carries the partials through one
all-parallel generic per row, and a last generic folds a ragged tail, the partials in the
source's layout. A last-axis run of at most `HOST_LANE_ROW_LOOP_MAX_ROWS` (16) rows of 4096 lanes
takes the device shape on the host too: each lane's partial then stays in a register through its
rows. A float run of dynamic length always takes the 4096-lane pass, with `min(length,
REDUCE_LANES)` lanes: every lane starts inside the run, so a short run's lanes are its elements in
order and the 32 lanes after give a short static run's bits.

An integer run folds left to right at any length, in one `linalg.generic` whose index space is
the result's axes (`parallel`) followed by the reduced ones (`reduction`), seeded with 0 for a sum
and the run's first element for `.max()` / `.min()`, whose fold keeps the element when it sorts
before the accumulator. A sum carries the overflow check, and where an overflow is caught
depends on the order. On the host an axis reduction's index space keeps the source's own axis
order, so reducing an outer axis reads the source row by row over independent accumulators. A
mean divides by the run length in a third generic; an integer mean divides as integer `/` does,
in 64 bits beside an `i64` count so a run longer than the element's range still divides by its
true length, and narrows back.

**Positions.** `.argmax()` / `.argmin()` arrive as a `TensorReduce` whose op is `ArgMax` /
`ArgMin`, and `tensor_reduce::build_reduce` hands them to `tensor_position::build_position`. It
writes two destinations in one `linalg.generic`: the best element and its run position, seeded
with the run's first element and position 0. The fold takes a later element only if it strictly
precedes the best one under `precedes` (reversed for `.argmax`), so a tie keeps the first
position and NaN never wins over a number. The position is `index_cast` to `i32`. A
half-precision source is widened to `f32` first. Host and GPU share the body; only the index space
differs, as for the reductions above.

**Sorts.** `tensor_sort::build_sort` lowers `.sort()` / `.argsort()` / `.topk()` by building
the stable order of every run (a tensor of run positions shaped like the source), then one
all-parallel gather per output that reads through it: the element, or the position as
`index_cast` to `i32`. `.topk` gathers only its `k` positions. Any stable sort under one
comparator gives the same order, so the algorithm is never observable. The element kind is
`Element::computed`, so a half-precision run sorts by merge sort, its keys compared with `cmpf`
as they are (exact, nothing to widen).

- *Host (`tensor_sort/host.rs`).* One `scf.for` over the runs, its count and each run's
  coordinates computed from the run-time extents, so a dynamic axis anywhere is no different.
  Each run is sorted into memref buffers, handed over as a tensor once at the end. An integer run
  at least `RADIX_BUCKETS` (256) long takes LSD radix (`radix.rs`): one byte a pass (count,
  prefix, place), the key's sign bit flipped when signed and every bit when descending, the passes
  writing the output and a scratch buffer in turn so the last writes the output. Any other run
  takes a sequential bottom-up merge: `ceil(log2(n))` passes (a constant for a static run, the bit
  length of `n - 1` via `math.ctlz` for a dynamic one), each walking every pair of blocks in step,
  positions and keys side by side, so O(n log n) comparisons and no out-of-order source reads.
  The passes run two at a time between two buffer pairs named statically (pass `2p + 1` is an
  `scf.if`), the first pair chosen by `arith.select` on the pass parity so the last pass writes
  the output. An integer run of dynamic length makes the radix-or-merge choice in an `scf.if`.
- *GPU merge sort.* Bottom-up, one all-parallel `linalg.generic` per doubling of the
  block width (`ceil(log2(extent))` of them, none for a run of one; a dynamic run runs them as a
  loop, below). Each point finds the run
  position it holds by a merge-path binary search over the pair of blocks it merges, a fixed-count
  `scf.for` inside the body, reading the previous order and the source with `tensor.extract`.
  O(n log² n) comparisons a run, the price of a thread per position. A device body cannot take
  the host's loops: loops outside `linalg` would run on the host against device memory.
- *Dynamic GPU runs.* A run whose length is dynamic has no static pass count. Its passes are an
  `scf.for` over `ceil(log2(n))`, run two at a time between two buffers that the loop names
  statically: pass `2p` reads the first and writes the second, pass `2p + 1` is an `scf.if` back,
  and an odd count copies the answer into the first. No value is carried through the loop:
  bufferization copies a swapped loop-carried buffer on each iteration, and on a device those
  copies run on the host. The starting order is the identity.

Both merges put a right element first only if it strictly precedes (`precedes`, the LLVM
backend's comparator with NaN last, which the `.max()` / `.min()` fold also uses), which keeps
them stable.

A `.topk` body returns two tensors, so a defined function's tuple of tensors
is one MLIR result per tensor, each its own out-param after bufferization, and `linkable_result`
admits it, as it admits the `i32` indices tensor a sort writes.

**Joins.** `tensor_join::build_join` lowers `Tensor::concat` / `Tensor::stack` to one
all-parallel `linalg.generic` with no inputs over the result. The body compares the position
along the joined axis with where each part ends, in order, and an `scf.if` nest reads the one part
that holds the element with `tensor.extract`: a concat at that position less where the part
starts, a stack with the joined axis dropped. A part of extent 0 is never read, and a dynamic
part's extent is read with `tensor.dim`. Only `arith`, `scf` and `tensor` ops, so a GPU body takes
it too. `.split_at` arrives as two slices and needs nothing here.

**Gathers.** `tensor_gather::build_gather` lowers `.gather` to one all-parallel `linalg.generic`
with no inputs over the result. A result position's coordinates on the inserted axes read the
index with `tensor.extract`, the rest locate the object element around it. The index is
sign-extended to an `index` and compared unsigned with the gathered extent (a static constant or
`tensor.dim`), so a negative one fails too; a failure is `Lowering::index_check`
(`GuardKind::IndexOutOfBounds`, every tier, the host's `tensor index out of bounds`), and an
`scf.if` reads the object only for an index inside the axis, yielding the destination's own
element otherwise. Only `arith`, `scf`, `tensor` and the status word's atomic, so a GPU body takes
it too.

**Casts.** `.cast::<U>()` arrives as `HirExprKind::Cast` with tensor types, and
`tensor_cast::build_cast` lowers it to one all-parallel `linalg.generic` whose body is `convert`,
the conversion `as` performs on a scalar. Integers widen by sign, narrow by truncation, and share
their bits when only the sign differs. A float becomes an integer truncated toward zero and
saturated at the type's ends, NaN giving 0: an `fptosi` / `fptoui` wrapped in `cmpf` and `select`,
so only `arith` is needed and a GPU body takes it too. A half converts through the `f32` that holds
it exactly, and `f16` and `bf16` convert to each other the same way. An FP8 element is its byte in
an `i8` (`map_type`); `tensor_fp8.rs` decodes it exactly to `f32` and encodes from an `f64` with one
rounding to nearest, ties to even, saturating `f8e4m3` at ±448 and overflowing `f8e5m2` to
infinity, all in `arith` so a GPU body takes it too. `cast_elements`, which widens
a half-precision operand elsewhere in this crate, calls `convert` as well, and so does
`widen_operand`, through which `@` and `einsum` decode FP8 operands of either format to the `f32`
they accumulate in.

**Math, layouts and contractions.** `build_expression` also lowers elementwise math
(`tensor_math.rs`: one `linalg.generic` whose body is the `math` dialect op of the function's
name, `.pow`'s exponent and `.clamp`'s bounds scalars every point reads, `clamp` `arith.maximumf`
then `arith.minimumf`, `sign` two compares; a half-precision operand
is widened to `f32` and the result rounded back, as the LLVM backend computed a scalar one), slices and permuting
shape casts (`tensor_layout.rs`: a permute is an input map; a slice is a generic with no inputs
whose body reads the source with `tensor.extract` at `start + d * step`, from `end - 1` down when
reversed, and a position axis at one index; an order-preserving shape cast that only inserts or
drops extent-1 axes, such as a reduction's `keep: true`, is a copy whose input map reads a
dropped axis at 0 (`build_unit_reshape`), and a reshape that regroups static axes is a copy
whose input map reads each element at the result's row-major position, divided back into source
indices by `floordiv` and `mod` (`regroup_map`); a `collapse_shape` / `expand_shape` view would
leave the launcher copying a returned result on the host) and `einsum` (`tensor_einsum.rs`: output letters
`parallel`, contracted letters `reduction` in letter order, a `+0.0` fill, operands multiplied left
to right and added to the accumulator, the LLVM backend's order exactly; a full contraction
arrives boxed in `[1]` and gets one leading parallel dimension of extent 1, while one typed as a
rank-0 tensor, a `...` over no axes, needs no box). A slice position is a
literal inside its axis, or, only for an outlined target, an integer parameter the call site has
checked, since a GPU body cannot stop the program. A `From { start }` axis is read from `start` on
and survives at the source's run-time extent less `start`, and a constant range on a dynamic axis keeps its static extent (its end is checked by the
call site). A literal position on a dynamic axis is refused here: nothing can check it, and an
outlined body never carries one (the call site passes every position as a checked parameter).

**Masks.** `tensor_mask.rs` lowers what produces or reads a `bool` tensor. `build_mask` (reached
from `build_expression`) makes a comparison, `&` / `|` / `^`, `~`, `.select` and a float tensor's
`.is_nan()` one `linalg.generic` each, every operand read with the trailing-axis broadcast and a
scalar read at every point (`scalar_constant` takes a `bool` literal, and a negated numeric
literal folds to a constant). A comparison is in the operands' own type, a half-precision one
widened to `f32` first; a float one is ordered, so NaN compares false, `!=` included, as the scalar
operators do. `.is_nan()` is `cmpf uno` of the element with itself. `build_mask_reduce` (reached
first from `tensor_reduce.rs`) folds a whole mask in row-major order into the outlined body's `[1]`
box: `ori` from `false` for `.any()`, `andi` from `true` for `.all()`, a `u64` count from 0 for
`.count()`. Each is exact in any order, so none takes lanes. `mask_logic` is the element body
`tensor_compound.rs` writes for `&=` / `|=` / `^=`, and a device compound launcher uses
`andi` / `ori` / `xori` the same way. A `@kernel` body refuses `IsNan` on a tensor; a scalar
`.is_nan()` there is the LLVM backend's arithmetic as before.

**Per-thread launchers for outlined bodies.** A `FollowsOperands` function whose body is a compound
assignment (through `*__operand1`) or a traversal is written as MLIR text like a `@kernel`
(`kernel/body/traversal.rs`, a child of `body.rs` so it shares `BodyEmitter`; the traversal's
function value, the host body's way to call it, is a launcher parameter left unread): a compound
assignment and a `.map` / `.zip` run one thread per element (256 a block, the position row-major
delinearized), each reading its element(s), and either updating the `&mut` target in place (the
value read with the host's trailing-axis broadcast) or calling the closure and storing to the
result out-param; a `.reduce` runs one thread folding the closure over the buffer in row-major
order into a `[1]` out-param. The closure is the lifted `HirClosure` the body's `Closure`
expression names, inlined with its parameters bound to the loaded elements; a function passed by
name arrives as a forwarding closure and is inlined the same way. A scalar capture is the launcher
parameter of its name, a tensor capture a borrowed `memref` parameter, and a struct, tuple or
array capture is rebuilt from one scalar parameter per leaf, named by its path (`p.x`, `t.0`)
(`gathered_capture`). The emitter runs with `Failure::Report` there: a failed integer
check lowers the launcher's `%status` word (a parameter between the others and the result) to its
key and the thread leaves the launch, and `return` with a value stores into the call's result
slot. A body it refuses leaves the function to the host, as does one whose function is a
parameter (passed through a local). `BodyEmitter`
also lowers scalar math functions (`math.*`, `sign` as selects) for `@kernel` bodies.

**The embedded device math libraries.** A `math` op inside a `gpu.module` becomes a call into
libdevice (NVIDIA) or ocml (AMD), which `gpu-module-to-binary` links from its toolkit path. The
crate carries the bitcode in `device-libs/` (`include_bytes!` in `gpu.rs`, notices beside it, shipped
in the release tarball's `licenses/`). `device_toolkit` writes the target's files into a
`tempfile` directory laid out as MLIR searches (`nvvm/libdevice/libdevice.10.bc`,
`amdgcn/bitcode/{ocml,ockl}.bc`), and `binary_pass` names it as the pass's quoted `toolkit`, so the
`CUDA_*` and `ROCM_*` variables no longer reach the lookup and a toolkit missing its library breaks
nothing. An AMD code object is still linked by ROCm's `ld.lld`, so on Unix the directory's `llvm`
is a symlink to `$ROCM_PATH/llvm` (`ROCM_ROOT`, `ROCM_HOME`, then `/opt/rocm`) when that exists.
libdevice's `__nv_sqrtf` picks `sqrt.approx.f32` unless NVVM reflection answers 1 for
`__CUDA_PREC_SQRT`; `precise_sqrt` passes `-nvvm-reflect-add=__CUDA_PREC_SQRT=1` to
`LLVMParseCommandLineOptions` once per process, so a device `.sqrt()` is correctly rounded.
`.abs()` calls no library: on the device side (`Side::Device` in `tensor_math.rs`, and every
`@kernel` body) it is the sign bit cleared through `arith.bitcast` and `arith.andi`, which is
`fabs` bit for bit, and `.clamp` is `arith.maximumf` then `arith.minimumf`. `llvm.intr.fabs` /
`llvm.intr.sqrt` are not an option: the vendor conversions mark both illegal and want the
library call.

**Tensor arithmetic and the bodies above.** `tensor_arithmetic::build_body` turns a
function whose statements are `val` bindings and a final `return` or tail expression over the
operations above and element-wise `+ - * / %` on tensors into a `func.func` definition. An
operand may be borrowed: a `&Tensor` or `&mut Tensor` parameter is a tensor block argument
(`read_type`, which also gives the defined function's signature), and `&a` lowers to `a`, since
reading is all an operand does. A body that hands back one of its arguments unchanged is refused,
since it performs no arithmetic and linking it would copy a buffer the LLVM backend returns as is.
`build_body` takes a `Side`: for the host it first tries the two bodies a GPU cannot run, below. The
definition is one `tensor.empty` destination plus one
`linalg.generic` per operator, with one indexing map per operand, all-`parallel` iterators, and
an `arith` body terminated by `linalg.yield`. `@` is the exception and is described below. Every
element goes through `Lowering::arith` (`guards.rs`): a float one is the `arith` float operation
(`remf` for `%`), an integer one adds the LLVM backend's checks (`%` reports a remainder by zero
where `/` reports a division by zero), and a half-precision one (`Element::Half`) widens both
operands to `f32`, computes there and rounds the answer back, once per operation, as the LLVM
backend computed one.

**Compound assignment, on the host.** `tensor_compound.rs` turns a body that is one
`TensorCompoundAssign` through its `&mut` parameter into a `linalg.generic` over `memref`s: the
value (a buffer, or a scalar every element reads) in, the target's own buffer out, each element
computed with the host's checks, the target's element on the left. A tensor is a value, so writing
one in place would mean trusting bufferization not to copy it; a `memref` is the buffer the
`&mut` names. The function returns nothing.

**Traversals, on the host.** `tensor_apply.rs` turns a body that is one `.map` / `.zip`, or a
`.reduce` boxed in `[1]`, into a `linalg.generic` whose body calls the traversal's function
through its value: the outlined function's one parameter of function type, a
`!llvm.struct<(ptr, ptr)>` split once outside the loop, the environment passed ahead of the
elements, as the LLVM backend calls a function value. The function is the LLVM backend's code, so
the generic's row-major loops are the order a function with side effects sees the elements in.
`.reduce` seeds a `[1]` destination with `init` and folds every source axis as a reduction.

**Integer checks.** The LLVM backend panics on an integer overflow on the debug tier and on a zero
divisor on every tier, naming the operator. A body here can neither panic nor render a location,
and a GPU cannot stop the program at all, so a checked body takes a `memref<1xi64>` status word
after its parameters (added to its entry block on first use, so the defined signature comes from
the block's arguments). Its caller fills the word with all ones; a failed check lowers it with
`memref.atomic_rmw minu` to a key: the operation's number on top, the element's row-major position
in the middle (a division's alone, the one operation whose two checks report different
diagnostics) and the check's number, counted from 1, at the bottom. The two numbers each take
`site_bits` of the body's check count, the fewest that leave the all-ones word numbering no check,
so a body carries any number of checks; the position takes the bits between.
The min therefore keeps the failure the host meets first (operations run one after another,
elements in row-major order), whichever thread wrote it. The checks travel as
`LinkableBodies::guards` and the caller panics for the one left. A failed divisor is replaced by 1
so the body stays defined. A `.gather` index outside its axis is a check of the same kind, on
every tier.
A check is built pure: a `builtin.unrealized_conversion_cast` that passes its value through and
carries the failure bit, the status word and the position as extra operands, tagged with its
numbers. `guards::finish` turns the numbers into the key's fixed bits once `build_body` knows the
count. Being pure, a fused producer is erased, so every check runs once, in the fused loop, and a
chain of n checked operations carries n checks. `guards::expand_checks` rewrites each cast into an
`scf.if` around the status store: in `bridge::fuse`, first for a function-level statement nothing
reads (fusion would erase it, checks and all), then for every check after fusion. `lower_program`
expands them too, so its text shows the stores. An outlined `@kernel` body's text writes the
position's shift as `SITE_BITS_MARK`, replaced once its check count is known.

**Broadcasting is per-operand indexing maps.** Operand shapes align at their *trailing* axis,
so an operand of lower rank supplies the innermost axes and its map simply omits the leading
result dimensions. An extent of 1 against a larger result extent is stretched: that axis maps
to the constant `0`, so the operand is read at index 0 at every point the result axis covers. A
scalar operand of the element type has no index space at all and maps to `()`, which is how
`linalg.generic` hands one value to every point. A scalar operand is a parameter or, in a `@gpu`
body (lowered whole, without the outliner that makes host constants parameters), an `f32`, `f64`
or integer literal, which becomes an `arith.constant`. The destination always keeps the identity map;
that is what makes the operation element-wise rather than a gather. Any other mismatch (an
extent neither equal nor 1, an operand outranking the result, or a different element type) is
a shape error the frontend owns, so it answers `Ok(None)` rather than being lowered wrongly.

**A dynamic extent is read off an operand at run time.** Every body takes its extents through
`result_extents` (`tensor_arithmetic.rs`): a static axis is its constant, and a `?` axis is the
`tensor.dim` (`memref.dim` for a `&mut` target) of the first operand that walks that axis, at
that operand's own position for it. `dynamic_sizes` gives the `index` operands `tensor.empty`
takes, one per dynamic axis in order. A *stretched* operand cannot supply one: it is size 1
there and says nothing about the result. For the same reason a `?` operand extent is never
stretched (nothing here can prove it is 1 at run time, and guessing wrong would silently read
the wrong element). A result axis no operand walks leaves the function a declaration, which
the frontend's shape rules rule out for every operation it accepts.

`Extent` is a constant or such an `index` value. Loops and checks that need a run-time extent
(a row-major position for a division's diagnostic, a reduction's run length, a sort's pass
count) read it from `Extent::index`, and a body captures the outer value freely.

It answers `Ok(None)`, meaning "leave this function a declaration", for anything else. Scalar
code stays the LLVM backend's: an outlined body reads its scalars, literals included, as
parameters, so nothing here lowers a literal. For an outlined function `None` is a compiler bug,
which `neuroc` reports at the operation.

**A matrix product is a contracting `linalg.generic`.** `build_matmul` reads `@` instead of the
element-wise path and emits the canonical three-operation shape: a `tensor.empty`, a
`linalg.generic` that fills it with the element's zero from an `arith.constant` scalar input, and
a second one whose index space is `(batch.., row, column, contracted)`: on a plain product the maps
are `(d0, d2)` / `(d2, d1)` / `(d0, d1)` with iterators `parallel, parallel, reduction`, and a
contraction-step body (`Lowering::multiply_add`: one `math.fma` for a float element, a checked
multiply then a checked add for an integer one). Batch axes lead the index space; an operand reads a stretched one at
index 0 and does not read one it lacks (`contraction_axes`). The fill is
not optional: a reduction READS its destination at every point, and `tensor.empty` is undefined
memory. Named `linalg.matmul` and `linalg.fill` are still not reachable (melior's ODS module
generates from `LinalgOps.td` only) so all three go through the one `generic_op` builder, which
takes its operand split, maps, iterators and body region as arguments. A dynamic batch or row
or column axis is sized from the operand that walks it, as elsewhere. The contracted axis needs
no size: it appears in both operands, so `linalg` takes its trip count from them, and a dynamic
one lowers the same way a static one does. The shapes themselves (`contraction_axes`) are the
frontend's rule: a `?` axis matches only the same `?` axis on the other side.

**Contractions are scheduled (`schedule.rs`).** `build_matmul` and `build_einsum` tag their
contracting generic with tile sizes (`neuro.tiles`, `neuro.peel`, `neuro.vectorize`) when its body
carries no integer check, no `einsum` operand repeats a letter, and every extent it tiles is
static (a dynamic one keeps the naive nest: the blocks divide static extents). A half-precision
contraction is built over its operands widened to `f32` (`cast_elements`), accumulates in `f32`
and narrows each result element once at the end, so it is tagged as the `f32` contraction it is.
`lower_for_link` and `lower_for_gpu` call `schedule::apply` on the module they lower, before
bufferization: it reads the distinct tags back with a walk, writes one transform-dialect script
and runs it through `mlirTransformApplyNamedSequence` (melior wraps no interpreter). On the host
the result axes tile into a register block of 4 rows by 4 vector registers of columns
(`tile_using_for`), a register being `lower_for_link`'s `vector_bytes`, carried as
`Side::Host(vector_bytes)` (paths with no target CPU, such as `lower_program`, use the 16-byte
`BASELINE_VECTOR_BYTES`),
an axis the block does not divide is peeled, then each block, peeled copies included, gets a loop
of step 1 per contracted letter. `fold_unit_extent_dims_via_slices`, applied inside the innermost
letter loop only, drops the letters, now of extent 1, so the block has no reduction left: the
vectorizer recognizes no `math.fma` combiner, but vectorizes it as an element-wise op. Applied to
the whole function, the fold would also reshape the unscheduled operations, which then no longer
become GPU kernels. The fold replaces each block, and the transform handles follow the replacement
to `vectorize` (the tags are not copied onto it). Then `hoist_loop_invariant_subsets` lifts the
accumulator into the contracted loops' iteration arguments, so it stays in registers, and
`fold_tensor_subset_ops_into_vector_transfers` reads and writes it through the fold's rank-reducing
slices directly: a strided slice left standing bufferizes as a copy into a fresh buffer, which a
GPU kernel cannot lower. On a GPU the block is up to 4
x 4 per thread, sized to divide its axes (`tile_using_forall`, never peeled), and a contraction
one block would cover whole is left untagged: a one-iteration `scf.forall` folds into its body and
would run in the host launcher. Each element still adds its products one at a time in contracted
order from the fill's zero, each step one fused multiply-add rounded once, so every result keeps
the naive nest's bits on both sides. No vendor BLAS, and no tensor cores for `f32` or `f64`: both
split the contracted extent or reorder its terms. A half-precision or FP8 product on
a chip with matrix units takes the next path instead. The producer of an operand is never fused in
(`structured.fuse` would recompute a chained product per block), and the fill stays a loop of its
own. `build_linkable_module` returns the unscheduled module, which is what the construction tests
read.

**Tensor cores (`tensor_mma.rs`).** `Side::Device` carries the chip's `MatrixUnits`
(`GpuTarget::matrix_units`: `f16` and `bf16` from sm_80, FP8 from sm_89, none on AMD). When they
admit both operand formats, `build_matmul` builds no `linalg` contraction. It calls a private
function with the operands' buffers and a fresh result buffer (`build_product`), and `lower.rs`
declares that function from the `Helper` the body collected, one per operand shape. The
function's body is MLIR text: a `gpu.launch` of 128-thread blocks, each computing a 64 x 64 tile
of one batch matrix with `nvvm.mma.sync` (`m16n8k16` for half, `m16n8k32` for FP8), staging both
operands in workgroup memory and accumulating in `f32` registers. The text rides on the
declaration as `neuro.mma_body`, and `define` splices it in after bufferization, since the
`gpu.barrier` in it would stop the deallocation pass. The language lets this product add one
k-step's products in the order the hardware picks, so it is the one contraction whose bits may
differ from the host's; on integer-valued data it matches exactly, which the suite's
`tensor_cores.rs` checks. The default chip, sm_60, has no matrix units and keeps the scheduled
`f32` loop.

**The bufferized function has MLIR's tensor ABI, not Neuro's.** A tensor parameter crosses as an
exploded row-major `memref` descriptor (allocated pointer, aligned pointer, offset, then one size
and one stride per axis), a scalar as itself, and the result as one more descriptor after them;
the function returns nothing. The LLVM backend's tensor is one pointer to a DLPack handle, so the
two meet through a wrapper the LLVM backend emits: it defines the Neuro-ABI function as a call to
the linked symbol, passing each buffer out of its handle and a result buffer it allocated itself.
That keeps every allocation a Neuro tensor owns on the LLVM backend's side.

**What `lower_for_link` links.** `build_linkable_module` takes a free function only when
`linkable_signature` holds (every parameter a number, a `bool`, a tensor of one, owned or behind
`&` / `&mut`, or a function value over them; a tensor result, a tuple of them, or nothing, see
`linkable_result`) and `build_body` lowers it. An integer body carries its checks, so it is as
interchangeable as a float one. A `?` axis links like a static one: the caller passes its
run-time extent in the descriptor and the body reads it from there. The module declares nothing: a declaration would name a Neuro-ABI function at an MLIR
signature, and the linked IR is read for its definitions alone. The `__neuro_mlir_` prefix (and
`__neuro_gpu_` for a device body) keeps each symbol off the Neuro-ABI name the LLVM backend
defines.

**What `lower_program` emits.** It registers all dialects, then maps each top-level `HirItem`:
free functions, `impl` methods, and lifted closures become `func.func` *declarations* (empty
region, private visibility: external symbols, not definitions); structs, enums, and constants
carry no callable surface and are skipped. A lifted closure (`HirItem::Closure`, symbol
`__closure_N`) declares its captured-environment pointer as an implicit first parameter ahead
of the user-facing ones, matching the LLVM backend's calling convention. The module is run
through the MLIR verifier before its textual form is returned.

**Type mapping.** HIR scalars map to MLIR scalars (`i8`–`i64`, `i1` for `bool`, `i32` for
`char`, `f16`/`bf16`/`f32`/`f64`, `i8` for the two FP8 formats). Every aggregate / reference / string type, meaning tuples,
enums, and the standard collections (`Vec` / `HashMap` / `BTreeMap`), maps to an opaque `!llvm.ptr`.
A function value maps to `!llvm.struct<(ptr, ptr)>`, the LLVM backend's pair of the function and
its environment. A newtype is transparent: `HirType::Newtype`
maps to its inner type's mapping. `void` is the empty result list in return position and
`MlirError::UnsupportedType` anywhere else, as are the unsized types (`dyn Trait`, `[T]`),
which reach a value position only behind the reference that already maps to a pointer.
`HirType::Tensor` maps to a ranked MLIR tensor (`tensor<2x3xf32>`), the one aggregate that is
not an opaque pointer, because it is the one the dialects below operate on. A `?` axis becomes
MLIR's dynamic sentinel, read from `mlirShapedTypeGetDynamicSize` rather than written out. The
element must map to an MLIR integer or float; an aggregate element is `UnsupportedType`, since
`tensor<...>` does not accept `!llvm.ptr`. The LLVM backend's flat row-major buffer behind a
DLPack handle is what every descriptor this crate's symbols take points into.

`map_type` matches `HirType` exhaustively with **no wildcard**, so a new HIR variant is a
compile error here rather than a silent mis-map, on every build.
