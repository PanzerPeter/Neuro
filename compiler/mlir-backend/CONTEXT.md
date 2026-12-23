# mlir-backend

## Purpose
Compute every tensor operation, on the CPU and as NVIDIA or AMD GPU kernels: the LLVM backend has
no tensor loops of its own. Lowering has outlined each tensor operation into a function; this crate
builds that function's body from the `linalg`, `tensor` and `memref` dialects and hands the driver
linkable LLVM IR.

## Entry Points
- `lower_for_link(&HirProgram, Overflow, vector_bytes) -> Result<LinkableBodies, MlirError>`: the
  host body of every outlined function and of every `@gpu(fallback: true)` host copy, defined as
  `__neuro_mlir_<function>`, with its `(function, symbol)` pairs and each checked symbol's `Guard`s.
  `Overflow::Checked` is the `-O0` tier. A symbol with a tensor result has `noalias` on its pointer
  parameters, since its caller has just allocated the result; a compound assignment's has none.
- `lower_for_gpu(&HirProgram, &GpuTarget, Overflow) -> Result<LinkableBodies, MlirError>`: the same
  signatures as `__neuro_gpu_<function>`, launching kernels. Every buffer passed must be device
  memory. A `@gpu` body it cannot lower is `GpuBodiesNotLowered` and a `@kernel` construct it lacks
  is `KernelBodiesNotLowered`. A `FollowsOperands` function it cannot lower keeps its host body, no
  error.
- `lower_program(&HirProgram)` and `translate_to_llvm_ir(&HirProgram)`: textual MLIR and LLVM IR
  for debugging and tests.

## Shared Kernel
- `neuro-hir`: the typed HIR contract consumed here
- `ast-types`: `BinaryOp`, carried by the HIR's `Binary` expression
- `shared-types`: `Span`, on each refused function

`syntax-parsing` and `hir-lowering` are `[dev-dependencies]` only: the `@kernel` tests build their
HIR from source.

## Notes

### Toolchain
- MLIR 23 must sit in the same prefix as LLVM 23, so `mlir-sys` and inkwell load one `libLLVM`. The
  translation builds into **inkwell's** `LLVMContext`, so two copies would fail at that handoff.
- `mlir-sys` is pinned to the exact version melior depends on, so their types unify.
- Pass names in a textual pipeline must be registered (`register_all_passes`, behind a `Once`), and
  the LLVM translation interfaces must be on the context that built the module.

### The host pipeline
`bridge::fuse`, then `BUFFERIZE`, then `llvm_descent`. Pipelines are text because melior's typed
constructors take no options. What each choice is for:
- **`linalg-fuse-elementwise-ops`** makes `(a + b) * c` one loop nest. It keeps the operations and
  their order, so bits do not change.
- **`bufferize-function-boundaries` with `identity-layout-map`**: otherwise a signature keeps
  `tensor`, or a copy into a parameter becomes a runtime-library call nothing links.
- **`buffer-results-to-out-params`** hoists static and dynamic allocations, so a result is written
  straight into the caller's buffer. Without the dynamic half, a device body would end in a host
  `llvm.memcpy`; `assert_launches_on_gpu` checks for that.
- **`convert-linalg-to-loops` must follow bufferization**; before it, the pass silently does nothing.
- **`convert-math-to-libm` precedes `convert-func-to-llvm`**, so its declarations are lowered too. The
  LLVM backend repoints math calls at its own host library, so host math keeps its bits.
- `reconcile-unrealized-casts` is last by necessity.

### What gets a body
`build_linkable_module` takes a free function when `linkable_signature` holds and `build_body` lowers
it. `Ok(None)` means "leave it a declaration"; for an outlined function that is a compiler bug, which
`neuroc` reports at the operation. Scalar code stays the LLVM backend's.

`map_type` matches `HirType` with **no wildcard**, so a new variant is a compile error here.

**The bufferized function has MLIR's tensor ABI, not Neuro's**: each tensor is an exploded row-major
`memref` descriptor and results are trailing out-params. The LLVM backend emits a wrapper that takes
the buffers out of their DLPack handles and allocates the results, so every allocation a tensor owns
stays on its side.

### Shapes
- **Broadcasting is per-operand indexing maps**, aligned at the trailing axis. A stretched axis maps
  to the constant 0 and a scalar operand to `()`.
- **A dynamic extent is read off the first operand that walks its axis** (`result_extents`). A
  stretched operand cannot supply one, and a `?` operand extent is never stretched: nothing can prove
  it is 1, and a wrong guess reads the wrong element.
- A slice position is a literal inside its axis or a parameter the call site has checked. A literal
  position on a dynamic axis is refused here.
- An order-preserving reshape is a copy through an input map, not a `collapse_shape` view, which
  would leave the launcher copying the result on the host.

### Element arithmetic
- Every element goes through `Lowering::arith` (`guards.rs`). A half-precision operation widens to
  `f32`, computes and rounds back once per operation; a reduction or contraction accumulates in `f32`
  and rounds once at the end.
- `tensor_cast::convert` is the only conversion, shared by `.cast`, half widening and FP8 decoding. A
  float becomes an integer by truncation, saturating, NaN giving 0. FP8 encodes from `f64` with one
  rounding.
- Float comparisons are ordered, so NaN compares false, `!=` included, as the scalar operators do.
- On a device `.abs()` clears the sign bit, because the vendor conversions reject `llvm.intr.fabs` and
  `llvm.intr.sqrt`.

### Integer checks (`guards.rs`)
A body cannot panic, and a GPU cannot stop the program. So a checked body takes a `memref<1xi64>`
status word that its caller fills with ones. A failed check lowers it with an atomic `minu` to a key:
the operation's number, then the element position, then the check's number. The minimum is the failure
the host meets first, whichever thread wrote it. The caller panics from `LinkableBodies::guards`.
- A failed divisor is replaced by 1 so the body stays defined.
- A check is first a pure `unrealized_conversion_cast` carrying the failure bit, so a fused producer
  is erased and each check runs once. `expand_checks` turns it into a store after fusion, except for
  a statement nothing reads, which is expanded before fusion would erase it.
- Overflow is checked on the debug tier; a zero divisor, a gather index and a range step on every
  tier.

### Reductions
- **A float run folds in the language's order, so host and GPU give the same bits.** A run up to
  `REDUCE_LANES` folds in 32 lanes combined by halving; a longer one first folds in 4096 lanes. The
  host nests the loops the other way (`build_host_lanes`) but keeps each lane's order. Changing one
  side means changing the other.
- Lanes start at the fold's identity: `-0.0` for a sum, a NaN that any number replaces for `.max()`
  and `.min()`.
- A device lane generic has no input, or fusion would fold it into the next one and put it back on one
  thread.
- An integer run folds left to right. On the host the index space keeps the source's axis order, so
  reducing an outer axis reads row by row. An integer mean divides in 64 bits by the true length.
- A whole-tensor reduction arrives boxed in `[1]`, because a GPU body returns buffers only.

### Sorts and positions
- Any stable sort under one comparator gives the same order, so the algorithm is unobservable: LSD
  radix for integer runs of 256 or more, otherwise merge, and on a GPU a merge-path sort with one pass
  per doubling. `precedes` puts NaN last, and a right element goes first only if it strictly precedes.
- Passes run two at a time between two statically named buffers. A swapped loop-carried buffer would
  be copied by bufferization on every iteration, on the host for a device body.
- `.argmax` / `.argmin` take a later element only if it strictly precedes the best, so a tie keeps the
  first position and NaN never beats a number.

### Contractions
- A product is a zero fill plus a `linalg.generic` over `(batch.., row, column, contracted)`. The fill
  is required: a reduction reads its destination, and `tensor.empty` is undefined memory.
- Each element adds its products one at a time in contracted order from zero, each step one fused
  multiply-add. **Every schedule must keep those bits**, which rules out vendor BLAS and tensor cores
  for `f32` and `f64`.
- **`schedule.rs`** tiles a contraction with static extents and no integer check through a
  transform-dialect script, before bufferization. The host uses a 4 by 4-register block, a GPU up to
  4 x 4 per thread.
  - The unit-extent fold is applied inside the innermost letter loop only. On the whole function it
    would reshape other operations, which would then not become kernels.
  - Subset hoisting keeps the accumulator in registers. A strided slice left standing would bufferize
    as a copy a kernel cannot lower.
  - A contraction one block covers whole is left untagged: a one-iteration `scf.forall` would run in
    the host launcher.
- **Tensor cores (`tensor_mma.rs`)** serve half and FP8 products on chips with matrix units. This is
  the one contraction whose bits may differ from the host's, which the language allows. Its body rides
  on a declaration as text and is spliced in after bufferization, because its `gpu.barrier` would stop
  the deallocation pass.

### The GPU pipeline
- **Loops outside `linalg` run on the host.** A device body must not use them over device memory. That
  is why device sorts and lanes put their loops inside a generic, and why `one_thread_scalars` wraps
  each rank-0 operation in a one-iteration `scf.parallel`.
- **Tiling is per function**, picked from its widest tensor, and functions that differ lower as separate
  modules. Ranks 1 to 3 map the innermost axis to thread x, so a warp reads contiguous memory. An outer
  axis past grid y's or z's 65,535 blocks, and any rank past 3, use the `16,16` outermost-first tiling.
- Buffers between two kernels come from `_mlir_memref_to_llvm_alloc` / `_free`, which the LLVM backend
  defines as its device allocator.
- `gpu-async-region` chains a body's launches on one stream.
- NVIDIA embeds PTX, so a compile needs no CUDA toolkit. AMD embeds a code object linked by ROCm's
  `ld.lld`. The chip must be in `NVIDIA_CHIPS` / `AMD_CHIPS`: LLVM only warns on an unknown one and then
  crashes, and the list keeps arbitrary text out of the pipeline string.
- An FP8 kernel below sm_100 needs `features=+ptx84`, or instruction selection aborts.
- `gpu-module-to-binary` runs as a second pass manager, so a missing linker is
  `GpuSerializationFailed` and a lowering bug stays `PassPipelineFailed`.
- **Device math libraries are embedded** (`device-libs/`) and written to a temporary toolkit directory,
  so `CUDA_*` never reaches the lookup. `precise_sqrt` sets the NVVM reflection flag that makes
  `.sqrt()` correctly rounded.

### `@kernel` bodies and per-thread launchers (`kernel/`)
- These are MLIR **text**, because `gpu.launch` has segmented operands and a twelve-argument region.
  They run a pipeline of their own with no bufferization, since the deallocation pass refuses
  unstructured loops. The result is linked with the `@gpu` module in one LLVM context.
- Locals are entry-block `memref.alloca` slots and control flow is `cf` branches, so nothing is carried
  in SSA. An aggregate is one slot per scalar leaf, an array stored as a struct of arrays.
- **Every call is inlined** into the calling thread, so there is no call ABI; a recursive one is refused.
- Every tensor index is widened to `i64` and bounds-checked. A failed check stops the kernel
  (`Failure::Stop`): `cf.assert` on NVIDIA, a trap block on AMD, which has no lowering for it.
- Scalar semantics match the LLVM backend's (`scalar_method`, `checked_int`), so a rule changed there
  is changed here.
- `KernelPartition`: `slice[i]` is checked against the chunk, then turned back into one index per axis.
- The grid is sized at compile time, so a signature with a run-time extent keeps the host body
  (`has_dynamic_tensor`).
- **Outlined compound assignments and traversals** use the same emitter (`body/traversal.rs`) with
  `Failure::Report`, which writes the status word instead of stopping. The closure is inlined; one
  reached only through a parameter leaves the function to the host. `.reduce` folds in one thread, in
  row-major order.

### Host-only bodies
- `tensor_compound.rs` works on `memref`s: a tensor is a value, so updating one in place would mean
  trusting bufferization not to copy it.
- `tensor_apply.rs` calls the traversal's function through its value. Row-major loops are the order a
  function with side effects sees.
