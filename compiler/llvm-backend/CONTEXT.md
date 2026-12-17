# llvm-backend

## Purpose
Emit native object code, or the textual LLVM module behind it, from the typed Neuro HIR.

## Entry Point
- Type: Library function
- Input: `program: &neuro_hir::HirProgram, optimization: OptimizationLevelSetting,
  sources: &shared_types::SourceMap, external: &[ExternalBodies], gpu: GpuVendor, cpu: &TargetCpu`
- Output: `Result<Vec<u8>, CodegenError>` from `compile`, or `Result<String, CodegenError>`
  from `compile_to_ir`, which prints the module instead of selecting instructions. `CodegenResult<T>`
  is the exported alias for `Result<T, CodegenError>`
- `compile_tests` takes the same inputs plus `tests: &[String]` and returns the object code of a
  `neuroc test` executable (see Test Entry)
- `compile_executable` takes `compile`'s inputs and returns object code that is linked straight
  into an executable: every symbol but `main` is internal (see Symbol Visibility). `compile` keeps
  every function callable, since its object may be a library

`CodegenError` implements `From<inkwell::builder::BuilderError>`, so the several hundred
builder calls inside codegen use `?` directly. A builder failure is always an internal
invariant break, never a fault in the program being compiled, and it surfaces as
`CodegenError::LlvmError`.

The backend consumes the typed HIR produced by `hir-lowering`: every HIR node carries its
resolved type (`HirExpr::ty`), so codegen reads types inline rather than re-deriving them.
**There is no backend type-collection pass**. A single `type_env` (binding name → resolved type),
populated as bindings are lowered, exists only so the place statements `obj.field = …` and
`arr[i] = …` can recover a binding's nominal struct/array type.

`external` names function bodies computed outside this backend; see External Bodies.

A derivative moved into its slot by `__set_grad` / `__set_hessian` goes through a private
`__neuro_derivative_home_N`, one per tensor type (`derivative_home_fn`), which puts it on its
parameter's device. Only a finished module knows whether it can reach a GPU, so
`define_derivative_homes` fills the bodies after every function: a program with no GPU runtime gets
an empty one and links nothing.

`gpu` (`Nvidia` or `Amd`) is the GPU `external`'s device bodies were built for. It picks the
GPU runtime linked (see below) and the DLPack device type a device tensor reports, and changes
nothing in a program that never reaches a GPU.

`cpu` is the CPU host code is compiled for (`target_cpu.rs`). `TargetCpu::parse` takes `generic`,
`native` (LLVM's host CPU name and feature string), or an x86-64 CPU from `X86_CPUS`, a table
generated from `llc -mcpu=help` and `clang -march=<cpu> -dM -E` that belongs to the LLVM pin. A
non-x86-64 host takes `generic` and `native` only. `TargetCpu::default()` is `x86-64-v3` on x86-64
and `generic` elsewhere. The name and feature string build every `TargetMachine`
(`host_target_machine`), the program's and the one that optimizes linked host bodies.
`vector_bytes()` (64 with AVX-512, 32 with AVX, else 16) is what `neuroc` passes to
`mlir_backend::lower_for_link` to size its register block. A CPU past the baseline gets a start-up
check, `link_cpu_check`: textual IR defining `__neuro_cpu_check`, a `llvm.global_ctors` entry at
priority 0, which reads CPUID leaves 1, 7 and `0x80000001` (and `XCR0` through `xgetbv` when AVX
state is needed) and compares them with the masks of the `CHECKED` features the CPU has. It is
built with `"target-cpu"="x86-64"` so it runs on any x86-64 CPU, and on a mismatch it writes a
`panic:` line with `write` and calls `abort`.

`sources` holds every file of the program in the one offset space its spans share, kept solely
to render `file:line:col` in panic-family runtime diagnostics: a span resolves to the file it
falls in, a module's or the prelude's. The column counts characters, as `neuroc`'s compile-time
diagnostics do. It affects nothing else.

`@track_caller` needs no table of its own: a function whose last HIR parameter is
`neuro_hir::CALLER_LOCATION_PARAM` is recorded in `tracks_caller` at declaration, and
`codegen_call_dispatch` appends `caller_location(span)` to every direct call of one: the rendered
` at file:line:col` of the call as a static `string`, or, inside another such function, its own
parameter passed on. A panic-family builtin emitted while that parameter is a live variable
(`codegen_located_panic_builtin`) prints it through `emit_outlined_located_panic`, one cold thunk
per prefix taking the message and the location as `(ptr, len)` pairs. A closure body is its own
function and never sees the parameter.

`optimization` selects two independent things. It picks the `TargetMachine`'s level, which
governs instruction selection and register allocation; and it picks the LLVM IR pass
pipeline (`default<O1>` / `default<O2>` / `default<O3>`) run over the verified module before
instruction selection. Both are needed: the `TargetMachine` level runs no IR passes at all,
so without the pipeline nothing promotes an `alloca` to an SSA value, inlines a call, or
hoists loop-invariant work. `-O0` runs no pipeline, which is what keeps its checked
arithmetic and bounds guards where codegen emitted them.

## Symbol Visibility
`compile_executable` and `compile_tests` build objects nothing but the C runtime enters, so
`optimize_module` gives every function and global the module defines internal linkage, `main`
alone excepted (`internalize_all_but_main`), before the pipeline runs. The optimizer then sees
every call a function will receive: a function called once is inlined into its caller, the
standard-library functions the program never reaches are dropped, and the rest get the
calling convention and argument passing the optimizer picks. Declarations keep their linkage, and
so does anything not plainly external: the soft-float builtins are `weak_odr` because instruction
selection calls them after the pipeline has run. At `-O0` nothing would act on it, so nothing
changes. `compile` and `compile_to_ir` (an object or a module may be a library) export everything.

## Symbol Names
Every program function, method and closure is emitted under `neuro.fn.` plus its name
(`program_symbol` in `codegen/functions.rs`); the root `main` alone keeps its own. No Neuro name
and no C function holds a `.`, so a program's `exp` or `free` never takes the place of the C
symbol the backend calls (`malloc`, `free`, `write`, `abort`) or that LLVM lowers a math
intrinsic to. Calls go through the name-keyed `functions` table, never through the symbol.

`compile` and `compile_to_ir` then give each root-module function, and each instance of a root
generic, its source name as a symbol: `export_root_functions` in `lib.rs` adds an external
function under that name that tail-calls the body, so C and the `ctypes` harnesses load it by
name. inkwell has no alias API, which is why it is a forwarding function rather than an LLVM
alias. A name the module already uses or one in `C_LIBRARY_SYMBOLS` (or its `f`-suffixed float
form) is refused with `CodegenError::ExportClash`, since the export would bind every call to
that symbol. Module items, outlined tensor operations and `main` get no export.

## Alias Classes
`codegen/alias.rs` tags the loads and stores whose memory is certain with LLVM type-based alias
metadata (`!tbaa`), so a store to one class never forces a reload from another. The classes are
siblings under one root, so no two alias: `Element` (a number in a tensor buffer or in the buffer
of a `Vec` of numbers, one class so a tensor adopting a `Vec`'s buffer is never told apart from
it), `TensorHeader` (a DLPack field: the data pointer and the device), `TensorHandle` (the
variable a handle is read from) and `CollectionHeader` (a field of `{ buffer, len, cap, used }`).
A loop that writes `t[i, j]` or `v[i]` through a reference then reads the handle, the data
pointer, the device type, the length and the buffer once, outside the loop, and vectorizes.

Only an access of certain class is tagged; an untagged one aliases everything, so a missed site
costs speed and a wrong tag costs correctness. A `Vec` element is `Element` only when
`MemoryClass::holds_numbers` says so: a `Vec<Vec<f64>>` slot is itself a collection header, and
a `Vec<Tensor>` slot a handle. The language has no raw pointer and no reinterpreting cast, so a
program cannot make two classes meet.

The module is stamped with the target triple and data layout before the pipeline runs, so
the optimizer reasons about the real size, alignment, and pointer width of the types it
transforms.

## Shared Kernel
- neuro-hir: the typed HIR lowered from (`HirProgram` / `HirExpr` / `HirType`)
- ast-types: the `BinaryOp` / `UnaryOp` enums (reused unchanged by the HIR)
- shared-types: type system primitives, `FormatSpec` for interpolation

inkwell (feature `llvm23-1`) is a third-party crate, not Shared Kernel. Requires LLVM 23;
set `LLVM_SYS_231_PREFIX` to the one prefix holding LLVM and MLIR 23 (the Arch build installs
`/opt/llvm-mlir-23`; `/usr` has no MLIR C library) before building. `semantic-analysis` is not a
production dependency: neuroc orders type-check then HIR lowering before codegen.
`syntax-parsing`, `hir-lowering` and `mlir-backend` appear only in `[dev-dependencies]` (tests and
benches lower source to HIR before compiling, and a test compiling a tensor operation links the
host body `mlir-backend` computes for it, as `neuroc` does).

`resolve_builtin_method` is duplicated from `semantic-analysis`, and `is_panic_builtin` /
`is_io_builtin` restate the builtin names it knows, to keep the backend independent of the
type-checker slice.

## Module Emission Order
`compile` splits into `build_module` (generate + verify) and `emit_object_code`, so codegen tests
can assert on IR text that object emission erases. `compile_to_ir` is the third caller of that
split: `build_module`, then `optimize_module` for the data layout, triple and pass pipeline, then
`print_to_string`. Inside `build_module` the order is fixed and
load-bearing:

1. **Signature pre-declaration** over every function, method, and closure before any body:
   `declare_function` / `declare_method` / `declare_impl` / `declare_closure` add the LLVM
   signature and register it in `functions`; the `codegen_*` counterparts fetch that declaration
   rather than adding one. Monomorphization means the call graph is no longer definition-ordered
   (an instance may be called by, or call, items emitted before it), so a call must resolve
   regardless of order.
2. **Vtables** (`emit_vtables`): after all signatures are declared, before any body, so item
   order never matters.
3. **Bodies**, then the derivative homes (`define_derivative_homes`) and, for `compile_tests`,
   the test entry (`define_test_entry`).
4. **Pruning and process setup**: `prune_unused_library_functions`, then
   `store_program_arguments` and `finish_stdin_sync`, which ask what the pruned module still
   uses. See External Bodies (the OS runtime).
5. **Standard-output drain** (`finalize_stdout_buffer`): inserted after all bodies, because only
   a finished module knows whether it prints at all and because the exit paths it edits are all
   emitted by then. See Standard-Output ABI.
6. **External bodies** (`link_external_bodies`), when any were handed in: after every body, so
   each wrapper's declaration of its symbol is already there for the linked definition to
   resolve. See External Bodies.
7. **Runtimes**: the GPU runtime (`requires_gpu_runtime`), the OS runtime
   (`requires_os_runtime`), the text parser (`requires_text_parser`) and the float renderer (a
   declared `__neuro_format_f64`), each only when used.
8. **Soft-float builtins** linked in when the module uses `half`/`bfloat`, after codegen and
   before `verify`.

## External Bodies
`ExternalBodies` is LLVM IR text plus `(function, symbol)` pairs: a free function whose body some
other backend computed. `external` is a list of them, one per memory kind, each linked in turn (today `mlir-backend`, through `neuroc`). The function is
declared like any other, so every call site and every function value is unchanged; only its body
differs. `codegen_external_body` (`codegen/external_bodies.rs`) emits it as a call to the symbol
in MLIR's calling convention: each tensor as an exploded row-major `memref` descriptor (its `data`
pointer as both the allocated and the aligned pointer, offset 0, then its extents and element
strides, constants for a static tensor and the handle's own run-time values for a dynamic one), each
scalar as itself, and a result descriptor over a tensor this backend allocates through
`alloc_dlpack_tensor`, sized for its dynamic axes from `HirFunction::result_extents` (see DLPack
Representation), so the value handed back is an ordinary handle. A tuple
of tensors (`.topk`'s values and indices) is one result descriptor per tensor, in order, and the
handles are packed into the tuple returned. A
`&Tensor` parameter is loaded through to its handle and only read; a by-value one was moved in
and is released through `build_dlpack_release` after the call, the same release the ordinary body
would have reached at scope exit.

A symbol named in `ExternalBodies::guards` computes integer arithmetic with checks it cannot
raise itself. It takes one more descriptor between its parameters and its results, over an `i64`
status word the wrapper fills with all ones (an `alloca`, or for a device body a word staged with
`stage_status` and copied back with the results). A failed check lowers the word to a key whose low
bits number the check in the symbol's `BodyGuard` list, counted from 1: `status_check_mask` of the
list's length, the fewest bits that leave the all-ones word numbering no check, which the MLIR
backend sizes the same way. After the call the
wrapper masks those bits and, check by check, raises the panic its own arithmetic would
(`codegen_body_guard`: `integer overflow`, `division by zero`, `remainder by zero`, `shift
overflow`, a range step that is not positive, or a `.gather` index's `tensor index out of
bounds`, at the check's offset), so a body computed elsewhere fails exactly as one computed here.

`link_external_bodies` parses the text into the module's own context (the IR crosses as text, so
the other backend never shares an `LLVMContext` with this one), links it, and makes each symbol
`internal` so the optimizer may inline it into its one caller. A `Host` set is first run through
LLVM's `default<O2>`, whatever `-O` the program is built at: it is the program's tensor
arithmetic, optimized the way a library it calls would be, and nothing in it licenses
reassociating floats, so the bits are unchanged. The caller promises every named function has
scalar, tensor, `&Tensor`, `&mut Tensor` or function-value parameters and a tensor result, a tuple
of them, or none; every descriptor carries its extents at run time, and a result's dynamic axes are
the ones `result_extents` gives.

`codegen_external_body` is a shell around `emit_external_call`, which emits the call where the
builder stands over argument values and returns the result. A call to an outlined function with a
host body and no device one (`HirTarget::HostOperation`, or a `FollowsOperands` function MLIR gave
no device body) is expanded where it is made: `build_module` records it in `expanded_calls`,
skips its definition, and `codegen_call` hands the evaluated arguments to `emit_external_call`.
The result is then the caller's own allocation, so a `pool` body keeps its arena, which an
allocation inside a callee never reaches. A `FollowsOperands` function with both bodies is kept and
recorded in `residency_calls`: `codegen_residency_call` branches on `any_operand_on_device` at the
call, calls the function on the device branch and expands the host body on the other, the two
results meeting in a phi. A call handed a function value keeps the plain call. MLIR's bodies only
read a function value, so a call to either kind marks no argument moved and releases a fresh
closure or call result once the call returns (`release_fresh_function`).

`ExternalBodies::memory` (`BodyMemory`) says where a symbol's buffers must live, and
`codegen_external_body` takes it per function. `Host` passes
each tensor's own buffer, after `load_host_data` checks it is a host tensor. `Device` is for
bodies that launch GPU kernels, and `codegen/device_memory.rs` gives the symbol device buffers
only: the wrapper reads every tensor operand's handle first, folds their devices with
`__neuro_device_join` (a host operand is -1; two different GPUs abort), and opens a staging region
on that device: `__neuro_device_switch` makes it current (GPU 0 for an all-host call) and returns
the one it replaces, then the device's arena mark and a stream from `mgpuStreamCreate`.
`stage_operand` branches on each operand's DLPack `device` field, copying
a host tensor into a scratch buffer with `mgpuMemcpy` and passing a device tensor's own buffer as
it is. `stage_result` branches on whether any operand was resident: if one was, the result is a
fresh device tensor on the call's device (`alloc_device_tensor`) the kernels write directly; if none was, the kernels
write scratch and `close_device_staging` copies it into the host tensor returned, so an all-host
call is unchanged. The close synchronizes once in both cases, because a spilled scratch buffer
goes back through `cuMemFree`, then releases each staged buffer (null for a resident operand, which
`_mlir_memref_to_llvm_free` skips), restores the mark, and switches back to the device it
replaced. A `@kernel` wrapper returns `void`: it builds no result, and each `&mut` tensor operand
goes through `stage_output`, which stages it like an operand and hands `close_device_staging` the
host buffer to copy the kernel's writes back over (null, and no copy, for a device-resident one);
the close takes every such write-back plus the result, if any. No wait sits between the copies in and the call: the runtime hands every
`mgpuStreamCreate` on a device the same in-order stream, so the kernels queue behind the copies.

The device allocator lives in the runtime, one linear arena per device over the current one
(`_mlir_memref_to_llvm_alloc` / `_mlir_memref_to_llvm_free`, the names a launcher's IR allocates
its scratch buffers through, plus `__neuro_device_mark` / `_restore`): a 64 MiB chunk of plain
device memory reserved on that device's first allocation (not at a mark, so a program that never
reaches a GPU body never touches the device), 256-byte alignment, and a spill to `mgpuMemAlloc` /
`mgpuMemFree` for what does not fit. This backend only declares the four; the launchers' and the
staging's declarations resolve to the runtime at its link. An allocation that comes back null
aborts with a diagnostic rather than hand a kernel a null buffer.

**The text parser.** A module that calls `string.parse::<T>()` links `codegen/text_parse.ll`
(`link_text_parser`), and `requires_text_parser` decides by looking for a declared entry point.
Its three entries (`__neuro_parse_int` / `_float` / `_bool`) are internalized after the link. It is
generated from `text_parse.c`, like the GPU runtime, by `tools/regen_gpu_runtime.sh`. The float path
holds the text as an exact fraction of big integers, so all four formats round once and no libc
behaviour shows through.

**The float renderer.** A module with a float interpolation hole links `codegen/text_format.ll`
(`link_text_format`) and internalizes its one entry, `__neuro_format_f64`. Generated from
`text_format.c` by the same script, it has two modes. `%.Nf` (`N` up to 19) is exact in 128-bit
integer arithmetic and declines (returns -1) for NaN, infinity and magnitudes whose digits do not
fit, which `snprintf` then renders; it was verified byte for byte against glibc `snprintf`. The
default `{x}` (a negative `precision` naming the significand width: -53, -24, -11, -8) is
Schubfach over a 617-entry table of 126-bit powers of ten, generic over the four float types, and
never declines: the shortest digits that read back as the same value of the hole's type, the
closest of that length, the even one on an exact tie, positional or scientific by magnitude, with `NaN`,
`inf` and `-inf`. It was verified against an exact reference over every `f16` and `bf16`, against
Rust's shortest digits over every `f32` and random `f64` bit patterns.

**The OS runtime.** `codegen/os_runtime.rs` lowers the standard library's runtime intrinsics
(`__read_text`, `__read_bytes`, `__write_text` / `__write_bytes`, `__remove_file`, `__arg_count`,
`__arg`, `__env_var`, `__read_line`, `__monotonic_nanos`) to calls into `codegen/os_runtime.ll`,
generated from `os_runtime.c` by `tools/regen_gpu_runtime.sh`. A `&string` or `&[u8]` argument goes
as its pointer and masked length. An entry that returns text writes a `malloc` buffer and its length
through two out-slots and returns a status, and the answer is built from the intrinsic's declared
result: an owned `string`, `(string, i32)`, or `(Vec<u8>, string, i32)`, whose buffer is the
vector's on success and the reason's on failure. `read_line` first calls `neuro.stdin.sync`, which
`finish_stdin_sync` (in `io.rs`) gives a stdout drain when the module prints and deletes when it is
unused. The C source includes no header and uses only fixed-width types, so one `.ll` serves every
host. What differs by system is reached through hook globals that `link_os_runtime` initializes
after the link: `__neuro_errno_location` (`__errno_location`, `__error` or `_errno`), and
`clock_gettime` with `CLOCK_MONOTONIC`'s per-system id, or Windows' `QueryPerformanceCounter` /
`QueryPerformanceFrequency`.

Every library function is emitted, so after the bodies `prune_unused_library_functions` deletes
each function nothing uses whose name holds `std::` (a library function, or a prelude method
instantiated over a library type such as `Result<std::safetensors::File, IoError>`), to a
fixpoint, and then the runtime declarations only they called. `requires_os_runtime` then asks whether any entry is still used, and only then is the
runtime linked. `store_program_arguments` runs when `__neuro_arg_count` or `__neuro_arg` is used: a
test entry (`main(argc, argv)`) stores both into `__neuro_argc` / `__neuro_argv` first; otherwise
`main` is renamed `neuro.program_main` and a new `main(argc, argv)` stores them and returns its
result. On Windows the stored pair comes from `__p___argc` / `__p___argv`, because a link that names
`main` as the image entry passes it no arguments. A program that does no I/O keeps its `main`
untouched and links nothing.

**Tensor bytes.** `codegen/expressions/tensor_bytes.rs` lowers the two intrinsics lowering emits
for `std::safetensors`: `__tensor_from_bytes((&[u8], &[u64]))` allocates the call's result
tensor, its `?` axes sized from the stored extents in the second slice, and `memcpy`s the bytes
into it, and `__tensor_bytes(&Tensor)` `malloc`s a buffer of the tensor's size, copies the elements
in (a device tensor through `device_download`, chosen by `split_on_home`) and returns it as a
`Vec<u8>` paired with a `Vec<u64>` of every axis's extent (`handle_extent`; a scalar's is empty).
The library has checked the length and the rank, and every target is little-endian as the format
is.

**Byte copies.** Three more library intrinsics that the same tables type (`BYTE_COPIES`), emitted
inline by `codegen_byte_copy` in `collections/vectors.rs` rather than as runtime calls:
`__extend_bytes(&mut Vec<u8>, &[u8])` and `__extend_text(&mut Vec<u8>, &string)` grow the vector
once to `max(len + n, 2 * cap)` through `growth_realloc_fn` and `memcpy` the run in, and
`__utf8_text(&[u8]) -> string` copies a run the caller has checked is UTF-8 into an owned string.
`std::safetensors` assembles a file and decodes header names with them.

**The GPU runtime.** A module that defines `__neuro_gpu_panic` links `codegen/gpu_runtime.ll`
for `GpuVendor::Nvidia` or `codegen/gpu_runtime_hip.ll` for `GpuVendor::Amd`
(`link_gpu_runtime`): one with any `Device` bodies defines it before the first function, and a
device-tensor operation defines it on first use through `require_gpu_runtime`, so a program with a
`.to(...)` and no `@gpu` function carries the runtime too. The runtime defines MLIR's GPU runtime
ABI (`mgpuModuleLoad[JIT]`, `mgpuModuleUnload`, `mgpuModuleGetFunction`, `mgpuLaunchKernel`,
`mgpuStream*`, `mgpuMem*`) over the CUDA driver API or HIP, plus the device arena, the current-device calls (`__neuro_device_switch` / `_join`) and the
device-tensor calls (`__neuro_device_upload` / `_copy` / `_clone` / `_move` / `_alloc` / `_free` /
`_check`), and every entry point is internalized after the link. Both are generated from `gpu_runtime.c`, like `softfloat`'s
builtins: one source whose vendor block (`-DNEURO_HIP`) holds every call that differs, so the
logic is shared. The runtime opens `libcuda.so.1` or `libamdhip64.so` with `dlopen` on first use,
creates one non-blocking stream per device the first time one is asked for there and hands it to
every caller on that device (`mgpuStreamDestroy` leaves it alone; a stream per launch cost more
than a small kernel runs),
and returns from `mgpuLaunchKernel` without launching when a grid axis is zero (an empty
run-time extent; the driver refuses such a launch),
so the binary does not need the driver to load and a missing GPU becomes a diagnostic rather than
a dynamic-loader error. First use is the launchers' module-load constructor, so a program with a
`@gpu` function checks for a GPU before `main`. The runtime reports every failure through
`__neuro_gpu_panic(ptr, i64)`, which `define_gpu_panic` emits as an ordinary panic (`panic:`
prefix, stdout drained first, `abort`); only `mgpuMemAlloc` answers null instead, for the device
allocator's own diagnostic.

Each device has its own primary context (retained on first selection), stream, arena and copy of
every kernel module. A launcher's module handle is a runtime record holding the image and one
loaded module per device: device 0's is loaded by the startup constructor, another device's by
`mgpuModuleGetFunction` on the first launch there. One device is current at a time, and the calls
that name none (the launchers', the arena's) act on it; device 0 is current except inside a
staged call or a transfer, and each switches back. The device-tensor calls take the device a
buffer is on, read from the handle's DLPack `device` field. `__neuro_device_check` refuses an
index at or past the device count. `_alloc`, `_upload`, `_clone` and `_move` take a trailing `i32
pooled`, which `device_pooled` sets where `allocating_in_pool_body` holds in a program whose `pool`
blocks restore the device arena: the buffer then comes from GPU 0's arena (another GPU's still
takes its own), `__neuro_device_free` does nothing for an arena buffer, and a routed store, emitted
with `pool_depth` 0, passes 0. The runtime assumes one thread, since a context is current per
thread. The executable needs `dlopen`, which `neuroc` links `-ldl` for.

**`@gpu(fallback: true)`.** A `Device` body whose `HirFunction::target` is `GpuOrHost` goes
through `codegen_gpu_fallback` instead: it emits `f.gpu` (the staging wrapper), `f.host` (this
backend's own body, via `codegen_function`), both internal, and makes `f` call the one
`__neuro_gpu_usable()` picks. The runtime's driver probe records why it failed instead of
panicking, and `ensure_ready` turns that into the panic for callers that need a GPU. A module
load panics on a failed probe, or on a module the driver refuses (`cuModuleLoadData`), unless
`__neuro_gpu_fallback`, an `i8` constant `define_gpu_fallback_flag` emits, is 1, which it is
exactly when the program has no bare `@gpu` function; the load then answers a null module that
nothing reads, since every call takes its host body. A refused module clears `ready` too: loads
run in global constructors, so no call has picked its GPU body yet. The panic names what needed the GPU
through `__neuro_gpu_launcher`, a string constant `define_gpu_launcher` emits beside the flag:
`` `@kernel` `` when the program's only GPU code is `@kernel` functions, `` `@gpu` `` otherwise.
Both runtimes declare it `extern`, and `link_gpu_runtime` makes both globals internal.

**Operations outlined to follow their operands.** A `Device` body whose target is
`FollowsOperands` (a tensor operation lowering lifted out of host code) goes through
`codegen_follows_operands`, which shares `codegen_body_choice` with the fallback: the same `f.gpu`
and `f.host`, but `f` picks per call, `f.gpu` when any tensor operand's DLPack device is not
`kDLCPU`. So a call over host tensors runs the host body MLIR computed, and a call over a device
tensor runs and leaves its result there (the staging's resident path). One without a `Device`
body (a traversal through a local, a body the GPU path refused) is expanded at each call and
runs its host body on any operand: `fetch_to_host` copies a device operand into a host buffer,
and after the call `settle_fetched` copies a written one back, releases the copies, and moves each
tensor result to the GPU its operands live on (`transfer_tensor`), so the result follows the
operands as a device body's would. A Windows build skips the fetch: no tensor reaches a GPU there,
and a fetch would link the GPU runtime, which opens its driver with `dlopen`. A
`@gpu(fallback: true)` function's host copy is MLIR's too.

## Stack Slot Placement
`CodegenContext::entry_alloca` positions the builder before the entry block's first instruction,
allocates, and restores. **Every** local binding, result slot, induction variable, scratch temp,
drop flag, and closure environment goes through it. Allocating at the current builder position
meant a slot inside a loop body was re-allocated per iteration, so a long enough loop segfaulted,
at every `-O` level, since `mem2reg` only promotes entry-block allocas. The initializing store
stays where it was; sharing one slot across iterations is sound because each is written before it
is read, and a fresh frame per call keeps recursion correct. Parameter and `self` allocas in
`functions.rs` are already in the entry block by construction.

## Name Scoping
`variables`, `variable_types`, and `type_env` are flat maps per function, so lexical scoping
is imposed on top of them by `name_scopes`, a stack of frames pushed and popped by
`push_drop_scope` / `pop_drop_scope`. Every binding form registers its name through
`bind_name`, which returns whatever the name meant before; a declaration records that in the
innermost frame, and leaving the scope replays the frame through `restore_bindings`.

The two stacks ride together because they delimit the same `{ }`: a binding whose owner the
drop scope releases on the way out has to stop being resolvable on the way out too. While the
maps were unscoped, a block-local binding stayed resolvable after its block and every later
mention of that name reached the inner slot, reading a stale value or writing through a freed
buffer. Neither the type checker (which scopes correctly, and rejects the name after the
block) nor the LLVM verifier could see it: at equal types the IR is well formed.

`codegen_var_decl` calls `bind_name` only after the initializer's source has been read and
disowned (`mark_moved_for_drop`). A declaration may shadow a name in
its own block, and `val x = x` must disown the `x` it shadows; bound first, the name would
resolve to the new slot, nothing would be disowned, and both slots would release one buffer.

Match-arm and `val`-else pattern bindings use the same `bind_name` / `restore_bindings` pair
directly rather than through a frame, because their scope is an arm rather than a block, and
`val`-else deliberately leaves its ok-branch bindings registered for the enclosing block.

## String ABI
`string` = anonymous LLVM struct `{ ptr, i64 }`:
- field 0 (`ptr`): the UTF-8 bytes, in `.rodata` for a literal or a heap buffer for an
  allocation
- field 1 (`i64`): the byte count **excluding** any null terminator, with the **owner bit** in
  bit 63: set when the value owns its buffer, clear for a literal and a view

Literals are emitted to `.rodata`, never heap-allocated; the appended NUL
(`STRING_NULL_TERMINATOR` in `literals.rs`) exists only for C-string FFI validity. `len` is
authoritative: interior NULs are legal counted content, so consumers must not treat the data as
NUL-terminated.

Every constant whose pointer is paired with a `len` (string literals, interpolation text, panic
message fragments) goes through `CodegenContext::text_global`, which writes the bytes with
`const_string`. `Builder::build_global_string_ptr` passes its text through a C string and stops
at the first interior NUL, so it is kept for text the compiler generates itself.

Passed and returned by value. On x86-64 SysV this fits two registers, so no `sret` indirection.
The semantic `Type::String` is unchanged: the fat-pointer layout is a backend-only detail.

### `&string`
An **immutable** `&string` is the `{ ptr, i64 }` fat pointer itself, held by value. It is not a
pointer to one. `string` is immutable, so the referent's address carries nothing the fat pointer
does not, and demanding one forces every computed slice (`s.slice(a..b)`, which has no home) into
a stack slot whose address then outlives the frame it was taken in (BUG-008). By value, a slice is
returned like any other aggregate, `.len()` is an `extractvalue`, and no slot exists to dangle.

`&mut string` is the exception: a store through it has to reach the referent, so it stays the
referent's address (an opaque `ptr`), exactly like every other `&mut T`. `&&string` is likewise a
pointer: the outer reference borrows a reference, not a string. The backend `Type::Reference`
therefore carries `mutable`, which is the only thing distinguishing the two lowerings;
`TypeMapper::map_type` matches one reference level, never `referent()`. `codegen_reference` reads
the place instead of taking its address when the borrow's own type is `&string`, and
`codegen_deref` is the identity on one. `mangle()` still ignores `mutable`: it distinguishes no
two monomorphizations today, and honouring it would rename every existing symbol.

### String operators
`==` / `!=` lower to a length check plus libc `memcmp` (universally available). The length check
uses `select` to pass `n=0` to `memcmp` when lengths differ (safe, no extra blocks).
`codegen_binary` handles string `Equal`/`NotEqual` *before* the numeric coercion: each operand
goes through `load_string_fatptr` (an owned `string` and a `&string` are already the struct; only
a `&mut string` is loaded through) and then `codegen_string_eq`. Detection keys off
`left_ty.referent() == String`, covering owned, borrowed, and mixed operands.

`@derive(PartialEq)` equality is expanded here too, in `codegen/expressions/struct_eq.rs`, and for
the same reason: before the numeric coercion, which would ask an aggregate value for its integer
variant. `codegen_derived_struct_eq` walks the struct's fields from `struct_defs`, comparing each
with `icmp` / `fcmp` / `codegen_string_eq` and recursing into a nested struct, then `and`s the
results: none of the comparisons can have a side effect, so an `and` chain is cheaper than the
branching a short-circuit would need. A `&mut S` operand is loaded through first, and a `&S`
field (a derive over borrows) is compared as its referent (`read_referent`). `!=` negates.
Recursion is bounded by `MAX_DERIVE_DEPTH`, insurance against a future self-referential layout.
A hand-written `impl PartialEq` never arrives here as the operand type: lowering turned it into a
method call. As a field's type it does, and the field is compared by its own `{Type}__eq`
(`call_key_method`), but only for a type in `partial_eq_impls` (collected from the HIR impls
whose trait is `PartialEq`): an inherent method named `eq` is not the type's comparison. A
newtype field is erased in `struct_defs`, so `field_newtypes` keeps each field's declared newtype
and a newtype in `partial_eq_impls` is compared by its `{Newtype}__eq` (`call_named_method`).

`+` is concatenation, routed to `codegen_string_concat` before the numeric coercion: both operands
are normalized with `load_string_fatptr`, a `len1 + len2` buffer is `malloc`'d, each operand's
bytes are `memcpy`'d in (the second at a `gep i8` offset of `len1`), and a fresh `{ ptr, len }` is
returned. The result is a new owned, immutable string with **no** NUL terminator (consistent with
the `len` contract). The frontend types the result as owned `String` even when an operand is
`&string`, so the value is never a reference.

### Heap-string ownership
Ownership is read off the value at run time (`drops/owned_strings.rs`). Every producer that
allocates sets the owner bit (`build_owned_string_value`): `+`, an interpolation,
`StringBuilder::to_string` and `string.clone()` (`copy_string_bytes`). A literal, a `.slice` /
`.char_slice` result and a borrow have it clear: `codegen_reference` and `slot_borrow` hand out
`string_view`, the same fat pointer with the bit masked off. Every reader of the length goes
through `string_len`, which masks the bit: `.len()`, concatenation, `==`, hashing and ordering of
a key, slicing, `char_at`, `.parse`, `push_str`, `print`, a panic message and an interpolation
piece. A string is therefore at most 2^63 - 1 bytes.

Because the release tests the bit (`release_string_value`: the buffer, or null when the bit is
clear, handed to `__neuro_release`, which skips null and arena memory), `string` is a typed owner
like a collection: `drop_target_of` answers `DropTarget::HeapString` and `holds_owner` answers
`true`. Every `string` binding, by-value parameter, struct field, tuple or array element and enum
payload is planned, flagged, moved and released by the ordinary drop machinery, and a literal that
reaches a release is skipped there. No position has to prove what it stores, so there is no
compile-time ownership analysis and no per-position flag arming: a call result, a branch, a
`loop` value, a function value's argument and a store through `&mut` all release their buffer by
the rules every other owner follows. A fat pointer copied without a move would be a double free,
which the checker's move rules forbid.

A consumer that copies the bytes out and keeps none of them releases a `string` no place still
holds (`release_string_temporary`, keyed on `is_fresh_string`: a call, `+`, an interpolation, a
branch, block, `loop` or `unsafe` value, whose yielded place was moved out, or a field of a fresh
value). Those consumers are `print` / `println`, an interpolation hole, both `+` and `==` / `!=`
operands, a `.len()`, `.clone()` or `.parse()` receiver, a `push_str` argument, a map lookup key and
a statement whose value nothing reads. A by-value argument is moved into its callee, which owns it.

A view of a fresh `string` (`(a + b).slice(..)`, `.char_slice`, a `&(a + b)` operand) needs its
bytes after the consumer returns, so the fresh value is held to the end of its statement
(`viewed_string_receiver`, `hold_to_statement_end`). The checker refuses to bind such a view to a
name, and a `for` over one (`for c in (a + b).chars()`) has its temporary hoisted into a generated
binding by `hir-lowering`, so the loop keeps it.

A collection slot stores whatever it is given, moved in (`value_for_collection_slot`), and
`drop_slot_value` destroys a slot's value with `emit_value_destructor`, which reaches every
`string` position, an enum payload's included. A store below a slot (`rows[i].name = s`, at any
depth and however the collection is reached) is the slot store one level down: the field,
tuple-element and array-element stores test the place with `reads_through_collection_slot` and
hand it to `store_into_slot_position`, which destroys what it displaces with `drop_slot_value`. A
value taken out of a slot (`pop`, `remove`, `swap_remove`, a displacing `insert`, a consuming
`for`) carries its owner bits with it; a taker's result a statement discards is dropped by
`drop_unbound_temporary`, or by `drop_discarded_slot_value` for a bare tensor.

## Struct ABI
User structs lower to anonymous LLVM structs `{ T0, T1, ... }` in declaration order (no padding:
LLVM handles alignment). `TypeMapper` holds the layout table (`set_struct_fields`, fed by
`CodegenContext::set_struct_defs`) beside `enum_payloads`, and `struct_written_names` (fed by
`set_struct_written_names`) maps each key to the name the programmer wrote: they differ only for
a monomorphized generic instance, and only the derived debug rendering reads it. `map_type` builds a named struct's
aggregate: a struct works as a free function's **parameter and return type** and as a field of
another struct. That ABI is by value and direct (no `sret`), matching what methods already did
for `&self`. `get_struct_llvm_type` delegates to `TypeMapper::struct_type`, so one definition of
the layout serves both paths; recursion is bounded by `MAX_STRUCT_DEPTH`, which is insurance
rather than a live case (a cycle is impossible today: a field type must be declared before use).

Values live on the stack via `alloca`, initialised field-by-field with `insertvalue`; reads are
`getelementptr`+`load`, writes `getelementptr`+`store`. A functional update
(`Point { x: 1.0, ..p }`) seeds the aggregate from the base struct value rather than `get_undef()`
and `insertvalue`s the explicit fields over it. Every field it does not write is moved out of the
base, so those positions are disowned there; the overridden ones stay the base's to release.

`codegen_field_access` reads a field of a **non-place** object (a chain `o.inner.v`, a call result)
with `extractvalue`, keeping the GEP-and-load path for a named binding.

`get_struct_ptr_and_type` addresses a receiver place. It resolves a named binding (auto-loading
through a `&Struct` / `&mut Struct` binding, whose alloca holds a pointer rather than the
aggregate) and, recursively, a **field of a place**: the parent's pointer, then a GEP to the
field's slot. That second arm is what makes `self.inner.next()` work: an adapter's `&mut self`
method driving the iterator it wraps writes back into the field's own storage, where reaching
the field as a value would discard the advance. Anything else (a call result, a literal) has no
address and is refused: a `&mut self` method needs storage to write through.

## Method ABI
`impl` methods lower to LLVM free functions mangled `TypeName__methodName` (double underscore).
The receiver is `HirImpl::self_type`, a struct, an enum or a newtype; `nominal_llvm_type` gives
a struct's or an enum's aggregate (field struct or tagged union). A newtype has no LLVM type of
its own (`Type::from_hir` erases it to its inner type), so a by-value receiver behind a borrow is
loaded as the callee's own first parameter type, here and in the vtable thunk, and a `&mut self`
newtype receiver's storage comes from `held_place_ptr`. `codegen_method_call` recovers the receiver type by
splitting the symbol on `__`, so the
separator must appear **exactly once**. Two rules hold that: semantic analysis rejects a declared
name containing `__` (`TypeError::ReservedNameSeparator`), and every monomorphized instance name
uses a `$g` marker (`identity$g_i32`, `Pair$g_i32_f64`). `$` is no identifier character, so no
declared name equals an instance's, and LLVM prints such a symbol quoted (`@"identity$g_i32"`).

- Owned `self` takes the value **by value** as `param[0]`, named `self` in the alloca map. A
  mangled name in `consuming_self_methods` has its receiver `mark_moved_for_drop`-ed at the call
  site and registered in the callee's own drop scope, so a consumed `Drop` receiver is destroyed
  once, by the callee.
- `&mut self`, and `&self` on a struct, enum or newtype, take the receiver **by pointer**: `codegen_method`
  emits `param[0]` as `ptr` and binds `self` directly to it (no copy) with the recorded type still
  the struct, so `self.field` reads and writes go through to the caller's storage and a reference
  into `self` outlives the call. It also seeds `type_env["self"]` so a `self.field = …` write
  resolves the struct. `shared_pointer_self` names the `&self` methods; `shared_self_address`
  lends a place where it stands, passes a borrow as it is, and spills anything else to a slot the
  statement owns (`hold_unbound_temporary`). A newtype's `&self` is recognized by the impl's
  `self_type`, since its signature names only the erased inner type. A fresh tensor
  newtype receiver (`Row(...).m()`, `mk().m()`) is held in a cell to the statement's end
  (`DropTarget::TensorBuffer`), since its buffer has no other owner. `value_self`
  names every method whose receiver is passed by value, since a newtype over a tensor makes that
  value a pointer and the LLVM parameter type cannot say which it is. A call by path (`M::get(&m)`,
  or `M::get` used as a function) passes a borrow, which `codegen_call` loads through for a
  `value_self` method.
- Associated functions (no `self_param`) lower identically without the implicit first param;
  `TypeName::func(args)` becomes `codegen_call("StructName__funcName", args)`.

A method call is recognised when a `Call`'s callee is a `FieldAccess`; the receiver's struct name
comes from the callee node's HIR type. A newtype receiver is dispatched first, to
`Newtype__method`, by the name on the HIR type: erased, it would read as its inner type, which may
be a struct with methods of its own. An enum receiver is dispatched to `Enum__method` when that
function exists and otherwise falls through to the builtin `Option` / `Result` surface. The call
site detects a by-pointer callee from its first
LLVM param being a pointer and passes the receiver place's address (via
`get_struct_ptr_and_type`, which auto-loads a `&mut Struct` receiver, and falls back to
`held_place_ptr` for an array, `Vec` or tuple element or a `*r`) rather than the loaded value.
A holder that is itself a field, tuple element or array element of borrow type names the slot
holding the borrow, so a chained access, a store or a receiver (`h.bag.items.push(x)`,
`h.bag.n = 1` with `bag: &mut Bag`) loads that slot once before addressing into the referent
(`through_held_borrow`). A binding or a `*r` already names the referent.
A `&dyn Trait` coercion of a newtype keys its vtable by the newtype's HIR name for the same reason.
`.0` on a `&Newtype` loads the inner value through the borrow (`NewtypeAccess`).

An overloaded operator needs no codegen of its own: `hir-lowering` desugars it to an ordinary
method call, so the backend emits a plain `StructName__op` call.

## Builtin Method ABI
Intrinsics on non-struct receivers resolve in `resolve_builtin_method` (`context.rs`), which maps
a receiver `Type` plus method name to a `BuiltinMethod` tag **only**: the call's result type comes
from the HIR callee node, because `checked_*` yields a monomorphized `Option<T>` instance whose
mangled name only the frontend can produce. The method-call arm of `codegen_call_expr` passes both
the receiver type (from `object.ty`) and that result type into `codegen_builtin_method`
(`expressions/methods.rs`).

- `string.len()` → `extractvalue` field 1 (O(1) stored byte length, `u64`, no conversion).
- `string.clone()` → `copy_string_bytes`: a fresh `malloc`'d copy of the receiver's bytes,
  so the clone is an owned producer (see Heap-string ownership) and never aliases a buffer
  another owner releases. An owned receiver is released once copied.
- `string.slice(a..b)` / `.slice(a..=b)` → `codegen_string_slice`, computing a
  `(ptr+start, end-start)` fat pointer (`end` = `b+1` for `..=`). Runtime bounds
  (`0 <= start <= end <= len`) and UTF-8 codepoint-boundary checks at both endpoints route through
  `codegen_guard_or_panic` (`panic.rs`): abort, no unwinding, in every build. The result is the
  computed fat pointer itself, returned by value with no stack slot, so a slice returned across a
  call boundary stays valid. The `Range` argument is consumed here; reaching it through general
  `codegen_expr` is an internal error.
- `string.char_slice(a..b)` / `.char_slice(a..=b)` → `codegen_char_slice`
  (`expressions/char_slice.rs`), the same borrowed `&string` with its range counting **code
  points** instead of bytes. Each endpoint is resolved to a byte offset by the module-private
  `neuro.string.char_offset(ptr, len, index)` helper: a byte walk that skips continuation bytes
  (`0b10xxxxxx`) and answers `-1` for an index the string does not reach. The resulting byte
  pair goes through the same `string_fat_slice` tail `.slice` uses. Only the bounds guard survives
  (`start` found, and `start <= end` on the resolved offsets, which catches a reversed range and an
  unreachable end together); the UTF-8 boundary checks do not exist here, because a code point
  index cannot name a position inside a code point. `char_offset(s, n)` for an `n`-character string
  is `len`, which is what makes the end of the string a legal upper bound.
- `string.__char_at(offset)` → `BuiltinMethod::StringCharAt` → `codegen_char_at`
  (`expressions/char_at.rs`), the Unicode scalar whose UTF-8 encoding begins at that byte, as an
  `i32`. The module-private `neuro.string.char_at(ptr, len, offset)` helper takes the lead byte's
  payload (selected from its own value, since the width follows from it) and folds in every
  following byte matching `0b10xxxxxx`, so a scalar's own bytes bound the loop and no width is
  computed up front. An offset at or past `len` answers `0`. This is the only byte-indexed read of
  a string in the backend, and its one caller is the prelude's codepoint iterator: the frontend
  refuses the method to every other module. There is no `.chars()` tag here: that call is already
  the iterator's struct literal by the time the HIR arrives.
- `seq.slice(a..b)` / `.slice(a..=b)` on an array, `Vec`, or slice → `BuiltinMethod::SequenceSlice`
  → `codegen_sequence_slice` (`expressions/slices.rs`), the slice ABI below. It resolves **ahead
  of** the collection method surface in `codegen_call_expr`, because a `Vec` receiver's `.slice`
  borrows the buffer rather than acting on the header.
- `slice.len()` → `BuiltinMethod::SliceLen` → `extractvalue` field 1 of the fat pointer (`u64`).
- `struct.clone()` → handled in the struct method-call arm rather than `resolve_builtin_method`
  (which is keyed by `Type`): when the receiver is a struct, the field is `clone`, and no
  `StructName__clone` exists, it passes `BuiltinMethod::StructClone`. Semantic analysis already
  verified the `Clone` derive. Lowers to the receiver's aggregate value: faithful for every
  struct that reaches it, since lowering sends the clone of a non-`Copy` struct whose fields call
  a hand-written `clone` to the `S__clone$derived` method it emits instead (an inherent `&self`
  method whose body is the field-by-field literal).
- `tensor.clone()` → `BuiltinMethod::TensorClone` → `codegen_tensor_clone`
  (`expressions/tensors.rs`). A tensor value is a DLPack handle, so the clone allocates a second
  handle and a second buffer and `memcpy`s the elements across: the copy is independent and both
  `data` addresses stay stable. A device tensor's clone is `__neuro_device_clone`, a buffer on the
  same GPU filled device to device, behind a handle `device_tensor_over` builds. An owned
  receiver lowers to the tensor pointer; a `&Tensor` receiver lowers to the *address of* that
  pointer. Both are `ptr` in LLVM, so the distinction comes from `recv_ty`, not from the value:
  the one auto-deref site the value-driven rule below cannot decide.
- `tensor.to(device)` → `BuiltinMethod::TensorTo` → `codegen_tensor_to` (same file). The device
  argument is the prelude `Device` enum; its tag (`extractvalue` field 0) is compared against
  `enum_variant_tag("Device", "CPU")`, and `GPU`'s index is read out of its payload words. Both
  the target and the tensor's current device are run-time values, so the lowering branches: a
  host tensor bound for the host is left alone, a device tensor bound for a GPU goes through `__neuro_device_move`, which vets the index and
  returns the same buffer when it is already there or copies it to the other GPU and frees the
  old one, a host tensor bound for a GPU is uploaded and its host buffer released, and a device
  tensor bound for the host is downloaded into a fresh host buffer and its device buffer freed. `set_dlpack_home`
  re-points the receiver's own handle (`data`, `device`, deleter), so the result is the receiver's
  handle and a transfer allocates no second tensor. On Windows, which has no GPU runtime, a
  transfer to a GPU is a `codegen_guard_or_panic` abort instead.
  `resolve_builtin_method` matches `.to` on the receiver type rather than its referent, so a
  `&Tensor` resolves to nothing: a borrow cannot be consumed. Because the result *is* the
  receiver's buffer pointer, `codegen_tensor_to` calls `mark_moved_for_drop` on the receiver;
  without it the one buffer would be freed by both the source binding and the transfer's result.
- Integer intrinsics (`wrapping_{add,sub,mul}`, `saturating_{add,sub,mul}`, `.shr(n)`) resolve
  on any integer receiver to its own type and lower in `codegen_int_intrinsic`. Both operands are
  coerced to the receiver int via `coerce_if_needed` (an argument literal may arrive widened to
  i32). Wrapping → plain `add`/`sub`/`mul`, no `nsw`/`nuw`, never trapping. `.shr` → `ashr`
  (signed) / `lshr` (unsigned), its amount through `shift_amount` (see Integer Overflow ABI). `saturating_add`/`sub` → `llvm.{s,u}{add,sub}.sat`;
  `saturating_mul` has no direct intrinsic and becomes `{s,u}mul.with.overflow` + `select`
  (unsigned → MAX; signed → MIN on differing operand signs, else MAX).
- `.abs()` on a signed integer → `codegen_int_abs`: `x < 0 ? 0 - x : x`, the subtraction through
  `codegen_int_arith` like `-x`, so `MIN.abs()` panics on the debug tier and wraps to `MIN` from
  `-O1` up. An unsigned receiver resolves to nothing.
- `.is_nan()` → `codegen_is_nan`: `fcmp uno x, x` on the receiver value, yielding the `i1` a
  `bool` lowers to. The self-comparison IS the test (NaN is the only value unordered with
  itself), and it is why the check cannot be spelled in source, where `x != x` uses the ordered
  predicate. Resolved on this slice's `Type::is_float`, the four float types.
- `checked_{add,sub,mul}` → `codegen_checked_int_intrinsic`: `llvm.{s,u}{add,sub,mul}.with.overflow`
  via the shared `emit_with_overflow`, then `build_option_value` (`collections/mod.rs`) selects
  `Some(result)` / `None` on the negated overflow bit. Branchless: both variants are materialized
  and `select`ed. The `Option<T>` instance, its variant tags, and its payload layout all come from
  the call's result type; nothing about `Option` is assumed here.
- `.parse::<T>()` → `BuiltinMethod::StringParse` → `codegen_string_parse`
  (`expressions/string_parse.rs`): `T` is read from the result's `Ok` payload. One call into the
  text parser writes the value's bits to a zeroed `u64` entry slot and returns a status, and the
  bits are narrowed and bitcast to `T`. Both variants are materialized and `select`ed on the status,
  as in `build_option_value`. The status numbers are shared with `text_parse.c`. A temporary
  receiver is released after the call, and `call_retains` counts the receiver as read.
- `.to_checked::<T>()` → `codegen_to_checked`: `T` is read from the result `Option`'s `Some`
  payload. `llvm.trunc`, then `fcmp oge lo` and `fcmp olt hi` with `lo` = `0` or `-2^(bits-1)`
  and `hi` = `2^bits` or `2^(bits-1)`: both powers of two, so exact in `f32` and `f64`,
  unlike `T::MAX`. A half receiver is widened to `f32` first (exactly), because `2^16` is past
  `f16`'s range. Ordered compares reject NaN. The payload is the saturating cast
  (`saturating_float_to_int`, shared with `as`), so no `poison` is ever built.

## Literals and Constants ABI
`codegen_literal` takes the literal's **resolved type** and emits the constant at it. An unsuffixed
literal has no width of its own and nothing coerces a call argument or a return value, so the
suffix default (`i32` / `f64`) used to reach the verifier; the suffix rule survives only as the
fallback for a non-numeric resolved type.

Module-level consts emit as `@NAME = internal constant TYPE VALUE` globals before any function
definitions, and their LLVM value is also stored in `CodegenContext.const_values` so body
references resolve without loading from the global. A constant may read one declared after it,
so emission runs in rounds: each folds every pending constant whose operands are folded, until a
round makes no progress (the checker refuses a cycle, so what is left then reports its own
error). Body-level consts fold in Rust and bind the
`BasicValueEnum` through `bind_const` (no `alloca`, purely compile-time), which records what the
name meant in the enclosing scope's frame exactly as a `val` does, so the constant ends with its
block. `codegen_identifier` resolves a local or parameter before `const_values`, matching the
checker: a local shadows a module constant, and a body constant shadowing a local unbinds the
local for its scope.

Folding uses a pure-Rust `FoldedConst { Int(i64), Float(f64), Bool(bool), Str(String) }` rather
than inkwell's const-arithmetic API (inconsistent across versions): all arithmetic happens in Rust
(wrapping ints, IEEE-754 floats, and a `(Bool, Bool)` arm for `&&`/`||`/`==`/`!=`), and a single
`const_int` / `const_float` / `const_struct` builds the final LLVM value. The `FoldedConst` path
always wraps, regardless of `overflow_checks`.

## Enum ABI
`compile` builds an `enum_payloads` table (each enum's variant payload types) and hands it to the
`TypeMapper`. `enum_payload_shape` derives the layout from it as `(slots, words)`: `slots` is the
widest variant's field count, `words` the widest single payload field's size rounded up to whole
64-bit words. The size is the field's real layout (`natural_layout`: each scalar aligned to its own
width, pointers 8 bytes, struct fields at aligned offsets), which a unit test holds to LLVM's
`TargetData` for the host; a type that rule does not settle (a vector, an alignment past 8) takes
`llvm_words`, the old upper bound that rounds every field to a word. An enum is therefore the tagged
union `{ i32 tag, [W x [K x i64]] payload }`, usable as a parameter, return, or field via
`map_type`.

`codegen_enum_construct` (`expressions/enums.rs`) writes each payload field into its slot through
`enum_payload_cell`: a zeroed `[K x i64]` stack slot the field's own type is stored into and the
slot type loaded back out of. Going through memory is what makes a slot type-agnostic (a
`string` fat pointer, a struct, an array or a tuple round-trips bit-exactly, exactly as a scalar
does) and zeroing it is what keeps a field narrower than the slot from leaving poison in the
words the load reads anyway. The cell is an `entry_alloca`, not a local one: a cell built at the
builder's position inside a loop body grows the stack by one slot per iteration. A payload may be
any sized type; semantic analysis rejects the unsized ones. `codegen_enum_value` is
the split-out half that builds an enum from already-evaluated values, and the context's
`enum_variants` table (name → declaration order) resolves `Some` / `None` tags **by name** rather
than assuming the prelude's declaration order.

## Aggregate ABIs
- **Tuples**: `map_type` → anonymous LLVM struct `{ T1, T2, ... }`. `codegen_tuple_literal`
  builds it with `insert_value` (with per-element `coerce_if_needed` for default-typed literals);
  `codegen_tuple_index` reads element N with `extract_value`, auto-loading through a `&tuple`
  borrow pointer first. Tuples flow through parameters and returns.
- **Arrays**: `map_type` → LLVM `[N x T]`. `expressions/arrays.rs` lowers array literals, index
  read/write (with a bounds guard through `codegen_guard_or_panic`, in every build), and
  `for x in arr` / `for x in &arr` / `for x in &mut arr`. `BuiltinMethod::ArrayLen` is a
  compile-time `u64`.
  `coerce_if_needed` has an element-wise array arm for typed `[i64; N] = [..]` literals.
- **Array rest**: `codegen_array_rest` builds a fresh `[T; N - start]` aggregate by loading
  elements `start..N` of the source (via `array_place_ptr`) and `insert_value`-ing them. A
  zero-length remainder (the rest-less arity-assert form) yields an undef `[T; 0]`, discarded in
  statement position.
- **Slices**: `map_type` lowers `&[T]` *and* `&mut [T]` to `slice_ref_type()`, the
  `{ ptr buffer, i64 len }` fat pointer held by value; a bare `[T]` is rejected as unsized. The
  mutable form is by value too (unlike `&mut string`): a write through a slice goes to the buffer
  the pointer names, not to the pair. `expressions/slices.rs` owns every operation.
  `slice_source` reduces the three receivers to one `(buffer, element type, length)` triple:
  an array via `array_place_ptr` with its static `N`, a `Vec` via `collection_place_ptr` plus its
  `FIELD_LEN`/`FIELD_BUFFER`, a slice by `extractvalue`. `codegen_slice_coerce` (the
  `SliceCoerce` node) pairs that triple back into a fat pointer. `codegen_sequence_slice` computes
  `(base + start, end - start)` behind a bounds guard that runs in **every** build, not only debug
  ones: an out-of-range range hands back a *view* that outlives the check, so there is no later
  point at which a release build could still notice. Index reads/writes and `for x in xs` keep the
  ordinary debug-only element guard, against the runtime length instead of a constant.
- **Newtypes**. Transparent at runtime: `Type::from_hir` erases `HirType::Newtype { inner, .. }`
  to `from_hir(inner)`, so codegen never sees a newtype. `NewtypeConstruct` and `NewtypeAccess`
  both codegen their inner expression unchanged. No backend `Type` variant, type mapping, or item
  handling. A construction is fresh when its inner value is (`is_fresh_value`,
  `builds_its_own_buffer`), so a newtype built in place and only borrowed is released by its
  statement. As a place, `x.0` is `x` itself: the place and drop walks (`held_place_ptr`,
  `moved_place`, `place_shape`, `is_fresh_value`, `reads_through_collection_slot`) pass through
  `NewtypeAccess` without adding a path segment, so a read, a `&mut` receiver and a move through
  `.0` reach the newtype's own storage and flags.

## Reference and Primitive Lowering
`map_type` lowers a reference to an opaque `ptr`, with three exceptions: an immutable `&string`
(the fat pointer itself, above), `Reference(DynObject)` (the two-word `dyn_ref_type()` struct),
and `Reference(Slice)` (the two-word `slice_ref_type()` struct, mutable or not). A bare
`DynObject` or `Slice` is rejected as unsized. `Type::Tensor { .. }` maps to an opaque `ptr`: the
value is a **DLPack handle** (a pointer to the `DLManagedTensorVersioned` that
`dlpack_managed_tensor_type` lays out), and its `data` field addresses the element buffer, whose
own layout `tensor_buffer_type` gives as a flat, row-major `[d0*d1*... x T]` array. The rank-0
tensor's buffer is `[1 x T]` (the empty product), not a zero-length array. Because the value is
just the handle, a tensor with a dynamic `?` axis maps, moves and releases like any other. Its
extents are not in the type: a site that needs one reads it from the handle or evaluates it from a
run-time argument (`codegen/extents.rs`, see DLPack Representation). The buffer layout of a dynamic
tensor is the zero-length array, since its count is not a constant. `types::static_extents` is left
only at sites whose tensor is static by construction (a literal, the status word of a checked
body); a `?` reaching it reports `UnsupportedType`, which is a compiler bug. A handle's buffer is host memory (`kDLCPU`) unless `.to(Device::GPU(n))` or a `@gpu` call
with a device operand made it device memory (`kDLCUDA`, or `kDLROCM` for an AMD build;
`TensorHome::Gpu`), and every host read of
an existing tensor goes through `load_host_data`, whose guard aborts with a located diagnostic
rather than dereference device memory. A freshly allocated handle is read with
`load_dlpack_data` directly. At `-O2` the guard hoists out of an indexing loop. The operations
with a device form branch on the handle instead (`split_on_home`): an element read or write
copies the one element through `__neuro_device_copy`, and `.clone()` copies on the GPU. On
Windows, where no tensor reaches a GPU and no runtime is linked, only the host form is emitted.

The buffer is out of line because the language has a tensor *own* it and promises that buffer a
stable address across an in-place update: neither is expressible for an SSA value, which has no
address.
It is also what makes a large tensor compilable: an aggregate copy is a whole-buffer `load`/`store`
pair that only `-O1`'s SROA turns into a `memcpy`, and SelectionDAG crashed legalizing one above
~50k elements at `-O0`. There is no size cap any more, at any optimization level.

`codegen/dlpack.rs` owns the handle: it allocates both blocks, fills every field, points `shape`
and `strides` at the per-tensor-type constants (or, for a dynamic tensor, at a per-value shape
block), and defines the one shared `deleter`. See the DLPack Representation section below.

`expressions/tensors.rs` owns the construction nodes. `alloc_tensor` is the single place the
allocator is chosen (the hook 2D's arena replaces), and every construction node routes through it,
taking back both the handle it returns and the `data` pointer it writes elements through. It takes
the run-time extents of the tensor's dynamic axes and the element run's byte length, both computed
by `element_run` (see DLPack Representation).
A literal whose elements are all constants emits the buffer once as a private `.rodata` global and
`memcpy`s it in; a literal mentioning a runtime value is written slot by slot. `zeros()`, `ones()`,
the squares (`TensorSquare`: `identity()`, `lower_triangle()`, `upper_triangle()`, whose element
is `tensor.square.holds`, an `icmp` of row against column, as a 1 or 0 of the element type) and
the random fills share `write_tensor_by_loop`, a counted loop writing straight into
the heap buffer: their element count is the type's, or for a dynamic tensor the product of the
`dims:` run-time extents (`element_run`, which traps on overflow). A constant per element made the
compiler's memory and the binary grow with the shape (BUG-147).

`codegen/extents.rs` owns the run-time extents of a dynamic tensor: `TensorExtent` (an axis of a
borrowed tensor, a constant for a static axis), `element_run` (the element count and byte length of
a construction or a result, trapping on overflow), and `eval_extent`, the one evaluator for a
`HirExtent`, shared by the external-body wrapper's results and a shape cast's new extents.

`expressions/tensor_rng.rs` is `Rng`'s generator, Philox 4x32-10, emitted inline wherever a draw
is made: no module-wide state and no helper call. Counter = (position low, position high, stream
low, stream high), key = (seed low, seed high). `TensorRandom` reads the three `u64` fields of the
`&mut Rng` it is handed by position (key, stream, position, the prelude's declaration order),
writes slot `i` from the block at `position + i`, and stores `position + count` back; the loop
carries no state, so it vectorizes. `f16`/`bf16`/`f32` draw in `f32` from 24-bit uniforms
(`word >> 8`), `f64` in `f64` from 53-bit ones (the block's first two words joined, `>> 11`). A
uniform fill is `low + (high - low) * u`; a normal fill is the Box-Muller cosine branch,
`u1 = (bits + 1) * 2^-bits` in `(0, 1]`, through the host math library's `log` and `cos`. The
prelude reaches the same block through the library intrinsic `__philox(key, stream, position)`,
dispatched by name in the call arm and answering the block's first two words as a `u64`, so
`.uniform()` and an `f64` fill at one position give the same bits.

**No tensor loops.** Every operation over a tensor's elements (the operators, `@`, compound
assignment, slices, permuting shape casts, reductions, sorts, `einsum`, elementwise math, the
mask operations and `.select`, `.cast::<U>()`, `Tensor::concat` / `Tensor::stack`, `.gather`, and the traversals) reaches this backend as a call to the function `hir-lowering` outlined it into,
whose body `mlir-backend` computes. Their HIR arms here answer `computed_in_mlir`, an internal
error. What stays is what has no loop: building a handle, reading or writing one element,
re-describing a handle, cloning, moving between devices, and the grad slots.

`expressions/tensor_index.rs` owns the element read `t[i, j]` and the element write. The index is
arithmetic on the flat row-major run behind `data`: each position contributes `position * stride[k]`,
where a static tensor's strides and extents are constants and a dynamic tensor's are read from its
handle (`handle_axes`). The position is guarded against its axis's extent by `guard_tensor_position`
in every build as an array index is (`overflow_checks` gates integer overflow only, because wrapping gives
an overflow a defined result and an index past the storage has none). One `getelementptr` and one
`load`; with no axes (`.item()` on a rank-0 tensor) the offset is zero. A receiver no binding owns
is freed afterwards through `release_receiver_temporary`.

`release_receiver_temporary` frees the buffer of a value built for its one consumer (an operator
result, a call's return, a tensor constructor, a reduction, a slice, a join, a gather) that otherwise has nothing to
release it. The predicate (`builds_its_own_buffer`) is a whitelist of shapes that provably
allocate their own buffer, not "anything that is not a place": an `if`, a `match` or a block
yields whatever its branch yields, which may be a buffer a binding still owns. A shape cast and a
`.detach()` are on it, since they consume their receiver, and so is a tensor read out of a fresh
temporary (`make().b`), which the read moved out of it. An element read uses it, and so does an
expression statement whose value is a tensor: nothing reads that value, so `&a + &a;` would leak.

`tensors.rs`'s `codegen_tensor_redescribe` lowers the order-keeping casts, `.reshape(...)` and
`.flatten(...)`: the receiver is consumed (`mark_moved_for_drop`) and its own handle returned
after `build_dlpack_redescribe` rewrites its `ndim`, `shape` and `strides`. Its run-time extents
(the cast's `dims`) are evaluated against the receiver first, through the same `eval_extent` the
external wrapper uses. A static result points back at the type's globals and a dynamic one at a
fresh shape block; a dynamic receiver's old block is freed once nothing reads it. The elements are already in the result's order, so a reshape of any size costs three
stores, allocates nothing, and does not move `data`.

`expressions/elementwise_math.rs` lowers `HirExprKind::Math` on a scalar: `Exp`, `Log`, `Tanh`,
`Sin`, `Cos`, `Erf` and `Pow` call the host math library's `__neuro_<function>_f32` / `_f64`
(below); `Sqrt` and `Abs` are `llvm.sqrt` and `llvm.fabs`, one exact instruction each; `Clamp` is
`llvm.maximum` then `llvm.minimum`, both NaN-propagating; `Sign` is two ordered compares and two
selects, so NaN passes through; `IsNan` is `fcmp uno` of the value with itself. A half-precision
value is widened to `f32` around the function and narrowed once after it, because the
intrinsics' `half` / `bfloat` overloads are not ones every target lowers.

**Host math.** `codegen/host_math.ll`, generated from `host_math.c` by
`tools/regen_gpu_runtime.sh` with contraction off, defines the seven functions for `f32` and
`f64`, each within one ulp, branch-free (selects, no data-dependent branch) and calling only LLVM
intrinsics, so the same bits on every host and a loop over one vectorizes. An `f32` function
computes in `f64` with no fused multiply-add, which keeps a `--target-cpu generic` build at full
speed; an `f64` one uses `llvm.fma` for its exact products. `host_math::link_host_math` links the
library into a module that declares any of its symbols, internal and `alwaysinline`.
`mlir-backend` emits `llvm.exp`-style intrinsics and `erff` / `erf` calls for a tensor;
`link_external_bodies` runs `host_math::route_library_calls` on a host body first, which points
each at the library's symbol and refuses an overload it has no form of (a vector), then links the
library into the body before its `-O2` run, so the calls inline before the loops vectorize.

**Multiply-add without FMA.** A contraction step is `llvm.fma`, which LLVM lowers to one `fmaf` /
`fma` library call per lane on a CPU without the instruction (`--target-cpu generic` on x86-64),
and the loop around it stops vectorizing. `host_math::expand_fused_multiply_add` replaces every
`llvm.fma.f32` and `llvm.fma.v<N>f32` declaration with an internal `alwaysinline`
`__neuro_fma_f32` / `__neuro_fma_v<N>f32` when `TargetCpu::has_fma` is false (x86-64 without
`fma`; every other host has it). The body computes the exact product in `f64`, adds the
accumulator rounded to odd (TwoSum recovers the error; the overshoot test is `s * e < 0`, since
SSE2 has no 64-bit compare and no step can underflow) and rounds to `f32` once: the hardware's
bits for every input, checked against `vfmadd` on 400 million random and edge cases. It runs on
the final module after `link_host_math`, and on a host body before its `-O2` run, so the loops
still vectorize. An `f64` step keeps the library call.

A `&Tensor` is the address of a cell holding the handle. `codegen_reference` lends a tensor place
(a field, an element, a newtype's `.0`) through the slot `held_place_ptr` finds, which already holds
the handle, so a reference a `&self` method returns into `self` still points at the caller's value.
That is how an outlined operation borrows `layer.w`. Any other tensor operand gets a fresh cell
holding its handle; whoever borrows it reads and writes the buffer, never the cell.

## DLPack Representation
A tensor value *is* the exchange structure DLPack 1.1 defines, so the pointer a Neuro
program passes around is the pointer a foreign consumer takes: there is no wrap step at an FFI
boundary. `type_mapping.rs` holds the layout (`dlpack_managed_tensor_type`), the dtype table
(`dlpack_dtype`, covering every integer, float, `bf16`, FP8 and `bool` element), and the buffer sizing
(`tensor_buffer_bytes` for a static tensor); `codegen/dlpack.rs` holds the emission and
`codegen/extents.rs` the run-time sizes (below).

Fields are filled at construction: `version` `{1, 1}`, `manager_ctx` the control block below,
`deleter` the shared
`__neuro_dlpack_deleter` (`__neuro_dlpack_device_deleter` for a device tensor, which returns the
buffer through `__neuro_device_free`), `flags` 0 (the buffer is writable), `device` `{kDLCPU, 0}`
or `{kDLCUDA, 0}` (`{kDLROCM, 0}` for an AMD build), `ndim` the
rank, `dtype` from the table with `lanes` 1, `byte_offset` 0, and `shape` / `strides` pointing at
the extents and element strides. For a static tensor those are private constants named
`__neuro_dlpack_shape_<mangle>` / `__neuro_dlpack_strides_<mangle>`, shared by every value of that
tensor type. A dynamic tensor's point into its own shape block (below). Strides count **elements,
not bytes**. Rank 0 has no axis, so both pointers are null: DLPack's own spelling for a scalar.

**Row views.** `build_tensor_view` describes one row of a handle in storage the caller holds
(a stack slot of `dlpack_tensor_storage_type`): the parent's version, flags, device and dtype,
`data` advanced by `position * stride` elements, `shape` and `strides` pointing one slot into the
parent's arrays, and a fresh control block. Nothing is allocated. Its deleter,
`__neuro_dlpack_view_deleter`, releases only derivative slots, so releasing a view never frees
the buffer.

**Dynamic shapes.** A tensor type with any `?` axis gets a per-value shape block, one `malloc` of
`2 * rank` `i64`s: the extents of every axis, then the row-major strides (`write_shape_block`).
`shape` points at its start and `strides` at its second half, and the control block's `shape`
field owns it. The dynamic axes' extents are the run-time values the construction or the call
supplied, and a static axis of a dynamic tensor is still the constant. A static handle that is
widened to a dynamic type keeps its constant arrays, and every reader goes through the DLPack
fields (`handle_axes`, `handle_extent`), never the type, so both kinds are read the same way. The
block comes from `alloc_fn`, so a `pool` body takes it from its arena like any other buffer, and
the deleter releases it through `release_fn`, which tells the two allocators apart by the pointer.

**Run-time sizes.** A dynamic buffer's element count and byte length are computed when it is
allocated (`element_run`): the product of the extents, and that product times the element width,
each multiplication under the `llvm.umul.with.overflow` trap that panics `tensor size overflows`
at the construct's offset. The byte length must also leave room for the alignment padding, so the
rounding to `DLPACK_DATA_ALIGN` cannot wrap (`alloc_host_buffer` pads at run time for a dynamic
length and folds to the same constant for a static one). A copy of an existing handle takes its
byte length from the control block's `data_bytes`, which records the unpadded length at allocation
(`dlpack_copy_length`), so `.clone()`, `.to(device)`, the byte read and write, and the staging
copies never recompute a size. A clone's own dynamic axes come from the source's extents, and a
read from bytes takes them from the file's stored shape.

`manager_ctx` carries the compiler's own per-tensor control block
(`dlpack_control_block_type`), which trails the exchange structure inside the SAME `malloc`
(`dlpack_tensor_storage_type`): a struct's first field sits at offset 0, so the allocation's
address is already the `DLManagedTensorVersioned*` a foreign consumer takes, and `deleter`'s one
`free(self)` releases both. Reserving the field therefore costs a store, not an allocation. Its
fields are `data_bytes`, the unpadded element-buffer length, the two derivative slots
(`DerivativeSlot`): `grad`, and `hessian`, which only a `@grad(order: 2)` `.backward()` fills, and
last the `shape` block a dynamic tensor owns, null for a static one. Each derivative slot is null,
or a handle the slot OWNS. The block is reached at its fixed offset in the storage block
(`dlpack_derivative_slot`), never by loading `manager_ctx`, because a handle built by a foreign
producer carries that producer's context in the field. The deleter reads both slots and releases
each filled one through the derivative's own deleter before the buffer (`release_derivatives`),
which is sound because `__neuro_dlpack_deleter` only ever runs on a handle whose `deleter` field
names it, and only this compiler writes that name; `a_tensor_is_released_through_its_own_deleter`
pins the order and that `manager_ctx` is never read.

**The derivative slots' operations** (`codegen/expressions/tensor_grad.rs`), dispatched ahead of
the builtin table because most are unit: `.grad()` / `.hessian()` check their slot and panic on
an empty one, then yield the slot's own ADDRESS as the `&Tensor` (a `&Tensor` is the address of a
cell holding the handle, and the slot is one, so no copy); `.zero_grad()` is
`release_derivatives`, emptying both; `__set_grad(g)`, the private method a `.backward()` lowers
to, releases BOTH slots and stores `g` (marked moved), so a first-order `.backward()` never leaves
a Hessian of an earlier point behind; `__set_hessian(h)`, which the lowering emits after it under
`order: 2`, releases and fills the Hessian slot alone. `.backward()` itself never reaches the
backend. An order-preserving shape cast keeps the handle, so it releases both slots: its result
starts without the consumed receiver's derivatives, exactly as the permuting path's fresh handle
does. `HirExprKind::TensorDetach` (`.detach()`, `codegen_tensor_detach`) is that same move
without the re-description: the handle, marked moved, with both slots released. The gradient
fence it stands for is the derivative transform's; at run time it only forgets derivatives. The slots assume a handle this compiler built, which every handle is while nothing imports
a foreign tensor.

Two allocations for the tensor, not one: the structure and its control block come from `malloc`,
the elements from the over-aligned allocator at 64 bytes, because DLPack requires a 64-byte-aligned `data` and `malloc`
guarantees only `max_align_t`. Fusing them would need the structure's size rounded up to 64 as an
IR constant expression, and LLVM has been withdrawing constant-expression arithmetic; the
element buffer's size is computable in Rust for a static tensor and at run time for a dynamic one,
which is why the structure is never sized from the type. The allocation size is rounded up to the alignment, but only the unpadded element run is ever copied.

**The over-aligned allocator is spelled per-platform** (`ALIGNED_ALLOC_FN` / `ALIGNED_FREE_FN` in
`codegen/context.rs`, the single place both names are chosen). C11's `aligned_alloc(alignment,
size)`, released by ordinary `free`, is not in Microsoft's UCRT: their `free` cannot release an
over-aligned block, so MSVC offers `_aligned_malloc(size, alignment)`, taking the same pair the
other way round, paired with `_aligned_free`. `codegen/dlpack.rs` is the only call site and orders
the arguments; the deleter frees the buffer through `ALIGNED_FREE_FN` and the structure through
plain `free`, since on Windows the two blocks come from different allocators and crossing them
corrupts the heap rather than leaking. Codegen targets the host
(`TargetMachine::get_default_triple`), so the host `cfg` is the target's.

Release goes through the handle's own `deleter` field (`build_dlpack_release`), never through a
direct free, so the release a scope exit performs is provably the one a foreign owner performs.
`__neuro_dlpack_deleter` releases the gradient and the Hessian, then `data`, then the shape block,
then the structure, in that order: reading `data` or the shape block out of a block it had already
freed would be a use-after-free. A static tensor's shape block is null, which the release ignores.

**Wrapper extents.** `codegen_external_body` describes a dynamic operand with the extents and
strides its handle carries (`handle_axes`), so the memref a body computes over is the run-time
shape. A result with `?` axes is allocated from `HirFunction::result_extents`: one `HirExtent` per
dynamic axis of the result, a tuple's parts in order, each evaluated by `eval_extent` against the
call's operands. The operands are the parameters: a tensor is `Axis { operand, axis }` (read from
its handle, a `&Tensor` loaded to it first), an integer is `Scalar(operand)` (widened by its
signedness), and `Constant`, `Add`, `Sub`, `Mul` and `Div` (floored, unsigned) combine them. The
same evaluator sizes a shape cast's result (operand 0 is its receiver). The device staging
(`stage_result`, `stage_operand`, `stage_output`) takes the same run-time dims and byte length, so
a device buffer and a host one are sized alike.

## if / else-if / else Lowering
`codegen_if` lowers an `if / else if+ / else?` chain as a binary tree: each call creates
`then`/`else`/`ifcont` blocks, and the `else` block hosts the final `else` body or recursively
calls `codegen_if` with the first remaining `else_if` arm (`split_first` recursion), so every arm
is mutually exclusive and the final `else` is reached only when all conditions are false.

A value-producing `if`/`else` in expression position goes to `codegen_if_expr`: a result `alloca`
written per arm, loaded at the merge block. A trailing `if` acting as a block's or a body's value
arrives as a `HirStmt::Expr` holding an if-expression: **hir-lowering owns that promotion**, so
the backend needs no rule of its own and `codegen_body` handles only `HirStmt::Expr` tails.

`codegen_body` applies the same test to a function body's tail: a `HirStmt::Expr` counts as the
implicit return only when its own type is not `HirType::Void`. A trailing `if` with a `return` in
every arm is typed `void`, having no value to give; reading it as the implicit return returned the
`i32` placeholder that stands in for a void position, so a function returning anything else failed
the verifier with `ret i32 0`. Such a body takes the statement path, whose dead merge block is
already closed with `unreachable`.

`codegen_block_expr` reads a trailing `HirStmt::Expr` as the block's value only when its type is
not `HirType::Void`: a block ending in a call to a unit function has no value, and asking for one
failed with "function call returned void when value expected". A `void` tail is emitted through
`codegen_stmt` like any other non-expression tail, which is also the shape the named-argument
hoisting rewrite produces for a unit call.

An `unsafe` block lowers through `codegen_block_expr` exactly like a bare block, emitting
identical IR.

## Match Lowering
`codegen_match` (`expressions/matches.rs`) evaluates the scrutinee **once** into an alloca, then
builds a per-arm test-block chain: each arm ORs its `HirMatchTest`s (tag compare / scalar `==` /
range `lo<=x<=hi`, signed vs unsigned by scrutinee type / string bytes) and branches to the arm body or the next
test. An arm body materializes its bindings (the whole scrutinee, or an enum payload slot decoded
by `decode_enum_payload_field`, the inverse of the construction encoding through the same cell),
evaluates the guard (branching
to the next arm on failure), then evaluates the body into a shared result slot. Bindings are saved
and restored in the name maps per arm, and the fall-through block is `unreachable`, because
exhaustiveness is a frontend guarantee.

Ownership of an enum payload crosses at the arm. The match disowns every held drop flag of the
scrutinee as soon as ANY arm binds (which arm ran is a runtime fact and the flags are static)
so the arm's binding has to be what releases what it took. Each arm body therefore runs in a drop
scope of its own, and `register_bindings` registers an owning payload binding in it; an
arm that MOVES the payload out disarms the flag first, through the ordinary
`mark_moved_for_drop` on the arm body, and the scope then releases nothing. The disowning hands
back each flag with the value it held, and an arm that binds NOTHING (`B(_)`, `_`) stores them
back at its entry: it took nothing, so the scrutinee still owns the whole value and its scope
releases it. An arm that binds releases what its pattern left unbound once it is taken, after
its guard (`release_arm_remainder`): when the match took the scrutinee over (it disowned a place
whose flags all held, or the scrutinee is a fresh temporary), `release_unbound_parts` walks the
matched alternative's test and its bindings' paths together, releasing whole each owning part no
path enters, down enum payload slots (`payload_slot`), array elements and tuple or struct fields
(`field_part`, positions from `held_positions`). An arm of several
alternatives records which one matched in `match.alt.index`, which the release switches on. Any
other shape a path enters is left as it is.

`codegen_pattern_test` walks a test tree over a place: `pattern_part` turns each `HirPatternStep`
into the address of that part (a GEP into the enum's payload slot or the array, a load through a
borrow, or a fresh fat pointer for a slice's rest), so nothing copies an aggregate to test one
field. Every failing test branches straight to `fail_bb` rather than folding into one `i1`: a
payload of the wrong variant holds undefined bytes, and `and false, poison` is poison. A `StrEq`
(`codegen_str_test`) compares the masked length first and only then `memcmp`s the bytes against
the literal's `.rodata` copy, so the compare always has a constant size, which LLVM expands into
a few wide loads.

An arm's alternatives share one body. `binding_slots` makes one alloca per binding,
`codegen_alternatives` tests each alternative and `store_bindings` fills the slots along that
alternative's path before jumping to the body, where `register_bindings` runs once. A guarded arm
of several alternatives records which one matched, and a failed guard switches on that to resume at
the next. An arm's drop flags are only armed past the tests, so a failed guard leaves the scrutinee
to the arm that runs.

`codegen_pattern_test`, `release_remainder`, `SavedBinding`, `bind_arm`, and `restore_bindings` are `pub(crate)` so
`val_else.rs` can share them.

## val-else Lowering
`codegen/val_else.rs`. The scrutinee is stored once into an alloca, `codegen_pattern_test` picks
the branch, and the else block runs in its own drop scope with its binding saved and restored. The
success block's bindings are materialized by `bind_arm` and deliberately **not** restored: they
belong to the enclosing block, which is the whole difference from a match arm. Their ownership
follows a `match` (`taken_ownership`): the statement moves a place scrutinee, so on the path whose
bindings own something (`holds_owner`, the checker's rule) the place gives up what it holds (`mark_held_moved_for_drop`) and the binding
takes it, and a temporary has no other owner to begin with. The binding registers in the enclosing
scope on a hit and in the else scope on a miss; a temporary missed with no else binding is
destroyed there whole. On a hit, what the bindings leave of a value the statement took over (a
place it disowned, or a fresh temporary) is released at once by `release_remainder`, the
single-alternative form of a match arm's release. The else block is
terminated with `unreachable` if it still falls through; the frontend has already rejected that
case, so this only keeps the emitted function verifier-clean.

## Logical Operator Lowering
`&&` / `||` short-circuit. `codegen_binary` intercepts them before eager operand evaluation and
delegates to `codegen_short_circuit`: evaluate the LHS in the current block, conditionally branch
to a `logic.rhs` block (taken only on the deciding edge: true for `&&`, false for `||`), and merge
the RHS value with the short-circuit constant (`false`/`true`) via a phi in `logic.merge`. Both phi
predecessors are captured *after* their side is emitted (`get_insert_block`), so an RHS that
appends blocks (a nested if-expression) works, and an RHS that terminates its block is dropped from
the phi. Operands are guaranteed `i1` by semantics; the eager `And | Or` arm is an unreachable ICE
guard.

`codegen_binary` also checks that both coerced operands are integer or float values **before** the
operator match (every arm calls `into_int_value` / `into_float_value`, which *panic* on a struct,
array, or pointer rather than returning an error), and answers one that is not with
`CodegenError::InvalidOperandType`. Semantic analysis and HIR lowering both reject such an operand,
so this is the backstop rather than the diagnostic.

`BinaryOp::NullCoalesce` reaching `codegen_binary` or `fold_const` is an `InternalError`: `??` is
desugared to a `match` by hir-lowering, so a binary node still carrying it means the HIR did not
come from that pass. `??` in a const expression is rejected outright.

`fold_const` computes in `i128` and range-checks every arithmetic result against the node's own
resolved type, answering `CodegenError::ConstOverflow` when it does not fit. `+`, `-`, `*`, `/`,
`%` and unary `-` all go through that check, and `MIN / -1` and `MIN % -1` are recognised against
the operand type's minimum because neither is caught by the range alone. A `const` never reaches
the run-time tier that would choose between panicking and wrapping, so an initializer that
overflows has no defined value under both rules at once and is rejected instead of folded.
Operators with no run-time overflow rule keep their run-time meaning: `&`, `|`, `^`, `~` and `<<`
truncate to the node's type, and an `as` cast still narrows explicitly.

## Loop Lowering
`codegen_loop` mirrors `codegen_while` without a condition block: it branches unconditionally into
`loop.body` and back to its top, so the only exit is a `break` (`LoopTargets { continue_bb: body,
break_bb: exit }`, so `continue` re-enters the top). A `break`-less `loop` leaves `loop.exit`
without predecessors, and the function epilogue supplies its terminator.

A by-value `for` over an array a binding tracks leaves the array its flags. Each pass moves the
current element's flags onto the loop binding (`element_owner_flags`, `take_element_flags`, a
`select` per position since the index is a run-time value), so a `break` or `return` leaves the
array to release what the loop never reached. An array with no drop entry is disowned at the head.

`LoopTargets` carries `break_slot: Option<PointerValue>` for the value form: `codegen_loop`
allocates a result slot when the loop's HIR type is non-`Void` and returns the loaded value, and a
value `break v` stores into the resolved loop's slot before branching.

It also carries `label: Option<String>`. `break` / `continue` resolve via `resolve_loop_target`: a
labeled one scans `loop_targets` from innermost out for the matching label, an unlabeled one takes
the top. Label validity is guaranteed by semantic analysis, so an unresolved label is an
`InternalError`.

The counted loops: `codegen_for_range` (`statements/loops.rs`), `codegen_for_each`
(`expressions/arrays.rs`), `codegen_slice_for_each` (`expressions/slices.rs`) and
`codegen_vec_for_each` (`collections/vectors.rs`); a tensor head has its own form
(`codegen_tensor_for_each`, described with the map walk further down). The three
sequence loops bind by the head's
type (`loop_binding_type` / `store_loop_element`): a by-value head stores each element, a
borrowed one (`&arr`, `&mut v`, any slice) its slot address, except that a `&string` binding is
the element's own fat pointer, held by value as every `&string` is, and an element that is itself
a reference under a by-value head is stored as the reference it is. Each takes an
`index: Option<&str>`, the `u64` position binding of `for (i, x) in xs.enumerate()`. `loop_index.rs`
owns its scope bookkeeping: `bind_loop_index` opens a slot and shadows the name across
`variables` / `variable_types` / `type_env`, `store_loop_index` refreshes it at the top of the
body, and `unbind_loop_index` restores the outer meaning at the exit block. The array and `Vec`
loops publish their own induction variable; the range loop steps a separate zero-based counter in
its step block, because its induction variable carries the range's bounds and element type rather
than a position. The slot is never the induction variable itself even where the values agree:
`mem2reg` erases the copy, and aliasing a slot the loop steps would make a future edit silently
wrong.

`codegen_for_range` takes a `reversed` flag for `.rev()` and keeps its ASCENDING induction
variable, mirroring it onto the user's binding at the top of the body (`start + last - k`).
Counting the binding down instead would have to step below `start` to terminate, and on an
unsigned range starting at zero that step wraps to the top of the type: the loop would never
exit. Both the mirror's sum and its subtraction wrap, which is correct: every value yielded
lies inside the element type, so the arithmetic is exact modulo its width. A reversed slice
axis is the same reflection one level down: `copy_tensor_slice` maps result coordinate `c` to
source `extent - 1 - c`, about the range's own extent, since the base offset already carries
its start.

A `.step(n)` head evaluates its stride once, before the loop, and aborts with `range step must
be positive` unless it is (`codegen_range_stride`, in every build: a zero stride would never
exit). The step block then leaves the loop when the distance still to go, `end - current` taken
as an unsigned difference, is no more than the stride (less, for an inclusive range), before it
adds: adding first would wrap `(0u8..255).step(10)` from 250 back to 4. A reversed stepped range
keeps the same mirror, so its binding is `last - j * n`. A stepped slice axis maps result
coordinate `c` to `c * step` along its walk, reflected about the range's last position when it
is also reversed.

`codegen_for_each` and `codegen_vec_for_each` take the HIR's `reversed` flag for a
`for x in v.rev()` head and keep the ascending counter, reading element `len - 1 - i` (element
drop flags by that real index). The `Vec` loop reads `len` once; a consuming reversed walk sets
the header's length to the index of each element as the binding takes it, so the release after a `break`
frees exactly the elements still below it.

An unstepped inclusive range takes the same exit with a stride of one, so it leaves on `end`
itself before adding. `250u8..=255u8` otherwise stepped 255 to 0, which `i <= 255` admits, and
never exited; an exclusive range needs no such check, since its condition already stops short.

## Integer Overflow ABI
Integer `+` / `-` / `*` and unary `-` honor the overflow rule, keyed off
`OptimizationLevelSetting`:
- `-O0` → `overflow_checks = true`. `codegen_int_arith` emits
  `llvm.{s,u}{add,sub,mul}.with.overflow`, extracts `{result, overflow_bit}`, and hands the
  negated overflow bit to `codegen_guard_or_panic`, so an overflow prints
  `panic: integer overflow at file:line:col` and aborts through the same outlined thunk every
  other guard uses. `codegen_binary` therefore takes the expression's source offset.
- `-O1..-O3` → `overflow_checks = false`. `emit_wrapping_int_arith` emits plain
  `build_int_add/sub/mul` (two's-complement wrap).

Signedness picks the `s`/`u` variant via `TypeMapper::is_unsigned_int`. Bitwise ops
(`build_and`/`or`/`xor`, `build_not` for `BitNot`) and floats are unaffected.

A shift (`<<`, `.shr(n)`) whose amount is outside `0..width` (a signed negative amount reads as
a huge unsigned one) is an overflow under the same rule: `shift_amount` (`binary.rs`) guards it
with `panic: shift overflow` at `-O0` and masks it to `amount & (width - 1)` above, so LLVM's
`shl` / `lshr` / `ashr` never sees an amount it would turn into poison. The mask folds away
wherever the amount is provably in range. A constant `<<` folds only for an amount inside
the width; any other is `ConstOverflow`, as an overflowing `+` in a constant is.

Unary `-` on an integer is `0 - x` and overflows exactly where that subtraction does (at a
signed type's `MIN`, and at every nonzero value of an unsigned type), so `codegen_unary` builds
a zero and hands the pair to the same `codegen_int_arith` (`pub(super)` for that caller),
taking the expression's source offset like `codegen_binary`. Emitted separately as
`build_int_neg` it wrapped silently on the debug tier while `0 - x` panicked, so the two
spellings of one quantity disagreed.

A negation whose operand is an integer **literal** short-circuits that path and is materialized
through `codegen_literal` with the magnitude already negated. The checker range-checks such a
negation against the value it denotes, so it is in range for its type and there is nothing to
guard; computing it would be wrong as well as redundant, because the most negative value of a
signed type is written as a magnitude one past that type's maximum and narrows to `MIN`'s own
bit pattern, on which `0 - MIN` overflows.

## Integer Division ABI
Integer `/` and `%` go through `codegen_int_div_rem`, which guards the two operand pairs LLVM's
`sdiv` / `udiv` / `srem` / `urem` leave undefined. Left unguarded these are not quietly wrong:
`-O0` dies of `SIGFPE` with nothing printed, and `-O1` and above fold the surrounding code around
a poison value.
- **Zero divisor**: guarded in *every* build, panicking `division by zero` / `remainder by zero`.
  It is not an overflow and has no two's-complement answer to wrap to, so there is no defined
  release behaviour the check could be dropped in favour of. The guard folds away wherever the
  divisor is a constant or its range is known.
- **`MIN / -1`** (signed only), an integer overflow, so it follows the rule above: with
  `overflow_checks` it panics `integer overflow`; without, the divisor is replaced by `1` through a
  `select`, since `MIN / 1` is `MIN` and `MIN % 1` is `0` (the two's-complement wraps), and `-1`
  never reaches the instruction. `MIN` is `1 << (width - 1)`, built from the operand's own width
  because `const_int` truncates rather than sign-extends.

Unsigned operands skip the second guard: no unsigned quotient is unrepresentable.

## Panic Runtime ABI
Panic-family builtins `panic(msg: string)`, `assert(cond: bool)`, `unreachable()` lower in
`panic.rs`. Contract: **abort, no unwinding**, no landing pads, so the happy path is zero-cost and
`Drop` fires only on normal scope exit. The `Call`→`Identifier` arm intercepts these names via
`CodegenContext::is_panic_builtin` before `codegen_call`, but only when no user function of the
same name is registered (user functions shadow, matching the semantic resolver).

Each builtin writes its diagnostic to stderr (fd 2) via external POSIX `write`
(`get_or_declare_write`), then calls libc `abort` (`get_or_declare_abort`, `noreturn cold`) plus an
`unreachable` terminator:
- `panic` → write `"panic: "`, the msg fat-ptr, `" at file:line:col\n"`, abort.
- `unreachable` → write `"internal error: entered unreachable code at file:line:col\n"`, abort.
- `assert` → true falls through to `assert.cont`; false enters `assert.fail` (write
  `"assertion failed at file:line:col\n"`, abort).

That sequence is **not** emitted inline. See Error-Path Outlining. The `file:line:col` suffix
comes from the `Call` span start, resolved against the module text (empty when no source is
supplied).
`write` + `abort` are POSIX/libc (Linux, macOS; MSVC CRT on Windows). `abort` runs no exit hook, so
`build_thunk_body` records each panic thunk's FIRST instruction for the standard-output drain,
ahead of the diagnostic's first `write`. Recording the `abort` call instead (until BUG-067) put the
drain after the diagnostic, so on a shared pipe the panic printed before the output leading up to
it. See Exit-path draining.

Because `panic` / `unreachable` terminate the block with `unreachable`, following statements are
dead code: `codegen_stmt` early-returns when the block is already terminated, and `codegen_return`
and `codegen_body`'s tail path skip the `ret` when evaluating the returned expression terminated
the block (`func f() -> i32 { panic("x") }`). This keeps LLVM from seeing instructions after a
terminator.

## Error-Path Outlining
`outlining.rs` emits every panic-family failure path into a module-private cold function and leaves
one call at the failure site, so the diagnostic machinery never sits inline in the function that
can fail. It covers `panic` / `assert` / `unreachable` and every `codegen_guard_or_panic` caller:
array and `Vec` bounds, string-slice bounds, UTF-8 codepoint boundary.

- Thunks are named `neuro.cold.panic.N`, `Linkage::Private`, with attributes
  `cold noreturn noinline minsize`; the call site repeats `cold noreturn` so the information
  survives inlining of the *enclosing* function. `noinline` is load-bearing: without it the inliner
  folds a single-call-site function straight back in.
- `cold_thunks: HashMap<(bool, String), FunctionValue>` dedups by (takes a runtime message,
  constant diagnostic text). Monomorphization's copies of one generic body render identical text
  from the same span and therefore share one thunk.
- The runtime-message form is a `(ptr, i64)` thunk: only the constant fragments are baked in, the
  fat pointer travels as two arguments. `emit_write_cstr` / `emit_write` / `emit_abort_unreachable`
  (`panic.rs`) are `pub(crate)` for it, and `build_thunk_body` saves and restores the builder
  position since thunks are created lazily mid-function.
- `mark_cold_branch(branch)` attaches `!prof` `branch_weights` (`2000 : 1`) to every guard
  branch. Every guard in the language has one shape (continuation on true, failure on false), so
  the cold edge is always the false one and the helper takes no side argument.

## Standard-Output ABI
`print(text: string)` / `println(text: string)` lower in `io.rs`. The `Call`→`Identifier` arm
intercepts them via `CodegenContext::is_io_builtin` after the panic family and under the same
user-function-shadows rule. Both return unit, so the dispatch yields `Ok(None)`: a statement
discards it, and value position reports the ordinary void-where-a-value-was-expected error.

The argument is already the `{ ptr, i64 }` fat pointer (interpolation renders every hole before the
call is reached), so lowering is an `extractvalue` pair and a call. `println` follows the text with
a second call over `neuro.print.newline`, a one-byte `.rodata` global emitted once per module. That
byte is `\n`; on Windows the CRT's text-mode fd 1 turns it into `\r\n`, which is why the
`print_builtins` and `examples` tests compare stdout with line endings normalized.

Output is **buffered**. `PRINT_BUFFER_BYTES` (4096) bytes of `.bss` (`neuro.print.buffer`) plus an
`i64` fill counter (`neuro.print.used`) and an `i8` mode cache (`neuro.print.mode`), all
`Linkage::Private`. Four module-private helpers, each emitted on first use, each saving and
restoring the builder position because they are built lazily mid-function:

- `neuro.print.emit(ptr, i64)`: the only thing a builtin calls with bytes. Copies into the buffer
  when they fit; drains first when they do not; and when they are larger than the buffer could ever
  hold, hands them to `write_all` directly after that drain, so one enormous string stays one
  syscall instead of being chopped into pages. `emit` has consumed the bytes by the time it
  returns on every path, which is what lets `codegen_io_builtin` free an owned argument right
  after the call.
- `neuro.print.flush()`: drains and zeroes the counter. A no-op when nothing is buffered, so it
  is cheap enough to call unconditionally from an exit path.
- `neuro.print.line_end()`: emitted after `println`'s newline. Resolves `isatty(1)` once into
  `neuro.print.mode` and drains only when fd 1 is a terminal, so interactive output stays
  line-by-line while a pipe or file gets the full buffer. The compiler knows where the line
  boundary is, so the runtime never scans bytes for `\n`. `print` writes no terminator and so
  calls this not at all: the same rule C's line-buffered stdio follows. `isatty` is declared as
  `_isatty` on Windows, chosen with `cfg!(windows)` since `neuroc` compiles for the host.
- `neuro.print.write_all(ptr, i64)`: the drain primitive, holding the short-write retry loop:
  `write` may consume less than it was offered (a pipe with a full buffer does exactly that), and
  a bare call per site would silently truncate the language's primary result channel. The loop
  stops on a non-positive return so a closed or failing descriptor cannot spin.

`split_printable` reports a non-aggregate operand as an internal error rather than asking it for a
struct variant it has not got.

### Exit-path draining
Buffering is only sound if the buffer always reaches fd 1 before the process stops, and the
language stops in exactly two ways: `main` returns, or the panic runtime calls `abort`. `abort`
runs no exit hook, and the Windows fallback linkers are invoked with `/ENTRY:main`, so `atexit`
and `llvm.global_dtors` are not available to lean on either.

`finalize_stdout_buffer` (io.rs) inserts the drain instead, called from `build_module` after every
body is generated and before soft-float linking and `verify`. It returns immediately unless
`neuro.print.buffer` exists, so a program that never prints reserves no buffer, declares no
`isatty`, and keeps its exit paths untouched. Otherwise it inserts `call void @neuro.print.flush()`
before every recorded process-exit instruction and before every `ret` in `@main`: `main` is
emitted under its own name with no wrapper, so that is the C entry point itself.

The exit instructions are recorded as they are emitted, into `CodegenContext::process_exit_points`,
by `record_process_exit` (context.rs): `emit_abort_unreachable` (panic.rs) calls it right after
building its call, and it takes the block's last instruction
because inkwell's `CallSiteValue` does not convert to an `InstructionValue`. Draining in front of
the panic path is not only about not losing bytes: it is what keeps the stderr diagnostic behind
the stdout output that led up to it.

## Test Entry
`compile_tests` builds the same module as `compile` and, before the output drain is placed,
`define_test_entry` (`codegen/test_entry.rs`) replaces the C entry point. The program's own `main`,
when there is one, is renamed `neuro.program_main`; calls already emitted hold the function value,
not its name, so a test calling `main()` still reaches it. The new `main(argc, argv)` reads
`atoi(argv[1])` and switches on it to `tests[i]`, returning 0 once the test returns and 2 for an
index that names no test or no argument at all. Each test is found in the `functions` table by its
HIR name, not by symbol. Its returns are `@main`'s, so the drain above
covers whatever a test printed, and a test that panics aborts its own process only: the harness
runs the executable once per index. The argument is read through the C runtime's `argv`, which a
Windows fallback link with `/ENTRY:main` skips; only the `clang` link passes it.

## String Interpolation ABI
`codegen/expressions/interp.rs` renders each part to a `{ ptr, len }` fat pointer and concatenates
them into one fresh `malloc`'d buffer. Each part carries a `PieceOwner` saying whether the
rendering allocated its bytes or borrowed them, and the scratch buffers are released once the
concatenation has copied them out. `__neuro_pad` and `__neuro_exp` return their
input untouched when the text already has the requested shape, so a result that may alias its
source is released under a pointer comparison (`OwnedUnlessSameAs`) rather than outright. The
rendering helpers live in `format_helpers.rs` (integer and float conversion, hand-written binary
digits), `format_layout.rs` (sign-aware field padding, debug quoting, UTF-8 encoding of a `char`),
and `format_float.rs` (normalizing C's `e+00` exponent). Each is
emitted once per module with internal linkage rather than inlined at every hole. `snprintf` is the
one external declaration this adds.

Integer holes do **not** go through `snprintf`. `get_or_define_fmt_int(radix, upper)` emits one
`__neuro_fmt_int_<radix>` per radix actually used: a backwards digit loop over a 24-byte scratch
buffer (22 octal digits is the widest any radix produces, plus a sign), then one `malloc` and one
`memcpy` of exactly the bytes written. The radix is a definition-time constant, so instruction
selection turns the `udiv`/`urem` into a multiply-and-shift. The helper takes a magnitude and an
ASCII sign byte rather than a printf conversion: the checker rejects `+` on unsigned values and on
every radix conversion, so only signed decimal can carry a sign, and `render_integer` computes the
magnitude with a wrapping negation (`0 - i64::MIN` is `i64::MIN`'s own bit pattern, which read as
unsigned is the magnitude wanted).

Float holes try the float renderer first (see The float renderer). `__neuro_fmt_flt(value, fmt,
fast, plus)` carries the `printf` conversion and describes it again for the renderer: `fast` is the
`%.Nf` precision, `float_fast_shortest(width)` for the default `{x}` of the hole's type, or
`FLOAT_FAST_NONE` for `%e`, and `plus` the `+` flag. What
the renderer declines goes to the C library, once. `build_snprintf_alloc` renders into a
`SCRATCH_TEXT_BYTES` stack buffer, the renderer's as well, and uses `snprintf`'s return value as
the length, replacing the `(NULL, 0)` probe call that used to precede every render. The buffer is sized for the widest
conversion the format mini-language admits (`%.Nf` on a full-magnitude `f64`, with `N` capped by
`MAX_FORMAT_PRECISION`), and a render that does not fit falls back to allocating what `snprintf`
asked for and rendering again, so correctness does not rest on that size being right. It takes the
helper's own `FunctionValue`, because it runs inside a helper body the builder was moved into and
`current_function` still names the caller.

A `@derive(Debug)` struct hole renders through `render_struct_debug`, which frames the fields from
`struct_defs` as `Name { field: value, ... }` and renders each one under the same `FormatKind::
Debug`, which is what quotes a nested `string` or `char` and recurses into a nested struct. The
name comes from `struct_written_names` (`HirStruct::written_name`, set by `set_struct_written_names`
beside `set_struct_defs`), so a monomorphized instance prints `Wrapper`, not `Wrapper$g_i32`. A
field-less struct renders as its bare name. A field whose `Debug` is written by hand renders
through the `{Type}__fmt_debug$string` helper lowering emitted for it (`render_through_debug_impl`),
an owned piece; so does a newtype field with one, named through `field_newtypes`. The pieces reuse the same `PieceOwner` bookkeeping the enclosing literal uses, so
a nested rendering's scratch buffers are freed once copied out.

## Closure ABI
`codegen/closures.rs`. A closure value is a `{ fn_ptr, env_ptr }` fat pointer, and `map_type`
lowers `Type::Function` to that two-pointer struct. `declare_closure` / `codegen_closure` emit each
`HirItem::Closure` as a function `(env_ptr, params...) -> ret` whose prologue binds each capture to
its field of the environment struct, in place, so a `move` closure's writes to its own copy last
from one call to the next. `codegen_closure_value` allocates that struct with `malloc` (never the
arena: it may outlive a `pool`), stores each capture (the value, or `&name` for a `borrowed` one),
and pairs the closure function pointer with it; a closure with no captures pairs it with null.
`closure_env_layout` opens with a header (`ENV_HEADER_FIELDS`: an `i64` count, starting at 1, and
the address of the closure's release `<closure>.env.drop`, which `declare_closure` declares and
`codegen_closure` defines after the body) and appends, for each capture that owns something, an
`i1` ownership flag for the whole and one per owning position inside it (`held_owner_count`).
`capture_drop_entry` builds the capture's drop entry over those fields, the plan a binding of its
type gets (`plan_held_drops_flagged` takes the environment's fields as the positions' flags), and
the value site, the body and the release all use it. At the value site the capture's source is
disowned (`mark_moved_for_drop`) and each flag takes what the source owns of its part
(`capture_ownership` for the whole, `owns_position_now` per position: a function value always owns
the count its copy took, a `PoolAware` value stays the arena's). The release frees each owned
capture as its entry says, then the block. Inside the body the entry is in `captured_drop_entries`
(consulted by `live_drop_entry`, never emitted at the body's exits), so a body that moves the
capture out, a `once` call, clears every flag, and one that moves a part out (`val n = p.name`)
clears that part's alone, leaving the release the rest.

**Counting.** `drops/functions.rs`. Every function value is a typed owner
(`DropTarget::FunctionValue`, `holds_owner`), so the planner releases one in a binding, a
parameter, a field, an element or a payload: `__neuro_fn_release` takes a count back and calls the
release at zero; `__neuro_fn_retain` adds one; both skip a null environment and are built on first
use. Because the language copies a function value freely, a type that `shares_on_copy` (function
values, and holders of nothing else) is copied, not moved: `mark_moved_for_drop` hands it to
`retain_copied`, which takes a count of every function value in it when the source is a place it
can read again (`is_pure_place`), while a fresh value (a literal, a call's result) hands its count
over. A holder that owns anything else keeps the plain move, which the checker guarantees.
`release_fresh_function` gives back what a read-only consumer leaves behind: a closure literal or
call result called in place (`codegen_indirect_call`), and an outlined tensor operation's function
argument, for which `codegen_call` takes no count since MLIR's body gives none back. A `match` arm
binding a function payload takes a count unless the arm disowned the scrutinee
(`ArmOwnership::Arm { shares }`). A closure body registers every by-value parameter, as a free
function does: the caller moved each one in, and a function value it holds was counted. `codegen_call_dispatch` routes a call whose callee is a local variable to
`codegen_indirect_call`, which extracts both pointers and issues an indirect call with the
environment as the hidden first argument.

A by-value argument of a call through a function value moves into the callee, which owns it as
a free function's parameter, and the result carries its own owner bit, so no call needs the
callee's body in view.

The environment outlives the scope that built it, and its owned captures with it. A borrowed
capture's address does not, so the checker holds a closure that borrows to its borrowee's scope,
as it does a reference. A function value captured by copy takes a count like any other copy.

## Dynamic Dispatch ABI
`codegen/dispatch.rs`. `emit_vtables` walks every `impl Trait for Type` whose trait is
user-declared and emits a private constant global `[N x ptr]` per `(trait, type)`, in
`HirTrait.methods` slot order, filled with per-method **thunks**. A slot can be a supertrait's, so
it is filled from every method the type has, not the one impl. A type with no method for a slot
gets no table: the supertrait is derived, and its methods exist only once a coercion asks
hir-lowering to supply them, so nothing can read a table left out here. A trait with a
receiverless associated function gets none either: it is not object-safe, so no trait object of it
exists, and a thunk would pass a receiver the function does not take. A thunk is needed because a `&self` method
takes its struct by value while a trait object holds only a pointer, so the thunk loads the
receiver and forwards; a `&mut self` method is already pointer-passed and forwards directly.
A derived or builtin implementor has no method of the trait's name: hir-lowering emits the impl
the compiler supplies with each method named `<method>$dyn`, and `emit_vtable_for` takes that
method for the slot, so `S__hash` never exists to make `derived_key` read `S` as hand-written.
After the method slots each table stores one entry per trait in `HirTrait.supertraits` (the
supertrait closure, nearest first): that trait's table for the same type. `codegen_dyn_upcast`
lowers a `DynCoerce` from a `&dyn Sub` by keeping the data pointer and loading the supertrait's
table from its entry, one load at any depth. A lang-item supertrait (`Drop`, an operator trait)
has no table and no trait object, so its entry is never read.
Its vtable is keyed by the type as written (`i32`, a struct's name), which `codegen_dyn_coerce`
reads off the HIR type.

`codegen_dyn_coerce` builds the `{ data, vtable }` fat pointer for a `HirExprKind::DynCoerce`, and
`codegen_dyn_method_call` extracts both words, GEPs the method's fixed slot, and issues an indirect
call. Its arguments move and are released as a direct call's are, under the name `dyn_callee`
gives the `(trait, method)` pair: a parameter is read only there when it is in every implementor,
so a by-value argument otherwise moves into the callee. The pair comes from each trait listing the
slot, so a call on `&dyn Sub` of a supertrait's method is summarized under `Sub`. `CodegenContext` carries `trait_methods`
(vtable slot order, via `set_trait_methods`) and `vtables`.

Static dispatch needs nothing here: `impl Trait` is monomorphized away before the HIR arrives.

## Drop ABI (deterministic destruction)
`drops/` inserts a `{T}__drop(&mut self)` call at each lexical scope exit for an owned
binding of a `Drop` type, struct or enum. `drop_types: HashSet<String>` (filled by `compile` from `impl Drop for T`
blocks) gates everything: when it is empty the scope stack stays empty and zero IR is emitted, so
non-Drop programs are unaffected. `drop_scopes: Vec<Vec<DropEntry>>` is a stack of lexical scopes;
each `DropEntry` records the binding name, storage `alloca`, an `i1` drop flag, and a `DropTarget`
(`UserDrop(struct)` | `Collection` | `HeapString` | `TensorBuffer` | `PoolRegistered`).
`PoolRegistered` is the one target `emit_drops_through` skips: its release belongs to the pool
sweep below, and the entry exists only so the flag tracks moves like any other.

A holder owns what it holds, so `DropEntry` also carries `held: Vec<HeldDrop>`, one entry per
owning position reachable from the binding by a statically known field or element path.
`register_owned_binding` plans them at the binding site: `holds_owner` decides whether a type
owns anything transitively, `held_positions` enumerates a struct's fields, a tuple's elements or
an array's elements, and each position gets its own `i1` flag and a GEP taken once at the
declaration, which dominates every later drop site. `Aggregate` is the target of a holder that
releases nothing itself; `EnumPayload(enum)` is the target of an enum, whose live positions
depend on the tag, so it switches on the tag and destroys the active variant's owning payload
slots through `emit_value_destructor` rather than through a static path. An enum with its own
`Drop` takes the same target (`holds_owner` answers yes for it whatever its payloads), and
`emit_enum_payload_drop` calls `{E}__drop` before the switch, as a struct's destructor runs
before its fields'. `runs_user_drop` names both kinds.

Per-position flags are what make a partial move sound. `mark_moved_for_drop` resolves the place
an expression names (`moved_place`) into a binding plus a path, and clears that path's flag and
every flag beneath it, leaving the siblings armed; a bare binding, or a place through an index
the compiler cannot evaluate, clears everything. The index case clears nothing when the read moves
nothing out (`read_moves_nothing`): a `Copy` value, or a collection's `string` element, whose read
copies. Disarming the holder there left every owner in it unreleased. That is also what makes destructuring work, since
the parser desugars it to a temporary plus one projection per leaf. A store into a field or an
array element releases the displaced position and re-arms it (`displace_held_position`, at any
depth; `displace_array_element` at a run-time index, which compares the written address against
each tracked element). The position's own move clears its flag first, which is what lets a store
refill a moved-out place without a second release. Until BUG-075 only a field of a named binding did, so a nested field or an
element lost its old value without a destructor.

A place reached through a borrow (`reached_through_borrow`: a reference-typed object, a `*r`, a
`&mut self` receiver, or a field or element of one) has no flags in this frame, since it belongs
to whoever lent it. A store there does two things the owner's flags cannot. It destroys the
displaced value when its type proves what it owns (`drop_displaced_through_borrow`: a user
`Drop` type, a collection, a tensor, or a holder of one, released like an unbound temporary;
nothing inside a `pool`, and nothing holding a `PoolAware` value, which the caller's `pool` sweep
may also release). A `string` release tests its owner bit, and a tensor's `deleter` frees through
`__neuro_release`, which leaves arena memory to the mark restore. A reassignment re-arms the binding's flag and the whole plan
(`rearm_binding`), which is unconditional because a held position exists only where its own type
proves ownership.

A fresh value that owns something and that no binding ever owns is destroyed where it is last
read (`drop_unbound_temporary`, BUG-047): a call, struct, tuple or array literal or enum
construction whose statement value is discarded, one a field, tuple element or array element is
read from, and one only a derived `==` / `!=`, a map lookup key or a `{x:?}` hole reads. It is
stored to a slot, registered in a throwaway scope, and that scope's drops are emitted at once. A
bare tensor is left to its statement and receiver consumers, which release it through its handle.
A block or `unsafe` block is fresh too, since its tail is moved out to its reader, so a block
statement's unread value is released at the statement's end.
A field, tuple element, newtype `.0` or array element read off a fresh value is fresh itself (`is_fresh_value`),
so `make().inner.name` and `[a(), b()][i].name` destroy each level around the part the reader
takes. An element of a `Vec` or a slice is not: the collection only lends it. Nor is a field of a
fresh value whose type has its own `Drop`: that value is held whole (below), and its reader only
borrows the field. `reads_a_held_temporary` says the same for `collection_place_ptr`, so a
collection field read off one is not registered as an owner of its own.

A temporary something may still read through a borrow lives to the end of its statement:
a receiver built for a `&self` call and the operand of a `&` passed to a call. `hold_to_statement_end`
registers it in the current scope under a flag cleared in the entry block and armed where the value
is built, so a jump past that point finds nothing to destroy and any exit from the statement
releases it. `codegen_stmt` opens a mark on `statement_temporaries` and
`release_statement_temporaries` emits and unregisters what is left at the statement's end. A `while`
condition is a statement of its own on each pass.
When the field read owns something it is moved out instead (`drop_temporary_except`): the held
flags under that field are cleared first, so the reader keeps it and the rest is released. An
array element read at a run-time index clears the flags of the element at that index, found from
the element's address (`TakenPosition::Element`). A
value with its own `Drop` impl gives nothing up, since its destructor reads every field: the checker
lets an owning field read off one only be borrowed, so `codegen_field_access` stores the whole
temporary and holds it to the statement's end (`stash_unbound_temporary`), where the destructor and
then every field are released. A `Copy` field read off one releases it at once.
Inside a `pool` the arena owns the temporary, and a `PoolAware` one joins the release list
(`register_pool_temporary`, below).

Every lookup of a binding's drop entry goes through `live_drop_entry`, which matches the entry's
storage against the alloca the name resolves to now. A binding that owns nothing registers no
entry, so a lookup by name alone fell through a `&mut` shadowing an owner to the owner itself
(BUG-076): a field store through the borrow released the outer value, which its scope exit then
released again.

Every aggregate literal disowns the places written into it: a struct literal per field, and a
tuple or array literal per element (`codegen_tuple_literal`, `codegen_array_literal`). The tuple
and array halves were missing until BUG-052, so `(weights, counts)` left both bindings armed and
the value was released by its old binding and again by the holder. An enum construction disowns
a payload whose type `holds_owner`, the payloads its drop releases under the tag switch; that half
was missing until BUG-060, so `Some(xs)` released a `Vec` twice. A `string` payload is released
like any other, its owner bit deciding whether a buffer is freed.

Two conservative edges keep it sound rather than complete. A `match` whose arms bind disowns
everything the scrutinee place holds (`mark_held_moved_for_drop`: a bare binding, a field or
element path, or the whole binding behind a run-time index), because which payload left depends
on a runtime tag, so a part a binding arm left unbound leaks instead of being released twice. An
arm that binds nothing restores the plan, and destroys a temporary scrutinee, which no arm owns
otherwise (`??`'s fallback arm among them). And
`collection_place_ptr` still copies a collection read out of something that is NOT a place (a
call's result, say) into a temporary; that copy aliases the holder's buffer, so
`reads_a_held_place` keeps it from being registered as an owner in its own right.

`codegen_function` / `codegen_method` open the body scope and register by-value `Drop`,
collection, or tensor parameters for destruction at function exit; `codegen_var_decl` registers a local and
allocates its flag (initialised `true`). Branch, loop, and block bodies (`codegen_if`,
`codegen_while`/`loop`/`for_range`, `codegen_arm_into_alloca`, `codegen_block_expr`) push and pop
their own scope and emit that scope's drops in reverse declaration order at normal fall-through.
`return` runs every open scope (`emit_drops_through(0)`); `break`/`continue` run down to the loop
body scope recorded in `LoopTargets.drop_scope_depth`. A panic aborts without running drops (no
landing pads).

Each drop is flag-guarded (`if flag { drop(); flag = false }`), and `mark_moved_for_drop` clears a
binding's flag at every move site (bind / assign / return / break value / call arg / struct-field
store), so a moved value is dropped exactly once.

Reassignment is the second drop site. `codegen_assignment` evaluates the new value, calls
`drop_reassigned_value` to run the same flag-guarded release against the binding's storage, stores,
and then calls `rearm_drop_flag` for the incoming value. The order is load-bearing: a reassignment
may read the value it displaces (`s = s + "!"`), so releasing before the new value is built would
hand the producer freed memory. Two bindings are exempt. A pool-registered one keeps the arena's
LIFO sweep as its only release, because a per-assignment free would return a pointer the arena
still holds. A self-assignment (`p = p`) skips both the release and the move-marking, since the
storage keeps the value it already had.

An anonymous heap `string` belongs to no binding; it is released at its consumer instead (see
Heap-string ownership above), or moved into the position that stores it.

### Places: resolving the holder, addressing per form
`codegen_place_store` has one arm per `HirPlace` form rather than one address computation,
because the indexable types do not share one: a `Vec` slot sits behind a header, a slice slot
behind a fat pointer, a tensor element behind a DLPack handle, an array element behind a
bounds-guarded GEP. A struct field and a tuple element share their ownership tail,
`store_held_position`: displace and re-arm the position's flags in a frame-owned holder, or
release and re-own through a borrow, then store and mark the value moved. The position is a
segment of the drop path, a field name or the element's index.

What IS shared is resolving the HOLDER, and that is `held_place_ptr` (`codegen/structs.rs`): a
binding, a struct field at any depth, an array element, a tuple element, a newtype's `.0` (the
newtype's own storage), a dereference, or an
element of a `Vec` (any element type, since a slot is read in place) or an aggregate element of
a borrowed slice (`vec_element_place` / `slice_element_place`, bounds-checked like the element
read), returning `None` for anything that is a temporary rather than storage. `codegen_reference`
uses it for a borrow of a sub-place (`&p.name`, `&v[i]`). It loads through a
binding's slot when that slot holds an address, which covers a borrow of an aggregate and the
`self` of a `&mut self` method; a borrowed slice is excluded because its slot holds the fat
pointer by value, which is why the LLVM representation and not the semantic type alone decides.

**The trap this closed, and why it is worth remembering.** `array_place_ptr` and
`collection_place_ptr` both fall back to materializing a temporary for a receiver they cannot
resolve. That is the correct answer for a READ and a silently lost write: `grid[0][1] = 9`
compiled and changed nothing, and the same fallback under a method receiver was
`docs/BUGS.md` BUG-036 (`registry.open.push(1)` mutated a copy). Both now route through
`held_place_ptr` first, and `codegen_index_assignment` refuses the fallback outright with a
diagnostic naming why. A resolver shared between reads and writes has to be told which it is.
The checker now refuses a place rooted at a temporary itself, with a span, so the backend
refusal is a guard that no checked program reaches.

**Every element and field store evaluates its value before it takes an address.** The value may
grow the `Vec` the element lives in, or reassign the tensor whose buffer the element is in, and
an address taken first then points into memory the value just freed: `v[0] = { v.push(..); 42 }`
wrote into the old buffer and lost the write. This is the assignment rule "the new value is evaluated first",
applied to the address as much as to the displaced value.

## Pool Arena ABI
`arena.rs` carries the allocator behind `pool { }`: a chain of chunks in internal globals,
`__neuro_arena_chunks` / `__neuro_arena_sizes` (fixed tables of `ARENA_MAX_CHUNKS` bases and
sizes), `__neuro_arena_count` (chunks reserved), `__neuro_arena_chunk` (the one the bump pointer
is in) and `__neuro_arena_offset` (its first free byte). The first chunk, `ARENA_FIRST_CHUNK`, is
`malloc`ed on the first `pool` a run reaches. A request the current chunk cannot hold moves to
the next, reusing a reserved one from its start or reserving one at least twice the size and
big enough for the request; past the last chunk, or when `malloc` fails, it goes to the heap.
`codegen_pool_expr` calls `__neuro_arena_mark` to read the position (chunk index above
`MARK_OFFSET_BITS` of offset), emits the body, and calls `__neuro_arena_release` with that mark,
which is the whole bulk free; chunks past it stay reserved for reuse. Nesting needs nothing
more: an inner block's mark is a later position. A body that cannot fall through (a panic) gets no release, since the process is
leaving anyway.

**Which allocations the arena captures is decided at compile time, by `pool_depth`.** Every
allocation site asks `alloc_fn` / `aligned_alloc_fn` for its allocator, and those hand back the
arena's bump functions only while codegen is emitting the inside of a pool body, which means
`pool_depth` above zero and the builder inside the function that opened the region. The second
half matters to a helper built lazily in the middle of a body (a format helper, a collection
helper): every caller shares it, so its allocations are a callee's. An allocation a
CALLEE makes is emitted while that callee's own body is being generated, with `pool_depth` back
at zero, so it stays on the heap: the arena holds what the block writes, which is what makes the
rule sound without an ownership analysis. It costs the arena's speed on such a path, never its
safety.

**A store whose place outlives the block is emitted at depth zero too**, which is the
language's routing rule: the mark restore would leave that buffer dangling, so it comes from libc instead.
`HirStmt::Assign` goes through `store_outside_pool`, which consults `route_store_off_arena` and,
when it answers yes, swaps `pool_depth` to zero for the whole statement before restoring it. The
whole statement rather than just the right-hand side: an address computation that allocates is
reachable from the same place, and a `PoolAware` value stored this way must take its own `Drop`
rather than the block's sweep, which `pool_registered_type` decides from the same counter.

Which places outlive is read off `pool_locals`, one set of binding storage per open `pool` region,
pushed beside `pool_marks` in `codegen_pool_expr` and filled by `note_pool_local` at each
`codegen_var_decl`. A store is kept on the bump path only when `Self::place_root` (in `drops/moves.rs`,
over `moved_place`) names a binding whose current storage is in the INNERMOST frame. Storage, not
the name: an inner scope of the block may reuse the name of a binding the block inherited, and once
that scope ends the name means the inherited binding again. Everything else routes: a `*p = v`
write, whose referent belongs to whoever handed the reference over; a binding of an enclosing
pool, whose own arena outlives this block's release; and any binding the set happens to miss,
which costs the arena's speed on that store and never its safety. `semantic-analysis` rejects
the stores routing cannot save (a value that already holds arena memory when the statement
starts) so the two sides meet at the same line. The one value a block allocates before the
store and may still give away is a `val` named in the `HirExprKind::Pool::routed` it entered
(`pool_routed`): `codegen_var_decl` emits such an initializer at `pool_depth` zero unless the
binding is pool-registered, so a later `out = name` moves heap memory.

**Every release goes through a wrapper**, `__neuro_release` and `__neuro_aligned_release`
(`release_fn` / `aligned_release_fn`), which return without calling libc when the pointer lies
inside a reserved chunk (`__neuro_arena_owns`, a walk over the chunk table that ends at once
while none is reserved). Arena memory is reclaimed by the mark restore, and handing it to `free` would
corrupt the heap. The wrapper is unconditional rather than pool-dependent because a buffer
allocated inside a pool can be released anywhere, including in a function emitted earlier; only
the pointer says which allocator owns it. In a program with no `pool` nothing ever stores a
non-null base, so the optimizer folds the check away (not at `-O0`).

The two libc pairs stay distinct through the wrappers, since `free` cannot release an
over-aligned block on Windows. A growable buffer (a `Vec`'s, a `BTreeMap`'s slots, a
`StringBuilder`'s) grows through `growth_realloc_fn(in_arena)`, `(ptr, old_bytes, new_bytes)`:
`__neuro_arena_realloc` for a collection whose header is a binding of the innermost `pool` body
(`grows_in_arena`, the `.arena` reserve helpers; a `HashMap` table is allocated from `alloc_fn` on the same test), which extends the last allocation in place or
copies into a fresh block, and `__neuro_realloc` for every other, which copies an arena buffer out
to `malloc` and hands a heap one to libc `realloc`. A buffer moves with its value, so each takes
either kind. A map's table takes libc `malloc` directly:
it belongs to the map, which may outlive the block that grows it (BUG-045). The growth path frees
the old table through the wrapper.

### `PoolAware` registration and the LIFO sweep
This half lives in `codegen/arena/pools.rs`.
`pool_aware_types: HashSet<String>` (filled by `compile` from `impl PoolAware for T` blocks) gates
this half exactly as `drop_types` gates the Drop ABI: while it is empty no registry global, no
helper, and no sweep call is emitted, and a pool's exit stays the single store above.

Inside a pool body, `codegen_var_decl` gives a binding of a `PoolAware` struct or enum its storage and
drop flag inside its own registration cell (`pool_registration_slot`, which calls
`__neuro_pool_register(bulk_release, size)`) INSTEAD of a stack slot, and `bind_pool_registered`
registers it in place of `register_local_drop`, so the type's `Drop` does not also run: the sweep
replaces it. A cell per evaluation is what lets a loop register one value per iteration; a shared
slot and flag made the sweep see the last value through every cell and release it once. For a
constructed value it first emits the type's own `{T}__register_with_pool(self, handle)` (a `&self`
receiver, so by value). `PoolHandle` is a stack slot holding the innermost `pool_marks` entry,
which no program can read. An initializer that merely MOVES an already-registered binding gets a
cell of its own without re-running the constructor hook. When the allocator fails the binding
falls back to a stack slot and is not registered.

The list is a single `__neuro_pool_head` global of `{ next, instance, bulk_release, flag }` cells
bump-allocated from the arena itself, pushed at the head; a binding's cell carries its flag and
instance after those four fields, and `instance` and `flag` point at them. `codegen_pool_expr` reads the head on
entry and hands it to `__neuro_pool_sweep` as a stop marker, so a nested block releases its own
registrations and leaves the enclosing block's alone. The sweep walks the list forward, which IS
reverse registration order, unlinks each cell before calling its `bulk_release(&mut self)` thunk
indirectly, honours the cell's flag so a moved-out value is passed over, and runs before
`__neuro_arena_release` reclaims the memory the instances and the cells live in.

In a program whose external bodies run on a device, `codegen_pool_expr` also takes the current
device's arena mark on entry (`__neuro_device_mark`) and restores it after the host arena's
release.

A temporary registers too. `register_pool_temporary` gives a fresh `PoolAware` value (struct or
enum) that the block only reads a cell and announces it, at every site an unbound temporary is
released or held outside a pool: a discarded statement value, the pool's own tail, a field read,
a `&self` receiver, a `&` operand passed to a call (`stash_unbound_temporary` hands the borrow the
cell, so it reads the value the sweep releases). It keys on the innermost `PoolExit`'s function,
not on `pool_depth`, because a store routed off the arena (`total += Handle { id: 1 }.id`) emits
its right-hand side at depth zero, yet the temporary it reads is the block's. A temporary passed by
value is its receiver's, as a moved binding is, and is not registered.

A jump out of a pool runs the same release. `codegen_pool_expr` pushes a `PoolExit` (the body's
drop-scope index, both marks, the sweep's stop marker) onto `pool_exits`, and `return`, `break`
and `continue` leave through `emit_exit_through`, which emits each scope's drops innermost first
and, after the body scope of every pool the jump leaves, that pool's sweep and release. A `?`
lowers to a plain `return` of its residual, and `holds_no_address` releases the arena for one
built only from scalars (`None`, an `Err` over a number) as for a scalar; the checker refuses
every other `?` and `return` out of a pool. A value outside both still sweeps but keeps the
arena mark, so no checked program reaches that path. The sweep dispatches `bulk_release` per registered instance. Between calls the current
device is GPU 0; a call on another GPU restores that GPU's arena before it returns.

**Known limits**: the chunk is reserved once and never released, an allocation that does not fit
falls back to the heap (correct, not fast), and `Vec` / `StringBuilder` buffers and map tables stay off
the arena for the reasons above.

## Collections ABI
`Vec<T>`, `HashMap<K, V>`, `BTreeMap<K, V>`, and `StringBuilder` share one by-value header:
`{ ptr buffer, i64 len, i64 cap, i64 used }` (`TypeMapper::collection_header_type`), held in the
owner's alloca, with all elements in a single heap buffer. `len` counts live elements/entries,
`cap` the allocated slots, and `used` the *occupied* slots (live + tombstoned) that the hash map's
load factor is measured against; the other kinds leave `used` zero.

Buffer layouts, per kind:
- **`Vec<T>`**: a plain `[T]` run. Growth doubles `cap` (minimum 8) through one shared byte-sized
  `__neuro_vec_reserve(header, elem_size)` helper, so every `Vec<T>` in a module reuses it.
- **`HashMap<K, V>`**: `{ i8 state, K key, V value }` slots, power-of-two `cap`, so the bucket is
  `hash & (cap - 1)`. Linear probing; `state` is `0` EMPTY / `1` FULL / `2` TOMBSTONE. A lookup
  stops at the first EMPTY and skips tombstones; an insert takes the first non-FULL slot, so a
  tombstoned run is reused. Rehashing at a 3/4 load factor reclaims tombstones, which is what keeps
  a churned table's probe runs bounded.
- **`BTreeMap<K, V>`**: `{ K key, V value }` slots kept sorted by key: binary search to look up,
  `memmove` the tail to insert or erase. That gives the ordered iteration the type promises; a
  multi-way tree would change only the insert/erase constant, not this ABI.
- **View intrinsics.** The prelude's `keys()` / `values()` iterators walk a map through four
  methods `codegen_map_method` emits: `__slot_count` (the hashed `cap`, the ordered `len`),
  `__slot_live(i)` (a hashed slot's state is `FULL`), and `__key_at(i)` / `__value_at(i)`, a
  shared `slot_borrow` of the slot's half, as `get` lends one.
- **`StringBuilder`**: a byte run; `len` and `cap` are byte counts and `used` stays zero. It carries no
  type arguments, so one instantiation serves every program. `push_str` reserves through
  `__neuro_string_reserve(header, extra)`: capacity becomes `max(cap * 2, len + extra, 8)`, so one
  large append is a single `realloc` rather than a chain of doublings, then `memcpy`s the
  argument's bytes at `buffer + len`. `to_string` `malloc`s (at least one byte, so an empty result
  is never null) and copies out a `{ ptr, i64 }` `string`; a borrowed view into the buffer would
  dangle after the next `push_str`, which the borrow checker does not yet track.

Loop-shaped operations are emitted once per instantiation as private helpers named
`__neuro_{hmap,bmap}_{find,insert,drop_elems,drop_elems_rest}_<key>_<value>` (plus `__neuro_vec_reserve`,
`__neuro_string_reserve`, and `__neuro_hash_string`), created through `get_or_build_helper`, which
saves and restores the caller's insertion point and `current_function`. A lookup returns the slot
index, or `-1`. `codegen/collections/` is split `mod` / `vectors` / `keys` / `maps`, with `maps/`
further split into `lookup`, `insertion`, `iteration`, `probing`, `growth` and `release`.

Key equality, order, and hash are compiler-supplied for int-like, `bool` and `string` keys
(FNV-1a for strings, a SplitMix64 finalizer for integers and `bool`, `memcmp` for string order)
and routed to `{Struct}__{eq,lt,hash}` for struct keys, adapting each argument to whatever
parameter shape the impl declared. A struct with no such method derives the trait
(`derived_key`): its equality is `codegen_derived_struct_eq`, and its hash
(`emit_derived_struct_hash`) is FNV-1a over each field's own key hash, so two keys the derived
`==` calls equal hash alike. A newtype field in `hashable_impls` contributes its `{Newtype}__hash`. Semantic analysis has already required the traits and rejects raw
float keys. `.hash()` on a receiver with no `hash` method of its own (a builtin key type, or a
struct deriving `Hashable`) is `codegen_supplied_hash`, the same `emit_key_hash`, so a map and a
`T: Hashable` body agree on every hash. A shared-reference key or field compares and hashes as
its referent (`read_referent`), the forwarding impl a `&T` has.

`v[i]` is bounds-checked in **every** build, unlike `[T; N]`: a `Vec`'s length is not a
compile-time constant the optimizer can fold away, and so are `remove(i)` (a `memmove` of the
tail) and `swap_remove(i)` (the last element moved in). `pop`, `get`, `get_mut`, a map's `remove`
and `insert` build their `Option` with `codegen_enum_value`; the insert helper returns whether it
displaced and writes the displaced value through an out-pointer. `Vec::with_capacity(n)`
(`CollectionNew { capacity }`) allocates the buffer up front through `alloc_fn`, on the arena
inside a `pool` body like any other allocation written there.

**A consuming `for` over a `Vec`** whose elements own something takes the header into a
loop-owned copy (`take_vec_for_loop`), zeroes the owner's so its own drop frees nothing, and
registers the copy as `DropTarget::VecRemainder` in a scope around the loop. The header's `used`
field, otherwise idle for a `Vec`, counts the elements handed to bindings, so the release at the
loop's exit, a `break` or a `return` drops exactly the untaken slots and then the buffer. A
borrowed head binds each slot's address and registers nothing. A by-value head over elements
that own nothing binds their bits and leaves the buffer to its owner's scope-exit release; the
checker refuses any use of the owner after the loop.

**A `for` over a tensor** (`codegen_tensor_for_each`, `statements/tensor_loop.rs`) steps
`0..extent` of the leading axis and never owns the head. A rank-1 step reads one element
(`read_tensor_element`, which copies a device element to the host); a deeper one describes the
row as a view (**DLPack Representation**). A by-value head binds the element or a clone of the
view (`clone_tensor_handle`), owned by the body scope. A borrowed head binds the address of a
stack slot holding the element copy or the view's handle. For `&mut` the slot also takes a drop
entry in the body scope, so every way out of the step settles it:
`DropTarget::TensorElementWriteBack` stores the copy back into its position, and
`TensorRowWriteBack` does nothing unless the body replaced the handle in the slot (`*row = t`).
Then it panics on a differing `?` extent, copies `t`'s elements into the row (into a device row
from either side; a device `t` over a host row panics as any host read does) and releases `t`.

**A `for` over a map** (`codegen_map_for_each`, `maps/iteration.rs`) walks slots `0..cap` of a
`HashMap`, skipping any not `FULL`, or `0..len` of a `BTreeMap`, whose dense sorted prefix makes
the walk ascending. It binds what lowering typed: `(K, V)` loaded from the slot, `(&K, &V)` /
`(&K, &mut V)` built with `slot_borrow`, or for a `HirStmt::ForEach::view` one shared borrow. The
position of `.enumerate()` counts entries yielded, not slots. A consuming head over entries that
own something takes the table like a `Vec` (`take_map_for_loop`) under
`DropTarget::MapRemainder`; the header's `used` field, read by nothing once the loop owns the
table, holds the first slot not taken, and the `drop_elems_rest` helper releases the live slots
from there before freeing the buffer.

A collection binding is registered in the drop scope with `DropTarget::Collection`, so scope exit
`free`s field 0 under the same runtime drop flag that user `Drop` types use: a moved-out
collection is not freed twice. An unnamed collection *temporary* (`for e in build_map()`) is
registered the same way under a synthetic `__`-containing name that no source binding can collide
with; without that, a loop over a returned collection would leak it. A collection read out of a place
another binding holds (`b.items.len()`) is not such a temporary: the copy aliases the holder's
buffer, which the holder's own drop releases, so `reads_a_held_place` suppresses the registration. This is also what frees a `StringBuilder`'s
buffer, since it is registered as an ordinary collection. A slot's value is released by the
collection's per-instantiation drop helper (see the collection-slot bullet under Heap-string
ownership).

A tensor binding is registered the same way, with `DropTarget::TensorBuffer`: the binding's storage
holds the DLPack handle, so scope exit loads it and calls the handle's own `deleter` under the same
flag, which releases the element buffer and the structure together. The ownership comes from
the type alone: every tensor construction allocates, and there is no borrowed value of tensor
type to confuse it with.

New libc declarations these need: `free`, `realloc`, `memmove`, `memset`, `aligned_alloc`
(alongside the existing `malloc`, `memcpy`, `memcmp`, `write`, `abort`, `snprintf`), each declared
on first use in `context.rs`.

## FP8 Scalars
LLVM has no FP8 type, so `map_type` gives `f8e4m3` and `f8e5m2` an `i8` holding the byte
pattern, and `codegen/expressions/fp8.rs` does everything else as a conversion. `Fp8Format`
describes the two layouts; `fp8_to_f32` decodes exactly with integer operations, and
`fp8_from_f64` encodes from an `f64` (every source widens to it exactly) with one rounding to
nearest, ties to even: `f8e4m3` saturates at ±448, infinity included, and `f8e5m2` overflows to
infinity. `convert_fp8` routes an `as` either way through those two, a literal becomes a
constant byte through the Rust `encode` (`fp8_constant`, also for a negated literal in `unary.rs`),
and `==` / `!=` decode both operands and compare the `f32`s. The Rust `encode` / `decode` pair is
the reference the unit tests check against a search over every code; the MLIR backend's
`tensor_fp8.rs` computes the same functions for tensors.

## Soft-Float ABI
On x86-64 without F16C (`--target-cpu generic`, say), LLVM lowers `fpext` / `fptrunc` on `half` / `bfloat` (and f16/bf16
comparisons, which widen to f32 first) to runtime calls: `__extendhfsf2`, `__truncsfhf2`,
`__truncdfhf2`, `__truncsfbf2`, `__truncdfbf2`. Linux and macOS get these from libgcc/compiler-rt
(linked by the `cc` driver), but the Windows linkers (clang → lld-link → MSVC) link no such
runtime, so the symbols are undefined and linking fails. `src/softfloat/` provides our own
definitions and `compile` links them in behind a `module_uses_half_precision` gate. They are
`weak_odr`, so a platform runtime may still override, and integer-only, so they never recursively
re-emit these libcalls.

`builtins.ll` is generated from `reference.c` (`clang -O2 -emit-llvm`, then stripped of
target-specific datalayout/triple/attributes and marked `weak_odr`) and was exhaustively verified
against clang's native `_Float16` / `__bf16`. Regenerate via that command if LLVM's IR syntax
changes.
