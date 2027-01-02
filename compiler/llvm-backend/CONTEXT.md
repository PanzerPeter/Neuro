# llvm-backend

## Purpose
Emit native object code, or the textual LLVM module behind it, from the typed Neuro HIR.

## Entry Point
- Type: Library function
- Input: `program: &neuro_hir::HirProgram, optimization: OptimizationLevelSetting,
  sources: &shared_types::SourceMap, external: &[ExternalBodies], gpu: GpuVendor, cpu: &TargetCpu`
- Output: `Result<Vec<u8>, CodegenError>` from `compile`

The other entries take the same inputs:
- `compile_executable`: object code linked straight into an executable, every symbol but `main`
  internal
- `compile_to_ir`: the module as text
- `compile_tests`: also `tests: &[String]`; the object of a `neuroc test` executable

`external` holds function bodies computed elsewhere (see **External Bodies**). `gpu` picks the GPU
runtime and changes nothing in a program that never reaches a GPU. `sources` only renders
`file:line:col` in run-time panics.

## Shared Kernel
- neuro-hir: the typed HIR lowered from (`HirProgram` / `HirExpr` / `HirType`)
- ast-types: the `BinaryOp` / `UnaryOp` enums (reused unchanged by the HIR)
- shared-types: `Span`, `SourceMap`, `Literal`, and `FormatSpec` for interpolation

`syntax-parsing`, `hir-lowering` and `mlir-backend` appear only in `[dev-dependencies]`: tests lower
source to HIR and link the host bodies as `neuroc` does. `resolve_builtin_method`, `is_panic_builtin`
and `is_io_builtin` duplicate names `semantic-analysis` knows, to keep the slices apart.

## General rules
- **Types are read off the HIR** (`HirExpr::ty`), never re-derived. `type_env` exists only so a place
  store can recover a binding's nominal type.
- **Every stack slot goes through `entry_alloca`.** An `alloca` at the builder's position inside a loop
  grows the stack each iteration, and `mem2reg` promotes only entry-block slots.
- **Evaluate a stored value before taking the address.** The value may grow the `Vec` or replace the
  tensor the address points into.
- `Vec.__take_last` has no surface syntax. Only a derivative's reverse pass calls it, once per push, so it
  does not test for an empty `Vec`.
- **Name scoping rides on the drop scopes.** `variables`, `variable_types` and `type_env` are flat maps;
  `bind_name` / `restore_bindings` impose scope on them. `codegen_var_decl` binds the name only after
  the initializer is read and disowned, or `val x = x` would disown nothing. The LLVM verifier cannot
  see a mistake here.
- **Heap memory comes from `heap_alloc_fn` / `heap_aligned_alloc_fn`** (`allocation.rs`), which panic on a
  refused request. libc's own declarations are for the arena's chunks, which can fall back. Multiply a byte
  count out with `checked_size_mul` when the program chose a factor: a wrapped count is granted.
- A `BuilderError` is always an internal error (`CodegenError::LlvmError`), never the program's fault.
- `-O` picks both the `TargetMachine` level and the IR pass pipeline. The first runs no IR passes, so
  both are needed.
- Statements after a terminator are skipped (`codegen_stmt`), and an implicit return is emitted only
  when the tail's type is not `Void`.

## Module Emission Order
The order in `build_module` is load-bearing:
1. **Signatures** of every function, method and closure, since an instance may call or be called by
   items emitted before it.
2. **Vtables**, then **bodies**, then derivative homes and the test entry.
3. **Pruning** of unused library functions, then `store_program_arguments` and `finish_stdin_sync`,
   which ask what the pruned module still uses.
4. **The out-of-memory panic** (`define_out_of_memory`), first because the drain is placed inside it.
5. **The stdout drain** (`finalize_stdout_buffer`): only a finished module knows whether it prints and
   where it exits.
6. **External bodies**, linked against the declarations their wrappers made. Each host body's `malloc` is
   then pointed at the checked allocator, after its own optimization, which has to see `malloc`.
7. **Runtimes**, each only when used, then the soft-float builtins, before `verify`.

`__neuro_derivative_home_N` is filled late for the same reason: only a finished module knows whether
it can reach a GPU.

## Symbols
- A program function is emitted as `neuro.fn.<name>`. No Neuro or C name holds a `.`, so a program's
  own `free` or `exp` never replaces the C symbol. Calls go through the `functions` table, not symbols.
- `compile` and `compile_to_ir` also export each root function under its source name through a
  forwarding function (inkwell has no alias API). A clash is `CodegenError::ExportClash`.
- `compile_executable` makes everything but `main` internal before the pipeline. The soft-float builtins
  stay `weak_odr`, because instruction selection calls them after the pipeline has run.
- A method is `Type__method`. `codegen_method_call` recovers the receiver by splitting on `__`, so the
  type segment must never contain it. User names cannot, and instances use `$g`.

## Alias Classes
`codegen/alias.rs` tags loads and stores with `!tbaa` so loops hoist header reads and vectorize. An
untagged access costs speed; **a wrong tag costs correctness**. Tag only what is certain. A `Vec`
element is `Element` only when `MemoryClass::holds_numbers`: a nested `Vec`'s slot is itself a header.
The `__neuro_device_copy` call in the device arm of an element access is tagged too, since one untagged
call in a loop makes every header read in it stay there.

## Target CPU
`TargetCpu` builds every `TargetMachine`. `X86_CPUS` is generated from LLVM's tables and belongs to the
LLVM pin, so it is regenerated on an upgrade. A CPU past the baseline gets a start-up check
(`link_cpu_check`), built for plain x86-64, which panics instead of dying on an illegal instruction.

## External Bodies
**No tensor loops here.** Every operation over a tensor's elements arrives as a call to a function
`hir-lowering` outlined and `mlir-backend` computed. The HIR arms for them answer `computed_in_mlir`,
an internal error. What stays has no loop: building or re-describing a handle, one element, cloning,
device moves.

- `ExternalBodies` is IR **text** plus `(function, symbol)` pairs, so the two backends never share an
  `LLVMContext`. The wrapper (`codegen_external_body`) turns each tensor into an exploded row-major
  memref descriptor and allocates the results itself, sized from `HirFunction::result_extents`.
- **Integer checks** come back in a status word filled with ones. The wrapper masks the low bits and
  raises the panic its own arithmetic would (`codegen_body_guard`). `status_check_mask` must size those
  bits as `mlir-backend` does.
- A host body is run through `default<O2>` whatever `-O` says: it is library-grade code, and nothing in
  it licenses reassociation.
- **A call to a host-only body is expanded where it is made** (`expanded_calls`), so its result is the
  caller's allocation and a `pool` keeps its arena.
- A `FollowsOperands` function with both bodies branches per call on whether any operand is on a device
  (`codegen_residency_call`). With only a host body, device operands are fetched, written ones copied
  back, and results moved to the operands' GPU.
- **Device bodies** (`device_memory.rs`) get device buffers only. The wrapper switches to the operands'
  device, stages host operands, and either leaves a resident result on the device or copies it back.
  Two different GPUs abort. There is no wait between copies and kernels: a device has one in-order
  stream.
- `@gpu(fallback: true)` emits `f.gpu` and `f.host`, and `__neuro_gpu_usable()` picks. A failed probe
  panics unless `__neuro_gpu_fallback` is 1, which it is only when the program has no bare `@gpu`.

## Linked runtimes
All are `.ll` files under `codegen/` generated from the C beside them by
`tools/regen_gpu_runtime.sh`, linked only when used and then internalized. Edit the C, never the `.ll`.

| Runtime | Worth knowing |
|---|---|
| `gpu_runtime` / `_hip` | one source; `-DNEURO_HIP` holds the vendor calls. Opens the driver with `dlopen` on first use, so a missing GPU is a diagnostic. Assumes one thread. Device 0 is current except inside a staged call or a transfer, and each switches back |
| `os_runtime` | includes no header, so one file serves every host; `link_os_runtime` fills per-system hooks |
| `text_parse` | exact big-integer parse, one rounding per format |
| `text_format` | `%.Nf` exactly, and the shortest round-trip `{x}`; answers -1 for what `snprintf` must render |
| `host_math` | `exp`, `log`, `tanh`, `sin`, `cos`, `erf`, `pow`, branch-free and bit-identical on every host. MLIR's math calls are routed to it (`route_library_calls`) |

- `prune_unused_library_functions` deletes unreached `std::` functions to a fixpoint before anything asks
  which runtimes are needed.
- A program that reads its arguments has its `main` renamed `neuro.program_main` behind a new
  `main(argc, argv)`.
- **`llvm.fma` without FMA hardware** becomes a library call per lane and stops vectorization.
  `expand_fused_multiply_add` replaces the `f32` forms with a bit-exact `f64` body.
- **Soft float** (`src/softfloat/`): the half and `bfloat` conversions the Windows linkers do not
  provide. Integer-only, so they never call themselves.
- The Philox generator (`tensor_rng.rs`) reads `Rng`'s fields by position. `.uniform()` and an `f64` fill
  at one position give the same bits.

## String ABI
`string` is `{ ptr, i64 }`. **Bit 63 of the length is the owner bit**: set when the value owns its
buffer, clear for a literal or a view. Every reader of the length goes through `string_len`, which masks
it. There is no NUL contract: interior NULs are content. Constants go through `text_global`, because
`build_global_string_ptr` stops at the first NUL.

- **An immutable `&string` is the fat pointer itself**, by value, so a computed slice needs no home.
  `&mut string` and `&&string` are addresses. `map_type` therefore matches one reference level, never
  `referent()`.
- **Ownership is read at run time.** `string` is an ordinary typed owner: every position holding one is
  planned, moved and released by the drop machinery, and the release tests the bit. No site has to prove
  what it stores. Copying a fat pointer without a move is a double free.
- A consumer that copies the bytes out and keeps none releases a fresh operand
  (`release_string_temporary`). A view of a fresh string holds it to the end of the statement
  (`hold_to_statement_end`).
- A collection slot stores what it is given, moved in. A store below a slot (`rows[i].name = s`) destroys
  what it displaces through `store_into_slot_position`.
- `==` handles strings and derived structs **before** numeric coercion, which would panic on an
  aggregate.

## Structs, enums, tuples, newtypes
- Structs and tuples are anonymous LLVM structs in declaration order, passed by value with no `sret`.
- A functional update seeds from the base and disowns only the positions it did not overwrite.
- An enum is `{ i32 tag, [slots x [words x i64]] }`. Payload fields go through a zeroed cell
  (`enum_payload_cell`), which makes a slot type-agnostic. `natural_layout` must agree with LLVM's, which
  a unit test checks. Variant tags are looked up by name, never assumed from the prelude's order.
- A newtype is erased by `Type::from_hir`. Its methods are dispatched by the name on the **HIR** type
  first, or it would read as its inner type. As a place, `x.0` is `x`, and the place walks add no segment.
- Derived equality and debug rendering expand here (`struct_eq.rs`, `interp.rs`). A field with a
  hand-written impl uses it, but only when the type is in `partial_eq_impls`: an inherent method named
  `eq` is not the comparison. `field_newtypes` keeps the declared newtype for this.
- Slices are `{ ptr, i64 }` by value, `&mut [T]` included. Taking a slice is bounds-checked in every
  build, because the view outlives the check.

## Method ABI
- `&mut self`, and `&self` on a struct, enum or newtype, take the receiver **by pointer**. `self` takes it
  by value and the callee owns it (`consuming_self_methods`).
- `value_self` names methods whose receiver is by value: a newtype over a tensor makes that value a
  pointer, so the LLVM type cannot tell.
- `held_place_ptr` finds a receiver's storage. A holder that is itself a borrow is loaded once first
  (`through_held_borrow`), and a borrow an expression computes (`view(&d).items`) is the address itself
  (`holder_place_ptr`). Such a part is never fresh (`is_fresh_value`): the borrowee still owns it.
- A builtin method's result type comes from the HIR callee, since only the frontend can name an
  `Option<T>` instance.

## Reads, writes and places
`held_place_ptr` resolves the **holder** of a place and returns `None` for a temporary.
`holder_place_ptr` is the one to call for the base of a part: it also answers for a borrow an expression
computes or a temporary holds. A newtype over a reference is its own slot, so only its `.0` is followed.
`codegen_place_store` then has one arm per `HirPlace` form, because the indexable types address
differently.

**The trap:** `array_place_ptr` and `collection_place_ptr` fall back to a temporary copy for a receiver
they cannot resolve. That is right for a read and a silently lost write. A write must go through
`held_place_ptr` and refuse the fallback.

## Tensors and DLPack
A tensor value is a pointer to a `DLManagedTensorVersioned`, so an FFI boundary needs no wrap step. A
`&Tensor` is the address of a cell holding the handle.

- The structure and Neuro's control block (byte length, shape block) share one
  allocation; the elements are a second, 64-byte-aligned one. The aligned allocator differs per platform
  (`ALIGNED_ALLOC_FN` / `ALIGNED_FREE_FN`), and on Windows crossing the two corrupts the heap.
- The control block is reached at its fixed offset, **never through `manager_ctx`**: a foreign handle
  carries its producer's context there.
- Release always goes through the handle's own `deleter`: data, then the shape block, then the
  structure.
- **Read extents from the handle** (`handle_axes`, `handle_extent`), never from the type. A dynamic tensor
  owns a shape block, and a static handle widened to a dynamic type keeps its constant arrays. Strides
  count elements, not bytes.
- `eval_extent` is the one evaluator for a `HirExtent`. `element_run` traps on size overflow. A copy takes
  its length from the control block.
- **A host read of an existing tensor goes through `load_host_data`**, which aborts on a device tensor.
  Operations with a device form branch with `split_on_home`.
- `.reshape`, `.flatten`, `.detach()` and `.to()` return the receiver's own handle, so they must
  `mark_moved_for_drop` it or it is freed twice.
- `builds_its_own_buffer` is a whitelist of shapes that provably allocate: an `if` or a block may yield a
  buffer a binding still owns.
- Fills and squares are loops, so the binary does not grow with the shape.
- A row view (`build_tensor_view`) lives in caller storage, and its deleter frees nothing.

## Arithmetic
- **Overflow** (`+ - *`, unary `-`, `.abs()`) panics at `-O0` and wraps above. A shift amount outside the
  width panics at `-O0` and is masked above, so LLVM never sees poison.
- **A zero divisor panics in every build.** `MIN / -1` follows the overflow rule; above `-O0` a `select`
  replaces the divisor by 1.
- A negated integer **literal** is materialized directly: `0 - MIN` would overflow.
- `const` folding (`fold_const`) computes in `i128` and rejects an overflow (`ConstOverflow`), since a
  constant never reaches the tier that would choose. Module constants fold in rounds, so order is free.
- Float to integer saturates; `.to_checked` compares against powers of two, exact in every format. Half
  precision computes in `f32`. FP8 is an `i8` that is only converted, by the same functions as
  `mlir-backend`'s `tensor_fp8.rs`.
- `codegen_literal` emits at the literal's resolved type; nothing later coerces an argument.

## Control flow
- **`match`** evaluates the scrutinee once. A failing test branches at once instead of folding into an
  `i1`: a payload of the wrong variant is undefined, and `and false, poison` is poison.
- **A binding typed `&T` over a part of type `T`** holds the part's address and owns nothing. Only a
  derivative emits one, to read a payload it may not take.
- **Payload ownership crosses at the arm.** The match disowns the scrutinee as soon as any arm binds. An
  arm that binds nothing restores the flags. One that binds releases what its pattern left
  (`release_arm_remainder`), after its guard, so a failed guard leaves the value whole. While a guard
  runs the matched value owns everything again (`codegen_guard`), so an exit inside it releases the
  value once; the flags are cleared again on the way to the next arm. A `match`
  through a `&` borrow lends (`ArmOwnership::Lent`): its bindings own nothing. Only generated code binds
  an owning payload that way, since the checker refuses it.
- **`val`-else** shares those helpers; its bindings stay registered in the enclosing scope.
- **A value that never arrives** (`panic("x")` as an operand) leaves its reader emitting into a block of its
  own, opened by an `unreachable` that `close_dead_blocks` removes or keeps. A consumer may still ask
  `current_block_terminated`, but need not.
- **Every store evaluates the value, then addresses the place**, since the value may move what the place is in.
- **`&&` / `||`** capture each phi predecessor after its side is emitted, since a side may append blocks.
- **Range loops** keep an ascending counter and mirror it onto the binding for `.rev()`, because counting
  down would wrap below an unsigned zero. An inclusive or stepped range tests the distance left
  **before** adding, or it would wrap and never exit. A stride that is not positive aborts in every build.
- A loop's position slot is never its induction variable, even where the values agree.
- **A consuming `for`** over a `Vec` or a map moves the header into a loop-owned copy. The header's `used`
  field counts what was taken, so an early exit releases exactly the rest. A by-value array loop moves
  each element's flags instead.
- A `&mut` tensor head binds a slot that is written back on every way out of the step.

## Panics and stdout
- A panic writes to stderr and aborts, with no unwinding, so no drops run.
- `outlining.rs` puts each failure path in a cold thunk, deduplicated by text. `noinline` is required, or
  the inliner folds it back in.
- `@track_caller` functions receive the rendered location as a hidden last argument
  (`codegen_call_dispatch`). A closure inside one does not see it.
- Stdout is buffered in `.bss`. No exit hook runs on `abort`, and a Windows fallback link has none either,
  so the drain is inserted before every recorded exit (`process_exit_points`) and every `ret` in `main`.
  **A new way to stop the process must be recorded.** The drain precedes the panic's diagnostic, which
  keeps output in order.
- A test entry switches on `argv[1]`; its returns are `main`'s, so the drain covers them.

## String interpolation
Each hole renders to a fat pointer with a `PieceOwner`. A helper that may return its input untouched is
released under a pointer comparison (`OwnedUnlessSameAs`). Helpers are emitted once per module. Integers
never go through `snprintf`; floats try the renderer first.

## Closures and dynamic dispatch
- A closure is `{ fn_ptr, env_ptr }`, and a null environment has no captures. The environment is always
  on the heap, never in the arena, since it may outlive a `pool`. It holds a reference count, its release
  function and an ownership flag per owning position, so a body that moves a capture out leaves the
  release the rest.
- **Function values are copied, not moved.** `mark_moved_for_drop` takes a count for a type that
  `shares_on_copy`. A read-only consumer gives back a fresh one (`release_fresh_function`). A call to an
  outlined operation takes no count, since MLIR's body returns none.
- A vtable holds thunks, because `&self` conventions differ per receiver. After the slots come the
  supertraits' tables, so an upcast is one load. A type with no method for a slot gets no table. Supplied
  impls are named `<method>$dyn`, so `S__hash` never exists to look hand-written.

## Drop ABI (`drops/`)
Each owned binding has a `DropEntry` in its lexical scope with a run-time flag, plus one flag per owning
position reachable by a static path (`held`).

- **Moves clear flags.** `mark_moved_for_drop` clears the place's flag and those beneath it, which is what
  makes partial moves sound. Every move site must call it, aggregate literals and enum constructions
  included.
- **Stores release and re-arm.** The new value is built **before** the old is released, since it may read
  it (`s = s + "!"`). A self-assignment does neither.
- **Look an entry up with `live_drop_entry`**, which matches storage. By name alone, a borrow shadowing an
  owner resolves to the owner.
- **Through a borrow there are no flags** (`reached_through_borrow`): a store there destroys the displaced
  value when its type proves what it owns.
- **An enum** drops its payload by switching on the tag, after its own `Drop`.
- **Fresh temporaries** are destroyed where last read (`drop_unbound_temporary`), and each read-only
  consumer must opt in. One read through a borrow lives to the end of its statement, under a flag armed
  where it is built, so a jump past that point is safe. A part read out of one is moved out first, unless
  the type has its own `Drop`: then the value is held whole and only borrowed from.
- **What a block, a branch or a loop yields is fresh** (`is_fresh_value`): the place it came from was moved
  out on that path.
- **Values in flight** (`drops/in_flight.rs`). An operand already evaluated has no owner until the operation
  takes them all. Each site that evaluates several lists them (`hold_in_flight`) and settles the list when
  it takes them, so an exit in a later operand releases them. A `pool` lists nothing.
- A collection read out of a place aliases the holder's buffer, so `reads_a_held_place` keeps it from being
  registered as an owner.
- `return`, `break` and `continue` run every scope they leave, innermost first.

## Pool Arena ABI (`arena.rs`, `arena/pools.rs`)
- **`pool_depth` decides at compile time**, and only inside the function that opened the pool. A callee's
  allocation, and a lazily built helper's, stays on the heap. That makes the rule sound without an
  ownership analysis.
- **A store to a place that outlives the block is emitted at depth zero** (`store_outside_pool`), the whole
  statement included. "Outlives" is read from `pool_locals` by **storage**, not name. A miss costs speed,
  never safety. `routed` names a `val` that a later store moves out, so it is built off the arena.
- **Every release goes through `release_fn` / `aligned_release_fn`**, which ignore arena pointers. A pool
  buffer can be released anywhere, so only the pointer can say who owns it.
- Growable buffers extend in the arena only when the header is a binding of the innermost pool body
  (`grows_in_arena`). Chunks are reserved once and never returned.
- **`PoolAware` values** live in a registration cell of their own, one per evaluation, so a loop registers
  each value. The sweep replaces their `Drop`. It runs in reverse order, honours the moved flag, and runs
  before the arena is released. Temporaries register too.
- A jump out of a pool goes through `emit_exit_through`, which sweeps and releases every pool it leaves.
  With device bodies the device arena is marked and restored as well.

## Collections ABI
All kinds share the header `{ ptr buffer, i64 len, i64 cap, i64 used }`. `used` counts live plus
tombstoned slots for a `HashMap` and is idle otherwise, apart from the consuming loops above.
- `HashMap` is open addressing with tombstones, rehashed at 3/4 load. `BTreeMap` is a sorted run.
- Loop-shaped operations are helpers emitted once per instantiation (`get_or_build_helper`).
- Hash and equality must agree: a derived hash folds each field's own key hash, and `.hash()` uses the
  same `emit_key_hash` a map does.
- `v[i]` is bounds-checked in every build.
- A `StringBuilder`'s `to_string` copies, since a view would dangle at the next `push_str`.
