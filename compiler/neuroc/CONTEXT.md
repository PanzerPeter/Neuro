# neuroc

## Purpose
Orchestrate the full Neuro compiler pipeline and expose it as a CLI tool.

## Entry Point
- Type: CLI
- Input: `neuroc check <file.nr>` |
  `neuroc compile <file.nr> [-O<0-3>] [-o <output>] [--emit exe|obj|llvm-ir] [--gpu-arch <chip>]
  [--target-cpu <cpu>]` |
  `neuroc run <file.nr> [-O<0-3>] [--gpu-arch <chip>] [--target-cpu <cpu>] [-- <program args>...]` |
  `neuroc test <file.nr> [-O<0-3>] [--gpu-arch <chip>] [--target-cpu <cpu>]`
- Output: an executable binary on success, an unlinked object file under `--emit obj`, or a
  textual LLVM module under `--emit llvm-ir`; under `test`, a verdict per `@test` function on
  stdout and exit status 0 only when every test passed;
  diagnostics and non-fatal lint warnings to stderr

## Shared Kernel
- ast-types: the parsed item list handed between the resolution, binding, and checking steps
- neuro-hir: the lowered program handed to the backend
- shared-types: `Span`, which the driver resolves to a line and column when it renders a diagnostic

## Notes
neuroc is the only crate permitted to depend on every feature slice. It holds **no business
logic of its own**: every decision is delegated to the owning slice. What it owns is the order.

### Pipeline order, and why it is that order
Both `check_file` and `compile_file` run the same front half, so neither can skip a step:

1. `load_program`: module resolution plus the prelude. It hands `syntax_parsing::parse_at` to
   `module_resolution::resolve_program` and gets back the merged item list of every module the
   root reaches through a qualified path. The closure it hands over adds each file to the
   program's `SourceMap` and parses it at the base the map returns, so every span names its own
   file (see **Source map** below). It renders a parse error with `render_parse_error`, so a
   syntax error prints with its line and column like a type error. The parser is **passed in rather than depended on**
   because `module-resolution` may not import a feature slice; neuroc is the single place the
   two meet. On the merged list it then runs `syntax_parsing::kind_passed_sizes`, so an `impl`
   header or a signature naming a sized type from another module learns which of its names
   are extents or shapes; each file could only settle the names passed to its own types.
2. `argument_binding::bind_arguments`: after the merge and the prelude, before type checking.
   A call names a callee that may be declared in any file, so the table cannot be built until
   every module is merged; and the arguments must already sit in declaration order when the
   type checker pairs them with parameter types. Method calls keep their labels: the type
   checker binds them once the receiver's type is known.
3. `semantic_analysis::type_check_program`, handed each inline block's enclosing module from
   `ResolvedModule.parent`.
4. `hir_lowering::lower_program`: the typed HIR. `check` reports the lowered item count;
   `compile` hands the HIR to `llvm_backend::compile_executable`, which lowers native object
   code from it (the backend does not consume the AST), or to `llvm_backend::compile` under
   `--emit obj`, whose object keeps every function callable.
5. `compile` first hands the HIR to `mlir_backend::lower_for_link`
   (`tensor_bodies`) and passes the bodies it returns to the LLVM backend as `ExternalBodies`,
   which links them in place of its own. The two slices' types are mapped here, field for field,
   since neither may name the other's, a body's integer checks (`Guard` to `BodyGuard`)
   included. Every tensor operation is outlined (`HostOperation` or `FollowsOperands`) and the
   LLVM backend has no loop of its own to fall back on, so an outlined function MLIR returns no
   host body for is an internal error rendered at the operation. Both lowerings get the tier from `-O`: `Overflow::Checked` at `-O0`, where the LLVM
   backend panics on integer overflow too, and `Wrapping` above it; `check` lowers with
   `Checked`, since which bodies qualify does not depend on the tier. A failure there stops the compile: it is a compiler bug,
   and handing the body back to the LLVM backend would hide it. A program with a `@gpu` function,
   or with a tensor operation lowering outlined to follow its operands (`FollowsOperands`), also
   goes through `mlir_backend::lower_for_gpu` for the `--gpu-arch` chip, and those bodies
   are a second `ExternalBodies` with `BodyMemory::Device`. `check` lowers for the default on
   Linux: which bodies qualify does not depend on the vendor. A `FollowsOperands` function
   with a function-typed parameter that got no device body (a traversal through a local
   closure) is a warning at the function: on a device tensor it runs on the host after a copy.
   A `@gpu` body that cannot become a kernel is rendered at its function
   (`GpuBodiesNotLowered`) and stops the compile, `fallback: true` or not. A `@kernel` function
   goes through the same call; a body construct it cannot lower is rendered at the construct
   (`KernelBodiesNotLowered`, one `KernelRefusal` per function). Off Linux `tensor_bodies`
   answers the host bodies only, and every bare `@gpu` or `@kernel` function is an error at
   its declaration: it has no host body. A `@gpu(fallback: true)` function is a warning instead
   (`without_gpu_bodies`) and builds with its host body only. The GPU runtime needs `dlopen`,
   which Windows lacks, and neither vendor ships a macOS driver; `check` there stays a type
   check.

`run_file` adds nothing to that order. It calls `compile_file` with an output path inside a
temporary directory, executes the result with whatever followed `--` as its arguments, and exits
with the child's own status, so a Neuro
program's exit code is what the shell sees and a `run` leaves no artifact in the source tree.
`compile_file` therefore returns the path it linked rather than printing the success banner
itself: the banner belongs to `compile`, and printing it under `run` would inject a compiler
line into the program's own stdout.

`compile_file` refuses an `-o` path that resolves to one of the program's own source files
(`LoadedProgram.files`, every module's file) before anything is written, whatever `--emit`
says: the link or the object write would otherwise replace the program with its own output.
A path that does not exist yet names no source and is not compared.

`compile_file` then checks the lowered HIR for a function named `main` **before** writing an
object file. Without that check the pipeline ran to completion and handed a `main`-less object
to the system linker, so the user saw `undefined reference to 'main'` naming the C runtime's
startup object rather than their own program. `check` is unaffected: type-checking a module
with no `main` is legitimate.

### `neuroc test`
`test_file` runs the same front half and backend as `compile`, with `compile_file`'s
`Entry::Tests`: no `main` is required, `test_functions` lists the `@test` functions in item order
(the standard library's are skipped, by their `std::` names and `PRELUDE_MODULE`; `--std` is
`Entry::LibraryTests`, which lists only those, under an empty root file), and
`llvm_backend::compile_tests` builds an executable whose entry runs the test its first argument
indexes. The executable is linked into a temporary directory and run once per test, one at a
time, so a panic, which aborts, fails only its own test. A test passes when its process exits 0.
Output of a passing test is dropped; a failing test's stdout and stderr are printed under its
name after the verdicts, with the signal that ended it, then a summary line. Discovery reads the
AST because the HIR carries no attributes; the checker has already held each test to its shape.
The names printed are the canonical ones, so a test in `shapes.nr` reads `shapes::square`.
`compile`, `run` and `check` treat a `@test` function as an ordinary function.

### `--gpu-arch`
`--gpu-arch` names a chip, and the vendor is read off its prefix, as clang's `--offload-arch`
does: `sm_NN` is NVIDIA (`GpuTarget::Nvidia`, `GpuVendor::Nvidia`), `gfxNNN` is AMD
(`GpuTarget::Amd`, `GpuVendor::Amd`), anything else is a CLI error. The rest of the name is
checked by `mlir-backend`, which splices it into a pass pipeline. Unset, it is `sm_60`
(`DEFAULT_GPU_CHIP`): NVIDIA kernels ship as PTX the driver JITs for any newer GPU, so the floor
is what matters. AMD gets no default, because a code object runs on exactly its chip. The
vendor also reaches the LLVM backend, since a `.to(Device::GPU(0))` links the GPU runtime.

### `--target-cpu`
`--target-cpu` is parsed by `llvm_backend::TargetCpu::parse` (a clap value parser), so an unknown
name is a CLI error with status 2. `BuildArgs::target()` bundles it with the GPU into `Target`,
which `compile_file`, `run_file` and `test_file` take. The CPU reaches `mlir_backend::lower_for_link`
as `vector_bytes()` and every `llvm_backend` entry point as itself. Unset, it is
`TargetCpu::default()`: `x86-64-v3` on x86-64, `generic` elsewhere. `check` builds nothing, so it
takes no target.

### `--emit`
`--emit obj` stops the pipeline one step earlier and writes the object file to the output path
instead of handing it to the linker. It also lifts the `main` requirement above: an object may
be a library, and a library has no entry point. That is the whole of the difference: the same
front half, the same backend call, the same object bytes the executable path would have linked.

It exists because a foreign consumer cannot call into an executable. A tensor value IS a
`DLManagedTensorVersioned*`, and the only way to check that claim against a real DLPack
consumer is to link the tensor-returning functions into a shared library and let NumPy import
the handle; `tools/dlpack_differential.py` does exactly that, driven from
`tests/numpy_differential.rs`. `neuroc` deliberately does NOT learn to link the shared library
itself: `-shared` is trivial on Unix and needs an export list on Windows, and choosing that
export convention is a decision no caller has yet asked for.

The second consumer of `--emit obj` is `tools/grad_differential.py`, driven from
`tests/grad_differential.rs`. It differentiates a compiled scalar function numerically by
calling it at perturbed points, which needs the function callable from outside rather than a
tensor handle read in place. This is the oracle every automatic-differentiation item is
measured against: a generated derivative is believed only once central differences of the
compiled primal agree with it.

`--emit llvm-ir` stops one step earlier again, at `llvm_backend::compile_to_ir`: the module is
built, verified and optimized exactly as for an object, then printed instead of handed to
instruction selection. It lifts the `main` requirement for the same reason `obj` does. The
output carries the host data layout and triple, because IR without them is re-read against
whatever the consumer assumes, and `-O` still selects the pass pipeline, so `-O0` is the
unoptimized module a rewriting consumer wants and `-O2` is what the object path would have
handed to the backend.

`--emit` names the artifact, not the pipeline that produced it: an object file or an `llvm-ir`
module carries the linked MLIR bodies exactly as an executable does.

### The standard library
`std_library::load(sources)` parses every module in `MODULES`, each Neuro source under `std/`
embedded with `include_str!` so a compiler binary needs no library tree beside it. Each is added
to the source map as `<std>/<name>.nr` and parsed at its base, so a panic in a library body names
that module. Today the table holds `prelude`; `testing`, whose `is_close` and `assert_close`
compare floats within a tolerance for `@test` functions, and `all_close` and `assert_all_close`
tensors element by element; `fs`, `io`, `env` and `time`, written
against the runtime intrinsics only a library body may call (see `semantic-analysis`); and
`safetensors`, which parses and checks a header in Neuro over `std::fs::read_bytes` and whose
`file.tensor` and `out.add` the checker and lowering supply. The backend deletes the library
functions a program never calls, so these cost a program nothing unless it uses them. The
tensor operations outlined from a library body are the exception: they are built into every
program before the backend sees the call graph, so a library `@test` stays scalar and the tensor
forms are tested from the suite. The result is a
`module_resolution::StandardLibrary`, handed to `resolve_program`, which loads the modules as
`std::<name>` and returns them in the item list ahead of the program's own. The driver prepends
nothing and drops nothing: a program's own `Option` lives beside the library's (module resolution
renames a root one to `main::Option`).

It carries two lists besides the modules. `variants` is every variant of the prelude's enums except
those in `QUALIFIED_ENUMS` (`ParseError` and `IoErrorKind`, whose `Empty`, `Invalid` and
`NotFound` are too plain to take from every module, and `Device`), so each module may write `Some` / `Ok` bare. Reading it **off the
parsed prelude** keeps `std/prelude.nr` the single place the prelude's contents are stated.
`language_items` is the prelude's traits a `@no_prelude` file keeps (`LANGUAGE_ITEMS`), and a unit
test checks each is still a prelude trait.

The declarations are ordinary items, stamped `PRELUDE_MODULE` (`ModuleId::MAX`) by module
resolution so the checker and argument binding recognise a prelude body. `PoolAware` and
`PoolHandle` are the one pair a compiler pass looks up by name: `semantic-analysis` asks whether a
type has an `impl PoolAware` before letting a `pool` block own a value with a destructor. It reads
the answer out of the ordinary trait-impl table. The derivable traits `Copy`, `Clone`, `Debug` and
`Hashable` are declared here the same way. `semantic-analysis` adds which types implement them with
no impl (the scalars, `string`, a struct carrying the derive).

`std/prelude.nr` currently declares `Option<T>`, `Result<T, E>`, `ParseError`, `IoError` and
`IoErrorKind` (what `std::fs` and `std::io` fail with), the `OrderedF32` / `OrderedF64`
validating wrappers, the `Iterator` / `IntoIterator` protocol traits, `Chars`, the codepoint
iterator `string.chars()` hands out, `Lines` and `Split`, the piece iterators `.lines()` and
`.split(sep)` hand out, the adapters, `Range` / `Rev` / `Step`, the value a range
written outside a `for` head builds and its `.rev()` / `.step(n)` forms, `Rng`, the seeded
generator (its methods are Neuro bodies over the intrinsic `__philox`, and `llvm-backend` reads
its three fields by position for a tensor fill), `Device`, the enum `tensor.to(device)` takes, and the
`PoolHandle` / `PoolAware` pair a type implements to be allowed inside a `pool`. The wrappers exist so
an ordered map can be keyed on a float: IEEE-754 `<` is a partial order, so a raw float key
could be inserted and never found again. Hence `@derive(Copy, Clone)`, a `new` constructor
that panics on NaN, and `PartialEq` + `Comparable` impls. They deliberately do **not**
implement `Hashable`.

The two protocol traits are what `for` desugars against: `Iterator` declares
`type Item` and `next(&mut self) -> Option<Self::Item>`; `IntoIterator` declares `type Item`,
`type Iter`, and `into_iter(self) -> Self::Iter`. They are ordinary trait declarations:
nothing in the checker or the lowerer treats them as lang items, and a module declaring its
own `Iterator` shadows them inside that module like any other prelude name. `type Iter` carries no `: Iterator`
bound because an associated-type *declaration* has no bound syntax yet; the requirement is
enforced where the loop is built, on the type `into_iter` actually returns.

`Device` is `CPU | GPU(i32)`, and its variant names and `GPU`'s one `i32` field are
load-bearing: the LLVM backend looks `CPU` up by name to tell a transfer to the host from one to a
GPU, and reads the index out of `GPU`'s payload. It is
otherwise an ordinary prelude enum: a module declaring its own `Device` shadows it there, and
`.to` does not accept that module's values.

`Chars` holds a `&string` view and a `u64` byte cursor, and its `impl Iterator` is written in
ordinary Neuro: the one thing it cannot say in source is the decode itself, which it takes from
the prelude-private `__char_at(offset)` intrinsic (`in_prelude()` in the type checker gates it on
`PRELUDE_MODULE`, the constant `ast_types` now owns so both this crate and the checker read the
same one). The step width follows from the decoded scalar's own magnitude, so a step reads the
text once. `.chars()` fills the fields in: the lowering builds the struct literal, and the fields
stay private so nothing else can. `Lines` and `Split` are built the same way and walk the text
through a `Chars` cursor, so each piece is cut at a scalar boundary with `.slice`, a view whose
length carries no owner bit.

### Source map
Every file of a program, the standard library's first as `<std>/<name>.nr`, is added to one
`shared_types::SourceMap` before it is parsed, and parsed at the base the map returns. Files sit
end to end in one offset space, so a span alone says which file it indexes. A module is named
by joining the resolver's display path to the root's directory as written on the command line:
the root keeps its own spelling, every other module reads as a path from the working directory.
The map is what every diagnostic below and the backend's panic locations resolve against.

### Diagnostic rendering
`render_diagnostic` resolves a type error's span through the source map and prints the file the
span falls in, the line, the column, the offending line and a caret run under the span. A `TypeError`'s own
`Display` carries no location any more: byte offsets are an internal representation, and
`TypeError::span()` is what the driver renders instead. A use-after-move carries a second
span and gets a `note: moved here` under the error, rendered by the same helper.

`render_parse_error` does the same for a syntax or lexical error through `ParseError::span()`.
`UnexpectedEof` has no span of its own and is pointed at the end of the file: just past its last
visible character, so a trailing newline does not move the caret onto a line no editor shows. A
span the parser places after that point (the end-of-input token) is moved back to it the same way.

`load_program` renders a named-argument error through `ArgumentError::span()` the same way, under
an `Argument errors found in` header.

`report_lowering_error` renders a lowering failure. `LoweringError::NotDifferentiable`, the
derivative transform's refusal of a construct in a `@grad` body, carries a span and goes through
`render_diagnostic` like a type error, in both `check` and `compile`, as does `UnsizedGpuResult`,
a `@gpu` function whose dynamic result its final expression does not size. `InstanceCheck`, a shape
check that fails at one instance of a generic, is rendered at its origin (the call that
supplied the extents, else the operation) with a `note` at the operation naming the instance;
`InstanceChecks` renders each of the instances that failed in one run.
Every other variant is a checker escape with no location and keeps the plain
`HIR lowering error:` line.

The column counts characters, not bytes: a caret placed at a byte column drifts off the text
it underlines as soon as the line holds a multi-byte character.

A span no file holds, or one that runs past its file, prints the message alone.

### Remaining pipeline facts
`main` parses the command line, then runs the pipeline on a thread with a 256 MiB stack
(`PIPELINE_STACK_BYTES`). The parser caps nesting, but a long left-leaning chain such as
`1 + 1 + ...` parses in a loop and is then walked recursively by every later pass, which
overflowed the 8 MiB main stack at about 5000 operands. A panic on that thread exits with 101.

Lint warnings from `type_check` are forwarded to stderr by `print_warnings` in both entry
points, rendered by `render_labeled` under a `warning[<code>]` label, at a location like an
error's. Warnings never cause a non-zero exit: they are informational and may be silenced with
`@allow(...)` on the enclosing function.

The backend is handed the whole source map for panic-location rendering, so a panic in any
module, or in a prelude body, names the file it is written in.

The two-step linker strategy (`cc` on Unix; clang, then lld-link, then cl.exe on Windows) is
required because LLVM object files need a platform linker driver to attach the C runtime startup
code: neuroc cannot ship its own linker. The Unix link passes `-lm` explicitly:
the elementwise math methods may emit `log` and `cos`, and the C math library is a separate archive on
the older glibc still in wide use. It is a no-op where the platform has folded libm into libc.
Every Unix link also passes `-ldl` (`GPU_RUNTIME_LIBS`), for the GPU runtime's `dlopen` on glibc
older than 2.34. A `.to(device)` links the runtime as surely as a `@gpu` body does, and only the
backend sees which programs make one, so the driver cannot restrict the flag to them.

The Windows `link_object_to_executable` keeps **every** driver's diagnosis and reports them together when the last one
fails, rather than logging each at `debug` and raising only the last. The two failures look
nothing alike and the distinction is the whole diagnosis: a driver that is absent means no
toolchain is installed, while a driver that ran and could not resolve a symbol means the object
file is at fault. Reporting only the last driver turned an unresolved symbol into "ensure Visual
Studio is installed", because the drivers that had already named the real reason were silent.
