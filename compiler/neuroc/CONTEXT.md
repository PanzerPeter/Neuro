# neuroc

## Purpose
Orchestrate the full Neuro compiler pipeline and expose it as a CLI tool.

## Entry Point
- Type: CLI (`src/main.rs`; `neuroc --help` lists the options)
- Input: `neuroc check | compile | run | test <file.nr>`
- Output: an executable on success, an unlinked object under `--emit obj`, or a textual LLVM module
  under `--emit llvm-ir`; under `test`, a verdict per `@test` function on stdout and exit status 0
  only when every test passed; diagnostics and lint warnings on stderr

## Shared Kernel
- ast-types: the parsed item list handed between the resolution, binding, and checking steps
- neuro-hir: the lowered program handed to the backend
- shared-types: `Span`, which the driver resolves to a line and column when it renders a diagnostic

## Notes
neuroc is the only crate permitted to depend on every feature slice. It holds **no business logic
of its own**. What it owns is the order.

### Pipeline order, and why it is that order
`check_file` and `compile_file` run the same front half:

1. `load_program`: `module_resolution::resolve_program` with `syntax_parsing::parse_at` passed in,
   since neither slice may name the other. Then `syntax_parsing::kind_passed_sizes` runs on the
   merged list, because one file could settle only the size names passed to its own types.
2. `argument_binding::bind_arguments`: after the merge, since a callee may be in any file, and
   before type checking, which pairs arguments with parameters by position.
3. `semantic_analysis::type_check_program`, handed each inline block's enclosing module.
4. `hir_lowering::lower_program`.
5. `mlir_backend::lower_for_link` (`tensor_bodies`), whose host bodies go to the LLVM backend as
   `ExternalBodies`. The two slices' types are mapped here, field for field. The LLVM backend has no
   tensor loop of its own, so an outlined function without a host body is an internal error and
   stops the compile. Both lowerings take the overflow tier from `-O`: `Checked` at `-O0`,
   `Wrapping` above.
6. `mlir_backend::lower_for_gpu`, when the program has a `@gpu`, `@kernel` or `FollowsOperands`
   function; its bodies are a second `ExternalBodies` with `BodyMemory::Device`.
7. `llvm_backend::compile_executable`, `compile` (`--emit obj`) or `compile_to_ir`.

On Linux `check` lowers the bodies too, with `Checked` and the default chip: which bodies qualify
depends on neither the tier nor the vendor. Elsewhere it stays a type check.

**GPU diagnostics.** A `@gpu` or `@kernel` body that cannot become a kernel stops the compile, even
with `fallback: true`. A `FollowsOperands` function with a function-typed parameter and no device
body is a warning: on a device tensor it runs on the host after a copy. Off Linux there are only
host bodies (the runtime needs `dlopen`): a bare `@gpu` or `@kernel` is an error at its
declaration, a `@gpu(fallback: true)` a warning.

**`compile_file` checks before writing.** It refuses an `-o` path that is one of the program's own
sources, whatever `--emit` says. It requires a `main` in the HIR for an executable, so the user
does not see the linker's `undefined reference`; `check` and the other artifacts do not need one.
It returns the linked path instead of printing the banner, because `run_file` shares it and the
banner would land in the program's stdout.

### `neuroc test`
`Entry::Tests` builds one executable whose entry runs the test its first argument indexes, and runs
it once per test, so a panic (an abort) fails only its own test. Discovery reads the AST because
the HIR carries no attributes. The library's tests are skipped; `--std` (`Entry::LibraryTests`)
runs only those.

### Options
- **`--gpu-arch`** reads the vendor off the prefix (`sm_` NVIDIA, `gfx` AMD). The default `sm_60`
  is a floor: PTX is JIT-compiled for any newer GPU. AMD has no default, because a code object
  runs on exactly its chip. The vendor also reaches the LLVM backend, since a `.to(Device::GPU(0))`
  links the GPU runtime.
- **`--target-cpu`** reaches `lower_for_link` as `vector_bytes()` and the LLVM backend as itself.
  Unset, it is `x86-64-v3` on x86-64 and `generic` elsewhere.
- **`--emit`** names the artifact, not the pipeline: every form carries the linked MLIR bodies.
  `obj` exists so a foreign consumer can call in: `tools/dlpack_differential.py` and
  `tools/grad_differential.py` link one into a shared library. The second is the oracle for
  automatic differentiation: a generated derivative is believed only once central differences
  agree. `neuroc` does not link shared libraries itself, because Windows needs an export
  convention nobody has asked for.

### The standard library
- **It is embedded** (`include_str!` over `std/`) and parsed by `std_library::load`. The backend
  deletes library functions a program never calls. Tensor operations outlined from a library body
  are the exception: they are built into every program, so a library `@test` stays scalar and the
  tensor forms are tested from the suite.
- **The bare-variant list is read off the parsed prelude**, minus `QUALIFIED_ENUMS`, whose variant
  names are too plain to take from every module. `LANGUAGE_ITEMS` is what a `@no_prelude` file
  keeps.
- **Compiler passes look some declarations up by name or position:** the derivable traits;
  `PoolAware` / `PoolHandle`; `Device`, whose `CPU` variant and `GPU(i32)` payload `llvm-backend`
  reads; and `Rng`, whose three fields it reads by position. Renaming or reordering any of these
  breaks a later stage.
- **`Iterator` and `IntoIterator` are ordinary traits**, shadowable like any prelude name.
  `type Iter` cannot state its `Iterator` bound (declarations have no bound syntax), so the checker
  enforces it where the loop is built.
- **`OrderedF32` / `OrderedF64`** exist to key an ordered map on a float: a raw NaN key could be
  inserted and never found. They deliberately do not implement `Hashable`.
- **`Chars`, `Lines` and `Split`** are Neuro code over the prelude-only `__char_at`. Lowering
  builds their struct literals; the fields stay private so nothing else can. Pieces are `.slice`
  views, whose length carries no owner bit.

### Source map and diagnostics
- Every file, the library's as `<std>/<name>.nr`, is added to one `SourceMap` before it is parsed,
  so a span alone names its file. The backend gets the map too, for panic locations.
- Slices return errors with a `span()` and no location in the message. Rendering is here. The
  column counts characters, not bytes. A span no file holds prints the message alone.
- `UnexpectedEof` and the end-of-input token are pointed just past the last visible character.
- `InstanceCheck` (a shape check that fails at one instance of a generic) is rendered at its origin
  with a `note` at the operation. A `LoweringError` with no span is a checker escape.
- Warnings never cause a non-zero exit.

### Process and linking
- The pipeline runs on a thread with a 256 MiB stack (`PIPELINE_STACK_BYTES`): the parser caps
  nesting, but a long chain such as `1 + 1 + ...` is parsed in a loop and then walked recursively.
  A panic there exits with 101.
- Every Unix link passes `-lm` (math methods) and `-ldl` (`GPU_RUNTIME_LIBS`), for older glibc.
  Only the backend sees which programs need the GPU runtime, so `-ldl` cannot be conditional.
- On Windows the drivers are tried in turn (clang, lld-link, cl.exe) and **every** failure is
  reported: an absent driver and an unresolved symbol need different fixes.
