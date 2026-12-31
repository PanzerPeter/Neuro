# Neuro Documentation

**Status**: Alpha. Per-phase status lives in one place, the
[Quick Roadmap](../README.md#quick-roadmap); what each release changed is in
[CHANGELOG.md](../CHANGELOG.md).

This file is an index. It describes where things are, not what they do: every feature is defined
once, in the page that owns it.

## What is Neuro?

A compiled language for high-performance AI workloads. It generates native code through an LLVM 23
backend, and it checks tensor shapes and differentiates tensor code while compiling. On a GPU, a
`@gpu` function runs as NVIDIA or AMD kernels through the MLIR GPU dialects, a `@kernel` function is
one you write per thread, and `.to(Device::GPU(n))` keeps a tensor on a GPU between calls.

Design goals:

- **Static typing** with inference, for safety and performance
- **Tensor primitives** as first-class language types
- **Compile-time AD** as a source-to-source transform over typed HIR, with no runtime gradient tape
- **GPU acceleration** via the MLIR GPU dialects, `nvvm` for NVIDIA and `rocdl` for AMD
- **Zero-copy Python interop** via DLPack

## Getting Started

- [Installation Guide](getting-started/installation.md): install Neuro on Linux, macOS or Windows
- [Quick Start](getting-started/quick-start.md): basic usage and workflow
- [Your First Program](getting-started/first-program.md): step-by-step tutorial
- [Your First Training Run](getting-started/first-training-run.md): read a batch Python wrote, train on the CPU and the GPU, save, resume, and check the result against NumPy
- [examples/](../examples/): runnable programs, each pinned to its exact exit code and output

## Language Reference

| Page | Covers |
|---|---|
| [Types](language-reference/types.md) | Primitives, literals and suffixes, casts, arrays, slices, tuples, newtypes, aliases, the standard collections, type inference |
| [Strings](language-reference/strings.md) | The `string` slice type and its escape sequences, the growable `StringBuilder` buffer, interpolation, triple-quoted literals, codepoint iteration |
| [Tensors](language-reference/tensors.md) | `Tensor<T, [dims]>`, construction, element-wise arithmetic and broadcasting, comparisons and masks, element casts, matrix multiplication, indexing and slicing, `for` loops, shape and element-type generics, named dimensions, reshaping, reductions, sorting, Einstein notation, functional traversals, elementwise math, dynamic shapes, devices |
| [Automatic Differentiation](language-reference/autodiff.md) | `@grad` on functions and methods, `wrt:` selection, `grad(...)` returning the loss and a typed gradient, second derivatives with `order: 2`, `.detach()` and `@no_grad`, `@checkpoint`, what a differentiated body may contain |
| [Variables](language-reference/variables.md) | `const`, `val`, `mut`, reassignment, destructuring, scoping and shadowing |
| [Functions](language-reference/functions.md) | Declarations, parameters, named arguments, returns, recursion, the panic and output builtins, closures |
| [Generics and Traits](language-reference/generics-and-traits.md) | Generic functions, structs and methods, size and const parameters, numeric bounds, `where` clauses, turbofish, traits, supertraits, associated types, `impl Trait` and `dyn Trait` dispatch |
| [Expressions](language-reference/expressions.md) | Expression syntax and evaluation order |
| [Control Flow](language-reference/control-flow.md) | `if`/`else`, `while`, `loop`, `for`, `break`/`continue`, `match`, `val-else`, `if val` / `while val`, `pool` arena blocks |
| [Operators](language-reference/operators.md) | Arithmetic, comparison, logical, bitwise, cast, overloading, assignment places, `??`, `?`, `\|>`, `>>` |
| [Structs and Enums](language-reference/structs.md) | Struct and enum definitions, `impl` methods and receivers, associated functions, derives and the derivable traits as bounds, `Option<T>` and `Result<T, E>` |
| [Ownership and Borrowing](language-reference/ownership.md) | Moves, `Copy` and `.clone()`, `&T` and `&mut T` borrows and their exclusivity, lifetimes, owned elements, `Drop` |
| [Memory Model](language-reference/memory-model.md) | What is reclaimed and when: stack values, collections, reassigned bindings, `pool` blocks, and what still leaks in alpha |
| [Modules](language-reference/modules.md) | Multi-file programs, `mod.nr` directories, per-module namespaces, qualified paths, `import`, inline `module` blocks, `export import` re-exports, visibility |
| [Standard Library](language-reference/standard-library.md) | `std::fs` files, `std::safetensors` weights, `std::env` arguments and variables, `std::io::read_line`, `std::time` instants and durations, and the `IoError` they fail with |

## User Guides

- [CLI Usage](guides/cli-usage.md): `neuroc check`, `neuroc run`, `neuroc test`, `neuroc compile`, flags, `--emit obj` and the NumPy interop recipe
- [Editor Support](guides/editor-support.md): the VS Code extension, keeping its grammar in step with the lexer, and working on it
- [Troubleshooting](guides/troubleshooting.md): common problems and solutions
- [Known Bugs](BUGS.md): the open defect register

## Compiler Architecture

- [Compilation Pipeline](compiler/compilation.md): end-to-end, source file to native binary
- [Lexical Analysis](compiler/components/lexical-analysis.md): tokenizer
- [Syntax Parsing](compiler/components/syntax-parsing.md): AST generation
- [Module Resolution](compiler/components/module-resolution.md): multi-file expansion, imports, visibility
- [Argument Binding](compiler/components/argument-binding.md): named arguments resolved to declaration order
- [Semantic Analysis](compiler/components/semantic-analysis.md): type checking
- [HIR Lowering](compiler/components/hir-lowering.md): AST to typed High-Level IR (`neuro-hir`)
- [LLVM Backend](compiler/components/llvm-backend.md): native code generation from HIR
- [MLIR Backend](compiler/components/mlir-backend.md): HIR to MLIR linalg and GPU kernels, the tensor path

The typed High-Level IR (`neuro-hir`) is the backend-agnostic contract: every backend lowers from
it. Each slice also keeps a `CONTEXT.md` beside its source, which is the authority on that slice's
current entry points when this directory disagrees.

### Backend stack

| Component | Library | Status |
|---|---|---|
| CPU codegen | inkwell (LLVM 23) | In use |
| MLIR construction | melior (LLVM/MLIR 23) | Every tensor operation to linalg, bufferized through to LLVM IR and linked into every compiled program |
| Autodiff | Neuro's own reverse-mode HIR transform | Generates `@grad` derivatives, checked against finite differences |
| GPU | MLIR `gpu` to `nvvm` (PTX) or `rocdl` (code object) | Compiled on Linux: NVIDIA kernels, or AMD ones with `--gpu-arch gfxNNN`, with an opt-in CPU fallback chosen at startup. [Tensors](language-reference/tensors.md) has the surface |

Exact dependency versions live in the workspace `Cargo.toml` files, not here.

## File Extensions

| Extension | Purpose |
|---|---|
| `.nr` | Neuro source files |
| `.nrp` | Package definitions (planned) |

Model weights use the standard `.safetensors` format rather than a Neuro-specific one, through [`std::safetensors`](language-reference/standard-library.md#weights-stdsafetensors).

## Project Resources

- [README.md](../README.md): project overview and roadmap
- [CHANGELOG.md](../CHANGELOG.md): version history
- [CONTRIBUTING.md](../CONTRIBUTING.md): contribution guidelines and the full architecture rules
- [VSA.md](../VSA.md): the Vertical Slice Architecture ruleset the compiler is built to
- [LICENSE](../LICENSE): Neuro Shared Source License v2.2
