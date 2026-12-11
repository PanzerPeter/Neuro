# argument-binding

## Purpose
Bind every call site's arguments to the callee's parameters in declaration order, so a named argument is resolved before any pass that reads a call.

## Entry Point
- Type: Library function, `bind_arguments`
- Input: `items: &mut [Item]`: the whole program, every module and the standard library merged
- Output: `Result<(), Vec<ArgumentError>>`: the items are rewritten in place; every call that cannot be bound is reported, not just the first

## Shared Kernel
- ast-types: the `Item` / `Stmt` / `Expr` tree this slice walks and rewrites, and the `ParamLabel` a declaration carries
- shared-types: `Identifier`, `Span` on the labels it matches and the errors it reports
- thiserror: `ArgumentError` derivation

## Notes
Reads and rewrites the AST it is handed; touches no files.

- **A function's labels stop here; a method's go on to the type checker.** `Expr::Call`
  carries `arg_labels: CallLabels` beside `args`. For a free function or a `Type::member`
  associated function this pass permutes `args` into the callee's declaration order and
  empties the labels, so type checking, HIR lowering and both backends see the positional
  call they always saw: a named argument costs nothing at runtime. A method call
  (`receiver.m(...)`) is left as written, because its receiver's type picks the method and
  two types may declare one name with different parameter names. The pass only
  `detach`es its binding record, so a trait's default body copied into several `impl`s is
  bound once per copy. `semantic-analysis` binds it once the receiver's type is known.
- **A compiler-known associated function has no `Item` to read its labels off, so its
  signature is seeded.** `SignatureTable::build` calls `seed_builtins` before `collect`:
  `Tensor::random_normal(_ rng, mean:, std:, dims:)`,
  `Tensor::random_uniform(_ rng, low:, high:, dims:)`, `Tensor::zeros(dims:)` / `ones(dims:)` /
  `identity(dims:)` (`dims:` carries the run-time extents of a shape's open axes), and the
  joins `Tensor::concat(_ parts, axis:)` / `Tensor::stack(_ parts, axis:)`. Seeding first
  means a program declaring its own `Tensor` overwrites the entry instead of competing with
  it. Every label here is optional, so `zeros()` and a fully positional
  `random_normal(&mut rng, 0.0f32, 0.02f32)` pass through untouched. A positional-only
  parameter a call leaves out is an `ArgumentCountMismatch`, since it has no label to ask for.
- **Permuting the arguments also permutes when they are evaluated, so a call that would
  notice is rewritten instead** (`hoisting.rs`). Every later stage evaluates an argument
  where it finds it, so a bare permutation would run `f(second: b(), first: a())` as `a()`
  then `b()`. `reorders_effects` looks at the arguments the permutation moves past each
  other and ignores the ones nothing can observe (a literal, a path, and those under
  `paren`/`as`); a plain variable read counts, since another argument's `&mut` borrow can
  change it. When two observable arguments would swap, `hoist` replaces the call with
  `{ val __narg0 = <first written>; …; callee(<in declaration order>) }`: temporaries in
  source order, the call after them already bound. Each temporary carries its parameter's
  own type annotation (`ParamBinding::ty`), because a binding is typed by its initializer
  while an argument is typed by its parameter, and `Vec::new()` or an `i64` literal would
  otherwise lose that. The annotation is dropped when it would not mean the same thing at a
  call site: a type parameter of the callee, `Self`, `impl Trait`, `dyn Trait`, `&[T]`, a
  function type; the last three because an argument reaches them through a coercion an
  argument position applies and a binding does not. A `&T` parameter is restated only over a
  shared `&x` argument, for the same reason: a call reborrows `&mut T` as `&T`, a binding
  does not. A `Tensor<T, [d0, ...]>` whose extents are all literals is kept: restating it at
  a call site names the same type, dimension names included, since a name is checked only
  against another name. One with a shape parameter's extent is dropped for the same reason
  a `T` is. Only these calls give up the identical-IR property; a call of literals, or one
  whose permutation moves nothing observable, is still permuted in place.
- **The walk is told what binding did.** `CallFn` answers `Bound::InPlace` or
  `Bound::Hoisted`; on the latter `walk_expr` descends only into the temporaries'
  initializers, since the trailing call is already bound. Visiting that call again would
  re-bind a call whose labels are gone, which is exactly the shape a required `external`
  label rejects.
- **The pass runs on the whole program, after module resolution and before type checking.**
  A call names its callee and the callee may be declared in any file, so the table cannot be
  built until every module is merged; and the permutation must be in place before the type
  checker matches argument types against parameter types, or it would compare the wrong
  pairs.
- **A call that named nothing is left untouched.** The parser emits an empty `arg_labels` for
  it, and the fast path returns immediately unless the callee has a *required* label: an
  `external internal:` parameter is an obligation on every call site, so an all-positional
  call to one is still checked. Everything else keeps the exact node it had, so arity and
  type errors stay the type checker's to report and this pass adds no failure mode to
  programs that do not use the feature.
- **Two ways to name a callee, two tables.** A bare identifier looks up a top-level `func`;
  a `Type::member` path looks up an associated function declared in `impl Type`.
- **Nothing else declares parameter names.** A closure, a builtin (`panic`, `.len()`), an enum
  tuple variant, and a newtype constructor all reach the `Unknown` arm: a label on one is
  `LabelsUnsupported`, and a positional call passes through. Attribute arguments
  (`@grad(wrt: [...])`) follow the same call-site syntax in the spec but are a separate
  grammar (`Attribute.args`) and are not handled here.
- **Local names are tracked.** The walk (`walk.rs`, a small `Walker`) keeps a scope stack of
  every local a body binds: parameters and `self`, `val` / `mut` / `const`, loop variables,
  `val ... else` and match-arm pattern bindings, closure parameters. A call whose bare-name
  callee a live local holds is treated as a call through a value, `Lookup::Unknown`: no
  signature is consulted, and a label on it is `LabelsUnsupported`. Until BUG-034 a closure
  shadowing a labelled `func` was checked against the function's labels and arity. Module
  resolution still rewrites an imported name without this scope walk.
- **A missed call would be silent, so it is made loud.** If this walk failed to reach a call,
  its labels would survive and the arguments would stay in written order, the one way a named
  argument could bind to the wrong parameter instead of failing. `hir-lowering` refuses a call
  whose `arg_labels` is non-empty, so anything the walk misses fails the build rather than
  compiling to the wrong program.
