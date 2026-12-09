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

- **A label is surface syntax, and this slice is where it stops.** `Expr::Call` carries
  `arg_labels` beside `args`; this pass permutes `args` into the callee's declaration order
  and empties `arg_labels`. Type checking, HIR lowering, and both backends therefore see the
  positional call they always saw, which is what makes a named argument cost nothing at
  runtime: it produces the same IR as writing the arguments in order.
- **A compiler-known callee has no `Item` to read its labels off, so its signature is
  seeded.** `SignatureTable::build` calls `seed_builtins` before `collect`, which records the
  entries spelled with their labels in the specification but constructed by the compiler
  rather than declared in the prelude: the associated functions
  `Tensor::random_normal(_ rng, mean:, std:, dims:)`,
  `Tensor::random_uniform(_ rng, low:, high:, dims:)` and `Tensor::zeros(dims:)` / `ones(dims:)` /
  `identity(dims:)` (`dims:` carries the run-time extents of a shape's open axes), the joins
  `Tensor::concat(_ parts, axis:)` / `Tensor::stack(_ parts, axis:)`, and the
  labelled builtin *methods*
  `tensor.flatten(dims:)`, the four tensor reductions
  `.sum(axis:, keep:)` / `.mean(axis:, keep:)` / `.max(axis:, keep:)` / `.min(axis:, keep:)`
  (`keep:` defaulting to `false`, `axis:` to nothing, so a `keep:` written alone is reported
  as the missing `axis:`), the positions `.argmax(axis:)` / `.argmin(axis:)`, and the three
  order-based selections `.sort(axis:, descending:)` / `.argsort(axis:, descending:)` / `.topk(k:, axis:)`,
  `.split_at(axis:, at:)`, and `.gather(_ ids, axis:)` (`axis:` defaulting to `0`).
  A positional-only parameter a call leaves out is an `ArgumentCountMismatch`, since it has no
  label to ask for.
  Seeding first means a program declaring its own
  `Tensor` overwrites the associated entry instead of competing with it. The methods are seeded
  through `record_method` rather than inserted, so a program whose own `flatten` or `min`
  names its parameters differently is reported as the ambiguity it is instead of silently
  binding against the builtin. Every label here is optional except `.topk`'s `k:`, so
  `zeros()`, `.flatten()`, `t.sum()` and a fully positional `random_normal(&mut rng, 0.0f32, 0.02f32)` pass through
  untouched.
- **A seeded builtin parameter may carry a default, which is the only reason a labelled call
  can be shorter than its signature.** `ParamBinding::default` holds the expression bound when
  a call leaves that parameter out, and `bind` fills every unfilled slot from it before the
  permuted arguments are written back, so the type checker sees the complete argument list in
  declaration order and never has to rediscover which label was written. Only the seeded
  builtins have one: the language has no default-argument syntax, so a declared function's
  parameters are all `default: None` and a labelled call to one still has to supply every
  argument. A filled-in default is a constant the specification writes, so such a call is
  never hoisted: there is no effect to order it against.
- **Permuting the arguments also permutes when they are evaluated, so a call that would
  notice is rewritten instead** (`hoisting.rs`). Every later stage evaluates an argument
  where it finds it, so a bare permutation ran `f(second: b(), first: a())` as `a()` then
  `b()`, the opposite of what was written, and of what the positional form does.
  `reorders_effects` looks at the arguments the permutation moves past each other and
  ignores the ones nothing can observe (a literal, a path, and those under `paren`/`as`); a
  plain variable read counts, since another argument's `&mut` borrow can change it. When two
  observable arguments would swap, `hoist` replaces the call with
  `{ val __narg0 = <first written>; …; callee(<in declaration order>) }`: temporaries in
  source order, the call after them already bound. Each temporary carries its parameter's
  own type annotation (`ParamBinding::ty`), because a binding is typed by its initializer
  while an argument is typed by its parameter, and `Vec::new()` or an `i64` literal would
  otherwise lose that. The annotation is dropped when it would not mean the same thing at a
  call site: a type parameter of the callee, `Self`, `impl Trait`, `dyn Trait`, `&[T]`, a
  function type; the last three because an argument reaches them through a coercion an
  argument position applies and a binding does not. A `&T` parameter is restated only over a
  shared `&x` argument, for the same reason: a call reborrows `&mut T` as `&T`, a binding
  does not. A `Tensor<T, [d0, ...]>` whose extents are all
  literals is *kept*: restating it at a call site names the same type, dimension names included,
  since a name is checked only against another name. One with a shape
  parameter's extent is dropped for the same reason a `T` is: the name is the callee's own. It is dropped for every method signature
  too, since a method signature is agreed across impls by parameter *name* and so cannot
  promise a type. Only these calls give up the identical-IR property; a call
  of literals, or one whose permutation moves nothing observable, is still permuted in place.
- **The rewrite is skipped when the callee is an expression rather than a name.** A method's
  receiver is evaluated before its arguments, so hoisting them ahead of a computed receiver
  (`make().m(b: …, a: …)`) would invert that pair to fix the argument pair.
  `callee_allows_hoisting` therefore takes an identifier, a `Type::member` path, and a method
  on a *place* receiver (a place resolves to an address, so when it is read is not
  observable) and leaves anything else permuted in place. An index the place computes
  (`arr[next()].m(...)`) is the exception: it is bound to a `__nrecv` temporary ahead of the
  arguments, so it still runs first, and the walk reaches any call inside it through that
  temporary's initializer.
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
- **Three ways to name a callee, three tables.** A bare identifier looks up a top-level
  `func`; a `Type::member` path looks up an associated function declared in `impl Type`; a
  `receiver.method(...)` looks up the method *by name alone*, because the receiver's type is
  not known before type checking. The method table therefore records a signature only while
  every `impl` and `trait` declaring that method name agrees on the parameter names; when two
  disagree, a named argument on it is rejected with `AmbiguousMethodLabels` rather than
  guessed at. Positional calls are unaffected, so the limitation costs nothing until someone
  writes a label. A prelude method (`PRELUDE_MODULE`) is recorded last. Under a name no
  program method or seeded builtin uses it is recorded as any method is; under one the
  program's methods agree on, and with other parameter names, the entry becomes
  `OverPrelude`: a labelled call binds the program's names (a program declaration displaces a
  prelude one), and a positional call is left alone, since it may be the prelude method's. The
  prelude declares `step` on its ranges, and a program's own `step(add:, times:)` keeps its
  labels.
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
