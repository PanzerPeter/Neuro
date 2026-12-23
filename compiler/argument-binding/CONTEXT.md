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
- **Position in the pipeline.** After module resolution, because a callee may be declared in any
  file. Before type checking, which matches argument types against parameter types by position.
- **A function's labels stop here; a method's go on to the type checker.** For a free function or
  a `Type::member` associated function this pass permutes `args` and empties `arg_labels`, so
  every later stage sees a positional call. A method call is left as written, because its
  receiver's type picks the method. The pass only `detach`es its binding record, so a trait's
  default body copied into several `impl`s is bound once per copy.
- **Compiler-known associated functions are seeded.** `Tensor::zeros`, `random_normal`, `concat`
  and the rest have no `Item` to read labels off. `SignatureTable::build` calls `seed_builtins`
  before `collect`, so a program declaring its own `Tensor` overwrites the entry. Every seeded
  label is optional. A positional-only parameter a call leaves out is an `ArgumentCountMismatch`,
  since it has no label to ask for.
- **Permuting arguments would permute their evaluation, so some calls are hoisted**
  (`hoisting.rs`). When two observable arguments would swap (`reorders_effects`; a plain variable
  read counts, since another argument's `&mut` borrow can change it), the call becomes
  `{ val __narg0 = <first written>; …; callee(<in declaration order>) }`.
  Each temporary carries its parameter's type annotation, because an argument is typed by its
  parameter and a binding by its initializer (`Vec::new()` would lose its type). The annotation is
  dropped where it would mean something else at the call site: a type parameter of the callee, a
  shape parameter's extent, `Self`, and the types an argument reaches through a coercion a binding
  does not apply (`impl Trait`, `dyn Trait`, `&[T]`, a function type, `&T` from `&mut T`).
- **After `Bound::Hoisted`, the walk (`walk.rs`) descends only into the temporaries' initializers.**
  Visiting the trailing call again would re-bind a call whose labels are gone, which a required
  `external` label rejects.
- **A call that named nothing is left untouched**, unless the callee has a required label
  (`external internal:`). Arity and type errors stay the type checker's to report.
- **Nothing else declares parameter names.** A closure, a builtin, an enum tuple variant and a
  newtype constructor are `Unknown`: a label on one is `LabelsUnsupported`. So is a callee name a
  live local holds, which is why the walk keeps a scope stack of every binding form. Attribute
  arguments (`@grad(wrt: [...])`) are a separate grammar and not handled here.
- **A missed call fails the build.** `hir-lowering` refuses a call whose `arg_labels` is
  non-empty, so a call this walk does not reach cannot compile with its arguments in the wrong
  order.
