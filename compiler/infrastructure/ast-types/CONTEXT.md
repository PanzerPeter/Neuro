# ast-types

## Purpose
Provide the canonical Abstract Syntax Tree node definitions shared by every stage that produces or consumes the AST, without coupling those stages to each other.

## Entry Point
- Type: Library (no entry function: pure data)
- Public surface: everything `src/lib.rs` re-exports, in four groups: `expressions`, `items`,
  `statements` and `types`

## Shared Kernel
- shared-types: `Span`, `Identifier`, `Literal`, `FormatSpec` embedded in AST nodes

## Notes
Node shapes are self-describing in the source. This file holds only what the definitions cannot
state.

### Parse-only nodes, gone before type checking
Module resolution reads these and erases them. Each records only what was written, because what it
means depends on the file system or on another file's declarations:
- `Item::Import`, `Item::Module` and `Item::NoPrelude`.
- `Pattern::UnqualifiedEnum`: `Some(n)` without its enum. It becomes `Pattern::Enum`, or
  `Pattern::Struct` when `Name { .. }` names a struct. A payload-less variant (`None`) looks like a
  binding at parse time and arrives as `Pattern::Binding`, resolved by the same table.
- A module-qualified `Expr::Path`, whose leading segments the parser folds into `type_name`.

### What the parser desugars, and what earns a node
Most sugar is expanded at parse time and never reaches this crate. A form earns a node when the
parser lacks the information to expand it:
- `Stmt::Assign` keeps its `op`, because whether `x OP= v` is an in-place update or
  `x = x OP v` depends on the type. Only tensors take the in-place path. The checker and
  `hir-lowering` each re-form the `Expr::Binary` for every other type, which keeps a user operator
  impl reachable through `+=`.
- `Stmt::ValElse` has a refutable pattern, so the test and the failure branch must be represented.
  Its `ty` types the scrutinee, not a binding. An `else_binding` named `_` is the written
  wildcard, distinct from `None`.
- `Expr::ArrayRest` has a size (`[T; N - start]`) known only after type checking. `exact` marks a
  rest-less pattern, whose length must match exactly.

### `Place`: one node for every assignment target
The base of each projecting form is an `Expr`, not a nested `Place`. In `self.inner.data[i] = v`
only the last step writes; everything before it is a read every stage already lowers. So `Place`
is flat and expresses only the outermost step.

`Place::root()` is the binding the place bottoms out at, or `None` for a temporary. Mutability,
borrows, moves and pool residency are keyed by it. `Place::to_expr()` rebuilds the read form. The
parser builds `Place::TupleIndex` for a newtype's `.0` too, and the checker refuses it.

### Nodes whose form is a decision
- **`Expr::Loop` is the sole loop node**; a statement-position `loop` is `Stmt::Expr` around it.
  Every "is the tail value-producing?" test keys on `Stmt::Expr`, so a second shape would be
  missed by them. `Expr::Pool` is an expression for the same reason, though it always types as
  unit. Its `label` is diagnostic-only.
- **`BinaryOp::MatMul`** is the one operator that is not element-wise on tensors, so each stage
  handles it apart from the arithmetic family.
- **`FunctionMode` variants are ordered weakest first**: `a <= b` means a value of mode `a` fits a
  slot of mode `b`.
- **`Expr::Closure::capture` is written by the checker**: `ClosureCapture` holds, in an
  `Rc<RefCell>`, the names taken by value. Every clone of the literal shares them, because the checker may
  walk a clone (it declares gradient structs on one) while lowering reads the original. A
  `Span`-keyed side table would collide across modules.
- **A composition `f >> g`** is an `Expr::Closure` whose one parameter is `COMPOSE_PARAM`
  (`$compose`, which no source can spell). Checker and lowering give it the first stage's
  parameter type when no context types it.
- **`Expr::Range`** is a slice argument or a value of the prelude's `Range`. A `for` range keeps
  its bounds on `Stmt::ForRange` and never produces one.
- **`Expr::TensorIndex`** is separate from `Expr::Index` because only a tensor takes several
  arguments or a range. A bracket holding one plain expression stays `Expr::Index`.
- **`TensorExtent::Dynamic`** (`?`) survives every stage; the other symbolic extents are resolved
  by monomorphization. A dimension name is checked between two shapes and then dropped. The parser
  writes `Tensor<T, S>` as `[..S]`.
- **Loop heads fold onto the loop node.** `index` (`.enumerate()`), `reversed`, `step` and
  `adapters` (`.map` / `.filter`) are fields, not adapter values. Two obligations follow: every
  walker that binds loop variables must bind `index`, or a closure captures it as free, and every
  walker over `Stmt` must visit each adapter's `callee`, evaluated once in the enclosing scope.
  `reversed` then `step` apply to the bounds, beneath `index` and `adapters`.
- **`Stmt::ForEach::pair`** marks a `(a, b)` head the parser already took apart with declarations
  at the top of `body`. Only the checker reads it, to require a two-element tuple item.
- **`Expr::Unsafe`** lowers like `Expr::Block`. It exists for one checker rule: a raw element
  access to a `@kernel` output handle is accepted only inside it.
- **`Type::Named` is the catch-all**: a type parameter, an enum and a newtype annotation are all
  plain names that later passes resolve. An associated type rides in the name
  (`"Self::Item"`). Only an application becomes `Type::Generic`; one of lifetimes only has empty
  `args` and stands for the named type.
- **`Type::ImplTrait` survives parsing only in return position**; in argument position the parser
  makes it a bounded `GenericParam`. `Type::Slice` and `Type::DynTrait` are valid only behind a
  reference, which the checker enforces.

### Fields that encode a cross-slice contract
- **Named arguments.** `Expr::Call::arg_labels` is a sibling of `args`, so every pass keeps
  reading `args` positionally. `argument-binding` empties it on a function call. On a method call
  the checker `record`s the positional form in the shared `bound` cell once it knows the receiver,
  and `Expr::resolved()` follows it. The cell is an `Rc`, so a clone shares the record and
  `detach` gives a copy its own. `CallLabels::positional()` marks a form the checker built, so it
  is never bound twice.
- **Visibility.** `exported: false` is the private default. An enum struct-variant's `FieldDef` is
  always exported.
- **Provenance.** `module: ModuleId` is the only trace of a declaration's file after the flat
  merge; field visibility reads it in `semantic-analysis`. `PRELUDE_MODULE` lives here because the
  driver stamps it and the checker gates prelude intrinsics on it.
- **Lifetimes** sit apart from `generics` because they do not drive monomorphization. They are
  validated, then erased. `MethodDef::return_lifetimes` counts the names the return type wrote,
  which tells an elided lifetime (a result borrowing `self`) from one the `impl` declares.
- **Attributes.** The parser accepts any name; semantic analysis holds the fixed set and rejects
  every other, so a misspelled attribute is an error.
- **Associated types.** `ImplDef::inherited_assoc` is what a subtrait impl inherits from the same
  type's supertrait impls. The parser leaves it empty and module resolution fills it.
- **Receivers.** `&self` passes the struct by value, `&mut self` by pointer. `self` also passes by
  value but consumes the receiver, so the callee owns it.
- **`GenericParamKind::Extent` / `Shape`** are inferred by the parser from use: a bare name that
  sizes something, or that stands for or is spliced into a shape.

`Pattern::binding_names()` is shared by both closure free-variable walkers.
