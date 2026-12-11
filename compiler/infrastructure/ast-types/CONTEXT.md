# ast-types

## Purpose
Provide the canonical Abstract Syntax Tree node definitions shared by every stage that produces or consumes the AST, without coupling those stages to each other.

## Entry Point
- Type: Library (no entry function: pure data)
- Public surface, re-exported from the crate root in four groups:
  - `expressions`: `Expr`, `BinaryOp`, `UnaryOp`, `Pattern`, `MatchArm`, `EnumPatternPayload`,
    `ArrayPatternRest`, `FieldPattern`, `FieldInit`, `ClosureCapture`, `ClosureParam`, `InterpPart`, `TensorIndexArg`
  - `items`: `Item`, `FunctionDef`, `StructDef`, `EnumDef`, `EnumVariant`, `VariantPayload`,
    `FieldDef`, `ImplDef`, `MethodDef`, `SelfParam`, `TraitDef`, `TraitMethod`, `ConstDef`,
    `NewtypeDef`, `ModuleDef`, `ModuleId`, `PRELUDE_MODULE`, `ImportDef`, `ImportName`,
    `ImportSelection`, `Parameter`, `ParamLabel`, `GenericParam`, `GenericParamKind`,
    `TraitBound`, `Attribute`, `AttributeNamedArg`
  - `statements`: `Stmt`, `Place`, `LoopAdapter`, `LoopAdapterKind`
  - `types`: `Type`, `ArraySize`, `FunctionMode`, `TensorDim`, `TensorExtent`, `GenericArg`

## Shared Kernel
- shared-types: `Span`, `Identifier`, `Literal`, `FormatSpec` embedded in AST nodes

## Notes
These types live in infrastructure rather than in `syntax-parsing` so that `semantic-analysis`,
`hir-lowering`, and `llvm-backend` can consume the tree without a cross-slice dependency on the
parser. `syntax-parsing` imports them from here directly and re-exports the common ones from its
`lib.rs`, so a caller that only wants the parser's surface does not need this crate in its own
manifest.

Node *shapes* are self-describing in the source. What follows is only what the definitions
cannot state.

### Parse-only nodes: written down here, gone before type checking
Three `Item` variants never reach `semantic-analysis`. Module resolution reads them off the
file it opens and drops them. Each therefore records **only what was written**, because what it
*means* is a file-system question:
- `Item::Import(ImportDef)`: `relative` (a `./` or `../` path, which starts at the importing
  file's directory rather than the program root), `parents` (how many `../`), the `::`-separated `path`, an
  `ImportSelection` of `Module` / `Alias` / `List(Vec<ImportName>)`, and `exported` for the
  `export import` re-export form. Whether a path segment names a module file, an item inside one,
  or an enum is not decidable at parse time.
- `Item::Module(ModuleDef { name, exported, items, span })`: an inline `module Name { … }` block,
  `exported` for `export module`, which module resolution lifts into a graph module of its own and
  erases.
- `Item::NoPrelude(Span)`: the file-scope `@no_prelude` marker, carrying only its span.

`Pattern::UnqualifiedEnum { variant, payload, span }` is the pattern-side counterpart: `Some(n)`
written without its enum, which module resolution rewrites into `Pattern::Enum` against the
importing file's table. A payload-*less* variant (`None`) is indistinguishable from a binding at
parse time and arrives as `Pattern::Binding`, resolved by the same table. `Name { .. }` is a
struct pattern when `Name` is a struct and a variant pattern otherwise, so the parser builds
`UnqualifiedEnum` and module resolution builds `Pattern::Struct { name, fields, span }` from it.
`Pattern::Tuple { elements, span }` is a tuple pattern, and `()` when `elements` is empty.

### What the parser desugars, and what earns a node
Most sugar never reaches this crate: tuple / struct / array destructuring,
type aliases, trait default-method injection, struct field-init shorthand, and
argument-position `impl Trait` are all expanded at parse time. Three exceptions earn a node, and
the reason is the same each time: the information is not available yet:
- `Stmt::Assign { place, op, value, span }` keeps its `op` because whether `x OP= v`
  becomes `x = x OP v` or an in-place update is **type-directed**: a type implementing the
  matching `*Assign` trait takes the in-place path and every other type takes the desugaring.
  The parser has no types. Tensors are the only type on the in-place path today, and the
  difference is observable there: the desugaring would move the tensor out of its own place
  and reallocate its buffer. Both the type checker and `hir-lowering` re-form the desugared
  `Expr::Binary` themselves for the types that take it, which is what keeps a user operator-trait
  impl reachable through `+=`.
- `Stmt::ValElse { pattern, ty, value, else_binding, else_block, span }` survives because its
  pattern is **refutable**: the test and the failure branch have to be represented. `pattern`
  reuses the `Pattern` set from `match`; `ty` is the optional `val PATTERN: TYPE = ...` annotation,
  which types the scrutinee rather than a binding; `else_binding` is the optional `|name|`, where an
  `Identifier` named `_` is the written wildcard, distinct from `None`.
- `Expr::ArrayRest { array, start, exact, span }` survives because the trailing `..rest`
  sub-slice's size (`[T; N - start]`) is known only after type checking. `exact` records a
  rest-less pattern, whose length must match exactly.

### `Place`: one node for every assignment target
`Stmt::Assign` is the only assignment statement. Its `place` is a `Place`, and the BASE of each
projecting form is an `Expr` rather than a nested `Place`:

```rust
Place::Field { object: Box<Expr>, field: Identifier, span: Span }
```

`self.inner.data[i] = v` reads `self`, projects `inner`, projects `data`, and only the last step
writes, so everything up to that step is an ordinary expression every stage already lowers. A
recursive `Place` would have required a second resolver, parallel to the read path, for shapes
the read path handles. The consequence to know: `Place` is flat, and the only write it can
express is the outermost step.

`Place::root()` is the binding the place bottoms out at, or `None` when the root is a temporary.
Mutability, borrow tracking, move state and pool residency are all keyed by binding, so every
consumer asks for it. `Place::TupleIndex` holds a constant `index: usize`, like `Expr::TupleIndex`;
the parser builds it for a newtype's `.0` too, and the checker refuses that one. `Place::to_expr()` rebuilds the read form, which is how a compound
assignment desugars and how a stage that wants the place's type gets one without a second
traversal.

`Pattern::binding_names()` is a pure structural query shared by both closure free-variable
walkers.

### Nodes whose form is a decision
- `Expr::Loop { label, body, span }` is the **sole** loop node; a statement-position `loop` is
  `Stmt::Expr(Expr::Loop { .. })`. Two shapes for one construct meant every "is the tail
  statement value-producing?" test in the pipeline (all of which key on `Stmt::Expr`) silently
  missed a trailing `loop`, which is how a tail `loop` used as an implicit return came to be
  compiled as a discarded value (BUG-005). `Stmt::Break` carries `value: Option<Expr>`;
  `while`/`for` stay unit and have no expression form.
- `Expr::Pool { label, stmts, span }` is the arena block `pool { }` / `pool label { }`. It is
  an expression node although a `pool` is not an expression in the language: every block-bodied
  construct in the pipeline is one, and a statement-only shape would have to be threaded through
  the same "is the tail value-producing?" tests `Expr::Loop` above exists to avoid. It always
  types as unit, so a trailing value in the body has nowhere to go. `label` is diagnostic-only:
  nothing refers to it, and there is no `break` out of a pool.
- `BinaryOp::MatMul` is the matrix product `a @ b`. It is a `BinaryOp` like any other, but it is
  the one that is not element-wise on tensors (it contracts the operands' inner axis) so each
  stage separates it from the arithmetic family rather than sharing an arm with it.
- `Type::Function { mode, .. }` carries the call trait a function type asks for:
  `FunctionMode::{Shared, Mut, Once}` for `(T) -> U`, `mut (T) -> U` and `once (T) -> U`. The
  variants are ordered weakest first, so `a <= b` reads "a value of mode `a` fits a slot of mode
  `b`", which is the whole assignability rule the checker applies.
- `Expr::Closure { capture, .. }` is the one place the checker writes onto the AST.
  `ClosureCapture` holds the `move` keyword and, in a `RefCell`, the names taken by value (what the body moves out, and each `Fn` value it only reads):
  the checker calls `record_moved` while settling captures and lowering asks `by_value`, so
  lowering must run on the tree `type_check` saw (a clone taken after it carries the names).
  Only the body check can tell a move, and a `Span`-keyed side table would collide across
  modules.
- A composition `f >> g >> h` has no node of its own: the parser builds the `Expr::Closure`
  it stands for, one parameter named `COMPOSE_PARAM` (`$compose`, which no identifier token
  can spell) and the body `h(g(f($compose)))`. Checker and lowering give that parameter the
  first stage's parameter type when no context types it; everything else is closure rules.
- `Expr::Instance { callee, type_args, span }` is a turbofish with no argument list,
  `convert::<u8>`: an instantiated generic named as a value. Applied by `|>` or `>>`, it
  becomes the `Expr::Call` carrying the same `type_args`.
- `Expr::Try { operand, span }` (postfix `?`) is a node of its own rather than a `BinaryOp`: it
  has one operand, and its type comes from that operand's success payload while its *failure*
  path is typed by the enclosing function's return type.
- `Expr::Range { start, end, inclusive, span }` is a `.slice` / `.char_slice` argument, whose
  bounds the slice reads off the node, or anywhere else a value of the prelude's `Range`.
  `for`-range loops keep their bounds on `Stmt::ForRange` and never produce it.
- `Expr::TensorIndex { object, indices, span }` is the tensor index `t[i, j]` / `t[1..3, ..]`,
  one `TensorIndexArg` per axis: `Position(Expr)`, `Range { start, end, inclusive, reversed, step }`,
  or `FullAxis`. It is a node of its own rather than a widened `Expr::Index` because no other
  indexable type accepts more than one argument or a range, so the parser can tell the two
  apart with no types: a bracket holding one plain expression stays `Expr::Index` and
  everything else becomes this. `TensorIndexArg::Range` spells its bounds out instead of
  holding an `Expr::Range`, since neither a range nor a bare `..` is a value here. `reversed`
  is `t[(a..b).rev()]`: the same surviving extent, read back to front, so only a backend's
  traversal order depends on it. `step` is `t[(a..b).step(n)]`, which keeps every `n`th element
  and so divides the extent.
- `Type::Slice { element, span }` is `[T]`, the unsized run behind `&[T]` / `&mut [T]`. It shares
  its opening bracket with `Type::Array`, and the `;` (or its absence before `]`) is what the
  parser selects on. Like `Type::DynTrait` it is valid only as a reference referent; semantic
  analysis rejects a bare one.
- `Type::Tensor { element_type, shape, span }` is `Tensor<T, [d0, ...]>`.
  `shape` is a `Vec<TensorDim>`, one axis per dimension: `TensorDim { name, extent }`, where the
  extent is a `TensorExtent::Literal`, the `TensorExtent::Param` naming an extent
  parameter, the `TensorExtent::Splice` of a shape parameter (`..S`, any number of axes; the
  parser writes `Tensor<T, S>` as `[..S]`), `TensorExtent::Expr` for a constant expression
  over those (`D / H`, `N + 1`, `S.count()`, held as the `Expr` the body would parse), or
  `TensorExtent::Dynamic` for a `?` axis (an empty shape is the rank-0 scalar tensor) and
  `name` is the optional dimension name (`[batch: 32]`, never on a splice).
  `TensorExtent` is the tensor counterpart of `ArraySize`, and
  for a reason that holds for all its cases but one: a symbolic extent is resolved by
  monomorphization and never reaches a backend. `Dynamic` is the exception: it has no value to
  resolve, so it survives every stage. A dimension name is frontend-only for a stronger reason: it is checked between two
  shapes and then dropped, so no later pass has to carry it. It is the one type
  node the parser builds from a *name* plus a bracketed shape rather than from a keyword or a
  bracket, and `span` covers the name through the closing `>`.
- `Stmt::ForRange` / `Stmt::ForEach` carry `index: Option<Identifier>`: the position binding of
  `for (i, x) in xs.enumerate()`, a `u64` counting from zero. `.enumerate()` in a head is an
  *arity* on the loop node rather than an adapter expression, so it folds into the loop over any
  head, an array included, and builds no adapter value. Both walkers that bind loop
  variables must bind this one too, or a closure in the body captures it as a free variable.
  `Stmt::ForEach` also carries `pair: bool`: a `(a, b)` head over an item that is no position.
  The parser has bound the item to its own `__destructure_N` name and opened `body` with the two
  declarations that take it apart, so a pass sees ordinary statements and only the checker reads
  the flag, to require a two-element tuple item.
  `Stmt::ForRange` additionally carries `reversed: bool`, the `.rev()` head form: the same
  bounds walked from the last value down to `start`. It is a flag on the range rather than a
  `LoopAdapter` because it reorders the bounds themselves, not the element stream an adapter
  sees, which is also why it sits beneath both `index` and `adapters`. `step: Option<Box<Expr>>` is
  the `.step(n)` head form, directly above `reversed` and beneath the same two.
- The same two nodes carry `adapters: Vec<LoopAdapter>`: the `.map(f)` / `.filter(p)` chain the
  head wore, in source order, each holding a `LoopAdapterKind` and the single `callee` expression.
  They ride on the loop node for the same reason `index` does. Every walker over `Stmt` must
  visit `callee`, which is an
  ordinary expression evaluated once in the scope *enclosing* the loop.
- `Expr::Unsafe { stmts, span }` is structurally identical to `Expr::Block` and lowers like
  one. The distinct node exists for the one rule it carries, which semantic analysis
  enforces: a raw element read or write of a `@kernel` output handle is accepted only inside
  it.
- **`Type::Named` is the catch-all, deliberately.** A bare type-parameter reference, an enum
  annotation, and a newtype annotation are all plain `Type::Named`: later passes resolve the name
  against the generics in scope, the enum table, or the newtype table. Only a generic *application*
  (`Name<T1, ...>`) becomes `Type::Generic`, which serves generic structs and generic enums alike.
- `Expr::Path { type_name, member, span }` is the `TypeName::member` callee of an
  associated-function call. A qualified module path folds its leading segments into the
  `type_name` identifier's `name`; module resolution splits and erases it.
- `Type::ImplTrait` survives parsing **only in return position**. In argument position the
  parser rewrites it into a fresh trait-bounded `GenericParam`, so downstream slices see an
  ordinary generic. Its `assoc_bindings` carry the `impl Trait<Assoc = T>` constraint through
  that rewrite, which is why the node holds the same binding list a `TraitBound` does.
  `Type::DynTrait` always survives; semantic analysis resolves it to a
  trait-object type and rejects it outside a reference. Its `assoc_bindings` carry the
  `dyn Trait<Assoc = T>` form, the same list a `TraitBound` holds.

### Fields that encode a cross-slice contract
- **Named arguments.** `Parameter.label: ParamLabel` is `Implicit` for the ordinary `name: T`,
  `External(label)` for `external internal: T` (the caller must write the label), `Suppressed`
  for `_ internal: T` (the caller must not). `Expr::Call.arg_labels: CallLabels`
  sits beside `args`: `names` holds one entry per argument, or none when the call named none.
  The labels are a **sibling** of `args` rather than a wrapper around each argument, so every
  pass keeps reading `args` as the positional `Vec<Expr>` it always was. `argument-binding`
  empties them on a function call. A method call keeps them until the type checker knows the
  receiver's type; the checker then `record`s the call's positional form in the shared
  `bound` cell, and `Expr::resolved()` follows it. The cell is an `Rc`, so a clone the checker
  makes of a call shares the record with the original lowering reads; `detach` gives a copy a
  record of its own. A form the checker built is marked `CallLabels::positional()` so it is
  never bound twice.
- **Attributes.** `attributes: Vec<Attribute>` on `FunctionDef`, `StructDef`, `MethodDef` and
  `ConstDef`; a constant's is where its `@allow` lives.
- **Visibility.** `exported: bool` on `FunctionDef`, `StructDef`, `EnumDef`, `TraitDef`,
  `ConstDef`, `NewtypeDef`, and `FieldDef`: `false` is the private default, set from a leading
  `export`. An enum struct-variant's `FieldDef` is always `exported: true`: a variant is reached
  through a pattern naming its enum, so its fields carry no visibility of their own.
- **Provenance.** `module: ModuleId` (a `u32`) on `FunctionDef`, `StructDef`, `ImplDef`, and
  `ConstDef`: the file a declaration was loaded from, stamped by module resolution and `0` for
  everything the parser produces alone. The merge is flat, so this stamp is the only surviving
  trace of which file a declaration came from, and it exists because field visibility needs the
  receiver's type and is therefore checked by `semantic-analysis`, which has nothing else to
  read it from. `ImplDef` carries `module` but no `exported`: an `impl` declares no name.
  `PRELUDE_MODULE` (`ModuleId::MAX`) is the id the implicit prelude's own declarations carry. It
  lives here rather than in the driver because two slices read it: the driver stamps it, and the
  type checker gates the intrinsics the prelude's bodies are written against on it.
- **Generic methods.** `MethodDef` carries its own `generics`, `lifetimes` and
  `where_predicates`, the same three a `FunctionDef` does, declared after the method's name and
  on top of its impl's. `TraitMethod` carries the same three.
- **Lifetimes.** `lifetimes: Vec<Identifier>` on `FunctionDef` / `StructDef` / `EnumDef` /
  `ImplDef` / `MethodDef` and `lifetime: Option<Identifier>` on `Type::Reference` are kept apart
  from `generics` because lifetimes are a distinct namespace and do not drive monomorphization.
  Both are validated and then erased: a reference type's identity does not depend on its
  lifetime. A lifetime argument in a type application (`View<'a>`) is kept in
  `Type::Generic::lifetimes` (and an `impl` header's in `ImplDef::type_lifetimes`), apart from
  the type and const arguments, so the checker can count it against the declaration. An
  application of lifetimes only is a `Type::Generic` with empty `args`, which stands for the
  named type.
  `MethodDef::return_lifetimes` counts the names its return type wrote, which is what tells an
  elided lifetime, and so a result borrowing `self`, from one the `impl` declares.
- **Attributes.** `Attribute { name, args, named, span }` on `FunctionDef` / `MethodDef` /
  `StructDef`: `args` are the bare identifiers (`@derive(Copy, Clone)`), `named` the
  `AttributeNamedArg { label, value: Expr, span }` pairs (`@grad(wrt: [w, self.head.w])`). A
  value is an ordinary expression; which shapes mean anything is the reading pass's rule.
  The parser accepts any name. Semantic analysis holds the fixed set some pass acts on
  (`@derive`, `@allow(...)`, `@grad`, `@gpu`, `@kernel`, ...) and rejects every other, so a
  misspelled attribute is an error rather than a silent no-op.
- **Size and const generics.** `GenericParamKind` (`Type` / `Extent` / `Shape` / `Const`) on
  `GenericParam`: `Extent` is a bare name the parser found sizing something (a `u64`), `Shape`
  one it found standing for a whole shape or spliced into one,
  `Const` a written `const NAME: T` that sizes nothing, `ArraySize`
  (`Literal` / `Const`) on `Type::Array`, `TensorExtent` (`Literal` / `Param` / `Splice` /
  `Expr` / `Dynamic`) inside each `TensorDim` of `Type::Tensor.shape`, `GenericArg` (`Type` / `Const` /
  `Shape`, a written `[2, 3]` for a shape parameter) in `Type::Generic.args`,
  `Expr::Call.type_args` for turbofish, and `where_predicates` on
  `FunctionDef` / `StructDef` / `ImplDef`.

### Method receivers
`TraitDef.supertraits` is the `: A + B` list, `TraitBound`s as a generic parameter's bounds are.

`ImplDef` holds an optional `trait_name`: `Some` for a trait implementation (`impl Drop for T`),
`None` for an inherent block, with the trait's written type arguments in `trait_args` (the
`<&M>` of `impl Add<&M> for M`, empty when none), plus `assoc_types: Vec<(Identifier, Type)>` for `type Name = T`
bindings: the operator traits' `type Output = T`, and the answer to whatever a user trait's
`TraitDef.assoc_types: Vec<Identifier>` declares. The two sides sit on different nodes because a
declaration carries a name only. `inherited_assoc` has the same shape and holds what a subtrait
impl inherits from the same type's supertrait impls; the parser leaves it empty and module
resolution fills it. `GenericParam.bounds: Vec<TraitBound>` is the third place the
same `(name, type)` binding shape appears: a bound constrains an associated type
(`T: Channel<Sample = i32>`) exactly as an impl answers it. An associated type is named in a
signature as
`Type::Named("Self::Item")`: the qualifier rides in the name exactly as a module prefix does, and
only the type checker, which is the first pass that knows the implementing type, resolves it. Each
`MethodDef` holds an `Option<SelfParam>` distinguishing associated functions (`None`) from
instance methods (`Some`).

All three `SelfParam` variants reach codegen: `Ref` (`&self`) passes the struct by value;
`RefMut` (`&mut self`) passes it by pointer and carries an exclusive-borrow rule at the call
site; `Owned` (`self`) also passes by value but consumes the receiver, so the call site records
a move of it and the callee owns what it was handed.

### Interpolated strings
`Expr::InterpString { parts, span }` with `InterpPart::{Text, Formatted}`. A `Formatted` hole
carries an already-parsed `Expr` plus an optional `FormatSpec`, so consumers see ordinary typed
expressions rather than raw text to re-parse.
