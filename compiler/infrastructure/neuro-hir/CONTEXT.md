# neuro-hir

## Purpose
Provide the typed High-Level IR node definitions: the stable, backend-agnostic contract between the frontend (parser + type checker) and every backend (`llvm-backend`, `mlir-backend`).

## Entry Point
- Type: Library (no entry function: pure data)
- Public types: `HirProgram`, `HirItem`, `HirFunction`, `HirTarget`, `HirParam`, `HirStruct`, `HirField`,
  `HirEnum`, `HirEnumVariant`, `HirEnumField`, `HirImpl`, `HirMethod`, `HirSelfParam`, `HirConst`,
  `HirTrait`, `HirClosure`, `HirCapture`, `HirStmt`, `HirPlace`, `HirExpr`, `HirExprKind`,
  `HirFieldInit`, `HirGridIndex`, `HirInterpPart`, `HirMatchArm`, `HirMatchBinding`,
  `HirMatchTest`, `HirPatternStep`, `HirMathOp`, `HirReduceOp`, `HirSortKind`, `HirSquareKind`, `HirTensorApply`, `HirTensorAxis`,
  `HirType`, `HirCollectionKind`, `AxisNames`, `MapView`
- Pure functions over those types: `static_shape`, `extent_display`,
  `HirTarget::{has_gpu_body, requires_gpu, outlined}`, `HirType::referent`,
  `HirPlace::{to_expr, ty}`, `HirCollectionKind::{name, arity, mangle_tag}`,
  `AxisNames::{position_of, declared}`
- Constants: `REDUCE_LANES` and `SHORT_LANES`, the lane widths that fix a float reduction's
  order for every backend (a long run's lanes, then 32 lanes and a halving tree), so the host
  and a GPU fold a sum identically
- Constant: `CALLER_LOCATION_PARAM`, the name of a `@track_caller` function's hidden trailing
  `string` parameter. Lowering adds the parameter; a call in HIR carries only the visible
  arguments, and the backend supplies the location

## Shared Kernel
- shared-types: `Span`, `Literal`, `FormatSpec` embedded in HIR nodes
- ast-types: `BinaryOp` / `UnaryOp` reused unchanged (pure data enums, identical between
  surface and IR; reused rather than duplicated-plus-converted)

## Notes
This crate defines the HIR **types only**. AST → HIR lowering (`hir-lowering`) produces them and
the backends consume them; neither belongs here.

The HIR mirrors the surface AST one-to-one in structure, with two defining differences that make
it the *typed* contract:

1. **Every expression carries its resolved type.** `HirExpr` is `{ kind, ty, span }` and `ty` is
   a fully resolved `HirType`. `HirType` has **no `Unknown` variant**. Reaching the HIR implies
   the program type-checked. Its variant set mirrors what the semantic analyzer produces,
   with no generic variant: `hir-lowering` monomorphizes every template first (see below).
   `HirType::F8E4M3` and `HirType::F8E5M2` are the FP8 storage formats: the frontend lets
   through only conversions, `==` / `!=` and data movement on them, and an FP8 `@` or `einsum`
   is already typed `f32`, so a backend stores one as its byte and converts it.
   `HirType::Tensor { element, shape, names }` carries `Tensor<T, [d0, ...]>`. An axis's
   extent is `Option<usize>`, and `None` is the `?` of a dynamic shape: a backend may
   move, store and release such a tensor, since a value is a DLPack handle, but every
   operation that would compute a buffer size or a stride from the extent is refused by the
   frontend before lowering. `static_shape` builds an all-static shape from extents and
   `extent_display` spells one axis (`?` for the dynamic one).
   `names` is the dimension name at each axis, wrapped in `AxisNames`,
   whose `PartialEq` is deliberately trivial: the language makes a named shape and an unnamed
   one the same type and compares a name only where both sides supply one, so derived equality
   would be stricter than the language's. It exists for one consumer, the shape-manipulation
   calls that resolve `image.permute([height, width, channels])` against the receiver's own
   shape; no backend reads it.
   The four construction kinds beside it are the only ways to produce one: `TensorLiteral`
   (elements already flattened row-major), `TensorFill`, `TensorSquare`, `TensorRandom`.
   `TensorRandom { rng, distribution, first, second, dims }` draws from the `&mut Rng` that
   `rng` evaluates to: `HirDistribution::Normal` (mean, standard deviation) or `Uniform` (low,
   high). Element `i` takes the Philox block at the generator's position plus `i`.
   `TensorSquare { kind, dims }` is a square rank-2 tensor whose element at `(i, j)` depends on
   `i` and `j` alone: `HirSquareKind::Identity` (`i == j`) and the masks `LowerTriangle`
   (`i >= j`) and `UpperTriangle` (`i <= j`), the diagonal included in both.
   A fill and a square stay separate nodes rather than expanding to elements,
   so a large tensor is one node and one loop instead of one node per element.
   `HirExprKind::TensorIndex { object, axes }` reads one back: `HirTensorAxis::Position(expr)`
   drops its axis and `HirTensorAxis::Range { start, end, reversed, step }` keeps it (`reversed`
   is `.rev()`, which changes the traversal order and not the extent; `step`, at least 1, keeps
   every `step`th element of that walk, so the extent is `(end - start).div_ceil(step)`), and the expression's own
   `ty` is what says which happened: an element type when every axis was a position, a
   `HirType::Tensor` of the survivors otherwise. A `..` full static axis has no variant of its own:
   the checker resolved it to the range over the whole extent. `HirTensorAxis::From { start }`
   keeps a dynamic axis from `start` on, at its run-time extent less `start` (`start` 0 is `..`
   over that axis); `.split_at` on a dynamic axis builds its second half from it.
   `HirExprKind::TensorShapeCast { receiver, permutation }` is `.t()` / `.reshape(...)` /
   `.permute(...)` / `.flatten(...)`: the result shape is the expression's own type, the
   receiver's is on `receiver.ty`. An owned receiver is consumed, so one buffer moves into the
   result; a `&Tensor` receiver appears only on a permuting cast, which reads it. `permutation` is `Some(order)` only when the element order changes, and then
   `order[d]` is the receiver axis result axis `d` came from; `None` is the order-preserving
   case, which is pure metadata over the same buffer.
   `HirExprKind::TensorDetach { receiver }` is `.detach()`: the same buffer, consumed and
   handed on with empty derivative slots, exactly what a backend does for an order-preserving
   shape cast. It is a node of its own only so the derivative transform can stop a gradient
   at it.
   `HirExprKind::TensorReduce { receiver, op, axis }` is the reduction beside them:
   `HirReduceOp::{Sum, Mean, Max, Min, Any, All, Count, ArgMax, ArgMin}` says which fold (`Any`,
   `All` and `Count` only on a `bool` tensor, whole-tensor only, answering `bool`, `bool` and
   `u64`; `ArgMax` / `ArgMin` along an axis only, answering `i32` positions), `axis` is `None` for a
   whole-tensor reduction (whose `ty` is the element type) and `Some(k)` for one along an
   axis (whose `ty` is the tensor of the surviving axes, names kept). It READS the
   receiver where a shape cast consumes it: the result is a scalar or a fresh, smaller
   buffer, so the tensor it summarises stays alive. The four folds are one node because
   they differ only in the element operation, never in the traversal. A reduction that keeps
   its axis (`keep: true`) is this node under an order-preserving `TensorShapeCast` that puts
   the axis back at extent 1.
   `HirExprKind::Cast { value }` serves a tensor as `Math` does: with tensor types on both
   sides it is `.cast::<U>()`, each element converted as `as` converts a scalar, its operand
   taken as an operator takes one.
   `HirExprKind::TensorSelect { mask, on_true, on_false }` is `mask.select(a, b)`: the mask is a
   `bool` tensor, the other two tensors or scalars of one element type, and all three broadcast
   to the node's own `ty`. Each operand is taken as an operator takes it, an owned tensor consumed
   and a borrowed one read. A comparison and `&` / `|` / `^` / `~` on masks need no node of their
   own: they are `Binary` and `Unary` whose `ty` is a `Tensor<bool, S>`.
   `HirExprKind::TensorSort { receiver, kind, axis, descending }` is the order-based
   selection beside it: `HirSortKind::{Values, Indices, TopK(k)}` says what is written out of
   the ordering, `axis` is always a resolved axis index (the last one when the call named
   none) and `descending` is a compile-time choice, the comparator having to be picked before
   any element is read. Its `ty` is the receiver's shape for `Values`, that shape at `I32`
   for `Indices`, and the `Tuple` of both at a `k`-long selected axis for `TopK`. It READS the
   receiver like the reduction does: the result is freshly allocated. The three are one node
   because they compute the same per-axis ordering and differ only in what they write.
   `HirExprKind::TensorJoin { parts, axis, new_axis }` is `Tensor::concat` (`new_axis` false:
   the parts meet along an existing axis of the result) and `Tensor::stack` (`new_axis` true:
   each part fills one position of a new axis, so it has the result's shape without `axis`).
   `axis` is a resolved index into the result. Every part is READ and the result is a fresh
   buffer. `.split_at` has no node: lowering turns it into a pair of `TensorIndex` slices.
   `HirExprKind::TensorGather { object, indices, axis }` is `.gather`: `indices` is an `i32`
   tensor and the result is `object`'s shape with `axis` replaced by the indices' whole shape.
   Both operands are READ; each index is checked against the axis where it is read.
   `HirExprKind::TensorEinsum { operands, inputs, output, extents }` is the Einstein-notation
   contraction beside them, and the one tensor node with no single receiver. The subscript
   string does not survive lowering: each letter is interned to an index into `extents`, which
   holds the extent that letter is bound to, so `inputs[n][d]` is the letter of operand `n`'s
   axis `d` and `output[k]` the letter of result axis `k`. A letter absent from `output` is
   contracted over, and a letter repeated WITHIN one operand walks that operand's diagonal,
   which is what makes `"ii->"` a trace. Its `ty` is the element type when `output` is empty
   and the tensor of the output letters' extents otherwise (unnamed axes: a subscript letter
   is not a dimension name). It READS every operand like the reduction does, so a backend
   needs the three index tables and no knowledge of the notation.
   `HirExprKind::TensorApply { kind, receiver, operand, callee }` is the functional traversal
   family `.map` / `.zip` / `.reduce`, one node because they are one walk: a single counted
   pass over the flat buffer calling `callee` once per element. `operand` carries `.zip`'s
   second tensor or `.reduce`'s seed and is `None` for `.map`; a `.zip`'s operand has the
   receiver's extents, checked before lowering, so one index walks both buffers. Its `ty` is
   the receiver's shape over the callee's return type for the first two and the seed's type
   for `.reduce`: a scalar, the way the whole-tensor reductions answer one. It READS every
   operand like the reduction does.
   `HirExprKind::Math { op, operand, args }` is elementwise math (`HirMathOp`: `.exp()`,
   `.log()`, `.sqrt()`, `.tanh()`, `.sin()`, `.cos()`, `.erf()`, `.abs()`, `.pow(p)`,
   `.clamp(lo, hi)`), one node for a scalar and a tensor operand: its `ty` is the operand's value
   type either way, so a backend reads the scalar or per-element form off it. `args` are scalars
   of the element type: `Pow`'s exponent, `Clamp`'s `lo` and `hi`, and none for the rest.
   `Clamp` is `min(max(x, lo), hi)` with NaN propagating and `hi` where `lo > hi`. `HirMathOp::Sign` has no method: it is the derivative of `Abs`, which only the
   derivative transform emits, and it is 0 at either zero. `HirMathOp::IsNan` is a tensor's
   `.is_nan()`, its `ty` a `bool` tensor of the operand's shape; a scalar's stays a method call.
   A tensor operand is READ.
   `HirStmt::TensorCompoundAssign { place, op, value, ty, span }` is the in-place update
   beside them: `ty` is the target's tensor type and `value` is either that same type or a
   reference to it, an owned operand being consumed by the update and a borrowed one only
   read. Every other compound assignment is desugared to `HirStmt::Assign` over a binary
   expression during lowering, so a backend that ignores this variant loses tensors and
   nothing else.
**One assignment statement, over a place.** `HirStmt::Assign { place, value, span }` is the only
store, and `HirPlace` mirrors `ast_types::Place`: a binding, a struct field, a tuple element, an
element, a tensor coordinate, or a referent. Each variant carries the type of the LOCATION, which is the type a
stored value must have, and the base of each projecting form is an `HirExpr` rather than a nested
`HirPlace`, for the reason `ast-types/CONTEXT.md` records. `HirPlace::to_expr(span)` rebuilds the
read expression, which is how a backend that already lowers a read of that shape reaches the same
storage without a second resolver.

2. **Syntactic noise is normalized away.** The AST's `Expr::Paren` is dropped (tree structure
   already encodes grouping) and identifiers are resolved to their `String` name, with the source
   span on the enclosing node.

Nothing frontend-only survives into the HIR: lint-suppression attributes such as `@allow` are
consumed before lowering. Backend attributes (`@grad`, `@gpu`) belong here when the features that
need them land, and not before. `@gpu` is `HirFunction::target`: `Gpu` for bare `@gpu`,
`GpuOrHost` for `@gpu(fallback: true)`, whose backends must emit a kernel and a host copy and
pick one at startup. `@kernel(threads: [...])` is `Kernel { threads }`, the block shape padded
with 1s to three axes; its body reads `thread_id.x` / `block_id.y` as
`HirExprKind::GridPosition { of, axis }`, and `out.partition(|base, slice| { ... })` is
`HirExprKind::KernelPartition { out, base, slice, body }`, the closure inlined with its two
parameters as locals. No host body contains either node, so the LLVM backend's arms for them are
internal errors. `.flat(i)` has no node: lowering spells it as a `TensorIndex`.
`FollowsOperands` and `HostOperation` are no attributes: each marks a function lowering outlined
from one tensor operation (`outlined()` answers for both). A `FollowsOperands` one, in a program
that moves a tensor to a device, has backends pick the GPU or the host body per call from where
its tensor operands live; a `HostOperation` one, in a program that moves none, runs on the host
always. `has_gpu_body` answers `false` for both, since a GPU body is optional and never an error
to lack.

### Nodes that carry a deliberate design decision

**Generics do not exist here.** `hir-lowering` monomorphizes every template into concrete items,
so there is no generic node to define.

**Traits are erased except for one thing.** `HirItem::Trait(HirTrait { name, methods, supertraits, span })`
exists ONLY to give dynamic dispatch a canonical vtable layout: the method slots in the trait's
declaration order, then each supertrait's, and after them one entry per trait in `supertraits`
(the whole supertrait closure, nearest first) holding that trait's table for the same type.
Static-dispatch traits are fully erased. `HirType::DynObject(name, assoc)` is valid only as a
`HirType::Reference` referent (backends lower `&dyn T` to a `{ data ptr, vtable ptr }` fat
pointer); `assoc` is what the `dyn Trait<Assoc = T>` form binds, sorted by name, and changes no
layout. `HirExprKind::DynCoerce { value }` is the unsizing to a trait-object reference: from a
`&T`, `value.ty` names the concrete type that selects the vtable; from a `&dyn Sub` it is the
upcast to a supertrait's object, which keeps the data pointer and loads the supertrait's table
from the subtrait's.

**Slices are the second unsized type, and the second coercion.** `HirType::Slice(Box<HirType>)`
is `[T]`; like `DynObject` it is valid only as a `HirType::Reference` referent, which backends
lower to a `{ buffer ptr, i64 len }` fat pointer held by value (for `&mut [T]` as well, since a
write goes to the buffer the pointer names rather than to the pair).
`HirExprKind::SliceCoerce { value }` is the `&[T; N]` / `&Vec<T>` → `&[T]` unsizing: `value.ty`
names the container the length comes from, the node's `ty` is the slice reference. It mirrors
`DynCoerce` deliberately: these two are the language's only implicit conversions, and
`hir-lowering` applies both at one site.

**Closures are lifted items.** `HirItem::Closure(HirClosure { name, captures, params,
return_type, body, span })` is one lifted item per closure literal, whose first (implicit)
parameter at codegen is the captured-environment pointer. `HirExprKind::Closure { name,
captures }` is the value referencing it, listing the enclosing variables in capture-layout
order (`HirCapture { name, ty, borrowed }`). A `borrowed` capture's `ty` is `&mut T` and the value
site stores `&name`; the lifted body already reads it as `*name`, so a backend treats it as one
more reference-typed capture. Any other capture stores the value: a copy, or, for a type that owns
something, the value a `move` closure takes over. The value's `ty` is the ordinary
`HirType::Function { params, ret }`: the call mode is a frontend fact no backend needs.

**Match arms are fully resolved, so backends need no pattern logic.** `HirExprKind::Match
{ scrutinee, arms }` carries `HirMatchArm { tests, bindings, guard, body }`.
`HirMatchTest::{Wildcard, Never, Tag, IntEq, IntRange, SliceLen, StrEq}` are the leaf tests (an exclusive
`a..b` is pre-normalized to `a..=b-1`). `All` is a conjunction a backend must stop at the first
failure of, and `Part { step, test }` applies a test to the part of the value one
`HirPatternStep::{EnumPayload, Element, Rest, Deref, Field}` reaches (`Field` is a tuple's or
struct's field by declaration index). `tests` holds the arm's
alternatives. `HirMatchBinding { name, ty, paths }` has one path of steps per alternative, an empty
path being the whole scrutinee, so an arm's names and types are stated once and the alternatives
cannot disagree. No exhaustiveness reasoning reaches a backend.

**`val-else` is a statement, not a `Match` variant.** `HirStmt::ValElse { scrutinee, test,
bindings, else_binding, else_block, span }` reuses `HirMatchTest` / `HirMatchBinding` verbatim
rather than growing a parallel vocabulary. It is a statement because its `bindings` belong to
the ENCLOSING scope and stay live for every following statement, where a `Match` arm's bindings
die with the arm. `else_binding` is scoped to `else_block` alone and is `None` for `Option`
(whose failure variant has no payload) and for the omitted / `|_|` forms. The frontend
guarantees `else_block` diverges, so a backend may terminate it with `unreachable`.

**One loop node.** `HirExprKind::Loop` is the only loop; a statement-position loop is a
`HirStmt::Expr` wrapping it, typed `void`. Two shapes for one construct is what let a tail
`loop` be silently compiled as a discarded value.

**A pool block survives lowering.** `HirExprKind::Pool { label, stmts, routed }` is the arena block,
typed `void` whatever its body ends with. It is not desugared to a plain block because the
region is the node: the backend needs the boundary to know which allocations it emits come
from the arena and where the bulk release goes. `label` reaches the HIR for symmetry with the
AST and is not read by any backend; the escape rules it names are already enforced by then.
`routed` names the bindings a store in the body moves whole, so a backend builds a `val` of one
of those names with the arena off: the checker lets such a `val` leave the block.

**Enumerated loops are an option on the loop, not an adapter.** `HirStmt::ForRange` and
`HirStmt::ForEach` carry `index: Option<String>`, the `u64` position binding of
`for (i, x) in xs.enumerate()`. There is no iterator value in the HIR for an adapter to wrap, and
a counted loop already computes the position it would yield. `HirStmt::ForRange` carries
`reversed: bool` for the same reason: `.rev()` reorders the bounds a counted loop already holds.
An enumerated reversed loop counts its position up while its binding counts down. `step:
Option<Box<HirExpr>>` is `.step(n)`, a positive stride of the range's own type evaluated once.
`HirStmt::ForEach` carries `reversed: bool` too, the `for x in v.rev()` head over an array or a
`Vec` held by value: the same counted walk, reading element `len - 1 - i`.
`HirStmt::ForEach::view: Option<MapView>` is the `m.keys()` / `m.values()` head form over a map:
`iterable` is the map, never consumed, and the binding a shared borrow of the named half.

**Enums normalize three construction forms to one.** `HirType::Enum(String)` is nominal;
`HirExprKind::EnumConstruct { enum_name, variant, tag, payload }` is what unit, tuple, and
struct-variant syntax all become: payload in declared field order, `tag` the variant's
declaration index.

**An impl names its receiver type.** `HirImpl` carries `type_name`, the prefix of every
method's mangled symbol (`Shape__area`), and `self_type`, the receiver as a `HirType`. The
target may be a struct or an enum, and a backend building the `self` parameter reads
`self_type` rather than assuming `HirType::Struct(type_name)`.

**Newtypes produce no item.** `HirType::Newtype { name, inner }` carries its resolved inner type
and the transparent `HirExprKind::NewtypeConstruct { name, value }` / `NewtypeAccess { object }`
lower straight through, so backends erase the wrapper entirely.

**Collections are a type, not a family of nodes.** `HirType::Collection { kind, args }` with
`HirCollectionKind::{Vec, HashMap, BTreeMap, StringBuilder}` (Display renders `Vec<i32>`), plus
`HirExprKind::CollectionNew { capacity }`: the typed mirror of `Vec::new()` and its siblings,
whose `ty` is the collection being built, with `capacity` set for `Vec::with_capacity(n)`. Collection *methods* need no node: they reach backends as an
ordinary `Call` with a `FieldAccess` callee whose `ty` carries the call's resolved result (the
`Option<T>` or `Option<&T>` a reader returns).

`StringBuilder` is the one **nullary** kind: its buffer is a byte run, so it carries no type
arguments and needs no new `HirType` variant: `Collection { kind: StringBuilder, args: [] }` is the
whole representation. `HirCollectionKind::arity()` (0/1/2) and `mangle_tag()` serve that;
`StringBuilder`'s tag is the short `strbuf`.

**Tuples and array rests** are the typed mirrors of their AST nodes: `HirType::Tuple(Vec<HirType>)`
(Display `(T1, T2, ...)`) with `HirExprKind::TupleLiteral` / `TupleIndex`, and
`HirExprKind::ArrayRest { array, start }` whose `ty` carries the resolved `[T; N - start]`
remainder. Tuple, struct, and array *destructuring* carry no HIR node: the parser desugars them.

**Interpolated strings carry a uniform hole shape.** `HirExprKind::InterpString { parts }` with
`HirInterpPart::{Text, Formatted}`; a hole written without a spec carries `FormatSpec::default()`,
so a backend sees one shape for every hole rather than two.

**A struct carries the name it was written under.** `HirStruct` has both `name` (the key every
`HirType::Struct` refers to it by) and `written_name`, which differs only for a monomorphized
generic instance, whose key is mangled (`Wrapper$g_i32`). The mangled key appears in no source
text, so anything a program can *see* (the `@derive(Debug)` rendering above all) uses the
written name. A backend cannot recover it from the key: the template is not emitted.
