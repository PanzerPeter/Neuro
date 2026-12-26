# neuro-hir

## Purpose
Provide the typed High-Level IR node definitions: the stable, backend-agnostic contract between the frontend (parser + type checker) and every backend (`llvm-backend`, `mlir-backend`).

## Entry Point
- Type: Library (no entry function: pure data)
- Public surface: everything `src/lib.rs` re-exports: the `Hir*` nodes, `AxisNames`, `MapView`, and
  pure functions over them (`static_shape`, `extent_display`, `HirType::referent`,
  `HirTarget::{has_gpu_body, requires_gpu, outlined}`, `HirPlace::{to_expr, ty}`)
- `REDUCE_LANES` and `SHORT_LANES`: the lane widths that fix a float reduction's order for every
  backend (a long run's lanes, then 32 lanes and a halving tree), so host and GPU fold a sum
  identically
- `CALLER_LOCATION_PARAM`: a `@track_caller` function's hidden trailing `string` parameter.
  Lowering adds the parameter; a call in HIR carries only the visible arguments, and the backend
  supplies the location

## Shared Kernel
- shared-types: `Span`, `Literal`, `FormatSpec` embedded in HIR nodes
- ast-types: `BinaryOp` / `UnaryOp` reused unchanged

## Notes
`hir-lowering` produces these types and the backends consume them. The definitions carry their own
fields; this file holds what a backend author cannot read off them.

### What is guaranteed by the time HIR exists
- Every expression carries a resolved `HirType`. There is no `Unknown` and no generic: every
  template is already monomorphized.
- `Paren` is gone, names are plain `String`s, and frontend-only attributes are consumed.
- Destructuring, compound assignment (tensors excepted), exhaustiveness and escape rules are
  settled. A `val-else` block is known to diverge, so a backend may end it with `unreachable`.

### Types
- **FP8** (`F8E4M3`, `F8E5M2`) is storage only: conversions, `==` / `!=` and data movement. An FP8
  `@` or `einsum` is already typed `f32`.
- **Tensor extents** are `Option<usize>`; `None` is a `?` axis. The frontend refuses every
  operation whose buffer size it could not derive.
- **`AxisNames`' `PartialEq` is deliberately trivial**: a named and an unnamed shape are one type.
  Names serve only shape calls that name axes. No backend reads them.
- **`DynObject` and `Slice` are valid only behind a `Reference`**, which backends lower to a fat
  pointer (`{ data, vtable }`, `{ buffer, i64 len }`) held by value, `&mut` included. A
  `DynObject`'s `assoc` changes no layout.
- **`Newtype`** carries its inner type and is erased by backends. No item declares it.
- **`Collection { StringBuilder }`** has no type arguments.

### Places
`HirStmt::Assign` is the only store. Each `HirPlace` variant carries the type of the location, and
its base is an `HirExpr`, for the reason `ast-types/CONTEXT.md` records. `to_expr` lets a backend
reach the storage through its read path. `HirStmt::TensorCompoundAssign` is the one compound form
left: an owned `value` is consumed, a borrowed one read.

### Tensor nodes
**Who consumes an operand is the contract that matters:**

| Node | Operands |
|---|---|
| `TensorShapeCast`, `TensorDetach` | consume an owned receiver, whose buffer moves into the result; a permuting cast may instead read a `&Tensor` |
| `Binary`, `Unary`, `Cast`, `TensorSelect` | an owned tensor is consumed, a borrowed one read |
| `TensorReduce`, `TensorSort`, `TensorJoin`, `TensorGather`, `TensorEinsum`, `TensorApply`, `Math` | read; the result is a fresh buffer or a scalar |

- `TensorIndex`: the node's own `ty` says whether an element or a tensor results. `reversed`
  changes traversal only; `step` divides the extent, rounding up. `HirTensorAxis::From` keeps a
  dynamic axis from `start` on. `Flat` is a row-major offset with no bounds check, the only axis of its
  index, and only the derivative transform emits it, for an offset its own loop keeps in range.
- `TensorShapeCast::permutation`: `order[d]` is the receiver axis that result axis `d` came from.
  `None` is pure metadata over the same buffer.
- `TensorReduce` with `keep: true` is spelled as a reduction under an order-preserving cast.
  `Any` / `All` / `Count` are whole-tensor only, `ArgMax` / `ArgMin` along an axis only.
- `TensorEinsum` interns each letter to an index into `extents`. A letter absent from `output` is
  contracted; one repeated within an operand walks its diagonal.
- `TensorJoin::new_axis` is true for `stack`. `.split_at` has no node: it is two `TensorIndex`.
- `TensorRandom`: element `i` takes the Philox block at the generator's position plus `i`.
- `Math` serves a scalar and a tensor; its `ty` tells which. `Clamp` is `min(max(x, lo), hi)`: NaN
  propagates and the answer is `hi` where `lo > hi`. `Sign` is emitted only by the derivative
  transform and is 0 at either zero.
- `TensorDetach` exists so the derivative transform can stop a gradient at it.

### GPU targets
- `Gpu` has a kernel only. `GpuOrHost` (`@gpu(fallback: true)`) must get a kernel and a host copy,
  picked at startup. `Kernel { threads }` is padded with 1s to three axes.
- `GridPosition` and `KernelPartition` appear only in kernel bodies, so the LLVM backend's arms
  for them are internal errors.
- `FollowsOperands` and `HostOperation` mark a function lowering outlined from one tensor
  operation. The first, in a program that moves a tensor to a device, picks GPU or host per call
  from where the operands live; the second always runs on the host. `has_gpu_body` answers `false`
  for both, since lacking a GPU body is no error for them.

### Other nodes
- **`HirItem::Trait` exists only to fix the vtable layout**: the trait's methods in declaration
  order, then each supertrait's, then one entry per trait in `supertraits` holding that trait's
  table. Static traits are erased.
- **`DynCoerce` and `SliceCoerce` are the only implicit conversions.** `value.ty` names the
  concrete source. `DynCoerce` from a `&dyn Sub` is an upcast: it keeps the data pointer and loads
  the supertrait's table from the subtrait's.
- **Closures** are lifted items whose implicit first parameter is the environment pointer. A
  `borrowed` capture has type `&mut T`, and the lifted body already reads it as `*name`. The call
  mode is a frontend fact and is not here.
- **Match arms** hold leaf tests, so no pattern logic reaches a backend. `All` must stop at its
  first failure. `HirMatchBinding::paths` has one path per alternative; an empty path is the whole
  scrutinee. An exclusive range is already inclusive.
- **`ValElse` is a statement** because its bindings stay live in the enclosing scope.
  `else_binding` is `None` for an `Option`.
- **`Loop` is the only loop expression**; in statement position it is an `HirStmt::Expr` typed
  `void`. Loop-head adapters are fields on the loop. Under `reversed`, an `index` still counts up.
  A `MapView` head never consumes the map, and binds a shared borrow.
- **`Pool`** survives lowering because the region is the node: the backend needs its boundary.
  `routed` names bindings a store in the body moves whole, so a `val` of that name is built with
  the arena off.
- **`EnumConstruct`** covers unit, tuple and struct variants, payload in declared field order.
- **`HirImpl`**: `type_name` prefixes the mangled symbol, `self_type` is the receiver. It may be an
  enum, so never assume `HirType::Struct(type_name)`.
- **Collection methods have no node**: each is a `Call` on a `FieldAccess` whose `ty` holds the
  result type.
- **`HirStruct::written_name`** is what a program may see (`@derive(Debug)`). `name` is the key and
  is mangled for a generic instance.
- **Interpolation holes** always carry a `FormatSpec`; an unwritten one is the default.
