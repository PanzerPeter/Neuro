# semantic-analysis

## Purpose
Validate the type correctness and scope rules of a parsed Neuro program before code generation.

## Entry Point
- Type: Library function
- `type_check_program(items, enclosing)`: `items: &[Item]` and `enclosing: &[Option<ModuleId>]`,
  the module each inline block is written in, which decides the private fields a block may reach.
  `type_check(items)` is the same with no nesting.
- Output: `Result<Vec<Warning>, Vec<TypeError>>`. Warnings are dropped when errors are present. A
  `WarningCode` names its lint, the one name it prints and `@allow(...)` accepts.

## Shared Kernel
- ast-types: read-only traversal of `Item` / `Expr` / `Stmt` nodes (three records are written back:
  `ClosureCapture`, `CallLabels::bound` and the call forms built from it)
- shared-types: `Span` embedded in every `TypeError`, `FormatSpec` for interpolation holes

`syntax-parsing` is `[dev-dependencies]` only (integration tests), never production.

## Notes
Fail-slow: every type error is collected in one pass. `hir-lowering` repeats many of these typing
rules by design, so a rule changed here is changed there too.

### Pass order
The full ordering is in `docs/compiler/components/semantic-analysis.md`. What breaks if it moves:
- **`check_reserved_names` runs first, before anything mangles.** `__` separates receiver and method in
  the function table and the backend splits symbols on it, so a user name holding one could forge
  another item's symbol.
- **Names are reserved before contents are resolved**, for enums, structs, newtypes and traits, so
  declarations may refer to later ones. Recursion checks (`reject_recursive_*`, `CyclicNewtype`,
  `SupertraitCycle`) then cut every cycle, because each later walk assumes it ends.
- **`register_copy_impls` runs before anything reads `Copy`.** A generic struct answers `Copy` per
  question (`struct_copies`), uncached: `Cell<U>` recurs in bodies whose bounds on `U` differ.
- **Traits register before impls**, and object safety is queued until supertraits are known.
- **An instance made before its template's impls or derives were registered is caught up afterwards**
  (`refresh_early_instances`, `deferred_instance_derives`, `refresh_instance_methods`).
- **Every signature registers before any body**, so calls resolve in any order. `resolve_impl_returns`
  then types return-position `impl Trait` in rounds.

### Stopping error cascades
- **A name whose type failed to resolve is still bound, at `Unknown`**, which is compatible with
  everything. This covers parameters, initializers, `for` items, pattern bindings and return types.
- `Unknown` also comes from a **diverging** expression. The two are told apart by whether the error
  list grew, and a diverging initializer is `VoidBinding`.
- **Expressions are checked exactly once.** A body's trailing expression is skipped in the statement
  loop and checked afterwards against the return type. Checking it twice records its moves twice.
- A speculative check must discard its diagnostics and moves (`receiver_type`, `probe_body_type`).

### Value position and return paths
- A trailing `if`/`else` parses as `Stmt::If` and is a value at every depth.
- Context flows into arms: the expected type, else the first typed arm's.
- An arm that leaves the scope (`expr_diverges`) contributes no type, so arm order does not matter.
- A `loop` no `break` targets takes the expected type; it satisfies any context. The panic family
  returns `Unknown` for the same reason, and `print` returns a real `Void`.
- A non-void function must produce a value on every path (`MissingReturn`). Without the check LLVM
  closes the block with `unreachable`, and the verifier stays silent.

### Types
- Nominal types are compatible by name. `&mut T` does not coerce to `&T`, except in a reborrow at a `&`
  parameter. A `&mut T` moves, and a holder of one moves with it.
- **Unsizing is the only implicit conversion**: `&T` to `&dyn Trait`, `&dyn Sub` to `&dyn Super`, and
  an array or `Vec` reference to `&[T]`. `assignable` is compatibility plus these. `Slice` and
  `DynObject` are valid only behind a reference.
- `Type::auto_deref` reads operands and receivers through borrows. A binding, cast or argument sees the
  borrow as its own type.
- A negated integer literal is range-checked as the **negated** value. The backend relies on this to
  emit it as a constant without a guard.
- `is_float()` means `f32` / `f64` only. A site that admits half precision names `is_half_float()`, and
  one that admits a type parameter asks `is_arithmetic`, `is_integral` or `is_floating`.
- FP8 is storage: `Type::fp8_operand` guards every other operation.
- Tensor axis **names** are part of the type but not of its identity. Compare shapes with
  `TensorAxis::agrees_with`, never `==`. `record_type_mismatch` picks the right diagnostic.

### Moves (`moves.rs`)
- Every position that takes a new owner calls `record_move`, implicit tail returns included. It follows
  `if`, `match` and block values into their tails.
- Moves are recorded per **path** below the root. A read conflicts when its path contains or is
  contained by a moved one. A run-time index has no path, so it moves the whole binding.
- Operands are typed before either move is recorded, so `a + a` needs `place_moved_at`.
- Arms are checked from the same starting state and joined afterwards, skipping arms that diverge. A
  loop body is restored, but a binding still moved at its end is `MovedInLoopBody`.
- A store refills the place (`clear_moved_within`).
- Nothing moves out of a borrow, out of a type with its own `Drop` (its destructor reads every field),
  or out of a collection slot. The name `self` is typed as the struct in every method, so
  `self_is_owned` carries whether it may be moved from. Written as a value in a borrowing method, it
  arrives from the parser as `&self`.
- A part reached through a borrow no binding holds (`*view(&d)`, `view(&d).items`) has no root for
  `place_origin` to find. Typing it records it in `slot_reads`, so **a new projection form must call
  `note_temporary_borrow_part`** or the move goes unseen and the value is freed twice.

### Borrows
Borrowing is **lexical, not NLL**: a binding that holds a borrow freezes its borrowee for its whole scope.
- Counts are kept per path, persistent (held by a binding) and transient (this statement). A read is
  judged by persistent counts only, because the transient one of a finished call survives to the end of
  the statement. Moves and stores count both.
- A borrow's provenance is a **scope index**, not a name, so a shadow never receives it. A new binding is
  held under `__pending_<name>` until its initializer is recorded.
- A call whose result provably holds no borrow ends its arguments' borrows (`borrow_free_calls`).
- A `&mut` binding passed bare is a reborrow the counts never see, so `check_reborrow_exclusivity`
  covers it per call.

**Holders.** Any value whose type can hold a reference or a function value makes its binding a holder.
A borrow reached through a reference (`&r.part`, `r.part.slice(..)`) points at what `r` points at, which
`reborrowed_base` decides. Its provenance is marked `through`: it freezes `r`, the escape rules skip it, and the
holder takes `r`'s own borrows beside it. `r = r.next()` releases `r`'s borrows before the value is checked, so the
assignment gives them back when `value_derives_from` says the new value is made from the old one.

`tail_borrow_targets` is the one walk that finds what a value borrows, and **a new expression form that
can carry a borrow must be added to it**. A holder keeps its borrows to the end of its scope, even once
moved. The walk runs wherever a value lands: initializers, stores, pattern bindings and loop items.

**Calls are stores.** Unless lifetimes say otherwise, each `&mut` argument that can hold a borrow holds
what the other arguments carry (`hold_argument_stores`).
- `LifetimeFlow` narrows that for a signature that names lifetimes. It is sound only because each body is
  held to its own flow (`ReturnsBorrowOfUnnamedLifetime`, `StoresBorrowOfUnnamedLifetime`).
- Lifetimes are otherwise validated and erased.

**Escapes.** Three checks with different scopes:
- `check_escaping_borrows`: out of the function, against `current_fn_outliving`.
- `refuse_dying_borrows`: out of a block, run while the scope is still open, since afterwards a name
  means something else.
- `refuse_outliving_borrows`: a holder that outlives what it borrows.

`temporary_views` marks calls whose result borrows a value that dies with its statement: readable in
place, never bound, stored or returned. `self_borrowing_methods` holds the methods whose result borrows
`self` under elision.

### Assignment targets
`resolve_place` types the location, then one store path checks the value. Mutability comes from
`Place::root()`, except that a slice and any place behind a reference take it from the nearest
reference. A tensor index that leaves an axis standing is no storage (`AssignToTensorSlice`).

### Methods and dispatch
- Lookup order on a receiver: the type's own `impl_methods`, compiler-supplied derivable traits, the
  builtin table, then iterator adapters just before `MethodNotFound`. A hand-written method always wins.
- **Named method arguments bind here** (`named_methods.rs`), because only the receiver's type picks the
  method. The bound form is recorded on `CallLabels` and lowering lowers it. It keeps written evaluation
  order. A walker that reads arguments by index must call `Expr::resolved()` first.
- A method's signature in `functions` leads with its receiver, so a call by path is typed alike and a
  method call skips `params[0]`. A receiver's mutability is only in `mut_self_methods`.
- `consuming_self_methods` records methods that take `self`, for move-tracked receivers.
- A generic impl either covers every instance or is a **pattern** (`impl Tr for W<i32>`), registered as an
  impl of the instance it spells. `type_name` is then the key of its methods, bounds and associated types.
- Names starting with `__` in the builtin and intrinsic tables are typed only while checking a library
  module (`in_prelude()`, `library_modules`).
- `print`, `panic`, `einsum` and `Tensor` are shadowed by a program's own declaration.

### Generics
- **A body is checked once, abstractly**, so a type parameter is move-tracked unless bounded by `Copy`.
  Rules that need a concrete type defer to the instance, in this slice or in lowering (`InstanceCheck`).
- `instantiate_generic` is the one entry for instantiation. It returns the template itself at its own
  parameters, so `Self` and `Cell<T>` in an impl agree.
- `unify_generic`, `substitute_generic` and `mentions_type_parameter` must all reach through instances and
  collections by their arguments.
- A closure argument is checked after the others, with what they bound as its context.
- Associated types and `Self` in a trait are left `Unknown` at the declaration and re-resolved per use from
  `TraitMethodSig.decl`.
- **Growing types** (`wrap(self) -> W<W<I>>`) park deferrable impls until used. `is_deferrable` and the
  depth limit must match lowering's.

**Extents.** `ArrayLen` is `Fixed`, `Param`, `Expr`, `Splice` or `Dynamic`. `ExtentExpr` is a polynomial
in normal form, so equal extents compare equal. `from_extent` keeps one spelling per extent.
- A symbolic count is refused here only when it is concretely wrong; the rest is the instance's check.
- `reject_splice` refuses whatever counts or picks axes on a spliced shape.

**Dynamic names (`?B`)** live in the symbol table under the key `?B`, so block scoping governs them.
- `NameSlot` decides where a name may be written.
- Binding sites see names anonymized and leave the comparison to run time.
- In operators an anonymous `?` joins nothing, not even `?`, and a literal 1 never stretches a dynamic
  axis (`aligns_with`).
- Inside an `Option`, a call result's static extent reads as `?`, matching the type lowering builds.

### Traits
- `satisfies_bound` answers a bound: a parameter by its own bounds, else a compiler rule
  (`implements_without_impl`), else an impl. `type_implements_trait` is stricter and nominal.
- Supertraits are elaborated on read (`supertraits_of`), so errors name the trait the program wrote.
  `visible_assoc` decides which associated types a trait can name.
- **Operator traits** have no declaration, so `register_operator_impl` checks what one would state. The
  first operand alone picks the type; with several impls the right operand picks one
  (`select_operator_method`). Later impls' methods are named `add#2`, so compare names through
  `operator_method_base`.
- An operator call moves its receiver first; a comparison only reads.
- `impl Trait` in a return is the body's concrete type to callers, except through a bound, where it is an
  opaque placeholder.
- A trait with an associated type left open, a generic method, an `impl Trait` return, or `Self` outside
  the receiver is not object-safe.

### Derives
A derive routes through no method: `==` stays a binary node that the backend expands. Field checks run after
every impl is registered, and again per instance of a generic. A field qualifies by the same derive or a
hand-written impl. `Copy` implies `Clone`.

### Closures (`closures.rs`)
- `settle_captures` runs **after** the body, since only the check sees a move or a `&mut self` call. It
  writes by-value captures onto the literal for lowering.
- A closure that borrows is a holder like any other, through `borrowing_closures`.
- Hidden origin marks model lifetimes no source can spell, and copies inherit them: `'param` (a parameter's
  borrow), `'closure` (a closure parameter, valid for one call), `'fnparam` and `'fnsink` (a stored
  function value, judged at each call). A new way to copy a holder must carry them.
- A `mut` function parameter is **scope-bound**: allowed only in `function_value_slot` positions.
- `return` and `break` inside a body belong to the closure, so the enclosing return type and `loop_stack`
  are swapped out.
- The free-variable walk must agree with lowering's on shadowing.

### Loops and iteration
- The parser resolves head adapters, so nothing here checks them as method calls. `.rev()` on an array or a
  `Vec` head is the exception, matched by span (`rev_head`).
- A type is iterated through `IntoIterator` first, else as its own `Iterator`. `Item` comes from the
  iterator's impl, which is what enforces the missing bound on `type Iter`.
- A `.filter` head lends its predicate an element that may move (`is_lent_to_predicate`). Lowering decides by
  the concrete type and the predicate's own parameter, so a generic body must write `|x: &T|`.
- A by-value head consumes. A borrowed counted head binds references for every element type and holds the
  borrow for the body. `&mut it` over an iterator drives it in place.
- A borrowed tensor head lends a value that lives one step (`hold_step_borrow`).
- Adapters, ranges and container iterators as values are the prelude's own structs, so a program that
  displaces them loses the methods.

### Tensor methods
- Reductions, sorts, joins, gathers, traversals, math and mask reductions read the receiver: matched on
  `referent()`, no move. Shape casts, `.cast` and `.detach` consume an owned receiver and read a borrowed
  one. `.to` and `.as_shape` need an owned one.
- **Arguments that may be axis names are read as syntax**, never through `check_expr`. So are values that
  decide a result's shape (`k:`, `keep:`, range bounds, `einsum` subscripts).
- An owned operator operand is moved only once the operands are known to combine.
- A compound assignment may stretch its operand to the target, never the target.
- `.filter` on a tensor is absent on purpose: its result would have no shape.
- `written_type_sites` tells lowering which constructor annotations keep their dynamic names.

### Patterns
- Exhaustiveness is Maranget's usefulness check with a step budget (`MAX_STEPS`), because the problem is
  NP-complete and source is untrusted. Guarded arms never count.
- A guard moves nothing and borrows an owning scrutinee (`check_guard`), since every later arm still reads it.
- An arm that binds an owner moves the scrutinee; one that binds only `Copy` parts leaves it usable.
- Every `|` alternative binds the same names and types.
- `val`-else defines its bindings only after the `else` branch is checked.

### `?` and `??`
`fallible_kind` serves both. `??` is routed before the shared operand check, because its right side is typed
by the left's payload. `?` needs the same fallible enum as the function returns, and equal error types.
Both move their operand.

### Attributes
Each attribute's form is checked here and its body rules elsewhere: the derivative transform owns what a
`@grad` body may use, and the GPU backend what a kernel may.
- **`@kernel`** inputs resolve to `&Tensor` and outputs to `&mut Tensor`, and calls borrow them
  (`borrow_kernel_inputs`). An output may be named only to index it inside `unsafe`, to partition it, or to
  pass it to another kernel.
- **`grad(f(..))`** is a builtin in `check_plain_call`, after a program's own `grad`. The wrapped call is
  checked like any other, and only its type changes, to the pair `check_grad_attributes` recorded for `f`
  (`grad_results`). For a generic `f` the pair replaces the return type before substitution. Every place
  a call reads its callee's return type must go through `call_result`, or `grad` around it types as the
  plain call.
- **Gradient structs** (`f::Grad`, `Type::method::Grad`, and `::Hessian`) are declarations added to the
  program before checking, over the block's parameters and then the function's. A `wrt:` path's type is
  walked over the written structs, so it can still name those parameters. `grad_types.rs` is a
  copy of `hir-lowering`'s `autodiff/types.rs`: the names, fields and order must agree.
- Which parameters are differentiated is read from the written types, so an instance cannot disagree with
  its template.
- A `@track_caller` or `@kernel` function is not a value: only a call supplies what it needs.

### Pool blocks (`pools.rs`)
Anything that carries arena memory past a pool's end is refused here and nowhere else. The question is always
"does the **source prove** this holds no arena memory" (`pool_safe` by type, then `carries_no_arena` by
provenance). Unproven means refused.
- **`Emission` must match the backend.** `Routed` is a store to a place that outlives the block, which the
  backend emits off the arena, so fresh allocations are provable. `InPlace` is a call argument, or a store
  through a reference, which stays on the arena.
- A callee's own allocations are on the heap. `check_pool_retention` covers what a callee may keep: write
  access is read from the signature, never the body. Its callee lookup is wider than `callee_key` on
  purpose, since a callee it cannot name goes unchecked.
- Collection `push` and `insert` have no signature and are checked separately.
- Dynamic dispatch is never provable.
- A jump out of a pool may carry only scalars. A closure body raises `jump_pool_floor`.
- A `Drop`-only value may not be built in a pool: the arena runs no destructors. `PoolAware` opts out.

### Constants and visibility
- A body `const` is scoped by the checker's own `pop_scope`, which every block exit must call instead of the
  symbol table's.
- Field privacy is enforced here because it needs the receiver's type. A trait default copied from another
  module is checked in the module it was written in.

### Limits the backend depends on
- `VoidBinding` tests the binding's type, so it covers every spelling that yields no value.
- `has_builtin_equality` refuses an aggregate without an impl. A type parameter passes, and lowering refuses
  the instance.
- Array lengths and static tensor sizes are capped at `u32::MAX` elements, with checked products.
