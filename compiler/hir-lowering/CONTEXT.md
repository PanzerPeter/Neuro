# hir-lowering

## Purpose
Lower a type-checked surface AST into the typed High-Level IR (`neuro-hir`), re-deriving every expression's resolved type so each backend consumes HIR instead of the AST.

## Entry Point
- Type: Library function, `lower_program`
- Input: `items: &[ast_types::Item]` (a program that already passed
  `semantic_analysis::type_check`)
- Output: `Result<neuro_hir::HirProgram, LoweringError>`

## Shared Kernel
- ast-types: read-only traversal of the surface `Item` / `Stmt` / `Expr` / `Type` nodes
- neuro-hir: the typed HIR node set produced as output
- shared-types: `Span`, `Literal`, `IntSuffix`, `FloatSuffix`, `Identifier` reused in nodes
- thiserror: `LoweringError` derivation

`syntax-parsing` is a `[dev-dependencies]` entry only: tests build ASTs through the parser.

## Notes

### The governing rule
Lowering **re-derives** each expression's type instead of importing the checker's `Type`, which would
couple two slices. Many tables and rules here are deliberate duplicates of the checker's, so a rule
changed there is changed here too. Lowering assumes well-typedness: a shape the checker should have
rejected is a `LoweringError` (usually `Malformed`), never a panic.

Three errors are user-facing: `NotDifferentiable`, `UnsizedGpuResult` (a `@gpu` result its final
expression does not size) and `InstanceCheck` (a shape rule only an instance can check).

Two guards stop a wrong program from compiling:
- A labelled method call lowers the form the checker recorded in `CallLabels::bound`. A labelled
  call with no record is `Malformed`, since its arguments are still in written order.
- `has_operator_lowering` refuses an operand the backend cannot lower (`UnsupportedOperand`). The
  path here is a generic body, checked once as a template and instantiated with an aggregate.

### Contextual typing
- A literal takes its suffix, else a fitting expected type, else `i32` / `f64`. An unsuffixed
  literal beside a typed scalar or a tensor operand takes that type, or codegen would emit a
  mixed-width instruction.
- **A trailing `Stmt::If` with an `else` is a value at every depth.** `lower_body_stmts` and
  `lower_block_value_inner` both route it through `lower_if_expr`. The rule lives only here; the LLVM
  backend has no copy.
- **A divergent arm contributes no type.** `if` and `match` take the first arm that is not `Void`.
- A `loop` with no `break` takes the expected type, so its dead result slot is typed. `break v` is
  lowered against the target loop's expected type (`LoopCtx`).
- An `Expr::Pool` is `Void` and its body has no expected type. `routed` collects every name a plain
  assignment in the body moves whole, nested pools and closures included.
- A `Call` with a `FieldAccess` callee always means a method call. A call through a function-valued
  field binds the field to an `__operand_N` local first.
- Builtins (`panic`, `println`, `einsum`, ...) are matched after declared functions, templates and
  locals, so a user function of the same name wins.

### Registration order
- Every enum name is reserved, then every struct name and generic template, then struct fields,
  then enum payloads, so declarations may refer to later ones. An instance made before the impls
  were recorded is caught up by `register_existing_instance_methods`.
- `resolve_impl_returns` runs last: return-position `impl Trait` is the type the body produces, found
  by lowering the body on a **clone** of the `Lowerer`, in rounds, since one body may call another
  unresolved one. `adopt_instances` re-creates in the real `Lowerer` the instances the clone made.
  Templates, generic methods and generic impls are probed per instance.

### Places and coercions
- `lower_place` types each form by its **location**. The base is lowered as an ordinary expression.
- **`lower_expr` is the single site where unsizing is inserted** (`apply_unsizing_coercion`: `DynCoerce`
  and `SliceCoerce`). A generic call has no concrete parameters until its instance exists, so
  `coerce_to_params` applies the same coercion afterwards.
- `auto_deref` reads operands and receivers through borrows, before literal re-typing and before
  operator dispatch.
- A `string` becomes a trait object only as `&place`, because a `&string` is a fat pointer and a
  trait object's data pointer is thin. An instance that reaches the other form is
  `StringTraitObject`.

### Desugars this slice owns
Each produces existing HIR nodes, so no backend learns the construct exists.
- **`?`** (`try_op.rs`) is a `Match` whose failure arm returns. The failure value is rebuilt against
  `current_return`'s instance, **not** the operand's.
- **`??`** (`coalesce.rs`) is a `Match` whose wildcard arm is the fallback, lowered with the payload
  type expected. A payload borrowing a `Copy` type beside a value fallback is dereferenced.
- **Operator traits** (`operator_traits.rs`) become method calls. `select_operator_dispatch` picks
  among several impls by the right operand. A comparison borrows its right side, and a borrow needs
  storage, so a non-variable operand is bound to an `__operand_N` local first, both in source order.
  **A place operand binds a borrow, never its value**: a local holding `v[i]` would be a second owner.
- **Compound assignment** calls a `*Assign` impl, or becomes `TensorCompoundAssign` for a tensor, or
  re-forms `place = place OP rhs`, which keeps by-value operator impls reachable through `+=`.
- **Derived equality** stays a `Binary`, handled before `binary_result_type`; the backend expands it.
- **Derivable traits** (`derivable.rs`) on a type with no impl of its own: `.clone()` on a `Copy` value
  reads it, `.hash()` stays a call, `.fmt_debug(out)` pushes `"{x:?}"`. Two helpers are emitted once
  per type, named with `$` so no source name collides: `Type__fmt_debug$string` renders a
  hand-written `Debug`, needed by a `{x:?}` hole and by any derived rendering that contains the
  type, and `S__clone$derived` clones a non-`Copy` struct with a part whose clone runs code. Other
  derived clones are the backend's whole-value copy.
- **`val-else`** defines the pattern's bindings in the enclosing scope only after the `else` branch is
  lowered.
- **The `for` protocol** (`iteration.rs`) is a block with a mutable `__iter_N` and a `while true` over
  `match __iter_N.next()`:
  - The `next` receiver carries the **iterator's** type, not the result's: the backend recovers the
    method symbol from it.
  - The element type is read off `next`'s `Some` payload, not the impl's `type Item`.
  - A position cursor advances at the **top** of the yielding arm, so `continue` cannot skip it. For
    `.char_indices()` it is sampled before `next`, which moves the offset past the scalar it returns.
  - Temporaries the iterator borrows are hoisted ahead of the loop (`hoist_borrowed_temporaries`),
    since the backend frees a temporary at the end of its statement.
  - Ranges, arrays, `Vec`s, slices, maps and tensors stay counted loops. A by-value tensor head moves
    into a binding around the loop (`hold_loop_source`), so ordinary drops release it.
  - `.rev()` in a head is recognised by span (`rev_head`), and only for heads the checker also
    reverses.
- **`.map` / `.filter` on a head** (`loop_adapters.rs`) fold into the loop body, each function bound once
  ahead of it. An enumerated adapted head uses its own cursor, because the loop's `index` counts
  source steps and a filter would leave gaps. A predicate that takes a borrow is lent the element, never
  handed it.
- **Adapters, ranges and container iterators as values** (`iterator_adapters.rs`, `range_values.rs`,
  `container_iterators.rs`) are struct literals of the prelude's own types, driven by their Neuro
  `impl Iterator`. The same goes for `.chars()`, `.lines()` and `.split()`. A user type's own method
  of the name wins over an adapter.
- **`std::safetensors`** (`safetensors.rs`): `file.tensor` and `out.add` call the library's private
  `locate` and `append` plus two backend intrinsics that appear in no checker table.
- **Runtime intrinsics** (`__read_text`, `__philox`, `__char_at`, ...) are typed by
  `os_intrinsic_signature` or `lower_builtin_method`. The checker already confined them to the
  library, so no gate is repeated.

### Monomorphization
Templates are never lowered directly. `lower_generic_call` seeds the substitution from a turbofish,
unifies parameter annotations with argument types (`unify_ast_hir`), then `infer_from_bounds`, and
queues the instance. Structs, enums and their impls go through `instantiate_generic_struct` / `_enum`
and emit ordinary items, so backends stay generic-unaware.

- **Closure arguments are lowered after the others**, with a hint of what those bound, as the checker
  types them; the arguments keep their order. The other arguments get an expected type only when it
  is a scalar or `&string`.
- **The mangling scheme is load-bearing.** The marker is `$g`. The backend recovers a method's
  receiver by splitting its symbol on `__` and taking the first segment, so an instance name must not
  contain `__` (user names cannot), and `$` keeps it apart from every declared name. `mangle_type`
  makes each token self-delimiting (`5Inner`, `fn1_i32_bool`) so concatenation is injective. No token
  may end in `_`: before a method's `__` it would split one character early.
- **Generic methods** are templates keyed `Type__method`, stored with the impl's substitution. Each
  instance is a one-method `HirImpl`. They take no `traits` entry, which serves `dyn` only.
- **Impl coverage** (`impl_coverage`, `instance_meets_impl_bounds`) mirrors the checker: the impl's
  type arguments are a pattern, and its bounds must hold. Each instance also records its
  `trait_impls` entry, or a `for` head over an instance would find no protocol.
- **Growing types** (`wrap(self) -> W<W<I>>`). An instance born while a smaller one registers or emits
  registers its eager impls only and parks the deferrable ones (`deferred_impls`): inherent impls and
  those whose signatures grow the type. Inside an instance's own bodies only the method named by a
  call is registered (`ensure_deferred_method`); a use in ordinary code registers the rest. An
  implicit use of a deferred operator or protocol inside an instance body is not resolved.
- **Depth.** Each instance records a `Chain`: its depth and the ordinary call it started from. Past
  `MAX_INSTANCE_DEPTH` it is `InstantiationTooDeep`, which the checker cannot see from one template.
- **Per-instance shape checks.** Counts of a shape-generic reshape, reduction, sort, split or gather are
  first concrete here. `instance_check` builds an `InstanceCheck` with no origin and the drain loop
  fills in the chain's. The drain holds these errors and goes on, so one run reports every failing
  instance; any other error after a held one ends it. A struct instance is requested by a type, so
  its methods' checks have no origin.
- **Size and const generics** use `const_subst` and `const_types` beside `type_subst`. A shape parameter
  is a `shape_carrier` (a tensor of `void` element) in `type_subst`, so it rides the type-argument
  paths. No carrier reaches the HIR.
- **`T::f(args)`** (`bound_assoc.rs`) dispatches on the instance's type argument. Scalars answer the
  numeric families' functions directly.
- **Declared receivers** (`declared_receivers.rs`). At `T = &S` a `v: T` and an `s: &S` look alike,
  but `v.clone()` must copy the borrow. The template is first lowered on a clone with `T` as an
  opaque struct, and the spans of such calls are recorded in `param_receivers`. The table holds for
  one body and every instance path must set and clear it.

### Associated types and dynamic dispatch
- `Self::Item` is entered into `type_subst` per impl block (`enter_impl_assoc`, `with_impl_assoc`),
  inherited bindings included. In a trait's own declaration it is `Void`, which nothing reads, since
  such a trait is not object-safe.
- `HirTrait` slots are the trait's own methods, then each supertrait's, one per name. Generic and
  `impl Trait`-returning methods are left out.
- A type that implements a trait by derive or builtin rule has no impl for a vtable to point at, so
  `emit_supplied_vtable_impl` writes one per `(trait, type)`.

### Closures
- Each literal is lifted to a `HirItem::Closure` named `__closure_N`. Captures are free variables that
  resolve to a local, in first-seen order.
- `collect_captures` settles each as the checker does: an unwritten `Copy` value is copied, a name
  `ClosureCapture::by_value` answers for is copied or moved, any other is borrowed. `by_value` is the
  one capture fact not re-derived, because the two slices must agree exactly.
- Captures sit in a scope outside the parameters', so a body binding hides one instead of overwriting
  it. A nested closure copies the reference an enclosing one borrowed.
- `ClosureHint` carries what the context fixes of the literal's type.
- A function named as a value (a path, a tuple variant, a generic instance) is lifted to a
  capture-free forwarding closure.

### Tensor lowering
- Methods whose arguments may be dimension names (`tensor_shape`, `tensor_reduce`, `tensor_sort`,
  `tensor_join`, `tensor_gather`) are intercepted **before their arguments are lowered**, or the name
  would be looked up as a variable. Negative and omitted axes are resolved here, so the HIR holds an
  index.
- A tensor literal is flattened row-major. `static_extents` is how a site that needs every extent
  reads them; a `?` there is `Malformed`.
- Which operations read and which consume a receiver is the table in `neuro-hir/CONTEXT.md`.
  `owned_unless_lent` keeps a borrow for a permuting cast and clones it for an order-preserving one.
- `einsum` interns letters to indices. `...` interns the axes it covers once, at the first operand
  that writes it.
- `.split_at` is two slices of a bound receiver. `.item()` is an index with no axes. `.flat(i)` is an
  index over the row-major strides.
- `@` uses `matmul_shape`, not the broadcast join, and refuses a scalar.

### Outlining tensor operations (`tensor_ops.rs`)
Runs last in `lower_program`, after the derivatives. The LLVM backend has no tensor loops, so every
tensor operation in host code becomes a function `__tensor_op_N` that `mlir-backend` lowers. Its
target is `FollowsOperands` when the program lowered a `.to(...)`, the only way a device tensor comes
to exist, and `HostOperation` otherwise.

- **A maximal element-wise tree is one function over its leaves**: arithmetic, `@`, masks, `.select`,
  casts, permutations, math, slices, joins, and an `einsum` with output letters. A reduction, sort,
  gather, full `einsum` or traversal is a function of its own.
- Parameters are the operands as written, except that a place an operation only reads is passed as
  `&place`. A scalar result is returned as a `[1]` tensor, since a GPU body cannot return a scalar.
- **Checks are emitted at the call**, where the operands are evaluated: slice positions, constant
  ranges on a dynamic axis, and `i32`-position reach. A gather's indices are the exception, checked
  in the body. A temporary object is bound first so the checks can borrow it.
- A traversal's function value is the last parameter, `__callee`, for the host body. A closure literal
  also stays in the body when every capture can be passed (`capture_params`), which is how a GPU body
  calls it. Struct captures pass one parameter per scalar leaf, named by path.
- A `.reduce` with a non-scalar accumulator is not outlined; it becomes a loop.
- `result_extents` gives one `HirExtent` per dynamic result axis, over the parameters. An
  element-wise operation takes the operand that walks the axis, so a dynamic axis is never stretched.

### Dynamic extents (`extents.rs`)
A named extent `?B` is a hidden `u64` local `__extent_B`, in scope to the end of the block that binds
it. Closures capture it like any scalar.
- The first occurrence in written order binds; every later one is a run-time check. That holds for
  parameters, annotations, struct literals and `.as_shape`.
- A name first written by an expression is declared before the enclosing statement
  (`in_extent_statement`, which every statement and block tail goes through).
- Constructors take `dims` with one entry per `None` axis. Argument binding has fixed the position of
  `dims:`, so it is read positionally.
- `instantiate_result` replaces the dynamic axes of a call's declared result with the extents its
  arguments carry. Tensors, tuples and borrows are rebuilt; an `Option` result keeps its form.
- A reshape naming a dynamic extent is outlined into `__reshape_N` with the value as an operand,
  because a `HirExtent` cannot read a local.

### GPU functions and kernels
- `@gpu` with a dynamic result axis needs `result_extents` read off its final expression, or it is
  `UnsizedGpuResult`.
- `kernel_signatures` rewrites a kernel's `Tensor` inputs to `&Tensor` and `KernelOut<T>` to `&mut T`
  before registration, and calls borrow their inputs, so a kernel's HIR is the plain reference form.
- `thread_id` and `block_id` are not values in HIR. `.x` is a `GridPosition`, a `val t = thread_id`
  records an alias and emits nothing, and a whole read is a tuple literal. A local of the name
  shadows them.
- `out.partition(closure)` lowers the closure body in place; nothing is lifted.
- `@track_caller`'s hidden parameter is appended after the body is lowered. The derivative transform
  reads parameters without it (`visible_params`).

### `@grad` and the derivative transform (`autodiff/`)
`@grad func f` lowers to `f` and `__f__rev(<params>) -> (loss, gradient)`, where the gradient is the one
differentiated parameter's own type or the struct `f::Grad`. `autodiff/types.rs` decides which, and the
checker holds a copy to keep in step.
Derivation runs after every function, instance and closure is lowered, since a body may call any of
them. A generic template is derived per instance. A method's reverse is `__method__rev` in an `impl` of
its own that names no trait, since a trait's `impl` may hold only what the trait lists. Its
Hessian-vector products are free functions taking `self` as their first parameter. User names cannot
contain `__`, so generated ones never clash.

**Pipeline.** `tape/` flattens a body into one-operation entries and marks activity. Every branch is a
`Branch`, every loop a `Loop`, and nothing on the tape jumps. `sweep/reverse.rs` emits the reverse
pass first, then `sweep/forward.rs` a forward pass that stores what the reverse one turned out to read.
`rules.rs` holds each adjoint. `emit.rs` binds every expression to a fresh `val`, so no nested owned temporary
exists. `callee.rs` handles calls.

**Rules that keep it sound**
- Tape values are never written after they are made, so `x.clone()` of a tensor is `x` itself. A
  borrowed value is copied wherever an owner is needed (`store`, `owned`).
- The only consuming nodes emitted are shape casts, on an adjoint nothing else reads or on a copy. An
  adjoint handed to two owners is copied first (`Adjoints::owners`).
- A reassigned binding is versioned. One that leaves an arm or a loop goes through a `Slot`, which owns
  its value: a borrow of a number or a tensor is copied in. A slot refuses a function value
  (`RUN_TIME_TARGET`).
- A borrow a path chose is a view (`tape/views.rs`): which of the known places it borrows, and every
  run-time scalar those places read, held as the parts of a `Leaf::Built` so that `merge` and `carry` need
  no rule for it. Storing the pointer was ruled out: a callee's record would point at a local its caller
  then moves into a record of its own.
  - Only the chosen place may be evaluated. Another one's positions are placeholders, and may be past
    the end of an empty sequence.
  - Scalars are always parts, literal positions included. A place that kept one would differ on every
    pass and the loop would never settle.
  - A tensor or a string is one only while every path gives one from outside. When a later pass finds the
    derivative reaching it, or a path without it, it goes back to a slot, or its gradient is lost without an
    error. A slot reads it on every path, so one that only some paths have may not become a view.
  - A view is written out as a borrow where the tape reads it (`settled`), so code outside `views.rs`
    meets one only inside an aggregate. Code that walks parts has to settle what it takes out.
- A part of a sequence is what it is part of, a start and a length. Only one of an array the body built
  stays in that form when read, since a borrow of its storage would lose the gradient.
- A `&mut` of a local is the place it borrows (`tape/borrows.rs`): reading it reads the place as it is
  then, and a write versions the borrowed binding. `leaf` gives the value behind a `&mut` and `held` the
  borrow itself: code that stores, passes or returns what it is given needs `held`, or later writes land
  in a copy without an error.
  - One a path chose is the same kind of view as a shared borrow, and every access is a branch over its
    places. The path written after it (`r.cells[i]`) is read or written inside each arm, since reading
    `*r` first would copy a whole struct per access.
  - It names a binding by its key in `aliases`, never by its source name, so a later binding of that name
    does not capture it. A place may not hold a name either: positions are tape values.
  - No emitted expression can name one. A call that would take one, or a value holding one, is inlined.
- Numbers stored at a run-time position are held as one tensor, the only part of a `Leaf::Built` array or
  `Vec` (`values_of` in `tape/sequences.rs`). Code reading parts by position must ask for that form first.
  `merge` and `carry` bring both sides to it.
- An element store starts from a copy, and its rule zeroes the element's adjoint. `reuse.rs` makes the copy a
  move where nothing reads the tensor again, which is what keeps a filling loop linear. It works on
  finished statements, so it must run last and be told what is returned after them.
- A tensor an arm leaves as it found it is what the branch's slot starts from (`started` in `sweep.rs`), and
  the slot's adjoint turns into that tensor's in place. A zero tensor for either would make a store under
  an `if` in a loop cost the whole tensor per iteration.
- An exit is a flag (`tape/exits.rs`), carried by slots like a user binding, never a jump: the reverse
  sweep would need a rule for one. When one arm of a branch always leaves, the rest of the statement
  list goes in the other arm, which keeps an early `return` free of slots.
- A loop is linearized until a pass finds nothing new to carry. One pass is not enough: two bindings
  that hold one value before the loop look unchanged until the first is seen to move.
- An aggregate the body builds or changes is `Leaf::Built`, part by part, and an enum there holds the
  payloads of every variant the body built it as. A test for any other variant with a payload is false,
  and its arm must not be emitted, since nothing stands for its bindings.
- Bindings only the tape reads have `hidden` names (`#N`), which no source spells.
- A payload that owns its value is bound out of an enum as a borrow of it, by a binding whose type is
  `&T` where the payload is `T`. Bound by value it would be registered for drop and freed twice. It is read
  only under a test of its tag: an outside enum is taken apart with `only_if`, one variant at a time.
- An array element at a run-time position is a branch per halving when the array is `Built` or reaches
  `wrt:`. A plain place read would lose the gradient without an error.
- **What is stored is never listed by a rule.** `names.rs` collects the names the reverse statements read,
  and the ones a branch, loop or callee binds itself are its record. A new rule may read any forward
  value, but only by name: a name that visitor misses is unbound in the generated function.
- A loop pushes one tuple per iteration on a function-level `Vec` that nested loops share, taken last
  first through `Vec.__take_last`, which tests nothing. A path that pushed without popping would read
  another iteration's record. A branch stores an enum with an `Empty` variant, because the LLVM backend
  binds nothing for a `VarDecl` without an initializer.
- **What a nested reverse pass sends outside its construct is summed in place**, in a binding declared
  before the outermost construct the target is outside of. A zero tensor per read would make
  `w.map(|x| x * w[0])` quadratic. A reverse function gets such a sum as a trailing `&mut` parameter,
  and never one sum for two inputs: the parameters are `noalias`.
- A `@checkpoint` block sums nothing itself and passes each contribution out as it is. Summing there
  would change the order of the additions, and so the last bits.
- A loop counter (`counts`) and an element read from outside every construct at a fixed or counter
  position (`reads_again`) are worked out again instead of stored. A signed counter qualifies only from
  a literal start of zero or more: from `-128i8` the iteration number does not fit the type.
- A borrow is taken again in the reverse pass, not stored. One that a `@no_grad` call returned cannot be
  taken without calling again (`sweep/lasting.rs`). The pointer is kept only when all the call was lent stays
  in place: values of a branch, a loop or a forward function are moved into records. A pair knows that
  of its inputs only from its caller, so it is part of the pair's key. Anything else is copied.
- A struct the body built is bound before a `@no_grad` call borrows it, when the call returns a borrow. Passed
  as a temporary, it is freed before what it lent is read.
- A value a closure captured cannot be renamed to the slot it moved into, since the lifted body reads the
  old name, so it is cloned.
- **`@checkpoint` code is a one-armed `Branch`** marked so, whose reverse block runs it again. Whole-body
  for a callee's pair and for an inlined call. In a function that holds both passes only its loops are
  wrapped, since its other values would be recomputed while the first copy is still alive.
- A loop there keeps *states* (`sweep/checkpoint.rs`), read by position when an outer segment is run
  again and popped when undone. A state of an outer loop holds the cursors of every loop inside it: one
  left out makes the rerun read another run's state. Popping inner states during the rerun, the simpler
  design, meets them in the wrong order, and rerunning the inner loop instead runs it a third time.
- States belong to one run of the block and travel in the enclosing record like any other local. Record
  stacks of such loops are declared inside the reverse block, not at the function's top.
- Where control flow makes a kink, the derivative is the executed path's. That is the language's
  ruling.

**Calls**
- **Chained** by default: a generated pair `__ad_fwd<N>` / `__ad_rev<N>` per callee, function targets,
  input types and active inputs, shared by every matching call site. The forward half returns the record
  the reverse half takes. A pair is built before its caller's passes, which need to know what it reads.
  Recursion meets its own pair unfinished, so it passes every input and holds the record in a `Vec`.
- **Joint** (`__ad_joint<N>`, both passes in one function) where no record can travel: once per element in
  a traversal.
- **Inlined** when a pair cannot take an input (a function-valued capture, an aggregate the body built,
  one holding a `wrt:` field) or return the result. Recursion through an inlined call is refused.
- A call taking a `&mut`, or a value holding one, is inlined with the caller's bindings still in reach, and
  its body writes them directly. That is how a prelude iterator's `next` runs, so an iterator needs no rule
  of its own.
- A function value is a compile-time target (`Leaf::Function`), so pairs are specialized on it. A
  `@grad` function or method with a function-typed parameter is derived only per `grad` call
  (`grad_specializations`).
- `.map` / `.zip` stay one `TensorApply` forward, and their reverse is one loop with one joint call per
  element for all active inputs. `.reduce`, and a traversal with a capture no call can pass, is a tape
  loop over the flat offset (`walk`), so its function runs once.
- Those loops and the region functions below write a tensor (`Op::Write` without `replaces`) that nothing
  reads until the writing ends. The replay moves it and writes in place, which is wrong for any tensor still
  read: a store of the body sets `replaces`.
- A call to a `@gpu` or `@kernel` function is refused: its derivative would run on the host.

**Parts of a tensor (`regions.rs`).** Slices, gathers, sorts, extremes and diagonals are one operation,
`Op::Taken`: a value and where its elements were read from. The adjoint is added there in place by a
generated `__ad_region<N>` loop function.
- It is a function so that a second derivative recognises the call by name, and calls it once more on the
  tangents.
- A whole `.max()` finds its element by scanning for the value in the reverse pass, and along an axis it
  keeps `.argmax`'s positions. Both take the lowest index at a tie, as the language rules.
- An element read of a device tensor copies one element, so in a program that uses `.to` these functions
  first copy what they read to the host.

**Constants.** `.detach()` and a `@no_grad` call are fences (`Op::Constant`). Detach runs on a clone
of its receiver, so a second pass still meets the fence. A `@no_grad` call runs as written, by-value
arguments copied (`tape/copies.rs`), since the reverse pass reads them again. A type's own `clone` wins,
because a part-by-part copy of a `Drop` type would release a resource twice; without one it is refused.
Enums and collections are copied by generated `__ad_copy<N>` functions. A newtype value is always a
constant: a body that builds one is refused. The
receiver of a method is a constant except for its `wrt:` paths: an entry seeds the activity set while
staying inactive, so the sweep leaves its adjoint for the gradient.

**`order: 2`** is forward over reverse (`tangent.rs`). Each differentiated parameter gets a Hessian-vector
product, which `assemble_hessian` calls once per element: a first derivative with respect to that parameter
alone, with a tangent beside every value that depends on it. Reverse over reverse was the first design. It
needed an adjoint type per record and a tape able to read its own output, and ran a callee again per level.
- It rewrites the statements the sweep emitted, so **every form a rule or the sweep emits needs a tangent
  rule there**. A missing one is a `Malformed` error, not a zero, unless it is a call: a function that is not
  generated is taken for a `@no_grad` one and has no tangent.
- A number or a tensor has its tangent in a second binding. A tuple, a stack or a record has the tangents of
  its parts after the parts, in one value of another type, so its name keeps one owner.
- A borrow a path chose may have a tangent on one side only, in a function that runs forward alone: the tape
  that made it did not know the other side moves.
- Activity is settled to a fixpoint before anything is emitted, because a stack is declared before what is
  pushed on it is seen.
- A recursive function's record holds itself, so its aggregates have a tangent for every float, and so do
  those of all it calls. A pair shares its record, so one of the two recurring decides for both: under
  `@checkpoint` only the reverse one does.
- `live` drops what only the loss needed. It must keep every call, which may print or add into a sum.

**`grad(f(..))`** (`autodiff/calls.rs`) never reaches a backend. The wrapped call is lowered as written and
its callee is then renamed to the `__rev` function, so arguments bind and evaluate as they would without
`grad`.
- A closure passed to one is also handed to the derivative capture by capture. The closure owns what it
  moved in, so the derivative borrows those; taking them would free them twice.
- A closure bound to a `val` may outlive the names it captured (shadowing), so its captures are copied
  beside it (`note_closure_binding`). Only a body that calls `grad` gets the copies: such a body is never
  differentiated, and the transform would refuse them.
- A gradient is moved to its parameter's device through a private tensor method (`__derivative_home`),
  since a reduction's reverse builds its tensor on the host.

**The rule set is closed.** Anything outside it is `NotDifferentiable` with a span, inactive code
included; the signature rules are the checker's. Points that are easy to get wrong:
- `for` over a range becomes a counted `while`, and one over a collection the same loop over its
  positions. The counter advances after the body, not in it, so a `continue` cannot skip it. An
  inclusive range stops on a flag rather than stepping past its end, and a `.step(n)` test is formed so
  it cannot overflow. The backend's guard on a stride covers only a `for`, so the tape emits its own.
- A mask, a position and an integer tensor run as written and are kept, never differentiated. So is a
  random tensor, but it advances its generator: it is drawn on a copy of the `Rng`, whose position the
  tape then moves by the element count. Replaying the call itself would draw other numbers.
- Casting an active value to a half-precision type is refused. No rule widens its adjoint, and a missing
  one would be a silent zero.
- `clamp`'s bounds and `pow`'s exponent are not differentiated. `clamp` passes the adjoint where the
  result equals the input.

### Smaller lowering notes
- `.slice(range)` is routed ahead of the collection methods, because a `Vec`'s borrows its buffer.
- A struct variant's fields are reordered into declared order, so codegen sees one positional layout.
- `lower_range_bounds` types an unsuffixed literal start by a non-literal end (`0..v.len()` is `u64`).
- A match on a borrowed scrutinee tests its referent, except a `&[T]`, which has no value of its own.
  A tag test comes before its payload tests and a length test before its elements, since a backend
  stops at the first failure. An array pattern an instance's `[T; N]` cannot match is `Never`.
- `StringBuilder` and the collections are resolved after user declarations, which shadow them.
- Interpolation holes are lowered with no expected type.
