# semantic-analysis

## Purpose
Validate the type correctness and scope rules of a parsed Neuro program before code generation.

## Entry Point
- Type: Library function
- `type_check_program(items, enclosing)`: `items: &[Item]` and `enclosing: &[Option<ModuleId>]`,
  the module each inline block is written in by module id (`None` for a file), which decides
  which private fields a block may reach. `type_check(items)` is the same with no nesting, for
  callers that hand over one module.
- Output: `Result<Vec<Warning>, Vec<TypeError>>`: `Ok` carries non-fatal lint warnings, `Err`
  fatal type errors. Warnings are dropped when errors are present. A `Warning`'s `WarningCode`
  names its lint, the one name it prints and `@allow(...)` accepts.

## Shared Kernel
- ast-types: read-only traversal of `Item` / `Expr` / `Stmt` nodes
- shared-types: `Span` embedded in every `TypeError`, `FormatSpec` for interpolation holes

`syntax-parsing` is `[dev-dependencies]` only (integration tests), never production.

## Notes
Fail-slow: every type error is collected in one pass, so the developer sees the complete set per
compilation.

`type_checkers/expressions/` holds the `check_expr` dispatch (`mod.rs`) plus `calls`,
`enum_exprs`, `struct_exprs`, `operators`, `blocks`, `places`, `sequences`, `builtins`,
`const_predicates`, `interpolation`, `try_expr`, `compose`, `safetensors` (the compiler-known
methods of the `std::safetensors` file and writer), and `lending` (the borrow a call takes
of a function value it calls or hands to a function-typed parameter). `type_checkers/declarations/` holds the
reserved-name pass, generic scope, and generic unification/substitution in `mod.rs`, with one
module per declaration kind beside it. `tests/` is split by subject.

### Pass order
`check_program` is multi-pass, with lettered sub-passes slotted between the numbered ones
(0z/0a/0/1b/1c/1d/2b/3c) as later requirements landed. The full ordering and its rationale live in
`docs/compiler/components/semantic-analysis.md`; the load-bearing points are:

- **0z. `check_reserved_names`** runs *first, before anything mangles*. It rejects any declared
  name (function, param, struct, field, enum, variant, trait, method, const, newtype) containing
  `__` with `ReservedNameSeparator`. `__` is the receiver/method separator in the flat function
  table and the backend splits method symbols on it, so a user name carrying its own `__` could
  forge another item's symbol. `check_attribute_names` runs beside it: an attribute outside the
  fixed set the language reference defines is `UnknownAttribute`, and one the reference names but no pass
  acts on yet is `UnimplementedAttribute`, so neither is a silent no-op. A module `const` takes
  `@allow` alone (`AttributeOnConst` otherwise), and pass 4 drops the warnings its initializer
  raised that the `@allow` names, as it does for a function body.
- **1. structs** pre-registered into `struct_defs` in two loops: `predeclare_struct` reserves every
  name (and a generic struct's template) before `resolve_struct_fields` resolves any field, so a
  field may name a struct declared after it, and `refresh_early_instances` re-substitutes an
  instance a field made before its template's fields resolved. `reject_recursive_structs` (pass
  1e) then reports `RecursiveStruct` for a struct stored inline inside itself, as
  `reject_recursive_enums` does for an enum. Pass 1 records `@derive` intent into `copy_structs` /
  `clone_structs` / `debug_structs` / `partial_eq_structs` / `hashable_structs`, and every derive
  argument validated (`UnknownDerive`, `DuplicateDerive`). `register_copy_impls` then records each
  hand-written `impl Copy` into `copy_structs` too (a struct only, `InvalidCopyImpl` on an enum
  or newtype), before anything reads `Copy`. On a generic struct it records instead which
  parameters the impl bounds (`generic_copy_bounds`); a bound other than `Copy` is
  `InvalidCopyImpl`, since lowering decides an instance's `Copy` from the same facts and has no
  trait solver. A generic struct's template and instances answer `Copy` per question
  (`struct_copies`): the `Copy` impl, derived or written, must have its bounds met and every
  field must be `Copy`, so `@derive(Copy) struct Cell<T>` gives a `Cell<string>` that moves.
  It is not cached per instance because one name (`Cell<U>`) recurs in generic bodies whose
  bounds on `U` differ. **1b. `validate_copy_derive`** and
  **`validate_field_derives`** run per struct once all are registered, so a field that is another
  struct resolves regardless of declaration order.
- **1d. `register_trait`** runs before impl registration. Trait NAMES are collected first
  (pass 0b, `trait_names`), so a struct field's `&dyn Trait` resolves in pass 1; its object
  safety needs the methods, so it is queued and checked right after 1d
  (`check_deferred_object_safety`). `preregister_supertraits` records every list by name, so
  each trait's closure is known, then `register_supertraits` resolves each `: A + B` list,
  so a binding can be checked against the trait it names (inherited names included), and
  `reject_supertrait_cycles`
  reports and cuts every cycle (`SupertraitCycle`): each later walk of the relation may assume
  it ends. `check_trait_assoc_names` then reports a `Self::X` in a trait's signatures that
  neither it nor a supertrait declares (`UnknownAssociatedType`). `traits_registered` holds a
  `dyn` verdict back until here, because one reads through supertraits that may not be
  registered yet.
- **2. impl method signatures** into `functions` (mangled `TypeName__methodName`) and
  `impl_methods` (type → method → mangled key). The target is a struct or an enum
  (`impl_target_type`); on an enum a member sharing a variant's name is refused
  (`ImplMemberNamesVariant`), and a generic enum's impls are also instantiated for any instance
  built before them in the declaration pass. **2a.** A generic struct's instance built before its
  generic impls were registered (a struct field naming `Wrap<i32>`) receives them through
  `instantiate_impls_for`, from the instances `deferred_instance_derives` still lists, so the
  derive field rules of 2d and every later bound see its conformances.
- **2b. `check_supertraits`** enforces every direct supertrait order-independently
  (`MissingSupertraitImpl`), `Comparable: PartialEq` included; a derive supplies a supertrait as
  an impl does. A supertrait's `Trait<Assoc = T>` is checked against the impl's binding.
  **2c. `check_derive_impl_conflicts`** rejects a struct that both derives one of the five
  derivable traits and declares an `impl` of it (`DeriveConflictsWithImpl`), reading the derives
  off the struct's attributes, since a hand `impl Copy` lands in `copy_structs` (or `generic_copy_bounds`) as well.
- **3. consts** into `constants`, giving forward references and cross-function visibility with
  no ordering constraint. **3b. every function signature** via `register_function_signature`
  (parameter and return types resolved in the function's generic scope), run over *all* functions
  before any body is checked, so a call resolves regardless of source order and mutually recursive
  functions can name each other. `check_function` reads the signature back via
  `lookup_registered_signature` rather than resolving it twice. The root module's `main` must
  resolve to `func main() -> i32` with no generics (`InvalidMainSignature`). A return-position
  `impl Trait` registers as `Unknown`, and so does an inherent method's (`returns_impl_trait`: a
  non-generic inherent `impl`, a method with no type parameters), registered in pass 2. **3b'.
  `resolve_impl_returns`** (`declarations/impl_returns.rs`) then gives each one the type its body
  produces: see Dispatch below.
- **3c. `check_grad_attributes`** (`type_checkers/grad.rs`) holds a `@grad` function's
  signature to what its derivative needs: a rank-0 `Tensor<f32, []>` return, every
  differentiated parameter `&mut` over a float element with literal extents (`GradSignature`),
  no argument but one `wrt:` and one `order:` (`GradFormUnsupported`, as is `order: 2` on a
  method), an `order:` that is the literal 1 or 2 (`GradOrderUnsupported` at the value: only
  those two orders have an accessor), and no declared struct named `GradsOf_<f>`
  (`GradGeneratedNameTaken`; `__<f>__rev` cannot clash, pass 0z reserves `__`). A `@grad`
  method (`check_grad_method`) must be an instance method of a non-generic inherent `impl`
  (trait impls, generic impls and associated functions are `GradFormUnsupported`) that borrows
  its receiver (`self` by value is `GradSignature`); the same signature rules then apply to the
  parameters after `self`, and its `Type__method` key joins `grad_functions`. Without `wrt:`
  every tensor parameter is differentiated. With it (`wrt_selection`), only what it lists: a
  parameter by name (a tensor), or on a method a path from `self` through EXPORTED fields and
  literal array positions to a float tensor with a static shape (`field_path_type`), which
  requires `&mut self`; every other entry, a duplicate and an empty list are `GradSignature` at
  the entry. `grad_functions` maps each key to its `GradSelection` (one flag per parameter, and
  whether a path reaches through the receiver). Its generated
  names carry `__`, so they need no clash test. The bundle prefix is duplicated from `hir-lowering`, which emits it. Which constructs
  a `@grad` BODY may use is deliberately not checked here: the transform owns that rule set
  and reports it with a span itself. A generic function is checked once, on the template
  signature from `generic_funcs`, where a shape parameter is admitted as an extent since every
  instance fixes it; the derivative is derived per instance in `hir-lowering`.
  `check_no_grad` holds `@no_grad` to its one form: bare, on a free function that is not also
  `@grad` (`NoGradForm` at the attribute otherwise, a method included). What a call to one
  may pass inside a `@grad` body is the transform's rule, like the rest of the body.
  `check_gpu_attributes` (`type_checkers/gpu.rs`) holds `@gpu` to its one form the same way:
  on a free function that is not also `@grad`, with no argument or one `fallback:` whose value
  is the literal `true` or `false` (`GpuForm` at the attribute otherwise). Whether the body can become a kernel is the GPU
  backend's rule, decided at compile time, so `check` accepts a body `compile` refuses.
  `check_test_attributes` (`type_checkers/test_functions.rs`) holds `@test` to the one shape
  `neuroc test`'s entry can call (`TestForm` at the attribute otherwise): bare, on a free
  function that is not generic, takes no parameters and returns unit, read off the registered
  signature so `-> ()` counts as none. A method or a struct carrying it is refused too. Which
  functions are tests, and how they run, is the driver's.
  `check_track_caller_attributes` (`type_checkers/track_caller.rs`) holds `@track_caller` to a
  bare attribute on a free function that is not `@gpu`, `@kernel` or `@test` (`TrackCallerForm`
  otherwise) and records the name in `track_caller_fns`, so the identifier path refuses one read
  as a function value: its hidden location argument is supplied only by a call.
  `check_kernel_attributes` (`type_checkers/kernel.rs`) holds `@kernel` to its form (`KernelForm`
  throughout): a free function, not beside `@gpu` or `@grad`, with one `threads:` array of one to
  three positive integer literals whose product is at most 1024; a `void` return; parameters that
  are numbers, `bool`s, `Tensor` inputs or `KernelOut<Tensor>` outputs of a numeric element and
  no `?` extent (a written `&` / `&mut` is refused); and a first `KernelOut`, the grid tensor,
  whose rank is the length of `threads`. `register_function_signature` resolves a kernel's
  parameters through `resolve_kernel_param`: an input is `&Tensor` and a `KernelOut` is
  `&mut Tensor`, so the body and the backends see ordinary references. `KernelOut` anywhere
  else is refused in `resolve_type` (`refuse_kernel_out_type`). A call to a kernel
  (`check_plain_call`, `check_generic_call`) rewrites each input argument to `&arg` first
  (`borrow_kernel_inputs`, from the `kernel_params` table registration fills), so the call
  borrows it under the ordinary rules, and an argument already written `&a` is refused. A call
  whose input is a temporary (`k(a + b, &mut r)`) is checked as the block that binds it first
  (`kernel_call_binding_temporaries`): every argument that is not a place goes, in order, to a
  `$kernel_arg<i>` of its parameter's written type, and lowering rewrites the call the same way.
  `check_function` sets `in_kernel` for a `@kernel` body, where `thread_id` and `block_id` not
  shadowed by a local read as `u64` through `.x` / `.y` / `.z` (`check_grid_position`, called
  first in field access). Read whole, either is a `Type::GridPosition` value: a `val`
  without annotation binds it as an alias (`check_grid_binding`, before the initializer is
  checked), and anywhere else it goes where a value goes (a `mut` local, an `if`, a tuple). A
  field on one is read by `check_grid_axis`, which refuses any axis but `x`, `y` and `z`. Anywhere else they are undefined names like any other. It also records the `KernelOut` parameters (`enter_kernel_outs`); the
  identifier arm refuses any read of one (`check_kernel_out_read`) except as the object of an
  index, which `check_index_base` marks, or an output argument to another kernel, which
  `borrow_kernel_inputs` records in `passed_kernel_outs` (the callee writes the caller's
  elements from the caller's thread); `settle_captures` refuses a closure capturing one.
  That index, read or written (`val x = out[i]`, `out[i] = v`, `out[i] += v`), is refused outside
  an `unsafe` block (`check_kernel_out_index`, called from `check_index_base`; the `Unsafe` arm
  counts the enclosing blocks in `unsafe_depth`).
  The other place a handle may be named is the receiver of `out.partition(...)`, which the
  method-call arm hands to `check_kernel_partition` before checking the receiver as a value: one
  closure literal of two parameters, checked by `check_closure` against the fixed signature
  `(u64, &mut [T]) -> void` (an annotation must match it, and one may be left out), and, when
  every extent is a number, an element count the grid tensor's divides (`check_partition_share`;
  a generic instance is left to the GPU lowering). `enter_kernel_outs` keeps each handle's tensor
  type for this, the first being the grid tensor. `.flat(i)` (`expressions/builtins.rs`) reads
  any tensor of static shape at a `u64` row-major position and moves nothing.
  A kernel named as a value is refused (`refuse_kernel_value`): a function type cannot carry the
  borrow at the call.
  `.detach()` (`expressions/builtins.rs`) consumes an owned tensor like `.to` (`record_move`)
  and reads a borrowed one, recording no move; either way it answers the owned tensor type.
- **4. full check**: `check_function` / `check_impl` / `check_const_item`.

### `.backward()`, `.grad()`, `.hessian()`, `.zero_grad()` (`type_checkers/backward.rs`)
`.backward()` writes gradients into the `&mut` arguments of the `@grad` call its receiver came
from, AFTER that call returned, so those borrows must reach it. Before each function or method
body is checked, `backward_losses` collects the names the body calls `.backward()` on (through
every block a statement opens; a `.backward()` hidden in a block nested in some other expression
is not found and is then refused rather than left unchecked). A `val` bound directly to a
`grad_functions` call whose name is in that set holds the borrow of each argument its
`GradSelection` differentiates (a method call is resolved through `callee_key` on the receiver's
static struct type and its parameters are read after the registered `self`, and one called by
path, `Type::method(&r, ...)`, takes its receiver as the first argument; the receiver is held
too, by its root binding, when a `wrt:` path reaches through it, and is otherwise a constant
borrowed for the call alone)
(`hold_grad_call_borrows`: `attach_borrow` promotes a `&mut name`, `hold_reborrow` takes a
`&mut` binding passed on; any other argument shape marks the loss `GradLoss::Untracked`), exactly
as a reference binding holds its borrow, so the read / borrow / move / assign rules freeze the
argument until the `.backward()` releases them (`finish_backward`). With no `.backward()` in the
body the call borrows only for itself: evaluating a loss must not freeze its weights. A binding
now holds a `Vec` of borrows. The `.backward()` itself, resolved as a tensor builtin, is refused
(`BackwardUnavailable`) unless its receiver is such a binding, defined in the current scope (same
block), not yet backpropagated. `.grad()` registers a shared borrow of the receiver and yields
`&Tensor`; a binding initialized or assigned with it holds that borrow when the value's TYPE is a
tensor view (`gradient_view_root`), so a user method called `grad` is never mistaken for one.
`.hessian()` is the same borrow, typed `&Tensor<T, S ++ S>` for a receiver of shape `S`, its axes
unnamed since each name would appear twice (`check_hessian_read`); whether the slot is filled is a
run-time question, as it is for `.grad()`.
`.zero_grad()` takes the receiver exclusively (`check_mut_self_receiver`). A tensor compound
assignment now checks the target's borrows before its RHS, as `=` does.
- **5. lints**: `run_lints` walks bodies collecting non-fatal `Warning`s
  (`prefer_loop_over_while_true`; parenthesised `while (true)` deliberately not matched). Lints run independently of type errors.
  One warning is raised during checking instead, because it needs types:
  `float_cast_out_of_range`, from `check_cast_expr` when a float-to-integer `as` has a constant
  operand (`const_float_value`: float literals, `const` names, casts of a constant number to a
  float type, integer `const`s through `fold_const_int`, negation, grouping and arithmetic, each
  step rounded to the type the program computes it in) whose truncation the target cannot hold,
  or NaN. A function or method body records the warning
  count on entry and `drop_allowed_warnings` removes what its `@allow(...)` names on exit.

### Expressions are checked exactly once
This has to be arranged deliberately for the trailing bare expression of a non-void body: it is
skipped in `check_function`'s statement loop and checked afterwards with the declared return type
as its expected type. Checking it in both places re-ran its effects: a by-value argument was
recorded as moved twice, and the second read then reported a use of the value the expression had
moved itself. It also duplicated any diagnostic the tail produced. The method loop in
`declarations/impls.rs` follows the same rule.

### The value-position rules for `if` and `match`
Four rules interlock here, each fixing a shape that silently mis-typed:

1. **A trailing `if`/`else` is a value at every depth.** An `if` in statement position parses to
   `Stmt::If`, never `Stmt::Expr(Expr::If)`, so `check_block_expr_type` matches a trailing
   `Stmt::If` carrying an `else` and routes it through `check_if_expr`. Without that, an `if`
   written as the last thing inside an if-branch or a bare block typed as `void`, which made
   `val r = if a { x } else { if b { y } else { z } }` a spurious mismatch.
2. **An `if`/`else` in value position carries its context into its arms**, mirroring `check_match`
   exactly: the arm-type hint is the caller's expected type when there is one, else the first
   arm's type once known. Without it, an arm naming no type of its own (a bare `None`, an untyped
   integer literal) resolved against nothing even when the `val` it initialized was annotated,
   and `if`/`else` disagreed with the `match` spelling of the same computation.
   `check_bare_block_expr` (bare and `unsafe` blocks) and `check_block_expr_type` thread the same
   expected type down to the tail.
3. **An arm that LEAVES the scope contributes no type.** `check_if_expr` routes every arm through
   `arm_value_type`, and `check_arm` consults `expr_diverges`: a block ending in `return` /
   `break` / `continue` reports `Type::Unknown` instead of the `Void` its trailing statement gives
   it, so it neither supplies the expression's type nor has to match it. Without the rule
   `if n > 0 { return 1 } else { 2 }` was "expected void, found i32" (naming the diverging arm as
   the EXPECTED type), while the same shape written with `panic` compiled, because the panic
   family was already `Unknown`.
4. **A divergent arm does not decide the type.** `check_if_expr` and `check_match` take the result
   from the first arm that is not `Type::Unknown` and compare every arm against it. A `panic` /
   `unreachable` arm is `Unknown` (compatible with everything), so taking it made the whole
   expression untyped and its binding vanish, purely because of the order the arms were written.

`expr_diverges` / `stmt_diverges` are owned by `val_else.rs` (which needs them for its
`else`-must-diverge rule) and are `pub(crate)` for these callers.

### Return paths
A non-void function or method must produce a value on every path, reported as
`TypeError::MissingReturn`. Two helpers in `declarations/functions.rs` state the rule once:
`tail_is_implicit_return` recognises the implicit return: a trailing bare expression, or a
trailing `if`/`else`, which the parser always shapes as `Stmt::If` and which was therefore never
checked against the declared return type at all. `check_implicit_return` then checks it. An `if`
whose every arm leaves the function carries no value and is a statement, so the divergence check
covers it instead. Without the rule the backend left the exit block without a return, LLVM
terminated it with `unreachable` (a legal terminator, so the verifier stayed silent), and the
program ran off the end of the function at runtime.

Relatedly, **a name whose type failed to resolve is still bound, at `Type::Unknown`.** This
holds in both places one can appear: a parameter whose type did not resolve, and a `Stmt::VarDecl`
whose initializer did not type-check. Skipping either turned every later use of the name into a
second "undefined variable" report chasing an error already given; `Unknown` is compatible with
everything, so binding it is what actually stops the cascade. It applies only where the
initializer was actually reported: `Type::Unknown` also comes back from a DIVERGING
initializer (`panic`, `unreachable`), which produces no value to bind and is routed to
`VoidBinding` below instead. The `Stmt::VarDecl` arm tells the two apart by whether the
error list grew while the initializer was checked, and applies it whether the initializer came
back `Unknown` or with no type at all (an undefined name): the second used to fall through to a
false `UninitializedVariable`. Once the program has any error, an `Unknown` initializer that
`expr_diverges` does not explain binds silently too: it came from a value an earlier error left
at `Unknown` (`val c = b.sum()` after `b`'s initializer failed). A return type that fails to
resolve registers as `Unknown` rather than `void`, so its call sites stay quiet. Three more
names follow the same rule: a `for` item whose head failed to type; a variant pattern's
bindings when the scrutinee failed to type (a generic enum's template would otherwise bind
them at its own `T`) or when the pattern names another enum than the scrutinee has, bound as
the pattern's enum types them; and a `val-else` binding left `Unknown` in a refused program.
An interpolation hole whose own error left it `Unknown` is not refused a second time as
unrenderable. A statement-level `if` / `else if` / `while` condition that is
`Unknown` is not re-reported as a `bool` mismatch, as the expression-level `if` already skipped it.

### Primitive and reference type contracts
- Struct types are **nominal**: two `Type::Struct` are compatible iff their names match. The same
  holds for `Type::Enum`, `Type::Newtype` (which is NOT compatible with its inner type),
  `Type::Generic` (a type-parameter placeholder compatible only with itself), and
  `Type::DynObject`.
- `Type::Reference { inner, mutable }` (Display `&T` / `&mut T`) is compatible only when
  **mutability and referent both match**: there is no `&mut T` → `&T` coercion. A `&T` is `Copy`;
  a `&mut T` moves, since a copy would be a second exclusive borrow of one value, and a holder of
  one (`@derive(Copy)` struct, tuple, enum) moves with it. A reference parameter reborrows a `&mut`
  argument for the call instead of taking it (`pass_argument`), so `bump(r); bump(r)` stays valid.
  Field access auto-derefs one layer via `referent()`.
- `Type::auto_deref` is how a built-in operator operand and a method receiver read a borrow:
  a borrowed scalar (`is_scalar`: numbers, `bool`, `char`) is read through every `&` / `&mut`,
  and any other borrow collapses to one `&`, mutable only if every layer was. `check_binary_expr`
  and `check_unary_expr` apply it to each operand as it is checked, so the literal rules see
  the referent (`2 * r` with `r: &i64` is `i64`); the method-call arm applies it to `obj_ty`,
  so `r.abs()` on a `&f64` and `rr.get()` on a `&&P` resolve. A binding, a cast or an argument
  still sees the borrow as its own type.
- `Type::Slice(element)` and `Type::DynObject` are the two **unsized** types: valid only as a
  reference referent, and carrying the language's only two implicit conversions (see Slices,
  below, and Traits).
- `Type::peel_string_ref` normalizes `&string` → `string`, one layer, string only. It is what
  makes an owned `string` and a `&string` slice interchangeable for `==`, `!=`, and `+`, while
  `i32 == &string` stays a type error.
- A string literal is `Type::String` unless the expected type is `&string`
  (`Type::is_string_view`), which it then takes: it is a view of read-only data, so nothing is
  borrowed or freed. `&mut string`, `&&string` and an unbound `&T` take nothing. `&"text"` is the
  same view written out: `check_reference_expr` types a shared borrow of a plain literal as
  `&string` with no temporary recorded, so it may be bound, stored or returned through `&T`. A generic call
  passes a parameter's type down as the expected type only for a scalar or `&string`, written as
  one or through a type parameter the turbofish or an earlier argument bound. A parameter whose
  every type parameter is bound that way also accepts any argument assignable to it, as a
  non-generic call's does (`twice::<&dyn Named>(&thing)`), and lowering applies the unsizing.
- `+` on two strings yields a new owned `Type::String`. Any other arithmetic op on a string, or
  mixing a string with a non-string, is `InvalidBinaryOperator`. Comparison and `+` operands are
  **not consuming positions**, so they borrow to read and never move.
- `char` is Copy; `is_valid_cast` permits char↔integer and char→char only (no float, no bool);
  ordering comparisons accept it alongside numerics on its built-in total order.
- `f16` / `bf16` have the scalar surface `f32` has: Copy, `as`-casts to and from any numeric
  type and each other, `+ - * / %`, unary `-`, the six comparisons, the math methods, `is_nan`
  and `to_checked`, and contextual literal typing (`infer_float_type`,
  `literal_follows_right_operand`). `is_float()` still means `f32` / `f64` only, because a
  gradient (`grad.rs`) and interpolation stay full-precision; each site that admits a half
  type also names `is_half_float()`.
- `f8e4m3` / `f8e5m2` (`Type::is_fp8`) are storage formats. A scalar binds, is Copy, compares
  with `==` / `!=` and casts with `as` (`is_narrow_float` admits them in `is_valid_cast`), and a
  float literal, negated or not, takes an FP8 type from context; one past the largest finite
  value is `FloatLiteralOutOfRange` (`f8e4m3` only past 464, whose tie goes to 448). Every other
  operator, compound assignment, method and interpolation is `TypeError::Fp8Operation`, whose hint
  names `as f32`. `Type::fp8_operand` finds the FP8 element under a borrow or a tensor, so one
  guard covers both. A tensor keeps `fp8_tensor_method` (`builtins.rs`: the shape methods,
  `.cast`, `.to`, `.clone`, `.detach`, `.item`, `.flat`, `.as_shape`), indexing and `@` / `einsum`,
  whose operands may mix the two formats and whose result is `f32`; anything else is
  `Fp8Operation` naming `.cast::<f32>()`.
- Ordering comparisons (`< > <= >=`) are restricted to `is_numeric()`, the half floats and
  `char`, rejecting struct/string/bool operands.
- A comparison whose LHS is itself a comparison is `ComparisonChain` (all six operators).
- Arrays (`Type::Array { element, size }`) and tuples (`Type::Tuple`) are compatible on equal
  shape with matching elements, and are `Copy` exactly when every element is. An element that is
  not `Copy` makes the aggregate move-tracked instead of rejecting it: see Sub-place moves.
- Unsuffixed integer literals over the `i32` range error (`IntegerLiteralOutOfRange`) rather than
  silently promoting to `i64`; suffixed literals infer through `infer_suffixed_integer_type` /
  `infer_suffixed_float_type`. `check_integer_range` takes an `i128` and compares against the
  target type's own bounds, so both ends of `i64` and `u64` are expressible.
- A negation directly over an integer literal is range-checked as the **negated** value, in
  `check_unary_expr` ahead of the general operand walk. Checking the magnitude alone rejects the
  most negative value of every signed type, whose magnitude is one past that type's maximum
  (`-2147483648` for `i32`), and accepts `val x: u8 = -1`, whose magnitude fits while the value
  it denotes does not. Every integer target takes this path. An out-of-range negation over an
  **unsigned** target is `NegativeLiteralForUnsignedType`, which names the wrapping spelling
  (`0u8.wrapping_sub(1u8)`) rather than only the range; the split is keyed on the target's
  signedness through `is_signed_integer`, not on the value's sign, so `val x: i8 = -200` stays
  an ordinary `IntegerLiteralOutOfRange`. This is the invariant the backend relies on to
  materialize a negated literal as a constant instead of guarding it at run time.
- Bitwise `BitAnd`/`BitOr`/`BitXor`/`Shl` require integer operands and return the operand type;
  `BitNot` requires an integer.

### Methods, impls, and dispatch
`check_impl` binds `self` as a var of the impl's target type, struct, enum or newtype (**mutable for
`&mut self`**, immutable for `&self`), then the remaining params, before checking the body. A
`&mut self` body may therefore assign to `self.field`, or to `self` itself. An enum's owned
`self` follows `is_type_copy` like any receiver. An enum may implement `Drop`; one that does is
move-tracked whatever its payloads, so its destructor runs once per value. A method call on an enum
consults the enum's `impl_methods` first and falls through to the compiler-known `Option` /
`Result` surface for anything the impl does not declare; `Enum::name(args)` is an associated
call when `Enum__name` is registered and a variant construction otherwise.

**Named arguments on a method call are bound here** (`type_checkers/named_methods.rs`), because
only the receiver's type says which method a call reaches, and two types may declare one
method name with different parameter names. `MethodLabels` (built in `check_program`) holds
each `impl` method's labels by its `impl_methods` key (`record_key`), the labels per method
name when every declaration of it agrees (impls, traits, the prelude and the tensor builtins
alike), the names some declaration requires a label on, and the tensor builtins' own labels
and defaults. `bind_method_call` runs in the `Expr::Call` arm and records the call's
positional form on its `CallLabels`; the arm then checks that form, and lowering lowers it.
The form keeps the order the program wrote, receiver first, then the arguments left to right:
- A pure place receiver is typed by a quiet probe (`receiver_type`, its diagnostics and moves
  discarded), and its labels come from that type: an impl method, a trait method through a
  bound or a `dyn`, a tensor builtin. An unknown type falls back to the agreed by-name labels;
  a conflicting name is refused. The arguments are permuted in place, or bound to `__narg`
  temporaries in source order when two with effects would swap.
- A place that computes an index binds the index to a `__nrecv` temporary first, then binds
  the call on the place that computes nothing.
- A computed receiver (a call, say) keeps the call permuted in place when the agreed by-name
  labels bind it and no effect moves. Otherwise it is bound to `{ mut __nself = recv;
  __nself.m(...) }`, and the inner call is bound by its type. That receiver is then dropped at
  the end of the block, not of the statement, so a method returning a borrow of it is refused.

An all-positional call is bound only when its method name requires a label. A form the
checker built is marked `CallLabels::positional()` and is never bound twice. Walkers that read
a call's arguments by index (`borrow_targets.rs`, `scope_borrows.rs`, `returns.rs`,
`propagate_temporary_view`) call `Expr::resolved()` first, so they see the bound form.

An `impl` for a generic type that names the declaration's parameters in order
(`impl<T> W<T>` for `struct W<T>`) covers every instance and is checked against the template.
Any other argument list is a pattern (`impl Tr for W<i32>`, `impl<T> Pair<T, T>`,
`impl<U> W<U>`): `register_generic_impl` resolves its arguments under its own parameters
(`declarations/impl_patterns.rs`), instantiates the instance they spell, and registers and
checks the impl as an ordinary impl of that instance, whose name the stored `ImplDef` takes as
`type_name`. A stored impl's `type_name` is therefore the key of its method templates
(`W__m` or `Pair<T, T>__m`), its bounds and its associated types. An instance takes a pattern
impl's methods and conformance only when its arguments unify with the pattern exactly and meet
the impl's bounds (`impl_subst_for`). A new impl whose pattern unifies with an earlier impl's
(both sides' parameters as variables) and that supplies one of its methods, or the same marker
trait, is `OverlappingImpls` at the new impl. An associated function of a pattern impl is not
reachable by path (`W::make()` looks up `W__make`).

**Method calls** (`instance.method(args)`) are recognised when a `Call`'s `func` is a
`FieldAccess`; the object's struct type drives an `impl_methods` lookup for the mangled name, then
arity and argument types are validated (skipping param[0] = `self`). When the resolved method is
in `mut_self_methods`, `check_mut_self_receiver` enforces the exclusive borrow: the receiver must
be a `mut` place, or a sub-place whose nearest reference is `&mut` (`nearest_reference`, the rule
a field store follows, so `p.c.inc()` works on `p: &mut P`), and must not already be borrowed (the same
coexistence rule as a `&mut place` borrow), registering a transient exclusive borrow that clears
at statement end. A `&T` receiver or a non-`mut` binding is `CannotBorrowMutably`; a live borrow is
`CannotMutablyBorrowWhileBorrowed`. A `&mut` binding as the receiver itself (`v.grow()`,
`v.push(7)` on `v: &mut Vec<T>`) is a reborrow: no transient is taken, but a shared borrow a live
binding holds through it (`val r = &v[0]`) is `CannotMutablyBorrowWhileBorrowed`
(`refuse_frozen_reborrow`). A turbofish on a method that declares no parameters of its
own is `TurbofishCountMismatch` with `expected: 0`, except on `.to_checked::<T>()`,
`.parse::<T>()` and `.as_shape::<S>()`, which read it.

**Associated calls** (`TypeName::func(args)`) are recognised when `func` is an `Expr::Path`; the
mangled `TypeName__funcName` is looked up directly in `functions`. A method's signature there
leads with the receiver as a call by path passes it (`receiver_param`: `Self`, `&Self` or
`&mut Self`), so `T::m(&x)`, the method as a function value, its turbofish instance and a
composition of it are typed alike; a method call skips that parameter.

**A bare `self` argument.** A borrowing method binds `self` at the value type, so
`borrow_self_args` writes a bare `self` that a reference parameter takes as `&self` /
`&mut self`, in both argument funnels (`check_receiver_call_args`, `check_generic_call_with`).
It records the span in `self_reborrows`, which the holder walk (`tail_borrow_targets`) reads to
count the argument as a borrow of `self`. In any other position `self` stays the value.

**Consuming `self`** on a move-tracked receiver is recorded in `consuming_self_methods` at
registration, keyed by the mangled name (a `Copy` receiver is duplicated by value, so calling one
consumes nothing and it is not recorded). At the call site `record_consumed_receiver` moves the
receiver, so a later use is `UseOfMovedValue`; a `&T` / `&mut T` receiver, and the `self` of a
borrowing method, own nothing to give away and are `CannotMoveOutOfBorrow` instead. The receiver
is also left out of `current_fn_outliving`, since it is destroyed when the method returns.

**Builtin method dispatch.** For a non-struct receiver, `resolve_builtin_method` checks a fixed
compiler-known set before `MethodNotFound`, returning the result type (and an arity diagnostic on
a wrong count):
- `string.len() -> u64`, `string.clone() -> string` (nullary);
- `string.slice(a..b) -> &string` and `string.char_slice(a..b) -> &string`, both via
  `check_string_slice`: one `Expr::Range` argument with integer bounds, else
  `SliceExpectsRange`. A bare `Expr::Range` anywhere else is a range value (below). The two share a
  check because they share a contract: they differ only in whether the indices count bytes or
  code points, which is a backend concern with no type-level consequence;
- `string.chars() -> Chars` (nullary), the prelude's codepoint iterator. Like `.slice` it
  registers a transient borrow of the receiver, because the iterator holds a view into the
  receiver's bytes rather than owning them. `Chars` is a prelude declaration, so a program
  checked without the standard library gets `UnknownTypeName` instead;
- `string.lines() -> Lines` and `string.split(sep) -> Split`, the prelude's piece iterators,
  typed and borrowed exactly as `.chars()` is (`text_iterator`). `sep` is checked as a `&string`,
  so a literal passes as it is, and the call-result walk makes a binding hold its borrow beside the
  receiver's. A block exit walks the receiver only, so `holds_separator` has `refuse_dying_borrows`
  walk a `Split`'s argument too;
- the standard library's runtime intrinsics (`__read_text`, `__arg`, `__monotonic_nanos`, ...,
  the byte copies `__extend_bytes`, `__extend_text` and `__utf8_text`, and `Rng`'s draw
  `__philox(key, stream, position) -> u64`),
  free functions typed by `os_intrinsic_signature` in `type_checkers/os_intrinsics.rs` and checked
  through `check_call_args`. They resolve only while `current_module` is one of
  `library_modules`, the prelude's id plus every module declaring a `std::` name (which no program
  can), so a program calling one gets `UndefinedFunction`. Lowering and the backend keep their own
  copies of the table;
- `std::safetensors`'s two compiler-known methods (`type_checkers/expressions/safetensors.rs`),
  reached from the struct-method path ahead of the impl lookup by the canonical receiver names
  `std::safetensors::File` and `std::safetensors::Writer`. `file.tensor(name)` is
  `Result<Tensor<T, S>, IoError>` with `Tensor<T, S>` read off the expectation, the tensor itself
  or the whole `Result`; none is `TensorReadNeedsType`. A dynamic name the expectation writes is
  made anonymous (`anonymize_dynamic`): the stored shape decides a `?` axis, and the annotation
  binds the name or checks it as for any value. A `?` or `??` whose operand is a `.tensor(...)` call
  (`reads_tensor_by_context`) passes its own expectation down to it, and an annotated `val-else`
  checks its scrutinee against the annotation. `out.add(name, &t)` takes a `&mut` receiver and a
  borrowed tensor of any element type and shape (`TensorWriteNeedsBorrow` otherwise). The
  library declares neither method;
- `string.__char_at(offset) -> char`, gated on `in_prelude()` (the declaration being checked
  carries `ast_types::PRELUDE_MODULE`). It is the decode step `Chars::next` is written against;
  the language specifies no byte-indexed read of a string, so every other module sees
  `MethodNotFound`;
- on any integer receiver, `wrapping_{add,sub,mul}`, `saturating_{add,sub,mul}`, and `.shr(n)`,
  each taking one same-typed argument (`check_unary_int_intrinsic_arg`) and returning the receiver
  type;
- a signed integer's `abs()`, nullary, returning the receiver type. An unsigned receiver gets
  `MethodNotFound`; a float one takes the elementwise-math arm;
- a float's `is_nan()` (nullary, any of the four float types) returns `bool`. A borrowed receiver reaches it already read through by
  `auto_deref`, as it reaches the integer intrinsics;
- `checked_{add,sub,mul}` take the same argument but return `Option<T>` over the receiver,
  instantiated through the shared `option_of` (`collections.rs`) so the overflow-reporting
  intrinsics and the fallible collection readers materialize the same prelude enum instance. A
  program with no `Option` in scope gets `UnknownTypeName`.
- a float's `to_checked::<T>()` returns `Option<T>` through the same `option_of`.
  `resolve_builtin_method` takes `type_args` for it: exactly one type argument, an integer
  (`ToCheckedTargetNotInteger` otherwise), and no value arguments (`nullary_turbofish_target`). A
  value receiver only, as for `is_nan`.
- a string's `parse::<T>()` shares that turbofish check and returns `Result<T, ParseError>`. `T` is
  an integer, a float or `bool` (`ParseTargetUnsupported` otherwise). The backend builds the value
  by variant name, so `check_parse` tests the shape of the `Result` and `ParseError` in scope and
  reports `ParseNeedsPrelude` for a program that replaced or removed either. It registers no
  borrow: nothing of the receiver survives the call.
- `check_supplied_trait_method` (`derivable.rs`) types a derivable trait's method on a receiver
  that implements the trait with no impl: `.clone()` on a `Copy` value or a `Clone`-deriving
  struct returns the referent type, `.hash()` on a hashable builtin or a `Hashable`-deriving
  struct is `u64`, `.fmt_debug(&mut out)` on anything `{x:?}` renders is `void`. A struct reaches
  it only when `impl_methods` has no such method, so a hand-written impl always wins; any other
  receiver reaches it after the builtin surface.

**Panic-family builtins.** `check_plain_call` consults `resolve_panic_builtin` before ordinary
resolution, and only when no user function of the same name is registered. `panic(msg: string)`,
`assert(cond: bool)`, `unreachable()` each validate arity and type
(`ArgumentCountMismatch` / `Mismatch`) and return `Type::Unknown`, **not** `Void`, because the
call *diverges* and must satisfy any context (unit statement, non-`void` tail return, value
binding) until a dedicated `!` type lands.

**Standard-output builtins.** `resolve_io_builtin` (`expressions/builtins.rs`) is consulted after
the panic family under the same shadowing rule. `print(text: string)` and `println(text: string)`
both return `Type::Void`: they **return**, unlike the panic family, so the result is the real
unit type and cannot stand in for a value. The argument is an owned `string` or an immutable
`&string` (the same fat pointer `.slice(range)` yields); a `&mut string` is a pointer to the fat
pointer and is a `Mismatch`. No move is recorded: the text is read, not consumed.

### Loops
`loop_stack: Vec<LoopContext>` (innermost last) carries each active loop's label,
`is_value_loop`, accumulated `break_value_ty`, the `expected_ty` the loop expression is
checked against, and `has_break`. `check_loop_body` pushes a context
for `while` / `for` / `loop` and returns `LoopExit { value_ty, has_break }`; only `loop` is a value
loop.

- **Labels.** `check_loop_control_label` validates `break` / `continue`: an unlabeled one needs a
  non-empty stack (else `BreakOutsideLoop` / `ContinueOutsideLoop`), a labeled one needs a matching
  active label (else `UndefinedLabel`).
- **Value breaks.** `record_break_value` rejects a value targeting a `while` / `for`
  (`BreakValueInUnitLoop`), sets the loop's type on the first value-break, and reports a `Mismatch`
  on a disagreeing later one.
- **Expected type.** `check_loop_body` carries the loop expression's expected type into its
  `LoopContext`, and the `Stmt::Break` arm reads it back through `break_target_expected`, by
  label, so a `break 'outer v` adopts the annotation of the loop it actually leaves. Without it a
  literal in `break [10, 20]` was typed on its own and then failed against an annotation the
  `if`-arm, `match`-arm and block-tail spellings of the same program all satisfied.
- **`Expr::Loop`'s type** is its agreed value-break type; unit when only plain `break`s target it;
  and **the expected type when no `break` targets it at all**. Such a loop never reaches its exit,
  so it satisfies any context: the same divergent contract the panic-family builtins carry. That
  is what keeps `func f() -> i32 { loop { ... return x } }` valid now that a trailing `loop` is
  checked as the implicit return.

- **Reference heads.** A `&mut` binding passed bare as a head is reborrowed for the loop
  (`hold_head_reborrow`, a reborrow held by the loop binding), so the body can neither read it
  nor reach it through a method or an argument. Under a `m.keys()` / `m.values()` view the
  reborrow is shared: reading `m` is accepted and writing through it is not. A `&place` head needs
  no rule of its own, since the borrow expression holds the place.

- **Enumerated heads.** `for (i, x) in xs.enumerate()` reaches the checker as `Stmt::ForRange` /
  `Stmt::ForEach` with `index: Some(_)`: the parser resolves the adapter, so nothing here checks a
  method call. `define_loop_index` binds it as `u64` (matching `.len()` and the index expression,
  so `xs[i]` needs no cast) in the same scope as the element binding, which is what makes
  `for (i, i) in ...` a `VariableAlreadyDefined` rather than a shadow.

- **Range bounds.** `check_range_bounds` (`iteration.rs`), shared by a `for` head and a range
  value. The start bound leads: it is checked against the expected element type, if any, and the
  end against the start. The exception is an unsuffixed integer literal start beside an end that
  is not one (`0..v.len()`, `0..=n`): the end is checked first and the literal takes its type, so
  the loop runs over `u64` or `i64` without a suffix. `hir-lowering` orders the two the same way.

- **Reversed heads.** `Stmt::ForRange` and `TensorIndexArg::Range` carry a `reversed` flag
  for `.rev()`, and the checker reads neither. A reversal changes the order values arrive in,
  not the bounds, the element type, or a slice's surviving extent, so there is no rule here to
  state. The parser folds `.rev()` and `.step(n)` only off a range literal; on any other receiver
  they stay calls. One exception: `for x in v.rev()` over an array or a `Vec` held by value walks
  it from the end. `check_for_each` sets `rev_head` to the head's span when `rev_head_receiver`
  finds a `.rev()` call, and the method-call path answers the receiver itself when the span
  matches and `walks_reversed` holds for the receiver's type, so the receiver is checked once and
  binds exactly as the forward by-value head does. A receiver that declares no such method and
  is not an iterator is `RevOnNonRange` / `StepOnNonRange` (`range_values::missing_method`, used
  by all three `MethodNotFound` sites in `check_call_expr`); both name the `.iter()` spelling.

- **Stepped heads.** A `.step(n)` stride is checked by `check_range_step` (`iteration.rs`) in
  the enclosing scope: an integer (`InvalidForRangeType`) of the range's own type (`Mismatch`),
  and, when `constant_stride` folds it (a leading `-` included, which the shared folder does not
  read), positive (`RangeStepNotPositive`). A run-time stride is the backend's to guard. On a
  tensor axis the stride must fold (`TensorSliceStepNotConstant`) because it divides the
  surviving extent, rounded up.

- **Adapted heads.** `type_checkers/loop_adapters.rs`. `check_loop_adapters` folds the head's
  `adapters` over the element type the base head produced: `.map(f)` replaces it with `f`'s
  return type, `.filter(p)` leaves it alone. Each function is checked in the scope *enclosing*
  the loop (it is evaluated once, before the loop, and cannot name the binding it feeds), and is
  READ rather than moved, so a closure binding used by a head stays usable afterwards. Four
  rejections: a non-function or wrong-arity argument (`LoopAdapterNotCallable`), a parameter that
  does not accept the element (`LoopAdapterInput`), a `.filter` predicate that does not answer
  `bool`, and a `.map` returning `void` (both `LoopAdapterOutput`): the last because the loop
  binding would otherwise have no type the backend can represent.

- **Adapter values.** `type_checkers/iterator_adapters.rs`. Outside a `for` head, `.map(f)`,
  `.filter(p)` and `.enumerate()` on a receiver that implements `Iterator` and declares no
  method of the name type as the prelude's `Map<I, A, B>`, `Filter<I, A>` and
  `Enumerate<I, A>`, instantiated at the receiver `I`, its element `A` and `f`'s result `B`, and
  `.step(n)` as `StepBy<I, A>`: its stride is `u64`, and a constant below one is
  `RangeStepNotPositive` (lowering guards a run-time zero).
  `check_call_expr` asks `check_iterator_adapter` just before it would report
  `MethodNotFound`, for a struct receiver and for a type parameter, whose element comes from its
  `Iterator<Item = T>` bound (`bound_iterator_item`; an open `Item` is
  `UnconstrainedAssociatedType`). The receiver is consumed (`record_consumed_receiver`). The
  function is checked against `(A) -> _`, or `(&A) -> bool` for `.filter`, and moved in: no
  function-value slot is opened, so a scope-bound value is refused as any store of one is, and
  `refuse_once_per_element` refuses an `FnOnce`. The loop-adapter diagnostics are reused. The
  adapter holds what its arguments hold through the ordinary call-result walk
  (`tail_borrow_targets`). When the program has displaced the generic struct (its own `Map`,
  or its own `Option`, which drops the adapters with it), the call is an ordinary lookup again.

- **Range values.** `type_checkers/range_values.rs`. An `Expr::Range` reaching `check_expr` (not
  a slice argument, not a `for` head) types as the prelude's `Range<T>` over its integer bounds,
  a `Range<T>` expectation typing an unsuffixed literal. The struct must be the prelude's
  (`struct_modules` names `PRELUDE_MODULE`); a program that displaces it gets `RangeNotAllowed`.
  `.rev()` and `.step(n)` are the prelude's own methods, answering `Rev<T>` and `Step<T>`, so
  they need nothing here beyond `check_range_value_stride`, which refuses a constant stride below
  one as the head form does. The prelude's walk calls `x.__to_u64()` and `x.__offset(k)` on its
  type parameter; `check_range_intrinsic` types them inside the prelude only, ahead of
  `MethodNotFound` on a type-parameter receiver.

- **Container iterator values.** `type_checkers/container_iterators.rs`, asked first on a builtin
  receiver (`check_container_iterator`). `.iter()` on an array, a slice or a `Vec` types as the
  prelude's `Iter<T>`, and `m.keys()` / `m.values()` as `HashKeys` / `HashValues` /
  `BTreeKeys` / `BTreeValues<K, V>`, each yielding a shared borrow. The call registers the same
  transient borrow `.slice` does, and the call-result walk makes a binding hold it. A receiver
  that is neither a place nor a borrow is `CannotBorrowValue`; a program without the prelude's
  struct gets no method. `Iter<T>` declares its own `rev(self) -> Iter<T>`, which walks what is
  left from the other end. `views_builtin_receiver` tells `result_borrows_owned_receiver` that these
  and the text iterators (`.chars()`, `.lines()`, `.split(sep)`) point into an owned receiver, so one over a local cannot be returned or stored
  through a reference. The views step with four map intrinsics, `__slot_count`, `__slot_live`
  (hashed only), `__key_at` and `__value_at`, typed in the prelude only by `check_map_intrinsic`
  ahead of the collection method table. A generic struct's fields resolve as their own module, so
  a prelude view's `&HashMap<K, V>` field needs no key bound (`check_key_type`).

### The iteration protocol
`type_checkers/iteration.rs`. A `Stmt::ForEach` head that is neither a collection, an array,
nor a slice falls through to `iteration_item`, which answers what one step binds:

- `IntoIterator` is consulted first (`trait_impls`), and the iterator is the declared return
  type of that impl's `into_iter`. Otherwise the head is taken to be its own iterator: the
  blanket `impl<I: Iterator> IntoIterator for I` stated as a rule, since a blanket impl has no
  syntax yet.
- The `Item` comes from the ITERATOR's own `impl Iterator` entry in `impl_assoc`, not from the
  container's. That is also what enforces `IntoIterator::Iter: Iterator`: a bound on an
  associated-type declaration has no syntax, so the requirement is checked on the type
  `into_iter` actually returned.
- A by-value head is a consuming position: the loop takes the value as its iterator, so it is
  `record_move`d like any other by-value placement (`protocol_loop_item`).
- `&mut it` over a type with its own `impl Iterator` drives `it` in place and moves nothing; the
  Item is that impl's even when the type also implements `IntoIterator`. The loop binding holds
  the `&mut` borrow for the whole body, whatever the Item holds, so the body cannot touch `it`.
- A type parameter iterates by its `Iterator<Item = T>` bound (`bound_iterator_item`), by value
  or through `&mut`; monomorphization hands lowering the concrete iterator.
- A head implementing neither trait is `TypeError::NotIterable`, which replaced the
  `NotIndexable` this arm used to reuse: iterating and indexing are no longer the same question.
- Any other BORROW of a protocol type (`&it`, or `&c` / `&mut c` over an `IntoIterator`) is
  `TypeError::BorrowedIterableHead`: the impl names the owned type, and an impl on `&C` has no
  syntax. The referent peel that auto-derefs `&T` receivers makes such a head look resolvable,
  so the arm rejects it here, where the diagnostic keeps its span. Arrays, `Vec`s and slices are
  unaffected: they are matched off the referent before this arm is reached.

`char_indices_receiver` (same module) recognises the `text.char_indices()` head form ahead of
the ordinary `check_expr` on the iterable, and `check_char_indices_head` types it as the same
`Chars` iterator `.chars()` yields: the position it binds is a byte offset the lowering reads
off that iterator rather than a payload it yields. A non-`string` receiver is `MethodNotFound`,
matching what the call gets anywhere but a `for` head.

`instantiate_impls_for` copies each generic impl's `trait_impls` entry and its `impl_assoc`
bindings onto every monomorphized instance, substituted. Without that a generic iterator
adapter would satisfy `Iterator` under its base name only, and no `for` head over an instance
of it could find its `Item`.

The `prefer_loop_over_while_true` lint walker descends through `Stmt::Expr(Expr::Loop)`, since
there is no `Stmt::Loop`.

### Ownership, borrows, and lifetimes
**Move by default** (`type_checkers/moves.rs`). A non-`Copy` value is moved out of its source
binding when placed into a new owner: a `val`/`mut` initializer, an assignment RHS, a `return` or
an implicit tail return, a struct-literal or struct-field assignment value, a by-value call
argument, the operand of `??` or `?`, or a `match` scrutinee an arm binds an owner out of. An
`if`, `match` or block in one of those positions yields an arm's tail, so `record_move` follows
it into every arm (`record_move_outside` / `record_tail_move`), skipping a name the arm itself
declares: its scope has closed, so the outer binding of that name is not the one moved. The
tail return used to record nothing, so `self.v` as a `&self` method's last expression was
accepted where `return self.v` was not, and freed the field twice. `record_move` marks
the source moved when the consumed expression is a place of a move-tracked type
(`is_type_move_tracked` is true for `Type::String`, every collection, every tensor, any
`Type::Struct` not deriving `Copy`, every `Type::Generic`, and an array, tuple or newtype holding
any of those). Reading a moved binding is `UseOfMovedValue`, carrying the original move span;
`SymbolInfo.moves` holds the per-binding state and reassigning a `mut` clears it. `.clone()`
borrows rather than moving: the canonical opt-out.

A consuming position checked *after* another one in the same expression has to see the
earlier move. `place_moved_at` answers where a place's root binding was moved, and the by-value
tensor operator uses it: both operands are type-checked before either move is recorded, so
`a + a` read the right operand while the binding still looked owned, compiled, and gave two
owners to one buffer. It reports `UseOfMovedValue` only when *this* expression is what
invalidated the operand; a move that predates it is already reported where the operand is read.

A place is more than a bare identifier. `place_origin` resolves a field path (`l.w`,
`o.inner.w`), an array index (`a[0]`), a tuple element (`t.1`) and a newtype's `.0`
(`tuple_element_type`) to the type it denotes and to whether reaching it crossed a reference. A place reached
through a borrow owns nothing to give away and is `CannotMoveOutOfBorrow` instead of a move;
that covers a dereferenced borrow (`val x = *r`) and `self.field` in a **borrowing** method.
A part of a value whose type implements `Drop` cannot be moved out either
(`CannotMoveOutOfDrop`, `destructor_holder`): its destructor reads every field, after the part's
new owner may have released it. A temporary has no binding for `place_origin` to find, so
`check_field_access_expr` records each owning field read off one that is, or sits inside, a `Drop`
value (`note_temporary_drop_part`, keyed by the read's span in `temporary_drop_parts`), and
`record_move_outside` refuses a move of such a read the same way: `take(make().v)` and
`val v = outer().h.v` are errors, `make().v.len()` and `&make().v` are not. A struct or enum
pattern that binds an owner out of a `Drop` type is refused alike.
`self` is bound as the struct type so field access reads normally, which leaves its ownership out
of its type; `self_is_owned`, set per method body from the `SelfParam`, carries it instead, and a
consuming receiver's fields are the callee's to move out. `..base` moves its base when it supplies any non-`Copy` field
(`record_update_base_move`), and moves nothing when every unlisted field is `Copy`.

**Sub-place moves.** A move out of a sub-place is recorded against the PATH below its root
binding (`"label"`, `"0"`, `"1.name"`) not against the root alone. `MoveState` on `SymbolInfo`
holds the whole-binding span plus a map of moved paths, and `MoveState::conflict` rejects a read
whose path either contains, or is contained by, a moved one. That is what makes
`val (a, b) = pair` work: the destructure desugar binds `tmp.0` then `tmp.1`, which under a
collapse-to-root rule was a use of a moved value on the second leaf, for every struct, tuple and
array alike. Reading the aggregate as a WHOLE still conflicts with any outstanding part, so a
partially moved value cannot be passed on.

Three consequences shape the code. `place_path` returns `None` for an index the compiler cannot
name statically (a runtime `a[i]`), and the move is then recorded against the whole binding,
because it cannot say which element left. `TypeChecker::in_sub_place` marks the inner links of a
place chain so `t` in `t.a` is not judged as a whole-binding read; `with_sub_place_read` is the
same suppression for `Expr::ArrayRest`, whose `exact` node is an arity assertion over elements
the leading projections have already taken. And a loop body's `moves_since` compares part maps,
not just the whole span, so a partial move a second iteration would repeat is still reported.

A store into a sub-place refills it (`check_assign`). Its object is checked with the root's move
state narrowed to the whole binding and the place's strict ancestors
(`narrow_moves_to_ancestors`), since the store writes past the place's own moves and its
siblings', and once the store is checked `clear_moved_within` drops every move at or below the
place's path. A moved whole binding or ancestor still makes the store a use of a moved value.

A `match` does the same for transient borrows (`transient_borrows` / `set_transient_borrows`):
each arm starts from the counts the scrutinee left, so `1 => v.push(1), _ => v.push(2)` is not a
conflict between arms that never both run, and past the `match` each binding keeps the largest
count any arm took, since the rest of the statement may still overlap it.

Each arm of an `if` (statement or expression) or a `match` snapshots and restores move state,
so a move in one arm is not seen by its siblings. Past the region, `SymbolTable::join_moves` adds
back the moves of every arm that falls through (one `stmts_diverge` / `expr_diverges` does not
call divergent), because any of them may have run: reading a binding one arm moved is a use of
a moved value. When the arms cover every path (an `if` with an `else`, a `match`),
`settle_moves` sets the state to the join of those arms alone, so a place every arm refilled
is owned again; an `if` without an `else` keeps the pre-branch state in the join. An arm that ends in `return`, `break`, `continue` or a `panic` contributes nothing.
A `while` / `for` body is restored plainly after the loop, since it may run zero times.

A loop body is the exception to the plain restore. `report_loop_body_moves` runs after the body
and before the restore, and reports `MovedInLoopBody` for every binding that was intact at the
snapshot and is still moved-out when the body ends: the next iteration would move it again, which
is a double free rather than a diagnostic. A body that re-establishes the binding (a `mut`
reassignment clears `moved_at`) and a binding declared inside the body (it leaves with the body's
scope) are both untouched, and a body that always leaves the loop via `break` or `return`
(`stmts_exit_loop`) is exempt, because its move runs once. The restore after it is unchanged: the
loop may run zero times, so the binding still owns its value on the path past the loop.

**`@derive(...)`.** `copy_structs` / `clone_structs` / `debug_structs` / `partial_eq_structs` /
`hashable_structs` are populated from `StructDef.attributes` in `record_derive_intent`, which also
validates the argument list against `DERIVABLE_TRAITS` (all five): anything else is
`UnknownDerive`, and a repeat is `DuplicateDerive`. Nothing is silently ignored. Pass 1b checks
every field of a Copy struct is itself Copy (`CopyDeriveNonCopyField`, also for a hand-written
`impl Copy`). Pass 2d, once every impl is registered, checks every field of a `Debug` /
`PartialEq` / `Hashable` struct is renderable / comparable / hashable (`DeriveFieldUnsupported`,
`is_debug_renderable` / `is_derived_comparable` / `is_derived_hashable`: a scalar (an integer,
`bool` or `char` for a hash), `string`, or another struct carrying the same derive), or is a
struct or enum implementing the trait by hand (`implements_by_hand`; for `PartialEq`, an impl
comparing the type with itself), whose own method the generated code calls. A `Clone` struct that
is not `Copy` gets the same check through `is_derived_cloneable`: the derived clone goes part by
part, so a field must be `Copy`, a `string`, a tensor, a `Clone` struct, a type with a hand-written
`Clone`, or an array, tuple or newtype of those. A `Copy` struct's clone stays a copy of the whole
value, as every `Copy` type's `.clone()` is, hand-written field clones included. A `Vec` or a
`StringBuilder` has no `.clone()`, so it is refused. A struct field with neither the derive nor an impl is refused with the "derive it too"
remedy instead, as for `Debug` and `PartialEq`. A generic template's fields
are type parameters, which no derive rule can judge, so the check runs again per monomorphized
instance in `instantiate_generic_struct`; an instance made before pass 2d waits for it in
`deferred_instance_derives`. Copy implies Clone.

**Derived `Debug` and `PartialEq`.** Neither routes through a method: that is what separates a
derive from a hand-written `impl PartialEq`, which lands in `operator_binary_impls` and dispatches.
`==` / `!=` on a `partial_eq_structs` struct is accepted by `has_derived_equality` beside the
built-in scalar equality, and lowering leaves it a binary node for the backend to expand
field-wise. A `debug_structs` struct is the one type whose renderability depends on the specifier:
it has no display form, so `{x:?}` renders it and `{x}` does not (`UnrenderableStruct`).

**Places, borrows, and derefs.** The `Expr::Reference` arm requires a *place*: a binding, or a
field, tuple element, or array / slice / `Vec` element chain rooted in one, possibly through a
deref (`is_borrowable_sub_place`; a temporary or a tensor coordinate is `CannotBorrowValue`,
unless an earlier error left the operand `Unknown`, which was reported already). The
one exception is a shared borrow of a `Copy` temporary that is a whole call argument
(`temporary_borrow_slot`, set by the argument loops, by `check_call_operand` for the tensor
builtins that take a second tensor, whose results keep no borrow, and by `select_operator_method` for the
right operand of an operator with several impls of its trait): it is accepted and recorded in
`call_temporary_borrows`, and the call refuses it as `TemporaryBorrowEscapes` when its result can
hold a reference or a function value (`refuse_escaping_temporary_borrows`) or a `&mut` argument
may store it (`refuse_stored_temporary_borrows`). It
yields `&T` **without** moving the operand: borrowing never consumes. The borrow counts against
the ROOT binding at the sub-place it names (`borrow_path`, the operand's statically nameable
prefix: a run-time index or a deref stops it), and the symbol table keeps its counts per path,
so two borrows, a borrow and an access, or a borrow and a move meet only when one path contains
the other (`borrow_counts_at`). `borrow_target_of` returns the root and `borrow_target_path` the
path, so a binding initialized or assigned from `&p.name` holds `p.name` alone. A borrow carried
into a holder any other way (a literal built around it, a call's result, a closure capture) is
held against the whole root, which is the sound side of the same rule. A read of a place is
judged by its outermost link (`check_chain_read`), and the base a store navigates is not read
at all (`check_store_base`): the store judges its whole place. `&mut` needs a `mut` binding, or a sub-place
reached through a `&mut` (`nearest_reference`), else `CannotBorrowMutably`. `Expr::Deref` types `*r` to the referent, else
`CannotDereference`. `Place::Deref` requires `pointer: &mut T` (an immutable reference is
`CannotAssignThroughRef` and a non-reference is `CannotDereference`), and the stored value is
checked against the referent and move-recorded. Flow-sensitive aliasing exclusivity is deferred to
lifetime inference.

**Assignment targets** (`check_assign` / `resolve_place` in `type_checkers/statements/places.rs`).
`resolve_place` returns the type of the LOCATION and reports the place's own errors; a single
store path then checks the value against it and records the move. The forms keep per-form rules
rather than collapsing into one, because they genuinely differ: a slice takes its write
permission from the borrow rather than the binding (`&mut [T]` is writable through an immutable
binding, and a `mut` `&[T]` binding is not), a private field is rejected, and a tensor index that
leaves an axis standing is `AssignToTensorSlice` because a slice is a fresh tensor and not
storage. A tuple element is peeled to one `&` like a field; a newtype's `.0` reads but is
`AssignToNewtypeInner` as a target, since the language rebuilds a newtype rather than writing
into it. Everything else inherits the mutability of `Place::root()`, the binding the place bottoms
out at. A root naming a `const` (module or value parameter) is `AssignToConst`.

**Borrow exclusivity** (`symbol_table.rs` plus the `Expr::Reference` arm). Each binding tracks
borrows taken against its place: persistent counts (a borrow held by a reference binding via
`val r = &x`) plus transient counts (a borrow passed to a call, used in a condition, or returned).
At a `&place` site a `&mut` is rejected while any borrow is live
(`CannotMutablyBorrowWhileBorrowed`) and a `&` while a `&mut` is live
(`CannotBorrowWhileMutablyBorrowed`); any number of shared borrows may coexist. A direct
`&place` / `&mut place` initializer is promoted to a persistent borrow held by the new binding
(`attach_borrow`), released when that binding leaves scope; reassigning a `mut` reference releases
its old borrow first. Transient borrows are dropped at the end of every statement
(`clear_transient_borrows`), so a borrow never outlives the statement that took it. A call whose
result provably holds no borrow (`carries_no_borrow`: nothing `may_hold_borrow` finds, so no
reference and no function value anywhere inside, and not a type parameter or `dyn`) restores the
transient counts it found, so the borrows its arguments took end when it returns:
`take(len_of(&key), key)` moves `key` after `len_of` returned a `u64`, while
`take(Option::Some(|| key.len()), key)` is refused. Such a call's span goes into
`borrow_free_calls`, and the holder walk (`tail_borrow_targets`) stops there, so an outer call
built from it holds nothing of its arguments: `make(t.clone())` agrees with `val c = t.clone();
make(c)`. A binary operator does the same, so `&y * 2.0 + (1.0 - y)` moves `y` after the product
has read it. A result that may carry a borrow keeps them for the statement.

A borrow's provenance records the scope index of the binding it targets, and its release goes
to that binding, never to whatever the name resolves to later: once an inner shadow dies, its
name means the outer binding again. A `val` / `mut` may reuse a name its block already binds
(`define_pending` opens an implicit scope that `pop_scope` closes with the block), and the new
binding is held under `__pending_<name>` until its initializer's moves and borrows are recorded,
so `val x = x` moves and `val x = &x` borrows the binding it shadows.

**Values that hold borrows.** Any value whose type can hold a reference (`type_holds_reference`:
a reference, or a tuple, array, struct, enum or newtype with one inside, `Option<&T>` included)
or a function value makes its binding a holder (`hold_carried_borrows`). The value is walked
(`tail_borrow_targets`): `&place` and `.slice` views in it, struct, struct-variant, tuple and
array literals, a call's arguments (variant constructors among them) and what its receiver
holds, plus the receiver itself when the method is in `self_borrowing_methods` or is not known
statically (`result_borrows_receiver`; the escape and `break` walks keep the receiver always,
`receivers_as_places`), a part of
a value (`.field`, `.0`, `[i]`), `?`, both sides of `??`, a `match` scrutinee and its arms, the
tails of blocks and `if`s, a closure's captures, and block bindings back to their initializers.
The holder takes each borrow found, as it would for the same borrow written directly. A name the
walk cannot follow to a block declaration is a live binding the value copies or is a part of, and
the holder inherits every borrow that binding holds (`inherit_borrows`). The walk runs for every
place a value lands: a `val` / `mut` initializer and a whole-binding store, a store into part of
a binding (`hold_stored_borrows`, where the root binding is the holder), a pattern binding of a
`match` arm or `val ... else` (the scrutinee is the value), and a `for` element (the iterable
is). A holder keeps its borrows until its scope ends, even once its value has moved: releasing
at the move would have to follow the move state's per-arm snapshots and restores.

Three rules use what holders hold. A store may not leave its holder pointing at a binding that
dies first: `refuse_outliving_borrows` compares each newly held borrow's scope index with the
holder's (`borrows_outliving`), and a deeper one is `BorrowOutlivesPlace`. Before this, `b = &v`
inside a block with `b` declared outside compiled (BUG-109), and so did `out = r` from a `match`
arm. A call is a store too (`hold_argument_stores` in `expressions/calls/argument_borrows.rs`, run by every call
path beside the reborrow check): unless the signature says what a callee keeps, the binding
behind each `&mut` argument whose referent can hold a borrow, or a `&mut self` receiver of such
a type, holds every borrow the call's other arguments and receiver carry. A referent holding
function values and no reference takes only the function-valued ones. A generic call judges its
instance's parameters, not `Slot<T>`. A store through a reference writes into what the
reference borrows (`borrowed_places` of the root); through a parameter or `self` it writes into
the caller's frame, so the value may hold no borrow of a local (`check_stored_through_reference`,
`StoresReferenceToLocal`). That holds for a call too: a `&mut` argument reaching the caller's
storage (a parameter, `self`, a copy of one, `&mut *r`) has each stored argument judged as a
direct store through that parameter. Until BUG-172 such an argument had no holder, so
`set(h, &local)` in a body with `h: &mut H` compiled and the caller read freed storage.

**Lifetime flows** (`type_checkers/lifetime_flow.rs`). A non-generic function or method whose
signature names lifetimes gets a `LifetimeFlow` in `lifetime_flows`, by `functions` key: the
parameters (`self` for the receiver) the result may hold, when the return type names every
lifetime it has, and for each `&mut` parameter (or `&mut self`) whose referent's type names
every lifetime it has, the parameters a store into it may take. A parameter is in a set when its
type names one of those lifetimes or is not `lifetime_closed` (it may carry a borrow it names no
lifetime for: a holder declaring none, a function value, a trait object, `Self` outside its
`impl`'s lifetimes). A method's flow keeps a second form (`by_path`) with `self` as the first
parameter, which `callee_flow` picks for a path callee. Call sites narrow by it: the holder walk (`tail_borrow_targets`, which takes
the checker for this), the escape walk's `Expr::Call` arm, `hold_returned_borrows` and
`hold_argument_stores` (through `call_flows`, pushed by `check_call_expr` and read only by the
call whose span it carries). The narrowing is sound because each body is held to its own flow:
`enter_lifetime_flow` gives every parameter a `'param` origin mark (`hold_param_origin`, an inert
place like a frame slot) that copies and values built from it inherit, and `report_if_escapes`
refuses a returned value carrying a parameter the result does not keep
(`ReturnsBorrowOfUnnamedLifetime`) or a stored one the referent does not keep
(`StoresBorrowOfUnnamedLifetime`). A closure's own `return` is not the function's
(`flow_governs_returns`); its stores through captured parameters are.

A `&mut` binding passed bare to a call is a reborrow, not a borrow expression, so the counts
never see it. `check_reborrow_exclusivity` (in `expressions/calls/argument_borrows.rs`, run by every call path)
holds it to the same rule per call: the same binding named twice by one call's receiver and
arguments is `CannotMutablyBorrowWhileBorrowed` unless both parameters are `&`. It is per call
rather than per statement because two calls in one expression do not overlap. At a `&`
parameter the reborrow is shared (`shared_reborrow`), the one `&mut T` → `&T` weakening. At a
`&mut` parameter it is refused while a live binding holds a shared borrow through the binding
(`refuse_frozen_reborrow`); a held exclusive one is already refused where the name is read.

**Borrowee access** (`check_borrowee_read` in `expressions/places.rs`, `reject_move_of_borrowee`
in `moves.rs`, the target check in `check_binding_store`). The rules above govern borrows against
each other; these three govern the borrowed place itself. A read of a binding is
`CannotUseWhileMutablyBorrowed` while an exclusive borrow is held by a live binding; a move out
of it (or out of a field of it) is `CannotMoveWhileBorrowed` while ANY borrow is live; assigning
to it is `CannotAssignWhileBorrowed` on the same ground, checked before the RHS so `r = &mut x`
does not conflict with the borrow it installs. A store into part of a binding (a field, an
element, a tensor coordinate, `=` or any `OP=`) is refused the same way through
`refuse_store_while_borrowed`, naming the root binding. Only the whole-binding store consulted
them until BUG-070,
so a live `&` saw the write and a displaced owned value was freed under it.

The read rule reads the **persistent** counts only, the other two read persistent plus transient.
A `&mut` handed to a call is over when the call returns, but the transient counter survives to
the end of the statement, so counting it there would reject `combine(bump(&mut y), y)`. There is
no equivalent sound program on the move side. `in_borrow_operand` suppresses the read rule while
the operand of `&` / `&mut` is typed: naming a place in order to borrow it is not an access to it,
and the borrow site has its own diagnostic. The move rule stands down when a persistent exclusive
borrow is live, because the read rule has already reported that name.

This is **lexical, not NLL**: a borrow held by a binding freezes its borrowee for that binding's
whole scope, so code reads back through the borrow or confines it to a block. Persistent borrows
come from a direct `&place` / `&mut place` initializer, a `.slice` view, a value holding borrows
(above), and a call that returns a reference: its arguments go through `hold_carried_borrows`,
and `hold_returned_borrows` takes the receiver, shared or exclusive as the method takes it,
since under elision a body may return any of its reference inputs. A receiver that is a
reference binding is held as a reborrow (`hold_reborrow_at`): exclusive for a `&mut self`
method, shared for a `&self` one through a `&mut` binding, and nothing through a `&` one, which
nothing writes through. A `&mut` binding passed bare as an argument the result may keep
(`view(v)`, `V::first(v)`) is reborrowed the same way (`call_reborrows`, in both the holder
walk and `carried_by`), exclusive when the parameter is `&mut` or the callee declares no
parameter types (`declared_params`).

**Returned-reference outlives** (lifetime elision; `declarations/` + `statements/returns.rs`). A
function or method whose declared return type is a `Type::Reference` must not return a reference
borrowing a place that dies with the call. `current_fn_outliving` holds the names that outlive the
call: reference-typed parameters (single-input elision applies the input lifetime to outputs)
plus `self` for an instance method. It is rebuilt per function/method and cleared on exit. At each
`return` and trailing implicit return whose type is a reference, `check_returned_reference` walks
the returned expression (`check_escaping_borrows`, shared with the store-through-reference
check): a `&place` or `.slice` view whose root place is local emits `ReturnsReferenceToLocal`,
except that a view cut from a reference (`sliced_reference`: a binding or field of type `&[T]` or
`&string`) borrows the referent, so it is checked as that reference is (`tail_borrow_targets`
follows the same rule); a returned binding is flagged when any place it holds a borrow of (`borrowed_places`) is local.
The walk follows `if`/`else` arms, bare and `unsafe` blocks, `match` scrutinees and arm bodies,
parts of a value, `?`, `??`, struct and enum literals, tuples, arrays, and a call's arguments
and what its receiver holds. It runs when the return type only *holds* a reference too
(`type_holds_reference`). A trailing `if` used as the tail is reached through `tail_expr`, so
each of its arms is checked. A method whose return type leaves a lifetime position unnamed
(`lifetime_positions` above `MethodDef::return_lifetimes`) is in `self_borrowing_methods`: under
elision its result borrows `self`, so such a call on an owned local is reported. So is a method
whose result names a lifetime the method declares itself, which may be the one `self` is
borrowed for. One naming only the impl's lifetimes returns what the receiver borrows, which the
receiver walk covers: the prelude's borrowing iterators (`Iter<'a, T>`, the map views, `Lines`,
`Split`) name theirs, so an item borrows the container and not the iterator.

The same set types a temporary receiver. `temporary_views` holds the spans of calls whose result
borrows a value that dies with its statement (`make().view()`, and `.slice`, `.char_slice`,
`.chars` or `.char_indices` on an owned `string` temporary that is not a literal: the backend
releases that string at the statement's end), a chain on one, and a value built around one
(`propagate_temporary_view`). Reading one in place is fine; binding, storing or returning it is
`TemporaryBorrowEscapes`. `is_local_to_function` treats
an absent name (a constant, an out-of-scope place) as non-local, so a valid program is never
rejected.

Explicit lifetime annotations are validated and then **erased**: `lifetime_scope` is populated by
`enter_generic_scope` from each definition's `lifetimes` (a function's, a struct's, an enum's,
and an `impl` block's through `enter_impl_assoc`), an unknown name in a `Type::Reference` is
`UndeclaredLifetime`, and `&'a T` and `&T` remain the same semantic type. A lifetime argument in
a type application (`View<'a>`, an `impl` header's `S<'a>`) is counted by `lifetime_args_match`
against `declared_lifetimes`: none, or exactly as many as the type declares
(`LifetimeArgumentCount`, or `LifetimeArgumentsUndeclared` for a type that declares none). A
`Type::Generic` with lifetimes and no type arguments then resolves as the named type. No
outlives logic rides on lifetimes: every borrow a value holds is tracked by the holder rules
above, and the elision rule accepts returning a borrowed parameter, which is exactly the
`longest<'a>` case.

### Generics
**Functions.** A generic `FunctionDef` is registered in `generic_funcs` (not `functions`) with a
signature carrying `Type::Generic` placeholders plus the ordered parameter names; `generic_scope`
puts its parameters in scope so `resolve_type` maps their names to `Generic`. Generic bodies are
checked **once, abstractly**, so only type-agnostic operations type-check there: an instantiation
that needs more is `hir-lowering`'s to refuse. `check_generic_call` infers each type argument by
unifying declared parameter types against argument types (`unify_generic`), validates arity,
checks trait bounds (`check_trait_bounds` / `TraitBoundNotSatisfied`, keyed off
`GenericFnSig.bounds`), and returns the substituted return type. A **type argument carries no
`Copy` requirement**: the abstract body was already checked against a conservatively non-`Copy`
`T`, so it holds for every instantiation. Errors: `GenericParamShadowsBuiltin`,
`GenericParamNotInferable` (fires at the call site, since turbofish exists).
`unify_generic` unifies a function type position by position, and the mode directionally (the
argument's call trait may be weaker than the slot's). It applies the unsizing rules of a
non-generic call: a `[T]` behind a reference unifies its element with a slice's, an array's or a
`Vec`'s, and a `&dyn Trait` position accepts an implementor through `assignable`. A closure literal for a function-typed
parameter is checked after the other arguments, with what they bound handed to it as its context
(`partially_substituted`: a position naming a still-unbound parameter of the callee becomes
`Unknown`), so its result can bind the rest. A function-typed parameter of a generic call opens
`function_value_slot` like a non-generic one.

**Methods.** A method's own `<U>` go on top of its impl's scope through
`enter_method_generics` / `exit_method_generics` (a `GenericScope` snapshot), around both the
signature in `register_impl` and the body in `check_impl`. The signature stays in `functions`
under the method's key, with `Type::Generic` placeholders, so every pass reading method tables
works unchanged; `generic_methods` holds what the method declares itself (`MethodGenerics`),
copied to each generic-impl instance by `instantiate_impls_for`. A call builds a `GenericFnSig`
from it over the visible parameters and goes through `check_generic_call_with`, which takes the
receiver so the reborrow-exclusivity check still sees it. An associated function of a generic
type appends its own names after the type's, so one turbofish lists both. A method parameter
reusing an impl parameter's name is `MethodGenericShadowsImpl`; one in a `Drop` or operator impl,
which has no declaration to conform to, is `GenericMethodInTraitImpl`; `@grad` on one is `GradFormUnsupported`. `TurbofishCountMismatch`
names the callee (it used to print the first parameter's name).

A bounded generic `impl` (`impl<T: Show> Cell<T>`) records its bounds in `impl_bounds`. A method or
associated call on an instance checks them (`check_impl_bounds`, `satisfies_bound`) and an
associated call merges them into `sig.bounds`, so `c.get()` on a `Cell<i32>` is
`TraitBoundNotSatisfied` at the call. An instance's trait conformance counts only the impls whose
bounds it meets (`instance_meets_impl_bounds`). A literal argument whose parameter is a concrete
scalar, or a type parameter already bound, is checked against that type, as in a plain call.

**`Type::Generic` answers `false` to `is_type_copy` and `true` to `is_type_move_tracked`** unless
the parameter carries a `Copy` bound (`has_copy_bound`), which every instance then meets. That is
what makes checking the body once sound: a second read of a `T`-typed binding is
`UseOfMovedValue`, a closure may not capture one, and `[v, v]` / `(v, v)` are rejected by the
aggregate element rule. Three positions are re-validated once per instantiation and therefore
defer on `Type::mentions_generic` instead of asking `is_type_copy`: an array and a tuple
annotation in `resolve_type`, and `validate_copy_derive`'s field scan. That keeps
`func first<T>(a: [T; 3])` and `@derive(Copy) struct Buffer<T, const CAP> { data: [T; CAP] }`
working, since the caller's own annotation for the concrete argument is checked where it is
written.

**Structs and impls.** A generic `StructDef` goes to `generic_structs`, with its
placeholder-typed fields also kept in `struct_defs` under the base name so generic-`impl` method
bodies check abstractly; the bare name is `GenericStructNeedsArgs`. A generic `impl` goes to
`generic_impls` and its method signatures register under the base.
`instantiate_generic_struct` (called from `resolve_type` for a `Type::Generic` annotation and
from `check_generic_struct_literal` after inferring the arguments from field values; when the
expected type names an instance of the same base, each field value is checked against that
instance's concrete field type, so a literal under `W<i64>` is an `i64` as it is under
`Option<i64>`) materializes
a distinct nominal `Type::Struct("Base<args>")` with concrete fields and per-instance methods
(both through `substitute_generic`) registered on demand, so downstream field access and method
dispatch reuse the ordinary struct machinery. A type argument carries no `Copy` requirement: the
instance holds the value and is move-tracked when what it holds is. Errors:
`GenericArgCountMismatch`, `NotAGenericType`.

**Instances at a type parameter.** An argument may name a parameter in scope: `Option<T>` in a
generic function is an instance like any other, its payload `Generic("T")`. `instance_parts`
answers which template and arguments a struct or enum name stands for, from `struct_instances` /
`enum_instances`, and a template's base name counts as its instance at its own parameters.
`instantiate_generic` is the one entry for every instantiation and returns the template itself for
those arguments, so `Cell<T>` written in `impl<T> Cell<T>` (and `Self` there) is the type `self`
already has. Three operations reach through instances by their arguments: `unify_generic`
(`Option<U>` against `Option<i32>` binds `U`), `substitute_generic` (rebuilds `Option<T>` as
`Option<i32>`, which is also how a generic impl's method signature becomes the instance's), and
`mentions_type_parameter` (`Option<T>` is not concrete). All three are `TypeChecker` methods because
the answer lives in the instance tables, and all three reach through a collection's arguments too,
so a call returning `Vec<T>` hands its caller a `Vec<i32>`. A call `Cell::new(42)` to an associated function of a
generic type infers the type's parameters as `check_generic_call` does, through
`check_generic_call_with`; with nothing to infer from it is `GenericParamNotInferable`, and a
turbofish answers it.

**Enums.** `generic_enums` (base → template) and `enum_instances` (instance → base + arguments).
Pass 0 predeclares every enum NAME; pass 1a resolves the variants, with a generic template's
parameters in scope, and keeps them in `enum_defs` under the base name so construction sites can
infer the arguments. `instantiate_generic_enum` monomorphizes per argument set, re-checking the
sizedness rule per instance and registering the instance under the mangled nominal name
`Base<Arg, ...>`. It resolves the template's own variants first, because a struct field naming
an instance (`Option<i32>`) is resolved in pass 1, before pass 1a has run. `resolve_type` instantiates a `Type::Generic`
application naming a generic enum and rejects the bare name (`GenericEnumNeedsArgs`).

The three construction checkers (`check_enum_unit_path`, `check_enum_tuple_call`,
`check_enum_struct_literal`) take the expected type: the instance comes from the expected type
when there is one, else the payload is unified against the template and any parameter still
unbound is taken from the enclosing function's return instance (`enum_return_type_args`, the only
context a tail `if` branch has), else `GenericEnumNotInferable`. A tuple variant of a
non-generic enum named without arguments (`Error::Io`) is its constructor:
`check_enum_unit_path` types it as a function from the payload to the enum, so it passes as a
function value. A generic enum's names its instance from the function type expected of it
(`generic_variant_function`): the expected return when it names an instance, else the payload
template unified with the expected parameters. With no function type expected it stays an
`EnumVariantFormMismatch`. An enum pattern written with the
base name matches the scrutinee's instance and binds payloads at the instance's concrete types.
`Option` / `Result` are **not** special-cased anywhere here: `neuroc` injects their declarations.

**Size and const generics, `where`, turbofish.** `const_scope` holds every value parameter
(name → int type, `u64` for an extent) and `value_consts` the ones written `const NAME: T`,
which size nothing; `enter/exit_generic_scope` sets the scopes. An array length or tensor
extent naming a `value_consts` entry, and an `impl` passing one to its type's extent
(`register_generic_impl`), is `ConstParamSizes`, whose hint is the bare form. A binding of any form that takes a `const_scope` name is `BindingShadowsGenericParam` (`refuse_reserved_binding_name`, the hook every binding site calls), since lowering would read the parameter where the checker typed the local. `Type::Array.size` and the `extent` of every
`TensorAxis` in `Type::Tensor.shape` are an `ArrayLen`
(`Fixed` / `Param` / `Dynamic`, the last reachable only from a tensor's `?` or `?B`, plus a tensor's
`Splice` and `Expr`, below) and a
`Type::ConstValue` marker carries a const argument through
monomorphization; `Type::Extent` carries one computed from the caller's own parameters
(`M * 2` passed to `N`). `check_generic_call` seeds turbofish arguments, infers const params from
array-argument lengths and tensor-argument extents (`unify_array_len`, `unify_tensor_shape`),
enforces that every param is bound, and checks `where`
predicates (`eval_const_predicate`); generic-struct instantiation does the same from field values.
A predicate whose arithmetic has no value (a zero divisor, an overflow) is `ConstHasNoValue`
rather than skipped; only a still-symbolic one waits for the concrete instance. A constant `<<`
outside its type's width is refused by `const_eval`'s `shift_left` with the operator's span.
Errors: `UnknownArrayLength`, `ConstParamSizes`, `ConstPredicateViolated`,
`TurbofishCountMismatch`, `TurbofishKindMismatch`, `ConstParamNotInteger`.

**Shape generics.** A tensor extent written as a name is an extent parameter the parser has
already re-kinded, so nothing here treats it specially except where a symbolic extent has no
number to check against. An extent computed from parameters is `ArrayLen::Expr` over an
`ExtentExpr` (`extents.rs`): a polynomial with integer coefficients over atoms (a parameter,
`S.count()`, a floored `/` or `%` that did not divide out), kept in a normal form so equal
extents compare equal by `==` (`[2 * N]` is `[N, 2].flatten()`'s type). `ArrayLen::from_extent`
keeps a constant `Fixed` and a lone parameter `Param`, so one extent has one spelling, and
`shape_count` is a shape's element count. `resolve_extent_expr` builds one from a written
`TensorExtent::Expr`. `.reshape`, `.flatten`, the reductions, the traversals and `einsum`
accept extent parameters, and the first three a splice where the operation is valid at every
rank: the result is typed symbolically, a count or an empty run is refused here only when
it is concrete, and the rest is the per-instance check lowering makes (`InstanceCheck`). A
symbolic reshape count is never refused here: `[N, 2]` into `[N, 3]` holds at `N = 0`. An `ArrayLen::Expr` in a template binds nothing (`unify_array_len` accepts it while a
name it reads is unbound), so a call or a struct literal re-unifies such a parameter or field
once every argument has bound what it can (`writes_extent_expr`). `resolve_type` maps a `TensorExtent::Param` to `ArrayLen::Param` when
`const_scope` knows the name and reports `UnknownTensorDimension` otherwise.
`unify_tensor_shape` binds every axis even after one has failed, so a parameter the rest of the
shape does bind is not also reported as uninferable, and `conflicting_shape_param` turns the
failure into `TensorShapeParamConflict`, which names the parameter and both extents rather than
printing an expected type that was itself inferred. A tensor literal against a symbolic extent
is `TensorLiteralSymbolicExtent`: one literal serves every instantiation, so there is no length
to check it against. Indexing a symbolic axis keeps its rank check and drops only the
compile-time bounds check, which is the debug-tier guard's job at that point.

**Shape parameters.** A shape parameter sits in `const_scope` as `Type::Shape([..S])`, its own
value; reading it as a value is `ShapeParamAsValue`, except as the receiver of `S.rank()` /
`S.count()` (`check_shape_param_method`, both `u64`). A splice resolves to
`ArrayLen::Splice`, an axis entry, so shapes over one parameter compare structurally; a name of
the other kind is `SizeParamKind`, an undeclared one `UnknownShapeParam`. `unify_tensor_shape`
splits the argument around the template's one splice and binds the parameter to a
`Type::Shape`, or to `Type::Generic` for a caller's lone `[..S]` (`shape_argument`, the spelling
`instance_parts` gives a template's own parameters); `substitute_shape` expands a binding. A `?`
axis binds none. `check_parameter_splices` refuses a parameter or field shape splicing twice
(`ShapeSplicedTwice`). `reject_splice` (`tensors.rs`) refuses whatever counts or picks axes on a
spliced shape (`TensorSpliceRank`): an index, a matrix axis of `@`, a lettered axis of `einsum`,
and the shape, sort and `.item()` methods (guarded once at the top of `resolve_builtin_method`),
except `.reshape`, a whole `.flatten()`, the traversals and the reductions, which are valid at
every rank; a reduction's axis must then be a written one (`-1` of `[..S, N]`, not `0`). `broadcast_shapes`
joins a splice only with the same splice. A size parameter in scope passed on, to a turbofish or
as a type argument, resolves to `Type::Generic` (`seed_turbofish`, `resolve_type`), and
`unify_array_len` binds a callee extent to a caller's the same way. Struct and enum
instantiation check each argument's kind against its parameter (`arg_kind`,
`generic_arg_kind`).

**Dynamic shapes.** An axis written `?` is `ArrayLen::Dynamic(None)`, and `?B` is
`Dynamic(Some("B"))`. The dynamic-shape rules are decided in five places.
- *Where a name may be written* (`resolve_type_naming`, `NameSlot` in `resolution.rs`).
  `resolve_type` refuses a name (`DynamicNameNotAllowed`); a parameter's or a field's top-level
  tensor (through one reference) and a `val`/`mut` annotation take `NameSlot::Top`; a return type
  takes `NameSlot::Return`, which also passes through references, tuples, arrays, slices,
  collections and `Option`/`Result` arguments. Closures, enum payloads, type aliases, user generic
  arguments, constants, trait declarations, `@grad`/`@gpu`/`@kernel` signatures and trait impl
  methods refuse names. A type alias is refused by the parser (`DynamicNameInAlias`), since
  aliases are expanded before this checker runs. Every name a return type writes must be named by
  a parameter (`DynamicNameUnbound`, `refuse_unbound_return_names`).
- *Scope* (`type_checkers/dynamic_names.rs`). A name is in the symbol table under the key `?B`,
  so the block scoping of variables governs it. A signature's names come into scope at body entry;
  the fresh names of a `val`/`mut` annotation, a constructor's `dims:` and `.as_shape` come into
  scope where they bind. A name bound from another name records that name (`Type::Generic`) and
  reads as its target (`canonical_dynamic_name`), so both spellings are one run-time value. A
  variable, parameter or constant of the same identifier is `DynamicNameConflict`. A dynamic name
  read as a value is a `u64` (`expressions/mod.rs`).
- *Binding and checking.* `ArrayLen::satisfies` (R5): an expected `?` accepts any extent, an
  expected `?B` only `?B`, and a literal or parameter only an equal extent. Binding sites (call
  arguments, annotations, struct literals) see the names anonymized (`anonymize_dynamic`), so any
  extent is accepted there and the run-time check is the value's. A call's result takes each name
  from the first argument that carries it and is not `?` (`bind_dynamic_names`,
  `dynamic_call_result`). Through tensors, tuples and borrows any extent carries over; inside any
  other type (an `Option`) only a dynamic one does, and a static one is `?`, matching the type
  lowering gives the result (`substitute_dynamic`). `unify_array_len` accepts any extent at a
  dynamic parameter axis. A
  field read or write sees its field anonymized. An annotation binds its fresh names after its
  initializer is checked (`bind_annotation_names`), and the variable keeps the names it wrote.
- *Operators* (R8). `ArrayLen::aligns_with`: axes combine when equal and not an anonymous `?`, so
  `?` joins nothing, not even `?`. A dynamic axis joins only the same name; a literal 1 never
  stretches it. A failed join with a dynamic axis is `TensorDynamicAxisMismatch`, whose hint names
  `.as_shape::<[...]>()`, and the same rule applies to element-wise operators, compound assignment,
  `@`'s contracted and batch axes, `.zip`, and every einsum letter and ellipsis axis.
- *Single-operand operations* (R9) keep the operand's axis and its name: `.clone()`, `.to`,
  `.detach`, the math methods, the reductions, `.sort`/`.argsort`/`.topk` (`k` checked at run
  time), `.map`/`.zip`/`.reduce`, `.t()`, `.permute`, `.flat(i)`, and indexing (a position and `..`
  keep their axis, a constant range takes its static extent with `end` checked at run time,
  reversed or stepped as well, since it reads at constant positions too). `.reshape` and
  `.flatten` are in the shape paragraph below. Unary `-` on a tensor is refused for static tensors
  too (`InvalidOperator`), so it is not a dynamic gap. A literal, `Tensor::from` and a kernel
  parameter keep `reject_dynamic_extent` (`TensorDynamicExtent`).
  Run-time checks (the panics of R7) are emitted by lowering and the backends, not decided here.
- *Narrowing* (R11, `check_as_shape` in `tensor_shape.rs`). `.as_shape::<[...]>()` takes an owned
  receiver (`TensorAsShapeBorrowed` otherwise) of equal rank (`TensorAsShapeRank`), and its axes
  are literals, extent parameters, `?` or `?B` (`TensorAsShapeEntry` for a splice or an extent
  expression). A fresh name takes the receiver's extent at its axis and is in scope after the
  expression, whatever the narrowing answers. The result is `Option<Tensor<T, [...]>>`.

### Traits
**The derivable traits** (`derivable.rs`). The prelude declares `Copy`, `Clone`, `Debug` and
`Hashable` as ordinary traits, so a hand-written impl goes through conformance and a bound
dispatches through `resolve_generic_trait_method`.
`PartialEq` stays the operator lang-item, since `PartialEq<Rhs = Self>` needs trait type
parameters; `is_checkable_bound` still checks a bound naming it, or `Comparable`, at the call. A bound is met
through `satisfies_bound`: a type parameter by its own bounds, anything else by
`implements_without_impl` (a scalar, `string` or a deriving struct, per trait) or by
`trait_impls`. A `&T` meets `Copy` and `Clone`, and `Debug`, `PartialEq`, `Comparable` and
`Hashable` whenever `T` does, by forwarding to the referent; a `&mut T` meets nothing. Lowering
keeps a `.clone()` receiver declared in a type parameter from reading through to the referent
(`hir-lowering`'s CONTEXT, the declared receivers). A derive over a `&S` field reads through it
the same way. A scalar meets the arithmetic, bitwise and `*Assign` operator traits its operators
define (`scalar_implements_operator`), with `Rhs` and `Output` the scalar itself. `type_implements_trait` stays nominal: it answers return-position `impl Trait`, where a
derive has no method to stand behind it. `&T` to `&dyn Trait` coercion reads `satisfies_bound`,
since lowering supplies a derived or builtin implementor's vtable; a `&string` is refused there,
its reference being a fat pointer no trait object can hold. The map
key rules read `satisfies_bound`, so a derived `PartialEq` + `Hashable` struct is a key, and so is
a type parameter bounded by the map's traits and `Copy`. `.eq(&rhs)` is typed by
`check_supplied_trait_method` on a receiver with built-in `==` and no `eq` of its own, and on a
type parameter bounded by `PartialEq` or `Comparable`; lowering turns it into the binary `==`.
`{x:?}` on a struct accepts a hand-written `Debug` as well as the derive, and on an enum, a
newtype or a `T: Debug` parameter accepts the trait (`debugs_by_trait`).

**The numeric families** (`numeric_bounds.rs`). The prelude declares `Numeric: Copy` (with
`zero()` and `one()`), `Integer: Numeric` and `Float: Numeric` (with `from_f64`), and
`implements_without_impl` answers them for the scalars through `scalar_in_family`; an `impl` of
one outside the prelude is `NumericFamilyImpl`. Every check that used to ask a scalar predicate
asks `is_arithmetic`, `is_integral` or `is_floating` instead, which also answer for a type
parameter carrying the bound: the operators, the tensor element checks (broadcast, reductions,
sorts, `einsum`, `.map`'s result, compound assignment), the scalar methods, `.to_checked` /
`.parse` targets and interpolation. A literal takes a bounded parameter's type when it fits every
instance: an integer literal under `Integer` must fit both `i8` and `u8`, a float literal under
`Float` must fit `f16`. Each instance is lowered at its concrete type, so nothing past the checker
knows the families exist except lowering's `T::zero()` / `T::one()` / `T::from_f64` and its
bound check for an instance's impl.

**Associated functions through a bound.** `T::f(args)` with `T` in `generic_scope` goes to
`check_bound_assoc_call`, which finds a receiverless `f` on one of `T`'s bounds or their
supertraits through `resolve_generic_trait_method`; lowering calls the type argument's own.

**Supertraits.** `TraitInfo.supertraits` holds the direct list, each binding kept open as
`open_trait_signature` keeps a signature. `generic_bounds` stores what was written and every
reader goes through the relation: `trait_closure` and `param_traits` answer by name,
`param_bounds` spells each supertrait out as a bound with its bindings filled in, and
`trait_member` finds a method on a trait or the nearest supertrait, for `dyn` receivers.
`supertraits_of` is the one entry point, and it also answers `Comparable: PartialEq`, which has no
declaration. Elaborating on read, not when a bound is stored, keeps a call's bound check reporting
the trait the program wrote, and leaves bounds read before pass 1d untouched.
`type_implements_trait` asks for the supertraits as well as the impl: a generic impl answers for
its instances by name only, so an instance can fall short of what the template met.

A subtrait **inherits** its supertraits' associated types. `visible_assoc` is what a trait can
name: its own, then each one exactly one trait in its closure declares (an own declaration
shadows, two declaring supertraits leave the name to neither). Every reader of a trait's names
goes through it: a signature's `Self::X`, a bound's `Trait<X = T>` (`resolve_bounds`), the
placeholders `open_trait_signature` holds open, and conformance. An `impl Sub for C` has the
inherited types in scope from `ImplDef.inherited_assoc`, which module resolution fills from
`impl Src for C`, and records them in `impl_assoc` under `Sub` as well, so a bound on the
subtrait is checked against the same pair as one on the supertrait. `param_bounds` moves a
binding both ways: `T: Sub<Item = u32>` passes `Item` down to the `Src` bound, and the `Sub`
bound takes it back from whichever bound holds it, a fixing supertrait list (`trait Numbers:
Src<Item = u32>`) included.

`traits` (name → `TraitInfo` of resolved method signatures), `trait_impls` (the `(trait, type)`
pairs with an impl), `impl_assoc` (`(trait, type)` → what that impl bound each associated type
to), and `generic_bounds` (type-parameter → `BoundInfo`s, live inside a generic definition)
carry the trait system. `register_impl` calls `check_trait_conformance` for any
non-lang-item trait impl: every required method present (`MissingTraitMethod`), each impl method a
trait member (`NotATraitMethod`) with a matching signature (`TraitMethodSignatureMismatch`), or
`UnknownTrait`. Method dispatch resolves `obj.m()` on a bounded type parameter via
`resolve_generic_trait_method`. A parameter whose every written bound named an unknown trait has
an empty `generic_bounds` entry; a method call on it checks its arguments and returns `Unknown`
silently, since the unknown trait was reported where it was written. Traits are otherwise fully erased: the parser injects default
methods into impls, so they check as ordinary methods.

**Generic trait methods.** A `TraitMethod` declares `generics`, `lifetimes` and
`where_predicates`. `open_trait_signature` resolves one with `Self` and each associated type held
open as `Type::Generic` placeholders spelled `Self` and `Self::Item`: substitution is by name, and
the type standing for them can be a parameter spelled like the method's own. Conformance
(`expected_trait_types`) compares the two lists per position, kind, bounds (`same_bounds`, in any
order) and `where` (`same_predicate`), then fills the signature in one simultaneous substitution:
own names to the impl's, `Self` to the impl's type, each associated type to its binding.
A call through a bound (`BoundMethod::Generic`) keeps the method's names and carries the
placeholders' values in `GenericFnSig.fixed`, which seeds `subst` before inference. A bound's
by-value receiver moves, generic or not (`trait_method_sig`). `trait_object_safety` refuses a
trait declaring a generic method.

**`Self`.** The parser replaces `Self` inside every `impl`, so a `Type::Named` spelled `Self`
reaching `resolve_type` is a trait's own or misplaced. `self_type` answers it: the implementing
type while `register_impl` runs conformance (for a generic impl that is the template, which is
what `Cell<T>` under the impl's parameters names), and `Generic(T)` while `resolve_generic_trait_method` reads a signature
through `T: Trait`. With `self_type` unset it is `SelfOutsideImpl`. `register_trait` treats a
`Self` position like an associated-type one: left `Unknown`, with `resolved_per_use` set so every
use re-resolves `TraitMethodSig.decl`. A method naming `Self` outside its receiver makes the
trait not object-safe (`trait_object_safety`): the vtable cannot know the erased type's size or
which type a `&Self` argument is.

**Associated types.** `TraitInfo.assoc_types` lists what a trait declares (`type Item`);
`self_assoc` holds what the impl under check bound each one to, installed by `enter_impl_assoc`
around both `register_impl` and `check_impl` and consulted by `resolve_type` for a
`Type::Named` spelled `Self::Item`. A declared position is *not* a type at the declaration:
`register_trait` leaves it `Unknown` and keeps the signature as written in `TraitMethodSig.decl`,
which `trait_signature_mismatch` then resolves per impl, so the trait's `Self::Item` is compared
as the type that impl chose. Conformance also requires every declared name bound
(`MissingAssociatedType`) and nothing else bound (`UnknownAssociatedType`); an unbound path
anywhere else is `UnboundAssociatedType`. A trait declaring an associated type is **not
object-safe** (`TraitNotObjectSafe`): a trait object erases the implementor, and nothing else
says what the member is.

**Constrained bounds.** `T: Trait<Assoc = U>` is resolved by `resolve_bounds` (in
`declarations/mod.rs`) into `BoundInfo { trait_name, assoc }`, in a second pass over the
parameter list so a constraint may name another parameter of the same list; a binding the trait
never declared is `UnknownAssociatedType`. `resolve_generic_trait_method` then types a call
whose signature names an associated type by installing the bound's constraints as `self_assoc`
and re-resolving `TraitMethodSig.decl`: the same per-impl re-resolution conformance does. A
bare bound leaves the position open and still reports `UnconstrainedAssociatedType`. At the call
site `check_trait_bounds` substitutes the constraint with what the call inferred, and
`check_assoc_bindings` compares it against `impl_assoc` for the concrete type argument (or, for a type parameter passed through from an enclosing generic, against that
parameter's own bound), reporting `AssociatedTypeBoundMismatch`; `resolve_impl_return` runs the
same check for return-position `impl Trait<Assoc = U>`. A parameter the arguments leave
unsolved is read off a bound whose constraint names it: `infer_from_bound_bindings` (in
`expressions/calls/generic_calls.rs`) repeats until nothing changes, taking `bound_assoc_type` of each bound
whose own parameter is already solved (`impl_assoc` for a concrete type, the enclosing bound for
a type parameter), so a chain of bounds resolves in any order.

**Lang items** are compiler-known traits the user only ever writes an `impl` for:
- `Drop`: `register_drop_impl` requires exactly the destructor `drop(&mut self)` (no params, no
  return, else `InvalidDropImpl`) and `T` must not be `Copy` (`DropTypeCannotBeCopy`). No Drop
  state is kept on the checker; the backend recomputes the Drop-type set from the AST.
- The **operator traits** (`Add`, `Sub`, `Mul`, `Div`, `Rem`, `Neg`, `BitNot`, `BitAnd`, `BitOr`,
  `BitXor`, `Shl`, `MatMul`, `PartialEq`, `Comparable`, the nine `*Assign`), defined in
  `type_checkers/operator_traits.rs`, each with an `OperatorForm`. These lang-items have no
  declaration, so `register_operator_impl` checks what one would state: the method's shape per
  form (`TraitMethodSignatureMismatch`), every required method (`MissingTraitMethod`; the
  parser has already injected `ne` / `le` / `gt` / `ge`), and a declared `type Output` equal to the
  method return (`AssociatedTypeMismatch`). `record_operator_method` maps `(type, operator)` to the
  method name in `operator_unary_impls`, and to the list of method names, one per impl, in
  `operator_binary_impls` or `operator_assign_impls` (`Add` and `AddAssign` key the same
  `BinaryOp`, so the last is its own table), per generic instance too; the signature is read
  from `functions`. A type implements a trait once per argument list: module resolution names a
  later impl's methods `add#2` (`operator_method_base` strips the suffix wherever a name is
  matched against the trait), and a method whose right operand type an earlier impl already
  takes is `DuplicateOperatorImpl` at the second impl. With several impls the right operand
  picks one: `select_operator_method` types it without an expectation, takes the impl whose
  `Rhs` it is assignable to (a comparison matches the referent), lets a bare literal take the
  first impl whose `Rhs` is a number of its kind, and passes it as an argument; no match is
  `InvalidBinaryOperator`. A method call on such a type (`a.add(&b)`, `h.add_assign(4)`) picks the
  same way: `trait_arg_overloads` lists `add`, `add#2`, ... from `impl_methods`, and a one-argument
  call goes through `select_operator_method` after the receiver checks of the first impl (every
  impl of one trait takes `self` alike); no match is a `Mismatch` against the first impl's
  parameter. **Through a bound**, `check_binary_expr` / `check_unary_expr` / compound assignment
  give a type parameter the operator of a bound naming its trait (`bound_operator_result`): the
  right operand is checked as `T` (`Rhs` is always `Self` in a bound), and the result is the
  bound's `Output` binding, or `Generic("T::Output")` when the bound leaves it open, a type that
  meets nothing but itself. `operator_output` answers what a concrete type binds `Output` to, which
  the call's bound check compares with the binding. The method form (`a.add(b)`) is not given
  through a bound. The derived `==` uses a hand-written `PartialEq` only when the first
  impl compares the type with itself. `check_binary_expr` resolves the method from
  the left operand alone, **before** the tensor and built-in paths, and `check_operator_call`
  treats the operator as the call: the receiver moves first through `record_consumed_receiver`,
  so `a + a` is a use after move, and the right operand goes through `check_call_args`. A
  comparison instead reads its right operand, bare or borrowed, and moves nothing. A type
  parameter takes the orderings from a `Comparable` bound; the arithmetic traits give it none.
  A `Numeric`, `Integer` or `Float` bound gives it the built-in operators of its family.
- **By-value tensor operators** (`type_checkers/tensor_broadcast.rs`) run **before** the
  operator-trait and built-in numeric paths, on either operand being a tensor or a borrow of
  one. `broadcast_shapes` joins the two shapes: aligned at the trailing axis, an extent of 1
  stretched across a wider one, a lower-rank operand supplying the innermost axes. A shape
  parameter's extent is never the axis that stretches (whether it is 1 is unknown until the
  instantiation) but is stretched into, since a literal 1 on the other side is known. A pair
  that does not join is `TensorBroadcastMismatch`, or `TensorDynamicAxisMismatch` when a dynamic
  axis is the reason (`record_axis_join_failure`; see Dynamic shapes); the five arithmetic
  operators, `@`, the six comparisons and `&` / `|` / `^` are defined (`InvalidBinaryOperator`
  otherwise); an arithmetic operator's element must have arithmetic
  (`TensorElementNotArithmetic`); and an owned operand is moved once the operands are
  known to combine, so a rejected operator does not also report a use-after-move.
  A comparison or `&` / `|` / `^` (`is_mask_operator`) answers a mask, `Tensor<bool, S>` over the
  joined shape. An ordering needs arithmetic elements, `==` / `!=` take arithmetic elements or
  two masks, and `&` / `|` / `^` take masks only (`TensorMaskOperand`). A `bool` scalar
  broadcasts beside a mask under `&`, `|`, `^`, `==` and `!=`. `~` on a mask is the unary arm in
  `expressions/operators.rs`; `!` stays `bool`-only.
  A scalar operand carries the element's own type: `tensor_element_expectation` types the
  right operand by the left tensor's element, and `scalar_broadcast_expectation` does the same
  in reverse for a literal written to the left of a tensor BINDING, which is the one place a
  syntactic lookahead is used (a speculative `check_expr` would record the discarded attempt's
  diagnostics). A bare literal left of anything else is re-typed once the right operand is
  known: as the element beside a tensor (`0.5 * make()`), and as the right operand's own type
  beside a scalar of its kind (`0.5 * x` with `x: f32`, `3 * n` with `n: i64`;
  `literal_follows_right_operand`, which leaves out `<<` and never turns an integer literal
  into a float). `hir-lowering` repeats the rule, or the literal would lower at its default.
- **`@` is the one tensor operator that is not element-wise.** `matmul_shape` (same file) is
  reached instead of the broadcast join. The two trailing axes of each operand are the matrix and
  contract rather than stretch: inner axes that agree give `[.., M, K] @ [.., K, N]` ->
  `[.., M, N]`, taking the left operand's row axis and the right operand's column axis with their
  names. The axes in front are batch axes and go through `broadcast_shapes`, so a splice may
  stand for them (`[..S, M, K] @ [..S, K, N]`) but not for a matrix axis (`TensorSpliceRank`).
  Anything else (a rank below 2, a scalar operand, a disagreeing inner extent, disagreeing axis
  NAMES on the contracted axis, batch axes that do not broadcast) is `TensorMatMulMismatch`.
  `ArrayLen` equality is what compares the inner axes, so `matmul<M, N, K>` checks its repeated
  `K` once at the declaration rather than per instantiation. A dynamic contracted axis joins only
  the same name on the other operand (`TensorDynamicAxisMismatch`), because the contracted axis
  bounds the loop even though it appears in neither operand's result. Everything
  after the join (the element-arithmetic check, the move recording) is shared with the
  element-wise operators. A user type reaches `@` through the `MatMul` operator trait instead.
- **Compound assignment** (`Stmt::Assign` with `op: Some(_)`) implements the operator-trait
  dispatch rule in `type_checkers/statements/places.rs`. A place whose type has a `*Assign` impl
  goes to `check_operator_assign`: the value as a call argument first, then the place read and
  borrowed as a `&mut self` receiver. A tensor place routes to
  `check_tensor_compound_assign` (`type_checkers/tensors.rs`), the compiler-known `*Assign`
  implementation; every other place re-forms the `Expr::Binary` desugar over `Place::to_expr()`
  and checks it as an ordinary store, which is what keeps a by-value operator impl reachable
  through `+=`. The
  tensor path checks the operand **before** the target's mutability, which is the evaluation
  order the language specifies; requires the element to have arithmetic
  (`TensorElementNotArithmetic`; a half-precision element has it, as it has
  the by-value operators, a half scalar broadcast against a half tensor, and the reductions),
  a `bool` target taking `&=`, `|=` and `^=` alone, from a mask or a `bool`; and moves an owned operand, so a right-hand side that moved the target
  itself (`w += w`) is `UseOfMovedValue`. The operand is accepted by
  `compound_assign_operand_fits` (`tensor_broadcast.rs`), which takes the by-value operator's
  broadcast rule with one asymmetry the in-place write forces: the join has to come back as the
  TARGET's shape, so an operand may be stretched up to it but never past it. A scalar of the
  element type is accepted the same way, which is what makes `w *= 2.0` the scalar broadcast.

**Dynamic dispatch.** `resolve_type` delegates to a private `resolve_type_ctx(ty, behind_ref)`
whose flag is set only by the `Reference` arm, so a bare `dyn Trait` is
`DynTraitNotBehindReference` while `&dyn Trait` resolves after `trait_object_safety` checks every
method takes `&self`/`&mut self` (`TraitNotObjectSafe`). `assignable(found, expected)` is ordinary
compatibility **plus** the implicit unsizing to a trait object, and backs the call-argument,
return, annotated-binding and struct-literal field checks: a `&T` coerces to `&dyn Trait` when it
meets the trait and binds each associated type as the object says (`binds_assoc`), and a `&dyn Sub`
to `&dyn Super` when `Super` is in `Sub`'s supertrait closure (`upcasts_to`), `&mut` alike.
`Type::DynObject(name, assoc)` carries the `dyn Trait<Assoc = T>` bindings; an object leaving one of
its trait's associated types (its supertraits' included) unbound is `UnboundDynAssociatedType`,
and a binding the trait does not declare is an error too. A method call on a `DynObject` receiver
types against the trait's declared signature, through `dyn_member`, which re-resolves a signature
naming `Self::Assoc` with the object's bindings. Return-position `impl Trait` resolves transparently to the type
the body produces, so callers see the concrete type at zero cost. `resolve_impl_returns` takes
each such signature out of `functions` / `generic_funcs` and checks the body with its tail typed
against nothing (`probe_body_type`), keeping no error or warning; a clean check gives the type,
which must implement the trait and meet its `Assoc = T` bindings. A method's body is opened with
`enter_method_body`, the prologue `check_impl` uses, and the method is in `self_borrowing_methods`
whenever it takes `&self` or `&mut self`. A body calling an unresolved function fails, and one
calling an unresolved method types as `Unknown`; either waits for the next round, so order does
not matter and a body depending on its own
result never resolves (`ImplReturnNotInferable`, also for a body ending in no value; a body with
errors of its own is left to pass 4). A failed check forgets the struct and enum instances it
made, since an instance reports its errors only when it is made. Pass 4 then checks the body
against the type found. A method of a generic `impl`, or one with type parameters of its own,
is probed once over the placeholders, with the impl's parameters in scope, under the key its
registration used (`impl_owner`: a pattern impl's is the instance it spells). An instance made
before that copied the template's `Unknown` return, so `refresh_instance_methods` substitutes
the resolved one into each instance's signature; a later instance copies it.

A trait method's `impl Trait` is taken out of its declaration (`split_impl_return`) into
`TraitMethodSig.opaque`; the signature's return is `Unknown`. Each impl writes the same
`impl Trait` (`opaque_return_mismatch`, part of conformance) and its body is resolved like an
inherent method's. A call through a bound `T: Tr` (`resolve_generic_trait_method`) returns an
opaque placeholder, `Type::Generic("impl Shape from T::make")`, whose bounds sit in
`opaque_bounds`; `param_bounds` and `param_traits` read them, so the result meets the named
traits and nothing else. Such a method makes its trait not object-safe. Errors:
`ImplTraitNotAllowedHere`, `ImplReturnNotInferable`, `ImplReturnDoesNotImplement`.

### Closures
`type_checkers/closures.rs`. `check_closure` types an `Expr::Closure` as
`Type::Function { params, ret, mode }`, given the function type its context expects (`check_expr`
passes `expected` through when it is one; `Unknown` in it fixes nothing). A parameter takes its
annotation, else the context's type, else is `ClosureParamNeedsType`. The return type is the
annotation, else the context's, else the body's: a single expression's type, or a block's last
expression or trailing `if`/`else` (`infer_closure_block`), with `Void` for a block ending in any
other statement. `inferring_closure_return` makes a `return` in a body typed by itself
`ClosureBlockNeedsReturnType`. The built-ins give their closure its element types through
`closure_context`, which leaves every position the literal annotates `Unknown` so the built-in's
own diagnostic still reports it; an unannotated `.reduce` accumulator types the seed first,
against the element type. `hir-lowering` reads the same contexts the same way. Two parameters
with one name are `VariableAlreadyDefined` at the second, as in a function's list. Module
constants and functions are referenced directly, not captured.

`settle_captures` runs after the body is checked, because two uses decide a capture's mode that
only the check sees: a move out of it (`moves_since` against a snapshot taken before the body)
and a `&mut self` call on it (`mut_receivers`, the log `check_mut_self_receiver` appends to). A
capture the body writes (an assignment rooted at it, a `&mut` of it, such a call) is borrowed
`&mut` and makes the closure `FunctionMode::Mut`; a `Copy` one it only reads is copied and holds
nothing; any other is borrowed `&`. A capture taken by value is moved out of its source
(`record_move`): every non-`Copy` capture of a `move` closure, and any the body moves out, part
or whole, which `ClosureCapture::record_moved` writes onto the literal for lowering. The place a
body ends with is moved like a function's result (`move_closure_result`), so `|| s` is such a
move. A closure
whose body moves a capture is `FunctionMode::Once`, and `refuse_once_per_element` keeps a `once`
value out of a built-in that calls per element. Inside a `@kernel` body a closure (the
`partition` literal) runs in place over the thread's own slots, so it reads and writes its `Copy`
captures where they live and takes no other kind (`ClosureCapturesNonCopy`). The transient
borrows the enclosing statement had in flight are restored after the body (its own statements end
them as they go), then each borrowed capture takes its borrow (`borrow_capture`), transient until
`hold_carried_borrows` makes the initialized binding hold it, as `val r = &x` does.

A closure that borrows is a holder like any other: `borrowing_closures`, keyed by the literal's
span, lists what each borrows, and `tail_borrow_targets` collects every literal in a value, however
nested, so `hold_carried_borrows` attaches those borrows wherever the value lands. A call's result
takes what its callee holds as well as its arguments' (`|| || s.len()`). An `Fn` capture the body
only reads is a copy (`shared_function` in `settle_captures`, recorded through
`ClosureCapture::record_moved` because HIR has no mode): a borrow would point at this frame's slot,
and the closure `compose(f, g)` returns outlives that frame. `may_hold_borrow` is the holder predicate
(`type_holds_reference` or `holds_function_value`).

A closure's borrow points at the binding's slot, so a borrow of a reference parameter or `self`
outlives the call by `current_fn_outliving` when the slot does not. `hold_frame_slot` records a
second place beside it, one `is_local_to_function` always counts as local (`is_frame_slot`), and
`inherit_borrows` carries it to every copy. A literal in an escape walk needs none of this: any
entry in `borrowing_closures` is refused, and its reads are checked as bindings.

A closure's parameter whose type holds a reference borrows its argument for one call only. It
carries a `'closure` origin mark (`hold_closure_param_origin`) placed in the parameter scope, so a
capture (a holder declared outside the closure) that takes it outlives the mark:
`refuse_outliving_borrows` reports `ClosureParamOutlivesCall` for `held.push(x)`, `r = x` or
`slot = Some(x)`. A binding the body declares is deeper and may hold it, and
`borrows_from_scope` skips the mark, so the closure may return its parameter.

A function-valued parameter may be a plain function that holds nothing, so its store is judged
per call. It carries a `'fnparam` mark (`hold_fn_param_origin`) that `refuse_outliving_borrows`
skips. When the closure's body ends, `take_fn_param_escapes` collects the captures that took the
mark into `function_sinks`. A capture the closure takes by value is its own environment, so the
literal goes into `self_sinking_closures`, and `hold_carried_borrows` gives a binding holding it
the `'fnsink` mark (`hold_self_sink`). At a call through a function value, `function_sinks_of`
reads the callee's root binding: the sinks among its exclusive borrows, plus the binding itself
when it carries `'fnsink`. Each sink then holds what every function-valued argument carries
(`hold_stored_function_args`), and a borrow that dies first is `BorrowOutlivesPlace`. Copies,
containers and structs inherit both the exclusive borrows and the mark, so a call through any of
them is judged the same way. A call that receives such a closure as an argument may call it with
the call's other function values, so `hold_forwarded_arguments` applies the same rule to them.

`refuse_dying_borrows` is the rule for a value leaving a scope (`BorrowLeavesScope`), run with the
scope still open, since afterwards a name means nothing or an outer shadowed binding. It runs on a
block's tail (`check_block_expr_type`), an arm's body and a closure's result. A place reached through
a reference is a reborrow, judged by what the reference holds. Under elision a method's reference
comes from its receiver, so `m.get(&key)` may end a block declaring `key`; a free function's comes
from any argument. A `break` value is checked against the loop it leaves (`carry_break_borrows`): a
borrow of a binding the loop declares is `BorrowLeavesScope`, and the rest are resolved to places
at the `break`, while a binding the value copies is still in scope, and kept on the loop's
`LoopContext`. A checked value `loop` files them under its span (`loop_break_borrows`), and the
walk reads a `loop` there, so the holder of its value takes them. A borrowing closure's captures
are among them, so a `break` may carry one.

A value that stays in its call is scope-bound (`scope_bound_closures`, a set of literal spans, and
`SymbolInfo::scope_bound` on a binding holding one): a `mut` function parameter of a function, method
or closure (`bind_function_param`), and a closure capturing one, `move` or not. It may be checked only in `function_value_slot`: the whole
initializer of a binding, a whole argument to a function-typed parameter (`check_receiver_call_args`,
`check_generic_call_with`), or a callee. A tensor traversal and a `for`-head adapter open it for a
bare binding or a closure literal (`function_value_position`) through `check_per_element_callee`,
which lends what the built-in walks (the iterable, a range's bounds, a traversal's operands) while
the literal is checked, so a literal writing one meets `CannotMutablyBorrowWhileBorrowed`.
A `for` head's literals keep their borrows for the loop under the hidden `$adapters` holder
(`hold_adapter_borrows`), so the body cannot write what they read. Anywhere else:
`ScopeBoundClosureStored`. A closure holding a reference that came in through a parameter is
not scope-bound (LIM-264 closed it): it carries the parameter's origin mark, so it may be
returned, and `report_if_escapes` refuses storing it into a `&mut` parameter's referent that
holds function values only (`store_keeps_conservatively`, the body's side of the
`hold_argument_stores` rule that keeps a plain `&` argument out of such a holder), so
`opt.step(&batch)` with a function-valued field still leaves `batch` free.

`Type::Function`'s `mode` makes `is_compatible_with` directional (a
value fits a slot of its own mode or a stronger one), a `once` value is move-tracked, and a call
through a `once` binding moves it (`consume_once_callee`).

The walk is scoped (`FreeVars`
keeps one set per block, arm, loop body, `val`-`else` branch and inner closure), mirroring
`hir-lowering`'s capture walk so the two agree: a name the body binds hides an enclosing one
only after the binding and inside its scope, so a read before a shadowing `val`, in a sibling
arm, or outside an inner closure that binds the name is a capture. The body is checked with
`current_function_return_type` redirected to the closure's return type, so an early `return` binds
to the closure, and with `loop_stack` emptied for the same reason: an enclosing loop is not a
`break` target from inside a closure, so one written there is `BreakOutsideLoop`. Both are restored
afterwards. `check_plain_call` dispatches a call on a local binding of function type before it
looks for a generic or ordinary function of that name, in `hir-lowering`'s order: only a newtype
constructor outranks a local, so a parameter `f` is never mistaken for a declared `func f<T>`.

A non-generic function's bare name types as its `Type::Function` (BUG-071); only a generic one
is `FunctionUsedAsValue`, having no single type until its type arguments are named.

A closure's environment is a counted heap block the backend shares between copies, so a function
value that is not scope-bound may be returned, stored in a holder, or stored through a reference.
BUG-072's frame-bound rule guarded that, and the holder rules above cover it. `holds_function_value` walks a type through struct fields, enum
payloads, newtypes, arrays and tuples for `hold_carried_borrows`. A callee may keep a function
value, so `check_pool_retention` judges a closure argument by its captures like any other.

### Function values and composition
`expressions/compose.rs`. `check_instance` types `f::<T>` and `Cell::new::<T>` named as a value:
the generic's signature (`assoc_generic_signature` for an associated function, a generic type's
parameters ahead of the function's own) under the turbofish, its bounds and `where` predicates
checked (`instantiate_signature`). A method there is `InstanceNotAValue`: a bound method is a
value only as an operator's operand, where `bound_method_signature` names a generic one's
instance the same way. A composition reaches the checker as the closure the
parser built, so captures, modes and the scope-bound rule are the closure rules. `check_closure`
asks `compose_param` for that closure's parameter type when no context fixes it: the first
stage's first parameter, read from its signature without checking it (errors from that read are
dropped, the call in the body reports them). A bound builtin method has no declared signature,
so `builtin_method_param` reads its parameter from the tables that type the call: a collection
method (`collection_method_param`), integer wrapping, saturating and checked arithmetic and
`shr`, float `.pow`, and a derivable trait method supplied without an `impl`
(`supplied_trait_signature`). A generic stage without a turbofish, or a bound method none of
these covers (`register_with_pool`), is `ComposeParamUntyped`, and the body is then
not checked, since it would only repeat the error. Later stages are ordinary calls, so a generic
or an unannotated closure there infers from the stage before it. `check_closure_call`
(`expressions/calls.rs`) checks a closure literal called in place with an unannotated parameter:
arguments first, then the literal with their types as its context.

### Fallible types
`fallible_kind` (`expressions/operators.rs`) is the shared resolver, so `?` and `??` accept exactly
the same set of types. It resolves a type to an `Option` / `Result` instance through
`enum_instance_base`: a shadowing non-generic declaration is its own base. `void` and the empty
tuple are compatible both ways (`is_compatible_with`), since a function returning nothing returns
`()`, so a fallback calling one fits a `Result<(), E>` payload.

- **`??`** is routed to `check_null_coalesce` **before** the shared operand check, because the
  operator is not operand-symmetric: the right side is typed by the left's *payload*, not by the
  left. `fallible_payload` returns the `Some`/`Ok` slot-0 type; anything else is
  `NullCoalesceOnNonFallible`. The `Result` error payload is deliberately unconstrained: `??`
  discards it. A mistyped fallback is an ordinary `Mismatch`. The left operand is moved: `??`
  yields the payload itself, so an owning `Option` read twice through it is `UseOfMovedValue`.
  A fallback that diverges (`expr_diverges`: `panic`, `unreachable`, a block ending in `return`,
  `break` or `continue`) types the expression as the payload, which is how a value is unwrapped.
  A payload that is a borrow of a `Copy` type, beside a fallback that is not a `Reference`
  expression, is read through: the fallback is checked against the referent, and when it is one,
  the expression is that value (`m.get(k) ?? 0` is an `i32`). Lowering mirrors the rule with a
  `Deref` of the arm binding.
- **`?`** (`expressions/try_expr.rs`) types `Expr::Try` as the operand's success payload after two
  checks. The operand must be fallible (else `TryOnNonFallible`), and
  `current_function_return_type` must be an instance of the SAME fallible enum, since that is
  where the failure goes (else `TryOutsideFallibleFunction`, which also covers propagating an
  `Option` out of a `Result` function, since the two do not convert). For `Result`, the operand's `Err`
  payload must already equal the function's, reported as an ordinary `Mismatch`: the spec forwards
  the error with no implicit `.into()`, so `.map_err(...)` is the explicit conversion path.
  Success payloads are unconstrained; only the error types must agree. The operand is moved,
  for the reason `??` moves its left side.
- **`val-else`** (`val_else.rs`). `check_val_else` checks the scrutinee, runs the pattern through
  `check_pattern`, checks the `else` branch in its own scope, and only THEN defines the pattern's
  bindings in the enclosing scope, so the branch cannot see bindings its own failure means were
  never produced. `else_binding_type` resolves the scrutinee through `enum_instance_base`: a
  `Result` binds the `Err` payload, an `Option` is `ValElseBindingOnOption` (its failure variant is
  empty; `|_|` and the omitted form are filtered out before the check), any other type binds the
  scrutinee itself. A local `stmts_diverge` walk enforces `ValElseMustDiverge`.

### Pattern matching
`type_checkers/matches.rs`. `check_match` types the scrutinee (restricted to enum / integer /
`char` / `bool` / `string` / tuple / struct / array / borrowed slice, or a borrow of one, whose referent the patterns test, as
`match self` and `match *r` already did; a `&[T]` stays the borrow, since a slice has no value of
its own), checks each arm's patterns against it, introduces pattern bindings into a per-arm scope
for the guard and body, and unifies arm-body types (the first arm drives literal inference).
`check_pattern` recurses through payloads, array elements, tuple elements, struct fields and
`@`. A struct pattern names the scrutinee's struct, or the generic base of its instance; its
fields resolve against the instance and keep their privacy (`reject_private_field`), and
unlisted fields match anything. `()` matches the unit value. A string literal pattern tests a
`string`; a float literal pattern stays `UntestableLiteralPattern`. A pattern that looks inside a
value looks through a borrow of it at any depth, and refuses an owner bound past that borrow.
`check_alternative_bindings` holds every `|` alternative to the first one's names and types: the
arm has one body. `name @ P` over a move-tracked value may not bind inside `P`.
`type_checkers/exhaustiveness.rs` is Maranget's usefulness check in its witness form: `cover_of`
reduces each guardless alternative to a `Cover` row, and `witness` splits columns by constructor
(enum variants, `bool`, one array width, one slice length per pattern length plus one for all the
longer ones). A tuple or struct is one constructor, a `Cover::Product` of its fields in declaration
order, so it splits into a column per field. Guarded arms never count. An open type (integer,
`char`, `string`) reaches only the default matrix, so it needs a binding or `_`. The walk charges every cell against `MAX_STEPS`, because
usefulness is NP-complete and source is untrusted; passing the budget is a `NonExhaustiveMatch`. A pattern that binds one name twice is
`VariableAlreadyDefined` at the second binding, as in a destructuring `val`. An arm that binds a move-tracked value takes it
out of the scrutinee, so `take_from_scrutinee` records a move of an owned scrutinee and reports
`CannotMoveOutOfBorrow` for a borrowed one (a `&self` receiver, a `&Enum`, a `*r`): binding a
`Vec` payload out of a borrow freed it twice. A `val-else` follows the same rule: it moves its
scrutinee only when a binding is move-tracked, so binding only `Copy` parts leaves the value
usable. A scrutinee that `expr_diverges` is `MatchOnDivergingValue`, once: no arm can run, and the
arms' bindings take `Unknown` from the refused program instead of the enum's own parameter. Errors:
`NonExhaustiveMatch`, `UnsupportedMatchScrutinee`, `MatchOnDivergingValue`, `PatternTypeMismatch`, `MatchArmTypeMismatch`, `InvalidRangePattern`,
`VariantPatternFormMismatch`, `OrPatternBindingMissing`, `OrPatternBindingType`,
`AtPatternBindsOwner`, `UntestableLiteralPattern`, `ArrayPatternLengthMismatch`.

### Enums, newtypes, arrays, tuples
- **Enums.** `enum_defs` (name → variants with `VariantForm` and resolved fields) is filled in
  two passes: `predeclare_enum` (pass 0) reserves the name and rejects duplicates,
  `resolve_enum_variants` (pass 1a) resolves the payloads. They are split because a payload may
  name a struct and a struct field may name the enum, so neither table can be complete before the
  other's names exist. A payload may be any SIZED type, `Copy` or not; `void` and the unsized
  types are `UnsupportedEnumPayload`. `reject_recursive_enums` (pass 1e, once struct fields and
  newtype inners are resolved too) reports `RecursiveEnum` for an enum stored inline inside
  itself, through a struct, array, tuple, newtype or another enum, and clears its payloads to
  `Unknown`, because every predicate that recurses through payloads, and the backend's layout,
  would otherwise run forever. An enum is `Copy` exactly when every payload is, and
  move-tracked when any payload is (`copy_within` / `tracked_within` carry the enums in progress,
  so the recursion ends even on a reported cycle): an enum holding an owner moves. Construction: `E::V` (Path) → unit, `E::V(..)` (Call→Path)
  → tuple, `E::V { .. }` (`EnumStructLiteral`) → struct, with arity/field/form diagnostics.
- **One type namespace.** Struct, enum, newtype and trait names share one namespace. The kinds
  register in a fixed order (newtypes, enums, trait names, structs, then traits in full), and
  each checks the kinds before it (`nominal_name_taken`, and the trait check in `register_trait`),
  so a second declaration of a name is refused whatever its kind and source order.
- **Newtypes.** `predeclare_newtype` reserves each name (rejecting builtin/struct/enum/newtype
  collisions via `NewtypeAlreadyDefined`), then `resolve_newtype_inners` resolves inner types once
  all nominal names are known and rejects cycles (`CyclicNewtype`), which is what makes every
  predicate that recurses through an inner type terminate. A newtype forwards both `Copy` and
  move-tracking from its inner type. Construction `Name(value)` is handled in `check_plain_call`;
  `.0` yields the inner type in the `TupleIndex` check. A newtype is an `impl` target like a
  struct (`impl_target_type`): its methods, associated functions (`Name::f`), operator traits and
  trait impls resolve through the same tables, keyed by the newtype's name.
- **Arrays.** `resolve_type` resolves `[T; N]`, rejecting a literal `N` past `u32::MAX`
  (`ArrayLengthTooLarge`: LLVM counts array elements in 32 bits, so the backend would truncate
  it); `check_expr` handles array literals (homogeneous,
  length vs annotation; when the first element coerces to an annotated element type rather than
  matching it, as `&a` does to `&dyn Shape` or `&[i32]`, the literal takes the annotated type and
  the rest are checked with `assignable`, lowering coercing each element) and indexing (`NotIndexable` / `IndexNotInteger`); `array.len()` is `u64`;
  `Stmt::ForEach` binds by the head's receiver mode (`counted_loop_item`): a BY-VALUE
  head binds the element and, when the head is move-tracked, records a move of it, so the array
  owns nothing after the loop; `for x in &arr` binds `&T` and `for x in &mut arr` `&mut T`, for
  every element type, and the binding holds the head's borrow for the whole body. `Stmt::IndexAssignment` requires a mutable target.
  `Expr::ArrayRest { array, start, exact }` requires an array source and yields the
  `[T; N - start]` remainder, with `exact` demanding `N == start`
  (`ArrayPatternLengthMismatch`). Other errors: `ArrayLengthMismatch`, `CannotInferEmptyArray`.
- **Slices.** `Type::Slice(element)` is `[T]`, the unsized run behind `&[T]` / `&mut [T]`.
  `resolve_type_ctx` accepts it only `behind_ref`, exactly as it does `dyn Trait`, and reports
  `SliceNotBehindReference` otherwise. Two slice types are compatible when their elements are:
  a length is not part of the type. `assignable` carries the unsizing coercion
  `&[T; N]` / `&Vec<T>` / `&[T]` → `&[T]` (`unsizes_to_slice`), with mutability matching exactly,
  and every argument, return, and annotated-binding site routes through it. `.slice(range)` on an
  array, a `Vec`, or a slice yields `&[T]`; `slice.len()` is `u64`; indexing, `for x in xs`, and
  a place store all accept a slice, the last taking its write permission from the
  *reference* (`&mut [T]`) rather than from the binding's own `mut`. The reference NEAREST the
  place decides however many projections lie between them (`place_is_writable` walks the
  object chain through `nearest_reference`, typing each link with `projection_type` rather than
  re-running `check_expr`): `r[0][1]` writes through `r: &mut [[T; 2]]`, and a `mut` binding
  holding a `&[[T; 2]]` is `AssignThroughSharedBorrow`. A place rooted at no binding at all is
  `AssignToTemporary`.
  A `.slice` call registers a shared borrow of the place its receiver roots at
  (`slice_borrow_root` sees through a chain of slice calls), so a live view blocks a `&mut` of
  the source and `borrow_target_of` promotes it to a persistent borrow when it initializes a
  binding, which is what makes returning a view of a local a `ReturnsReferenceToLocal`.
- **Tensors.** `Type::Tensor { element, shape }` is the statically shaped `Tensor<T, [d0, ...]>`.
  `shape` is a `Vec<TensorAxis>`, one `{ name, extent }` per dimension. Rank and every extent are
  part of the type, so two tensors are compatible only when their elements match and their shapes
  agree axis for axis (`shapes_agree` / `TensorAxis::agrees_with`); an empty `shape` is the rank-0
  scalar tensor. An extent is an `ArrayLen`: `Fixed` everywhere concrete, `Param` inside a
  shape-generic definition, where monomorphization makes it concrete (see **Shape generics**).
- **Named dimensions.** `TensorAxis.name` is the optional `batch:` of a named shape. It is
  part of the type but not of type identity: two axes agree when their extents agree and their
  names agree *where both carry one*, so a named shape and an unnamed one with the same extents
  are interchangeable while `[height: H, width: W]` and `[width: W, height: H]` are not. That
  rule lives in one place, `TensorAxis::agrees_with`, and both `is_compatible_with` and
  `unify_tensor_shape` route through it: derived `PartialEq` on the axis is structural and
  therefore stricter, so a shape comparison never uses `==`. A repeated name in one shape is
  `DuplicateTensorAxisName` (raised in `resolve_type`, where the name's span is still to hand),
  and a disagreement is `TensorAxisNameMismatch`, which names the axis and both names because two
  transposed shapes print near-identically. `record_type_mismatch` (`type_checkers/mod.rs`) is the
  one entry point that chooses between that error and a plain `Mismatch`, so every argument,
  binding, and generic-call path tells the same story. An axis that survives an index keeps its
  name at its new extent (`TensorAxis::with_extent`), which is what lets a row of
  `[height: 2, width: 3]` annotate as `[width: 3]`. A name is also *read back* by
  `.permute` / `.flatten`, the only places one is resolved as an identifier rather than
  compared (see **Tensor shape manipulation**); HIR lowering carries the names for that one
  consumer and every backend still reads `TensorDim.extent` alone. `resolve_type` restricts the element to a fixed-width scalar (integers,
  `f8e4m3`/`f8e5m2`/`f16`/`bf16`/`f32`/`f64`, `bool`) or a type parameter, and reports `NonScalarTensorElement`
  otherwise. A parameter's type argument is checked where it is supplied:
  `substitute_tensor_element` refuses a non-scalar one at the call or annotation, and a tensor
  built only inside a generic body is refused per instance by lowering. A tensor owns
  its buffer, so `is_type_copy` is false and `is_type_move_tracked` is true: it moves on
  assignment and on being passed. `Tensor` is a prelude name a module may shadow, so the
  shape-less spelling `Tensor<f32>` reaches the `Type::Generic` arm, where an unshadowed
  `Tensor` reports `TensorShapeRequired` rather than `NotAGenericType`.
- **Tensor ownership, in `type_checkers/expressions/builtins.rs`.** Two intrinsic methods sit on
  a tensor receiver. `.clone()` is nullary, auto-derefs `&Tensor<T, S>` (the result is the
  referent, so cloning through a borrow yields an owned tensor), and moves nothing: it is the
  opt-out `UseOfMovedValue`'s own text points at. `.to(device)` takes one argument of the prelude
  enum `Device` (`DEVICE_TYPE_NAME` in `type_checkers/tensors.rs`), returns the receiver's type,
  and calls `record_move` on the receiver: it consumes the tensor. It matches on `recv` rather
  than the referent, so a `&Tensor` receiver falls through to `MethodNotFound`: a borrow cannot
  be consumed.
- **Tensor values, in `type_checkers/tensors.rs`.** Two ways in, one checker.
  An array literal reaching `check_array_literal_expr` with a `Type::Tensor` expectation is a
  *tensor* literal: `check_tensor_literal` walks the annotation's shape and the nesting
  together, so each leaf is checked at the annotation's element type (a literal is typed *by*
  it, a value that already has a type is not converted) and every axis must be rectangular.
  Wrong extent is `TensorExtentMismatch`, wrong nesting depth is `TensorRankMismatch`, and a
  rank-0 annotation is `TensorScalarNeedsConstructor`: a rank-0 tensor has no array form.
  Nothing changes when no tensor annotation is in scope, which is what keeps `[1.0, 2.0]` an
  `[f64; 2]`.
  A call whose callee is `Path { Tensor, ctor }` routes to `check_tensor_construction`, guarded
  by `tensor_name_is_free` so a program declaring its own `Tensor` keeps it. The tensor type
  comes from the turbofish's single `type_args` entry when the parser built one, and from the
  expectation otherwise; neither is `TensorTypeNotInferable`. The helpers are `zeros`,
  `ones`, `identity`, `lower_triangle`, `upper_triangle`, `random_normal`, `random_uniform`,
  `scalar`, and `from` (`UnknownTensorConstructor`
  otherwise), each with its own applicability rule reported as
  `TensorConstructorNotApplicable`: `identity` is square and rank 2 (`[N, N]` or `[?B, ?B]`, an
  anonymous `?` never square), a random fill draws only into `f16`/`bf16`/`f32`/`f64` and takes
  a `&mut Rng` first (the prelude struct by name, `check_rng_argument`), `scalar` is rank 0,
  and `from` takes the same nested literal the annotated form coerces (static only, like a
  literal). The four with open axes take `dims:`, one `u64` entry per open axis: a `?`, and a
  dynamic name not yet in scope once however often it is written. A bound name takes no entry,
  and a fresh one is in scope after the call. The entries are found by their array-literal form
  (`split_dims_argument`), so the `dims:` label itself is `argument-binding`'s to bind, which
  must seed `dims` for these constructors. `dims:` on a closed shape is
  `TensorDimsWithoutOpenAxis`; a wrong count is `TensorDimsCount`. A constructor without a
  turbofish whose expected type names a bound extent is `TensorCtorBoundNameInferred`, since
  lowering receives that type with its names erased, unless the expected type is one the
  program wrote and lowering keeps too: `written_type_sites` holds the span of each such
  expression (a `val` initializer under an annotation, a function's or method's `return`
  operand and tail, `return_type_written` being false in a closure, and the value assigned to a
  binding `SymbolInfo.annotated` marks).
- **Tensor shape manipulation, in `type_checkers/tensor_shape.rs`.** `.t()`,
  `.reshape([...])`, `.permute([...])`, and `.flatten()` / `.flatten(dims: [...])` reach
  `check_tensor_shape_method` from the builtin arm, matched on the referent: an owned receiver is
  CONSUMED via `record_move`, a borrow is read and records nothing, and the result is the owned
  tensor type either way. **Their arguments are never handed to `check_expr`**, because a `.permute`
  entry may be a dimension NAME, which the specification resolves against the receiver's own shape and
  which no value scope declares; `const_integer` folds a position or extent out of the syntax
  instead. `.t()` swaps the last two axes and needs a rank of at least 2 (`TensorTransposeRank`);
  on a spliced shape the rank guard in `resolve_builtin_method` lets it through only when the last
  two entries are axes (`swaps_written_axes`), so the swap never moves the splice; `.reshape` takes at most one `-1`
  (`TensorReshapeRepeatedInference`) and may not change the element count
  (`TensorReshapeElementCount`, `TensorReshapeIndivisible`); `.permute` names every axis
  exactly once (`TensorPermuteRank`, `TensorAxisRepeated`); `.flatten` merges an ADJACENT run
  (`TensorFlattenNotAdjacent`) and merges everything when given no argument. On a dynamic
  receiver the count is left to run time: an entry naming a dynamic name in scope is that result
  axis (`?B`), a `-1` that the counts cannot divide out is an anonymous `?`, and a merged run
  holding a dynamic axis is `?`. An unknown
  dimension name is `UnknownTensorAxisName`, which lists the names the shape does declare.
  `.t()` and `.permute` carry each axis's name along; `.reshape` and a merged `.flatten` axis
  are unnamed, a new extent not being the axis the old name documented. A `Param` extent has
  no element count, so `.reshape` / `.flatten` report `TensorShapeCastSymbolicExtent` inside a
  shape-generic definition while the two reordering methods still work. The label in
  `.flatten(dims: ...)` is bound by the checker's named-method binding (`named_methods.rs`).
- **Tensor reductions, in `type_checkers/tensor_reduce.rs`.** `.sum()`, `.mean()`,
  `.max()`, `.min()` and the positions `.argmax()` / `.argmin()` reach `check_tensor_reduce`
  from the builtin arm, matched on the REFERENT rather than on `recv`: a reduction reads the
  buffer it summarises, records no move, and so accepts `&Tensor<T, S>` where the consuming
  shape casts do not. With no argument the result is the element type; with an `axis:`
  argument it is the tensor of the remaining axes, each keeping its name, and with
  `keep: true` (the second argument, a `bool` literal, `TensorKeepNotConstant` otherwise) the
  reduced axis stays at extent 1 under its own name. A position needs its axis
  (`TensorArgReduceNeedsAxis`), takes no `keep:` and answers `i32` (`INDEX_ELEMENT`); a concrete
  axis longer than `i32::MAX` is `TensorIndexAxisTooLong`, a symbolic one is measured at the
  instance and a dynamic one at run time. The argument is read as syntax for the same reason
  `.permute`'s is (a dimension NAME resolves against the receiver's shape and no value
  scope declares it) and a negative index counts from the end, which is how the
  specification spells the last axis. The element must be an integer or `f32`/`f64`
  (`TensorReduceElementType`), an integer `.mean` being `sum / count` truncated toward zero
  in the element type; a reduced run of zero
  elements has no value to produce, `.max()` least of all, so the whole family reports
  `TensorReduceEmpty` rather than each inventing an identity. Every extent must be a number
  here: an extent parameter or a splice is reduced per instance, and a dynamic axis is reduced at
  run time, where its run length decides whether the reduction has a value. The `axis:` and
  `keep:` labels are bound by the checker's named-method binding (`named_methods.rs`).
- **Element casts, `check_tensor_cast` in `type_checkers/expressions/builtins.rs`.**
  `t.cast::<U>()` reads its turbofish like `.to_checked` (`calls.rs` lists it among the methods
  that do) and answers `Tensor<U, S>`. It takes the receiver as a shape cast does: an owned one is
  recorded as moved, a borrowed one read. The pair must be one `as` converts
  (`Type::is_valid_cast`) with a numeric `U`, so a `bool` element reaches integers only; a type
  parameter bounded by `Numeric` on either side is admitted, every number converting to every
  other at each instance. Anything else is `TensorCastUnsupported`.
- **Tensor order-based selections, in `type_checkers/tensor_sort.rs`.** `.sort()`,
  `.argsort()` and `.topk()` reach `check_tensor_sort` from the builtin arm, matched on the
  REFERENT for the reason the reductions are: each allocates its own result, records no move,
  and accepts `&Tensor<T, S>`. `.sort` answers the receiver's own type, `.argsort` the same
  shape at `i32`, and `.topk` a `(values, indices)` tuple whose selected axis is `k` long and
  unnamed, a truncated axis no longer being the thing its name documented. The arguments
  arrive in declaration order because the named-method binding fills an omitted one from
  its default. An all-positional call is left as written, so `.sort` / `.argsort` count their own
  arguments (`ArgumentCountMismatch` past two). All of them are read as syntax rather than as values: an axis may be
  a dimension NAME, and `k:` and `descending:` decide the result's shape and the comparator
  before any element exists (`TensorSortArgNotConstant`). The element must be an integer or a
  float, half precision included (`TensorSortElementType`); a rank-0 receiver has no axis to order
  (`TensorSortRankZero`); an empty axis has no ordering (`TensorSortEmpty`); and `k` must lie
  in `1..=extent` (`TensorTopKOutOfRange`, `TensorTopKZero` for 0). `.argsort` and `.topk` answer
  with `i32` positions, so their axis may not be longer than one reaches
  (`TensorIndexAxisTooLong`, as `.argmax`). Only a concrete extent is held to the last three here: a dynamic axis is checked at run time, and an extent parameter or a
  splice at its instance, in lowering. Around a splice the sorted axis, the default last one
  included, must be a written one counted from its own side (`axis_clear_of_splice`, shared with
  the reductions), so the sorts are rank-free in `resolve_builtin_method`.
- **Joins and splits, in `type_checkers/tensor_join.rs`.** `Tensor::concat(parts, axis:)` and
  `Tensor::stack(parts, axis:)` reach `check_tensor_join` at the top of
  `check_tensor_construction`; `.split_at(axis:, at:)` reaches `check_split_at` from the builtin
  arm. The parts must be an array literal of at least one tensor of one element type and rank,
  no `[..S]` splice among them, and no turbofish on the call (`TensorJoinInvalid`). A join READS
  its parts, allocating its own result, so a borrowed part is accepted and an owned one stays
  usable. Every axis but a concat's joined one must line up across the parts the way operator
  operands do (`aligns_with`), and names the parts both write must match. The joined extent is the
  parts' added up (over extent parameters where some are, dynamic when any is); a stack inserts an
  unnamed axis as long as the part count. `axis:` is read as syntax (`join_axis`): a dimension name
  or an integer, negative counting from the end; a stack's is a position in its result and must be
  an integer. `at:` is a constant expression folded like a `.reshape` entry
  (`TensorJoinArgNotConstant` otherwise) and must lie in `0..=extent` on a concrete axis
  (`TensorSplitOutOfRange`). A split takes its receiver as a shape cast does (owned consumed,
  borrowed read) and answers the pair of halves; on a dynamic axis the first half is `[at]` and
  the second `?`, checked at run time, and over an extent parameter `extent - at` is held at the
  instance.
- **Gathers, in `type_checkers/tensor_gather.rs`.** `.gather(ids, axis:)` reaches
  `check_gather` from the builtin arm, as `[ids]` or `[ids, axis]`. `ids` must be a tensor of
  `i32` (`TensorGatherInvalid` names a scalar or another element type and the fix). Neither
  operand is moved, and both may be borrowed. `axis:` is read by `join_axis` (a name, or an
  integer counting from the end when negative) and is 0 when the call names none; a `[..S]`
  splice on either side is refused as a join refuses it. The result is the receiver's shape with
  the gathered axis replaced by the indices' axes, names included, and a name both sides give an
  axis is refused. A literal gathered extent past `i32::MAX` is refused here; one over an extent
  parameter at the instance, a dynamic one at run time. Each index is checked at run time.
- **Functional traversals, in `type_checkers/tensor_apply.rs`.** `.map(f)`,
  `.zip(other, f)`, and `.reduce(init, f)` reach `check_tensor_apply` from
  `resolve_builtin_method`, matched on the REFERENT for the reason the reductions are: the
  first two allocate their own result and the third allocates nothing, so none records a
  move and `&Tensor<T, S>` is an acceptable receiver. Every argument here IS a value,
  unlike a reduction's `axis:`, so each is checked in the ordinary way. The function's
  parameters are checked against what it will be handed: the element type for `.map`, both
  element types for `.zip`, and the SEED FIRST then the element for `.reduce`, which is the
  order `|acc, x|` is written in (`TensorApplyNotCallable`, `TensorApplyArity`,
  `TensorApplyParamType`). `.map` and `.zip` answer the receiver's shape over the function's
  RETURN type, which is the one place a tensor's element type changes, so that type has to
  be a number a buffer can hold (`TensorApplyResultElement`); `.reduce` answers the seed's
  own type and so requires the function to answer it too (`TensorReduceAccumulator`). A
  `.zip`'s operand is a tensor of the receiver's extents (`TensorZipOperandNotTensor`,
  `TensorZipShapeMismatch`), because one index walks both buffers. Every extent must be a
  number here (`TensorShapeCastSymbolicExtent`), the result buffer being built from it.
  There is deliberately no `.filter`: its output length depends on the values in the buffer,
  so its result would have no shape to name.
- **Elementwise math, in `type_checkers/expressions/builtins.rs`.** `.exp()`, `.log()`,
  `.sqrt()`, `.tanh()`, `.sin()`, `.cos()`, `.erf()`, `.abs()`, `.pow(p)` and `.clamp(lo, hi)`
  are two arms of `resolve_builtin_method`. On a
  tensor they match the REFERENT, as the reductions do, and only a float element (half
  precision included); the answer is the receiver's own tensor type and no move is recorded.
  On a scalar they match `recv` and any float type, as `is_nan` does. Every other receiver
  falls through to `MethodNotFound`, integers among them. A float tensor's `.is_nan()` matches
  the referent the same way and answers the mask of its shape.
- **Mask methods, in `type_checkers/tensor_masks.rs`.** On a `bool` tensor, matched on the
  referent and recording no move, `.any()` and `.all()` answer `bool` and `.count()` `u64`
  (`check_mask_reduction`); an empty mask answers `false`, `true` and 0, so none is refused as
  empty. `mask.select(a, b)` (`check_mask_select`) takes two tensors or scalars of one
  arithmetic or `bool` element type (`TensorSelectValue` otherwise), a bare literal typed by the
  other value, and answers that element over the broadcast of all three shapes. Its operands are
  taken as an operator's are: every owned tensor among the three is moved once all have been
  read (`consume_operands`), so `m.select(a, a)` is a use after move.
  `report_condition_type` is the one diagnostic for a non-`bool` condition in `if`, `while` and a
  `match` guard: a mask gets `TensorMaskCondition`, whose text names
  `.all()` and `.any()`, since `if a == b` on two tensors reads as whole-value equality.
  `lower_triangle()` / `upper_triangle()` are constructors in `tensors.rs` beside `identity()`,
  square and rank 2 like it and `bool`-only.
  `.pow` checks one exponent of the element type, `.clamp` two bounds of it, and the rest none,
  through `check_call_args`; the arguments are checked there rather than in a module of their own
  because that helper is private to `expressions`. Out-of-domain inputs are IEEE 754 values,
  not diagnostics.
- **Einstein notation, in `type_checkers/tensor_einsum.rs`.** `einsum("bij,bjk->bik", a, b)`
  reaches `resolve_einsum_builtin` from the free-function arm of `check_plain_call`, beside
  `resolve_panic_builtin` and `resolve_io_builtin` and inside the same
  `!self.functions.contains_key` guard, so a program's own `einsum` shadows it. It is the one
  variadic call in the language, and only because the subscript literal fixes its arity: the
  comma-separated pieces left of `->` say how many operands there are and what rank each one
  has. The subscripts are read as SYNTAX (`parse_subscripts`), never as a value: a string a
  program computes cannot decide a result shape the rest of checking depends on
  (`EinsumSubscriptNotLiteral`), and anything that is not ASCII letters separated by `,`
  around one `->` is `EinsumMalformedSubscripts`. Each operand is matched on the REFERENT for
  the reason the reductions are: the call allocates its own result, records no move, and
  accepts `&Tensor<T, S>`. One pass binds every letter to an extent and fixes the element
  type, reporting `EinsumOperandCount`, `EinsumOperandNotTensor`, `EinsumOperandRank`,
  `EinsumElementType`, `EinsumElementMismatch`, `EinsumSymbolicExtent` and
  `EinsumExtentConflict`. A `...` parses to one `ELLIPSIS` entry; an operand writes it first,
  and the result writes it exactly when an operand does. It covers the axes in front of the
  operand's letters, a splice included, and every operand that writes it must cover the same
  extents (`EinsumEllipsisMismatch`). The output letters then have to be distinct
  (`EinsumOutputLetterRepeated`) and each bound by some input
  (`EinsumOutputLetterUnbound`). The three letter diagnostics name the letter, as the
  language requires: the letter is the only thing in the call that says which axes were meant to
  agree. An empty output subscript yields the ELEMENT type rather than `Tensor<T, []>`,
  matching the whole-tensor `.sum()`; an output that writes `...` is a tensor even where the
  ellipsis covers no axes, so a shape-generic contraction has one result kind per template.
- **Tensor slicing and indexing, in `type_checkers/tensor_index.rs`.** `check_tensor_index`
  takes one argument per axis and answers one of two types: an axis given a `Position` is
  DROPPED and one given a `Range` (a `..` full axis is the range over the whole extent)
  SURVIVES at its new extent, so an index naming every axis reads the element type and any
  other builds `Tensor<T, [survivors]>`. An argument count other than the rank is
  `TensorIndexRankMismatch`. A position is any integer expression (`IndexNotInteger`
  otherwise) and only a *constant* one is bounds-checked here (`TensorIndexOutOfBounds`); a
  run-time position is left to the backend's debug-tier guard, the tier an array index sits
  on. Both bounds of a range must fold through `eval_literal_int`
  (`expressions/const_predicates.rs`) or it is `TensorSliceBoundNotConstant`: the extent is
  part of the result's TYPE, so it cannot wait for a value. A reversed or over-long range is
  `TensorSliceOutOfRange`. A dynamic axis is indexed at run time: a position is bounds-checked
  there and `..` keeps the axis and its name, and a constant range, reversed or stepped
  included, takes its static extent with its end checked there. Two spellings reach this: `Expr::TensorIndex` through
  `check_tensor_index_expr`, and the one-argument `Expr::Index` whose object is a tensor,
  routed from `check_index_expr` (`expressions/places.rs`) ahead of the sequence rules so a
  rank-1 tensor takes the ordinary bracket. Indexing READS its receiver (nothing is moved,
  and `referent()` sees through a borrow) because a slice is a fresh owned copy rather than
  a view, which is what keeps one buffer to one owner. A range index on a non-tensor is
  `TensorIndexOnNonTensor`, whose text names `.slice(a..b)`. `.item()`
  (`expressions/builtins.rs`) is the rank-0 index the bracket cannot spell: on
  `Tensor<T, []>`, owned or borrowed, it reads `T` and moves nothing; any other rank is
  `TensorItemRank`.
- **Tuples.** Each element is checked against the expected tuple's element type when annotated;
  `t.N` is `NotATuple` on a non-tuple and `TupleIndexOutOfBounds` past the arity. Struct, tuple,
  and array *destructuring* is parser-desugared and reaches this slice as ordinary field-access
  and index bindings.

### Collections
`Type::Collection { kind, args }` with `CollectionKind::{Vec, HashMap, BTreeMap, StringBuilder}` is a
compiler-known nominal type, never `Copy` and always move-tracked.
`type_checkers/collections.rs` owns the rules:

- `resolve_collection` resolves the generic application from `resolve_type`, validating storable
  elements and map keys; a program declaring its own generic type of that name shadows the
  builtin. Any sized value is storable (`check_storable`): a slot owns what it holds, a
  reference or a function value included. Only `dyn` and the non-values are refused
  (`InvalidCollectionElement`). A collection whose element can hold a borrow is a holder: `push`
  and `insert` put each argument's borrows on the receiver (`hold_inserted_borrows`, sharing
  `hold_written_borrows` with a place store, so a receiver reached through a parameter takes no
  local), and only a lookup's result borrows the receiver itself
  (`collection_result_borrows_receiver`: `pop` and `remove` move their element out).
- `check_collection_new` types `Vec::new()` and `Vec::with_capacity(n)` (one integer argument)
  from a turbofish on the function (`Vec::new::<bool>()`, resolved through `resolve_collection`),
  else from the expected type, else `CollectionTypeNotInferable`.
- `resolve_collection_method` types the method surface, requiring a mutable receiver for the
  mutating half. `push` and `insert` MOVE their key and value arguments (`record_move`). `get`
  lends `Option<&T>` (`ResultShape::OptionBorrow`) and takes a transient shared borrow of a bare
  receiver, so a mutation inside the `match` it heads is refused; a map's `get_mut` lends
  `Option<&mut T>` and is held exclusively (`collection_lends_mutably`, read by
  `hold_returned_borrows`). `pop`, a map's `remove` and `insert` hand a value back as `Option<T>`;
  `Vec::remove` / `swap_remove` return `T`.
- **A slot is never emptied.** `check_index_expr` records each `Vec` / slice index's element type
  in `slot_reads` by span; `record_move_outside` asks `slot_place_type` (a recorded index, or a
  field / tuple / array element below one), and a move-tracked result is
  `CannotMoveOutOfCollection` naming `&v[i]`, `v[i].clone()` and `v.remove(i)` /
  `v.swap_remove(i)` (a slice element is `CannotMoveOutOfBorrow`).
- Raw float keys are rejected toward `OrderedF32` / `OrderedF64` (IEEE-754 `<` is a partial
  order); a struct key requires `PartialEq` plus `Hashable` (hashed), derived or by hand, or
  `PartialEq` plus `impl Comparable` (ordered).
- **Tensor heads.** `tensor_loop_item` (`tensor_index.rs`) types a step along the leading
  axis: the element at rank 1, otherwise the tensor of the remaining axes, then the head's
  receiver mode through `counted_loop_item`. Rank 0 is `TensorLoopRankZero` and a `..S` splice
  `TensorSpliceRank`, as for indexing. A borrowed head lends a value that exists for one
  step, so `hold_step_borrow` declares a body-scope symbol named `x (one loop step)`, which no
  program can spell, and makes the loop binding borrow it. The ordinary escape rules then refuse
  storing, pushing or returning anything derived from the step.
- **Map heads.** A `HashMap` / `BTreeMap` `for` head binds its entry by receiver mode
  (`map_loop_item`): `(K, V)` by value, recording the move; `(&K, &V)` through `&m`; `(&K, &mut V)`
  through `&mut m`, a key never lent mutably. `m.keys()` / `m.values()` over a map place
  (`map_view_receiver`, the place typed by `projection_type`) is a head form binding `&K` / `&V`,
  and the loop binding holds a shared borrow of the map. Anywhere else they are values
  (**Container iterator values** below). A `Stmt::ForEach` marked `pair` needs a two-element tuple item, else
  `PairHeadOverNonPair`, reported once with the item bound as `Unknown` so the parser's
  destructuring declarations stay silent.
- A type-parameter key needs only the map's key traits; it moves into its slot like a value.
- Indexing, index assignment, and `for`-in accept a `Vec` alongside an array. A by-value head
  consumes the `Vec` whatever its element type (`counted_loop_item`); a borrowed one binds `&T` /
  `&mut T`, so a move out of the element is the ordinary `CannotMoveOutOfBorrow` of a `*x`.

`StringBuilder` is a fourth, **nullary** kind (`arity() == 0`), so `Collection { kind: StringBuilder, args: [] }`
reuses every existing collection rule with no new `Type` variant. The bare name resolves as a
complete type in `resolution.rs`: the "collection needs type arguments" arm applies only to
`arity() > 0`, so a user-declared `struct StringBuilder` still shadows it, and `check_collection_new`
returns the type directly rather than demanding an annotation. `ParamSlot::Text` (accepting
`string` or an immutable `&string`, and not moving it: the latitude `+` gives its operands) and
`ResultShape::OwnedString` back `push_str` and `to_string`; `len` / `clear` fall out of the
existing kind-agnostic entries. `Type`'s `Display` omits `<>` for a nullary collection.

Errors: `CollectionTypeNotInferable`, `InvalidCollectionElement`, `InvalidCollectionKey`,
`CannotMoveOutOfCollection`.

### String interpolation
`type_checkers/expressions/interpolation.rs`. Each hole's expression is checked, its type
auto-dereferenced through a borrow, and its written spec validated against that type: radix kinds
need an integer, fixed-point and scientific need a float, `+` needs a signed integer or float
(each answered for a bounded type parameter too, through the numeric-family predicates),
zero fill cannot combine with `<`/`^`, and width and precision are bounded. The literal always
types as `string`, so a rejected hole does not cascade. A struct hole answers through
`struct_render_obstacle`, which distinguishes a missing `@derive(Debug)` from a missing `:?`.
Errors: `UnformattableType`, `UnrenderableStruct`, `FormatSpecMismatch`, `FormatWidthTooLarge`,
`FormatPrecisionTooLarge`.

### Visibility
A struct field is private to its declaring module unless it carries `export`, and **this slice is
where that is enforced**: the rule needs the receiver's type, so module-resolution (which runs
first) cannot state it. `register_struct` / `register_generic_struct` record each struct's `module`
and its private field names, and `instantiate_generic_struct` copies both onto every monomorphized
instance. `current_module` is set from the item being checked in pass 4 (for an impl method, the
method's own `module` when it is a trait's default body copied in from another module, so the
body is checked where it was written), and `reject_private_field` asks `sees_privates_of`, which
accepts the struct's module and every module enclosing the current one (`module_parents`, from
`type_check_program`), at the four places a field is reached: a read (`check_field_access_expr`, which
also covers struct destructuring, since the parser desugars it into field reads), a write
(`Stmt::FieldAssignment`), and a literal's listed fields (plain and generic).
`reject_private_update` covers `..base`, which supplies every *unlisted* field and would otherwise
copy private ones out. New error: `PrivateField`. Nothing else reads `current_module`, and a
single-file program is one module, so the rule is inert there.

### Modules
Nothing about imports reaches this slice: module-resolution consumes every `Item::Import` and
rewrites every name it bound. The one exception is `Pattern::UnqualifiedEnum`, which the resolver
rejects when no import accounts for it; reaching the checker means the resolver did not run,
reported as `UnimportedVariantPattern` and contributing no exhaustiveness coverage.

### Constants
`constants: HashMap<String, Type>` holds both module-level and body consts. `is_const_expr`
validates the RHS (literals, arithmetic on literals, casts, identifiers referring to other known
consts); a body `Stmt::Const` is validated in `check_stmt`. A body const is also pushed onto
`local_constants` with the symbol-table depth it was declared at, and the checker's own
`pop_scope` (which every block exit calls instead of `symbols.pop_scope()`) removes the ones its
block declared, so a body const is scoped like a `val` and sibling blocks may reuse its name.
`Expr::Identifier` falls back to `constants` after the symbol table, so const names work in any
expression context. A module const may read one declared later; one whose initializer reads
itself, directly or through other consts, is `CyclicConst`. Errors: `ConstAlreadyDefined`,
`CyclicConst`, `InvalidConstExpr`.

### Pool blocks
`type_checkers/pools.rs` carries the escape rules `pool { }` needs. A pool's arena is
released at the block's closing brace, so anything that carries arena memory past it, or jumps
over it, is rejected there and nowhere else. `pool_stack` holds one `PoolContext` per open block,
recording two floors taken at the opening brace: the symbol-table scope index, which tells the
block's own bindings from the ones it inherits, and the `loop_stack` depth, which tells a jump
that stays inside the block from one that leaves it.

The checks hang off the statement arms that already know the types: every assignment form calls
`check_pool_store` with the PLACE's type and the VALUE expression, `Stmt::DerefAssignment` calls
`check_pool_ref_store` with the referent type and the value (the place behind a reference is not
resolved here, so the referent type stands in for it), and `Return` / `Break` call the
control-flow pair with the type of the value they carry: leaving a pool releases it on the way
out, so only a number, `bool` or `char` (or no value) may travel with the jump. The jump rule
reads only the pools above `jump_pool_floor`, which a closure body raises to the pools already
open where the closure is written: a jump in the body leaves the closure, never one of those
(the store and call rules still read every open pool). A `?` is the
same exit, so `check_try_expr` calls `check_pool_return` with the `Err` payload of a `Result`
operand and the keyword `?` (an `Option`'s `None` carries no value). A sixth, `check_pool_retention`, hangs off the `Expr::Call` arm instead,
because what it watches is not a store the block writes at all. All six are inert when
`pool_stack` is empty, which is every program that writes no `pool`.

One rule there is not an escape rule. `check_pool_construction` refuses a value of a `Drop`-only
struct or enum that the block would OWN: the arena is released in a single store and cannot run an
arbitrary destructor per object. It reads THROUGH aggregates rather than at the annotation alone
(`drop_only_within`): an array, a tuple, a newtype, an enum payload or another struct's field that
reaches a `Drop`-only type costs the arena the same per-object destructor as a bare one, and the
diagnostic names the inner type it found. The walk stops at a `PoolAware` type, which answers for
everything it holds, and carries a visited set so a nominal cycle cannot recurse forever. It hangs off the two `check_expr` arms that hand the block a
fresh owned value, `Expr::StructLiteral`, `Expr::EnumStructLiteral`, `Expr::Call` and an enum-typed
`Expr::Path` (a unit variant), and the call form names the callee in
the diagnostic (`PoolDropOnlyValue`). `drop_types` is filled by `register_drop_impl` during the
declaration pass, so it is complete before any body is checked. The opt-out is the prelude's
`PoolAware` trait: an `impl PoolAware for T` lands in `trait_impls` through the ordinary
conformance path, and a pair present there is accepted. `PoolAware` is therefore NOT a lang-item
here the way `Drop` and `Hashable` are. Only its name is known, and its shape is checked by
`check_trait_conformance` against the prelude declaration like any user trait.

What may cross the boundary is decided by the place's TYPE and by the value's PROVENANCE, in that
order. A type carrying no pointer at all (the scalars, `void`, and an enum, a newtype, an array or
a tuple built only out of those) crosses unconditionally, which is why `total = total + 1` compiles inside a pool.
`pool_safe` reads an enum's payloads and a newtype's inner type out of `enum_defs` and
`newtype_defs` rather than trusting the name: a payload may be non-`Copy`, so `Option<string>`
holds a pointer exactly as a `string` does (BUG-041).
A tensor implements `PoolAware` without an `impl` (`implements_without_impl`), and
`check_supplied_trait_method` types its `register_with_pool(&PoolHandle)` and `bulk_release()`
(the latter through `check_mut_self_receiver`); lowering makes both an empty block.
A routed store (`check_pool_store`, `check_pool_ref_store`) also accepts a bare `val` the
innermost pool, opened in the current body, recorded as routable at its declaration
(`note_routable_local`, keyed by name and defining depth in `PoolContext::routable`): immutable,
not `PoolAware`, and with an initializer that passed `carries_no_arena` as a routed value before
the binding existed. Lowering builds such a `val` off the arena when a store in the block moves
it (`HirExprKind::Pool::routed`), which is a superset of what this accepts.
Everything else has to pass `carries_no_arena`, which returns true only where the source PROVES
the value holds no arena memory:

- a literal, including a `string` one, whose bytes live in `.rodata` rather than an allocation;
- a binding of pointerless type, or one declared before the OUTERMOST open pool (the outermost,
  not the innermost: an enclosing block's arena outlives a nested block's release too);
- a name or a path that is not a binding at all: a unit variant (`None`, `Msg::Empty`), a
  constant or a function item;
- `&e`, `*e`, `(e)`, `e as T` and a unary operator over a value that passes;
- a call whose provenance is provable and whose receiver and every argument also pass. A
  function this program DECLARES (a free function found in `functions`, or an associated
  function / method found through `impl_methods`) is always provable: its body is emitted with
  the backend's pool depth back at zero, so what it allocates comes from libc. The operand walk
  is what rules out its handing back arena memory it was given. A callee that is a function
  VALUE, a binding, is provable only when the binding itself passes
  (`binding_carries_no_arena`): a closure the block built may return a capture the arena
  holds, which no routing can move;
- under `Emission::Routed`, a nullary `.clone()` or `.to_string()` that is the builtin one
  (`is_builtin_copy`: no `impl` in the program declares a method of that name, and no vtable),
  whatever the receiver holds. The copy is the routed allocation. A tensor or `string` clone and
  `StringBuilder::to_string` allocate through the depth-aware allocator, and a derived struct
  clone copies bytes that `is_derived_cloneable` has already limited to pointerless fields. A
  user `clone(self)` or `to_string(self)` could hand its receiver back, so one anywhere in the
  program turns the rule off for that name;
- a struct or tuple literal whose every field (and `..base`) passes: the aggregate allocates
  nothing of its own. An array literal likewise, but under `Emission::Routed` only, because it
  may be a tensor literal, which allocates its buffer where it is written;
- a block whose statements are all `val` / `mut` declarations with initializers that pass, and
  whose tail passes (`block_carries_no_arena`); an `if` with an `else` whose every arm is such a
  block; a `match` whose scrutinee and every arm body pass. Argument binding writes a reordered
  named call as exactly such a block of temporaries. The walk may run before the value is
  checked (`check_place_store` asks first) or after its scope is gone, so a name the block
  declares can be unknown and read as "not a binding"; that is sound only because its
  initializer was just proven, and any statement but a declaration (which could change what a
  name holds) refuses the block. A `match` arm's pattern bindings are unknown for the same
  reason, and are sound to admit because they are parts of a scrutinee already proven;
- under `Emission::Routed`, a `+` whose left operand is a `string` or `&string`
  (`is_string_operand`: a literal, an interpolation, a binding of that type, or another such
  `+`), whatever the right operand is: dispatch reads the left operand, so this is the builtin
  concatenation, which copies both operands into its buffer (BUG-104). An interpolation with
  at least one text part likewise copies every rendering; a lone hole is walked.

Everything else is arena memory by assumption. The walk takes an `Emission` because provenance
depends on where the backend puts the value, and the two call sites want different answers.

`Emission::InPlace` is the reading for an argument handed to a callee (`check_pool_retention`):
the value is emitted where it was written, inside the pool, so anything inlined there takes the
bump path. A builtin or collection method is therefore not provable: its body is not a function
at all but instructions emitted at the call site.

`Emission::Routed` is the reading for a store (`check_pool_store`, `check_pool_ref_store`),
because the language routes an allocation whose owner outlives the block to the heap and the backend
does exactly that: `store_outside_pool` in `llvm-backend` emits the whole statement with
`pool_depth` at zero. A builtin's inlined allocation then lands on libc too, so it becomes
provable, and so do `a + b` and `"row {n}"`, which allocate one fresh buffer at the point they
are written. What routing cannot do is move a buffer allocated EARLIER, which is why the operand
walk still runs: `out = local` and `out = echo(local)` stay refused where `local` is the block's.

The backend routes a store unless its root is a binding of the innermost block, and a reference
the block declares may still point outside it. `check_pool_store` therefore takes
`through_reference` (`reached_through_reference`): a store like `r.t = v` rooted at such a
reference is read under `Emission::InPlace`, because that is where the backend emits it. The
retention rule has the same gap and the same answer: `outliving_root` counts a receiver or `&mut`
argument reached through a `&mut` (`reaches_through_mut`) as outliving, however recently the
reference was made. Both had compiled and left an arena tensor in the borrowed place.
One reference is exempt from both: a `val r = &mut x` initialized in a pool, where `x` reaches no
storage but its own (`self_contained`: no reference, function value, trait object or type
parameter anywhere in its type). `note_block_referent` records the scope that defines `x` on
`r`'s own `SymbolInfo` (`block_referent`), so a shadow of either name never inherits it, and
`borrows_block_local` admits `r` when that scope is inside the innermost open pool: every write
through `r` then lands in storage that dies with the block. A `mut` reference, one a call
returned, one to a field, and one made in an enclosing pool are not tracked and stay refused.

Dynamic dispatch is the one exclusion neither emission rescues, and the language rule names it: behind a
vtable the implementation is not known until runtime and neither is what it allocates.
`dispatches_dynamically` reads the receiver's type for a `Type::DynObject` referent, and a `dyn`
call fails the routed reading as well as the in-place one.

The store rules above see only places the block's own text writes. A store a CALLEE performs
is written in the callee, so `check_pool_retention` covers it separately: a call inside a pool
is refused when an argument fails the in-place reading AND the call gives the callee write access to a
place declared before the INNERMOST open pool (the argument is emitted in the innermost arena, so a
place an enclosing pool declared outlives its release, as the store rule reads it). Write access is read from the SIGNATURE, never
from the callee's body: a `&mut self` receiver (found in `mut_self_methods`) and a `&mut T`
parameter are the channels a signature shows back into its caller, and whether the body actually
stores through one is not asked. A call through a closure binding has one more: each binding it
captured by `&mut` (`SymbolTable::exclusive_borrows` of the closure binding) that was declared
before the innermost pool and can hold an address counts as a `&mut` argument would. That over-approximates in the same direction
`carries_no_arena` does: unproven means refused. Two things narrow it without weakening it. An
argument whose declared parameter type is pointerless hands over no address, whatever
expression computed it (BUG-043). And `outliving_root` skips a root binding of pointerless type,
which has nowhere to keep one, so `put(&mut n, i + 1)` with `n: i32` is accepted through a
generic `&mut T`. A generic free function is not in `functions`, so `declared_params` reads its
template signature from `generic_funcs` instead, with the type parameters left abstract (BUG-044).

A collection's `push` and `insert` keep their argument the way a `&mut self` method does, but a
builtin has no signature to read. `resolve_collection_method` therefore calls
`check_pool_collection_store` itself for any method with a `ParamSlot::Value` position, passing
the element and key types the surface resolved, and the same diagnostic
(`PoolValueRetainedByCallee`) names the method (BUG-042).

Both rules resolve their callee through the shared `callee_key`, which returns the key into
`functions` for a free function, a `Type::method` path, or a method on a struct receiver, and
`None` otherwise. `receiver_struct` resolves the receiver through a field chain
(`outer.inner.stash(..)`) one `struct_defs` step at a time, so a nested receiver is checked
like a direct one (BUG-051). `callee_provenance_is_provable` is `callee_key(..).is_some()`,
plus the routed relaxation above. Note the two rules want OPPOSITE conservatism from it: an unnameable callee is assumed to
allocate arena memory (safe) but cannot be shown to retain any (unsafe). That is why every
callee the retention rule can name has to be resolvable: a generic template and a nested
receiver were once unnameable, and each let a callee keep arena memory unchecked.

The retention rule therefore resolves wider than `callee_key`, through `retention_key`: a
receiver reached through an index or a tuple field (`arr[0].set(..)`, `p.0.set(..)`), or of
enum or newtype type, is typed by `projection_type` and its method looked up like a struct's.
`callee_key` itself stays narrow, since the borrow and `@grad` rules hold a borrow on the
receiver's root and read it the same way. `declared_params` also reads the signature off a
function value's own type (a closure binding, or a struct field of function type), and
`root_binding` walks a tuple field. A method dispatched through a trait (a `dyn` receiver, or
a type parameter one of whose bounds declares it) has no body in view, so `trait_method_sig`
reads the trait's signature: the receiver is a channel only for a `&mut self` method, each
`&mut` parameter is one, and the parameter list feeds the pointerless-parameter skip. A
signature whose parameters are `Self` placeholders (`resolved_per_use`) gives no list, so every
argument that is itself a `&mut` is taken as a channel. What is left without a channel is a
builtin, which keeps an argument only through the collection surface below.

`retaining_places` collects every channel. With exactly one, an argument rooted at that same
place (`put(&mut a, v)`) is not judged as a value handed over: the callee can only store it
back into itself. With two, each is judged, since the callee could move one's
enclosing-arena memory into the other.

One asymmetry the parameter walk has to handle: an instance method's signature in `functions`
carries the implicit `self` as `params[0]`, as the bare struct type rather than a reference, so
a receiver's mutability is only ever in `mut_self_methods`. `Expr::Call`'s `args` exclude the
receiver, so the walk skips `params[0]` exactly when the callee is a field-access expression:
the same test `callee_operand` uses.

### Three rules that exist because the backend cannot answer them
Each closed a path where a program type-checked and then aborted codegen with an internal error:

- **`VoidBinding`** (BUG-016). A binding whose initializer has type `void` is rejected in the
  `Stmt::VarDecl` arm, beside the `Type::Unknown` guard: the error is recorded and, unlike the
  reported-`Unknown` case above, the name is left undefined. The arm also covers a DIVERGING
  initializer, whose `Type::Unknown` reaches it unreported: `val x = panic("boom")` used to
  type-check and then abort codegen with the same internal error this rule was written to
  close. Testing the binding's TYPE rather than its initializer's
  shape is what makes one check cover every spelling: a `void` call is only two of them, the
  others being an `if`, a `match`, a bare block, a `loop { break }`, and an explicit `: void`
  annotation. Statement position is untouched, so `println("hi")` on its own line still compiles.
- **`MissingPartialEqImpl`** (BUG-015). `check_binary_expr`'s equality arm asks
  `has_builtin_equality` (`expressions/operators.rs`) whether the operand type has equality
  without an impl: the scalars (half-precision included), `string` after `peel_string_ref`, and a
  newtype forwarding one of those. A `Type::Generic` answers yes: a generic body is checked once
  as a template, so the instantiation is `hir-lowering`'s to refuse. A struct operand is reported
  as the missing trait; every other operand (array, tuple, enum, collection, non-string reference)
  reuses `InvalidBinaryOperator`, which is what the ordering comparisons already gave. The
  operator-trait dispatch above the arm is untouched, so an explicit `impl PartialEq` compiles as
  before.
- **`FunctionUsedAsValue`** (BUG-013). `Expr::Identifier` resolution consults `functions` and
  `generic_funcs` before falling through to `UndefinedVariable`, so a function name in value
  position is told apart from a name that does not exist. No coercion was added: a function is
  still not a value.
- **Size and depth caps.** A static tensor shape holds at most `u32::MAX` elements
  (`TensorTooLarge`), the cap an array has, computed with a checked product so an overflowing
  shape is refused rather than wrapped to an empty tensor (BUG-147). Registering an instance's
  method signatures instantiates the types they name, so `wrap(self) -> W<W<I>>` would build a
  new level forever. `instantiate_impls_for` keeps a stack of the instances registering
  (`registering_instances`); an instance born under a smaller one of the same template records
  every trait conformance, registers its eager impls and parks the deferrable ones in
  `deferred_impls` until `check_expr`, or a type annotation naming it, reaches
  `ensure_deferred_impls`. Deferrable (`is_deferrable`) is an inherent impl, or a trait impl
  whose method signatures or associated types apply a generic struct (or a type with generic
  impls) to an argument built from something else; lowering mirrors the test. A chain the test
  does not see still stops at 128 nested instances (`InstantiationTooDeep`), the depth lowering
  enforces.
