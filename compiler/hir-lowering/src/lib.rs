//! AST → HIR lowering.
//!
//! Feature slice implementing the lowering strategy: it consumes the
//! type-checked surface AST ([`ast_types`]) and produces the typed High-Level IR
//! ([`neuro_hir`]) that every backend lowers from.
//!
//! ```text
//! AST  ─►  hir-lowering  ─►  neuro-hir (typed HIR)  ─►  llvm-backend / mlir-backend
//! ```
//!
//! # Why a self-contained re-derivation
//!
//! The HIR's defining property is that **every expression carries its resolved
//! type** ([`neuro_hir::HirExpr::ty`]). The frontend type checker computes those
//! types but does not expose them, and importing its internal `Type` would couple
//! two feature slices, which VSA forbids. This slice therefore re-derives each
//! expression's type from the AST, mirroring the checker's rules. Because lowering
//! only runs on a program that already type-checked, it assumes well-typedness:
//! it computes types rather than validating them, and a shape that "cannot happen"
//! in a checked program surfaces as a [`LoweringError`] instead of a panic.
//!
//! # Entry point
//!
//! [`lower_program`] is the only public function. It returns a [`neuro_hir::HirProgram`].

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use ast_types::Item;
use neuro_hir::{AxisNames, HirGridIndex, HirProgram, HirType};
use shared_types::Span;

mod autodiff;
mod bound_assoc;
mod closures;
mod collections;
mod container_iterators;
mod derivable;
mod elementwise_math;
mod expressions;
mod extents;
mod items;
mod iteration;
mod iterator_adapters;
mod loop_adapters;
mod operator_traits;
mod os_intrinsics;
mod range_values;
mod safetensors;
mod statements;
mod tensor_apply;
mod tensor_einsum;
mod tensor_gather;
mod tensor_index;
mod tensor_join;
mod tensor_masks;
mod tensor_ops;
mod tensor_reduce;
mod tensor_shape;
mod tensor_sort;
mod tensors;
mod types;
mod val_else;

#[cfg(test)]
mod tests;

/// A failure encountered while lowering a type-checked program to HIR.
///
/// Every variant denotes a state the type checker should have already rejected;
/// lowering surfaces it as an error rather than panicking so the pipeline never
/// aborts the process on malformed input.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LoweringError {
    /// A type annotation named a type that does not resolve.
    #[error("cannot resolve type annotation '{name}' during lowering")]
    UnresolvedType { name: String },

    /// An identifier referenced no in-scope binding or constant.
    #[error("unresolved binding '{name}' during lowering")]
    UnresolvedBinding { name: String },

    /// A method, builtin intrinsic, or associated function could not be resolved
    /// on the receiver/type it was called on.
    #[error("unresolved call target '{target}' during lowering")]
    UnresolvedCall { target: String },

    /// A binary operator reached lowering with an operand type no instruction can
    /// take and no operator-trait impl covers. The checker rejects a concrete operand
    /// directly; a generic body types `a == b` as its type parameter and is checked once
    /// as a template, so an instantiation is the path that reaches here.
    #[error(
        "cannot apply binary operator {op} to operands of type '{ty}': '{ty}' has no built-in {op} and no operator-trait impl providing it"
    )]
    UnsupportedOperand { op: String, ty: String },

    /// A `@grad` body uses a construct the derivative transform has no rule for. Unlike
    /// every other variant this is a user-facing limit of the transform, not a checker
    /// escape: the transform owns its rule set, so it is the one place that can say
    /// precisely what it cannot differentiate, and it says where.
    #[error(
        "cannot differentiate {construct}, reached from `@grad` function '{function}'; the language reference's automatic differentiation chapter lists what a `@grad` body, and every function it calls, may use"
    )]
    NotDifferentiable {
        function: String,
        construct: String,
        span: Span,
    },

    /// A `@gpu` function's result has a dynamic axis its final expression does not take
    /// from a parameter, so its wrapper cannot size the result before the kernel runs.
    #[error(
        "cannot size the result of `@gpu` function '{function}': each dynamic result axis must come from a parameter's axis through the function's final expression; give the result a static shape, or compute it in that final expression"
    )]
    UnsizedGpuResult { function: String, span: Span },

    /// An expression appeared in a position whose type the well-typed contract
    /// guarantees against (e.g. a `??` operator the checker rejects, or indexing a
    /// non-array). Carries a short description for diagnosis.
    #[error("malformed expression reached lowering: {detail}")]
    Malformed { detail: String },

    /// A generic needs instances nested past `MAX_INSTANCE_DEPTH`: one that calls
    /// itself with a type built from its own parameter (`grow(Option::Some(x))` inside
    /// `grow<T>`) needs a new instance at every level, so the chain never closes. The
    /// checker sees one template and cannot tell; this is where the chain shows.
    #[error(
        "instantiating '{name}' nests generic instances more than {limit} deep: a generic that calls itself with a type built from its own parameter needs a new instance at every level"
    )]
    InstantiationTooDeep { name: String, limit: u32 },

    /// A `&string` value with no place behind it is coerced to `&dyn Trait`: a parameter, a
    /// view, or a generic body's `&T` with `T = string`.
    #[error(
        "a `&string` cannot become a `&dyn {trait_name}` here: a trait object holds a thin pointer, so it must borrow a `string` binding or field directly (`&s`)"
    )]
    StringTraitObject { trait_name: String },

    /// A rule a generic body can only check once its arguments are concrete: at this
    /// instance a reshape changes the element count, a reduction or a sort runs over no
    /// elements, an extent expression has no value, or a tensor built in the body over an
    /// unbounded type parameter gets an element that is not a scalar (the checker refuses
    /// that where the tensor shows in a signature). `span` is the operation; `origin` is
    /// the call in ordinary code whose instance chain reached it, which is where the
    /// arguments were supplied, and `instance` names the instance and its extents.
    #[error("{check}")]
    InstanceCheck {
        check: String,
        span: Span,
        origin: Option<Span>,
        instance: Option<String>,
    },

    /// Several [`LoweringError::InstanceCheck`] failures, one per failing instance, in
    /// source order of where each is reported.
    #[error("{} checks failed at instances of generics", .0.len())]
    InstanceChecks(Vec<LoweringError>),
}

impl LoweringError {
    /// The one shape failure, or all of them together in source order.
    fn from_instance_errors(mut errors: Vec<LoweringError>) -> Self {
        if errors.len() == 1 {
            return errors.remove(0);
        }
        errors.sort_by_key(|error| match error {
            LoweringError::InstanceCheck { span, origin, .. } => origin.unwrap_or(*span).start,
            _ => 0,
        });
        LoweringError::InstanceChecks(errors)
    }

    /// Name the instance an [`LoweringError::InstanceCheck`] arose in, the first time it
    /// passes out of one: the innermost instance is the one whose extents failed.
    fn in_instance(self, chain: Chain, instance: impl FnOnce() -> String) -> Self {
        match self {
            LoweringError::InstanceCheck {
                check,
                span,
                origin: None,
                instance: None,
            } => LoweringError::InstanceCheck {
                check,
                span,
                origin: chain.origin,
                instance: Some(instance()),
            },
            other => other,
        }
    }
}

/// An [`LoweringError::InstanceCheck`] at `span`, named for its instance on the way out.
pub(crate) fn instance_check(check: String, span: Span) -> LoweringError {
    LoweringError::InstanceCheck {
        check,
        span,
        origin: None,
        instance: None,
    }
}

/// Where an instance sits among the instances that requested one another: how deep, and
/// the call in ordinary code the chain started from, which supplied its arguments.
#[derive(Clone, Copy, Default)]
struct Chain {
    depth: u32,
    origin: Option<Span>,
}

/// An instance and the size arguments it was built with, for a diagnostic.
fn describe_instance(name: &str, const_subst: &HashMap<String, u64>) -> String {
    let mut sizes: Vec<String> = const_subst
        .iter()
        .map(|(param, value)| format!("{param} = {value}"))
        .collect();
    if sizes.is_empty() {
        return format!("`{name}`");
    }
    sizes.sort();
    format!("`{name}` with {}", sizes.join(", "))
}

/// How many generic instances deep one instantiation chain may run before lowering
/// reports it as unbounded. A real program's chain is its call depth through distinct
/// generics; only a self-feeding one approaches this.
const MAX_INSTANCE_DEPTH: u32 = 128;

/// A resolved enum variant for lowering: its name and ordered payload fields. The
/// optional name distinguishes a struct variant's field from a tuple variant's
/// positional element; reordering struct-literal fields into this declared order is
/// how the single [`neuro_hir::HirExprKind::EnumConstruct`] payload is built.
#[derive(Clone)]
struct EnumVariantData {
    name: String,
    fields: Vec<(Option<String>, HirType)>,
}

/// Per-active-loop state used to resolve `break`/`continue` targets and to type a
/// `loop` used as a value expression, mirroring the checker's loop stack.
#[derive(Clone)]
struct LoopCtx {
    /// The loop's label (`outer:`), or `None` when unlabeled.
    label: Option<String>,
    /// Whether the loop can yield a value via `break v`. Only a `loop` can.
    is_value: bool,
    /// The agreed type of value-carrying `break`s seen so far, `None` until the
    /// first one. The loop expression evaluates to this (or `void` when absent).
    value_ty: Option<HirType>,
    /// The type the loop expression is lowered against, or `None` outside a value
    /// position. A `break v` adopts it so `v` lowers against the annotation, the
    /// same way an `if` arm or a block tail in that position does.
    expected: Option<HirType>,
    /// Whether any `break` targeted this loop. With none the loop has no exit
    /// edge and diverges, so it takes its context's expected type, which the checker
    /// applies the same rule.
    has_break: bool,
}

/// Lowering state: the global symbol tables built in a pre-pass plus the
/// per-body scope and loop stacks. Mirrors the subset of the type checker's state
/// needed to re-derive expression types.
#[derive(Clone)]
struct Lowerer {
    /// Free functions and mangled methods → (parameter types, return type).
    functions: HashMap<String, (Vec<HirType>, HirType)>,
    /// Struct name → ordered `(field_name, field_type)` list.
    structs: HashMap<String, Vec<(String, HirType)>>,
    /// Enum name → ordered variants. Each variant carries its name and ordered
    /// payload fields `(optional field name, type)`; the index doubles as the tag.
    /// A monomorphized generic enum instance is registered here under its mangled name,
    /// exactly like a plain enum, so nothing downstream is generic-aware.
    enums: HashMap<String, Vec<EnumVariantData>>,
    /// Generic enum templates, keyed by name. Each distinct set of type arguments
    /// produces one monomorphized concrete enum emitted as an ordinary
    /// [`neuro_hir::HirItem::Enum`].
    generic_enums: HashMap<String, Rc<ast_types::EnumDef>>,
    /// Monomorphized enum instance name → the template it came from, so a
    /// construction or pattern written with the base name resolves to the instance.
    enum_instance_base: HashMap<String, String>,
    /// Monomorphized enum instance name → the arguments it was built with, so the
    /// enclosing return type can supply arguments a construction's payload leaves
    /// undetermined, mirroring the checker's fallback.
    enum_instance_args: HashMap<String, Vec<MonoArg>>,
    /// Generic-enum instances discovered but whose HIR items are not yet emitted.
    mono_enum_pending: Vec<MonoEnum>,
    /// Newtype name → its inner surface type. Kept as the AST type so a
    /// newtype annotation resolves recursively (a newtype may wrap another newtype).
    newtypes: HashMap<String, ast_types::Type>,
    /// Structs that support `.clone()` (derive `Clone`, or `Copy` which implies it).
    clone_structs: HashSet<String>,
    /// Structs that are `Copy`, derived or by a hand-written `impl Copy`, which a
    /// closure copies rather than borrows. A generic struct's derive is recorded under
    /// its base name.
    copy_structs: HashSet<String>,
    /// Generic structs with a hand-written `impl Copy`: per struct parameter, whether the
    /// impl bounds it by `Copy`. The checker decides an instance's `Copy` from the same
    /// facts (see `Lowerer::is_copy`).
    generic_copy_bounds: HashMap<String, Vec<bool>>,
    /// The names of every `&mut self` method: a closure calling one on a `Copy` capture
    /// writes it, so it borrows the capture instead of copying it.
    mut_self_method_names: HashSet<String>,
    /// The borrowed captures of the closures being lowered, as (scope index, name): the
    /// body reads each one through the reference its environment holds.
    borrowed_captures: HashSet<(usize, String)>,
    /// Structs that derive `PartialEq`. `==` / `!=` on one lowers to a plain binary
    /// node the backend expands field-wise, NOT to a method call. A derived comparison
    /// has no `eq` to dispatch to, which is what distinguishes it from an `impl`.
    partial_eq_structs: HashSet<String>,
    /// Structs that derive `Debug` or `Hashable`: with the sets above, what lowering needs
    /// to tell whether an instance meets a derivable-trait bound, as the checker does.
    debug_structs: HashSet<String>,
    hashable_structs: HashSet<String>,
    /// Struct name → method name → mangled key into [`Self::functions`].
    impl_methods: HashMap<String, HashMap<String, String>>,
    /// Concrete `(trait name, implementing type name)` pairs with an
    /// `impl Trait for Type` block. Duplicates the checker's table rather than
    /// importing it, and is what the `for`-loop desugar reads to tell an
    /// `IntoIterator` container from an `Iterator` that is already its own iterator.
    trait_impls: HashSet<(String, String)>,
    /// `(trait name, implementing type name)` → the associated types that impl binds, an
    /// instance of a generic impl included. A bound's `<Assoc = V>` reads it to bind `V`.
    trait_assoc: HashMap<(String, String), HashMap<String, HirType>>,
    /// Declared traits → their methods in declaration order. The order is
    /// the vtable slot order for dynamic dispatch; each entry carries the method's
    /// visible (non-`self`) parameter types and return type so a call through a
    /// `&dyn Trait` receiver types without consulting any implementor.
    traits: HashMap<String, Vec<TraitMethodInfo>>,
    /// The direct supertraits each declared trait names.
    supertraits: HashMap<String, Vec<String>>,
    /// Operator-trait dispatch: `(struct name, binary operator)` → how the
    /// operator desugars to a method call. Present when the struct has an operator impl.
    /// One entry per impl of the operator's trait, in source order.
    operator_binary_impls: HashMap<(String, ast_types::BinaryOp), Vec<OpDispatch>>,
    /// Operator-trait dispatch for unary operators: `(struct name, operator)` →
    /// `(method name, result type)`.
    operator_unary_impls: HashMap<(String, ast_types::UnaryOp), (String, HirType)>,
    /// Operator-trait dispatch for `OP=`, the `*Assign` traits, keyed by the operator
    /// updated with: `(type name, operator)` → the in-place method.
    operator_assign_impls: HashMap<(String, ast_types::BinaryOp), Vec<OpDispatch>>,
    /// Module- and function-scope constant names → resolved type.
    constants: HashMap<String, HirType>,
    /// The same constants' value expressions, for a `.reshape` extent that names one
    /// and has to be folded into the result type.
    constant_values: HashMap<String, ast_types::Expr>,
    /// Lexical scope stack of `binding name → type`, innermost last.
    scopes: Vec<HashMap<String, HirType>>,
    /// Active loops, innermost last.
    loop_stack: Vec<LoopCtx>,
    /// The current function/method's resolved return type (for `return` typing).
    current_return: HirType,
    /// That return type as the signature writes it; `None` in a closure, as the checker
    /// takes it.
    written_return: Option<ast_types::Type>,
    /// The written type each expression at a written-type site expects, by the
    /// expression's span: a `val` annotation, the return type, an annotated binding
    /// assigned to. A tensor constructor there reads a bound `?B` from it, the names
    /// `current_return` and the other `HirType`s erase.
    written_types: HashMap<Span, ast_types::Type>,
    /// One frame per `pool` body being lowered, innermost last: the names a store in it
    /// moves whole into a place, which become the block's `HirExprKind::Pool::routed`.
    pool_moves: Vec<Vec<String>>,
    /// Each annotated binding's annotation, with the depth of the scope that binds it,
    /// innermost last, kept as `grid_aliases` is.
    written_bindings: Vec<(usize, String, ast_types::Type)>,
    /// Whether the body being lowered is a `@kernel` function's, the only place
    /// `thread_id` and `block_id` exist.
    in_kernel: bool,
    /// The kernel body's locals bound to a grid position whole (`val t = thread_id`), each
    /// with the depth of the scope that binds it, innermost last. They are not in
    /// `scopes`: `t.x` lowers to the axis read, and `t` is read no other way.
    grid_aliases: Vec<(usize, String, HirGridIndex)>,
    /// Whether the program moves a tensor to a device anywhere, which is what lets an
    /// outlined tensor operation run on one (`tensor_ops`).
    transfers: bool,
    /// For each `@kernel` function, its parameter types as written. A bare `Tensor` is an
    /// input, which a call borrows instead of moving.
    kernel_params: HashMap<String, Vec<ast_types::Type>>,
    /// Generic free-function templates, keyed by name. A generic function is
    /// never lowered as-is; each distinct set of type arguments produces one
    /// monomorphized concrete function instead.
    generic_templates: HashMap<String, Rc<ast_types::FunctionDef>>,
    /// Generic struct templates, keyed by name. Each distinct set of type
    /// arguments produces one monomorphized concrete struct emitted as an ordinary
    /// [`neuro_hir::HirItem::Struct`], so backends need no generic awareness.
    generic_structs: HashMap<String, Rc<ast_types::StructDef>>,
    /// Generic `impl` templates keyed by base struct name. Instantiating a
    /// generic struct also emits each matching impl's methods for the instance.
    generic_impls: HashMap<String, Vec<Rc<ast_types::ImplDef>>>,
    /// Generic-struct instance name → the template and arguments it was built with,
    /// recorded once it is materialized (registered in [`Self::structs`] and queued for
    /// emission), so each is produced exactly once.
    struct_instances: HashMap<String, (String, Vec<MonoArg>)>,
    /// Generic-struct instances discovered but whose HIR items are not yet emitted.
    mono_struct_pending: Vec<MonoStruct>,
    /// Struct and enum instances whose deferred impls a use registered, and whose bodies
    /// are not yet emitted.
    mono_deferred_pending: Vec<MonoStruct>,
    /// The instances whose method signatures are being registered or whose method bodies
    /// are being emitted, innermost last, as `(template, instance)`.
    instance_stack: Vec<(String, String)>,
    /// Instances whose deferrable impls wait for a use. A larger instance of a template
    /// born under one of its instances in [`Self::instance_stack`] lands here, which
    /// closes a `-> W<W<I>>` chain.
    deferred_impls: HashMap<String, Deferred>,
    /// Generic methods keyed `Type__method`, a generic impl's under each instance's name,
    /// with what the body lowers under besides the method's own parameters.
    generic_methods: HashMap<String, Rc<GenericMethod>>,
    /// Generic-method instances discovered but not yet lowered.
    mono_method_pending: Vec<MonoMethod>,
    /// Active type-parameter substitution while a monomorphized instance body is being
    /// lowered: parameter name → concrete type. Empty outside instance lowering; a
    /// `Named` annotation matching an entry resolves to the concrete type.
    type_subst: HashMap<String, HirType>,
    /// Active const-parameter substitution while a monomorphized instance body is being
    /// lowered: const parameter name → concrete value. An array length or value
    /// reference naming an entry resolves to that value. Empty outside instance lowering.
    const_subst: HashMap<String, u64>,
    /// The declared integer type of each active const parameter, so a value
    /// reference to one lowers to a correctly-typed integer literal. Parallel to
    /// [`Self::const_subst`].
    const_types: HashMap<String, HirType>,
    /// The `.clone()` calls in the instance body being lowered whose receiver is declared
    /// in a type parameter bound to a reference, by call span, each with the borrows the
    /// declaration wraps the parameter in. See `items::declared_receivers`. A span names
    /// one call only within a body, so this is emptied after each.
    param_receivers: HashMap<shared_types::Span, u32>,
    /// The `impl Trait` functions whose bodies are being lowered to find their return
    /// type, so one whose body reaches itself fails instead of recursing.
    probing_returns: HashSet<String>,
    /// Methods of generic-impl instances made while signatures were still registering,
    /// whose `impl Trait` return `resolve_impl_returns` finds once every signature is
    /// known. Empty after it: a later instance probes its method at once.
    held_instance_returns: Option<Vec<items::HeldReturn>>,
    /// Monomorphization worklist: instances discovered but not yet lowered.
    mono_pending: Vec<MonoInstance>,
    /// How many instances deep the body being lowered sits: 0 for an ordinary item, and
    /// one more than its requester for an instance's body or methods.
    mono_chain: Chain,
    /// Mangled names already queued or emitted, so each instance is produced once.
    mono_seen: HashSet<String>,
    /// Concrete instance functions produced by monomorphization, appended to the
    /// program after the ordinary items.
    mono_items: Vec<neuro_hir::HirItem>,
    /// The method-shaped helpers already emitted into `mono_items`, by name: a `{x:?}`
    /// helper per type whose `Debug` is written by hand, and a derived clone per type whose
    /// derived `.clone()` calls a field's own `clone`.
    derive_helpers: HashSet<String>,
    /// Lifted closure bodies discovered while lowering expressions, appended to the
    /// program as top-level [`neuro_hir::HirItem::Closure`] items.
    closure_items: Vec<neuro_hir::HirItem>,
    /// Monotonic counter that names each lifted closure uniquely (`__closure_N`).
    /// The `__` prefix is a reserved generated-symbol marker the checker forbids in
    /// user names, so a lifted closure can never collide with a user function.
    closure_counter: usize,
    /// Monotonic counter naming the binding each `??` desugar introduces for the
    /// unwrapped payload (`__coalesce_N`), so nested coalesces never shadow each other.
    coalesce_counter: usize,
    /// Monotonic counter naming the bindings each `?` desugar introduces (`__try_N`),
    /// so a chain of propagations in one expression never shadows itself.
    try_counter: usize,
    /// Monotonic counter naming the bindings an operator-trait call introduces for a
    /// borrowed operand that is not a place (`__operand_N`).
    operand_counter: usize,
    /// Monotonic counter naming the temporaries the dynamic-extent desugars introduce, so
    /// nested constructors and narrowings never shadow each other.
    extent_counter: usize,
    /// The dynamic extent names in scope, innermost last, each with the depth of the scope
    /// its hidden local lives in. A name leaves scope when that scope closes.
    extent_names: Vec<extents::ExtentName>,
    /// The declarations and checks the statement being lowered needs around it.
    extent_statement: extents::StatementExtents,
    /// The depth of the scope the statement being lowered sits in: where a name it first
    /// binds lives.
    extent_depth: usize,
    /// The signatures that name a dynamic extent, by lowered function or method name.
    extent_sigs: HashMap<String, extents::ExtentSignature>,
    /// The dynamic extents each non-generic struct's fields name, by struct name.
    struct_extents: HashMap<String, Vec<extents::FieldExtent>>,
    /// Monotonic counter naming the iterator and position bindings each `for`-loop
    /// protocol desugar introduces (`__iter_N` / `__iter_pos_N`), so nested loops over
    /// two iterators never shadow each other.
    protocol_counter: usize,
    /// The span of a `for` head's `.rev()` call while the head is lowered, taken (set to
    /// `None`) when its receiver is an array or `Vec` held by value, which the loop then
    /// walks from the end. Mirrors the checker's field of the same name.
    rev_head: Option<shared_types::Span>,
    /// Monotonic counter naming the position binding each `.flat(i)` on a tensor of rank
    /// two or more introduces (`__flat_N`), since every axis reads it.
    flat_counter: usize,
    /// Lowered name of each `@grad` function, generic instances included → its parameter
    /// names in order and what it differentiates.
    grad_params: HashMap<String, autodiff::GradParams>,
    /// What `grad` of a call to each `@grad` function or method returns, as written.
    written_grad_results: autodiff::GradResults,
    /// The `@no_grad` and `@checkpoint` functions lowered so far.
    marks: autodiff::Marks,
    /// The derivatives `grad` calls passing function values asked for, one per
    /// `@grad` function and distinct set of targets; derived once everything is lowered.
    grad_specializations: Vec<autodiff::Specialization>,
    /// Whether a `@grad` function takes a function value.
    grad_takes_functions: bool,
    /// Whether the body being lowered may pass a function value to `grad`, which makes
    /// `known_targets` matter.
    copies_captures: bool,
    /// The `val`s in scope bound to a function value whose target is known.
    known_targets: Vec<autodiff::KnownTarget>,
    /// Monotonic counter naming the copies of a local closure's captures.
    grad_capture_counter: usize,
}

/// One trait method's lowering-visible signature, in declaration order.
#[derive(Clone)]
struct TraitMethodInfo {
    name: String,
    /// Parameter types excluding the implicit `self`.
    params: Vec<HirType>,
    ret: HirType,
    /// The parameter and return types as written, which a `dyn Trait<Assoc = T>` call
    /// re-resolves with each `Self::Assoc` standing for its binding.
    decl: (Vec<ast_types::Type>, Option<ast_types::Type>),
}

/// How a binary operator desugars to an operator-trait method call.
#[derive(Clone)]
struct OpDispatch {
    /// The backing method name (`add`, `eq`, `lt`, …).
    method: String,
    /// The method's declared right-hand parameter type. A `Reference` on a bare operand
    /// means the call borrows it (the comparison traits take `rhs: &Rhs`).
    rhs_param: HirType,
    /// The operator's result type: the impl's `Output`, or `bool` for comparisons.
    result: HirType,
}

/// One pending monomorphization: the generic template `fn_name`, the concrete type
/// arguments (in the template's type-parameter order), and the mangled instance name
/// the call site refers to.
#[derive(Clone)]
struct MonoInstance {
    chain: Chain,
    mangled: String,
    fn_name: String,
    subst: HashMap<String, HirType>,
    const_subst: HashMap<String, u64>,
}

/// One concrete generic argument in a monomorphized instance: either a type (for
/// a type parameter) or an integer value (for a const parameter). Positional against the
/// template's generic parameters in declaration order.
#[derive(Clone)]
enum MonoArg {
    Type(HirType),
    Const(u64),
}

/// One pending generic-struct instantiation: the base template name, the
/// mangled instance name, the concrete type arguments (in declaration order), and the
/// type-parameter substitution. Emission produces one `HirItem::Struct` plus one
/// `HirItem::Impl` per matching generic impl in `impls`. On
/// [`Lowerer::mono_deferred_pending`] it is a struct or enum instance whose deferred impls
/// alone are emitted.
#[derive(Clone)]
struct MonoStruct {
    chain: Chain,
    base: String,
    mangled: String,
    subst: HashMap<String, HirType>,
    const_subst: HashMap<String, u64>,
    impls: ImplSet,
}

/// Which of a generic type's impls one registration or emission of an instance covers.
/// A level of a self-nesting chain takes its eager impls when built and its deferred
/// ones (`Lowerer::is_deferrable`) as uses need them.
#[derive(Clone)]
enum ImplSet {
    All,
    Eager,
    /// One deferred method, which a call or a path names.
    Method(String),
    /// Every deferred method except those already asked for by name.
    Rest(std::collections::HashSet<String>),
}

impl ImplSet {
    fn covers_method(&self, name: &str) -> bool {
        match self {
            Self::All | Self::Eager => true,
            Self::Method(wanted) => wanted == name,
            Self::Rest(taken) => !taken.contains(name),
        }
    }
}

/// What a level of a self-nesting chain still owes: the chain that built it, and the
/// deferred methods already registered by name.
#[derive(Clone)]
struct Deferred {
    chain: Chain,
    taken: std::collections::HashSet<String>,
}

/// A generic method's template: the type whose impl declares it (an instance's name for a
/// generic impl), and the substitutions in force there, the impl's parameters and
/// associated-type bindings, which every instance of the method extends with its own.
#[derive(Clone)]
struct GenericMethod {
    type_name: String,
    self_type: HirType,
    def: ast_types::MethodDef,
    /// What `grad` of a call to it returns, for a `@grad` method.
    grad_result: Option<ast_types::Type>,
    subst: HashMap<String, HirType>,
    const_subst: HashMap<String, u64>,
    const_types: HashMap<String, HirType>,
}

/// One pending generic-method instance: the template's key, the instance's method name
/// within the type, and the full substitution its body lowers under.
#[derive(Clone)]
struct MonoMethod {
    chain: Chain,
    key: String,
    name: String,
    subst: HashMap<String, HirType>,
    const_subst: HashMap<String, u64>,
}

/// One pending generic-enum instantiation: the base template name, the mangled
/// instance name, and the substitutions its payload types resolve under. Emission
/// produces one `HirItem::Enum` carrying fully concrete payloads.
#[derive(Clone)]
struct MonoEnum {
    chain: Chain,
    base: String,
    mangled: String,
    subst: HashMap<String, HirType>,
    const_subst: HashMap<String, u64>,
    impls: ImplSet,
}

/// Lower a type-checked program to typed HIR.
///
/// The `items` must come from a program that passed `semantic_analysis::type_check`;
/// lowering assumes well-typedness and re-derives each expression's resolved type.
///
/// # Errors
///
/// Returns a [`LoweringError`] if an AST shape the type checker should have rejected
/// reaches lowering (an unresolved type, binding, or call target). A well-typed
/// program never triggers these.
pub fn lower_program(items: &[Item]) -> Result<HirProgram, LoweringError> {
    let mut lowerer = Lowerer::new();
    let (items, written) = autodiff::with_gradient_structs(items);
    lowerer.written_grad_results = written;
    let items = lowerer.kernel_signatures(&items);
    lowerer.register_items(&items)?;
    lowerer.lower_program(&items)
}

impl Lowerer {
    fn new() -> Self {
        Self {
            functions: HashMap::new(),
            structs: HashMap::new(),
            enums: HashMap::new(),
            generic_enums: HashMap::new(),
            enum_instance_base: HashMap::new(),
            enum_instance_args: HashMap::new(),
            mono_enum_pending: Vec::new(),
            newtypes: HashMap::new(),
            clone_structs: HashSet::new(),
            copy_structs: HashSet::new(),
            generic_copy_bounds: HashMap::new(),
            mut_self_method_names: HashSet::new(),
            borrowed_captures: HashSet::new(),
            partial_eq_structs: HashSet::new(),
            debug_structs: HashSet::new(),
            hashable_structs: HashSet::new(),
            impl_methods: HashMap::new(),
            trait_impls: HashSet::new(),
            trait_assoc: HashMap::new(),
            traits: HashMap::new(),
            supertraits: HashMap::new(),
            operator_binary_impls: HashMap::new(),
            operator_unary_impls: HashMap::new(),
            operator_assign_impls: HashMap::new(),
            constants: HashMap::new(),
            constant_values: HashMap::new(),
            scopes: Vec::new(),
            loop_stack: Vec::new(),
            current_return: HirType::Void,
            written_return: None,
            written_types: HashMap::new(),
            pool_moves: Vec::new(),
            written_bindings: Vec::new(),
            in_kernel: false,
            grid_aliases: Vec::new(),
            transfers: false,
            kernel_params: HashMap::new(),
            generic_templates: HashMap::new(),
            generic_structs: HashMap::new(),
            generic_impls: HashMap::new(),
            struct_instances: HashMap::new(),
            mono_struct_pending: Vec::new(),
            mono_deferred_pending: Vec::new(),
            instance_stack: Vec::new(),
            deferred_impls: HashMap::new(),
            generic_methods: HashMap::new(),
            mono_method_pending: Vec::new(),
            type_subst: HashMap::new(),
            const_subst: HashMap::new(),
            const_types: HashMap::new(),
            param_receivers: HashMap::new(),
            probing_returns: HashSet::new(),
            held_instance_returns: Some(Vec::new()),
            mono_pending: Vec::new(),
            mono_chain: Chain::default(),
            mono_seen: HashSet::new(),
            mono_items: Vec::new(),
            derive_helpers: HashSet::new(),
            closure_items: Vec::new(),
            closure_counter: 0,
            coalesce_counter: 0,
            try_counter: 0,
            operand_counter: 0,
            extent_counter: 0,
            extent_names: Vec::new(),
            extent_statement: extents::StatementExtents::default(),
            extent_depth: 0,
            extent_sigs: HashMap::new(),
            struct_extents: HashMap::new(),
            protocol_counter: 0,
            rev_head: None,
            flat_counter: 0,
            grad_params: HashMap::new(),
            written_grad_results: autodiff::GradResults::default(),
            marks: autodiff::Marks::default(),
            grad_specializations: Vec::new(),
            grad_takes_functions: false,
            copies_captures: false,
            known_targets: Vec::new(),
            grad_capture_counter: 0,
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
        let depth = self.scopes.len();
        self.grid_aliases.retain(|(at, _, _)| *at <= depth);
        self.written_bindings.retain(|(at, _, _)| *at <= depth);
        self.extent_names.retain(|entry| entry.depth <= depth);
        self.known_targets.retain(|known| known.depth <= depth);
    }

    /// The annotation of the binding `name` resolves to here, when it was declared with one.
    fn binding_annotation(&self, name: &str) -> Option<&ast_types::Type> {
        let depth = self
            .scopes
            .iter()
            .rposition(|scope| scope.contains_key(name))?
            + 1;
        self.written_bindings
            .iter()
            .rev()
            .find(|(at, written, _)| *at == depth && written == name)
            .map(|(_, _, ty)| ty)
    }

    /// Define a binding in the innermost scope. A missing scope is a lowering bug
    /// (every body opens a scope first), so the define is silently dropped rather
    /// than panicking; the subsequent lookup would surface it as an error.
    fn define(&mut self, name: String, ty: HirType) {
        let depth = self.scopes.len();
        self.grid_aliases
            .retain(|(at, alias, _)| *at != depth || *alias != name);
        self.written_bindings
            .retain(|(at, written, _)| *at != depth || *written != name);
        self.known_targets
            .retain(|known| known.depth != depth || known.name != name);
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, ty);
        }
    }

    /// Resolve a binding's type: innermost scope outward, then module constants,
    /// matching the checker's "locals shadow constants" precedence.
    fn lookup(&self, name: &str) -> Option<HirType> {
        for scope in self.scopes.iter().rev() {
            if let Some(ty) = scope.get(name) {
                return Some(ty.clone());
            }
        }
        self.constants.get(name).cloned()
    }

    /// Whether `name` is a generic enum template, which is monomorphized per set of
    /// type arguments rather than lowered directly.
    fn is_generic_enum(&self, name: &str) -> bool {
        self.generic_enums.contains_key(name)
    }

    /// Resolve a binding's type in the lexical scope stack only, excluding module
    /// constants. A closure captures local bindings by value; a constant is a global
    /// the backend references directly, so it is never a capture.
    fn lookup_local(&self, name: &str) -> Option<HirType> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(name).cloned())
    }
}

/// Whether `t` is a signed or unsigned integer type.
pub(crate) fn is_integer(t: &HirType) -> bool {
    matches!(
        t,
        HirType::I8
            | HirType::I16
            | HirType::I32
            | HirType::I64
            | HirType::U8
            | HirType::U16
            | HirType::U32
            | HirType::U64
    )
}

/// Whether `t` is a full-precision float (`f32`/`f64`). Half-precision is excluded: a
/// gradient is taken only over these two.
pub(crate) fn is_full_float(t: &HirType) -> bool {
    matches!(t, HirType::F32 | HirType::F64)
}

/// Whether `t` is any float with the scalar surface, half-precision included.
pub(crate) fn is_float(t: &HirType) -> bool {
    matches!(t, HirType::F16 | HirType::BF16) || is_full_float(t)
}

/// Whether `t` is a numeric type usable with `-` / arithmetic (integer or
/// full-precision float). Half-precision is excluded.
pub(crate) fn is_numeric(t: &HirType) -> bool {
    is_integer(t) || is_full_float(t)
}

/// A checker escape: a construct the type checker should have rejected reached lowering.
pub(crate) fn malformed(detail: String) -> LoweringError {
    LoweringError::Malformed { detail }
}

/// Whether `t` is `string` or a borrow of `string` (`&string` slice). Used to detect
/// the string-concatenation form of `+`.
fn peels_to_string(t: &HirType) -> bool {
    matches!(t.referent(), HirType::String)
}

impl Lowerer {
    /// Unify a generic template's parameter annotation against a concrete argument type,
    /// recording each type parameter's binding in `subst`. The program is already
    /// well-typed, so the structures always align; positions that mention no type
    /// parameter contribute no binding.
    fn unify_ast_hir(
        &self,
        param: &ast_types::Type,
        arg: &HirType,
        gnames: &HashSet<String>,
        cnames: &HashSet<String>,
        subst: &mut HashMap<String, HirType>,
        const_subst: &mut HashMap<String, u64>,
    ) {
        match (param, arg) {
            (ast_types::Type::Named(ident), _) if gnames.contains(&ident.name) => {
                subst
                    .entry(ident.name.clone())
                    .or_insert_with(|| arg.clone());
            }
            (
                ast_types::Type::Reference { inner: pi, .. },
                HirType::Reference { inner: ai, .. },
            ) => self.unify_ast_hir(pi, ai, gnames, cnames, subst, const_subst),
            (
                ast_types::Type::Array {
                    element: pe,
                    size: psize,
                    ..
                },
                HirType::Array {
                    element: ae,
                    size: asize,
                },
            ) => {
                // A const-parameter length binds that parameter to the argument's length.
                if let ast_types::ArraySize::Const(id) = psize
                    && cnames.contains(&id.name)
                {
                    const_subst.entry(id.name.clone()).or_insert(*asize as u64);
                }
                self.unify_ast_hir(pe, ae, gnames, cnames, subst, const_subst)
            }
            // A tensor parameter's shape binds every extent parameter it names to the
            // argument's extent at that axis, which is what makes `matmul<M, N, K>` infer
            // its three extents from two arguments, and its splice to the axes between.
            (
                ast_types::Type::Tensor {
                    element_type: pe,
                    shape: pshape,
                    ..
                },
                HirType::Tensor {
                    element: ae,
                    shape: ashape,
                    names,
                },
            ) => {
                // A splice takes the axes the entries around it leave over, as the
                // checker's unification splits them; the template holds at most one.
                let at = pshape
                    .iter()
                    .position(|dim| matches!(dim.extent, ast_types::TensorExtent::Splice(_)));
                let (before, after) = match at {
                    Some(at) => (at, pshape.len() - at - 1),
                    None => (pshape.len(), 0),
                };
                if before + after > ashape.len() || (at.is_none() && pshape.len() != ashape.len()) {
                    return;
                }
                let taken = before..ashape.len() - after;
                let aligned = pshape.iter().take(before).zip(&ashape[..before]).chain(
                    pshape
                        .iter()
                        .skip(before + 1)
                        .zip(&ashape[ashape.len() - after..]),
                );
                for (dim, extent) in aligned {
                    // A `?` argument axis carries no value, so it binds no shape parameter;
                    // the checker has already refused the call that would need one.
                    let (ast_types::TensorExtent::Param(id), Some(extent)) = (&dim.extent, extent)
                    else {
                        continue;
                    };
                    if cnames.contains(&id.name) {
                        const_subst.entry(id.name.clone()).or_insert(*extent as u64);
                    }
                }
                if let Some(at) = at
                    && let ast_types::TensorExtent::Splice(id) = &pshape[at].extent
                    && gnames.contains(&id.name)
                {
                    let names = names.0.get(taken.clone()).map(<[_]>::to_vec);
                    let names = names.unwrap_or_else(|| vec![None; taken.len()]);
                    subst.entry(id.name.clone()).or_insert_with(|| {
                        crate::types::shape_carrier(ashape[taken].to_vec(), AxisNames(names))
                    });
                }
                self.unify_ast_hir(pe, ae, gnames, cnames, subst, const_subst)
            }
            // `&[T]` takes a slice, an array or a `Vec`, as the checker's unification does.
            (
                ast_types::Type::Slice { element: pe, .. },
                HirType::Slice(ae) | HirType::Array { element: ae, .. },
            ) => self.unify_ast_hir(pe, ae, gnames, cnames, subst, const_subst),
            (
                ast_types::Type::Slice { element: pe, .. },
                HirType::Collection {
                    kind: neuro_hir::HirCollectionKind::Vec,
                    args,
                },
            ) => {
                if let [ae] = args.as_slice() {
                    self.unify_ast_hir(pe, ae, gnames, cnames, subst, const_subst);
                }
            }
            (ast_types::Type::Tuple { elements: pe, .. }, HirType::Tuple(ae))
                if pe.len() == ae.len() =>
            {
                for (p, a) in pe.iter().zip(ae) {
                    self.unify_ast_hir(p, a, gnames, cnames, subst, const_subst);
                }
            }
            (
                ast_types::Type::Function {
                    params: pp,
                    ret: pr,
                    ..
                },
                HirType::Function {
                    params: ap,
                    ret: ar,
                },
            ) if pp.len() == ap.len() => {
                for (p, a) in pp.iter().zip(ap) {
                    self.unify_ast_hir(p, a, gnames, cnames, subst, const_subst);
                }
                self.unify_ast_hir(pr, ar, gnames, cnames, subst, const_subst);
            }
            (ast_types::Type::Generic { args, .. }, HirType::Collection { args: built, .. }) => {
                for (arg, ty) in args.iter().zip(built) {
                    if let ast_types::GenericArg::Type(arg) = arg {
                        self.unify_ast_hir(arg, ty, gnames, cnames, subst, const_subst);
                    }
                }
            }
            // `Inner<U>` against the instance `Inner<i32>`: an instance carries its arguments,
            // so the parameters its annotation names bind through them.
            (
                ast_types::Type::Generic { name, args, .. },
                HirType::Struct(instance) | HirType::Enum(instance),
            ) => {
                let Some((base, built_with)) = self.instance_args(instance) else {
                    return;
                };
                if base != name.name {
                    return;
                }
                for (p, a) in args.iter().zip(built_with) {
                    match (p, a) {
                        // `Ring<N>`: the instance's extent binds the size parameter passed.
                        (
                            ast_types::GenericArg::Type(ast_types::Type::Named(id)),
                            MonoArg::Const(value),
                        ) if cnames.contains(&id.name) => {
                            const_subst.entry(id.name.clone()).or_insert(*value);
                        }
                        (ast_types::GenericArg::Type(p), MonoArg::Type(a)) => {
                            self.unify_ast_hir(p, a, gnames, cnames, subst, const_subst);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    /// Where a new instance requested by the body being lowered sits: one deeper, and
    /// started from `request` when the body is ordinary code rather than an instance.
    fn next_link(&self, name: &str, request: Option<Span>) -> Result<Chain, LoweringError> {
        let depth = self.mono_chain.depth + 1;
        if depth > MAX_INSTANCE_DEPTH {
            return Err(LoweringError::InstantiationTooDeep {
                name: name.to_string(),
                limit: MAX_INSTANCE_DEPTH,
            });
        }
        Ok(Chain {
            depth,
            origin: self.mono_chain.origin.or(request),
        })
    }

    /// The template a struct or enum instance was built from, with its arguments.
    fn instance_args(&self, instance: &str) -> Option<(&str, &[MonoArg])> {
        if let Some((base, args)) = self.struct_instances.get(instance) {
            return Some((base, args));
        }
        let base = self.enum_instance_base.get(instance)?;
        Some((base, self.enum_instance_args.get(instance)?))
    }
}

/// Resolve a tensor extent to a concrete value. A literal is taken as-is; a shape
/// parameter is looked up in `const_subst` (populated while a monomorphized instance
/// body is lowered), so no symbolic extent reaches the HIR.
fn resolve_tensor_dim(
    dim: &ast_types::TensorDim,
    const_subst: &HashMap<String, u64>,
    count: &dyn Fn(&str) -> Option<i128>,
) -> Result<Option<usize>, LoweringError> {
    match &dim.extent {
        ast_types::TensorExtent::Literal(extent) => Ok(Some(*extent)),
        ast_types::TensorExtent::Dynamic(_) | ast_types::TensorExtent::NamedDynamic(_) => Ok(None),
        ast_types::TensorExtent::Param(id) => const_subst
            .get(&id.name)
            .map(|v| Some(*v as usize))
            .ok_or_else(|| LoweringError::UnresolvedType {
                name: format!("tensor dimension '{}'", id.name),
            }),
        ast_types::TensorExtent::Splice(id) => Err(malformed(format!(
            "the splice `..{}` reached a single tensor axis",
            id.name
        ))),
        ast_types::TensorExtent::Expr(expr) => {
            let value = tensor_shape::extent_value(expr, const_subst, count)
                .and_then(|value| usize::try_from(value).ok());
            match value {
                Some(value) => Ok(Some(value)),
                None => Err(instance_check(
                    format!(
                        "the extent `{}` has no value at this instance: it divides by zero or \
                         is negative, and an axis has a non-negative extent",
                        tensor_shape::extent_text(expr)
                    ),
                    expr.span(),
                )),
            }
        }
    }
}

/// The extents of a shape every one of whose axes is static.
///
/// Only the sites that need every extent as a value call this: tensor literals and the
/// constructors that take their elements, which the checker keeps static. A `?` axis
/// reaching one is a compiler bug rather than a program error, reported as a value, since a
/// lowering pass has no business panicking.
fn static_extents(shape: &[Option<usize>]) -> Result<Vec<usize>, LoweringError> {
    shape
        .iter()
        .map(|extent| {
            extent.ok_or_else(|| LoweringError::Malformed {
                detail: "a dynamic `?` extent reached an operation that needs its value"
                    .to_string(),
            })
        })
        .collect()
}

/// Resolve a fixed-size array length annotation to a concrete value. A
/// literal is taken as-is; a `const`-parameter length is looked up in `const_subst`
/// (populated while a monomorphized instance body is lowered).
fn resolve_array_size(
    size: &ast_types::ArraySize,
    const_subst: &HashMap<String, u64>,
) -> Result<usize, LoweringError> {
    match size {
        ast_types::ArraySize::Literal(n) => Ok(*n as usize),
        ast_types::ArraySize::Const(id) => const_subst
            .get(&id.name)
            .map(|v| *v as usize)
            .ok_or_else(|| LoweringError::UnresolvedType {
                name: format!("const array length '{}'", id.name),
            }),
    }
}

/// Separates a template's name from its type arguments in an instance's name. `$` is
/// not an identifier character, so no declared name can equal an instance's: without it,
/// a function named `size_g_i32` would share the symbol of `size<i32>`.
const INSTANCE_MARKER: &str = "$g";

/// The mangled symbol name of a monomorphized function instance: the template name, the
/// [`INSTANCE_MARKER`], and each type argument's mangled form in declaration order.
///
/// The marker deliberately avoids `__`, which is reserved workspace-wide as the
/// receiver/method separator; codegen recovers a method's receiver struct by splitting
/// its symbol on `__`, so an instance name containing one would be misread as a method
/// of a struct that does not exist. [`mangle_struct_instance`] uses the same marker.
fn mangle_instance(
    name: &str,
    generics: &[ast_types::GenericParam],
    subst: &HashMap<String, HirType>,
    const_subst: &HashMap<String, u64>,
) -> String {
    let mut out = format!("{}{}", name, INSTANCE_MARKER);
    for gp in generics {
        let arg = match &gp.kind {
            ast_types::GenericParamKind::Const(_) | ast_types::GenericParamKind::Extent => {
                const_subst
                    .get(&gp.name.name)
                    .map(|v| format!("c{}", v))
                    .unwrap_or_else(|| "unresolved".to_string())
            }
            ast_types::GenericParamKind::Type | ast_types::GenericParamKind::Shape => subst
                .get(&gp.name.name)
                .map(mangle_type)
                .unwrap_or_else(|| "unresolved".to_string()),
        };
        out.push('_');
        out.push_str(&arg);
    }
    out
}

/// A symbol-safe token for a concrete type, used to build monomorphized instance names.
///
/// Two different types must never share a token, or two instances would share a symbol.
/// Every token is therefore self-delimiting: a built-in type starts with its own fixed
/// spelling, a name a program chose (a struct, enum, newtype or trait) is prefixed with
/// its length, which no built-in spelling starts with since a name cannot start with a
/// digit, and a function type spells its parameter count, parameters and result. So
/// `struct tup2_i32_i32` (`12tup2_i32_i32`) is not the tuple `(i32, i32)` (`tup2_i32_i32`),
/// and `Pair<A_B, C>` is not `Pair<A, B_C>`.
fn mangle_type(ty: &HirType) -> String {
    match ty {
        HirType::I8 => "i8".to_string(),
        HirType::I16 => "i16".to_string(),
        HirType::I32 => "i32".to_string(),
        HirType::I64 => "i64".to_string(),
        HirType::U8 => "u8".to_string(),
        HirType::U16 => "u16".to_string(),
        HirType::U32 => "u32".to_string(),
        HirType::U64 => "u64".to_string(),
        HirType::F8E4M3 => "f8e4m3".to_string(),
        HirType::F8E5M2 => "f8e5m2".to_string(),
        HirType::F16 => "f16".to_string(),
        HirType::BF16 => "bf16".to_string(),
        HirType::F32 => "f32".to_string(),
        HirType::F64 => "f64".to_string(),
        HirType::Bool => "bool".to_string(),
        HirType::Char => "char".to_string(),
        HirType::String => "string".to_string(),
        HirType::Void => "void".to_string(),
        HirType::Struct(name) | HirType::Enum(name) | HirType::Newtype { name, .. } => {
            format!("{}{}", name.len(), name)
        }
        HirType::Reference { inner, mutable } => {
            format!(
                "{}ref_{}",
                if *mutable { "mut" } else { "" },
                mangle_type(inner)
            )
        }
        HirType::Array { element, size } => format!("arr{}_{}", size, mangle_type(element)),
        HirType::Slice(element) => format!("slice_{}", mangle_type(element)),
        // No token may end in `_`: a method key appends `__<method>`, and a third `_`
        // makes codegen split the receiver off one character early.
        HirType::Tensor { element, shape, .. } if shape.is_empty() => {
            format!("tensor_{}_r0", mangle_type(element))
        }
        HirType::Tensor { element, shape, .. } => {
            let extents: Vec<String> = shape.iter().map(neuro_hir::extent_display).collect();
            format!("tensor_{}_{}", mangle_type(element), extents.join("x"))
        }
        HirType::Tuple(elements) => {
            let mut token = format!("tup{}", elements.len());
            for part in elements.iter().map(mangle_type) {
                token.push('_');
                token.push_str(&part);
            }
            token
        }
        HirType::DynObject(name, assoc) => {
            let mut token = format!("dyn{}{}", name.len(), name);
            for (assoc_name, ty) in assoc {
                token.push_str(&format!(
                    "_{}{}_{}",
                    assoc_name.len(),
                    assoc_name,
                    mangle_type(ty)
                ));
            }
            token
        }
        HirType::Function { params, ret } => {
            let parts: Vec<String> = params.iter().map(mangle_type).collect();
            let mut token = format!("fn{}", params.len());
            for part in parts.iter().chain(std::iter::once(&mangle_type(ret))) {
                token.push('_');
                token.push_str(part);
            }
            token
        }
        HirType::Collection { kind, args } if args.is_empty() => kind.mangle_tag().to_string(),
        HirType::Collection { kind, args } => {
            let parts: Vec<String> = args.iter().map(mangle_type).collect();
            format!("{}_{}", kind.mangle_tag(), parts.join("_"))
        }
    }
}

/// The mangled symbol name of a monomorphized generic-struct instance: the base
/// name, the [`INSTANCE_MARKER`], and each type argument's mangled form.
///
/// Like [`mangle_instance`], this never contains `__`: codegen recovers a method's
/// receiver struct by splitting the method symbol on `__`, so a struct name with `__`
/// in it would corrupt that recovery. A method of this instance is keyed
/// `<instance>__<method>`, with exactly one `__`, which only holds because neither half
/// can introduce another.
fn mangle_struct_instance(base: &str, args: &[MonoArg]) -> String {
    let parts: Vec<String> = args
        .iter()
        .map(|a| match a {
            MonoArg::Type(t) => mangle_type(t),
            MonoArg::Const(v) => format!("c{}", v),
        })
        .collect();
    format!("{}{}_{}", base, INSTANCE_MARKER, parts.join("_"))
}
