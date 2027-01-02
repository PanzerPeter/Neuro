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
use neuro_hir::{HirGridIndex, HirProgram, HirType};
use shared_types::Span;

pub use errors::LoweringError;
use errors::{instance_check, malformed};
use instance_names::{describe_instance, mangle_instance, mangle_struct_instance, mangle_type};
use type_matching::{resolve_array_size, resolve_tensor_dim, static_extents};

mod autodiff;
mod bound_assoc;
mod closures;
mod collections;
mod container_iterators;
mod derivable;
mod elementwise_math;
mod errors;
mod expressions;
mod extents;
mod instance_names;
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
mod type_matching;
mod types;
mod val_else;

#[cfg(test)]
mod tests;

/// Where an instance sits among the instances that requested one another: how deep, and
/// the call in ordinary code the chain started from, which supplied its arguments.
#[derive(Clone, Copy, Default)]
struct Chain {
    depth: u32,
    origin: Option<Span>,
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

/// Whether `t` is `string` or a borrow of `string` (`&string` slice). Used to detect
/// the string-concatenation form of `+`.
fn peels_to_string(t: &HirType) -> bool {
    matches!(t.referent(), HirType::String)
}
