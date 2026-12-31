use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use ast_types::{Attribute, Item, MethodDef, ModuleId, Stmt};

use crate::errors::TypeError;
use crate::symbol_table::{MoveState, SymbolTable};
use crate::types::{FunctionMode, Type};
use crate::warnings::{Warning, WarningCode};

pub(crate) struct TypeChecker {
    symbols: SymbolTable,
    /// Function signatures (global scope): includes mangled method names
    functions: HashMap<String, Type>,
    /// Struct definitions: name → ordered list of (field_name, field_type)
    struct_defs: HashMap<String, Vec<(String, Type)>>,
    /// Struct name → the module its declaration was written in. Only module resolution
    /// knows this; everything the parser produces alone is one module.
    struct_modules: HashMap<String, ModuleId>,
    /// Struct name → the fields it keeps to itself. A field is private unless its
    /// declaration carries `export`, and a private field is reachable only from the
    /// module that declares the struct.
    private_fields: HashMap<String, HashSet<String>>,
    /// The module whose body is being checked. Field visibility is the difference
    /// between this and the struct's own module, and nothing else in the checker
    /// depends on it.
    current_module: ModuleId,
    /// The module each inline block is written in, by id; see [`crate::type_check_program`].
    module_parents: Vec<Option<ModuleId>>,
    /// The standard library's modules, whose bodies alone may call the runtime intrinsics.
    library_modules: HashSet<ModuleId>,
    /// Enum definitions: name → ordered list of variants. The order is the
    /// declaration order, which is also the discriminant order used by codegen.
    ///
    /// A generic enum's template is also kept here under its base name, with
    /// [`Type::Generic`] placeholders for its payloads, so construction sites can infer
    /// the type arguments from the payload shapes. The base name is not a usable type.
    enum_defs: HashMap<String, Vec<EnumVariantInfo>>,
    /// Generic enum templates, keyed by name. A generic enum is NOT a usable type
    /// on its own; each distinct set of type arguments is monomorphized into a distinct
    /// nominal enum registered in `enum_defs` on demand.
    generic_enums: HashMap<String, Rc<ast_types::EnumDef>>,
    /// Monomorphized enum instance name → the generic enum it came from and the type
    /// arguments it was built with. Lets a construction or pattern written with the base
    /// name (`Option::Some`) resolve against a concrete instance (`Option<i32>`), and
    /// lets an enclosing return type supply arguments a construction's payload leaves
    /// undetermined.
    enum_instances: HashMap<String, (String, Vec<Type>)>,
    /// Newtype definitions: name → resolved inner type. A newtype is a
    /// distinct nominal type wrapping this inner type; construction is `Name(value)`
    /// and the inner value is read via `.0`.
    newtype_defs: HashMap<String, Type>,
    /// Names of structs that derive `Copy` (`@derive(Copy)`). A Copy struct is
    /// duplicated on assignment instead of moved.
    copy_structs: HashSet<String>,
    /// Generic structs with a hand-written `impl Copy`: for each of the struct's
    /// parameters, whether the impl bounds it by `Copy`. An instance copies when those
    /// arguments and all of its fields do (see [`Self::struct_copies`]).
    generic_copy_bounds: HashMap<String, Vec<bool>>,
    /// Names of structs that derive `Clone`, either explicitly via `@derive(Clone)`
    /// or implicitly because they derive `Copy`. A Clone struct supports `.clone()`.
    clone_structs: HashSet<String>,
    /// Names of structs that derive `Debug` (`@derive(Debug)`). Only these render in a
    /// `{x:?}` interpolation hole; every other aggregate stays unformattable.
    debug_structs: HashSet<String>,
    /// Names of structs that derive `PartialEq` (`@derive(PartialEq)`). `==` / `!=` on
    /// one compares its fields; the operator does not route through a method, so this is
    /// distinct from a hand-written `impl PartialEq` in `operator_binary_impls`.
    partial_eq_structs: HashSet<String>,
    /// Names of structs that derive `Hashable` (`@derive(Hashable)`): their hash folds
    /// the fields' hashes, generated with no `hash` method to call.
    hashable_structs: HashSet<String>,
    /// Names of structs and enums with an `impl Drop` block. A `pool` block refuses to own
    /// a value of one unless it is also `PoolAware`: the arena releases in a single store and
    /// cannot run an arbitrary destructor per object.
    drop_types: HashSet<String>,
    /// Field reads off a temporary (`make().v`, `make().h.v`) that sit inside a value whose
    /// type implements `Drop`, keyed by the read's span, with that type. A temporary has no
    /// binding for the move rule to find, so a by-value use of one is refused through this.
    temporary_drop_parts: HashMap<shared_types::Span, Type>,
    /// Methods per struct: struct_name → method_name → mangled function key in `functions`
    ///
    /// The mangled key follows the convention `StructName__methodName`.
    impl_methods: HashMap<String, HashMap<String, String>>,
    /// The parameter names each method declares, which a call's named arguments bind to
    /// once the receiver's type picks the method.
    method_labels: named_methods::MethodLabels,
    /// Mangled keys of `&mut self` methods. Calling one takes an exclusive
    /// borrow of the receiver, so the receiver must be a mutable place and must not
    /// already be borrowed; checked at the call site like a `&mut place` borrow.
    mut_self_methods: HashSet<String>,
    /// Mangled keys of consuming (`self`) methods. Calling one moves the receiver,
    /// so the call site records the move and the callee owns the value it was handed.
    consuming_self_methods: HashSet<String>,
    /// Generic free-function templates, keyed by name. A generic function is
    /// NOT placed in `functions`: calls to it route through generic inference, which
    /// substitutes concrete type arguments per call site (monomorphization).
    generic_funcs: HashMap<String, GenericFnSig>,
    /// Generic methods, keyed by the method's mangled key in `functions`, generic-impl
    /// instances included, with the parameters each declares itself.
    generic_methods: HashMap<String, MethodGenerics>,
    /// Functions carrying a `@grad`, generic templates included by name, with the type
    /// `grad` of a call to each has.
    grad_results: HashMap<String, Type>,
    /// The same as written, for every `@grad` function and method.
    written_grad_results: grad_types::GradResults,
    /// Generic struct templates, keyed by name. A generic struct is NOT a
    /// usable type on its own; each distinct set of type arguments is monomorphized
    /// into a distinct nominal struct registered in `struct_defs` on demand. The
    /// template's field types (carrying [`Type::Generic`] placeholders) are also kept
    /// in `struct_defs` under the base name so generic method bodies type-check.
    generic_structs: HashMap<String, Rc<ast_types::StructDef>>,
    /// Generic `impl` templates keyed by base struct name: `impl<T> Wrapper<T>`.
    /// Instantiating a generic struct also instantiates each matching impl's methods.
    /// Shared, so instantiating an instance copies handles rather than method bodies.
    generic_impls: HashMap<String, Vec<Rc<ast_types::ImplDef>>>,
    /// The instances whose impls are being registered, innermost last, as `(template,
    /// instance)`. Registering an instance's method signatures can instantiate the types
    /// they name, so a signature naming its own type nested in itself (`-> W<W<I>>`)
    /// would recurse without end were every instance registered in full at once.
    registering_instances: Vec<(String, String)>,
    /// Instances whose deferrable impls (inherent, or a trait impl building a larger
    /// instance) wait for a use, keyed by instance name, with the
    /// template, the arguments and the span that built them. A larger instance of a
    /// template born while one of its instances registers lands here, which is what
    /// closes the `-> W<W<I>>` chain; the first expression of the type registers them.
    deferred_impls: HashMap<String, (String, Vec<Type>, shared_types::Span)>,
    /// The bounds a generic `impl` puts on its parameters (`impl<T: Show> Cell<T>`),
    /// keyed by each of its methods' template key (`Cell__get`). An instance's
    /// arguments are checked against them at a call, not at instantiation: an instance
    /// that never calls a bounded method is fine, as in Rust.
    impl_bounds: HashMap<String, HashMap<String, Vec<BoundInfo>>>,
    /// User-declared traits keyed by name: each carries its method signatures so
    /// `impl Trait for Type` conformance and generic-body trait-method dispatch resolve.
    traits: HashMap<String, TraitInfo>,
    /// Every declared trait name, known before any trait is registered. A struct field
    /// is resolved in the pass that registers structs, which a trait's method signatures
    /// need to run first, so a field's `dyn Trait` resolves against the name alone.
    trait_names: HashSet<String>,
    /// `dyn Trait` types resolved before their trait was registered, with where they
    /// were written: object safety needs the methods, so it is checked once they exist.
    deferred_object_safety: Vec<(Type, shared_types::Span)>,
    /// Whether every trait and its supertraits are registered, so an object-safety
    /// verdict can be reached rather than deferred.
    traits_registered: bool,
    /// Generic-struct instances made before any impl is registered, as (instance, template,
    /// where it was written): their derives' field rules wait for the impls a field may
    /// implement a derived trait through. `None` once those rules can run as instances arrive.
    deferred_instance_derives: Option<Vec<(String, String, shared_types::Span)>>,
    /// Associated-type bindings in scope: the name after `Self::` → the type an impl
    /// bound it to. Non-empty only while an `impl` block's signatures and method bodies
    /// are checked, which is exactly the region where `Self::Item` denotes a type.
    pub(crate) self_assoc: HashMap<String, Type>,
    /// What a trait's `Self` denotes: the implementing type while an impl is checked
    /// against the trait, and the bound parameter while a call through a bound reads a
    /// signature. `None` elsewhere, where a `Self` is misplaced.
    pub(crate) self_type: Option<Type>,
    /// Concrete `(trait name, implementing type name)` pairs that have an
    /// `impl Trait for Type` block. A generic bound `T: Trait` is satisfied at a
    /// call site exactly when the concrete type argument appears here.
    trait_impls: HashSet<(String, String)>,
    /// What each trait impl bound its associated types to:
    /// `(trait name, implementing type name)` → binding name → type. A
    /// `T: Trait<Assoc = U>` bound is satisfied only when the concrete argument's entry
    /// here answers `Assoc` with the same type the bound demanded.
    pub(crate) impl_assoc: HashMap<(String, String), HashMap<String, Type>>,
    /// Operator-trait dispatch: `(type name, binary operator)` → the backing methods'
    /// names, one per impl (one per trait argument list), in source order. Present
    /// exactly when the type has an impl providing that operator. The signature is read
    /// from `functions`, which already holds it per generic instance.
    operator_binary_impls: HashMap<(String, ast_types::BinaryOp), Vec<String>>,
    /// Operator-trait dispatch for unary operators (`-a` via `Neg`, `~a` via `BitNot`).
    operator_unary_impls: HashMap<(String, ast_types::UnaryOp), String>,
    /// Operator-trait dispatch for `OP=`, keyed by the operator it updates with: the
    /// `*Assign` traits, kept apart because `Add` and `AddAssign` key the same `+`.
    operator_assign_impls: HashMap<(String, ast_types::BinaryOp), Vec<String>>,
    /// Trait bounds of the type parameters in scope while a generic definition is checked.
    /// Parameter name → its declared bounds. Lets a generic body dispatch
    /// a trait method on a bounded type parameter. Empty outside a generic definition.
    pub(crate) generic_bounds: HashMap<String, Vec<BoundInfo>>,
    /// The bounds of each opaque type a call through a bound produced from a trait
    /// method returning `impl Trait`: a placeholder meeting only the named traits.
    pub(crate) opaque_bounds: HashMap<String, Vec<BoundInfo>>,
    /// Generic-struct instance name → the template it came from and its type arguments,
    /// recorded when the instance is materialized into `struct_defs` / `impl_methods`, so
    /// each is built exactly once and a substitution can rebuild it with new arguments.
    struct_instances: HashMap<String, (String, Vec<Type>)>,
    /// Type-parameter names in scope while checking a generic function's signature and
    /// body. A `Named` annotation matching one resolves to [`Type::Generic`] instead of
    /// erroring as an unknown type. Empty outside a generic function.
    pub(crate) generic_scope: HashSet<String>,
    /// Const (value) generic parameters in scope while checking a generic definition's
    /// signature and body, mapping each name to its declared integer type. A value
    /// reference to one resolves to that type; an array length naming one becomes an
    /// [`crate::types::ArrayLen::Param`]. Empty outside a generic definition.
    pub(crate) const_scope: HashMap<String, Type>,
    /// The `const NAME: T` parameters among [`Self::const_scope`]: values that size
    /// nothing, so an array length or a tensor extent naming one is an error. The rest
    /// of that scope are extent parameters, declared by bare name.
    pub(crate) value_consts: HashSet<String>,
    /// Explicit lifetime parameter names in scope while checking a definition's signature
    /// and body, e.g. `'a` from `func f<'a>(...)` (stored without the leading `'`).
    /// A reference annotation `&'a T` is well-formed only if `a` is present here. Empty
    /// outside a definition that declares lifetimes.
    pub(crate) lifetime_scope: HashSet<String>,
    /// How many lifetimes each struct and enum declares.
    pub(crate) declared_lifetimes: HashMap<String, usize>,
    /// The methods, by `functions` key, whose result borrows the receiver: an elided
    /// lifetime in a `self` method's return type, or one the method declares itself.
    pub(crate) self_borrowing_methods: HashSet<String>,
    /// The spans of the calls whose result borrows a temporary, which dies with its
    /// statement: `make().view()`.
    pub(crate) temporary_views: HashSet<shared_types::Span>,
    /// The span of a `for` head's `.rev()` call while the head is checked, taken (set to
    /// `None`) when its receiver is an array or `Vec` held by value: the head form that
    /// walks it from the end.
    pub(crate) rev_head: Option<shared_types::Span>,
    /// Compile-time constant names and their declared types (module and function scope).
    pub(crate) constants: HashMap<String, Type>,
    /// The same constants' value expressions, for the one place a constant is folded
    /// into a type rather than read as a value: a `.reshape` extent.
    pub(crate) constant_values: HashMap<String, ast_types::Expr>,
    /// Function-body constants still in scope, each with the symbol-table depth it was
    /// declared at, innermost last. Closing a scope removes the ones declared inside it.
    pub(crate) local_constants: Vec<(String, usize)>,
    /// Collected type errors
    errors: Vec<TypeError>,
    /// Collected non-fatal lint warnings
    warnings: Vec<Warning>,
    /// Current function's return type (for validating return statements)
    current_function_return_type: Option<Type>,
    /// Whether that return type is the one a function or method signature writes, which
    /// lowering also reads; a closure's is not.
    pub(crate) return_type_written: bool,
    /// The spans of the expressions whose expected type is a type the program wrote and
    /// lowering also sees: a `val` annotation, a function's return type, an annotated
    /// binding assigned to. A tensor constructor there may be typed by a bound `?B`.
    pub(crate) written_type_sites: HashSet<shared_types::Span>,
    /// Whether the body being checked is a `@kernel` function's, the only place
    /// `thread_id` and `block_id` exist.
    in_kernel: bool,
    /// The `KernelOut` parameters of the kernel being checked, in order and with the
    /// tensor each writes, bound in the scope `kernel_out_scope` indexes; a same-named
    /// binding anywhere else shadows one. The first is the grid tensor.
    kernel_outs: Vec<(String, Type)>,
    kernel_out_scope: usize,
    /// The identifier an index is about to check as its object: the one read of a
    /// `KernelOut` handle a kernel body may make.
    indexed_kernel_out: Option<shared_types::Span>,
    /// The `KernelOut` handles a kernel body passes on to another kernel, by span. Only there
    /// may a handle be named without an index.
    passed_kernel_outs: Vec<shared_types::Span>,
    /// How many `unsafe` blocks enclose the code being checked; indexing a `KernelOut`
    /// needs at least one.
    unsafe_depth: u32,
    /// For each `@kernel` function, its parameter types as written. A bare `Tensor` is an
    /// input, which a call borrows rather than moves.
    kernel_params: HashMap<String, Vec<ast_types::Type>>,
    /// The `@track_caller` functions, which are called by name only.
    track_caller_fns: HashSet<String>,
    /// Names of bindings in the current function whose storage outlives the call:
    /// reference-typed parameters and the `self` receiver of an instance method.
    /// A returned reference is only safe when it ultimately borrows one of these:
    /// borrowing any other (function-local) place dangles.
    current_fn_outliving: HashSet<String>,
    /// What each callee's explicit lifetimes say a call keeps, by `functions` key. A
    /// callee with no entry is judged conservatively (`lifetime_flow`).
    pub(crate) lifetime_flows: HashMap<String, lifetime_flow::LifetimeFlow>,
    /// The summary the body being checked is held to, when its signature has one.
    current_flow: Option<lifetime_flow::LifetimeFlow>,
    /// The parameters of the body being checked that carry their caller's borrows, and the
    /// index of the scope that binds them.
    current_params: HashSet<String>,
    current_param_scope: usize,
    /// Whether a `return` answers to [`Self::current_flow`]: false inside a closure body,
    /// whose result is its own, while a store it makes through a parameter still answers.
    flow_governs_returns: bool,
    /// For each call being checked, innermost last, its span and what its callee's
    /// lifetimes say it keeps of its arguments (`None` for a callee with no summary).
    call_flows: Vec<(shared_types::Span, Option<lifetime_flow::LifetimeFlow>)>,
    /// The `grad` call being checked.
    grad_call: Option<grad_calls::GradCall>,
    /// Whether the method body being checked took `self` by value. A consuming
    /// receiver owns its value, so its fields may be moved out; every other receiver
    /// is a borrow whose fields belong to the caller.
    self_is_owned: bool,
    /// The bare `self` arguments read as reborrows, by span, with whether each is
    /// exclusive: the walk that finds what a call's result holds reads the written call.
    self_reborrows: HashMap<shared_types::Span, bool>,
    /// The calls, by span, whose last check gave a result no borrow fits in. The walk that
    /// finds what a value holds stops at one, as the transient borrows its arguments took
    /// end with it: `make(id(&t))` holds nothing of `t`, as `val n = id(&t); make(n)` does not.
    borrow_free_calls: HashSet<shared_types::Span>,
    /// Currently active loops, innermost last. Stack depth doubles as the
    /// loop-nesting count used to reject `break` / `continue` outside any loop;
    /// each entry carries its label and value-break typing state.
    loop_stack: Vec<LoopContext>,
    /// Currently open `pool` blocks, innermost last. Empty outside a pool, which
    /// is what every escape check tests first.
    pool_stack: Vec<PoolContext>,
    /// How many of `pool_stack`'s entries were opened outside the function or closure body
    /// being checked. A `return`, `break` or `?` leaves only that body, so the jump rule
    /// reads the pools above this floor; the store and call rules read them all.
    jump_pool_floor: usize,
    /// Set while the operand of a `&` / `&mut` is being typed. Naming a place in
    /// order to borrow it is not an access to it, so the borrowee-access rule is
    /// suppressed there and the borrow-site exclusivity rules apply instead.
    in_borrow_operand: bool,
    /// The element type of every `Vec` or slice index expression checked so far, keyed by
    /// its span, and whether the element sits behind a borrow (a slice) rather than in a
    /// `Vec` slot. A slot is never left empty, so a consuming position naming one, or a
    /// part of one, is refused by the move check, which sees only the expression.
    slot_reads: HashMap<shared_types::Span, (Type, bool)>,
    /// Set while an inner link of a place chain (`t.a` inside `t.a.b`) is being typed.
    /// A partially moved binding is still readable through its intact sub-places, so
    /// the whole-binding rule is checked once, at the outermost link, against that
    /// link's own path.
    in_sub_place: bool,
    /// Every closure literal that borrows a capture, keyed by its span, with the bindings
    /// it borrows and whether each borrow is exclusive. The binding that ends up holding
    /// the literal takes the borrows over (`hold_carried_borrows`).
    borrowing_closures: HashMap<shared_types::Span, Vec<(String, bool)>>,
    /// Every checked value `loop` that carries a borrow out, keyed by its span, with the
    /// places its `break`s borrow. The binding that ends up holding the loop's value
    /// takes the borrows over (`hold_carried_borrows`).
    loop_break_borrows: HashMap<shared_types::Span, Vec<(String, bool)>>,
    /// Every closure literal over a `mut` function parameter or a closure holding one,
    /// which may only be checked in `function_value_slot`.
    scope_bound_closures: std::collections::HashSet<shared_types::Span>,
    /// The bindings some closure body stores a function-valued parameter in, each with the
    /// index of the scope defining it: a call through a closure holding one by `&mut` may
    /// leave a function-valued argument there.
    // ponytail: a later binding of the same name at the same depth is taken for one too,
    // which can only refuse more; clear entries on scope exit if that ever bites.
    function_sinks: HashSet<(String, usize)>,
    /// Closure literals, by span, whose body stores a function-valued parameter in a
    /// capture they take by value, so a call stores it in the closure itself.
    self_sinking_closures: HashSet<shared_types::Span>,
    /// Whether the closure body being checked takes its return type from its last
    /// expression, which leaves a `return` in it nothing to be checked against.
    inferring_closure_return: bool,
    /// The one position a scope-bound function value may be checked in next: the whole
    /// initializer of a binding, a whole argument to a function-typed parameter, or a
    /// callee. Anywhere else it would outlive the call that lent it.
    function_value_slot: Option<shared_types::Span>,
    /// The one position a borrow of a temporary may be checked in next: a whole argument
    /// of a call, where the temporary outlives the borrow.
    temporary_borrow_slot: Option<shared_types::Span>,
    /// Every borrow of a temporary passed to a call that is still being checked, for the
    /// call to refuse if it may keep one past the statement.
    call_temporary_borrows: Vec<shared_types::Span>,
    /// Every binding a `&mut self` method call takes as its receiver, in order: how a
    /// closure body's mutation of a capture through a method is seen.
    mut_receivers: Vec<String>,
}

/// The construction form of an enum variant, determining how it is built:
/// `Color::Red`, `Move(1, 2)`, or `Circle { radius: 5.0 }`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum VariantForm {
    Unit,
    Tuple,
    Struct,
}

/// A generic free-function template's resolved signature. Parameter and
/// return types carry [`Type::Generic`] placeholders for the type parameters named
/// in `param_names` (declaration order, which is also the monomorphization and
/// turbofish order). A name present in `const_types` is a const (value) parameter of
/// that integer type; the rest are type parameters. `where_predicates` are value
/// predicates checked at each call against the concrete const values.
#[derive(Clone)]
pub(crate) struct GenericFnSig {
    pub(crate) param_names: Vec<String>,
    pub(crate) const_types: HashMap<String, Type>,
    pub(crate) params: Vec<Type>,
    pub(crate) ret: Type,
    pub(crate) where_predicates: Vec<ast_types::Expr>,
    /// Trait bounds per type parameter, e.g. `T: Drawable`. Checked at each call
    /// site against the inferred concrete type argument.
    pub(crate) bounds: HashMap<String, Vec<BoundInfo>>,
    /// What the call already knows before it infers anything: a generic trait method's
    /// `Self` and associated-type placeholders, keyed as
    /// [`TypeChecker::open_trait_signature`] names them. Not in `param_names`, so no
    /// turbofish reaches them.
    pub(crate) fixed: HashMap<String, Type>,
}

/// One resolved trait bound on a type parameter.
///
/// `assoc` holds the `Trait<Assoc = T>` constraints, resolved in the scope the bound was
/// written in and kept in written order so several unsatisfied ones report in a stable
/// order. Empty for a bare `Trait` bound, which is why a method naming `Self::Assoc`
/// cannot be typed through one: the bound says nothing about what it is.
#[derive(Clone)]
pub(crate) struct BoundInfo {
    pub(crate) trait_name: String,
    pub(crate) assoc: Vec<(String, Type)>,
}

/// The parameters a generic method declares itself, on top of its impl's. Its signature
/// stays in `functions` under the method's key, carrying [`Type::Generic`] placeholders
/// for these names, so the body checks against it like any method's; a call reads this
/// to infer them as [`GenericFnSig`] does a generic function's.
#[derive(Clone)]
pub(crate) struct MethodGenerics {
    pub(crate) param_names: Vec<String>,
    pub(crate) const_types: HashMap<String, Type>,
    pub(crate) where_predicates: Vec<ast_types::Expr>,
    pub(crate) bounds: HashMap<String, Vec<BoundInfo>>,
}

impl MethodGenerics {
    /// The generic signature one call infers against: the method's own parameters over
    /// its visible (non-`self`) parameter types and return type.
    pub(crate) fn signature(&self, params: Vec<Type>, ret: Type) -> GenericFnSig {
        GenericFnSig {
            param_names: self.param_names.clone(),
            const_types: self.const_types.clone(),
            params,
            ret,
            where_predicates: self.where_predicates.clone(),
            bounds: self.bounds.clone(),
            fixed: HashMap::new(),
        }
    }
}

/// The generic scope a generic method's own parameters were added over, restored when
/// its signature or body is done.
pub(crate) struct GenericScope {
    pub(crate) types: HashSet<String>,
    pub(crate) consts: HashMap<String, Type>,
    pub(crate) value_consts: HashSet<String>,
    pub(crate) lifetimes: HashSet<String>,
    pub(crate) bounds: HashMap<String, Vec<BoundInfo>>,
}

/// A user-declared trait's resolved method signatures, keyed by method name.
#[derive(Clone)]
pub(crate) struct TraitInfo {
    pub(crate) methods: HashMap<String, TraitMethodSig>,
    /// Associated type names the trait declares (`type Item`). Every impl must bind
    /// each one. A trait declaring any is not object-safe HERE because the binding form on
    /// a trait object (`&dyn Iterator<Item = u32>`) is unimplemented, not because such a
    /// trait is undispatchable: binding it is what fixes the vtable's layout.
    pub(crate) assoc_types: Vec<String>,
    /// The direct supertraits. A binding is held open as [`open_trait_signature`] holds a
    /// signature, `Self` and `Self::Item` standing for what each use fills in.
    ///
    /// [`open_trait_signature`]: TypeChecker::open_trait_signature
    pub(crate) supertraits: Vec<BoundInfo>,
}

/// The operator-trait method an operator resolved to on one receiver type.
pub(crate) struct OperatorMethod {
    /// The key of the method in `functions`.
    pub(crate) mangled: String,
    /// The declared type of the right operand; `None` for a unary operator.
    pub(crate) rhs: Option<Type>,
    /// The operator's result type.
    pub(crate) result: Type,
}

/// One resolved trait-method signature. `params` excludes the implicit `self`.
/// `required` is true when the trait gave no default body: an implementor must provide
/// one. Types are resolved in the trait's (non-generic) scope, where a position naming
/// `Self` or an associated type has no answer yet and therefore resolves to
/// [`Type::Unknown`]; `decl` keeps the signature as written so conformance can re-resolve
/// it against each impl, which is the only place `Self` and `Self::Item` are real types.
#[derive(Clone)]
pub(crate) struct TraitMethodSig {
    pub(crate) self_param: Option<ast_types::SelfParam>,
    pub(crate) params: Vec<Type>,
    pub(crate) ret: Type,
    pub(crate) required: bool,
    /// The declaration, with an `impl Trait` return taken out into `opaque`.
    pub(crate) decl: ast_types::TraitMethod,
    /// The bound of an `impl Trait` return: each impl's body fixes its own hidden type,
    /// so the trait's signature names none.
    pub(crate) opaque: Option<ast_types::TraitBound>,
    /// Whether any position of `decl` names `Self` or an associated type, so the
    /// registered `params` / `ret` are placeholders and every use re-resolves `decl`.
    pub(crate) resolved_per_use: bool,
}

/// A resolved enum variant: its name, construction form, and ordered payload
/// fields. Each field carries an optional name (`Some` for struct variants, `None`
/// for tuple variants) and its resolved type.
#[derive(Clone)]
pub(crate) struct EnumVariantInfo {
    pub(crate) name: String,
    pub(crate) form: VariantForm,
    pub(crate) fields: Vec<(Option<String>, Type)>,
}

/// Per-active-loop tracking for `break`/`continue` resolution and value-break
/// typing.
struct LoopContext {
    /// Loop label (`outer:`), or `None` for an unlabeled loop.
    label: Option<String>,
    /// Whether this loop can yield a value via `break v`. Only `loop` can; a
    /// `while`/`for` always yields unit, so a value-carrying `break` targeting one
    /// is an error.
    is_value_loop: bool,
    /// The agreed type of value-carrying `break`s seen so far, or `None` until the
    /// first one. All value-breaks targeting the same loop must agree on type.
    break_value_ty: Option<Type>,
    /// The type the loop expression itself is checked against, or `None` outside
    /// a value position. A `break v` adopts it as the expected type of `v`, so a
    /// literal in a value loop coerces exactly as it does in an `if` arm, a
    /// `match` arm, or a block tail.
    expected_ty: Option<Type>,
    /// Whether any `break` at all targeted this loop. A `loop` with none has no
    /// exit edge, so it never produces a value: it diverges, and adopts its
    /// context's expected type exactly as the panic-family builtins do.
    has_break: bool,
    /// The move state at every `break` that leaves this loop: each is a path out of it,
    /// so what it had moved is moved past the loop.
    break_moves: Vec<Vec<MoveState>>,
    /// The move state at every `continue` that starts this loop's next iteration: what
    /// it had moved, that iteration would move again.
    continue_moves: Vec<Vec<MoveState>>,
    /// Index of the scope the loop's body opens. A binding defined at or above it dies
    /// as a `break` leaves.
    scope_floor: usize,
    /// The places the value-carrying `break`s borrow, and whether exclusively: the
    /// borrows the loop's value carries out to whatever holds it.
    break_borrows: Vec<(String, bool)>,
}

/// One open `pool` block. The arena it names is released at the block's closing
/// brace, so both depths recorded here answer the same question: does this place,
/// or this jump, reach past that brace?
struct PoolContext {
    /// How the pool is named in a diagnostic: its label when it carries one.
    pool: String,
    /// Index of the scope the pool's own body opened. A binding whose defining
    /// scope is below it was declared before the pool and outlives the arena.
    scope_floor: usize,
    /// `loop_stack` depth at the opening brace. A `break` / `continue` resolving to
    /// a loop below it jumps out of the block.
    loop_floor: usize,
    /// The `val`s this body declares, by name and defining depth, whose initializer
    /// carries no arena memory when built with the arena off. Lowering builds one that a
    /// store moves out of the block that way, so the store may carry it past the brace.
    routable: HashSet<(String, usize)>,
}

mod closures;
mod collections;
mod const_eval;
pub(crate) mod container_iterators;
mod declarations;
mod derivable;
mod dynamic_names;
mod exhaustiveness;
mod expressions;
mod gpu;
mod grad;
mod grad_calls;
mod grad_types;
mod iteration;
mod iterator_adapters;
mod kernel;
pub(crate) mod lifetime_flow;
mod literals;
mod loop_adapters;
mod matches;
mod moves;
mod named_methods;
mod numeric_bounds;
pub(crate) mod operator_traits;
mod os_intrinsics;
mod pools;
mod range_values;
mod resolution;
mod statements;
mod tensor_apply;
mod tensor_broadcast;
mod tensor_einsum;
mod tensor_gather;
mod tensor_index;
mod tensor_join;
mod tensor_masks;
mod tensor_reduce;
mod tensor_shape;
mod tensor_sort;
mod tensors;
mod test_functions;
mod track_caller;
mod val_else;

#[cfg(test)]
mod tests;

impl TypeChecker {
    pub(crate) fn new() -> Self {
        Self {
            symbols: SymbolTable::new(),
            functions: HashMap::new(),
            struct_defs: HashMap::new(),
            struct_modules: HashMap::new(),
            private_fields: HashMap::new(),
            current_module: 0,
            module_parents: Vec::new(),
            library_modules: HashSet::new(),
            enum_defs: HashMap::new(),
            generic_enums: HashMap::new(),
            enum_instances: HashMap::new(),
            newtype_defs: HashMap::new(),
            copy_structs: HashSet::new(),
            generic_copy_bounds: HashMap::new(),
            clone_structs: HashSet::new(),
            debug_structs: HashSet::new(),
            partial_eq_structs: HashSet::new(),
            hashable_structs: HashSet::new(),
            drop_types: HashSet::new(),
            temporary_drop_parts: HashMap::new(),
            impl_methods: HashMap::new(),
            method_labels: Default::default(),
            mut_self_methods: HashSet::new(),
            consuming_self_methods: HashSet::new(),
            generic_funcs: HashMap::new(),
            generic_methods: HashMap::new(),
            grad_results: HashMap::new(),
            written_grad_results: grad_types::GradResults::default(),
            generic_structs: HashMap::new(),
            generic_impls: HashMap::new(),
            registering_instances: Vec::new(),
            deferred_impls: HashMap::new(),
            impl_bounds: HashMap::new(),
            traits: HashMap::new(),
            trait_names: HashSet::new(),
            deferred_object_safety: Vec::new(),
            traits_registered: false,
            deferred_instance_derives: Some(Vec::new()),
            self_assoc: HashMap::new(),
            self_type: None,
            trait_impls: HashSet::new(),
            impl_assoc: HashMap::new(),
            operator_binary_impls: HashMap::new(),
            operator_unary_impls: HashMap::new(),
            operator_assign_impls: HashMap::new(),
            generic_bounds: HashMap::new(),
            opaque_bounds: HashMap::new(),
            struct_instances: HashMap::new(),
            generic_scope: HashSet::new(),
            const_scope: HashMap::new(),
            value_consts: HashSet::new(),
            lifetime_scope: HashSet::new(),
            declared_lifetimes: HashMap::new(),
            self_borrowing_methods: HashSet::new(),
            temporary_views: HashSet::new(),
            rev_head: None,
            constants: HashMap::new(),
            constant_values: HashMap::new(),
            local_constants: Vec::new(),
            errors: Vec::new(),
            warnings: Vec::new(),
            current_function_return_type: None,
            return_type_written: false,
            written_type_sites: HashSet::new(),
            in_kernel: false,
            kernel_outs: Vec::new(),
            kernel_out_scope: 0,
            indexed_kernel_out: None,
            passed_kernel_outs: Vec::new(),
            unsafe_depth: 0,
            kernel_params: HashMap::new(),
            track_caller_fns: HashSet::new(),
            current_fn_outliving: HashSet::new(),
            lifetime_flows: HashMap::new(),
            current_flow: None,
            current_params: HashSet::new(),
            current_param_scope: 0,
            flow_governs_returns: false,
            call_flows: Vec::new(),
            grad_call: None,
            self_is_owned: false,
            self_reborrows: HashMap::new(),
            borrow_free_calls: HashSet::new(),
            loop_stack: Vec::new(),
            pool_stack: Vec::new(),
            jump_pool_floor: 0,
            in_borrow_operand: false,
            slot_reads: HashMap::new(),
            in_sub_place: false,
            borrowing_closures: HashMap::new(),
            loop_break_borrows: HashMap::new(),
            scope_bound_closures: std::collections::HashSet::new(),
            function_sinks: HashSet::new(),
            self_sinking_closures: HashSet::new(),
            inferring_closure_return: false,
            function_value_slot: None,
            temporary_borrow_slot: None,
            call_temporary_borrows: Vec::new(),
            mut_receivers: Vec::new(),
        }
    }

    pub(crate) fn set_module_parents(&mut self, parents: &[Option<ModuleId>]) {
        self.module_parents = parents.to_vec();
    }

    /// Whether the body being checked sees `struct_name`'s private fields: it is written
    /// in the struct's module or in a block that module encloses.
    fn sees_privates_of(&self, struct_name: &str) -> bool {
        let Some(owner) = self.struct_modules.get(struct_name).copied() else {
            return false;
        };
        let mut module = Some(self.current_module);
        while let Some(id) = module {
            if id == owner {
                return true;
            }
            module = self.module_parents.get(id as usize).copied().flatten();
        }
        false
    }

    /// Reject reading, writing, or initializing a field the declaring module keeps to
    /// itself.
    ///
    /// Returns `true` when the access is rejected, so a caller that would otherwise
    /// report a second, more confusing error can stop.
    pub(crate) fn reject_private_field(
        &mut self,
        struct_name: &str,
        field_name: &str,
        span: shared_types::Span,
    ) -> bool {
        if self.sees_privates_of(struct_name) {
            return false;
        }
        let private = self
            .private_fields
            .get(struct_name)
            .is_some_and(|fields| fields.contains(field_name));
        if !private {
            return false;
        }
        self.record_error(TypeError::PrivateField {
            struct_name: struct_name.to_string(),
            field_name: field_name.to_string(),
            span,
        });
        true
    }

    /// Reject a `..base` update that would copy a private field out of another module.
    ///
    /// The listed fields are checked one by one elsewhere; `..base` supplies everything
    /// *not* listed, so it is the unlisted private fields that this catches.
    pub(crate) fn reject_private_update(
        &mut self,
        struct_name: &str,
        listed: &HashMap<String, shared_types::Span>,
        span: shared_types::Span,
    ) {
        if self.sees_privates_of(struct_name) {
            return;
        }
        let mut hidden: Vec<String> = match self.private_fields.get(struct_name) {
            Some(fields) => fields
                .iter()
                .filter(|f| !listed.contains_key(*f))
                .cloned()
                .collect(),
            None => return,
        };
        // The set has no order of its own and one name has to be named, so pick the
        // same one every run.
        hidden.sort_unstable();
        let Some(field_name) = hidden.first() else {
            return;
        };
        self.record_error(TypeError::PrivateField {
            struct_name: struct_name.to_string(),
            field_name: field_name.clone(),
            span,
        });
    }

    /// Record an error and continue type checking
    pub(crate) fn record_error(&mut self, error: TypeError) {
        self.errors.push(error);
    }

    /// Record a type mismatch, telling the tensor-transposition story where that is what
    /// happened.
    ///
    /// Two shapes that differ only in which axis carries which name print almost
    /// identically and may hold identical extents, so the disagreeing axis is named
    /// instead of leaving the reader to diff two types.
    pub(crate) fn record_type_mismatch(
        &mut self,
        expected: &Type,
        found: Type,
        span: shared_types::Span,
    ) {
        match declarations::mismatched_axis_name(expected, &found) {
            Some((axis, expected, found)) => self.record_error(TypeError::TensorAxisNameMismatch {
                axis,
                expected,
                found,
                span,
            }),
            None => self.record_error(TypeError::Mismatch {
                expected: expected.clone(),
                found,
                span,
            }),
        }
    }

    /// Get all collected errors
    pub(crate) fn into_errors(self) -> Vec<TypeError> {
        self.errors
    }

    /// Each generic struct and enum template's parameter names, by template name.
    pub(crate) fn template_params(&self) -> HashMap<String, Vec<String>> {
        let structs = self.generic_structs.iter().map(|(n, d)| (n, &d.generics));
        let enums = self.generic_enums.iter().map(|(n, d)| (n, &d.generics));
        structs
            .chain(enums)
            .map(|(name, generics)| {
                let params = generics.iter().map(|g| g.name.name.clone()).collect();
                (name.clone(), params)
            })
            .collect()
    }

    /// Get all collected lint warnings.
    pub(crate) fn into_warnings(self) -> Vec<Warning> {
        self.warnings
    }

    /// Check if there are any errors
    pub(crate) fn has_errors(&self) -> bool {
        !self.errors.is_empty()
    }

    /// Whether a value of `ty` is `Copy`: duplicated on assignment rather than moved.
    ///
    /// Primitive scalars are always Copy; `string` never is; a struct is Copy only when it
    /// derives `Copy`. Other type forms (functions, void, unknown) are not Copy receivers
    /// in any move-tracked position, so the distinction is immaterial for them.
    pub(crate) fn is_type_copy(&self, ty: &Type) -> bool {
        self.copy_within(ty, &mut Vec::new())
    }

    /// [`Self::is_type_copy`], carrying the enums whose payloads are being asked about. A
    /// recursive enum is refused as unsized, but it is still registered, so the question
    /// can meet it again before that diagnostic ends compilation.
    fn copy_within(&self, ty: &Type, visiting: &mut Vec<String>) -> bool {
        match ty {
            Type::String | Type::Void | Type::Function { .. } | Type::Unknown => false,
            // An abstract type parameter answers for every instantiation at once, and a
            // generic body is checked exactly once, so without a `Copy` bound the only
            // sound answer is the conservative one. A caller whose position IS
            // re-validated per instance (a `@derive(Copy)` field scan) defers explicitly
            // at its own site instead, as `is_debug_renderable` does.
            Type::Generic(name) => self.has_copy_bound(name),
            Type::Struct(name) => self.struct_copies(name, visiting),
            // A newtype forwards `Copy` from its inner type. Cycles are
            // rejected at registration, so this recursion terminates.
            Type::Newtype(name) => self
                .newtype_defs
                .get(name)
                .map(|inner| self.copy_within(inner, visiting))
                .unwrap_or(false),
            // A shared borrow `&T` is `Copy`: copying it never moves the borrowed value.
            // A `&mut T` moves, since a copy would be a second exclusive borrow of one
            // value. A reference parameter reborrows it instead (`pass_argument`).
            Type::Reference { mutable, .. } => !mutable,
            // An array is `Copy` exactly when its element type is `Copy`: an array of
            // `string` owns each element and moves as a whole.
            Type::Array { element, .. } => self.copy_within(element, visiting),
            // A tuple is `Copy` exactly when every element is `Copy`.
            Type::Tuple(elements) => elements.iter().all(|e| self.copy_within(e, visiting)),
            // A collection owns a heap buffer, so duplicating its header would
            // alias, and later double-free, that buffer.
            Type::Collection { .. } => false,
            // A tensor owns its buffer for the same reason a collection does.
            Type::Tensor { .. } => false,
            // An enum is structural like a tuple: it holds an owner exactly when one of
            // its payloads does, and then it moves rather than copies.
            Type::Enum(name) if self.drop_types.contains(name) => false,
            Type::Enum(name) => {
                if visiting.contains(name) {
                    return true;
                }
                visiting.push(name.clone());
                let copy = self
                    .enum_payload_types(name)
                    .iter()
                    .all(|payload| self.copy_within(payload, visiting));
                visiting.pop();
                copy
            }
            _ => true,
        }
    }

    /// Every payload type an enum's variants carry, in declaration order. Empty for a
    /// payload-free enum and for a name `enum_defs` does not know.
    pub(crate) fn enum_payload_types(&self, name: &str) -> Vec<Type> {
        self.enum_defs
            .get(name)
            .map(|variants| {
                variants
                    .iter()
                    .flat_map(|variant| variant.fields.iter().map(|(_, ty)| ty.clone()))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Whether values of `ty` participate in move-by-default ownership.
    ///
    /// `string` is always tracked. A struct is tracked unless it derives `Copy`, mirroring
    /// the spec rule that user types are move-by-default and opt into copying via `@derive`.
    pub(crate) fn is_type_move_tracked(&self, ty: &Type) -> bool {
        self.tracked_within(ty, &mut Vec::new())
    }

    /// Whether struct `name` copies. A generic struct's template and each of its
    /// instances copy when the template has a `Copy` impl, derived or written, whose
    /// bounds the arguments meet, and every field copies too: `@derive(Copy)` writes
    /// `impl<T: Copy> Copy`, so `Cell<string>` moves. It is decided here, per question,
    /// because one instance name (`Cell<U>`) recurs in generic bodies whose bounds on `U`
    /// differ.
    fn struct_copies(&self, name: &str, visiting: &mut Vec<String>) -> bool {
        let (base, args) = match self.struct_instances.get(name) {
            Some((base, args)) => (base.as_str(), Some(args)),
            None => (name, None),
        };
        let Some(template) = self.generic_structs.get(base) else {
            return self.copy_structs.contains(name);
        };
        if visiting.iter().any(|v| v == name) {
            return true;
        }
        let bounds_met = if self.copy_structs.contains(base) {
            true
        } else if let Some(bounds) = self.generic_copy_bounds.get(base) {
            let own: Vec<Type>;
            let args = match args {
                Some(args) => args,
                None => {
                    own = template
                        .generics
                        .iter()
                        .map(|g| Type::Generic(g.name.name.clone()))
                        .collect();
                    &own
                }
            };
            bounds
                .iter()
                .zip(args)
                .all(|(bounded, arg)| !bounded || self.copy_within(arg, visiting))
        } else {
            false
        };
        if !bounds_met {
            return false;
        }
        visiting.push(name.to_string());
        let fields_copy = self
            .struct_defs
            .get(name)
            .is_some_and(|fields| fields.iter().all(|(_, ty)| self.copy_within(ty, visiting)));
        visiting.pop();
        fields_copy
    }

    /// Whether `name` has a `Copy` impl, derived or hand-written, whatever its instances
    /// then decide.
    pub(crate) fn declares_copy(&self, name: &str) -> bool {
        self.copy_structs.contains(name) || self.generic_copy_bounds.contains_key(name)
    }

    /// [`Self::is_type_move_tracked`], carrying the enums in progress for the reason
    /// [`Self::copy_within`] gives.
    fn tracked_within(&self, ty: &Type, visiting: &mut Vec<String>) -> bool {
        match ty {
            Type::String => true,
            // An abstract type parameter stands for whatever a call site substitutes, so
            // the only answer sound for EVERY instantiation is the conservative one:
            // track it. A body that survives this check is valid when `T` is `string` and
            // merely over-restricted when `T` is `i32`, whereas the reverse would let a
            // template move a buffer twice once it was instantiated with an owner. A
            // `Copy` bound is the exception: every instance it admits copies.
            Type::Generic(name) => !self.has_copy_bound(name),
            Type::Struct(name) => !self.struct_copies(name, visiting),
            Type::Collection { .. } => true,
            Type::Tensor { .. } => true,
            // See [`Self::copy_within`]: a `&mut` moves.
            Type::Reference { mutable: true, .. } => true,
            // Calling a `once` value may consume what it captured, so a second call must
            // be refused, and so must a copy that could make it. Copies of a `mut` value
            // would share an environment its calls write, so one copy's running call could
            // write it again through another. Only an `Fn` value copies.
            Type::Function { mode, .. } => *mode != FunctionMode::Shared,
            // An aggregate is tracked exactly when it holds something tracked: the
            // owner of a `[string; 3]` is the array binding, and duplicating it would
            // duplicate every buffer inside it.
            Type::Array { element, .. } => self.tracked_within(element, visiting),
            Type::Tuple(elements) => elements.iter().any(|e| self.tracked_within(e, visiting)),
            // A destructor runs once per value, so an enum with one moves even when every
            // payload copies.
            Type::Enum(name) if self.drop_types.contains(name) => true,
            Type::Enum(name) => {
                if visiting.contains(name) {
                    return false;
                }
                visiting.push(name.clone());
                let tracked = self
                    .enum_payload_types(name)
                    .iter()
                    .any(|payload| self.tracked_within(payload, visiting));
                visiting.pop();
                tracked
            }
            // A newtype is its inner value wearing another name.
            Type::Newtype(name) => self
                .newtype_defs
                .get(name)
                .cloned()
                .map(|inner| self.tracked_within(&inner, visiting))
                .unwrap_or(false),
            _ => false,
        }
    }

    /// Whether a struct named `name` derives `PartialEq`.
    pub(crate) fn struct_is_partial_eq(&self, name: &str) -> bool {
        self.partial_eq_structs.contains(name)
    }

    /// Whether a `{x:?}` hole can render `ty`, and so whether a `@derive(Debug)` struct
    /// may hold it as a field.
    ///
    /// The scalars and `string` render directly; a struct renders here only when it
    /// derives `Debug` itself, because the rendering is generated field by field. A field
    /// whose `Debug` is written by hand is admitted by the field rule, which calls it. A
    /// borrow is NOT peeled: a field holding one is a stored address, and the rendering
    /// reads fields out of the aggregate directly.
    pub(crate) fn is_debug_renderable(&self, ty: &Type) -> bool {
        match ty {
            Type::Struct(name) => self.debug_structs.contains(name),
            // A generic template's field stands for whatever the instantiation
            // substitutes, so the template answers yes and each instance is validated
            // against its concrete field types instead.
            Type::Generic(_) | Type::Unknown => true,
            // A newtype renders as its inner value. Cycles are rejected at
            // registration, so this recursion terminates.
            Type::Newtype(name) => self
                .lookup_newtype_inner(name)
                .cloned()
                .map(|inner| self.is_debug_renderable(&inner))
                .unwrap_or(false),
            Type::Bool | Type::Char | Type::String => true,
            other => other.is_numeric() || other.is_half_float(),
        }
    }

    /// Whether a derived `.clone()` copies a field of type `ty` faithfully by its bytes,
    /// which covers a `Copy` value, a `string`, a tensor, a value with a `Clone` of its own
    /// and any part-by-part holder of those. A `Vec` and a `StringBuilder` have no `.clone()`.
    pub(crate) fn is_derived_cloneable(&self, ty: &Type) -> bool {
        match ty {
            Type::Struct(name) if self.clone_structs.contains(name) => true,
            // A template defers to its instances, which are validated where they are made.
            Type::Generic(_) | Type::Unknown => true,
            // The derive calls these fields' own `.clone()`.
            Type::String | Type::Tensor { .. } => true,
            // The derive clones each part.
            Type::Newtype(name) => self
                .lookup_newtype_inner(name)
                .cloned()
                .is_some_and(|inner| self.is_derived_cloneable(&inner)),
            Type::Array { element, .. } => self.is_derived_cloneable(element),
            Type::Tuple(elements) => elements.iter().all(|e| self.is_derived_cloneable(e)),
            other => {
                self.is_type_copy(other) || self.implements_by_hand(other, derivable::CLONE_TRAIT)
            }
        }
    }

    /// Whether a derived `==` can compare `ty`, and so whether a `@derive(PartialEq)`
    /// struct may hold it as a field.
    ///
    /// A hand-written `impl PartialEq` does NOT qualify here: this is the comparison
    /// emitted inline over the fields. The field rule admits one separately, and the
    /// derived comparison calls its `eq`.
    pub(crate) fn is_derived_comparable(&self, ty: &Type) -> bool {
        match ty {
            Type::Struct(name) => self.partial_eq_structs.contains(name),
            // See [`Self::is_debug_renderable`]: a template defers to its instances.
            Type::Generic(_) | Type::Unknown => true,
            Type::Newtype(name) => self
                .lookup_newtype_inner(name)
                .cloned()
                .map(|inner| self.is_derived_comparable(&inner))
                .unwrap_or(false),
            Type::Bool | Type::Char | Type::String => true,
            other => other.is_numeric() || other.is_half_float() || other.is_fp8(),
        }
    }

    /// Look up a newtype's resolved inner type by name.
    pub(crate) fn lookup_newtype_inner(&self, name: &str) -> Option<&Type> {
        self.newtype_defs.get(name)
    }

    /// The type of position `index` of a tuple, or of a newtype, whose `.0` is its inner
    /// value: the one sub-place a newtype has.
    pub(crate) fn tuple_element_type(&self, ty: &Type, index: usize) -> Option<Type> {
        match ty {
            Type::Tuple(elements) => elements.get(index).cloned(),
            Type::Newtype(name) if index == 0 => self.lookup_newtype_inner(name).cloned(),
            _ => None,
        }
    }

    /// Whether `name` is a declared (non-generic) struct.
    pub(crate) fn is_declared_struct(&self, name: &str) -> bool {
        self.struct_defs.contains_key(name)
    }

    /// Whether the declaration being checked belongs to the implicit prelude, which is
    /// the one body allowed to use the compiler's private intrinsics.
    pub(crate) fn in_prelude(&self) -> bool {
        self.current_module == ast_types::PRELUDE_MODULE
    }

    /// Whether `name` is a registered generic enum template: usable as a type only
    /// with type arguments.
    pub(crate) fn is_generic_enum(&self, name: &str) -> bool {
        self.generic_enums.contains_key(name)
    }

    /// The generic parameter names of an enum template, in declaration order (which is
    /// also the type-argument order).
    pub(crate) fn generic_enum_params(&self, name: &str) -> Vec<String> {
        self.generic_enums
            .get(name)
            .map(|def| def.generics.iter().map(|g| g.name.name.clone()).collect())
            .unwrap_or_default()
    }

    /// The generic enum a monomorphized instance was built from, if `name` is an
    /// instance. A non-generic enum has no base.
    pub(crate) fn enum_instance_base(&self, name: &str) -> Option<String> {
        self.instance_parts(name)
            .filter(|(base, _)| self.is_generic_enum(base))
            .map(|(base, _)| base)
    }

    /// The generic struct or enum `name` is an instance of, with its type arguments.
    ///
    /// A template's own name is its instance under its own parameters: inside
    /// `impl<T> Cell<T>` the receiver is the template, so `Cell<T>` written there must be
    /// the same type, and a substitution of `T` rebuilds it like any other instance.
    pub(crate) fn instance_parts(&self, name: &str) -> Option<(String, Vec<Type>)> {
        if let Some(parts) = self
            .enum_instances
            .get(name)
            .or_else(|| self.struct_instances.get(name))
        {
            return Some(parts.clone());
        }
        let generics = match self.generic_enums.get(name) {
            Some(def) => &def.generics,
            None => &self.generic_structs.get(name)?.generics,
        };
        let own = generics
            .iter()
            .map(|g| Type::Generic(g.name.name.clone()))
            .collect();
        Some((name.to_string(), own))
    }

    /// Instantiate the generic struct or enum `base` with `args`, which may name the type
    /// parameters in scope. Arguments that are the template's own parameters give the
    /// template itself (see [`Self::instance_parts`]).
    pub(crate) fn instantiate_generic(
        &mut self,
        base: &str,
        args: &[Type],
        span: shared_types::Span,
    ) -> Type {
        let is_enum = self.is_generic_enum(base);
        if self
            .instance_parts(base)
            .is_some_and(|(_, own)| own == args)
        {
            return if is_enum {
                Type::Enum(base.to_string())
            } else {
                Type::Struct(base.to_string())
            };
        }
        if is_enum {
            self.instantiate_generic_enum(base, args, span)
        } else {
            self.instantiate_generic_struct(base, args, span)
        }
    }

    /// The type arguments of the enclosing function's return type, when it is an
    /// instance of the generic enum `base`.
    ///
    /// This is the fallback context for a construction that sits in a position no
    /// expected type reaches (a tail `if` branch or a bare statement), where the
    /// declared return type is the only thing that can say what `Result::Err(1)` means.
    /// Arguments the payload does determine still win; only the undetermined ones are
    /// taken from here.
    pub(crate) fn enum_return_type_args(&self, base: &str) -> Option<Vec<Type>> {
        let Some(Type::Enum(name)) = &self.current_function_return_type else {
            return None;
        };
        let (instance_base, args) = self.instance_parts(name)?;
        (instance_base == base).then_some(args)
    }

    /// The concrete instance a construction or pattern written with a generic enum's
    /// base name refers to, taken from the surrounding expected type.
    ///
    /// Returns the instance name when `expected` is an instance of `base`; `None`
    /// otherwise, which leaves the caller to infer the arguments from the payload.
    pub(crate) fn enum_instance_from_expected(
        &self,
        base: &str,
        expected: Option<&Type>,
    ) -> Option<String> {
        let Some(Type::Enum(name)) = expected else {
            return None;
        };
        (self.enum_instance_base(name).as_deref() == Some(base)).then(|| name.clone())
    }

    /// Look up a variant of an enum by name, returning its resolved info.
    pub(crate) fn lookup_enum_variant(
        &self,
        enum_name: &str,
        variant: &str,
    ) -> Option<&EnumVariantInfo> {
        self.enum_defs
            .get(enum_name)?
            .iter()
            .find(|v| v.name == variant)
    }

    /// Check a complete program
    pub(crate) fn check_program(&mut self, items: &[Item]) -> Result<(), ()> {
        let (items, written) = grad_types::with_gradient_structs(items);
        let items = &*items;
        self.written_grad_results = written;
        // Pass 0z: reject declared names containing the reserved `__` separator before
        // anything mangles with it, so a collision surfaces as a diagnostic on the
        // declaration rather than as a duplicate symbol in the backend.
        self.check_reserved_names(items);
        self.check_attribute_names(items);
        self.check_parameter_splices(items);
        self.library_modules = os_intrinsics::library_modules(items);
        self.method_labels = named_methods::MethodLabels::collect(items);

        // Pass 0a: pre-register newtype NAMES so a newtype used as a struct
        // field, enum payload, or another newtype's inner resolves regardless of
        // source order. Inner types are resolved and validated in pass 1c, once every
        // nominal name is known.
        for item in items {
            if let Item::Newtype(def) = item {
                self.predeclare_newtype(def);
            }
        }

        // Pass 0: pre-register enum NAMES. Like a newtype, only the name is needed for
        // a struct field to resolve to it; the payloads are resolved in pass 1a, once
        // the structs an enum payload may name are registered too.
        for item in items {
            if let Item::Enum(def) = item {
                self.predeclare_enum(def);
            }
        }

        // Pass 0b: pre-register trait NAMES, so a struct field's `dyn Trait` resolves
        // although traits are registered after structs.
        for item in items {
            if let Item::Trait(def) = item {
                self.trait_names.insert(def.name.name.clone());
            }
        }

        // Pass 1: register struct definitions so type names resolve in method signatures.
        // Every name is declared before any field resolves, so a field may name a struct
        // declared after it. This also records each struct's Copy/Clone derivation intent.
        let structs: Vec<&ast_types::StructDef> = items
            .iter()
            .filter_map(|item| match item {
                Item::Struct(def) => Some(def),
                _ => None,
            })
            .filter(|def| self.predeclare_struct(def))
            .collect();
        for def in structs {
            self.resolve_struct_fields(def);
        }
        self.refresh_early_instances();

        // A hand-written `impl Copy` makes its struct `Copy` exactly as the derive does, so
        // it is recorded with the derives, before anything asks.
        self.register_copy_impls(items);

        // Pass 1a: resolve enum variant payloads, now that every nominal name exists.
        for item in items {
            if let Item::Enum(def) = item {
                self.resolve_enum_variants(def);
            }
        }

        // Pass 1c: resolve and validate newtype inner types now that every nominal
        // name is registered, and reject cycles.
        // Runs before Copy-derive validation so a struct with a newtype field
        // sees the newtype's real Copy-ness.
        self.resolve_newtype_inners(items);

        // Pass 1e: an enum or struct stored inline inside itself has no size. Runs once struct
        // fields, enum payloads and newtype inners are all resolved, since the cycle can
        // pass through any of them.
        self.reject_recursive_enums(items);
        self.reject_recursive_structs(items);

        // Pass 1b: validate `@derive(Copy)`: every field of a Copy struct must itself
        // be Copy. Runs after all structs are registered so a Copy field that is
        // another struct resolves regardless of source order.
        for item in items {
            if let Item::Struct(def) = item {
                self.validate_copy_derive(def);
            }
        }

        // Pass 1d: register trait declarations before impls so `impl Trait for T`
        // conformance and generic trait bounds can resolve the trait's method signatures.
        for item in items {
            if let Item::Trait(def) = item {
                self.register_trait(def);
            }
        }
        // Every trait is known now, which a supertrait's bindings are checked against and
        // an object-safety verdict reads through.
        self.preregister_supertraits(items);
        for item in items {
            if let Item::Trait(def) = item {
                self.register_supertraits(def);
            }
        }
        self.reject_supertrait_cycles(items);
        self.check_trait_assoc_names(items);
        self.traits_registered = true;
        self.check_deferred_object_safety();

        // Pass 2: register impl method signatures (uses struct_defs from pass 1).
        for item in items {
            if let Item::Impl(def) = item {
                // `impl<'a> View<'a>` names the type's lifetimes as a use of it does.
                self.lifetime_args_match(
                    &def.type_name.name,
                    def.type_lifetimes.len(),
                    def.type_name.span,
                );
                if def.generics.is_empty() && def.type_args.is_empty() {
                    let _ = self.register_impl(def);
                } else {
                    self.register_generic_impl(def);
                }
            }
        }

        // Pass 2a: an instance made before the generic impls were registered, by a struct
        // field (`w: Wrap<i32>`) or an impl signature, receives them now, so it meets a
        // bound or a derive's field rule exactly as an instance made later does.
        for (instance, template, span) in self.deferred_instance_derives.clone().unwrap_or_default()
        {
            if let Some((_, args)) = self.struct_instances.get(&instance).cloned() {
                self.instantiate_impls_for(&template, &instance, &args, span);
            }
        }

        // Pass 2b: supertrait check, after all impls are registered so it is
        // independent of source order.
        self.check_supertraits(items);

        // Pass 2c: a derived trait and a hand-written impl of the same trait are two
        // implementations, and each consumer would silently pick one. Runs after every
        // impl is registered so the check is independent of source order.
        self.check_derive_impl_conflicts(items);

        // Pass 2d: the field rules of `@derive(Debug)`, `Clone`, `PartialEq` and
        // `Hashable`. A field may implement the trait by hand, so they run once every impl
        // is registered, for the structs and for the instances made so far alike.
        for item in items {
            if let Item::Struct(def) = item {
                self.validate_field_derives(def);
            }
        }
        for (instance, template, span) in self.deferred_instance_derives.take().unwrap_or_default()
        {
            self.validate_instance_derives(&instance, &template, span);
        }

        // Pass 3: register module-level constants so they are visible in function bodies
        // regardless of source order.
        for item in items {
            if let Item::Const(def) = item {
                let _ = self.register_const_item(def);
            }
        }

        // Pass 3b: register every free function's signature before any body is checked,
        // so a call resolves regardless of source order, and so mutually recursive
        // functions can name each other at all.
        for item in items {
            if let Item::Function(func) = item {
                let _ = self.register_function_signature(func);
            }
        }
        // Pass 3b': each return-position `impl Trait` takes the type its body produces,
        // which a body can only be checked for once every other signature is known.
        self.resolve_impl_returns(items);

        // Pass 3c: `@grad` signatures, which need every signature registered so the names
        // the derivative transform generates can be tested against the whole program.
        self.check_grad_attributes(items);
        self.check_gpu_attributes(items);
        self.check_kernel_attributes(items);
        self.check_test_attributes(items);
        self.check_track_caller_attributes(items);

        // Pass 4: check function, method, and const bodies. Each body is checked as the
        // module it was written in, which is what a private field is measured against.
        for item in items {
            match item {
                Item::Function(func) => {
                    self.current_module = func.module;
                    let _ = self.check_function(func);
                }
                Item::Impl(def) => {
                    self.current_module = def.module;
                    if def.generics.is_empty() && def.type_args.is_empty() {
                        self.check_impl(def);
                    } else {
                        self.check_generic_impl(def);
                    }
                }
                Item::Const(def) => {
                    self.current_module = def.module;
                    let warnings_before = self.warnings.len();
                    let _ = self.check_const_item(def);
                    self.drop_allowed_warnings(warnings_before, &def.attributes);
                }
                // Enums, newtypes, and traits carry no directly-checked bodies. Trait
                // default-method bodies are checked through the impl copies the parser
                // injects; the trait declaration itself is validated at registration.
                // Imports, inline `module` blocks, and the `@no_prelude` marker are
                // consumed by module resolution and never reach the checker.
                Item::Struct(_)
                | Item::Enum(_)
                | Item::Newtype(_)
                | Item::Trait(_)
                | Item::Import(_)
                | Item::Module(_)
                | Item::NoPrelude(_) => {}
            }
        }

        // Pass 5: lint passes, independent of type errors so the developer
        // always sees style guidance alongside other diagnostics.
        self.run_lints(items);

        if self.has_errors() { Err(()) } else { Ok(()) }
    }

    /// Walk every function and method body emitting lint warnings.
    ///
    /// Currently implements `prefer_loop_over_while_true`: a
    /// `while true { ... }` statement is replaced by `loop { ... }` for
    /// stylistic reasons; the warning is suppressed when the enclosing
    /// function carries `@allow(prefer_loop_over_while_true)`.
    fn run_lints(&mut self, items: &[Item]) {
        for item in items {
            match item {
                Item::Function(func) => {
                    let suppress_while_true =
                        attr_allows(&func.attributes, WarningCode::PreferLoopOverWhileTrue);
                    self.lint_block(&func.body, suppress_while_true);
                }
                Item::Impl(def) => {
                    for method in &def.methods {
                        let suppress_while_true =
                            attr_allows(&method.attributes, WarningCode::PreferLoopOverWhileTrue);
                        self.lint_method(method, suppress_while_true);
                    }
                }
                Item::Struct(_)
                | Item::Const(_)
                | Item::Enum(_)
                | Item::Newtype(_)
                | Item::Trait(_)
                | Item::Import(_)
                | Item::Module(_)
                | Item::NoPrelude(_) => {}
            }
        }
    }

    /// Drop the warnings recorded since `from` that `attributes` opt out of. The lint walk
    /// reads a body's `@allow` itself; this covers the warnings type checking raises
    /// while it is inside that body.
    pub(crate) fn drop_allowed_warnings(&mut self, from: usize, attributes: &[Attribute]) {
        let raised = self.warnings.split_off(from);
        self.warnings.extend(
            raised
                .into_iter()
                .filter(|warning| !attr_allows(attributes, warning.code)),
        );
    }

    fn lint_method(&mut self, method: &MethodDef, suppress_while_true: bool) {
        self.lint_block(&method.body, suppress_while_true);
    }

    fn lint_block(&mut self, body: &[Stmt], suppress_while_true: bool) {
        for stmt in body {
            self.lint_stmt(stmt, suppress_while_true);
        }
    }

    fn lint_stmt(&mut self, stmt: &Stmt, suppress_while_true: bool) {
        match stmt {
            Stmt::While {
                condition, body, ..
            } => {
                if !suppress_while_true && is_literal_true(condition) {
                    self.warnings.push(Warning {
                        code: WarningCode::PreferLoopOverWhileTrue,
                        message: "`while true { ... }` should be written as `loop { ... }`; \
                             silence with `@allow(prefer_loop_over_while_true)` on the \
                             enclosing function"
                            .to_string(),
                        span: condition.span(),
                    });
                }
                self.lint_block(body, suppress_while_true);
            }
            Stmt::If {
                then_block,
                else_if_blocks,
                else_block,
                ..
            } => {
                self.lint_block(then_block, suppress_while_true);
                for (_, block) in else_if_blocks {
                    self.lint_block(block, suppress_while_true);
                }
                if let Some(block) = else_block {
                    self.lint_block(block, suppress_while_true);
                }
            }
            Stmt::ForRange { body, .. } => {
                self.lint_block(body, suppress_while_true);
            }
            Stmt::Expr(ast_types::Expr::Loop { body, .. }) => {
                self.lint_block(body, suppress_while_true);
            }
            _ => {}
        }
    }
}

/// True when `expr` is the bare boolean literal `true`. Parenthesised
/// `(true)` is intentionally not matched so that authors who want to keep
/// `while true` style can do so via the explicit escape hatch.
fn is_literal_true(expr: &ast_types::Expr) -> bool {
    matches!(
        expr,
        ast_types::Expr::Literal(shared_types::Literal::Boolean(true), _)
    )
}

/// True when the attribute list contains `@allow(<warning>)` for the given
/// warning code.
fn attr_allows(attributes: &[Attribute], code: WarningCode) -> bool {
    let allow_id = code.name();
    attributes
        .iter()
        .filter(|attr| attr.name.name == "allow")
        .any(|attr| attr.args.iter().any(|arg| arg.name == allow_id))
}
