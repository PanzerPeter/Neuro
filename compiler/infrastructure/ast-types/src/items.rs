use shared_types::{Identifier, Span};

use super::expressions::Expr;
use super::statements::Stmt;
use super::types::Type;

/// Which module a declaration came from.
///
/// Module resolution merges every loaded file into one flat item list, so the module a
/// declaration was written in is otherwise unrecoverable downstream, and visibility is
/// exactly the rule that needs it. The parser stamps 0 on everything it produces.
pub type ModuleId = u32;

/// The module id the implicit prelude's own declarations carry.
///
/// The prelude is prepended after module resolution has numbered the program's files, so
/// it takes an id no loaded module can hold. It lives here rather than in the driver
/// because the type checker needs it too: the intrinsics the prelude's own bodies are
/// written against resolve only while checking a declaration stamped with this id.
pub const PRELUDE_MODULE: ModuleId = ModuleId::MAX;

/// What a generic parameter binds.
///
/// A `Type` parameter (`T`) is substituted with a concrete type at each instantiation.
/// An `Extent` and a `Const` parameter are both compile-time *values*, and each distinct
/// value produces a distinct monomorphized instance; only an extent may size anything.
#[derive(Debug, Clone, PartialEq)]
pub enum GenericParamKind {
    /// A type parameter `T`.
    Type,
    /// A size parameter declared by bare name and used as an array length or a tensor
    /// extent (`[T; N]`, `[M, K]`), or passed to a type's extent in an `impl` header. Its
    /// value is a `u64`. The parser decides it from how the declaration uses the name.
    Extent,
    /// A shape parameter declared by bare name and used as a whole tensor shape or a
    /// splice (`Tensor<T, S>`, `[..S, N]`), or passed to a type's shape parameter in an
    /// `impl` header. It stands for any number of extents.
    Shape,
    /// A const (value) parameter `const N: T`, carrying its declared integer type. It
    /// sizes nothing.
    Const(Type),
}

/// One trait bound written on a type parameter: `Trait`, or `Trait<Assoc = T>`.
///
/// The bindings are the same `(name, type)` shape an `impl` block writes in
/// [`ImplDef::assoc_types`], because the two answer the same declaration: an impl says
/// what its associated type is, a bound says what a caller's must be.
#[derive(Debug, Clone, PartialEq)]
pub struct TraitBound {
    pub trait_name: Identifier,
    /// `Trait<Assoc = T>` bindings in written order. Empty for a bare `Trait`.
    pub assoc_bindings: Vec<(Identifier, Type)>,
}

/// A single generic parameter in a `<...>` list: `T`, `T: Bound + Bound`, or
/// `const N: u32`.
///
/// `bounds` records the trait bounds written on the parameter, from either the inline
/// `T: Bound` form or a `where` clause. `kind` distinguishes a type parameter from a
/// const (value) parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct GenericParam {
    pub name: Identifier,
    pub kind: GenericParamKind,
    pub bounds: Vec<TraitBound>,
    pub span: Span,
}

/// Function definition.
///
/// `generics` is the `<T, U>` type-parameter list; it is empty for an ordinary
/// (non-generic) function. A generic function is a *template*: later passes
/// monomorphize it into one concrete function per distinct set of type arguments.
#[derive(Debug, Clone, PartialEq)]
pub struct FunctionDef {
    pub name: Identifier,
    /// `true` when the declaration carries `export`. Items are private to their module
    /// unless they opt in; the flag is inert in a single-module program.
    pub exported: bool,
    /// The module this declaration was loaded from, stamped during module resolution.
    /// Everything the parser produces is module 0 (a single-file program is one module),
    /// so a program that never reaches the resolver behaves as it always did.
    pub module: ModuleId,
    pub generics: Vec<GenericParam>,
    /// Explicit lifetime parameters, the `'a` names in `func f<'a>(...)`.
    /// Kept separate from `generics` because lifetimes are a distinct namespace and,
    /// unlike type/const parameters, do NOT drive monomorphization: a function with
    /// only lifetime parameters is an ordinary concrete function. Erased after
    /// borrow-check; the elision-based outlives analysis does the real work.
    pub lifetimes: Vec<Identifier>,
    /// Value predicates from a `where` clause, e.g. `where N > 0`. Each is a
    /// boolean expression over the function's const parameters, evaluated at every
    /// instantiation against the concrete values; a violated predicate is an error at
    /// the offending call. Trait bounds in a `where` clause are folded into the
    /// matching parameter's `bounds` instead.
    pub where_predicates: Vec<Expr>,
    pub params: Vec<Parameter>,
    pub return_type: Option<Type>,
    pub body: Vec<Stmt>,
    pub attributes: Vec<Attribute>,
    pub span: Span,
}

/// A single `@name(arg1, arg2, label: value)` attribute attached to a function, method,
/// or struct.
///
/// The parser accepts any name. Semantic analysis holds the fixed set some pass acts on
/// (`@derive`, `@allow`, `@grad`, `@gpu`, `@kernel`, ...) and rejects every other, so a
/// misspelled attribute is an error rather than a silent no-op.
#[derive(Debug, Clone, PartialEq)]
pub struct Attribute {
    pub name: Identifier,
    /// The bare-identifier arguments, `@derive(Copy, Clone)`.
    pub args: Vec<Identifier>,
    /// The labelled arguments, `@grad(wrt: [w, self.head])`, in source order.
    pub named: Vec<AttributeNamedArg>,
    pub span: Span,
}

/// A `label: value` attribute argument. The value is an ordinary expression; which
/// shapes of it mean anything is the pass reading the attribute's rule.
#[derive(Debug, Clone, PartialEq)]
pub struct AttributeNamedArg {
    pub label: Identifier,
    pub value: Expr,
    pub span: Span,
}

/// How a parameter may be named at the call site.
///
/// The external label is what a caller writes; the internal name is what the body uses.
/// The three forms are syntactically distinct at the declaration, so a call site's
/// obligations are fixed by the signature alone.
#[derive(Debug, Clone, PartialEq)]
pub enum ParamLabel {
    /// `name: T`: the caller may pass positionally *or* write `name: value`.
    Implicit,
    /// `external name: T`: the caller MUST write `external: value`.
    External(Identifier),
    /// `_ name: T`: the caller MUST pass positionally; the name is not accepted.
    Suppressed,
}

impl ParamLabel {
    /// The name a caller is allowed to write for this parameter, given the parameter's
    /// internal name. `None` means the call site accepts no name at all.
    pub fn call_site_name<'a>(&'a self, internal: &'a Identifier) -> Option<&'a str> {
        match self {
            ParamLabel::Implicit => Some(internal.name.as_str()),
            ParamLabel::External(label) => Some(label.name.as_str()),
            ParamLabel::Suppressed => None,
        }
    }

    /// Whether omitting the name is an error at every call site.
    pub fn is_required(&self) -> bool {
        matches!(self, ParamLabel::External(_))
    }
}

/// Function parameter
#[derive(Debug, Clone, PartialEq)]
pub struct Parameter {
    /// The call-site naming rule for this parameter. Defaults to
    /// [`ParamLabel::Implicit`] for the ordinary `name: T` form.
    pub label: ParamLabel,
    pub name: Identifier,
    pub ty: Type,
    pub span: Span,
}

/// A single field in a struct definition
#[derive(Debug, Clone, PartialEq)]
pub struct FieldDef {
    pub name: Identifier,
    /// `true` when the field carries `export`, or when it belongs to an enum
    /// struct-variant: a variant's shape is part of the enum it is matched through,
    /// so its fields follow the enum rather than carrying visibility of their own.
    pub exported: bool,
    pub ty: Type,
    pub span: Span,
}

/// Struct definition
#[derive(Debug, Clone, PartialEq)]
pub struct StructDef {
    pub name: Identifier,
    /// `true` when the declaration carries `export`. See [`FunctionDef::exported`].
    pub exported: bool,
    /// The module this declaration was loaded from. See [`FunctionDef::module`].
    pub module: ModuleId,
    /// `generics` is the `<T, U>` type-parameter list; empty for a
    /// non-generic struct. A generic struct is a *template*: later passes
    /// monomorphize it into one concrete struct per distinct set of type arguments.
    pub generics: Vec<GenericParam>,
    /// Explicit lifetime parameters, the `'a` names in `struct S<'a> { ... }`.
    /// Distinct from `generics` (see [`FunctionDef::lifetimes`]); erased after
    /// borrow-check.
    pub lifetimes: Vec<Identifier>,
    /// Value predicates from a `where` clause over the struct's const
    /// parameters, checked at each instantiation (see [`FunctionDef::where_predicates`]).
    pub where_predicates: Vec<Expr>,
    pub fields: Vec<FieldDef>,
    /// `@derive(...)` attributes attached to the struct (e.g. `@derive(Copy, Clone)`).
    /// Interpreted by semantic analysis, which decides what each derive generates.
    pub attributes: Vec<Attribute>,
    pub span: Span,
}

/// The `self` parameter kind in a method signature.
#[derive(Debug, Clone, PartialEq)]
pub enum SelfParam {
    /// `&self`: immutable borrow; lowered to pass-by-value in codegen.
    Ref,
    /// `&mut self`: mutable borrow; lowered to pass-by-pointer so field writes
    /// in the method body propagate to the caller's value.
    RefMut,
    /// `self`: consuming; lowered to pass-by-value like `&self`, but the call moves
    /// the receiver and the callee owns (and destroys) what it was handed.
    Owned,
}

/// A method inside an `impl` block.
///
/// Methods with `self_param: None` are associated functions (called via
/// `TypeName::func_name(args)`). Methods with `self_param: Some(_)` are
/// instance methods (called via `instance.method_name(args)`).
#[derive(Debug, Clone, PartialEq)]
pub struct MethodDef {
    pub name: Identifier,
    /// The method's own `<U>` parameters, declared after its name and in addition to its
    /// impl's. Empty for an ordinary method. A generic method is a template, instantiated
    /// per receiver type and argument list exactly like a generic function.
    pub generics: Vec<GenericParam>,
    /// Lifetime names the method declares itself. See [`FunctionDef::lifetimes`].
    pub lifetimes: Vec<Identifier>,
    /// Value predicates from the method's `where` clause. See
    /// [`FunctionDef::where_predicates`].
    pub where_predicates: Vec<Expr>,
    /// None for associated functions, Some for instance methods.
    pub self_param: Option<SelfParam>,
    pub params: Vec<Parameter>,
    pub return_type: Option<Type>,
    /// How many lifetimes `return_type` names. A position that names none is elided, and
    /// an elided lifetime in a `self` method's result borrows the receiver.
    pub return_lifetimes: usize,
    pub body: Vec<Stmt>,
    pub attributes: Vec<Attribute>,
    /// The module a trait's default body was written in, for the copy of it an impl
    /// receives; `None` for a method written in its impl, which belongs to the impl's module.
    pub module: Option<ModuleId>,
    pub span: Span,
}

/// An `impl` block associating methods with a named struct or enum type.
///
/// `trait_name` is `Some` for a trait implementation (`impl Drawable for T`) and
/// `None` for a plain inherent block (`impl T`). `Drop`, `Hashable` and the operator
/// traits are compiler-known lang-items. Any other trait name must resolve to a
/// `trait` declaration, against which semantic analysis checks the impl for
/// conformance.
#[derive(Debug, Clone, PartialEq)]
pub struct ImplDef {
    /// The module this block was loaded from. See [`FunctionDef::module`]. An `impl`
    /// declares no name of its own, so it has no `exported` flag: its methods are
    /// reachable wherever the type they extend is.
    pub module: ModuleId,
    pub trait_name: Option<Identifier>,
    /// Type arguments applied to the trait, the `<&M>` of `impl Add<&M> for M`. Empty when
    /// none are written. A type may implement one trait once per argument list.
    pub trait_args: Vec<Type>,
    pub type_name: Identifier,
    /// `generics` is the impl-level `<T, U>` type-parameter list, as in
    /// `impl<T> Wrapper<T>`; empty for a non-generic impl.
    pub generics: Vec<GenericParam>,
    /// Explicit lifetime parameters, the `'a` names in `impl<'a> S<'a>`.
    /// Distinct from `generics` (see [`FunctionDef::lifetimes`]); erased after
    /// borrow-check.
    pub lifetimes: Vec<Identifier>,
    /// Type arguments applied to `type_name`, as in the `<T>` of `impl<T> Wrapper<T>`.
    /// Empty for a plain `impl Name` block. The arguments are a pattern over the impl's
    /// parameters (`W<T>`, `W<i32>`, `Pair<T, T>`): an instance gets the impl's methods
    /// when its own arguments match it.
    pub type_args: Vec<Type>,
    /// Lifetime arguments applied to `type_name`, the `'a` of `impl<'a> View<'a>`. Kept for
    /// the checker to count against the type's declaration, then erased.
    pub type_lifetimes: Vec<Identifier>,
    /// Value predicates from an impl-level `where` clause, checked at each
    /// instantiation (see [`FunctionDef::where_predicates`]).
    pub where_predicates: Vec<Expr>,
    /// Associated-type bindings declared inside the block: the `type Output = Vec2` of
    /// an operator-trait impl, or the `type Item = u32` that answers a user trait's
    /// [`TraitDef::assoc_types`] declaration. Each entry is `(name, bound type)`. Empty
    /// for blocks with no `type` items.
    pub assoc_types: Vec<(Identifier, Type)>,
    /// The associated types a supertrait declares, as the same type's impl of that
    /// supertrait binds them: an `impl Sub for C` has `Self::Item` from `impl Src for C`.
    /// Filled in by module resolution, written in this block's own type-parameter names, and
    /// in scope like [`Self::assoc_types`] without being bindings of this block's trait.
    pub inherited_assoc: Vec<(Identifier, Type)>,
    pub methods: Vec<MethodDef>,
    pub span: Span,
}

/// A compile-time constant declaration at module scope.
///
/// The type annotation is mandatory; the value must be a constant expression.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstDef {
    /// `@allow(...)`, the one attribute a constant takes.
    pub attributes: Vec<Attribute>,
    pub name: Identifier,
    /// `true` when the declaration carries `export`. See [`FunctionDef::exported`].
    pub exported: bool,
    /// The module this declaration was loaded from. See [`FunctionDef::module`].
    pub module: ModuleId,
    pub ty: Type,
    pub value: super::expressions::Expr,
    pub span: Span,
}

/// The data a single enum variant carries.
///
/// A variant is one of three shapes: a bare tag, a positional tuple of payload
/// types, or a set of named fields. The AST imposes no restriction on the payload
/// types; semantic analysis checks them.
#[derive(Debug, Clone, PartialEq)]
pub enum VariantPayload {
    /// A bare variant with no data: `Red`.
    Unit,
    /// A tuple variant with positional fields: `Move(i32, i32)`.
    Tuple(Vec<Type>),
    /// A struct-like variant with named fields: `Circle { radius: f64 }`.
    Struct(Vec<FieldDef>),
}

/// A single variant in an enum definition.
#[derive(Debug, Clone, PartialEq)]
pub struct EnumVariant {
    pub name: Identifier,
    pub payload: VariantPayload,
    pub span: Span,
}

/// Enum definition: a tagged union of named variants, each optionally
/// carrying associated data.
///
/// `generics` is the `<T, E>` type-parameter list; empty for a non-generic enum.
/// A generic enum is a *template*: later passes monomorphize it into one concrete
/// tagged union per distinct set of type arguments, exactly as they do for a generic
/// struct. `Option<T>` and `Result<T, E>` are ordinary generic enums built this way.
#[derive(Debug, Clone, PartialEq)]
pub struct EnumDef {
    pub name: Identifier,
    /// `true` when the declaration carries `export`. See [`FunctionDef::exported`].
    pub exported: bool,
    pub generics: Vec<GenericParam>,
    /// Explicit lifetime parameters, the `'a` names in `enum E<'a> { ... }`.
    /// Distinct from `generics` (see [`FunctionDef::lifetimes`]); erased after
    /// borrow-check.
    pub lifetimes: Vec<Identifier>,
    pub variants: Vec<EnumVariant>,
    pub span: Span,
}

/// A `newtype` declaration: a distinct nominal type wrapping `inner`.
///
/// Unlike a transparent `type` alias (which is expanded away at parse time), a
/// newtype survives to semantic analysis as its own type: the wrapper and the
/// inner type are not interchangeable. Construction is `Name(value)` and the inner
/// value is read via `.0`.
#[derive(Debug, Clone, PartialEq)]
pub struct NewtypeDef {
    pub name: Identifier,
    /// `true` when the declaration carries `export`. See [`FunctionDef::exported`].
    pub exported: bool,
    pub inner: Type,
    pub span: Span,
}

/// A single method declaration inside a `trait` block.
///
/// A `default_body` of `None` is a **required** method: implementors must provide
/// one. `Some(body)` is a **provided** (default) method whose body is copied into any
/// implementor that omits it. The signature mirrors [`MethodDef`] minus `attributes`,
/// which trait methods do not carry.
#[derive(Debug, Clone, PartialEq)]
pub struct TraitMethod {
    pub name: Identifier,
    /// The method's own `<U>` parameters. See [`MethodDef::generics`]. Every implementor
    /// declares the same list up to renaming, and one makes its trait non-object-safe.
    pub generics: Vec<GenericParam>,
    /// Lifetime names the method declares itself. See [`FunctionDef::lifetimes`].
    pub lifetimes: Vec<Identifier>,
    /// Value predicates from the method's `where` clause. See
    /// [`FunctionDef::where_predicates`].
    pub where_predicates: Vec<Expr>,
    pub self_param: Option<SelfParam>,
    pub params: Vec<Parameter>,
    pub return_type: Option<Type>,
    /// `None` for a required method, `Some(body)` for a default method.
    pub default_body: Option<Vec<Stmt>>,
    pub span: Span,
}

/// A `trait` declaration: a set of method signatures defining shared behavior.
///
/// A trait produces no code on its own: each `impl Trait for Type` block lowers to
/// ordinary inherent methods, and any default method the implementor omits is copied in
/// as a concrete method. Static dispatch is monomorphized and erased; `&dyn Trait`
/// dispatch goes through a vtable whose slot order is the trait's method declaration
/// order.
#[derive(Debug, Clone, PartialEq)]
pub struct TraitDef {
    pub name: Identifier,
    /// `true` when the declaration carries `export`. See [`FunctionDef::exported`].
    pub exported: bool,
    /// The `: A + B` list: traits every implementor must implement as well, in written
    /// order. A bound on this trait reaches their methods.
    pub supertraits: Vec<TraitBound>,
    /// Associated type names the trait declares (`type Item`), in declaration order.
    /// A declaration carries the name only: what it stands for is chosen by each
    /// implementor's `type Item = T` binding, which is why the two sides live on
    /// different nodes ([`ImplDef::assoc_types`] holds the bindings).
    pub assoc_types: Vec<Identifier>,
    pub methods: Vec<TraitMethod>,
    pub span: Span,
}

/// What an `import` declaration takes from the path it names.
#[derive(Debug, Clone, PartialEq)]
pub enum ImportSelection {
    /// `import math`: the module itself, brought in under its own name.
    Module,
    /// `import math::matrix as mat` / `import math::sqrt as root`: the last path
    /// segment under a new name. Whether that segment is a module or an item is a
    /// question about the file system, so it is settled during module resolution.
    Alias(Identifier),
    /// `import math::{sqrt, sin}`: a brace list of names taken from the path.
    List(Vec<ImportName>),
}

/// One entry of an `import path::{...}` list, optionally renamed.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportName {
    pub name: Identifier,
    /// The `as` name this entry is bound under, when it is renamed.
    pub alias: Option<Identifier>,
    pub span: Span,
}

/// An `import` declaration.
///
/// The declaration is consumed by module resolution and never reaches semantic
/// analysis: after resolution every name is the canonical name of one declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportDef {
    /// `true` for a path written `./utils` or `../shared`, which starts at the importing
    /// file's own directory. Without it a path starts at the program's root directory.
    pub relative: bool,
    /// How many `../` the path opens with: the directories it climbs before its first
    /// segment. Zero for `./utils` and for a root path.
    pub parents: u32,
    /// The `::`-separated segments before any `{...}` list or `as` alias.
    pub path: Vec<Identifier>,
    pub selection: ImportSelection,
    /// `true` for the `export import` re-export form: the names this declaration binds
    /// are also reachable *through* the importing module, as `importer::name`.
    pub exported: bool,
    pub span: Span,
}

/// An inline `module Name { ... }` block.
///
/// A block is a module in every sense a file is one: its items are private unless
/// written with `export`, and a qualified path reaches into it, so module resolution
/// treats it as a module that happens to have no file of its own, and nothing about the
/// block survives that pass.
#[derive(Debug, Clone, PartialEq)]
pub struct ModuleDef {
    pub name: Identifier,
    /// `true` for `export module`. A private block is reached only from inside the
    /// module that declares it, whatever its own items export.
    pub exported: bool,
    pub items: Vec<Item>,
    pub span: Span,
}

/// Top-level AST item
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Function(FunctionDef),
    Struct(StructDef),
    Enum(EnumDef),
    Trait(TraitDef),
    Impl(ImplDef),
    Const(ConstDef),
    Newtype(NewtypeDef),
    Import(ImportDef),
    Module(ModuleDef),
    /// A file-scope `@no_prelude` marker. Carries only where it was written: module
    /// resolution reads it off the file it opens and drops it, so no later pass sees it.
    NoPrelude(Span),
}
