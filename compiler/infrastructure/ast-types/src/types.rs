use shared_types::{Identifier, Span};

/// One generic argument in a type application `Name<...>` or a call-site turbofish
/// `f::<...>(x)`. An argument is either a type (for a type parameter) or an
/// integer value (for a const parameter). Positional: matched to the callee's or
/// constructor's generic parameters in declaration order.
#[derive(Debug, Clone, PartialEq)]
pub enum GenericArg {
    /// A type argument, e.g. the `i32` in `Pair<i32, f64>` or `parse::<i32>("42")`.
    Type(Type),
    /// A const (value) argument, e.g. the `4` in `Ring<i32, 4>` or `zeros::<4>()`.
    Const { value: i128, span: Span },
    /// A shape argument for a shape parameter, e.g. the `[2, 3]` in `Dense<[2, 3]>` or
    /// `relu::<f32, [2, 3]>(x)`.
    Shape { dims: Vec<TensorDim>, span: Span },
}

impl GenericArg {
    /// The source span of this generic argument.
    pub fn span(&self) -> Span {
        match self {
            GenericArg::Type(ty) => ty.span(),
            GenericArg::Const { span, .. } | GenericArg::Shape { span, .. } => *span,
        }
    }
}

/// How often, and through what access, a value of a function type may be called: the
/// call trait the type demands of a closure passed into it. Ordered weakest first, so a
/// closure fits any mode at or after its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum FunctionMode {
    /// `(T) -> U`: callable any number of times through a shared borrow (`Fn`).
    #[default]
    Shared,
    /// `mut (T) -> U`: a call may write a capture (`FnMut`).
    Mut,
    /// `once (T) -> U`: a call may consume a capture, so it is called at most once
    /// (`FnOnce`).
    Once,
}

/// The length of a fixed-size array type `[T; N]`.
///
/// Ordinarily a compile-time integer literal. Inside a generic definition it may
/// instead name a `const` generic parameter (`[T; CAP]`); the symbolic form is
/// resolved to a concrete length by monomorphization before any backend sees it,
/// so it never escapes the frontend.
#[derive(Debug, Clone, PartialEq)]
pub enum ArraySize {
    /// A concrete compile-time length, e.g. the `3` in `[i32; 3]`.
    Literal(u64),
    /// A `const` generic parameter used as the length, e.g. the `CAP` in `[T; CAP]`.
    Const(Identifier),
}

/// One entry of a tensor shape `Tensor<T, [d0, d1, ...]>`.
///
/// Ordinarily a compile-time integer literal. Inside a generic definition it may
/// instead name an extent parameter (`[M, K]`) or splice in a shape parameter (`..S`);
/// both are resolved by monomorphization and never escape the frontend. A `?` axis is
/// neither: its extent is not known until run time and survives every later stage.
#[derive(Debug, Clone, PartialEq)]
pub enum TensorExtent {
    /// A concrete compile-time extent, e.g. the `3` in `Tensor<f32, [3, 3]>`.
    Literal(usize),
    /// An extent parameter, e.g. the `K` in `Tensor<f32, [M, K]>`.
    Param(Identifier),
    /// A shape parameter spliced in, the `..S` in `Tensor<f32, [..S, N]>`: any number of
    /// axes, possibly none. `Tensor<T, S>` is written with one as its whole shape.
    Splice(Identifier),
    /// A dynamic extent, the `?` in `Tensor<f32, [?, 784]>`: unknown until run time,
    /// so the axis opts out of compile-time shape checking while its siblings keep it.
    Dynamic(Span),
    /// A named dynamic extent, the `?B` in `Tensor<f32, [?B, 784]>`: unknown until run
    /// time like `?`, but every `?B` in one signature or body is the same value.
    NamedDynamic(Identifier),
    /// An integer constant expression over literals, extent parameters and constants,
    /// the `D / H` in `Tensor<f32, [B, H, D / H]>`. Only `+ - * / %` and parentheses
    /// reach here; a lone literal or name is `Literal` or `Param` instead.
    Expr(Box<crate::Expr>),
}

/// One axis of a tensor shape: an extent, plus the optional dimension name written
/// before it (`[batch: 32, embed: 768]`).
///
/// The name documents the axis and is checked against another shape's name at the same
/// position, which is what catches a transposed argument whose extents happen to agree.
/// It is a frontend-only annotation: monomorphization and HIR lowering read the extent
/// alone, so a name never reaches a backend.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorDim {
    pub name: Option<Identifier>,
    pub extent: TensorExtent,
}

/// A type annotation as written in source. Names are unresolved until later passes.
#[derive(Debug, Clone, PartialEq)]
pub enum Type {
    /// Named type: a primitive (`i32`, `string`, `bool`, ...), a struct, enum, or
    /// newtype name, or a type parameter. Later passes resolve which.
    Named(Identifier),

    /// Borrow (reference) type: a non-owning reference to a value of
    /// type `inner`. `span` covers the leading `&` through the referent type.
    /// `mutable` distinguishes `&mut T` (write access) from `&T` (read-only).
    /// `lifetime` is the optional explicit annotation, the `'a` in `&'a T`;
    /// `None` when elided. It is validated for well-formedness then erased: a
    /// reference type's identity does not depend on it.
    Reference {
        inner: Box<Type>,
        mutable: bool,
        lifetime: Option<Identifier>,
        span: Span,
    },

    /// Fixed-size array type `[T; N]`: `N` elements of `element`, with `N`
    /// known at compile time. `span` covers the leading `[` through the closing `]`.
    Array {
        element: Box<Type>,
        size: ArraySize,
        span: Span,
    },

    /// Unsized slice type `[T]`: a contiguous run of `T` of a length not known
    /// at compile time. `span` covers the leading `[` through the closing `]`.
    ///
    /// It is never a type on its own; only `&[T]` / `&mut [T]` are inhabited, so
    /// semantic analysis rejects it outside a reference. The owned forms are
    /// `[T; N]` and `Vec<T>`.
    Slice { element: Box<Type>, span: Span },

    /// Anonymous tuple type `(T1, T2, ...)`: a fixed-size, heterogeneous,
    /// positionally-indexed aggregate. `span` covers the leading `(` through the
    /// closing `)`. Has no element types (the unit type `()`) or at least two: a
    /// single parenthesized type is grouping.
    Tuple { elements: Vec<Type>, span: Span },

    /// Generic type application `Name<T1, T2, ...>`: a nominal type
    /// constructor applied to type arguments, e.g. `Pair<i32, f64>`. Each argument
    /// is itself a type (and may name an in-scope type parameter inside a generic
    /// definition). `span` covers the name through the closing `>`. Monomorphization
    /// substitutes the arguments to produce a distinct concrete type.
    ///
    /// `lifetimes` are the lifetime arguments written ahead of the type arguments
    /// (`View<'a>`, `Pick<'a, i32>`), `'_` included. They are erased once checked, so a
    /// use that applies lifetimes only has no `args`, and is otherwise the named type.
    Generic {
        name: Identifier,
        args: Vec<GenericArg>,
        lifetimes: Vec<Identifier>,
        span: Span,
    },

    /// Static-dispatch trait bound `impl Trait`: anonymous-generic sugar.
    /// In argument position the parser rewrites it into a fresh trait-bounded generic
    /// parameter (so this node never reaches semantic there); in return position it
    /// survives and is resolved transparently to the concrete type the body produces.
    /// `assoc_bindings` carries the `Trait<Assoc = T>` constraint form, empty without it.
    ImplTrait {
        trait_name: Identifier,
        assoc_bindings: Vec<(Identifier, Type)>,
        span: Span,
    },

    /// Dynamic-dispatch trait object `dyn Trait`: an unsized runtime type that
    /// only ever appears behind a reference (`&dyn Trait` / `&mut dyn Trait`). Method
    /// calls go through a vtable. Semantic analysis rejects a bare (unreferenced) `dyn`
    /// and any non-object-safe trait. `assoc_bindings` carries the `Trait<Assoc = T>`
    /// form, which must bind every associated type the trait has; empty without it.
    DynTrait {
        trait_name: Identifier,
        assoc_bindings: Vec<(Identifier, Type)>,
        span: Span,
    },

    /// Closure / function type `(T1, T2, ...) -> R`: the type of a callable value
    /// (a closure literal or a function-typed parameter). Parentheses around the
    /// parameter types distinguish it from a closure *literal* `|p| body`. `span`
    /// covers the leading `mut` / `once` (when written) through the return type.
    Function {
        params: Vec<Type>,
        ret: Box<Type>,
        mode: FunctionMode,
        span: Span,
    },

    /// Shaped tensor `Tensor<T, [d0, d1, ...]>`.
    ///
    /// A static extent is part of the type, so `Tensor<f32, [2, 2]>` and
    /// `Tensor<f32, [3, 3]>` are distinct types; a [`TensorExtent::Dynamic`] `?` axis
    /// is known only at run time. An empty `shape` is the rank-0 scalar tensor
    /// `Tensor<T, []>`. `span` covers the type name through the closing `>`. An extent
    /// may be a [`TensorExtent::Param`] inside a generic definition, in which case
    /// monomorphization makes it concrete.
    Tensor {
        element_type: Box<Type>,
        shape: Vec<TensorDim>,
        span: Span,
    },
}

impl Type {
    /// Whether this is the unit type `()`.
    pub fn is_unit(&self) -> bool {
        matches!(self, Type::Tuple { elements, .. } if elements.is_empty())
    }

    /// Get the span of this type annotation
    pub fn span(&self) -> Span {
        match self {
            Type::Named(ident) => ident.span,
            Type::Reference { span, .. } => *span,
            Type::Array { span, .. } => *span,
            Type::Slice { span, .. } => *span,
            Type::Tuple { span, .. } => *span,
            Type::Generic { span, .. } => *span,
            Type::ImplTrait { span, .. } => *span,
            Type::DynTrait { span, .. } => *span,
            Type::Function { span, .. } => *span,
            Type::Tensor { span, .. } => *span,
        }
    }
}
