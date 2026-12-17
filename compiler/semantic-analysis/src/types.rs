// Type system definitions and type predicates

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;

pub(crate) use ast_types::FunctionMode;

pub use crate::extents::ExtentExpr;

thread_local! {
    /// The parameter names of each generic struct and enum template, for diagnostics.
    ///
    /// The checker writes a template at its own parameters as the bare template name
    /// (`Type::Enum("Option")` inside `func f<T>() -> Option<T>`), and instance mangling
    /// reads [`Type`]'s `Display`, so `Display` may only append the parameters once
    /// checking is over. [`crate::type_check`] empties this table before it checks and
    /// fills it after, so a diagnostic rendered then prints `Option<T>`.
    static TEMPLATE_PARAMS: RefCell<HashMap<String, Vec<String>>> = RefCell::new(HashMap::new());
}

/// Replace the template table [`Type`]'s `Display` reads (see `TEMPLATE_PARAMS`).
pub(crate) fn set_template_params(params: HashMap<String, Vec<String>>) {
    TEMPLATE_PARAMS.with(|table| *table.borrow_mut() = params);
}

/// Write a nominal type's name, with its own parameters appended when it is a template.
fn write_nominal(f: &mut fmt::Formatter<'_>, name: &str) -> fmt::Result {
    write!(f, "{}", name)?;
    TEMPLATE_PARAMS.with(|table| match table.borrow().get(name) {
        Some(params) => write!(f, "<{}>", params.join(", ")),
        None => Ok(()),
    })
}

/// One compile-time extent: the length of a fixed-size array `[T; N]`, or one axis
/// of a tensor shape `Tensor<T, [M, K]>`.
///
/// Concrete types carry a [`ArrayLen::Fixed`] extent. Inside a generic definition an
/// extent may instead be a `const` parameter ([`ArrayLen::Param`], `[T; CAP]` or the `K`
/// in `Tensor<f32, [M, K]>`); monomorphization substitutes each `Param` with the
/// instantiation's concrete value, so a `Param` never survives into the HIR.
/// [`ArrayLen::Dynamic`] is the third case and only a tensor axis reaches it: `?` has no
/// compile-time value at all, so unlike a `Param` it survives into the backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArrayLen {
    /// A concrete compile-time length.
    Fixed(usize),
    /// A `const` generic parameter used as the length, identified by name.
    Param(std::string::String),
    /// A tensor axis written `?` (`None`) or `?B` (`Some("B")`): its extent is not known
    /// until run time. Every `?B` in one scope is the same run-time value, a `?` is equal to
    /// nothing else.
    Dynamic(Option<std::string::String>),
    /// A shape parameter spliced into a tensor shape, the `..S` in `[..S, N]`. It stands
    /// for any number of axes, so a shape holding one has no rank until monomorphization
    /// substitutes it, and only a tensor shape reaches it.
    Splice(std::string::String),
    /// A tensor axis computed from size parameters, `D / H` or the `N * 2` of a flattened
    /// `[N, 2]`. Never a lone constant or parameter: [`ArrayLen::from_extent`] keeps those
    /// as `Fixed` and `Param`, so one extent has one spelling and equality is structural.
    Expr(ExtentExpr),
}

impl ArrayLen {
    /// Whether an extent found at an axis satisfies the one expected there.
    ///
    /// Widening only: an expected `?` accepts any extent, which is the compile-time check
    /// a dynamic axis opts out of. An expected `?B` accepts only the same name, and a
    /// literal, parameter or expression accepts only an equal extent. The reverse is NOT
    /// accepted: a dynamic extent found where a static one is expected would let the
    /// consumer index at strides the run-time shape may not have. Binding sites, where a
    /// name is bound or checked at run time, do not use this rule.
    pub(crate) fn satisfies(&self, expected: &ArrayLen) -> bool {
        match (self, expected) {
            (_, ArrayLen::Dynamic(None)) => true,
            (found, expected) => found == expected,
        }
    }

    /// Whether two axes an operator aligns combine without a run-time check. A dynamic
    /// axis combines only with the same name on the other side: an anonymous `?` equals
    /// nothing, not even another `?`, because the two are unrelated run-time values.
    pub(crate) fn aligns_with(&self, other: &ArrayLen) -> bool {
        self == other && *self != ArrayLen::Dynamic(None)
    }

    /// Whether the extent is a run-time one, `?` or `?B`.
    pub(crate) fn is_dynamic(&self) -> bool {
        matches!(self, ArrayLen::Dynamic(_))
    }
}

impl ArrayLen {
    /// The extent as a polynomial, for arithmetic. A splice stands for its element count,
    /// which is what it contributes to a product; `?` has no compile-time value.
    pub(crate) fn extent(&self) -> Option<ExtentExpr> {
        match self {
            ArrayLen::Fixed(n) => Some(ExtentExpr::constant(*n as i128)),
            ArrayLen::Param(name) => Some(ExtentExpr::param(name)),
            ArrayLen::Splice(name) => Some(ExtentExpr::count(name)),
            ArrayLen::Expr(expr) => Some(expr.clone()),
            ArrayLen::Dynamic(_) => None,
        }
    }

    /// The axis a computed extent is, `None` for a negative constant, which no axis has.
    pub(crate) fn from_extent(expr: ExtentExpr) -> Option<ArrayLen> {
        if let Some(value) = expr.as_constant() {
            return usize::try_from(value).ok().map(ArrayLen::Fixed);
        }
        if let Some(name) = expr.as_param() {
            return Some(ArrayLen::Param(name.to_string()));
        }
        Some(ArrayLen::Expr(expr))
    }

    /// Whether the extent is known only once the generic it is written in is instantiated.
    pub(crate) fn is_symbolic(&self) -> bool {
        matches!(
            self,
            ArrayLen::Param(_) | ArrayLen::Splice(_) | ArrayLen::Expr(_)
        )
    }
}

/// The element count of a shape, `None` when an axis is `?`.
pub(crate) fn shape_count(shape: &[TensorAxis]) -> Option<ExtentExpr> {
    shape
        .iter()
        .try_fold(ExtentExpr::constant(1), |count, axis| {
            count.checked_mul(&axis.extent.extent()?).ok()
        })
}

impl fmt::Display for ArrayLen {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ArrayLen::Fixed(n) => write!(f, "{}", n),
            ArrayLen::Param(name) => write!(f, "{}", name),
            ArrayLen::Dynamic(None) => write!(f, "?"),
            ArrayLen::Dynamic(Some(name)) => write!(f, "?{}", name),
            ArrayLen::Splice(name) => write!(f, "..{}", name),
            ArrayLen::Expr(expr) => write!(f, "{}", expr),
        }
    }
}

/// One axis of a tensor shape: its extent, plus the optional dimension name written
/// before it (`Tensor<f32, [batch: 32, embed: 768]>`).
///
/// A name is part of the type but does not make a named shape a different type from an
/// unnamed one: [`TensorAxis::agrees_with`] compares names only where both sides carry
/// one. Derived equality is structural and therefore stricter than that, so shape
/// comparisons go through `agrees_with` rather than `==`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorAxis {
    pub name: Option<std::string::String>,
    pub extent: ArrayLen,
}

impl TensorAxis {
    /// The same axis at a different extent, keeping the name: a sub-range of `height`
    /// is still `height`.
    pub(crate) fn with_extent(&self, extent: ArrayLen) -> Self {
        TensorAxis {
            name: self.name.clone(),
            extent,
        }
    }

    /// Whether two axes at the same position denote the same axis: their extents agree,
    /// and their names match where both supply one. A named axis and an unnamed one are
    /// interchangeable, so an annotation may name axes a constructor's type does not, and
    /// an expected `?` extent accepts any extent. `self` is the found axis and
    /// `other` the expected one: the `?` rule reads in that direction only.
    pub(crate) fn agrees_with(&self, other: &TensorAxis) -> bool {
        self.extent.satisfies(&other.extent) && self.names_agree_with(other)
    }

    /// Whether the two names may sit at the same position, ignoring the extents.
    pub(crate) fn names_agree_with(&self, other: &TensorAxis) -> bool {
        match (&self.name, &other.name) {
            (Some(a), Some(b)) => a == b,
            _ => true,
        }
    }
}

impl fmt::Display for TensorAxis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.name {
            Some(name) => write!(f, "{}: {}", name, self.extent),
            None => write!(f, "{}", self.extent),
        }
    }
}

/// Whether a found shape satisfies an expected one: equal rank, and every axis agreeing.
/// A splice agrees only with the same splice, so two shapes over one shape parameter
/// agree exactly when they are written alike.
pub(crate) fn shapes_agree(a: &[TensorAxis], b: &[TensorAxis]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.agrees_with(y))
}

/// The shape parameter a shape splices in, when it has one: such a shape has no rank
/// until the parameter is substituted.
pub(crate) fn spliced_param(shape: &[TensorAxis]) -> Option<&str> {
    shape.iter().find_map(|axis| match &axis.extent {
        ArrayLen::Splice(name) => Some(name.as_str()),
        _ => None,
    })
}

/// The argument a shape parameter takes for `shape`. A lone unnamed splice `[..S]` is the
/// caller's own parameter passed on, spelled `Type::Generic` as every parameter standing
/// for itself is, so an instance over it is the template it names.
pub(crate) fn shape_argument(shape: Vec<TensorAxis>) -> Type {
    match shape.as_slice() {
        [
            TensorAxis {
                name: None,
                extent: ArrayLen::Splice(own),
            },
        ] => Type::Generic(own.clone()),
        _ => Type::Shape(shape),
    }
}

/// Write a shape as its bracketed list, `[2, ..S]`.
fn write_shape(f: &mut fmt::Formatter<'_>, shape: &[TensorAxis]) -> fmt::Result {
    write!(f, "[")?;
    for (i, axis) in shape.iter().enumerate() {
        if i > 0 {
            write!(f, ", ")?;
        }
        write!(f, "{}", axis)?;
    }
    write!(f, "]")
}

/// Type representation for semantic analysis
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type {
    // Signed integers (ordered by bit width)
    I8,
    I16,
    I32,
    I64,
    // Unsigned integers (ordered by bit width)
    U8,
    U16,
    U32,
    U64,
    // The OCP 8-bit floats. Narrow scalar contract: binding, `Copy`, `==` / `!=` and `as`,
    // nothing else.
    F8E4M3,
    F8E5M2,
    // Half-precision floating point, with the full scalar surface `f32` has.
    F16,
    BF16,
    // Floating point
    F32,
    F64,
    // Other types
    Bool,
    /// A single Unicode scalar value. 32-bit, `Copy`, ordered, and
    /// `as`-castable to/from integer types. Does not participate in arithmetic.
    Char,
    String,
    Void,
    /// A callable value. `mode` is the call trait: for a closure, the strongest use its
    /// body makes of a capture; for a written function type, the weakest trait a value
    /// must have to be passed in.
    Function {
        params: Vec<Type>,
        ret: Box<Type>,
        mode: FunctionMode,
    },
    /// User-defined struct type, identified by name (nominal typing).
    Struct(std::string::String),
    /// User-defined enum type, identified by name (nominal typing). A tagged
    /// union of variants; it is `Copy` exactly when every payload is.
    Enum(std::string::String),
    /// User-defined newtype, identified by name (nominal typing). A distinct
    /// wrapper over an inner type, not interchangeable with it, and `Copy` exactly when
    /// the inner type is. The inner type is looked up in the checker's newtype table
    /// rather than embedded here.
    Newtype(std::string::String),
    /// Borrow `&T` / `&mut T`: a non-owning reference to `inner`.
    /// References are `Copy` and never move the borrowed value. `mutable`
    /// distinguishes a write-capable `&mut T` from a read-only `&T`.
    Reference {
        inner: Box<Type>,
        mutable: bool,
    },
    /// Fixed-size array `[T; N]`: `size` elements of `element`. Two array
    /// types are compatible only when their element types match and their sizes
    /// are equal: length is part of the type.
    Array {
        element: Box<Type>,
        size: ArrayLen,
    },
    /// Unsized slice `[T]`: a contiguous run of `T` whose length is a runtime
    /// value rather than part of the type. It is **unsized**, so like
    /// [`Type::DynObject`] it only ever appears as the referent of a [`Type::Reference`]
    /// (`&[T]` / `&mut [T]`), and a bare `[T]` annotation is rejected during type
    /// resolution. Two slice types are compatible when their element types are.
    Slice(Box<Type>),
    /// A monomorphization-internal const generic *argument* value: the concrete
    /// value bound to a `const N: T` parameter, used only inside the type-argument
    /// substitution and instance mangling. Never appears in a real value/annotation
    /// position and never reaches the HIR (the backend re-derives lengths from the AST).
    ConstValue(u64),
    /// An extent parameter's argument computed from the caller's own size parameters: the
    /// `M * 2` that `N` binds to when `func f<M>(x: Tensor<f32, [M, 2]>)` passes
    /// `x.flatten()` on. Like [`Type::ConstValue`] it lives only in substitutions and
    /// instance names.
    Extent(ExtentExpr),
    /// A shape parameter's argument, the shape it stands for: the `[2, 3]` of
    /// `Dense<[2, 3]>`, or `[..S, N]` passed on inside another template. Like
    /// [`Type::ConstValue`] it lives only in substitutions and instance names. A shape
    /// parameter in scope is also a value of this type, `[..S]`, read only through
    /// `S.rank()` and `S.count()`.
    Shape(Vec<TensorAxis>),
    /// Anonymous tuple `(T1, T2, ...)`: a positionally-indexed, heterogeneous
    /// aggregate. Two tuple types are compatible only when they have the same arity
    /// and each element type matches. Always has at least two elements.
    Tuple(Vec<Type>),
    /// A dynamic-dispatch trait object `dyn Trait`, identified by trait name.
    /// It is **unsized**, so it only ever appears as the referent of a [`Type::Reference`]
    /// (`&dyn Trait` / `&mut dyn Trait`); a bare `dyn Trait` is rejected during type
    /// resolution. The trait must be object-safe. The list is what the `Trait<Assoc = T>`
    /// form bound each associated type to, sorted by name, and empty for a trait that
    /// declares none. Two trait objects are compatible only when they name the same trait
    /// and bind its associated types alike.
    DynObject(std::string::String, Vec<(std::string::String, Type)>),
    /// The position `thread_id` or `block_id` names inside a `@kernel` body, read whole:
    /// three `u64` fields, `.x`, `.y` and `.z`. It is `Copy` and goes wherever a value goes,
    /// but no annotation can name it.
    GridPosition,
    /// An unresolved generic type parameter `T` inside a generic function body.
    /// It is nominal (`Generic("T")` is compatible only with itself) and supports no
    /// concrete operations (arithmetic, field access, …), which is exactly what a
    /// type parameter with no trait bounds soundly permits. It never escapes a generic
    /// template: monomorphization substitutes each `Generic` with a concrete type, so a
    /// `Generic` never reaches the HIR.
    Generic(std::string::String),
    /// Statically shaped tensor `Tensor<T, [d0, d1, ...]>`. Every extent is part of
    /// the type, so `Tensor<f32, [2, 2]>` and `Tensor<f32, [3, 3]>` are distinct and an
    /// empty `shape` is the rank-0 scalar tensor. A tensor owns its buffer, so it is
    /// never `Copy`: assignment and argument passing move it. An extent is symbolic
    /// (`ArrayLen::Param` or `ArrayLen::Expr`) inside a generic definition and concrete
    /// everywhere else.
    Tensor {
        element: Box<Type>,
        shape: Vec<TensorAxis>,
    },
    /// A heap-backed standard collection: `Vec<T>`, `HashMap<K, V>`, `BTreeMap<K, V>`,
    /// or the growable text buffer `StringBuilder`. These are library types rather than
    /// language primitives, but the compiler knows them by name because the language has
    /// no allocator surface to build them from. They own a heap buffer, so they are never
    /// `Copy`: assignment moves, and the buffer is freed when the owner leaves scope.
    Collection {
        kind: CollectionKind,
        args: Vec<Type>,
    },
    Unknown,
}

/// Which standard collection a [`Type::Collection`] denotes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CollectionKind {
    /// Growable contiguous array `Vec<T>`: the dynamic counterpart to `[T; N]`.
    Vec,
    /// Average-O(1) hash map `HashMap<K, V>`; keys are `Hashable + PartialEq`.
    HashMap,
    /// Key-ordered map `BTreeMap<K, V>`; keys are `Comparable` (a total order).
    BTreeMap,
    /// Growable UTF-8 text buffer `StringBuilder`: the mutable counterpart to the
    /// immutable `string`. It takes no type arguments, so its bare name is already a
    /// complete type.
    StringBuilder,
}

impl CollectionKind {
    /// The collection's surface name, as written in a type annotation.
    pub(crate) fn name(self) -> &'static str {
        match self {
            CollectionKind::Vec => "Vec",
            CollectionKind::HashMap => "HashMap",
            CollectionKind::BTreeMap => "BTreeMap",
            CollectionKind::StringBuilder => "StringBuilder",
        }
    }

    /// The collection named by `name`, or `None` when the name is not a
    /// compiler-known collection.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        match name {
            "Vec" => Some(CollectionKind::Vec),
            "HashMap" => Some(CollectionKind::HashMap),
            "BTreeMap" => Some(CollectionKind::BTreeMap),
            "StringBuilder" => Some(CollectionKind::StringBuilder),
            _ => None,
        }
    }

    /// How many type arguments the collection takes.
    pub(crate) fn arity(self) -> usize {
        match self {
            CollectionKind::StringBuilder => 0,
            CollectionKind::Vec => 1,
            CollectionKind::HashMap | CollectionKind::BTreeMap => 2,
        }
    }
}

impl Type {
    /// Check if this type is compatible with another type
    ///
    /// Type compatibility follows strict typing rules:
    /// - Signed and unsigned integers are NOT compatible (even of same width)
    /// - Different integer widths are NOT compatible
    /// - No implicit conversions allowed
    pub(crate) fn is_compatible_with(&self, other: &Type) -> bool {
        match (self, other) {
            // Exact matches for all primitive types
            (Type::I8, Type::I8)
            | (Type::I16, Type::I16)
            | (Type::I32, Type::I32)
            | (Type::I64, Type::I64)
            | (Type::U8, Type::U8)
            | (Type::U16, Type::U16)
            | (Type::U32, Type::U32)
            | (Type::U64, Type::U64)
            | (Type::F8E4M3, Type::F8E4M3)
            | (Type::F8E5M2, Type::F8E5M2)
            | (Type::F16, Type::F16)
            | (Type::BF16, Type::BF16)
            | (Type::F32, Type::F32)
            | (Type::F64, Type::F64)
            | (Type::Bool, Type::Bool)
            | (Type::Char, Type::Char)
            | (Type::String, Type::String)
            | (Type::GridPosition, Type::GridPosition)
            | (Type::Void, Type::Void) => true,
            // A function returning nothing returns `()`, the empty tuple.
            (Type::Void, Type::Tuple(elements)) | (Type::Tuple(elements), Type::Void) => {
                elements.is_empty()
            }

            // Signatures must match exactly. The mode is the one directional part: a
            // value fits a slot asking for its own call trait or a weaker one (`Fn`
            // where `FnMut` is asked, never the reverse), so `self` is the value.
            (
                Type::Function {
                    params: p1,
                    ret: r1,
                    mode: m1,
                },
                Type::Function {
                    params: p2,
                    ret: r2,
                    mode: m2,
                },
            ) => {
                m1 <= m2
                    && p1.len() == p2.len()
                    && p1
                        .iter()
                        .zip(p2.iter())
                        .all(|(a, b)| a.is_compatible_with(b))
                    && r1.is_compatible_with(r2)
            }

            // Struct, enum, and newtype types match by name (nominal typing). A
            // newtype is deliberately NOT compatible with its inner type.
            (Type::Struct(a), Type::Struct(b)) => a == b,
            (Type::Enum(a), Type::Enum(b)) => a == b,
            (Type::Newtype(a), Type::Newtype(b)) => a == b,

            // A generic type parameter matches only the same parameter by name.
            // Two distinct parameters `T` and `U` are never interchangeable.
            (Type::Generic(a), Type::Generic(b)) => a == b,

            // Trait objects match by trait name (nominal). A `&T` → `&dyn Trait`
            // coercion is NOT expressed here (it depends on the impl table); it is
            // handled explicitly at argument/return/binding sites by the checker.
            (Type::DynObject(a, a_assoc), Type::DynObject(b, b_assoc)) => {
                a == b
                    && a_assoc.len() == b_assoc.len()
                    && a_assoc
                        .iter()
                        .zip(b_assoc)
                        .all(|((x, x_ty), (y, y_ty))| x == y && x_ty.is_compatible_with(y_ty))
            }

            // A const generic argument value matches only the same value. This is
            // a monomorphization-internal marker; it never appears in ordinary positions.
            (Type::ConstValue(a), Type::ConstValue(b)) => a == b,
            (Type::Extent(a), Type::Extent(b)) => a == b,
            (Type::Shape(a), Type::Shape(b)) => shapes_agree(a, b),

            // References match when their referents match and their mutability
            // agrees. There is no implicit `&mut T` → `&T` coercion:
            // the language is explicit over implicit.
            (
                Type::Reference {
                    inner: a,
                    mutable: am,
                },
                Type::Reference {
                    inner: b,
                    mutable: bm,
                },
            ) => am == bm && a.is_compatible_with(b),

            // Arrays match when their element types match and their lengths are equal
            // `[i32; 3]` and `[i32; 4]` are distinct types.
            (
                Type::Array {
                    element: a,
                    size: an,
                },
                Type::Array {
                    element: b,
                    size: bn,
                },
            ) => an == bn && a.is_compatible_with(b),

            // Slices match when their element types match. Unlike an array, the
            // length is not part of the type, so `&[i32]` accepts any run of `i32`.
            (Type::Slice(a), Type::Slice(b)) => a.is_compatible_with(b),

            // Collections match when they are the same kind over the same
            // element/key/value types: `Vec<i32>` and `Vec<i64>` are distinct.
            (Type::Collection { kind: ak, args: aa }, Type::Collection { kind: bk, args: ba }) => {
                ak == bk
                    && aa.len() == ba.len()
                    && aa
                        .iter()
                        .zip(ba.iter())
                        .all(|(x, y)| x.is_compatible_with(y))
            }

            // Tensors match when their element types match and their shapes agree axis
            // for axis: rank and every extent are part of the type, and a dimension name
            // is checked wherever both sides supply one.
            (
                Type::Tensor {
                    element: a,
                    shape: ashape,
                },
                Type::Tensor {
                    element: b,
                    shape: bshape,
                },
            ) => shapes_agree(ashape, bshape) && a.is_compatible_with(b),

            // Tuples match when they have the same arity and each element matches.
            (Type::Tuple(a), Type::Tuple(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.is_compatible_with(y))
            }

            // Unknown type for error recovery
            (Type::Unknown, _) | (_, Type::Unknown) => true,

            _ => false,
        }
    }

    /// The referent of a reference type, or the type itself when it is not a reference.
    /// Used to auto-deref `&T` receivers in method/field resolution.
    pub(crate) fn referent(&self) -> &Type {
        match self {
            Type::Reference { inner, .. } => inner,
            other => other,
        }
    }

    /// The type a built-in operator or a method call reads `self` as. A borrow of a
    /// scalar is read as the scalar, through any number of `&` / `&mut`; a borrow of
    /// anything else collapses to one reference, mutable only if every layer was, since
    /// operators and receivers already accept a single `&T` there.
    pub(crate) fn auto_deref(&self) -> Type {
        let Type::Reference { inner, mutable } = self else {
            return self.clone();
        };
        match inner.auto_deref() {
            Type::Reference {
                inner,
                mutable: inner_mutable,
            } => Type::Reference {
                inner,
                mutable: *mutable && inner_mutable,
            },
            peeled if peeled.is_scalar() => peeled,
            _ => self.clone(),
        }
    }

    /// A number, `bool` or `char`: the values a built-in operator reads in one load.
    pub(crate) fn is_scalar(&self) -> bool {
        self.is_numeric() || self.is_half_float() || self.is_bool() || self.is_char()
    }

    /// `&string`, the one reference type a string literal takes from its context.
    pub(crate) fn is_string_view(&self) -> bool {
        matches!(self, Type::Reference { inner, mutable: false } if matches!(**inner, Type::String))
    }

    /// Normalize a string operand for equality: a `&string` slice and an owned
    /// `string` compare the same UTF-8 bytes, so a single string reference
    /// is peeled to `string`. Other `&T` are left intact; a scalar borrow has already
    /// been read through by [`Type::auto_deref`].
    pub(crate) fn peel_string_ref(&self) -> Type {
        match self {
            Type::Reference { inner, .. } if matches!(**inner, Type::String) => Type::String,
            other => other.clone(),
        }
    }

    pub(crate) fn is_numeric(&self) -> bool {
        matches!(
            self,
            Type::I8
                | Type::I16
                | Type::I32
                | Type::I64
                | Type::U8
                | Type::U16
                | Type::U32
                | Type::U64
                | Type::F32
                | Type::F64
        )
    }

    /// Check if this type can be explicitly cast from `from_type` using `as`.
    pub fn is_valid_cast(&self, from: &Type) -> bool {
        match (from, self) {
            // Integer to integer
            (t1, t2) if t1.is_integer() && t2.is_integer() => true,
            // Integer to float
            (t1, t2) if t1.is_integer() && (t2 == &Type::F32 || t2 == &Type::F64) => true,
            // Float to integer
            (t1, t2) if (t1 == &Type::F32 || t1 == &Type::F64) && t2.is_integer() => true,
            // Float to float
            (t1, t2)
                if (t1 == &Type::F32 || t1 == &Type::F64)
                    && (t2 == &Type::F32 || t2 == &Type::F64) =>
            {
                true
            }
            // Bool to integer
            (Type::Bool, t2) if t2.is_integer() => true,
            // char to/from integer, and char to char. char is not castable
            // to/from float or bool: the only conversions are integer-valued.
            (Type::Char, t2) if t2.is_integer() => true,
            (t1, Type::Char) if t1.is_integer() => true,
            (Type::Char, Type::Char) => true,
            // f16/bf16 half-precision and FP8: `as`-cast to/from any numeric type and to/from
            // each other / themselves. No bool/char/string conversions.
            (t1, t2) if t1.is_narrow_float() && (t2.is_numeric() || t2.is_narrow_float()) => true,
            (t1, t2) if t2.is_narrow_float() && (t1.is_numeric() || t1.is_narrow_float()) => true,
            _ => false,
        }
    }

    /// Whether this is a signed or unsigned integer type, of any width.
    pub fn is_integer(&self) -> bool {
        matches!(
            self,
            Type::I8
                | Type::I16
                | Type::I32
                | Type::I64
                | Type::U8
                | Type::U16
                | Type::U32
                | Type::U64
        )
    }

    /// Check if this is a signed integer type
    pub fn is_signed_int(&self) -> bool {
        matches!(self, Type::I8 | Type::I16 | Type::I32 | Type::I64)
    }

    /// Check if this is an unsigned integer type
    pub fn is_unsigned_int(&self) -> bool {
        matches!(self, Type::U8 | Type::U16 | Type::U32 | Type::U64)
    }

    /// Check if this is a full-precision floating-point type (`f32`/`f64`).
    ///
    /// Deliberately excludes `f16`/`bf16`: they share the scalar surface but not every
    /// float path (a gradient, string interpolation), so each site that admits them
    /// names `Type::is_half_float` as well.
    pub fn is_float(&self) -> bool {
        matches!(self, Type::F32 | Type::F64)
    }

    /// Whether an abstract type parameter appears anywhere in this type.
    ///
    /// A position that is re-validated once per instantiation (a `@derive(Copy)`
    /// field of a generic struct) cannot ask
    /// [`TypeChecker::is_type_copy`] about a type still carrying a `T`, because that
    /// answers `false` for every instantiation at once. Such a site defers on this
    /// predicate and lets the construction site's concrete argument answer instead.
    pub(crate) fn mentions_generic(&self) -> bool {
        match self {
            Type::Generic(_) => true,
            Type::Reference { inner, .. } | Type::Slice(inner) => inner.mentions_generic(),
            Type::Array { element, .. } => element.mentions_generic(),
            Type::Tuple(elements) => elements.iter().any(Type::mentions_generic),
            Type::Function { params, ret, .. } => {
                params.iter().any(Type::mentions_generic) || ret.mentions_generic()
            }
            Type::Collection { args, .. } => args.iter().any(Type::mentions_generic),
            _ => false,
        }
    }

    /// Check if this is a half-precision floating-point type (`f16`/`bf16`).
    pub(crate) fn is_half_float(&self) -> bool {
        matches!(self, Type::F16 | Type::BF16)
    }

    /// Whether this is an FP8 type, which has storage, `==` / `!=` and `as`, and nothing else.
    pub(crate) fn is_fp8(&self) -> bool {
        matches!(self, Type::F8E4M3 | Type::F8E5M2)
    }

    /// The FP8 type this value is, or a tensor of: the operand an FP8 refusal names. A
    /// borrow is read through.
    pub(crate) fn fp8_operand(&self) -> Option<&Type> {
        match self.referent() {
            ty if ty.is_fp8() => Some(ty),
            Type::Tensor { element, .. } if element.is_fp8() => Some(element),
            _ => None,
        }
    }

    /// A half-precision or FP8 float: the floats whose `as` conversions are not the
    /// `f32` / `f64` pair's.
    fn is_narrow_float(&self) -> bool {
        self.is_half_float() || self.is_fp8()
    }

    pub(crate) fn is_bool(&self) -> bool {
        matches!(self, Type::Bool)
    }

    pub(crate) fn is_char(&self) -> bool {
        matches!(self, Type::Char)
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::I8 => write!(f, "i8"),
            Type::I16 => write!(f, "i16"),
            Type::I32 => write!(f, "i32"),
            Type::I64 => write!(f, "i64"),
            Type::U8 => write!(f, "u8"),
            Type::U16 => write!(f, "u16"),
            Type::U32 => write!(f, "u32"),
            Type::U64 => write!(f, "u64"),
            Type::F8E4M3 => write!(f, "f8e4m3"),
            Type::F8E5M2 => write!(f, "f8e5m2"),
            Type::F16 => write!(f, "f16"),
            Type::BF16 => write!(f, "bf16"),
            Type::F32 => write!(f, "f32"),
            Type::F64 => write!(f, "f64"),
            Type::Bool => write!(f, "bool"),
            Type::Char => write!(f, "char"),
            Type::String => write!(f, "string"),
            Type::Void => write!(f, "void"),
            Type::Unknown => write!(f, "<error>"),
            Type::Struct(name) | Type::Enum(name) => write_nominal(f, name),
            Type::Newtype(name) => write!(f, "{}", name),
            Type::Generic(name) => write!(f, "{}", name),
            Type::DynObject(name, assoc) => {
                write!(f, "dyn {}", name)?;
                for (i, (assoc_name, ty)) in assoc.iter().enumerate() {
                    let open = if i == 0 { "<" } else { ", " };
                    write!(f, "{open}{assoc_name} = {ty}")?;
                }
                if assoc.is_empty() {
                    Ok(())
                } else {
                    write!(f, ">")
                }
            }
            Type::GridPosition => write!(f, "grid position"),
            Type::Reference { inner, mutable } => {
                if *mutable {
                    write!(f, "&mut {}", inner)
                } else {
                    write!(f, "&{}", inner)
                }
            }
            Type::Array { element, size } => write!(f, "[{}; {}]", element, size),
            Type::Slice(element) => write!(f, "[{}]", element),
            Type::Tensor { element, shape } => {
                write!(f, "Tensor<{}, ", element)?;
                write_shape(f, shape)?;
                write!(f, ">")
            }
            Type::ConstValue(v) => write!(f, "{}", v),
            Type::Extent(extent) => write!(f, "{}", extent),
            Type::Shape(shape) => write_shape(f, shape),
            Type::Tuple(elements) => {
                write!(f, "(")?;
                for (i, el) in elements.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", el)?;
                }
                write!(f, ")")
            }
            Type::Function { params, ret, mode } => {
                match mode {
                    FunctionMode::Shared => {}
                    FunctionMode::Mut => write!(f, "mut ")?,
                    FunctionMode::Once => write!(f, "once ")?,
                }
                write!(f, "fn(")?;
                for (i, param) in params.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", param)?;
                }
                write!(f, ") -> {}", ret)
            }
            Type::Collection { kind, args } => {
                write!(f, "{}", kind.name())?;
                // A nullary collection's bare name is the whole type; `StringBuilder<>` is not
                // something a program could have written.
                if args.is_empty() {
                    return Ok(());
                }
                write!(f, "<")?;
                for (i, arg) in args.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", arg)?;
                }
                write!(f, ">")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_compatibility() {
        assert!(Type::I32.is_compatible_with(&Type::I32));
        assert!(Type::Bool.is_compatible_with(&Type::Bool));
        assert!(!Type::I32.is_compatible_with(&Type::Bool));
        assert!(!Type::F64.is_compatible_with(&Type::I32));
    }

    #[test]
    fn type_predicates() {
        assert!(Type::I32.is_numeric());
        assert!(Type::F64.is_numeric());
        assert!(!Type::Bool.is_numeric());

        assert!(Type::I32.is_integer());
        assert!(!Type::F64.is_integer());

        assert!(Type::Bool.is_bool());
        assert!(!Type::I32.is_bool());
    }

    #[test]
    fn extended_type_compatibility() {
        // Each integer width is compatible with itself
        assert!(Type::I8.is_compatible_with(&Type::I8));
        assert!(Type::I16.is_compatible_with(&Type::I16));
        assert!(Type::U8.is_compatible_with(&Type::U8));
        assert!(Type::U16.is_compatible_with(&Type::U16));
        assert!(Type::U32.is_compatible_with(&Type::U32));
        assert!(Type::U64.is_compatible_with(&Type::U64));

        // Signed and unsigned of same width should NOT be compatible
        assert!(!Type::I8.is_compatible_with(&Type::U8));
        assert!(!Type::I16.is_compatible_with(&Type::U16));
        assert!(!Type::I32.is_compatible_with(&Type::U32));
        assert!(!Type::I64.is_compatible_with(&Type::U64));

        // Different widths should NOT be compatible (even same signedness)
        assert!(!Type::I8.is_compatible_with(&Type::I16));
        assert!(!Type::I16.is_compatible_with(&Type::I32));
        assert!(!Type::I32.is_compatible_with(&Type::I64));
        assert!(!Type::U8.is_compatible_with(&Type::U16));
        assert!(!Type::U16.is_compatible_with(&Type::U32));
        assert!(!Type::U32.is_compatible_with(&Type::U64));

        // Integers should NOT be compatible with floats
        assert!(!Type::I8.is_compatible_with(&Type::F32));
        assert!(!Type::U32.is_compatible_with(&Type::F64));

        // Integers should NOT be compatible with bool
        assert!(!Type::I16.is_compatible_with(&Type::Bool));
        assert!(!Type::U64.is_compatible_with(&Type::Bool));
    }

    #[test]
    fn extended_type_predicates() {
        // Test is_numeric for all integer types
        assert!(Type::I8.is_numeric());
        assert!(Type::I16.is_numeric());
        assert!(Type::I32.is_numeric());
        assert!(Type::I64.is_numeric());
        assert!(Type::U8.is_numeric());
        assert!(Type::U16.is_numeric());
        assert!(Type::U32.is_numeric());
        assert!(Type::U64.is_numeric());
        assert!(Type::F32.is_numeric());
        assert!(Type::F64.is_numeric());
        assert!(!Type::Bool.is_numeric());
        assert!(!Type::Void.is_numeric());

        // Test is_integer for all integer types
        assert!(Type::I8.is_integer());
        assert!(Type::I16.is_integer());
        assert!(Type::I32.is_integer());
        assert!(Type::I64.is_integer());
        assert!(Type::U8.is_integer());
        assert!(Type::U16.is_integer());
        assert!(Type::U32.is_integer());
        assert!(Type::U64.is_integer());
        assert!(!Type::F32.is_integer());
        assert!(!Type::F64.is_integer());
        assert!(!Type::Bool.is_integer());

        // Test is_signed_int
        assert!(Type::I8.is_signed_int());
        assert!(Type::I16.is_signed_int());
        assert!(Type::I32.is_signed_int());
        assert!(Type::I64.is_signed_int());
        assert!(!Type::U8.is_signed_int());
        assert!(!Type::U16.is_signed_int());
        assert!(!Type::U32.is_signed_int());
        assert!(!Type::U64.is_signed_int());
        assert!(!Type::F32.is_signed_int());
        assert!(!Type::Bool.is_signed_int());

        // Test is_unsigned_int
        assert!(!Type::I8.is_unsigned_int());
        assert!(!Type::I16.is_unsigned_int());
        assert!(!Type::I32.is_unsigned_int());
        assert!(!Type::I64.is_unsigned_int());
        assert!(Type::U8.is_unsigned_int());
        assert!(Type::U16.is_unsigned_int());
        assert!(Type::U32.is_unsigned_int());
        assert!(Type::U64.is_unsigned_int());
        assert!(!Type::F32.is_unsigned_int());
        assert!(!Type::Bool.is_unsigned_int());

        // Test is_float
        assert!(!Type::I32.is_float());
        assert!(!Type::U32.is_float());
        assert!(Type::F32.is_float());
        assert!(Type::F64.is_float());
        assert!(!Type::Bool.is_float());
    }

    #[test]
    fn function_type_compatibility() {
        let func1 = Type::Function {
            params: vec![Type::I32, Type::Bool],
            ret: Box::new(Type::I32),
            mode: FunctionMode::Shared,
        };

        let func2 = Type::Function {
            params: vec![Type::I32, Type::Bool],
            ret: Box::new(Type::I32),
            mode: FunctionMode::Shared,
        };

        let func3 = Type::Function {
            params: vec![Type::I32],
            ret: Box::new(Type::I32),
            mode: FunctionMode::Shared,
        };

        assert!(func1.is_compatible_with(&func2));
        assert!(!func1.is_compatible_with(&func3));
    }

    #[test]
    fn a_function_value_fits_a_mode_at_or_above_its_own() {
        let with_mode = |mode| Type::Function {
            params: vec![Type::I32],
            ret: Box::new(Type::I32),
            mode,
        };
        let (shared, mutable, once) = (
            with_mode(FunctionMode::Shared),
            with_mode(FunctionMode::Mut),
            with_mode(FunctionMode::Once),
        );
        assert!(shared.is_compatible_with(&mutable));
        assert!(shared.is_compatible_with(&once));
        assert!(mutable.is_compatible_with(&once));
        assert!(!mutable.is_compatible_with(&shared));
        assert!(!once.is_compatible_with(&mutable));
        assert_eq!(mutable.to_string(), "mut fn(i32) -> i32");
    }

    #[test]
    fn string_type_compatibility() {
        // String type should only be compatible with itself
        assert!(Type::String.is_compatible_with(&Type::String));

        // String should NOT be compatible with other types
        assert!(!Type::String.is_compatible_with(&Type::I32));
        assert!(!Type::String.is_compatible_with(&Type::Bool));
        assert!(!Type::String.is_compatible_with(&Type::F64));
        assert!(!Type::String.is_compatible_with(&Type::Void));

        // Other types should NOT be compatible with String
        assert!(!Type::I32.is_compatible_with(&Type::String));
        assert!(!Type::Bool.is_compatible_with(&Type::String));
    }

    fn ref_to(inner: Type) -> Type {
        Type::Reference {
            inner: Box::new(inner),
            mutable: false,
        }
    }

    fn mut_ref_to(inner: Type) -> Type {
        Type::Reference {
            inner: Box::new(inner),
            mutable: true,
        }
    }

    #[test]
    fn reference_type_compatibility_and_display() {
        let ref_str = ref_to(Type::String);
        let ref_str2 = ref_to(Type::String);
        let ref_i32 = ref_to(Type::I32);

        // References match iff their referents match.
        assert!(ref_str.is_compatible_with(&ref_str2));
        assert!(!ref_str.is_compatible_with(&ref_i32));
        // A reference is not compatible with the bare referent type.
        assert!(!ref_str.is_compatible_with(&Type::String));

        assert_eq!(ref_str.to_string(), "&string");
        assert_eq!(ref_i32.to_string(), "&i32");

        // `referent` peels exactly one layer; a non-reference is returned unchanged.
        assert_eq!(ref_str.referent(), &Type::String);
        assert_eq!(Type::I32.referent(), &Type::I32);
    }

    #[test]
    fn mutable_and_immutable_references_are_distinct() {
        // `&mut T` and `&T` are distinct types: no implicit coercion.
        let mut_ref = mut_ref_to(Type::I32);
        let imm_ref = ref_to(Type::I32);
        assert!(!mut_ref.is_compatible_with(&imm_ref));
        assert!(!imm_ref.is_compatible_with(&mut_ref));
        assert!(mut_ref.is_compatible_with(&mut_ref_to(Type::I32)));
        assert_eq!(mut_ref.to_string(), "&mut i32");
    }

    #[test]
    fn peel_string_ref_normalizes_string_slice_only() {
        // `&string` (a string slice) and owned `string` are equality-comparable.
        let ref_str = ref_to(Type::String);
        assert_eq!(ref_str.peel_string_ref(), Type::String);
        assert_eq!(Type::String.peel_string_ref(), Type::String);
        // After peeling, a slice and an owned string compare compatible either way.
        assert!(
            ref_str
                .peel_string_ref()
                .is_compatible_with(&Type::String.peel_string_ref())
        );

        // Non-string references are left intact; `auto_deref` is what reads a scalar.
        let ref_i32 = ref_to(Type::I32);
        assert_eq!(ref_i32.peel_string_ref(), ref_i32);
        assert!(
            !ref_i32
                .peel_string_ref()
                .is_compatible_with(&Type::I32.peel_string_ref())
        );
    }

    #[test]
    fn auto_deref_reads_scalars_and_collapses_other_borrows() {
        assert_eq!(ref_to(Type::I32).auto_deref(), Type::I32);
        assert_eq!(mut_ref_to(ref_to(Type::Char)).auto_deref(), Type::Char);
        assert_eq!(Type::F64.auto_deref(), Type::F64);
        let point = Type::Struct("P".to_string());
        assert_eq!(ref_to(point.clone()).auto_deref(), ref_to(point.clone()));
        assert_eq!(
            mut_ref_to(mut_ref_to(point.clone())).auto_deref(),
            mut_ref_to(point.clone())
        );
        // A `&mut` behind a shared borrow is not writable through it.
        assert_eq!(
            ref_to(mut_ref_to(point.clone())).auto_deref(),
            ref_to(point)
        );
    }

    #[test]
    fn char_type_compatibility_cast_and_display() {
        // `char` is its own type, Copy, ordered, and castable to/from integers only.
        assert!(Type::Char.is_compatible_with(&Type::Char));
        assert!(!Type::Char.is_compatible_with(&Type::I32));
        assert!(!Type::Char.is_compatible_with(&Type::String));
        assert!(Type::Char.is_char());
        assert!(!Type::I32.is_char());
        assert_eq!(Type::Char.to_string(), "char");

        // char is not numeric (no arithmetic) but is not an integer/float/bool either.
        assert!(!Type::Char.is_numeric());
        assert!(!Type::Char.is_integer());

        // Valid casts: char <-> integer, char -> char.
        assert!(Type::I32.is_valid_cast(&Type::Char)); // char as i32
        assert!(Type::U8.is_valid_cast(&Type::Char)); // char as u8
        assert!(Type::Char.is_valid_cast(&Type::I32)); // i32 as char
        assert!(Type::Char.is_valid_cast(&Type::U8)); // u8  as char
        assert!(Type::Char.is_valid_cast(&Type::Char));

        // Invalid casts: char <-> float / bool.
        assert!(!Type::F64.is_valid_cast(&Type::Char));
        assert!(!Type::Char.is_valid_cast(&Type::F64));
        assert!(!Type::Bool.is_valid_cast(&Type::Char));
        assert!(!Type::Char.is_valid_cast(&Type::Bool));
    }

    #[test]
    fn half_float_type_compatibility_cast_and_display() {
        // `f16`/`bf16` are their own distinct types, Copy, with a narrow contract.
        assert!(Type::F16.is_compatible_with(&Type::F16));
        assert!(Type::BF16.is_compatible_with(&Type::BF16));
        // f16 and bf16 are distinct, and neither is compatible with f32/f64.
        assert!(!Type::F16.is_compatible_with(&Type::BF16));
        assert!(!Type::F16.is_compatible_with(&Type::F32));
        assert!(!Type::BF16.is_compatible_with(&Type::F64));

        assert_eq!(Type::F16.to_string(), "f16");
        assert_eq!(Type::BF16.to_string(), "bf16");

        // Half-precision is neither numeric (no arithmetic) nor full-precision float.
        assert!(Type::F16.is_half_float());
        assert!(Type::BF16.is_half_float());
        assert!(!Type::F16.is_numeric());
        assert!(!Type::F16.is_float());
        assert!(!Type::F32.is_half_float());

        // Valid casts: half <-> any numeric type, half <-> half, half -> self.
        assert!(Type::F32.is_valid_cast(&Type::F16)); // f16 as f32
        assert!(Type::F16.is_valid_cast(&Type::F32)); // f32 as f16
        assert!(Type::I32.is_valid_cast(&Type::F16)); // f16 as i32
        assert!(Type::F16.is_valid_cast(&Type::U8)); // u8  as f16
        assert!(Type::BF16.is_valid_cast(&Type::F16)); // f16 as bf16
        assert!(Type::F16.is_valid_cast(&Type::F16));

        // Invalid casts: half <-> bool / char / string.
        assert!(!Type::Bool.is_valid_cast(&Type::F16));
        assert!(!Type::F16.is_valid_cast(&Type::Bool));
        assert!(!Type::Char.is_valid_cast(&Type::F16));
        assert!(!Type::F16.is_valid_cast(&Type::Char));
    }

    #[test]
    fn tuple_type_compatibility_and_display() {
        // Tuples match on equal arity with each element matching.
        let a = Type::Tuple(vec![Type::I32, Type::Bool]);
        let b = Type::Tuple(vec![Type::I32, Type::Bool]);
        let diff_elem = Type::Tuple(vec![Type::I32, Type::I32]);
        let diff_arity = Type::Tuple(vec![Type::I32, Type::Bool, Type::I32]);

        assert!(a.is_compatible_with(&b));
        assert!(!a.is_compatible_with(&diff_elem));
        assert!(!a.is_compatible_with(&diff_arity));
        // A tuple is not compatible with a bare element type.
        assert!(!a.is_compatible_with(&Type::I32));

        assert_eq!(a.to_string(), "(i32, bool)");
        assert_eq!(
            Type::Tuple(vec![Type::F64, Type::Char, Type::U8]).to_string(),
            "(f64, char, u8)"
        );
        // Nested tuple display.
        let nested = Type::Tuple(vec![Type::Tuple(vec![Type::I32, Type::I32]), Type::Bool]);
        assert_eq!(nested.to_string(), "((i32, i32), bool)");
    }

    #[test]
    fn string_type_predicates() {
        // String is NOT numeric, integer, float, or bool
        assert!(!Type::String.is_numeric());
        assert!(!Type::String.is_integer());
        assert!(!Type::String.is_float());
        assert!(!Type::String.is_bool());
        assert!(!Type::String.is_signed_int());
        assert!(!Type::String.is_unsigned_int());
    }

    #[test]
    fn an_anonymous_extent_accepts_any_extent_and_a_name_only_its_own() {
        let anonymous = ArrayLen::Dynamic(None);
        let named = ArrayLen::Dynamic(Some("B".to_string()));
        assert!(ArrayLen::Fixed(3).satisfies(&anonymous));
        assert!(named.satisfies(&anonymous));
        assert!(named.satisfies(&named));
        assert!(!anonymous.satisfies(&named));
        assert!(!ArrayLen::Fixed(3).satisfies(&named));
        assert!(!named.satisfies(&ArrayLen::Fixed(3)));
        assert!(!anonymous.satisfies(&ArrayLen::Fixed(3)));
    }

    #[test]
    fn a_dynamic_axis_aligns_only_with_the_same_name() {
        let anonymous = ArrayLen::Dynamic(None);
        let named = ArrayLen::Dynamic(Some("B".to_string()));
        assert!(named.aligns_with(&named));
        assert!(!anonymous.aligns_with(&anonymous));
        assert!(!named.aligns_with(&ArrayLen::Dynamic(Some("C".to_string()))));
        assert!(!named.aligns_with(&ArrayLen::Fixed(1)));
        assert!(ArrayLen::Fixed(4).aligns_with(&ArrayLen::Fixed(4)));
    }

    #[test]
    fn a_dynamic_extent_displays_as_its_written_name() {
        assert_eq!(ArrayLen::Dynamic(None).to_string(), "?");
        assert_eq!(ArrayLen::Dynamic(Some("B".to_string())).to_string(), "?B");
    }
}
