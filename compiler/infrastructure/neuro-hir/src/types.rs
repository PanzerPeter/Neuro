use std::fmt;

/// A shape whose every axis is static, from the extents alone.
pub fn static_shape(extents: &[usize]) -> Vec<Option<usize>> {
    extents.iter().copied().map(Some).collect()
}

/// How one tensor extent is spelled: its value, or `?` when it is dynamic.
pub fn extent_display(extent: &Option<usize>) -> String {
    match extent {
        Some(value) => value.to_string(),
        None => "?".to_string(),
    }
}

/// The dimension names of a tensor shape, one entry per axis.
///
/// Two tensor types are the same type whether or not they name their axes: the language
/// checks a name only where both sides supply one, and the frontend has already applied
/// that rule by the time any HIR consumer compares two types. Derived equality would be
/// stricter than the language's, so this wrapper is deliberately equal to every other
/// wrapper and the names ride along without changing type identity.
#[derive(Debug, Clone, Default, Eq)]
pub struct AxisNames(pub Vec<Option<String>>);

impl AxisNames {
    /// The axis `name` sits at, or `None` when the shape declares no such name.
    pub fn position_of(&self, name: &str) -> Option<usize> {
        self.0.iter().position(|n| n.as_deref() == Some(name))
    }

    /// Every name the shape declares, in axis order, for a diagnostic that lists them.
    pub fn declared(&self) -> Vec<String> {
        self.0.iter().flatten().cloned().collect()
    }
}

impl PartialEq for AxisNames {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// A fully resolved Neuro type as it appears in the HIR.
///
/// Unlike the surface [`ast_types::Type`], a `HirType` is the *result* of type
/// checking: every named annotation has been resolved to a concrete type and
/// there is deliberately no `Unknown` / error-recovery variant. A program that
/// reaches the HIR has type-checked successfully, so the HIR contract is
/// allowed to assume well-typedness.
///
/// The variant set mirrors the resolved types the semantic analyzer produces.
/// There is no generic variant: `hir-lowering` monomorphizes every template into
/// concrete items, so a backend only ever sees concrete types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HirType {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    /// The OCP 8-bit floats: storage and conversion only, no arithmetic. `F8E4M3` is the
    /// finite variant (no infinity, one NaN pattern).
    F8E4M3,
    F8E5M2,
    /// Half-precision floats, each operation rounded to the operand type.
    F16,
    BF16,
    F32,
    F64,
    Bool,
    /// A single Unicode scalar value.
    Char,
    String,
    /// The unit / no-value type; the resolved type of statements and of
    /// functions with no declared return type.
    Void,
    /// A user-defined struct, identified by name (nominal typing).
    Struct(String),
    /// A user-defined enum, identified by name (nominal typing). A tagged
    /// union; its variant layout lives on the [`crate::HirEnum`] item.
    Enum(String),
    /// A user-defined newtype: a distinct nominal wrapper carrying its
    /// resolved `inner` type. The wrapper is transparent at runtime, so backends
    /// erase it to `inner`; it stays distinct only in the type system.
    Newtype {
        name: String,
        inner: Box<HirType>,
    },
    /// A dynamic-dispatch trait object `dyn Trait`, identified by trait name, with what
    /// its `Trait<Assoc = T>` form binds each associated type to (sorted by name, empty
    /// without the form). Unsized: it appears only as the referent of a
    /// [`HirType::Reference`], which backends lower to a `(data pointer, vtable pointer)`
    /// fat pointer; the bindings type calls through it and change no layout.
    DynObject(String, Vec<(String, HirType)>),
    /// Borrow `&T` / `&mut T`. `mutable` distinguishes a
    /// write-capable `&mut T` from a read-only `&T`.
    Reference {
        inner: Box<HirType>,
        mutable: bool,
    },
    /// Fixed-size array `[T; N]`: `size` elements of `element`.
    Array {
        element: Box<HirType>,
        size: usize,
    },
    /// Unsized slice `[T]`: a contiguous run of `T` whose length is a runtime
    /// value. Like [`HirType::DynObject`] it appears only as the referent of a
    /// [`HirType::Reference`], which backends lower to a `(buffer pointer, length)`
    /// fat pointer.
    Slice(Box<HirType>),
    /// Anonymous tuple `(T1, T2, ...)`: a positionally-indexed, heterogeneous
    /// aggregate with at least two elements.
    Tuple(Vec<HirType>),
    /// A function value: parameter types and return type.
    Function {
        params: Vec<HirType>,
        ret: Box<HirType>,
    },
    /// Tensor `Tensor<T, [d0, ...]>`. An extent is part of the type; an empty `shape`
    /// is the rank-0 scalar tensor. `None` at an axis is the `?` of a dynamic shape: that
    /// extent is not known until run time, so a backend may move, store and release such a
    /// tensor but cannot compute a buffer size or a stride from it.
    Tensor {
        element: Box<HirType>,
        shape: Vec<Option<usize>>,
        /// The dimension name written at each axis, `None` where the shape gave none.
        /// Carried so a shape-manipulation call can resolve the identifier in
        /// `image.permute([height, width, channels])` against the receiver's own shape;
        /// no backend reads it. See [`AxisNames`] for why it is outside type equality.
        names: AxisNames,
    },
    /// A heap-backed standard collection: `Vec<T>` (one argument),
    /// `HashMap<K, V>` / `BTreeMap<K, V>` (two), or `StringBuilder` (none). Backends lower
    /// every kind to the same `{ buffer pointer, length, capacity }` header and read
    /// `kind` to pick the buffer layout.
    Collection {
        kind: HirCollectionKind,
        args: Vec<HirType>,
    },
}

/// Which standard collection a [`HirType::Collection`] denotes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HirCollectionKind {
    /// Growable contiguous array `Vec<T>`.
    Vec,
    /// Open-addressed hash map `HashMap<K, V>`.
    HashMap,
    /// Key-ordered map `BTreeMap<K, V>`.
    BTreeMap,
    /// Growable UTF-8 text buffer `StringBuilder`; its buffer is a byte run, so it
    /// carries no type arguments.
    StringBuilder,
}

impl HirCollectionKind {
    /// The surface name of the collection, used in diagnostics and mangling.
    pub fn name(self) -> &'static str {
        match self {
            HirCollectionKind::Vec => "Vec",
            HirCollectionKind::HashMap => "HashMap",
            HirCollectionKind::BTreeMap => "BTreeMap",
            HirCollectionKind::StringBuilder => "StringBuilder",
        }
    }

    /// How many type arguments the collection carries.
    pub fn arity(self) -> usize {
        match self {
            HirCollectionKind::StringBuilder => 0,
            HirCollectionKind::Vec => 1,
            HirCollectionKind::HashMap | HirCollectionKind::BTreeMap => 2,
        }
    }

    /// A symbol-safe tag for mangled instance names. `StringBuilder` abbreviates to
    /// `strbuf`.
    pub fn mangle_tag(self) -> &'static str {
        match self {
            HirCollectionKind::Vec => "vec",
            HirCollectionKind::HashMap => "hashmap",
            HirCollectionKind::BTreeMap => "btreemap",
            HirCollectionKind::StringBuilder => "strbuf",
        }
    }
}

impl HirType {
    /// The referent of a reference type, or the type itself when it is not a
    /// reference. Mirrors the auto-deref helper the frontend uses.
    pub fn referent(&self) -> &HirType {
        match self {
            HirType::Reference { inner, .. } => inner,
            other => other,
        }
    }
}

impl fmt::Display for HirType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HirType::I8 => write!(f, "i8"),
            HirType::I16 => write!(f, "i16"),
            HirType::I32 => write!(f, "i32"),
            HirType::I64 => write!(f, "i64"),
            HirType::U8 => write!(f, "u8"),
            HirType::U16 => write!(f, "u16"),
            HirType::U32 => write!(f, "u32"),
            HirType::U64 => write!(f, "u64"),
            HirType::F8E4M3 => write!(f, "f8e4m3"),
            HirType::F8E5M2 => write!(f, "f8e5m2"),
            HirType::F16 => write!(f, "f16"),
            HirType::BF16 => write!(f, "bf16"),
            HirType::F32 => write!(f, "f32"),
            HirType::F64 => write!(f, "f64"),
            HirType::Bool => write!(f, "bool"),
            HirType::Char => write!(f, "char"),
            HirType::String => write!(f, "string"),
            HirType::Void => write!(f, "void"),
            HirType::Struct(name) => write!(f, "{}", name),
            HirType::Enum(name) => write!(f, "{}", name),
            HirType::Newtype { name, .. } => write!(f, "{}", name),
            HirType::DynObject(name, assoc) => {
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
            HirType::Reference { inner, mutable } => {
                if *mutable {
                    write!(f, "&mut {}", inner)
                } else {
                    write!(f, "&{}", inner)
                }
            }
            HirType::Array { element, size } => write!(f, "[{}; {}]", element, size),
            HirType::Slice(element) => write!(f, "[{}]", element),
            HirType::Tensor {
                element,
                shape,
                names,
            } => {
                write!(f, "Tensor<{}, [", element)?;
                for (i, extent) in shape.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    let extent = extent_display(extent);
                    match names.0.get(i).and_then(Option::as_ref) {
                        Some(name) => write!(f, "{}: {}", name, extent)?,
                        None => write!(f, "{}", extent)?,
                    }
                }
                write!(f, "]>")
            }
            HirType::Tuple(elements) => {
                write!(f, "(")?;
                for (i, el) in elements.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", el)?;
                }
                write!(f, ")")
            }
            HirType::Function { params, ret } => {
                write!(f, "fn(")?;
                for (i, param) in params.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", param)?;
                }
                write!(f, ") -> {}", ret)
            }
            HirType::Collection { kind, args } => {
                write!(f, "{}<", kind.name())?;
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
