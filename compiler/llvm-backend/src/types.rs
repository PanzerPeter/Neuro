// Backend-local type model for code generation decisions

use crate::errors::{CodegenError, CodegenResult};

/// Whether a tensor shape has a dynamic `?` axis, whose extent is only known at run time.
pub(crate) fn is_dynamic(shape: &[Option<usize>]) -> bool {
    shape.iter().any(Option::is_none)
}

/// The extents of a tensor shape every one of whose axes is static.
///
/// Only a site that needs a compile-time number reaches this, one whose tensor is static by
/// construction. A dynamic axis is read at run time (see `codegen/extents.rs`), so a `?`
/// arriving here is a compiler bug; it is reported rather than guessed at, since the
/// alternative is a wrongly sized allocation.
pub(crate) fn static_extents(shape: &[Option<usize>]) -> CodegenResult<Vec<usize>> {
    shape
        .iter()
        .map(|extent| {
            extent.ok_or_else(|| {
                CodegenError::UnsupportedType(
                    "a dynamic `?` tensor extent has no compile-time value".to_string(),
                )
            })
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Type {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    /// The OCP 8-bit floats. LLVM has no such type, so each is its byte pattern in an
    /// `i8`, converted by `codegen/expressions/fp8.rs`.
    F8E4M3,
    F8E5M2,
    /// Half-precision floats, lowered to LLVM `half` / `bfloat`. Each arithmetic operation
    /// widens to `f32` and rounds back once.
    F16,
    BF16,
    F32,
    F64,
    Bool,
    /// A single Unicode scalar value, lowered to a 32-bit integer.
    Char,
    String,
    Void,
    Function {
        params: Vec<Type>,
        ret: Box<Type>,
    },
    /// User-defined struct, identified by name. Field layout is resolved via the
    /// CodegenContext struct_defs table rather than embedding it in the type.
    Struct(std::string::String),
    /// User-defined enum, identified by name. Lowered to a tagged union
    /// `{ i32 tag, [W x [K x i64]] payload }`; `W` and `K` are derived from the payload
    /// table the `TypeMapper` holds, so the type need not carry the layout itself.
    Enum(std::string::String),
    /// Borrow `&T` / `&mut T`. Lowered to an opaque LLVM pointer to the referent's
    /// storage; the referent type drives auto-deref of method/field receivers.
    ///
    /// `mutable` is carried because it changes the lowering, not just the checking:
    /// `&mut T` must be the referent's address so a store reaches it, while a `&string`
    /// is lowered to the `{ ptr, i64 }` fat pointer *by value*: the referent is
    /// immutable, so its address buys nothing and outlives nothing.
    ///
    /// The other exception is a reference to a [`Type::DynObject`], which is a
    /// two-word `{ data, vtable }` fat pointer whether or not it is mutable.
    Reference {
        inner: Box<Type>,
        mutable: bool,
    },
    /// A dynamic-dispatch trait object `dyn Trait`, identified by trait name.
    /// Unsized on its own: it is lowered only as the referent of a [`Type::Reference`],
    /// which becomes a `{ data pointer, vtable pointer }` fat pointer.
    DynObject(std::string::String),
    /// Fixed-size array `[T; N]`. Lowered to an LLVM `[N x T]` aggregate.
    Array {
        element: Box<Type>,
        size: usize,
    },
    /// Unsized slice `[T]`: a contiguous run of `T` whose length is a runtime value.
    /// Like [`Type::DynObject`] it is lowered only as the referent of a
    /// [`Type::Reference`], which becomes a `{ buffer pointer, i64 length }` fat
    /// pointer held by value.
    Slice(Box<Type>),
    /// Anonymous tuple `(T1, T2, ...)`. Lowered to an anonymous LLVM struct
    /// `{ T1, T2, ... }`; element access is `extractvalue` by constant index.
    Tuple(Vec<Type>),
    /// Tensor `Tensor<T, [d0, ...]>`. A value is a pointer to its DLPack handle, so
    /// moving, storing and releasing one needs no extent; `None` at an axis is a dynamic
    /// `?`, and every operation that does need the extent (the buffer layout, its byte
    /// size, an index's strides) reports it instead of guessing.
    Tensor {
        element: Box<Type>,
        shape: Vec<Option<usize>>,
    },
    /// A heap-backed standard collection. Every kind lowers to the same
    /// `{ buffer, length, capacity, used }` header; `kind` selects the buffer layout
    /// and the operations emitted against it.
    Collection {
        kind: CollectionKind,
        args: Vec<Type>,
    },
}

/// Which standard collection a [`Type::Collection`] denotes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum CollectionKind {
    Vec,
    HashMap,
    BTreeMap,
    StringBuilder,
}

impl CollectionKind {
    fn from_hir(kind: neuro_hir::HirCollectionKind) -> Self {
        match kind {
            neuro_hir::HirCollectionKind::Vec => CollectionKind::Vec,
            neuro_hir::HirCollectionKind::HashMap => CollectionKind::HashMap,
            neuro_hir::HirCollectionKind::BTreeMap => CollectionKind::BTreeMap,
            neuro_hir::HirCollectionKind::StringBuilder => CollectionKind::StringBuilder,
        }
    }

    /// A symbol-safe tag for the collection, used when naming its generated helpers.
    pub(crate) fn tag(self) -> &'static str {
        match self {
            CollectionKind::Vec => "vec",
            CollectionKind::HashMap => "hmap",
            CollectionKind::BTreeMap => "bmap",
            CollectionKind::StringBuilder => "sbuf",
        }
    }
}

impl Type {
    /// Lower a resolved HIR type to the backend's codegen type. The HIR is already
    /// fully type-checked, so every variant maps directly with no name resolution.
    pub(crate) fn from_hir(hir_ty: &neuro_hir::HirType) -> Self {
        use neuro_hir::HirType;
        match hir_ty {
            HirType::I8 => Type::I8,
            HirType::I16 => Type::I16,
            HirType::I32 => Type::I32,
            HirType::I64 => Type::I64,
            HirType::U8 => Type::U8,
            HirType::U16 => Type::U16,
            HirType::U32 => Type::U32,
            HirType::U64 => Type::U64,
            HirType::F8E4M3 => Type::F8E4M3,
            HirType::F8E5M2 => Type::F8E5M2,
            HirType::F16 => Type::F16,
            HirType::BF16 => Type::BF16,
            HirType::F32 => Type::F32,
            HirType::F64 => Type::F64,
            HirType::Bool => Type::Bool,
            HirType::Char => Type::Char,
            HirType::String => Type::String,
            HirType::Void => Type::Void,
            HirType::Struct(name) => Type::Struct(name.clone()),
            HirType::Enum(name) => Type::Enum(name.clone()),
            // A newtype is transparent at runtime: erase it to its inner type
            // so codegen never needs to know a newtype exists.
            HirType::Newtype { inner, .. } => Type::from_hir(inner),
            HirType::DynObject(name, _) => Type::DynObject(name.clone()),
            HirType::Reference { inner, mutable } => Type::Reference {
                inner: Box::new(Type::from_hir(inner)),
                mutable: *mutable,
            },
            HirType::Array { element, size } => Type::Array {
                element: Box::new(Type::from_hir(element)),
                size: *size,
            },
            HirType::Slice(element) => Type::Slice(Box::new(Type::from_hir(element))),
            HirType::Tensor { element, shape, .. } => Type::Tensor {
                element: Box::new(Type::from_hir(element)),
                shape: shape.clone(),
            },
            HirType::Tuple(elements) => Type::Tuple(elements.iter().map(Type::from_hir).collect()),
            HirType::Function { params, ret } => Type::Function {
                params: params.iter().map(Type::from_hir).collect(),
                ret: Box::new(Type::from_hir(ret)),
            },
            HirType::Collection { kind, args } => Type::Collection {
                kind: CollectionKind::from_hir(*kind),
                args: args.iter().map(Type::from_hir).collect(),
            },
        }
    }

    /// A symbol-safe token for this type, used to name the per-instance collection
    /// helpers so `HashMap<string, i32>` and `HashMap<i32, i32>` get distinct ones.
    pub(crate) fn mangle(&self) -> String {
        match self {
            Type::I8 => "i8".to_string(),
            Type::I16 => "i16".to_string(),
            Type::I32 => "i32".to_string(),
            Type::I64 => "i64".to_string(),
            Type::U8 => "u8".to_string(),
            Type::U16 => "u16".to_string(),
            Type::U32 => "u32".to_string(),
            Type::U64 => "u64".to_string(),
            Type::F8E4M3 => "f8e4m3".to_string(),
            Type::F8E5M2 => "f8e5m2".to_string(),
            Type::F16 => "f16".to_string(),
            Type::BF16 => "bf16".to_string(),
            Type::F32 => "f32".to_string(),
            Type::F64 => "f64".to_string(),
            Type::Bool => "bool".to_string(),
            Type::Char => "char".to_string(),
            Type::String => "string".to_string(),
            Type::Void => "void".to_string(),
            Type::Struct(name) | Type::Enum(name) | Type::DynObject(name) => name.clone(),
            // Mutability is deliberately absent: it distinguishes no two monomorphizations
            // today, and adding it would rename every existing mangled symbol.
            Type::Reference { inner, .. } => format!("ref{}", inner.mangle()),
            Type::Array { element, size } => format!("arr{}x{}", size, element.mangle()),
            Type::Slice(element) => format!("slice{}", element.mangle()),
            Type::Tensor { element, shape } => {
                let extents: Vec<String> = shape.iter().map(neuro_hir::extent_display).collect();
                format!("tensor{}x{}", extents.join("x"), element.mangle())
            }
            Type::Tuple(elements) => {
                let parts: Vec<String> = elements.iter().map(Type::mangle).collect();
                format!("tup{}", parts.join("_"))
            }
            Type::Function { .. } => "fn".to_string(),
            Type::Collection { kind, args } => {
                let parts: Vec<String> = args.iter().map(Type::mangle).collect();
                format!("{}{}", kind.tag(), parts.join("_"))
            }
        }
    }

    /// The referent of a reference type, or the type itself otherwise. Used to
    /// auto-deref `&T` receivers when resolving builtin methods.
    pub(crate) fn referent(&self) -> &Type {
        match self {
            Type::Reference { inner, .. } => inner,
            other => other,
        }
    }

    pub(crate) fn is_integer(&self) -> bool {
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

    pub(crate) fn is_unsigned_int(&self) -> bool {
        matches!(self, Type::U8 | Type::U16 | Type::U32 | Type::U64)
    }

    /// Whether this type lowers to an LLVM integer and so uses the integer cast
    /// path: any integer plus `char` (a 32-bit code point). Distinct from
    /// `is_integer`, which excludes `char` for the language-level numeric rules.
    pub(crate) fn is_int_like(&self) -> bool {
        self.is_integer() || matches!(self, Type::Char)
    }

    /// Whether an int-like value zero-extends (vs sign-extends) when widened in a
    /// cast: unsigned integers and `char` (code points are non-negative).
    pub(crate) fn is_unsigned_like(&self) -> bool {
        self.is_unsigned_int() || matches!(self, Type::Char)
    }

    /// Whether this is an FP8 type, held as its byte pattern in an `i8`.
    pub(crate) fn is_fp8(&self) -> bool {
        matches!(self, Type::F8E4M3 | Type::F8E5M2)
    }

    /// Whether this type lowers to an LLVM floating-point value. Unlike the
    /// semantic predicate, this **includes** `f16`/`bf16`: at the LLVM level they
    /// are floats (`half`/`bfloat`), so equality and `as`-cast lowering route
    /// through the float instructions. FP8 is not one: it is an `i8` pattern.
    pub(crate) fn is_float(&self) -> bool {
        matches!(self, Type::F16 | Type::BF16 | Type::F32 | Type::F64)
    }
}
