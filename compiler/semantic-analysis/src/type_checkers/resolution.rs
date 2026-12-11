use ast_types::{ArraySize, GenericArg};

use super::TypeChecker;
use super::declarations::traits::names_self;
use super::operator_traits::is_operator_trait;
use super::tensors::TENSOR_TYPE_NAME;
use crate::errors::TypeError;
use crate::types::{ArrayLen, CollectionKind, ExtentExpr, TensorAxis, Type, shape_argument};
use shared_types::Literal;

/// The qualifier an associated-type path carries in its name, as the parser spells it.
pub(crate) const SELF_ASSOC_PREFIX: &str = "Self::";

/// `Self` as the parser spells it. The parser has already replaced it inside every
/// `impl`, so the one left here is a trait's own, or misplaced.
pub(crate) const SELF_TYPE_NAME: &str = "Self";

/// Whether `ty` may be a tensor's element type. A tensor buffer is a flat, densely
/// packed run of fixed-width scalars, which is exactly the set below: `string`, an
/// aggregate, or a reference has no such representation.
pub(super) fn is_tensor_element(ty: &Type) -> bool {
    matches!(
        ty,
        Type::I8
            | Type::I16
            | Type::I32
            | Type::I64
            | Type::U8
            | Type::U16
            | Type::U32
            | Type::U64
            | Type::F8E4M3
            | Type::F8E5M2
            | Type::F16
            | Type::BF16
            | Type::F32
            | Type::F64
            | Type::Bool
    )
}

/// Where a written type may name a dynamic extent `?B`. The default, [`NameSlot::Refused`],
/// is every position the language does not list, so a name there is a compile error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NameSlot {
    /// No dynamic name: a closure, a type alias, an enum payload, a generic argument, a
    /// trait declaration, a constant, or the signature of an `@grad`, `@gpu` or `@kernel`
    /// function.
    Refused,
    /// The top level of a tensor type or of a reference to one: a parameter, a `val` or
    /// `mut` annotation, a struct field, a constructor's shape.
    Top,
    /// A return type: a tensor at any depth through references, tuples, arrays, slices,
    /// collections and the `Option` and `Result` enums.
    Return,
}

impl NameSlot {
    /// The slot a component of a composite type is written in: a return type's components
    /// keep the freedom, anything else falls back to refused.
    fn inside(self) -> NameSlot {
        match self {
            NameSlot::Return => NameSlot::Return,
            NameSlot::Refused | NameSlot::Top => NameSlot::Refused,
        }
    }
}

impl TypeChecker {
    /// Convert syntax-parsing type to semantic type.
    /// Returns None if the type is unknown (error is recorded).
    pub(crate) fn resolve_type(&mut self, ty: &ast_types::Type) -> Option<Type> {
        self.resolve_type_ctx(ty, false, NameSlot::Refused)
    }

    /// [`Self::resolve_type`] for a position `slot` allows dynamic names in.
    pub(crate) fn resolve_type_naming(
        &mut self,
        ty: &ast_types::Type,
        slot: NameSlot,
    ) -> Option<Type> {
        self.resolve_type_ctx(ty, false, slot)
    }

    /// Resolve a type annotation, tracking whether it appears directly behind a
    /// reference (`behind_ref`). The flag is consulted by the two unsized types,
    /// `dyn Trait` and `[T]`, which are valid solely as a reference referent. `names` is
    /// where a dynamic name may be written, which only a tensor's shape reads.
    fn resolve_type_ctx(
        &mut self,
        ty: &ast_types::Type,
        behind_ref: bool,
        names: NameSlot,
    ) -> Option<Type> {
        match ty {
            // Dynamic-dispatch trait object `dyn Trait`: valid only behind a
            // reference, and only for an object-safe, declared trait.
            ast_types::Type::DynTrait {
                trait_name,
                assoc_bindings,
                span,
            } => {
                if !behind_ref {
                    self.record_error(TypeError::DynTraitNotBehindReference {
                        trait_name: trait_name.name.clone(),
                        span: *span,
                    });
                    return None;
                }
                let mut assoc = Vec::with_capacity(assoc_bindings.len());
                for (name, ty) in assoc_bindings {
                    assoc.push((name.name.clone(), self.resolve_type(ty)?));
                }
                assoc.sort_by(|a, b| a.0.cmp(&b.0));
                let object = Type::DynObject(trait_name.name.clone(), assoc);
                if !self.traits_registered && self.trait_names.contains(&trait_name.name) {
                    self.deferred_object_safety.push((object.clone(), *span));
                    return Some(object);
                }
                if !self.traits.contains_key(&trait_name.name) {
                    self.record_error(TypeError::UnknownTrait {
                        trait_name: trait_name.name.clone(),
                        span: *span,
                    });
                    return None;
                }
                if let Some(error) = self.trait_object_error(&object, *span) {
                    self.record_error(error);
                    return None;
                }
                Some(object)
            }
            // `impl Trait` reaching resolution is always in a disallowed position:
            // argument position was rewritten to a generic by the parser, and return
            // position is intercepted before resolution.
            ast_types::Type::ImplTrait { span, .. } => {
                self.record_error(TypeError::ImplTraitNotAllowedHere { span: *span });
                None
            }
            ast_types::Type::Named(ident) => match ident.name.as_str() {
                // An associated-type path `Self::Item`. It is a type only where an impl
                // says what it is, so resolution is a lookup in the bindings of the impl
                // being checked: inside the trait declaration itself there is nothing to
                // look up, and the position stays untyped until an implementor answers it.
                name if name.starts_with(SELF_ASSOC_PREFIX) => {
                    let assoc = &name[SELF_ASSOC_PREFIX.len()..];
                    if let Some(bound) = self.self_assoc.get(assoc) {
                        return Some(bound.clone());
                    }
                    self.record_error(TypeError::UnboundAssociatedType {
                        name: assoc.to_string(),
                        span: ident.span,
                    });
                    None
                }
                SELF_TYPE_NAME => {
                    if self.self_type.is_none() {
                        self.record_error(TypeError::SelfOutsideImpl { span: ident.span });
                    }
                    self.self_type.clone()
                }
                "i8" => Some(Type::I8),
                "i16" => Some(Type::I16),
                "i32" => Some(Type::I32),
                "i64" => Some(Type::I64),
                "u8" => Some(Type::U8),
                "u16" => Some(Type::U16),
                "u32" => Some(Type::U32),
                "u64" => Some(Type::U64),
                "f8e4m3" => Some(Type::F8E4M3),
                "f8e5m2" => Some(Type::F8E5M2),
                "f16" => Some(Type::F16),
                "bf16" => Some(Type::BF16),
                "f32" => Some(Type::F32),
                "f64" => Some(Type::F64),
                "bool" => Some(Type::Bool),
                "char" => Some(Type::Char),
                "string" => Some(Type::String),
                "void" => Some(Type::Void),
                // A collection's bare name is not a type, exactly like a generic struct's:
                // `Vec` alone says nothing about what it holds. `StringBuilder` is the
                // exception, since it takes no arguments and its bare name is complete.
                name if CollectionKind::from_name(name).is_some_and(|k| k.arity() == 0)
                    && !self.generic_scope.contains(name)
                    && !self.struct_defs.contains_key(name)
                    && !self.enum_defs.contains_key(name)
                    && !self.newtype_defs.contains_key(name) =>
                {
                    let kind = CollectionKind::from_name(name)?;
                    self.resolve_collection(kind, Vec::new(), ident.span)
                }
                name if CollectionKind::from_name(name).is_some_and(|k| k.arity() > 0)
                    && !self.is_generic_struct(name)
                    && !self.is_generic_enum(name) =>
                {
                    self.record_error(TypeError::GenericStructNeedsArgs {
                        name: name.to_string(),
                        span: ident.span,
                    });
                    None
                }
                name => {
                    // A name matching an in-scope generic parameter resolves to a
                    // generic placeholder rather than erroring as unknown.
                    if self.generic_scope.contains(name) {
                        Some(Type::Generic(name.to_string()))
                    } else if self.is_generic_struct(name) {
                        // A generic struct is only usable with type arguments;
                        // its bare name (also kept in `struct_defs` as the placeholder
                        // template) must not resolve to a concrete type.
                        self.record_error(TypeError::GenericStructNeedsArgs {
                            name: name.to_string(),
                            span: ident.span,
                        });
                        None
                    } else if self.is_generic_enum(name) {
                        // Like a generic struct, a generic enum's bare name is not a
                        // type: the template lives in `enum_defs` only so construction
                        // sites can infer its arguments.
                        self.record_error(TypeError::GenericEnumNeedsArgs {
                            name: name.to_string(),
                            span: ident.span,
                        });
                        None
                    } else if self.struct_defs.contains_key(name) {
                        Some(Type::Struct(name.to_string()))
                    } else if self.enum_defs.contains_key(name) {
                        Some(Type::Enum(name.to_string()))
                    } else if self.newtype_defs.contains_key(name) {
                        Some(Type::Newtype(name.to_string()))
                    } else {
                        self.record_error(TypeError::UnknownTypeName {
                            name: name.to_string(),
                            span: ident.span,
                        });
                        None
                    }
                }
            },
            // Borrow `&T` / `&mut T`: resolve the referent recursively,
            // preserving mutability. An explicit lifetime `&'a T` is validated for
            // well-formedness against the in-scope lifetime parameters, then erased: a
            // reference type's identity does not depend on its lifetime.
            ast_types::Type::Reference {
                inner,
                mutable,
                lifetime,
                ..
            } => {
                if let Some(lt) = lifetime
                    && !self.lifetime_scope.contains(&lt.name)
                {
                    self.record_error(TypeError::UndeclaredLifetime {
                        name: lt.name.clone(),
                        span: lt.span,
                    });
                }
                self.resolve_type_ctx(inner, true, names)
                    .map(|t| Type::Reference {
                        inner: Box::new(t),
                        mutable: *mutable,
                    })
            }
            // Fixed-size array `[T; N]`. A non-`Copy` element is admissible: the
            // array binding owns the elements, so reading one out moves the array.
            ast_types::Type::Array {
                element,
                size,
                span,
            } => {
                let element_ty = self.resolve_type_ctx(element, false, names.inside())?;
                let len = self.resolve_array_size(size, *span)?;
                Some(Type::Array {
                    element: Box::new(element_ty),
                    size: len,
                })
            }
            // Unsized slice `[T]`: valid only behind a reference, giving `&[T]` /
            // `&mut [T]`. The element carries no `Copy` restriction the owning
            // container did not already impose: a slice never owns what it points at,
            // so it cannot be the thing that drops or moves an element.
            ast_types::Type::Slice { element, span } => {
                let element_ty = self.resolve_type_ctx(element, false, names.inside())?;
                if !behind_ref {
                    self.record_error(TypeError::SliceNotBehindReference {
                        element: element_ty.to_string(),
                        span: *span,
                    });
                    return None;
                }
                Some(Type::Slice(Box::new(element_ty)))
            }
            // Tuple `(T1, T2, ...)`. A non-`Copy` element is admissible on the same
            // terms as an array's: the tuple binding owns it.
            ast_types::Type::Tuple { elements, .. } => {
                let mut resolved = Vec::with_capacity(elements.len());
                for element in elements {
                    resolved.push(self.resolve_type_ctx(element, false, names.inside())?);
                }
                Some(Type::Tuple(resolved))
            }
            // Generic type application `Name<T1, ...>`: resolve the arguments
            // and monomorphize the generic struct into a distinct nominal instance.
            ast_types::Type::Generic {
                name,
                args,
                lifetimes,
                span,
            } => {
                if self.is_kernel_out(&name.name) {
                    self.refuse_kernel_out_type(*span);
                    return None;
                }
                if !self.lifetime_args_match(&name.name, lifetimes.len(), *span) {
                    return None;
                }
                // `View<'a>` applies lifetimes only, which are erased: it is the named type.
                if args.is_empty() {
                    let named = ast_types::Type::Named(name.clone());
                    return self.resolve_type_ctx(&named, behind_ref, names);
                }
                // The enums and collections a return type may hold a tensor in pass the
                // freedom on to their arguments; a user generic does not.
                let carries = names == NameSlot::Return
                    && (CollectionKind::from_name(&name.name).is_some()
                        || matches!(name.name.as_str(), "Option" | "Result"));
                let args_names = if carries {
                    NameSlot::Return
                } else {
                    NameSlot::Refused
                };
                let mut resolved = Vec::with_capacity(args.len());
                for arg in args {
                    match arg {
                        // A const (value) argument `Ring<i32, 4>` becomes an internal
                        // `ConstValue` marker consumed by monomorphization.
                        GenericArg::Const { value, .. } => {
                            resolved.push(Type::ConstValue(*value as u64));
                        }
                        // A size parameter in scope passed on, `Ring<N>` or `Layer<S>` in a
                        // template: it parses as a type name. It stands for itself, as a
                        // template's own parameters do (`instance_parts`).
                        GenericArg::Type(ast_types::Type::Named(ident))
                            if self.const_scope.contains_key(&ident.name)
                                && !self.value_consts.contains(&ident.name) =>
                        {
                            resolved.push(Type::Generic(ident.name.clone()));
                        }
                        // `Layer<[N]>`: a one-name shape parses as the slice type `[N]`,
                        // but an extent in scope names no type, so it is that shape.
                        GenericArg::Type(ast_types::Type::Slice { element, .. })
                            if matches!(&**element, ast_types::Type::Named(ident)
                                if matches!(self.const_scope.get(&ident.name), Some(Type::U64))
                                    && !self.value_consts.contains(&ident.name)) =>
                        {
                            let ast_types::Type::Named(ident) = &**element else {
                                return None;
                            };
                            resolved.push(Type::Shape(vec![TensorAxis {
                                name: None,
                                extent: ArrayLen::Param(ident.name.clone()),
                            }]));
                        }
                        GenericArg::Type(ty) => {
                            resolved.push(self.resolve_type_ctx(ty, false, args_names)?)
                        }
                        GenericArg::Shape { dims, .. } => {
                            let allowed = args_names != NameSlot::Refused;
                            resolved
                                .push(shape_argument(self.resolve_tensor_shape_in(dims, allowed)?));
                        }
                    }
                }
                // A compiler-known collection resolves to its own type, unless the
                // program declares a generic type of that name: a local declaration
                // shadows the standard library, as it does for the prelude enums.
                if let Some(kind) = CollectionKind::from_name(&name.name)
                    && !self.is_generic_struct(&name.name)
                    && !self.is_generic_enum(&name.name)
                {
                    return self.resolve_collection(kind, resolved, *span);
                }
                if !self.is_generic_struct(&name.name) && !self.is_generic_enum(&name.name) {
                    // `Tensor<f32>` is the shape-less spelling of a real type rather than
                    // an unknown one; say so instead of reporting it as not generic.
                    if name.name == TENSOR_TYPE_NAME {
                        self.record_error(TypeError::TensorShapeRequired {
                            element: resolved
                                .first()
                                .map(|t| t.to_string())
                                .unwrap_or_else(|| "f32".to_string()),
                            span: *span,
                        });
                        return None;
                    }
                    self.record_error(TypeError::NotAGenericType {
                        name: name.name.clone(),
                        span: *span,
                    });
                    return None;
                }
                Some(self.instantiate_generic(&name.name, &resolved, *span))
            }
            // Closure / function type `(T1, ...) -> R`: the type of a callable value.
            ast_types::Type::Function {
                params, ret, mode, ..
            } => {
                let mut resolved = Vec::with_capacity(params.len());
                for param in params {
                    resolved.push(self.resolve_type(param)?);
                }
                let ret_ty = self.resolve_type(ret)?;
                Some(Type::Function {
                    params: resolved,
                    ret: Box::new(ret_ty),
                    mode: *mode,
                })
            }
            // Statically shaped tensor `Tensor<T, [d0, ...]>`. A literal extent the
            // parser validated needs nothing further; a named one must be an in-scope
            // shape parameter. The element is checked either way: a tensor buffer is a
            // flat run of scalars, and a non-scalar element has no such layout.
            ast_types::Type::Tensor {
                element_type,
                shape,
                span,
            } => {
                let element = self.resolve_type(element_type)?;
                if !is_tensor_element(&element) && !matches!(element, Type::Generic(_)) {
                    self.record_error(TypeError::NonScalarTensorElement {
                        ty: element,
                        span: *span,
                    });
                    return None;
                }
                let axes = self.resolve_tensor_shape_in(shape, names != NameSlot::Refused)?;
                // The buffer is an LLVM array, whose element count is 32 bits wide, as an
                // array's is. Checked, because an overflowing product wraps to a tensor
                // with no elements.
                let elements = axes.iter().try_fold(1u64, |count, axis| match axis.extent {
                    ArrayLen::Fixed(extent) => count.checked_mul(extent as u64),
                    _ => Some(count),
                });
                if elements.is_none_or(|count| count > u64::from(u32::MAX)) {
                    let extents: Vec<String> =
                        axes.iter().map(|axis| axis.extent.to_string()).collect();
                    self.record_error(TypeError::TensorTooLarge {
                        shape: format!("[{}]", extents.join(", ")),
                        max: u32::MAX,
                        span: *span,
                    });
                    return None;
                }
                Some(Type::Tensor {
                    element: Box::new(element),
                    shape: axes,
                })
            }
        }
    }

    /// Whether `written` lifetime arguments suit the type `name`: none at all (elided), or
    /// exactly as many as it declares. A type that declares none (a builtin, a type parameter)
    /// takes none. Records the error when they do not.
    pub(crate) fn lifetime_args_match(
        &mut self,
        name: &str,
        written: usize,
        span: shared_types::Span,
    ) -> bool {
        let declared = self.declared_lifetimes.get(name).copied().unwrap_or(0);
        if written == 0 || written == declared {
            return true;
        }
        if declared == 0 {
            self.record_error(TypeError::LifetimeArgumentsUndeclared {
                name: name.to_string(),
                span,
            });
            return false;
        }
        self.record_error(TypeError::LifetimeArgumentCount {
            name: name.to_string(),
            declared,
            written,
            span,
        });
        false
    }

    /// Resolve a written shape, axis by axis, refusing a dynamic name in it.
    pub(crate) fn resolve_tensor_shape(
        &mut self,
        shape: &[ast_types::TensorDim],
    ) -> Option<Vec<TensorAxis>> {
        self.resolve_tensor_shape_in(shape, false)
    }

    /// Resolve a written shape, axis by axis. `allow_names` is whether a dynamic name may
    /// be written in it, which the position the shape sits in decides.
    pub(crate) fn resolve_tensor_shape_in(
        &mut self,
        shape: &[ast_types::TensorDim],
        allow_names: bool,
    ) -> Option<Vec<TensorAxis>> {
        let mut axes: Vec<TensorAxis> = Vec::with_capacity(shape.len());
        for dim in shape {
            let extent = self.resolve_tensor_dim_in(dim, allow_names)?;
            // Dimension names are the tensor type's own namespace, and `permute`-style
            // operations resolve an identifier against it, so a repeated name would
            // denote two axes at once.
            if let Some(name) = &dim.name
                && axes
                    .iter()
                    .any(|axis| axis.name.as_deref() == Some(name.name.as_str()))
            {
                self.record_error(TypeError::DuplicateTensorAxisName {
                    name: name.name.clone(),
                    span: name.span,
                });
                return None;
            }
            axes.push(TensorAxis {
                name: dim.name.as_ref().map(|n| n.name.clone()),
                extent,
            });
        }
        Some(axes)
    }

    /// Resolve one axis's extent with no dynamic name allowed.
    fn resolve_tensor_dim(&mut self, dim: &ast_types::TensorDim) -> Option<ArrayLen> {
        self.resolve_tensor_dim_in(dim, false)
    }

    /// Resolve one axis's extent. A literal is taken as written; a name is accepted
    /// only when it is an in-scope extent parameter, which the parser has already
    /// re-kinded from a bare name; `?` is a dynamic extent, and `?B` a named one where
    /// `allow_names` says a name may be written.
    fn resolve_tensor_dim_in(
        &mut self,
        dim: &ast_types::TensorDim,
        allow_names: bool,
    ) -> Option<ArrayLen> {
        match &dim.extent {
            ast_types::TensorExtent::Literal(extent) => Some(ArrayLen::Fixed(*extent)),
            ast_types::TensorExtent::Expr(expr) => {
                let extent = self.resolve_extent_expr(expr)?;
                let resolved = ArrayLen::from_extent(extent);
                if resolved.is_none() {
                    self.record_error(TypeError::ConstHasNoValue {
                        reason: "the extent is negative, and no axis has a negative extent"
                            .to_string(),
                        span: expr.span(),
                    });
                }
                resolved
            }
            ast_types::TensorExtent::Dynamic(_) => Some(ArrayLen::Dynamic(None)),
            ast_types::TensorExtent::NamedDynamic(ident) => {
                // A name written where it is not allowed is reported, and the axis kept
                // dynamic so the rest of the type still checks.
                if !allow_names {
                    self.record_error(TypeError::DynamicNameNotAllowed {
                        name: ident.name.clone(),
                        span: ident.span,
                    });
                    return Some(ArrayLen::Dynamic(None));
                }
                Some(ArrayLen::Dynamic(Some(
                    self.canonical_dynamic_name(&ident.name),
                )))
            }
            ast_types::TensorExtent::Param(ident) => {
                if self.value_consts.contains(&ident.name) {
                    self.record_error(TypeError::ConstParamSizes {
                        name: ident.name.clone(),
                        what: "a tensor axis",
                        span: ident.span,
                    });
                    return None;
                }
                match self.const_scope.get(&ident.name) {
                    Some(Type::Shape(_)) => {
                        self.record_error(TypeError::SizeParamKind {
                            name: ident.name.clone(),
                            declared: "a shape",
                            hint: format!("..{}", ident.name),
                            span: ident.span,
                        });
                        return None;
                    }
                    Some(_) => return Some(ArrayLen::Param(ident.name.clone())),
                    None => {}
                }
                self.record_error(TypeError::UnknownTensorDimension {
                    name: ident.name.clone(),
                    span: ident.span,
                });
                None
            }
            ast_types::TensorExtent::Splice(ident) => match self.const_scope.get(&ident.name) {
                Some(Type::Shape(_)) => Some(ArrayLen::Splice(ident.name.clone())),
                Some(_) => {
                    self.record_error(TypeError::SizeParamKind {
                        name: ident.name.clone(),
                        declared: "an extent",
                        hint: ident.name.clone(),
                        span: ident.span,
                    });
                    None
                }
                None => {
                    self.record_error(TypeError::UnknownShapeParam {
                        name: ident.name.clone(),
                        span: ident.span,
                    });
                    None
                }
            },
        }
    }

    /// An extent expression over literals and extent parameters in scope, in normal form.
    /// The parser admits nothing else, so a parameter that is unknown, a shape, or a
    /// `const` is the only way one can fail here, apart from an operation with no value.
    fn resolve_extent_expr(&mut self, expr: &ast_types::Expr) -> Option<ExtentExpr> {
        let no_value = |span| TypeError::ConstHasNoValue {
            reason: "it divides by zero or overflows, so the extent has no value".to_string(),
            span,
        };
        match expr {
            ast_types::Expr::Literal(Literal::Integer(value, _), _) => {
                Some(ExtentExpr::constant(*value))
            }
            ast_types::Expr::Paren(inner, _) => self.resolve_extent_expr(inner),
            ast_types::Expr::Identifier(ident) => {
                let dim = ast_types::TensorDim {
                    name: None,
                    extent: ast_types::TensorExtent::Param(ident.clone()),
                };
                self.resolve_tensor_dim(&dim)?.extent()
            }
            ast_types::Expr::Binary {
                left,
                op,
                right,
                span,
            } => {
                let left = self.resolve_extent_expr(left)?;
                let right = self.resolve_extent_expr(right)?;
                let combined = match op {
                    ast_types::BinaryOp::Add => left.checked_add(&right),
                    ast_types::BinaryOp::Subtract => left.checked_sub(&right),
                    ast_types::BinaryOp::Multiply => left.checked_mul(&right),
                    ast_types::BinaryOp::Divide => left.quot(&right),
                    ast_types::BinaryOp::Modulo => left.rem(&right),
                    _ => Err(crate::extents::NoValue),
                };
                combined
                    .map_err(|_| self.record_error(no_value(*span)))
                    .ok()
            }
            // `S.count()`, which the parser builds only over a name.
            ast_types::Expr::Call { func, .. } => {
                let ast_types::Expr::FieldAccess { object, .. } = &**func else {
                    return None;
                };
                let ast_types::Expr::Identifier(ident) = &**object else {
                    return None;
                };
                let dim = ast_types::TensorDim {
                    name: None,
                    extent: ast_types::TensorExtent::Splice(ident.clone()),
                };
                self.resolve_tensor_dim(&dim)?.extent()
            }
            other => {
                self.record_error(no_value(other.span()));
                None
            }
        }
    }

    /// Resolve an array length annotation to a semantic [`ArrayLen`]. A
    /// literal becomes `Fixed`; a name is accepted only when it is an in-scope extent
    /// parameter (becoming `Param`), else it is an unknown length.
    fn resolve_array_size(
        &mut self,
        size: &ArraySize,
        span: shared_types::Span,
    ) -> Option<ArrayLen> {
        match size {
            // LLVM array types count elements in 32 bits; a longer length would be
            // silently truncated by the backend.
            ArraySize::Literal(n) if *n > u64::from(u32::MAX) => {
                self.record_error(TypeError::ArrayLengthTooLarge {
                    length: *n,
                    max: u32::MAX,
                    span,
                });
                None
            }
            ArraySize::Literal(n) => Some(ArrayLen::Fixed(*n as usize)),
            ArraySize::Const(ident) => {
                if self.value_consts.contains(&ident.name) {
                    self.record_error(TypeError::ConstParamSizes {
                        name: ident.name.clone(),
                        what: "an array",
                        span: ident.span,
                    });
                    None
                } else if self.const_scope.contains_key(&ident.name) {
                    Some(ArrayLen::Param(ident.name.clone()))
                } else {
                    self.record_error(TypeError::UnknownArrayLength {
                        name: ident.name.clone(),
                        span,
                    });
                    None
                }
            }
        }
    }

    /// Whether `name` is a registered generic struct template: a type that is
    /// usable only with type arguments.
    pub(crate) fn is_generic_struct(&self, name: &str) -> bool {
        self.generic_structs.contains_key(name)
    }

    /// Whether a trait is object-safe: every method must dispatch on a `&self`
    /// or `&mut self` receiver, name `Self` nowhere else and declare no type parameters, and
    /// the trait must declare no associated type. A method with no receiver (associated
    /// function), one that consumes `self` by value, one whose signature needs the erased
    /// type's size or identity, or a template with one instance per call cannot be placed
    /// behind a fixed-layout vtable. The associated-type clause is narrower: it
    /// holds only until a trait-object type can bind one (`&dyn Iterator<Item = u32>`),
    /// so the reason it reports names the missing form.
    /// Every supertrait is held to the same test, since its methods fill the same vtable.
    /// Returns `Ok(())` when safe, or `Err(reason)` naming the first offending member.
    pub(crate) fn trait_object_safety(&self, trait_name: &str) -> Result<(), String> {
        for name in self.trait_closure(trait_name) {
            self.own_object_safety(&name).map_err(|reason| {
                if name == trait_name {
                    reason
                } else {
                    format!("its supertrait '{name}' is not: {reason}")
                }
            })?;
        }
        Ok(())
    }

    /// [`Self::trait_object_safety`] for one trait's own members.
    fn own_object_safety(&self, trait_name: &str) -> Result<(), String> {
        let Some(info) = self.traits.get(trait_name) else {
            // `Drop` runs with the value, never through a vtable slot; every operator
            // method consumes `self` or names `Self`.
            return if is_operator_trait(trait_name) {
                Err("it is an operator trait".to_string())
            } else {
                Ok(())
            };
        };
        for (name, sig) in &info.methods {
            match sig.self_param {
                Some(ast_types::SelfParam::Ref) | Some(ast_types::SelfParam::RefMut) => {}
                Some(ast_types::SelfParam::Owned) => {
                    return Err(format!("method '{}' takes `self` by value", name));
                }
                None => {
                    return Err(format!("method '{}' has no `self` receiver", name));
                }
            }
            if sig.opaque.is_some() {
                return Err(format!(
                    "method '{name}' returns `impl Trait`, whose type each implementor chooses"
                ));
            }
            let decl = &sig.decl;
            if !decl.generics.is_empty() {
                return Err(format!(
                    "method '{}' declares type parameters of its own",
                    name
                ));
            }
            if decl
                .params
                .iter()
                .map(|p| &p.ty)
                .chain(decl.return_type.iter())
                .any(names_self)
            {
                return Err(format!(
                    "method '{}' names `Self` outside its receiver",
                    name
                ));
            }
        }
        Ok(())
    }

    /// Whether a value of type `found` may be supplied where `expected` is required.
    ///
    /// This is ordinary type compatibility plus the two unsizing coercions the language
    /// has: `&T` → `&dyn Trait`, permitted when `T` implements `Trait`, and
    /// `&[T; N]` / `&Vec<T>` → `&[T]`, which forgets a compile-time length in favour of
    /// a runtime one. Both require the reference mutabilities to agree. The one
    /// `&mut T` → `&T` weakening is a call argument's shared reborrow, which the call
    /// checker applies before asking this.
    pub(crate) fn assignable(&self, found: &Type, expected: &Type) -> bool {
        if found.is_compatible_with(expected) {
            return true;
        }
        let (
            Type::Reference {
                inner: found_inner,
                mutable: found_mut,
            },
            Type::Reference {
                inner: expected_inner,
                mutable: expected_mut,
            },
        ) = (found, expected)
        else {
            return false;
        };
        if found_mut != expected_mut {
            return false;
        }
        match expected_inner.as_ref() {
            // A derived or builtin implementor is one like any other: lowering supplies
            // its vtable, and refuses a `&string` with no place behind it.
            Type::DynObject(trait_name, assoc) => {
                self.upcasts_to(found_inner, trait_name, assoc)
                    || (self.satisfies_bound(found_inner, trait_name)
                        && self.binds_assoc(found_inner, trait_name, assoc))
            }
            Type::Slice(element) => Self::unsizes_to_slice(found_inner, element),
            _ => false,
        }
    }

    /// Report each `dyn Trait` resolved ahead of its trait's registration whose trait
    /// turned out not to be object-safe, or whose associated types it binds wrongly.
    pub(crate) fn check_deferred_object_safety(&mut self) {
        for (object, span) in std::mem::take(&mut self.deferred_object_safety) {
            if let Some(error) = self.trait_object_error(&object, span) {
                self.record_error(error);
            }
        }
    }

    /// Why the trait object `object` names no type: its trait is not object-safe, or the
    /// `Trait<Assoc = T>` list misses one of the trait's associated types or names one it
    /// does not have. A binding is what types the vtable's methods once the implementor
    /// is erased, so every associated type the trait can name is bound.
    fn trait_object_error(&self, object: &Type, span: shared_types::Span) -> Option<TypeError> {
        let Type::DynObject(trait_name, assoc) = object else {
            return None;
        };
        if let Err(reason) = self.trait_object_safety(trait_name) {
            return Some(TypeError::TraitNotObjectSafe {
                trait_name: trait_name.clone(),
                reason,
                span,
            });
        }
        let visible = self.visible_assoc(trait_name);
        if let Some((name, _)) = assoc.iter().find(|(name, _)| !visible.contains(name)) {
            return Some(TypeError::UnknownAssociatedType {
                trait_name: trait_name.clone(),
                name: name.clone(),
                span,
            });
        }
        let open = visible
            .iter()
            .find(|name| !assoc.iter().any(|(bound, _)| bound == *name))?;
        Some(TypeError::UnboundDynAssociatedType {
            trait_name: trait_name.clone(),
            assoc: open.clone(),
            span,
        })
    }

    /// Whether `found` implements `trait_name` with each associated type bound as
    /// `assoc` says: by its impl for a concrete type, by its own bound for a parameter.
    fn binds_assoc(&self, found: &Type, trait_name: &str, assoc: &[(String, Type)]) -> bool {
        assoc.iter().all(|(name, expected)| {
            let bound = match found {
                Type::Struct(ty) | Type::Enum(ty) | Type::Newtype(ty) => self
                    .impl_assoc
                    .get(&(trait_name.to_string(), ty.clone()))
                    .and_then(|bindings| bindings.get(name)),
                Type::Generic(param) => self
                    .generic_bounds
                    .get(param)
                    .into_iter()
                    .flatten()
                    .filter(|bound| bound.trait_name == trait_name)
                    .find_map(|bound| bound.assoc.iter().find(|(n, _)| n == name))
                    .map(|(_, ty)| ty),
                _ => None,
            };
            bound.is_some_and(|ty| ty.is_compatible_with(expected))
        })
    }

    /// Whether a `&dyn sub` may stand where a `&dyn sup` is expected: `sup` is one of
    /// `sub`'s supertraits, and every associated type `sup` binds, `sub` binds alike.
    /// Each vtable holds its supertraits' tables, so the upcast swaps the table pointer.
    fn upcasts_to(&self, sub: &Type, sup: &str, sup_assoc: &[(String, Type)]) -> bool {
        let Type::DynObject(sub, sub_assoc) = sub else {
            return false;
        };
        sub != sup
            && self.trait_closure(sub).iter().any(|t| t == sup)
            && sup_assoc.iter().all(|(name, ty)| {
                sub_assoc
                    .iter()
                    .any(|(n, found)| n == name && found.is_compatible_with(ty))
            })
    }

    /// Whether a reference to `source` may be unsized to a `&[element]`: the two
    /// contiguous owning containers, `[T; N]` and `Vec<T>`, plus a slice of the same
    /// element (an already-borrowed slice passed straight through).
    pub(crate) fn unsizes_to_slice(source: &Type, element: &Type) -> bool {
        match source {
            Type::Array { element: e, .. } | Type::Slice(e) => e.is_compatible_with(element),
            Type::Collection {
                kind: CollectionKind::Vec,
                args,
            } => args.first().is_some_and(|e| e.is_compatible_with(element)),
            _ => false,
        }
    }

    /// Whether a concrete type satisfies a trait bound: a nominal type
    /// (struct / enum / newtype) satisfies `Trait` when an `impl Trait for T` exists; a
    /// generic parameter satisfies it when it carries the bound. Used for `impl Trait`
    /// return conformance and `&T` → `&dyn Trait` coercion.
    pub(crate) fn type_implements_trait(&self, ty: &Type, trait_name: &str) -> bool {
        let name = match ty {
            Type::Struct(n) | Type::Enum(n) | Type::Newtype(n) => n,
            Type::Generic(p) => {
                return self.param_traits(p).iter().any(|t| t == trait_name);
            }
            _ => return false,
        };
        // Supertraits are asked again here because an impl on a generic template answers
        // for its instances only by name: an instance can fall short of a supertrait's
        // bounds, or of a derive's field rule, that the template met.
        self.trait_impls
            .contains(&(trait_name.to_string(), name.clone()))
            && self
                .supertraits_of(trait_name)
                .iter()
                .all(|sup| self.satisfies_bound(ty, &sup.trait_name))
    }
}
