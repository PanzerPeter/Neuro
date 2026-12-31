//! What `grad(f(args))` returns, built from `f`'s declaration.
//!
//! The pair is the call's result and the gradient. One differentiated parameter gives its
//! tangent bare; several give the struct `f::Grad`, declared here as an ordinary struct of
//! `f`'s own generic parameters, so an instance of `f` has its instance of it. A method's
//! is `Type::method::Grad`, over its block's parameters and then its own. `order: 2`
//! adds the Hessian, in the same form. `semantic-analysis` holds a copy of these rules
//! (`grad_types.rs`): the two must agree on names, fields and order.

use std::borrow::Cow;
use std::collections::HashMap;

use ast_types::{
    ArraySize, Attribute, Expr, FieldDef, FunctionDef, GenericArg, GenericParam, ImplDef, Item,
    MethodDef, ModuleId, Parameter, StructDef, TensorDim, TensorExtent, Type,
};
use shared_types::{Identifier, Literal, Span};

use super::{GRAD_ATTRIBUTE, ORDER_LABEL, RECEIVER, SECOND_ORDER, WRT_LABEL, field_key, is_grad};

/// The last segment of the struct holding several gradients, `loss::Grad`.
pub(super) const GRADIENT: &str = "Grad";
/// The last segment of the struct holding several Hessians, `loss::Hessian`.
pub(super) const HESSIAN: &str = "Hessian";

pub(super) fn struct_name(owner: &str, kind: &str) -> String {
    format!("{owner}::{kind}")
}

/// Whether `ty`, looking through a borrow, is a float scalar or a float tensor.
fn is_float_value(ty: &Type) -> bool {
    match ty {
        Type::Reference { inner, .. } => is_float_value(inner),
        Type::Tensor { element_type, .. } => {
            matches!(&**element_type, Type::Named(_)) && is_float_value(element_type)
        }
        Type::Named(name) => matches!(name.name.as_str(), "f16" | "bf16" | "f32" | "f64"),
        _ => false,
    }
}

/// The value of the `@grad` argument `label`.
pub(super) fn grad_argument<'a>(attributes: &'a [Attribute], label: &str) -> Option<&'a Expr> {
    attributes
        .iter()
        .filter(|attr| attr.name.name == GRAD_ATTRIBUTE)
        .flat_map(|attr| &attr.named)
        .find(|arg| arg.label.name == label)
        .map(|arg| &arg.value)
}

pub(super) fn is_second_order(attributes: &[Attribute]) -> bool {
    matches!(
        grad_argument(attributes, ORDER_LABEL),
        Some(Expr::Literal(Literal::Integer(SECOND_ORDER, _), _))
    )
}

/// The parameters a `@grad` among `attributes` differentiates, in parameter order: those its
/// `wrt:` names, or without one every float scalar and float tensor.
pub(super) fn differentiated<'a>(
    params: &'a [Parameter],
    attributes: &[Attribute],
) -> Vec<&'a Parameter> {
    let listed = grad_argument(attributes, WRT_LABEL).map(|list| match list {
        Expr::ArrayLiteral { elements, .. } => elements.as_slice(),
        _ => &[],
    });
    params
        .iter()
        .filter(|param| match listed {
            None => is_float_value(&param.ty),
            Some(entries) => entries.iter().any(|entry| {
                matches!(entry, Expr::Identifier(name)
                    if name.name != RECEIVER && name.name == param.name.name)
            }),
        })
        .collect()
}

/// The type of the gradient with respect to a parameter of type `ty`: the value itself.
fn tangent(ty: &Type) -> &Type {
    match ty {
        Type::Reference { inner, .. } => tangent(inner),
        ty => ty,
    }
}

/// The type of the second derivative along itself of a parameter of type `ty`: a tensor's
/// shape twice over. The axes carry no names, since each would appear twice.
fn second_derivative(ty: &Type) -> Type {
    let Type::Tensor {
        element_type,
        shape,
        span,
    } = tangent(ty)
    else {
        return tangent(ty).clone();
    };
    let axes = shape.iter().map(|axis| TensorDim {
        name: None,
        extent: axis.extent.clone(),
    });
    Type::Tensor {
        element_type: element_type.clone(),
        shape: axes.clone().chain(axes).collect(),
        span: *span,
    }
}

fn derivative_type(ty: &Type, kind: &str) -> Type {
    match kind {
        HESSIAN => second_derivative(ty),
        _ => tangent(ty).clone(),
    }
}

/// Whether every extent of `ty` is known at compile time, or by the instance.
fn has_static_shape(ty: &Type) -> bool {
    let Type::Tensor { shape, .. } = tangent(ty) else {
        return true;
    };
    !shape.iter().any(|axis| {
        matches!(
            axis.extent,
            TensorExtent::Dynamic(_) | TensorExtent::NamedDynamic(_)
        )
    })
}

/// Every struct a program declares, by name: what a `wrt:` field path walks.
type Structs<'a> = HashMap<&'a str, &'a StructDef>;

/// A signature `@grad` differentiates: a free function's, or a method's with its block.
struct Declaration<'a> {
    /// What the generated structs are named after, `loss` or `Model::loss`.
    name: String,
    span: Span,
    exported: bool,
    module: ModuleId,
    /// The parameters of the block, then the function's own.
    generics: Vec<GenericParam>,
    params: &'a [Parameter],
    return_type: Option<&'a Type>,
    attributes: &'a [Attribute],
    block: Option<&'a ImplDef>,
}

impl<'a> Declaration<'a> {
    fn of_function(func: &'a FunctionDef) -> Self {
        Self {
            name: func.name.name.clone(),
            span: func.name.span,
            exported: func.exported,
            module: func.module,
            generics: func.generics.clone(),
            params: &func.params,
            return_type: func.return_type.as_ref(),
            attributes: &func.attributes,
            block: None,
        }
    }

    fn of_method(def: &'a ImplDef, method: &'a MethodDef) -> Self {
        let generics = def.generics.iter().chain(&method.generics);
        Self {
            name: struct_name(&def.type_name.name, &method.name.name),
            span: method.name.span,
            exported: true,
            module: def.module,
            generics: generics.cloned().collect(),
            params: &method.params,
            return_type: method.return_type.as_ref(),
            attributes: &method.attributes,
            block: Some(def),
        }
    }

    /// Every gradient by name, with the type of the value it is the derivative of: the
    /// differentiated parameters, then the fields of the receiver its `wrt:` lists. A path
    /// that reaches nothing is left out; the signature rules report it.
    fn gradients(&self, structs: &Structs<'_>) -> Vec<(String, Type)> {
        let mut gradients: Vec<(String, Type)> = differentiated(self.params, self.attributes)
            .into_iter()
            .map(|param| (param.name.name.clone(), param.ty.clone()))
            .collect();
        let (Some(def), Some(Expr::ArrayLiteral { elements, .. })) =
            (self.block, grad_argument(self.attributes, WRT_LABEL))
        else {
            return gradients;
        };
        for entry in elements {
            if let Some(name) = field_name(entry)
                && let Some(ty) = path_type(entry, def, structs)
            {
                gradients.push((name, ty));
            }
        }
        gradients
    }

    fn kinds(&self) -> &'static [&'static str] {
        match is_second_order(self.attributes) {
            true => &[GRADIENT, HESSIAN],
            false => &[GRADIENT],
        }
    }

    /// The structs holding its gradients and its Hessians, when it has several.
    fn structs(&self, structs: &Structs<'_>) -> Vec<StructDef> {
        let gradients = self.gradients(structs);
        if gradients.len() < 2 {
            return Vec::new();
        }
        let field = |(name, ty): &(String, Type), kind: &str| FieldDef {
            name: Identifier {
                name: name.clone(),
                span: self.span,
            },
            exported: true,
            ty: derivative_type(ty, kind),
            span: self.span,
        };
        self.kinds()
            .iter()
            .map(|kind| StructDef {
                name: Identifier {
                    name: struct_name(&self.name, kind),
                    span: self.span,
                },
                exported: self.exported,
                module: self.module,
                generics: self.generics.clone(),
                lifetimes: Vec::new(),
                where_predicates: Vec::new(),
                // An extent known only at run time is refused at the signature.
                fields: gradients
                    .iter()
                    .filter(|(_, ty)| has_static_shape(ty))
                    .map(|gradient| field(gradient, kind))
                    .collect(),
                attributes: Vec::new(),
                span: self.span,
            })
            .collect()
    }

    /// The type of `grad` of a call: `(result, gradient)`, and the Hessian last under
    /// `order: 2`.
    fn result(&self, structs: &Structs<'_>) -> Type {
        let gradients = self.gradients(structs);
        let result = self.return_type.cloned();
        let mut elements = vec![result.unwrap_or_else(|| void(self.span))];
        for kind in self.kinds() {
            elements.push(match gradients.as_slice() {
                [(_, ty)] => derivative_type(ty, kind),
                _ => self.applied(&struct_name(&self.name, kind)),
            });
        }
        Type::Tuple {
            elements,
            span: self.span,
        }
    }

    /// The struct `name` at the declaration's own generic parameters.
    fn applied(&self, name: &str) -> Type {
        let name = Identifier {
            name: name.to_string(),
            span: self.span,
        };
        if self.generics.is_empty() {
            return Type::Named(name);
        }
        let own = |param: &GenericParam| GenericArg::Type(Type::Named(param.name.clone()));
        Type::Generic {
            name,
            args: self.generics.iter().map(own).collect(),
            lifetimes: Vec::new(),
            span: self.span,
        }
    }
}

/// `items` with the gradient structs of every `@grad` function and method declared beside
/// it, and what `grad` of a call to each returns. A `@grad` method's signature comes back
/// with its block's associated types written out, since a gradient struct has no `Self`.
pub(crate) fn with_gradient_structs(items: &[Item]) -> (Cow<'_, [Item]>, GradResults) {
    let mut results = GradResults::default();
    let differentiates = |item: &Item| match item {
        Item::Function(func) => is_grad(&func.attributes),
        Item::Impl(def) => def.methods.iter().any(|method| is_grad(&method.attributes)),
        _ => false,
    };
    if !items.iter().any(differentiates) {
        return (Cow::Borrowed(items), results);
    }
    let mut items = items.to_vec();
    for item in &mut items {
        if let Item::Impl(def) = item {
            write_out_assoc_types(def);
        }
    }
    let structs: Structs<'_> = items
        .iter()
        .filter_map(|item| match item {
            Item::Struct(def) => Some((def.name.name.as_str(), def)),
            _ => None,
        })
        .collect();
    let mut declared = Vec::new();
    for item in &items {
        match item {
            Item::Function(func) if is_grad(&func.attributes) => {
                let declaration = Declaration::of_function(func);
                declared.extend(declaration.structs(&structs));
                let result = declaration.result(&structs);
                let _ = results.functions.insert(func.name.name.clone(), result);
            }
            Item::Impl(def) => {
                for method in def.methods.iter().filter(|m| is_grad(&m.attributes)) {
                    let declaration = Declaration::of_method(def, method);
                    declared.extend(declaration.structs(&structs));
                    let result = declaration.result(&structs);
                    let key = (def.span, method.name.name.clone());
                    let _ = results.methods.insert(key, result);
                }
            }
            _ => {}
        }
    }
    items.extend(declared.into_iter().map(Item::Struct));
    (Cow::Owned(items), results)
}

/// What `grad` of a call returns, over the callee's own generic parameters and its block's.
#[derive(Debug, Clone, Default)]
pub(crate) struct GradResults {
    functions: HashMap<String, Type>,
    /// By the span of the block and the method's name: several blocks may declare one name.
    methods: HashMap<(Span, String), Type>,
}

impl GradResults {
    pub(crate) fn function(&self, name: &str) -> Option<&Type> {
        self.functions.get(name)
    }

    pub(crate) fn method(&self, def: &ImplDef, method: &str) -> Option<&Type> {
        self.methods.get(&(def.span, method.to_string()))
    }
}

/// Write `Self::Name` in the signature of each `@grad` method of `def` as what the block
/// binds it to.
fn write_out_assoc_types(def: &mut ImplDef) {
    let bound: Substitution = def
        .inherited_assoc
        .iter()
        .chain(&def.assoc_types)
        .map(|(name, ty)| {
            let arg = GenericArg::Type(ty.clone());
            (format!("Self::{}", name.name), arg)
        })
        .collect();
    if bound.is_empty() {
        return;
    }
    let differentiated = def.methods.iter_mut().filter(|m| is_grad(&m.attributes));
    for method in differentiated {
        let written = method.params.iter_mut().map(|param| &mut param.ty);
        for ty in written.chain(&mut method.return_type) {
            if let Some(expanded) = substituted(ty, &bound) {
                *ty = expanded;
            }
        }
    }
}

/// The type the `wrt:` field path `path` reaches from a receiver of the type `def`
/// implements, written over the block's parameters.
fn path_type(path: &Expr, def: &ImplDef, structs: &Structs<'_>) -> Option<Type> {
    match path {
        Expr::Identifier(name) if name.name == RECEIVER => Some(Type::Generic {
            name: def.type_name.clone(),
            args: def
                .type_args
                .iter()
                .cloned()
                .map(GenericArg::Type)
                .collect(),
            lifetimes: Vec::new(),
            span: def.type_name.span,
        }),
        Expr::FieldAccess { object, field, .. } => {
            let (owner, args) = match path_type(object, def, structs)? {
                Type::Named(name) => (name, Vec::new()),
                Type::Generic { name, args, .. } => (name, args),
                _ => return None,
            };
            let owner = structs.get(owner.name.as_str())?;
            let names = owner.generics.iter().map(|param| param.name.name.clone());
            let field = owner.fields.iter().find(|f| f.name.name == field.name)?;
            substituted(&field.ty, &names.zip(args).collect())
        }
        Expr::Index { object, .. } => match path_type(object, def, structs)? {
            Type::Array { element, .. } => Some(*element),
            _ => None,
        },
        _ => None,
    }
}

/// What each generic parameter's name stands for.
type Substitution = HashMap<String, GenericArg>;

/// `ty` with the names `by` binds replaced, or `None` when an extent expression names one
/// bound to a whole shape, which no expression can spell.
fn substituted(ty: &Type, by: &Substitution) -> Option<Type> {
    let of = |ty: &Type| substituted(ty, by);
    let boxed = |ty: &Type| of(ty).map(Box::new);
    Some(match ty {
        Type::Named(name) => match by.get(&name.name) {
            Some(GenericArg::Type(bound)) => bound.clone(),
            _ => ty.clone(),
        },
        Type::Reference {
            inner,
            mutable,
            lifetime,
            span,
        } => Type::Reference {
            inner: boxed(inner)?,
            mutable: *mutable,
            lifetime: lifetime.clone(),
            span: *span,
        },
        Type::Array {
            element,
            size,
            span,
        } => Type::Array {
            element: boxed(element)?,
            size: match size {
                ArraySize::Const(name) => match by.get(&name.name) {
                    Some(GenericArg::Type(Type::Named(bound))) => ArraySize::Const(bound.clone()),
                    Some(GenericArg::Const { value, .. }) => {
                        ArraySize::Literal(u64::try_from(*value).ok()?)
                    }
                    _ => size.clone(),
                },
                ArraySize::Literal(_) => size.clone(),
            },
            span: *span,
        },
        Type::Tuple { elements, span } => Type::Tuple {
            elements: elements.iter().map(of).collect::<Option<_>>()?,
            span: *span,
        },
        Type::Generic {
            name,
            args,
            lifetimes,
            span,
        } => Type::Generic {
            name: name.clone(),
            args: args
                .iter()
                .map(|arg| substituted_arg(arg, by))
                .collect::<Option<_>>()?,
            lifetimes: lifetimes.clone(),
            span: *span,
        },
        Type::Tensor {
            element_type,
            shape,
            span,
        } => Type::Tensor {
            element_type: boxed(element_type)?,
            shape: substituted_shape(shape, by)?,
            span: *span,
        },
        _ => ty.clone(),
    })
}

/// A size parameter passed on parses as a type of its name, so a name may stand for either.
fn substituted_arg(arg: &GenericArg, by: &Substitution) -> Option<GenericArg> {
    Some(match arg {
        GenericArg::Type(Type::Named(name)) if by.contains_key(&name.name) => {
            by.get(&name.name)?.clone()
        }
        GenericArg::Type(ty) => GenericArg::Type(substituted(ty, by)?),
        GenericArg::Const { .. } => arg.clone(),
        GenericArg::Shape { dims, span } => GenericArg::Shape {
            dims: substituted_shape(dims, by)?,
            span: *span,
        },
    })
}

fn substituted_shape(shape: &[TensorDim], by: &Substitution) -> Option<Vec<TensorDim>> {
    let mut axes = Vec::with_capacity(shape.len());
    for axis in shape {
        let extent = match &axis.extent {
            TensorExtent::Param(name) => match by.get(&name.name) {
                Some(GenericArg::Type(Type::Named(bound))) => TensorExtent::Param(bound.clone()),
                Some(GenericArg::Const { value, .. }) => {
                    TensorExtent::Literal(usize::try_from(*value).ok()?)
                }
                _ => axis.extent.clone(),
            },
            TensorExtent::Splice(name) => match by.get(&name.name) {
                Some(GenericArg::Type(Type::Named(bound))) => TensorExtent::Splice(bound.clone()),
                Some(GenericArg::Shape { dims, .. }) => {
                    axes.extend(dims.iter().cloned());
                    continue;
                }
                _ => axis.extent.clone(),
            },
            TensorExtent::Expr(expr) => TensorExtent::Expr(Box::new(substituted_extent(expr, by)?)),
            _ => axis.extent.clone(),
        };
        axes.push(TensorDim {
            name: axis.name.clone(),
            extent,
        });
    }
    Some(axes)
}

fn substituted_extent(expr: &Expr, by: &Substitution) -> Option<Expr> {
    let of = |expr: &Expr| substituted_extent(expr, by);
    Some(match expr {
        Expr::Identifier(name) => match by.get(&name.name) {
            Some(GenericArg::Type(Type::Named(bound))) => Expr::Identifier(bound.clone()),
            Some(GenericArg::Const { value, .. }) => {
                Expr::Literal(Literal::Integer(*value, None), name.span)
            }
            Some(_) => return None,
            None => expr.clone(),
        },
        Expr::Paren(inner, span) => Expr::Paren(Box::new(of(inner)?), *span),
        Expr::Binary {
            left,
            op,
            right,
            span,
        } => Expr::Binary {
            left: Box::new(of(left)?),
            op: *op,
            right: Box::new(of(right)?),
            span: *span,
        },
        // `S.count()` and `S.rank()`.
        Expr::Call {
            func,
            type_args,
            args,
            arg_labels,
            span,
        } => {
            let Expr::FieldAccess {
                object,
                field,
                span: at,
            } = &**func
            else {
                return Some(expr.clone());
            };
            Expr::Call {
                func: Box::new(Expr::FieldAccess {
                    object: Box::new(of(object)?),
                    field: field.clone(),
                    span: *at,
                }),
                type_args: type_args.clone(),
                args: args.clone(),
                arg_labels: arg_labels.clone(),
                span: *span,
            }
        }
        _ => expr.clone(),
    })
}

/// What the gradient of the `wrt:` entry `entry` is named, when it is a field path.
fn field_name(entry: &Expr) -> Option<String> {
    let path = super::field_path(entry).filter(|path| !path.is_empty())?;
    Some(field_key(&path))
}

fn void(span: Span) -> Type {
    Type::Named(Identifier {
        name: "void".to_string(),
        span,
    })
}

/// Whether a `@grad` function or method takes a function value.
pub(crate) fn grad_takes_functions(items: &[Item]) -> bool {
    let takes = |attributes: &[Attribute], params: &[Parameter]| {
        is_grad(attributes)
            && params
                .iter()
                .any(|param| matches!(param.ty, Type::Function { .. }))
    };
    items.iter().any(|item| match item {
        Item::Function(func) => takes(&func.attributes, &func.params),
        Item::Impl(def) => def
            .methods
            .iter()
            .any(|method| takes(&method.attributes, &method.params)),
        _ => false,
    })
}
