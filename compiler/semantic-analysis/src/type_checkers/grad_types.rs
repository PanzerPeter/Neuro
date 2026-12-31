//! What `grad(f(args))` returns, built from `f`'s declaration.
//!
//! The pair is the call's result and the gradient. One differentiated parameter gives its
//! tangent bare; several give the struct `f::Grad`, declared here as an ordinary struct of
//! `f`'s own generic parameters, so an instance of `f` has its instance of it. `order: 2`
//! adds the Hessian, in the same form. `hir-lowering` holds a copy of these rules
//! (`autodiff/types.rs`): the two must agree on names, fields and order.

use std::borrow::Cow;

use ast_types::{
    Attribute, Expr, FieldDef, FunctionDef, GenericArg, Item, Parameter, StructDef, TensorDim,
    TensorExtent, Type,
};
use shared_types::{Identifier, Literal, Span};

use super::grad::{GRAD_ATTRIBUTE, ORDER_LABEL, RECEIVER, SECOND_ORDER, WRT_LABEL, grad_attribute};

fn is_grad(attributes: &[Attribute]) -> bool {
    grad_attribute(attributes).is_some()
}

/// The last segment of the struct holding several gradients, `loss::Grad`.
pub(super) const GRADIENT: &str = "Grad";
/// The last segment of the struct holding several Hessians, `loss::Hessian`.
pub(super) const HESSIAN: &str = "Hessian";

pub(super) fn struct_name(owner: &str, kind: &str) -> String {
    format!("{owner}::{kind}")
}

/// Whether `ty`, looking through a borrow, is a float scalar or a float tensor.
pub(super) fn is_float_value(ty: &Type) -> bool {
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

fn derivative_kinds(func: &FunctionDef) -> &'static [&'static str] {
    match is_second_order(&func.attributes) {
        true => &[GRADIENT, HESSIAN],
        false => &[GRADIENT],
    }
}

/// `items` with the gradient structs of every `@grad` function declared beside it.
pub(crate) fn with_gradient_structs(items: &[Item]) -> Cow<'_, [Item]> {
    let declared: Vec<Item> = items
        .iter()
        .filter_map(|item| match item {
            Item::Function(func) if is_grad(&func.attributes) => Some(func),
            _ => None,
        })
        .flat_map(gradient_structs)
        .map(Item::Struct)
        .collect();
    if declared.is_empty() {
        return Cow::Borrowed(items);
    }
    Cow::Owned(items.iter().cloned().chain(declared).collect())
}

fn gradient_structs(func: &FunctionDef) -> Vec<StructDef> {
    let params = differentiated(&func.params, &func.attributes);
    if params.len() < 2 {
        return Vec::new();
    }
    let field = |param: &Parameter, kind: &str| FieldDef {
        name: param.name.clone(),
        exported: true,
        ty: derivative_type(&param.ty, kind),
        span: param.span,
    };
    derivative_kinds(func)
        .iter()
        .map(|kind| StructDef {
            name: Identifier {
                name: struct_name(&func.name.name, kind),
                span: func.name.span,
            },
            exported: func.exported,
            module: func.module,
            generics: func.generics.clone(),
            lifetimes: Vec::new(),
            where_predicates: Vec::new(),
            // An extent known only at run time is refused at the signature.
            fields: params
                .iter()
                .filter(|param| has_static_shape(&param.ty))
                .map(|param| field(param, kind))
                .collect(),
            attributes: Vec::new(),
            span: func.span,
        })
        .collect()
}

/// The type of `grad(f(args))` for the free function `func`, over its own generic
/// parameters: `(result, gradient)`, and the Hessian last under `order: 2`.
pub(crate) fn gradient_result(func: &FunctionDef) -> Type {
    let span = func.name.span;
    let params = differentiated(&func.params, &func.attributes);
    let result = func.return_type.clone().unwrap_or_else(|| void(span));
    let mut elements = vec![result];
    for kind in derivative_kinds(func) {
        elements.push(match params.as_slice() {
            [param] => derivative_type(&param.ty, kind),
            _ => applied(&struct_name(&func.name.name, kind), func, span),
        });
    }
    Type::Tuple { elements, span }
}

fn void(span: Span) -> Type {
    Type::Named(Identifier {
        name: "void".to_string(),
        span,
    })
}

/// The struct `name` at `func`'s own generic parameters.
fn applied(name: &str, func: &FunctionDef, span: Span) -> Type {
    let name = Identifier {
        name: name.to_string(),
        span,
    };
    if func.generics.is_empty() {
        return Type::Named(name);
    }
    Type::Generic {
        name,
        args: func
            .generics
            .iter()
            .map(|param| GenericArg::Type(Type::Named(param.name.clone())))
            .collect(),
        lifetimes: Vec::new(),
        span,
    }
}
