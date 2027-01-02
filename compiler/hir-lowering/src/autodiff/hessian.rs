//! `@grad(order: 2)`: the Hessian-vector product of each differentiated parameter, and the
//! Hessian assembled from it one row at a time.

use std::collections::HashMap;

use ast_types::BinaryOp;
use neuro_hir::{
    HirExpr, HirExprKind, HirFunction, HirParam, HirPlace, HirStmt, HirTarget, HirTensorAxis,
    HirType,
};
use shared_types::Literal;

use crate::LoweringError;

use super::emit::{self, Emitter};
use super::tape::{Functions, Leaf, Rerun};
use super::{Gradient, REVERSE_PREFIX, Wrt, WrtField, callee, differentiate, tangent};

/// Joins a derivative's key to a parameter in the name of that parameter's Hessian-vector
/// product, `__<key>__hvp__<param>`.
const HVP_INFIX: &str = "__hvp__";

/// The direction a Hessian-vector product multiplies the Hessian by.
const DIRECTION: &str = "__ad_direction";

/// `__<key>__hvp__<param>`: the product of `gradient`'s parameter's Hessian with a
/// direction `v`, taking `primal`'s parameters (function-typed ones aside, which `bound` has
/// given their targets), `extra`, and `v` last. `gradient` may be one of `fields` rather than
/// a parameter's.
///
/// The Hessian is the derivative of the gradient, so this is the tangent along `v` of a first
/// derivative taken with respect to that one parameter.
#[expect(
    clippy::too_many_arguments,
    reason = "each is a separate part of what is derived"
)]
pub(super) fn hessian_vector_product(
    primal: &HirFunction,
    key: &str,
    functions: &Functions<'_>,
    bound: &HashMap<String, Leaf>,
    gradient: &Gradient,
    extra: &[HirParam],
    fields: &[WrtField],
    rerun: Rerun,
) -> Result<HirFunction, LoweringError> {
    let span = primal.span;
    // What the Hessian's loop cannot pass by value on every call is taken by shared borrow,
    // and the body reads it through the borrow.
    let mut bound = bound.clone();
    let mut lent = primal.clone();
    for param in &mut lent.params {
        if is_repeated(&param.ty) || matches!(param.ty, HirType::Function { .. }) {
            continue;
        }
        param.ty = shared(param.ty.clone());
        let leaf = Leaf::Var {
            name: param.name.clone(),
            ty: param.ty.clone(),
        };
        let _ = bound.insert(param.name.clone(), leaf);
    }
    let field: Vec<WrtField> = fields
        .iter()
        .filter(|field| field.name == gradient.field)
        .cloned()
        .collect();
    let wrt = Wrt {
        params: match field.is_empty() {
            true => vec![gradient.field.clone()],
            false => Vec::new(),
        },
        fields: Vec::new(),
    };
    let first = differentiate(&lent, functions, &bound, &wrt, &field, rerun)?;
    let [moved] = first.gradients.as_slice() else {
        return Err(LoweringError::Malformed {
            detail: format!("the Hessian of '{}' took other gradients", gradient.field),
        });
    };
    // The tangent is made from the bodies of the functions the derivative calls.
    let ready = callee::derive_callees(functions)?;

    let direction = HirParam {
        name: DIRECTION.to_string(),
        ty: match &gradient.ty {
            tensor @ HirType::Tensor { .. } => shared(tensor.clone()),
            scalar => scalar.clone(),
        },
        span,
    };
    let mut params: Vec<HirParam> = lent
        .params
        .iter()
        .filter(|param| !matches!(param.ty, HirType::Function { .. }))
        .cloned()
        .collect();
    params.extend_from_slice(extra);
    let wanted = tangent::Gradient {
        stmts: &first.em.stmts,
        seed: &moved.read_as,
        direction: &direction,
        params: &params,
        value: &moved.value,
    };
    let body = tangent::product(functions, &wanted, span)?;
    functions.calls.borrow_mut().hand_back(ready);
    params.push(direction);
    Ok(HirFunction {
        result_extents: Vec::new(),
        name: format!("{REVERSE_PREFIX}{key}{HVP_INFIX}{}", gradient.field),
        params,
        return_type: gradient.ty.clone(),
        body,
        target: HirTarget::Host,
        span,
    })
}

fn shared(ty: HirType) -> HirType {
    HirType::Reference {
        inner: Box::new(ty),
        mutable: false,
    }
}

/// Emit into `em` the Hessian of a parameter of type `ty`, one row per element:
/// row `i` is `hvp` along the `i`-th unit direction. The rows are written into an `[n, n]`
/// tensor, which is then re-described at `S ++ S`.
// shortcut: n Hessian-vector products, each running the derivative again, so the Hessian costs
// n times the derivative; carrying several tangents at once is the upgrade if large Hessians
// need it.
pub(super) fn assemble_hessian(
    em: &mut Emitter,
    primal: &HirFunction,
    hvp: &HirFunction,
    ty: &HirType,
) -> Result<Leaf, LoweringError> {
    let span = em.span();
    // Each parameter as the derivative holds it: the primal's own, then the extra ones.
    let mut args = Vec::with_capacity(hvp.params.len());
    for param in &hvp.params[..hvp.params.len().saturating_sub(1)] {
        let held = primal.params.iter().find(|held| held.name == param.name);
        args.push(repeated_argument(held.unwrap_or(param), &param.ty));
    }
    let callee = HirExpr::new(
        HirExprKind::Variable(hvp.name.clone()),
        HirType::Function {
            params: hvp.params.iter().map(|param| param.ty.clone()).collect(),
            ret: Box::new(ty.clone()),
        },
        span,
    );
    // A number's second derivative is the one product along `1`.
    let Some((element, extents)) = emit::tensor_parts(ty) else {
        args.push(emit::operand(&em.float(1.0, ty), span));
        let value = em.fresh();
        let call = HirExprKind::Call {
            callee: Box::new(callee),
            args,
        };
        em.declare(value.clone(), HirExpr::new(call, ty.clone(), span));
        return Ok(Leaf::Var {
            name: value,
            ty: ty.clone(),
        });
    };
    let element = element.clone();
    let hessian_ty = emit::tensor_type(&element, &[extents.as_slice(), &extents].concat());
    let count = extents.iter().product::<usize>();
    let flat_ty = emit::tensor_type(&element, &[count]);
    let square_ty = emit::tensor_type(&element, &[count, count]);
    let variable = |name: &str, ty: &HirType| {
        HirExpr::new(HirExprKind::Variable(name.to_string()), ty.clone(), span)
    };

    let size = em.fresh();
    em.declare(
        size.clone(),
        em.count(i128::try_from(count).unwrap_or(i128::MAX)),
    );
    let square = em.fresh();
    let zero = em.zero(&square_ty)?;
    em.declare_mut(square.clone(), zero);
    let row = em.fresh();
    em.declare_mut(row.clone(), em.count(0));
    let (rows, ()) = em.nested(|em| {
        let unit = em.fresh();
        let zero = em.zero(&flat_ty)?;
        em.declare_mut(unit.clone(), zero);
        em.push(HirStmt::Assign {
            place: HirPlace::TensorIndex {
                object: Box::new(variable(&unit, &flat_ty)),
                axes: vec![HirTensorAxis::Position(variable(&row, &HirType::I64))],
                ty: element.clone(),
            },
            value: HirExpr::new(
                HirExprKind::Literal(Literal::Float(1.0, None)),
                element.clone(),
                span,
            ),
            span,
        });
        let unit = Leaf::Var {
            name: unit,
            ty: flat_ty.clone(),
        };
        let direction = em.reshape(&unit, ty.clone())?;
        let mut call_args = args.clone();
        call_args.push(emit::operand(&direction, span));
        let product = em.fresh();
        em.declare(
            product.clone(),
            HirExpr::new(
                HirExprKind::Call {
                    callee: Box::new(callee.clone()),
                    args: call_args,
                },
                ty.clone(),
                span,
            ),
        );
        let product = Leaf::Var {
            name: product,
            ty: ty.clone(),
        };
        let flat = em.reshape(&product, flat_ty.clone())?;
        let column = em.fresh();
        em.declare_mut(column.clone(), em.count(0));
        let (columns, ()) = em.nested(|em| {
            let at = |name: &str| HirTensorAxis::Position(variable(name, &HirType::I64));
            em.push(HirStmt::Assign {
                place: HirPlace::TensorIndex {
                    object: Box::new(variable(&square, &square_ty)),
                    axes: vec![at(&row), at(&column)],
                    ty: element.clone(),
                },
                value: HirExpr::new(
                    HirExprKind::TensorIndex {
                        object: Box::new(emit::operand(&flat, span)),
                        axes: vec![at(&column)],
                    },
                    element.clone(),
                    span,
                ),
                span,
            });
            em.step(&column, 1);
            Ok(())
        })?;
        em.push(HirStmt::While {
            label: None,
            condition: em.compare(BinaryOp::Less, &column, Some(&size)),
            body: columns,
            span,
        });
        em.step(&row, 1);
        Ok(())
    })?;
    em.push(HirStmt::While {
        label: None,
        condition: em.compare(BinaryOp::Less, &row, Some(&size)),
        body: rows,
        span,
    });
    let square = Leaf::Var {
        name: square,
        ty: square_ty,
    };
    em.reshape(&square, hessian_ty)
}

/// Whether the Hessian's loop passes a parameter of type `ty` as it is on every call.
fn is_repeated(ty: &HirType) -> bool {
    matches!(
        ty,
        HirType::Reference { .. } | HirType::Bool | HirType::Char
    ) || crate::is_numeric(ty)
}

/// What the Hessian's loop passes for `param` on every one of its calls, each taking it at
/// type `ty`: a borrow of it, a copy of a tensor a closure captured, or the value as it is.
fn repeated_argument(param: &HirParam, ty: &HirType) -> HirExpr {
    let span = param.span;
    let read = HirExpr::new(
        HirExprKind::Variable(param.name.clone()),
        param.ty.clone(),
        span,
    );
    if *ty != param.ty {
        let kind = HirExprKind::Reference {
            operand: Box::new(read),
            mutable: false,
        };
        return HirExpr::new(kind, ty.clone(), span);
    }
    let held = Leaf::Var {
        name: param.name.clone(),
        ty: ty.clone(),
    };
    match ty {
        HirType::Tensor { .. } => emit::copied(&held, span),
        _ => read,
    }
}
