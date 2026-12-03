//! The tensor reductions `.sum()`, `.mean()`, `.max()`, and `.min()`, and the positions
//! `.argmax()` and `.argmin()`.
//!
//! Reached from the method-call arm of `lower_expr`, before the arguments are lowered:
//! an `axis:` argument may be a dimension NAME, which resolves against the receiver's own
//! shape and would be an unresolved variable if it reached `lower_expr`.
//!
//! The type checker has already validated the call, so an axis that does not resolve here
//! is a divergence between the two surfaces and becomes a `LoweringError`, as this
//! slice's CONTEXT.md requires.

use ast_types::Expr;
use neuro_hir::{AxisNames, HirExpr, HirExprKind, HirExtent, HirReduceOp, HirType};
use shared_types::Span;

use crate::tensor_shape::const_integer;
use crate::tensor_sort::const_boolean;
use crate::{Lowerer, LoweringError, instance_check, malformed};

pub(crate) const SUM_METHOD: &str = "sum";
pub(crate) const MEAN_METHOD: &str = "mean";
pub(crate) const MAX_METHOD: &str = "max";
pub(crate) const MIN_METHOD: &str = "min";
pub(crate) const ARGMAX_METHOD: &str = "argmax";
pub(crate) const ARGMIN_METHOD: &str = "argmin";

/// The longest axis an `i32` position reaches into.
pub(crate) const INDEX_AXIS_MAX: usize = i32::MAX as usize;

/// Whether `method` names one of the four reductions or one of the two positions.
pub(crate) fn is_reduce_method(method: &str) -> bool {
    matches!(
        method,
        SUM_METHOD | MEAN_METHOD | MAX_METHOD | MIN_METHOD | ARGMAX_METHOD | ARGMIN_METHOD
    )
}

impl Lowerer {
    /// Lower one reduction into a [`HirExprKind::TensorReduce`].
    ///
    /// The receiver is left as it is: a reduction reads the buffer it summarises, so
    /// unlike a shape cast it moves nothing and the receiver keeps its binding.
    pub(crate) fn lower_tensor_reduce(
        &mut self,
        receiver: HirExpr,
        method: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<HirExpr, LoweringError> {
        let HirType::Tensor {
            element,
            shape,
            names,
        } = receiver.ty.referent().clone()
        else {
            return Err(malformed(format!(
                "`.{method}` reached lowering on a non-tensor receiver"
            )));
        };
        let op = reduce_op(method)?;

        let Some(entry) = args.first() else {
            // Only a static empty axis is refused here; a dynamic one is checked where its
            // count is first known.
            if shape.contains(&Some(0)) {
                return Err(empty_run(method, span));
            }
            return Ok(HirExpr::new(
                HirExprKind::TensorReduce {
                    receiver: Box::new(receiver),
                    op,
                    axis: None,
                },
                (*element).clone(),
                span,
            ));
        };

        let axis = resolve_axis(shape.len(), &names, entry, method)?;
        if shape[axis] == Some(0) {
            return Err(empty_run(method, span));
        }
        let position = matches!(op, HirReduceOp::ArgMax | HirReduceOp::ArgMin);
        // The checker measures a concrete axis; one sized by an extent parameter is measured
        // here, at its instance, and a dynamic one where the call runs.
        if position && shape[axis].is_some_and(|extent| extent > INDEX_AXIS_MAX) {
            return Err(instance_check(
                format!(
                    "`.{method}()` answers with `i32` positions, and the axis it reads is \
                     longer than 2147483647 elements at this instance"
                ),
                span,
            ));
        }
        let keep = args.get(1).and_then(const_boolean).unwrap_or(false);
        let element = match position {
            true => Box::new(HirType::I32),
            false => element,
        };
        let mut result_shape = shape;
        result_shape.remove(axis);
        let mut result_names = names.0;
        let kept_name = result_names.remove(axis);
        let reduce = HirExpr::new(
            HirExprKind::TensorReduce {
                receiver: Box::new(receiver),
                op,
                axis: Some(axis),
            },
            HirType::Tensor {
                element: element.clone(),
                shape: result_shape.clone(),
                names: AxisNames(result_names.clone()),
            },
            span,
        );
        if !keep {
            return Ok(reduce);
        }
        // `keep: true` re-describes the reduced tensor with the axis back at extent 1, under
        // its own name: the elements stay where they are, so no element moves.
        let dims = result_shape
            .iter()
            .enumerate()
            .filter(|(_, extent)| extent.is_none())
            .map(|(axis, _)| HirExtent::Axis { operand: 0, axis })
            .collect();
        result_shape.insert(axis, Some(1));
        result_names.insert(axis, kept_name);
        Ok(HirExpr::new(
            HirExprKind::TensorShapeCast {
                receiver: Box::new(reduce),
                permutation: None,
                dims,
            },
            HirType::Tensor {
                element,
                shape: result_shape,
                names: AxisNames(result_names),
            },
            span,
        ))
    }
}

/// A reduction over no elements. The checker refuses one over concrete extents; over
/// extent parameters or a splice the run length first exists at an instance.
fn empty_run(method: &str, span: Span) -> LoweringError {
    instance_check(
        format!(
            "`.{method}()` reduces over no elements at this instance, so it has no value to \
             produce; reduce a tensor whose reduced axis is non-empty"
        ),
        span,
    )
}

fn reduce_op(method: &str) -> Result<HirReduceOp, LoweringError> {
    match method {
        SUM_METHOD => Ok(HirReduceOp::Sum),
        MEAN_METHOD => Ok(HirReduceOp::Mean),
        MAX_METHOD => Ok(HirReduceOp::Max),
        MIN_METHOD => Ok(HirReduceOp::Min),
        ARGMAX_METHOD => Ok(HirReduceOp::ArgMax),
        ARGMIN_METHOD => Ok(HirReduceOp::ArgMin),
        other => Err(malformed(format!("`.{other}` is not a reduction"))),
    }
}

/// The receiver axis an `axis:` argument names: a dimension name, a non-negative index,
/// or a negative index counting from the end.
fn resolve_axis(
    rank: usize,
    names: &AxisNames,
    entry: &Expr,
    method: &str,
) -> Result<usize, LoweringError> {
    if let Expr::Identifier(ident) = entry {
        return names.position_of(&ident.name).ok_or_else(|| {
            malformed(format!(
                "`.{method}` reached lowering naming dimension '{}', which its receiver's \
                 type does not declare",
                ident.name
            ))
        });
    }
    let value = const_integer(entry).ok_or_else(|| {
        malformed(format!(
            "`.{method}` reached lowering with a non-constant axis"
        ))
    })?;
    let rank = i128::try_from(rank).map_err(|_| {
        malformed(format!(
            "`.{method}` reached lowering on an unrepresentable rank"
        ))
    })?;
    let resolved = if value < 0 { value + rank } else { value };
    usize::try_from(resolved)
        .ok()
        .filter(|axis| i128::try_from(*axis).is_ok_and(|axis| axis < rank))
        .ok_or_else(|| {
            malformed(format!(
                "`.{method}` reached lowering with axis {value} out of range"
            ))
        })
}
