//! Joining and splitting tensors: `Tensor::concat`, `Tensor::stack` and `.split_at`.
//!
//! Reached from the associated-call and method-call arms of `lower_expr`, before the
//! arguments are lowered: an `axis:` may be a dimension NAME and `at:` a constant over the
//! instance's extents, so neither is a value.
//!
//! A join becomes a [`HirExprKind::TensorJoin`]. A split needs no node of its own: its two
//! halves are the two slices `t[.., ..at, ..]` and `t[.., at.., ..]` of the receiver, bound
//! once, so the halves are copies and the receiver is released where the binding is.

use ast_types::Expr;
use neuro_hir::{AxisNames, HirExpr, HirExprKind, HirStmt, HirTensorAxis, HirType};
use shared_types::Span;

use crate::extents::variable;
use crate::tensor_index::dynamic_axis_check;
use crate::tensor_sort::resolve_axis;
use crate::{Lowerer, LoweringError, instance_check, malformed};

pub(crate) const CONCAT_FUNCTION: &str = "concat";
pub(crate) const STACK_FUNCTION: &str = "stack";
pub(crate) const SPLIT_AT_METHOD: &str = "split_at";

/// How many constants deep `at:` folds; the checker uses the same bound.
const CONST_FOLD_DEPTH: u32 = 64;

/// Whether `function` names one of the two joins.
pub(crate) fn is_join_function(function: &str) -> bool {
    matches!(function, CONCAT_FUNCTION | STACK_FUNCTION)
}

/// A tensor type's element, shape and names, or `None` for any other type. A borrow of a
/// tensor answers for the tensor, since a join only reads its parts.
fn tensor_parts(ty: &HirType) -> Option<(&HirType, &[Option<usize>], &AxisNames)> {
    match ty.referent() {
        HirType::Tensor {
            element,
            shape,
            names,
        } => Some((element, shape, names)),
        _ => None,
    }
}

/// The range covering a whole axis of `extent`, or the open axis when it is dynamic.
fn whole(extent: Option<usize>) -> HirTensorAxis {
    match extent {
        Some(end) => HirTensorAxis::Range {
            start: 0,
            end,
            reversed: false,
            step: 1,
        },
        None => HirTensorAxis::From { start: 0 },
    }
}

impl Lowerer {
    /// Lower `Tensor::concat(parts, axis:)` or `Tensor::stack(parts, axis:)`.
    pub(crate) fn lower_tensor_join(
        &mut self,
        function: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<HirExpr, LoweringError> {
        let [Expr::ArrayLiteral { elements, .. }, rest @ ..] = args else {
            return Err(malformed(format!(
                "`Tensor::{function}` reached lowering without its array of parts"
            )));
        };
        let parts = elements
            .iter()
            .map(|part| self.lower_expr(part, None))
            .collect::<Result<Vec<_>, _>>()?;
        let Some((element, first, _)) = parts.first().and_then(|part| tensor_parts(&part.ty))
        else {
            return Err(malformed(format!(
                "`Tensor::{function}` reached lowering with no tensor part"
            )));
        };
        let (element, rank) = (element.clone(), first.len());
        let new_axis = function == STACK_FUNCTION;

        // Every axis takes the first extent and the first name any part gives it; the checker
        // made the parts agree, so only a concat's joined axis differs between them.
        let mut shape: Vec<Option<usize>> = first.to_vec();
        let mut names: Vec<Option<String>> = vec![None; rank];
        for part in &parts {
            let Some((_, extents, part_names)) = tensor_parts(&part.ty) else {
                return Err(malformed(format!(
                    "`Tensor::{function}` reached lowering with a part that is no tensor"
                )));
            };
            if extents.len() != rank {
                return Err(malformed(format!(
                    "`Tensor::{function}` reached lowering with parts of different ranks"
                )));
            }
            for (slot, name) in names.iter_mut().zip(&part_names.0) {
                if slot.is_none() {
                    slot.clone_from(name);
                }
            }
        }
        let result_rank = if new_axis { rank + 1 } else { rank };
        let axis_names = AxisNames(names.clone());
        let axis = match new_axis {
            // A stack's axis is a position in the result, where the new axis has no name.
            true => resolve_axis(result_rank, &AxisNames::default(), rest.first(), function)?,
            false => resolve_axis(rank, &axis_names, rest.first(), function)?,
        };
        if new_axis {
            shape.insert(axis, Some(parts.len()));
            names.insert(axis, None);
        } else {
            shape[axis] = parts.iter().try_fold(0, |sum, part| {
                tensor_parts(&part.ty)?.1[axis].map(|extent| sum + extent)
            });
        }
        let ty = HirType::Tensor {
            element: Box::new(element),
            shape,
            names: AxisNames(names),
        };
        let kind = HirExprKind::TensorJoin {
            parts,
            axis,
            new_axis,
        };
        Ok(HirExpr::new(kind, ty, span))
    }

    /// Lower `receiver.split_at(axis:, at:)` into `{ val t = receiver; (t[..at], t[at..]) }`
    /// along `axis`. On a dynamic axis the first half's end is checked against the extent, so
    /// `at` past the end panics before either half is read.
    pub(crate) fn lower_split_at(
        &mut self,
        receiver: HirExpr,
        args: &[Expr],
        span: Span,
    ) -> Result<HirExpr, LoweringError> {
        let Some((element, shape, names)) = tensor_parts(&receiver.ty) else {
            return Err(malformed(
                "`.split_at` reached lowering on a non-tensor receiver".to_string(),
            ));
        };
        let (element, shape, names) = (element.clone(), shape.to_vec(), names.clone());
        let axis = resolve_axis(shape.len(), &names, args.first(), SPLIT_AT_METHOD)?;
        let at = args
            .get(1)
            .and_then(|entry| self.reshape_extent(entry, CONST_FOLD_DEPTH))
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| {
                malformed("`.split_at` reached lowering with no constant `at:`".to_string())
            })?;
        if let Some(extent) = shape[axis]
            && at > extent
        {
            return Err(instance_check(
                format!(
                    "`.split_at(at: {at})` splits past the end of an axis of {extent} at this \
                     instance; `at` is at most the axis's extent"
                ),
                span,
            ));
        }

        let source = self.fresh_extent_temp();
        let object = variable(&source, receiver.ty.clone(), span);
        let half = |cut: HirTensorAxis, extent: Option<usize>| {
            let axes = shape
                .iter()
                .enumerate()
                .map(|(index, whole_extent)| match index == axis {
                    true => cut.clone(),
                    false => whole(*whole_extent),
                })
                .collect();
            let mut extents = shape.clone();
            extents[axis] = extent;
            let ty = HirType::Tensor {
                element: Box::new(element.clone()),
                shape: extents,
                names: names.clone(),
            };
            let kind = HirExprKind::TensorIndex {
                object: Box::new(object.clone()),
                axes,
            };
            HirExpr::new(kind, ty, span)
        };
        let head = HirTensorAxis::Range {
            start: 0,
            end: at,
            reversed: false,
            step: 1,
        };
        let tail = match shape[axis] {
            Some(end) => HirTensorAxis::Range {
                start: at,
                end,
                reversed: false,
                step: 1,
            },
            None => HirTensorAxis::From { start: at },
        };
        let check = match shape[axis] {
            Some(_) => None,
            None => dynamic_axis_check(&head, &object, axis, span),
        };
        let first = half(head, Some(at));
        let second = half(tail, shape[axis].map(|extent| extent - at));
        let ty = HirType::Tuple(vec![first.ty.clone(), second.ty.clone()]);
        let mut stmts = vec![HirStmt::VarDecl {
            name: source,
            ty: receiver.ty.clone(),
            init: Some(receiver),
            mutable: false,
            span,
        }];
        stmts.extend(check);
        let pair = HirExprKind::TupleLiteral {
            elements: vec![first, second],
        };
        stmts.push(HirStmt::Expr(HirExpr::new(pair, ty.clone(), span)));
        Ok(HirExpr::new(HirExprKind::Block { stmts }, ty, span))
    }
}
