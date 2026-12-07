// The run-time extents of an outlined body's result: which operand walks each dynamic axis,
// and how a part, a reduction or an aligned axis derives its extent.

use super::OPERAND_PREFIX;
use ast_types::BinaryOp;
use neuro_hir::{HirExpr, HirExprKind, HirExtent, HirTensorAxis, HirType};

/// The run-time extent of each dynamic axis of an outlined body's result, in the order the
/// result type lists them (a tuple result's parts in order). Every such axis is walked by
/// some operand, so [`extent_of`] finds it.
pub(super) fn result_extents(body: &HirExpr) -> Vec<HirExtent> {
    let parts: Vec<&HirType> = match &body.ty {
        HirType::Tuple(parts) => parts.iter().collect(),
        other => vec![other],
    };
    let mut extents = Vec::new();
    for part in parts {
        let HirType::Tensor { shape, .. } = part.referent() else {
            continue;
        };
        for (axis, extent) in shape.iter().enumerate() {
            if extent.is_none()
                && let Some(found) = extent_of(body, axis)
            {
                extents.push(found);
            }
        }
    }
    extents
}

/// The run-time extent of axis `axis` of the tensor `expr` computes, as a function of the
/// operands the outlined body names (`__operandN`). An element-wise operation takes the
/// extent of an operand that walks the axis itself, counted from the trailing axis, so a
/// dynamic axis is never stretched.
pub(super) fn extent_of(expr: &HirExpr, axis: usize) -> Option<HirExtent> {
    match &expr.kind {
        HirExprKind::Variable(name) => {
            let operand = name.strip_prefix(OPERAND_PREFIX)?.parse::<usize>().ok()?;
            Some(HirExtent::Axis { operand, axis })
        }
        HirExprKind::Binary {
            op: BinaryOp::MatMul,
            left,
            right,
        } => {
            let rank = rank_of(&expr.ty)?;
            if axis + 2 == rank {
                return extent_of(left, rank_of(&left.ty)?.checked_sub(2)?);
            }
            if axis + 1 == rank {
                return extent_of(right, rank_of(&right.ty)?.checked_sub(1)?);
            }
            // A batch axis is walked by whichever operand has it, counted from the trailing one.
            aligned_extent(&[&**left, &**right], rank, axis, 2)
        }
        HirExprKind::Binary { left, right, .. } => {
            let rank = rank_of(&expr.ty)?;
            aligned_extent(&[&**left, &**right], rank, axis, 0)
        }
        HirExprKind::TensorShapeCast {
            receiver,
            permutation: Some(order),
            ..
        } => extent_of(receiver, *order.get(axis)?),
        HirExprKind::TensorIndex { object, axes } => {
            let mut survivor = 0;
            for (position, index) in axes.iter().enumerate() {
                if matches!(index, HirTensorAxis::Position(_)) {
                    continue;
                }
                if survivor == axis {
                    return match index {
                        HirTensorAxis::From { start: 0 } => extent_of(object, position),
                        HirTensorAxis::From { start } => Some(HirExtent::Sub(
                            Box::new(extent_of(object, position)?),
                            Box::new(HirExtent::Constant(*start as u64)),
                        )),
                        _ => None,
                    };
                }
                survivor += 1;
            }
            None
        }
        HirExprKind::Math { operand, .. } | HirExprKind::Cast { value: operand } => {
            extent_of(operand, axis)
        }
        HirExprKind::TensorEinsum {
            operands,
            inputs,
            output,
            ..
        } => {
            let letter = *output.get(axis)?;
            for (operand, subscript) in operands.iter().zip(inputs) {
                if let Some(position) = subscript.iter().position(|index| *index == letter) {
                    return extent_of(operand, position);
                }
            }
            None
        }
        HirExprKind::TensorReduce {
            receiver,
            axis: Some(reduced),
            ..
        } => extent_of(receiver, if axis < *reduced { axis } else { axis + 1 }),
        // The joined axis of a concat is the parts' extents added up; any other axis is one
        // every part has, at its own position.
        HirExprKind::TensorJoin {
            parts,
            axis: joined,
            new_axis,
        } => {
            if axis == *joined && !new_axis {
                return parts.iter().try_fold(HirExtent::Constant(0), |sum, part| {
                    let extent = match part_extent(part, axis) {
                        Some(Some(value)) => HirExtent::Constant(value as u64),
                        Some(None) => extent_of(part, axis)?,
                        None => return None,
                    };
                    Some(HirExtent::Add(Box::new(sum), Box::new(extent)))
                });
            }
            let position = if *new_axis && axis > *joined {
                axis - 1
            } else {
                axis
            };
            let part = parts
                .iter()
                .find(|part| part_extent(part, position) == Some(None))?;
            extent_of(part, position)
        }
        HirExprKind::TensorSort { receiver, .. } | HirExprKind::TensorApply { receiver, .. } => {
            extent_of(receiver, axis)
        }
        // A result axis before the gathered one, or past the axes the indices supply, is the
        // object's; the ones between are the indices'.
        HirExprKind::TensorGather {
            object,
            indices,
            axis: gathered,
        } => {
            let inserted = rank_of(&indices.ty)?;
            match axis {
                axis if axis < *gathered => extent_of(object, axis),
                axis if axis < gathered + inserted => extent_of(indices, axis - gathered),
                axis => extent_of(object, axis + 1 - inserted),
            }
        }
        _ => None,
    }
}

/// The extent a tensor operand has at `axis`: `Some(None)` when it is dynamic, `None` when the
/// operand has no such axis.
pub(super) fn part_extent(part: &HirExpr, axis: usize) -> Option<Option<usize>> {
    match part.ty.referent() {
        HirType::Tensor { shape, .. } => shape.get(axis).copied(),
        _ => None,
    }
}

/// The rank of a tensor type, or of a tensor a tuple part names.
pub(super) fn rank_of(ty: &HirType) -> Option<usize> {
    match ty.referent() {
        HirType::Tensor { shape, .. } => Some(shape.len()),
        _ => None,
    }
}

/// The extent of result axis `axis` (of a result of rank `rank`) from the first operand
/// that walks it: operand axes align on their trailing edge, and an operand walks an axis
/// only when it has one there. `keep` leaves that many trailing axes of each operand out
/// (a matrix product's two matrix axes, which are not batch axes).
pub(super) fn aligned_extent(
    operands: &[&HirExpr],
    rank: usize,
    axis: usize,
    keep: usize,
) -> Option<HirExtent> {
    for operand in operands {
        let HirType::Tensor { shape, .. } = operand.ty.referent() else {
            continue;
        };
        let depth = shape.len();
        let Some(offset) = rank.checked_sub(depth) else {
            continue;
        };
        let Some(position) = axis.checked_sub(offset) else {
            continue;
        };
        if position + keep >= depth {
            continue;
        }
        if shape[position].is_none() {
            return extent_of(operand, position);
        }
    }
    None
}
