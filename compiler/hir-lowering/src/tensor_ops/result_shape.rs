// The run-time extents of an outlined body's result: which operand walks each dynamic axis,
// and how a part, a reduction or an aligned axis derives its extent. A `@gpu` function's
// result is sized the same way, from its tail expression over its parameters.

use super::OPERAND_PREFIX;
use ast_types::BinaryOp;
use neuro_hir::{HirExpr, HirExprKind, HirExtent, HirTensorAxis, HirType};

/// The operand position a variable of the body names, if it names one.
type Operand<'a> = &'a dyn Fn(&str) -> Option<usize>;

/// The position of an outlined body's `__operandN`.
pub(super) fn outlined_operand(name: &str) -> Option<usize> {
    name.strip_prefix(OPERAND_PREFIX)?.parse().ok()
}

/// The run-time extent of each dynamic axis of `body`'s result, in the order the result type
/// lists them (a tuple result's parts in order). An axis no operand walks is left out, so a
/// caller that cannot vouch for every axis compares the count. In an outlined body every such
/// axis is walked by some operand, so [`extent_of`] finds it.
pub(crate) fn result_extents(body: &HirExpr, operand_of: Operand) -> Vec<HirExtent> {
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
                && let Some(found) = extent_of(body, axis, operand_of)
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
fn extent_of(expr: &HirExpr, axis: usize, operand_of: Operand) -> Option<HirExtent> {
    match &expr.kind {
        HirExprKind::Variable(name) => Some(HirExtent::Axis {
            operand: operand_of(name)?,
            axis,
        }),
        HirExprKind::Binary {
            op: BinaryOp::MatMul,
            left,
            right,
        } => {
            let rank = rank_of(&expr.ty)?;
            if axis + 2 == rank {
                return extent_of(left, rank_of(&left.ty)?.checked_sub(2)?, operand_of);
            }
            if axis + 1 == rank {
                return extent_of(right, rank_of(&right.ty)?.checked_sub(1)?, operand_of);
            }
            // A batch axis is walked by whichever operand has it, counted from the trailing one.
            aligned_extent(&[&**left, &**right], rank, axis, 2, operand_of)
        }
        HirExprKind::Binary { left, right, .. } => {
            let rank = rank_of(&expr.ty)?;
            aligned_extent(&[&**left, &**right], rank, axis, 0, operand_of)
        }
        HirExprKind::TensorShapeCast {
            receiver,
            permutation: Some(order),
            ..
        } => extent_of(receiver, *order.get(axis)?, operand_of),
        HirExprKind::TensorIndex { object, axes } => {
            let mut survivor = 0;
            for (position, index) in axes.iter().enumerate() {
                if matches!(index, HirTensorAxis::Position(_)) {
                    continue;
                }
                if survivor == axis {
                    return match index {
                        HirTensorAxis::From { start: 0 } => extent_of(object, position, operand_of),
                        HirTensorAxis::From { start } => Some(HirExtent::Sub(
                            Box::new(extent_of(object, position, operand_of)?),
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
            extent_of(operand, axis, operand_of)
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
                    return extent_of(operand, position, operand_of);
                }
            }
            None
        }
        HirExprKind::TensorReduce {
            receiver,
            axis: Some(reduced),
            ..
        } => extent_of(
            receiver,
            if axis < *reduced { axis } else { axis + 1 },
            operand_of,
        ),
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
                        Some(None) => extent_of(part, axis, operand_of)?,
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
            extent_of(part, position, operand_of)
        }
        HirExprKind::TensorSort { receiver, .. } | HirExprKind::TensorApply { receiver, .. } => {
            extent_of(receiver, axis, operand_of)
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
                axis if axis < *gathered => extent_of(object, axis, operand_of),
                axis if axis < gathered + inserted => {
                    extent_of(indices, axis - gathered, operand_of)
                }
                axis => extent_of(object, axis + 1 - inserted, operand_of),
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
    operand_of: Operand,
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
            return extent_of(operand, position, operand_of);
        }
    }
    None
}
