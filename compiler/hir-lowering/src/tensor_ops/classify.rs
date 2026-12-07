// Which expressions are tensor operations to outline, and which operands they compute,
// read, mask or capture.

use ast_types::{BinaryOp, UnaryOp};
use neuro_hir::{HirCapture, HirExpr, HirExprKind, HirMathOp, HirTensorAxis, HirType};

/// Whether an outlined body computes over a tensor of type `ty`: an element with arithmetic
/// (a half-precision one computes in `f32`). A dynamic axis is computed too: the body reads
/// its extent from the operand at run time, and the call site sizes the result from
/// [`HirFunction::result_extents`].
pub(super) fn computed_tensor(ty: &HirType) -> bool {
    matches!(ty.referent(), HirType::Tensor { element, .. } if arithmetic(element))
}

/// An element the language gives arithmetic: a number, or a half-precision float.
pub(super) fn arithmetic(ty: &HirType) -> bool {
    matches!(
        ty,
        HirType::F16
            | HirType::BF16
            | HirType::F32
            | HirType::F64
            | HirType::I8
            | HirType::I16
            | HirType::I32
            | HirType::I64
            | HirType::U8
            | HirType::U16
            | HirType::U32
            | HirType::U64
    )
}

/// A value a body passes to and from a traversal's function as itself: an element with
/// arithmetic, a `bool`, or an FP8 pattern a body only moves or converts.
pub(super) fn scalar(ty: &HirType) -> bool {
    arithmetic(ty) || matches!(ty, HirType::Bool | HirType::F8E4M3 | HirType::F8E5M2)
}

/// Whether `ty` is a mask: a tensor of `bool`.
pub(super) fn mask_tensor(ty: &HirType) -> bool {
    matches!(ty.referent(), HirType::Tensor { element, .. } if **element == HirType::Bool)
}

/// Whether `expr` computes a mask element by element: a comparison, a mask operator, `~`, a
/// float tensor's `.is_nan()`, or a `.select` between masks.
pub(super) fn mask_node(expr: &HirExpr) -> bool {
    mask_tensor(&expr.ty)
        && match &expr.kind {
            HirExprKind::Binary { op, .. } => {
                op.is_comparison()
                    || matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor)
            }
            HirExprKind::Unary {
                op: UnaryOp::BitNot,
                ..
            }
            | HirExprKind::TensorSelect { .. } => true,
            HirExprKind::Math { op, .. } => *op == HirMathOp::IsNan,
            _ => false,
        }
}

/// Whether a traversal walks a tensor of type `ty`: a static shape of scalars.
pub(super) fn walked_tensor(ty: &HirType) -> bool {
    matches!(ty.referent(), HirType::Tensor { element, .. } if scalar(element))
}

/// Whether an index over `object_ty` checks a run-time extent: a position or a constant range
/// on a dynamic axis. Such an index names its object as a place, so the check can borrow it.
pub(super) fn index_is_checked(object_ty: &HirType, axes: &[HirTensorAxis]) -> bool {
    let HirType::Tensor { shape, .. } = object_ty.referent() else {
        return false;
    };
    axes.iter()
        .zip(shape)
        .any(|(axis, extent)| extent.is_none() && !matches!(axis, HirTensorAxis::From { start: 0 }))
}

/// A node of an outlinable operator tree: an operation producing a tensor out of tensors the
/// same function can compute or read. Element-wise arithmetic, `@` and a permuting shape cast
/// take their operands as written; elementwise math, a slice, a join and an `einsum` only read
/// theirs, so each must be another node or a tensor that is lent. A slice, a join or a
/// permutation moves elements without computing them, so it takes a `bool` tensor too, and a
/// `.cast` may produce an FP8 one.
pub(super) fn operator_node(expr: &HirExpr) -> bool {
    let layout = matches!(
        expr.kind,
        HirExprKind::TensorShapeCast {
            permutation: Some(_),
            ..
        } | HirExprKind::TensorIndex { .. }
            | HirExprKind::TensorJoin { .. }
            | HirExprKind::Cast { .. }
    );
    if !computed_tensor(&expr.ty) && !(layout && walked_tensor(&expr.ty)) && !mask_node(expr) {
        return false;
    }
    // A checked index borrows its object for the check, which only a place can be read
    // twice; any other object is bound by `outline_operation` first.
    if let HirExprKind::TensorIndex { object, axes } = &expr.kind
        && index_is_checked(&object.ty, axes)
        && !is_place(object)
    {
        return false;
    }
    match &expr.kind {
        HirExprKind::Binary { op, .. } => {
            mask_node(expr)
                || matches!(
                    op,
                    BinaryOp::Add
                        | BinaryOp::Subtract
                        | BinaryOp::Multiply
                        | BinaryOp::Divide
                        | BinaryOp::Modulo
                        | BinaryOp::MatMul
                )
        }
        HirExprKind::Unary { .. } => mask_node(expr),
        // `.cast::<U>()`: a tensor converted element by element. A scalar `as` is no node.
        HirExprKind::Cast { value } => matches!(value.ty.referent(), HirType::Tensor { .. }),
        HirExprKind::TensorShapeCast {
            permutation: Some(_),
            ..
        }
        | HirExprKind::TensorSelect { .. } => true,
        HirExprKind::Math { operand, .. } => readable(operand),
        HirExprKind::TensorIndex { object, .. } => readable(object),
        HirExprKind::TensorEinsum { operands, .. }
        | HirExprKind::TensorJoin {
            parts: operands, ..
        } => operands.iter().all(readable),
        _ => false,
    }
}

/// Whether a node that only reads `operand` can take it: as a node of the same tree, or
/// as a tensor it is lent.
pub(super) fn readable(operand: &HirExpr) -> bool {
    operator_node(operand) || walked_tensor(&operand.ty)
}

pub(super) fn is_place(expr: &HirExpr) -> bool {
    matches!(
        expr.kind,
        HirExprKind::Variable(_)
            | HirExprKind::FieldAccess { .. }
            | HirExprKind::TupleIndex { .. }
            | HirExprKind::NewtypeAccess { .. }
            | HirExprKind::Index { .. }
            | HirExprKind::Deref { .. }
    )
}

/// Whether every capture of a closure is a scalar a device body can be handed, so a
/// traversal calling it may run on a GPU.
pub(super) fn scalar_captures(captures: &[HirCapture]) -> bool {
    captures.iter().all(|capture| scalar(&capture.ty))
}
