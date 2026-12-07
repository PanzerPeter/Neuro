// How an outlined call passes its operands: lending a read receiver, lending out a written
// one, and the bounds-checked position an indexed operand reads.

use super::{POSITION_LOCAL, is_place, parameter, unit};
use crate::extents::{INDEX_OUT_OF_BOUNDS, binary, panic_text};
use ast_types::{BinaryOp, UnaryOp};
use neuro_hir::{HirExpr, HirExprKind, HirPlace, HirStmt, HirType};
use shared_types::Span;

/// The argument a reduction or a sort passes for its receiver. Both read the receiver and
/// leave it alive, so a named tensor is lent to the call rather than moved into it. A
/// temporary has no owner to outlive it, and a borrow is lent on as it is.
pub(super) fn lend(operand: HirExpr) -> HirExpr {
    match &operand.ty {
        HirType::Tensor { .. } if is_place(&operand) => HirExpr::new(
            HirExprKind::Reference {
                operand: Box::new(operand.clone()),
                mutable: false,
            },
            HirType::Reference {
                inner: Box::new(operand.ty),
                mutable: false,
            },
            operand.span,
        ),
        _ => operand,
    }
}

/// Lend the receiver in `slot` out of the operation, leaving the parameter numbered
/// `index` in its place, and return the argument passed for it.
pub(super) fn lend_out(slot: &mut HirExpr, index: usize, span: Span) -> HirExpr {
    let operand = lend(std::mem::replace(slot, unit(span)));
    *slot = parameter(index, &operand);
    operand
}

/// The `&mut` argument a compound assignment's outlined function writes its target
/// through: the binding itself when it already is a `&mut` tensor, and otherwise a fresh
/// mutable borrow of the place.
pub(super) fn mutable_borrow(place: &HirPlace, ty: &HirType, span: Span) -> HirExpr {
    let reference = HirType::Reference {
        inner: Box::new(ty.clone()),
        mutable: true,
    };
    match place {
        HirPlace::Var { name, ty } if matches!(ty, HirType::Reference { mutable: true, .. }) => {
            return HirExpr::new(HirExprKind::Variable(name.clone()), ty.clone(), span);
        }
        HirPlace::Deref { pointer, .. }
            if matches!(pointer.kind, HirExprKind::Variable(_))
                && matches!(pointer.ty, HirType::Reference { mutable: true, .. }) =>
        {
            return HirExpr::new(pointer.kind.clone(), pointer.ty.clone(), span);
        }
        _ => {}
    }
    HirExpr::new(
        HirExprKind::Reference {
            operand: Box::new(place.to_expr(span)),
            mutable: true,
        },
        reference,
        span,
    )
}

/// `position` checked against `extent` where the call evaluates it, the host's guard
/// with the host's message: `{ val p = position; if !((p as u64) < extent) { panic } p }`.
/// A GPU body cannot stop the program, so a position reaches one only once it is known to
/// be in range. A signed position widens with its sign, so a negative one fails the same
/// unsigned test, as on the host.
pub(super) fn checked_position(position: HirExpr, bound: HirExpr, span: Span) -> HirExpr {
    let ty = position.ty.clone();
    let local = HirExpr::new(
        HirExprKind::Variable(POSITION_LOCAL.to_string()),
        ty.clone(),
        position.span,
    );
    let widened = match ty {
        HirType::U64 => local.clone(),
        _ => HirExpr::new(
            HirExprKind::Cast {
                value: Box::new(local.clone()),
            },
            HirType::U64,
            position.span,
        ),
    };
    let inside = binary(BinaryOp::Less, widened, bound, HirType::Bool, span);
    let outside = HirExpr::new(
        HirExprKind::Unary {
            op: UnaryOp::Not,
            operand: Box::new(inside),
        },
        HirType::Bool,
        span,
    );
    let panic = panic_text(INDEX_OUT_OF_BOUNDS, span);
    let block_span = position.span;
    HirExpr::new(
        HirExprKind::Block {
            stmts: vec![
                HirStmt::VarDecl {
                    name: POSITION_LOCAL.to_string(),
                    ty: ty.clone(),
                    init: Some(position),
                    mutable: false,
                    span: block_span,
                },
                HirStmt::If {
                    condition: outside,
                    then_block: vec![HirStmt::Expr(panic)],
                    else_if_blocks: Vec::new(),
                    else_block: None,
                    span,
                },
                HirStmt::Expr(local),
            ],
        },
        ty,
        block_span,
    )
}
