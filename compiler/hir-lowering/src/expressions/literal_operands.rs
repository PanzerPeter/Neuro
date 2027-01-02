//! Which operand an unsuffixed literal beside another takes its type from.

use ast_types::{Expr, UnaryOp};
use neuro_hir::HirType;
use shared_types::Literal;

use crate::is_integer;

/// Whether `op`'s result has its operands' type, so a type expected of the result is
/// the type expected of each operand.
pub(super) fn keeps_operand_type(op: ast_types::BinaryOp) -> bool {
    use ast_types::BinaryOp;
    matches!(
        op,
        BinaryOp::Add
            | BinaryOp::Subtract
            | BinaryOp::Multiply
            | BinaryOp::Divide
            | BinaryOp::Modulo
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
            | BinaryOp::Shl
    )
}

/// Mirrors the checker: whether an unsuffixed literal on the left of `op`, lowered at its
/// default `left`, takes the scalar type `right` beside it. Two integers or two floats
/// only, and never across `<<`, whose result is the left operand's type.
pub(super) fn literal_follows_right_operand(
    op: ast_types::BinaryOp,
    left: &HirType,
    right: &HirType,
) -> bool {
    let same_kind = (is_integer(left) && is_integer(right))
        || (crate::is_float(left) && crate::is_float(right));
    let symmetric =
        (keeps_operand_type(op) && op != ast_types::BinaryOp::Shl) || op.is_comparison();
    same_kind && symmetric && left != right
}

/// Whether `expr` is arithmetic over numeric literals alone (`200 + 50`, `-(1 << 3)`):
/// the operand shape whose type only its context can decide.
pub(super) fn is_literal_arithmetic(expr: &Expr) -> bool {
    match expr {
        Expr::Literal(Literal::Integer(..) | Literal::Float(..), _) => true,
        Expr::Paren(inner, _) => is_literal_arithmetic(inner),
        Expr::Unary {
            op: UnaryOp::Negate | UnaryOp::BitNot,
            operand,
            ..
        } => is_literal_arithmetic(operand),
        Expr::Binary {
            left, op, right, ..
        } => keeps_operand_type(*op) && is_literal_arithmetic(left) && is_literal_arithmetic(right),
        _ => false,
    }
}

/// An unsuffixed numeric literal, possibly negated or parenthesised, as the checker's
/// operator rule recognizes it: lowering it again has no effect beyond its type.
pub(crate) fn is_bare_literal(expr: &Expr) -> bool {
    match expr {
        Expr::Literal(Literal::Integer(_, None) | Literal::Float(_, None), _) => true,
        Expr::Paren(inner, _) => is_bare_literal(inner),
        Expr::Unary {
            op: UnaryOp::Negate,
            operand,
            ..
        } => is_bare_literal(operand),
        _ => false,
    }
}
