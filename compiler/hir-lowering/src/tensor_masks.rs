//! The mask methods: `.any()`, `.all()`, `.count()` and `.select(a, b)` on a `bool` tensor, and
//! `.is_nan()` on a float tensor.
//!
//! Reached from the method-call arm of `lower_expr`. The reductions become a whole-tensor
//! [`HirExprKind::TensorReduce`], `.is_nan()` a [`HirMathOp::IsNan`] and `.select` a
//! [`HirExprKind::TensorSelect`]. The comparisons and the mask operators are binary and unary
//! operators, lowered with the rest.

use ast_types::Expr;
use neuro_hir::{HirExpr, HirExprKind, HirMathOp, HirReduceOp, HirType};
use shared_types::Span;

use crate::expressions::coercion::{auto_deref, broadcast_type, tensor_element};
use crate::expressions::is_bare_literal;
use crate::{Lowerer, LoweringError, is_float, malformed};

const ANY_METHOD: &str = "any";
const ALL_METHOD: &str = "all";
const COUNT_METHOD: &str = "count";
const SELECT_METHOD: &str = "select";
const IS_NAN_METHOD: &str = "is_nan";

/// Whether `method` on a receiver of type `recv` is a mask method.
pub(crate) fn is_mask_method(recv: &HirType, method: &str) -> bool {
    let HirType::Tensor { element, .. } = recv.referent() else {
        return false;
    };
    match method {
        ANY_METHOD | ALL_METHOD | COUNT_METHOD | SELECT_METHOD => **element == HirType::Bool,
        IS_NAN_METHOD => is_float(element),
        _ => false,
    }
}

impl Lowerer {
    /// Lower one mask method on `receiver`. The checker has validated the call.
    pub(crate) fn lower_mask_method(
        &mut self,
        receiver: HirExpr,
        method: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<HirExpr, LoweringError> {
        let reduction = match method {
            ANY_METHOD => Some((HirReduceOp::Any, HirType::Bool)),
            ALL_METHOD => Some((HirReduceOp::All, HirType::Bool)),
            COUNT_METHOD => Some((HirReduceOp::Count, HirType::U64)),
            _ => None,
        };
        if let Some((op, ty)) = reduction {
            let kind = HirExprKind::TensorReduce {
                receiver: Box::new(receiver),
                op,
                axis: None,
            };
            return Ok(HirExpr::new(kind, ty, span));
        }
        if method != IS_NAN_METHOD {
            return self.lower_mask_select(receiver, args, span);
        }
        let HirType::Tensor { shape, names, .. } = receiver.ty.referent().clone() else {
            return Err(malformed(
                "`.is_nan()` on a non-tensor receiver".to_string(),
            ));
        };
        let ty = HirType::Tensor {
            element: Box::new(HirType::Bool),
            shape,
            names,
        };
        let kind = HirExprKind::Math {
            op: HirMathOp::IsNan,
            operand: Box::new(receiver),
            args: Vec::new(),
        };
        Ok(HirExpr::new(kind, ty, span))
    }

    /// `mask.select(on_true, on_false)`, its values typed as the checker typed them: a bare
    /// literal takes the other value's element type.
    fn lower_mask_select(
        &mut self,
        mask: HirExpr,
        args: &[Expr],
        span: Span,
    ) -> Result<HirExpr, LoweringError> {
        let [on_true, on_false] = args else {
            return Err(malformed(
                "`.select` reached lowering without two values".to_string(),
            ));
        };
        let lookahead = match on_false {
            Expr::Identifier(name) => self
                .lookup(&name.name)
                .as_ref()
                .and_then(tensor_element)
                .cloned(),
            _ => None,
        };
        let mut first = auto_deref(self.lower_expr(on_true, lookahead.as_ref())?);
        let second_expected = tensor_element(&first.ty)
            .cloned()
            .unwrap_or_else(|| first.ty.clone());
        let second = auto_deref(self.lower_expr(on_false, Some(&second_expected))?);
        if lookahead.is_none()
            && is_bare_literal(on_true)
            && let Some(element) = tensor_element(&second.ty).cloned()
        {
            first = self.lower_expr(on_true, Some(&element))?;
        }
        let element = tensor_element(&first.ty)
            .cloned()
            .unwrap_or_else(|| first.ty.clone());
        let joined = broadcast_type(&broadcast_type(&mask.ty, &first.ty)?, &second.ty)?;
        let HirType::Tensor { shape, names, .. } = joined else {
            return Err(malformed("`.select` joined to a non-tensor".to_string()));
        };
        let ty = HirType::Tensor {
            element: Box::new(element),
            shape,
            names,
        };
        let kind = HirExprKind::TensorSelect {
            mask: Box::new(mask),
            on_true: Box::new(first),
            on_false: Box::new(second),
        };
        Ok(HirExpr::new(kind, ty, span))
    }
}
