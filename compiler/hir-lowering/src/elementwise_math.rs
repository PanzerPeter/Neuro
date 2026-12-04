//! Elementwise math: `.exp()`, `.log()`, `.sqrt()`, `.tanh()`, `.sin()`, `.cos()`, `.erf()`,
//! `.abs()`, `.pow(p)`, `.clamp(lo, hi)`.
//!
//! Reached from the method-call arm of `lower_expr`. A scalar and a tensor receiver lower
//! to the same [`HirExprKind::Math`], typed as the receiver's value: a backend reads the
//! scalar or per-element form off that type, and the derivative transform needs one rule
//! per function rather than two.

use ast_types::Expr;
use neuro_hir::{HirExpr, HirExprKind, HirMathOp, HirType};
use shared_types::Span;

use crate::{Lowerer, LoweringError};

/// The function a math method names, `None` for any other method.
pub(crate) fn math_op(method: &str) -> Option<HirMathOp> {
    match method {
        "exp" => Some(HirMathOp::Exp),
        "log" => Some(HirMathOp::Log),
        "sqrt" => Some(HirMathOp::Sqrt),
        "tanh" => Some(HirMathOp::Tanh),
        "sin" => Some(HirMathOp::Sin),
        "cos" => Some(HirMathOp::Cos),
        "erf" => Some(HirMathOp::Erf),
        "abs" => Some(HirMathOp::Abs),
        "pow" => Some(HirMathOp::Pow),
        "clamp" => Some(HirMathOp::Clamp),
        _ => None,
    }
}

impl Lowerer {
    /// Lower one math call on `operand`. The checker has already required `.pow`'s exponent
    /// and `.clamp`'s bounds to be scalars of the element type and every other method to take
    /// none.
    pub(crate) fn lower_elementwise_math(
        &mut self,
        operand: HirExpr,
        op: HirMathOp,
        args: &[Expr],
        span: Span,
    ) -> Result<HirExpr, LoweringError> {
        let ty = operand.ty.referent().clone();
        let element = match &ty {
            HirType::Tensor { element, .. } => (**element).clone(),
            scalar => scalar.clone(),
        };
        let arity = match op {
            HirMathOp::Pow => 1,
            HirMathOp::Clamp => 2,
            _ => 0,
        };
        if args.len() != arity {
            return Err(LoweringError::Malformed {
                detail: format!("`{op:?}` reached lowering with {} arguments", args.len()),
            });
        }
        let args = args
            .iter()
            .map(|arg| self.lower_expr(arg, Some(&element)))
            .collect::<Result<_, _>>()?;
        Ok(HirExpr::new(
            HirExprKind::Math {
                op,
                operand: Box::new(operand),
                args,
            },
            ty,
            span,
        ))
    }
}
