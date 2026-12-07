//! Operator overloading: the trait method calls a binary, compound-assignment or unary
//! operator on a user type desugars to.

use super::names_storage;
use crate::{Lowerer, LoweringError};
use neuro_hir::{HirExpr, HirExprKind, HirStmt, HirType};

impl Lowerer {
    /// Build the method call an overloaded binary operator desugars to:
    /// `a OP b` → `a.op(b)`. When the method's right parameter is a reference
    /// (`rhs: &Rhs`, the comparison traits) and the operand is not, it is borrowed.
    pub(crate) fn build_operator_call(
        &mut self,
        object: HirExpr,
        rhs: HirExpr,
        dispatch: crate::OpDispatch,
        span: shared_types::Span,
    ) -> Result<HirExpr, LoweringError> {
        // A comparison method takes `rhs: &Rhs`, and a borrow needs storage to point at,
        // so `p == P { x: 1 }` binds each operand first. Both are bound, left then right,
        // so the operands still evaluate in source order.
        let borrows_rhs = matches!(dispatch.rhs_param, HirType::Reference { .. })
            && !matches!(rhs.ty, HirType::Reference { .. });
        if borrows_rhs && !matches!(rhs.kind, HirExprKind::Variable(_)) {
            let mut stmts = Vec::with_capacity(3);
            let object = self.bind_read_operand(object, &mut stmts);
            let rhs = self.bind_read_operand(rhs, &mut stmts);
            let result = dispatch.result.clone();
            let call = self.build_operator_call(object, rhs, dispatch, span)?;
            stmts.push(HirStmt::Expr(call));
            return Ok(HirExpr::new(HirExprKind::Block { stmts }, result, span));
        }
        let arg = if let (true, HirType::Reference { mutable, .. }) =
            (borrows_rhs, &dispatch.rhs_param)
        {
            let mutable = *mutable;
            let ty = HirType::Reference {
                inner: Box::new(rhs.ty.clone()),
                mutable,
            };
            HirExpr::new(
                HirExprKind::Reference {
                    operand: Box::new(rhs),
                    mutable,
                },
                ty,
                span,
            )
        } else {
            rhs
        };
        let callee = HirExpr::new(
            HirExprKind::FieldAccess {
                object: Box::new(object),
                field: dispatch.method,
            },
            dispatch.result.clone(),
            span,
        );
        Ok(HirExpr::new(
            HirExprKind::Call {
                callee: Box::new(callee),
                args: vec![arg],
            },
            dispatch.result,
            span,
        ))
    }

    /// Lower `target OP= rhs` through a `*Assign` impl: `target.op_assign(rhs)`. The value
    /// is bound first, since it is evaluated before the place is addressed.
    pub(crate) fn build_operator_assign(
        &mut self,
        target: HirExpr,
        rhs: HirExpr,
        method: String,
        span: shared_types::Span,
    ) -> HirStmt {
        let mut stmts = Vec::with_capacity(2);
        let rhs = self.bind_operand(rhs, &mut stmts);
        let callee = HirExpr::new(
            HirExprKind::FieldAccess {
                object: Box::new(target),
                field: method,
            },
            HirType::Void,
            span,
        );
        let call = HirExprKind::Call {
            callee: Box::new(callee),
            args: vec![rhs],
        };
        stmts.push(HirStmt::Expr(HirExpr::new(call, HirType::Void, span)));
        HirStmt::Expr(HirExpr::new(
            HirExprKind::Block { stmts },
            HirType::Void,
            span,
        ))
    }

    /// [`Self::bind_operand`] for an operand the operator only reads. A place stays with
    /// its owner, so the local holds a borrow of it: holding the value would make the local
    /// a second owner of whatever the place owns.
    pub(super) fn bind_read_operand(
        &mut self,
        operand: HirExpr,
        stmts: &mut Vec<HirStmt>,
    ) -> HirExpr {
        if matches!(operand.kind, HirExprKind::Variable(_)) || !names_storage(&operand) {
            return self.bind_operand(operand, stmts);
        }
        let (inner, span) = (operand.ty.clone(), operand.span);
        let ty = HirType::Reference {
            inner: Box::new(inner),
            mutable: false,
        };
        let kind = HirExprKind::Reference {
            operand: Box::new(operand),
            mutable: false,
        };
        self.bind_operand(HirExpr::new(kind, ty, span), stmts)
    }

    /// Bind `operand` to a fresh local unless it already names one, and yield the read.
    pub(super) fn bind_operand(&mut self, operand: HirExpr, stmts: &mut Vec<HirStmt>) -> HirExpr {
        if matches!(operand.kind, HirExprKind::Variable(_)) {
            return operand;
        }
        let name = format!("__operand_{}", self.operand_counter);
        self.operand_counter += 1;
        let (ty, span) = (operand.ty.clone(), operand.span);
        stmts.push(HirStmt::VarDecl {
            name: name.clone(),
            ty: ty.clone(),
            init: Some(operand),
            mutable: false,
            span,
        });
        HirExpr::new(HirExprKind::Variable(name), ty, span)
    }

    /// Build the method call an overloaded unary operator desugars to:
    /// `-a` → `a.neg()`, `~a` → `a.not()`.
    pub(crate) fn build_unary_operator_call(
        &mut self,
        operand: HirExpr,
        method: String,
        result: HirType,
        span: shared_types::Span,
    ) -> HirExpr {
        let callee = HirExpr::new(
            HirExprKind::FieldAccess {
                object: Box::new(operand),
                field: method,
            },
            result.clone(),
            span,
        );
        HirExpr::new(
            HirExprKind::Call {
                callee: Box::new(callee),
                args: Vec::new(),
            },
            result,
            span,
        )
    }
}
