// Traversals calling a user function: `.map(f)`, `.zip(other, f)` and `.reduce(init, f)`, outlined
// whole or unfolded into the loop they are.

use super::classify::{computed_tensor, scalar, walked_tensor};
use super::operands::{lend, lend_out};
use super::{CALLEE_PARAMETER, Outliner, element, index_literal, parameter, placeholder, unit};
use crate::extents::{borrow, extent_read};
use neuro_hir::{HirExpr, HirExprKind, HirPlace, HirStmt, HirTensorApply, HirTensorAxis, HirType};

/// The locals of a `.reduce` unfolded into a loop: the tensor it walks and its accumulator.
const FOLD_RECEIVER: &str = "__receiver";

const FOLD_ACCUMULATOR: &str = "__acc";

/// An unfolded `.reduce`'s position along `axis`.
fn position_name(axis: usize) -> String {
    format!("__position{axis}")
}

impl Outliner {
    /// Outline `.map(f)`, `.zip(other, f)` or `.reduce(init, f)` over a tensor of scalars
    /// whose answer is a scalar too. The function value is the last parameter, which is how
    /// a host body calls it. A closure literal whose captures are all scalars also stays in
    /// the body with its captures passed under their own names, which is where the literal
    /// loads them from and how a GPU body calls it.
    pub(super) fn outline_apply(&mut self, expr: &mut HirExpr) -> bool {
        let HirExprKind::TensorApply {
            kind,
            receiver,
            operand,
            callee,
        } = &mut expr.kind
        else {
            return false;
        };
        let admitted = walked_tensor(&receiver.ty)
            && match (*kind, operand.as_deref()) {
                (HirTensorApply::Map, None) => computed_tensor(&expr.ty),
                (HirTensorApply::Zip, Some(other)) => {
                    computed_tensor(&expr.ty) && walked_tensor(&other.ty)
                }
                (HirTensorApply::Reduce, Some(_)) => scalar(&expr.ty),
                _ => false,
            };
        if !admitted {
            if *kind == HirTensorApply::Reduce && walked_tensor(&receiver.ty) {
                self.unfold_reduce(expr);
                return true;
            }
            return false;
        }
        let captures = match &callee.kind {
            HirExprKind::Closure { captures, .. }
                if captures
                    .iter()
                    .all(|capture| self.capture_params(capture, callee.span).is_some()) =>
            {
                Some(captures.clone())
            }
            _ => None,
        };
        let reduce = *kind == HirTensorApply::Reduce;
        self.rewrite(receiver);
        if let Some(operand) = operand {
            self.rewrite(operand);
        }
        self.rewrite(callee);
        let span = expr.span;
        let mut apply = placeholder(expr);
        let HirExprKind::TensorApply {
            receiver,
            operand,
            callee,
            ..
        } = &mut apply.kind
        else {
            return false;
        };
        let mut operands = vec![lend_out(receiver, 0, span)];
        if let Some(operand) = operand {
            // A `.zip`'s second tensor is read like the receiver; a `.reduce`'s seed is a
            // scalar, passed as it is.
            let taken = std::mem::replace(operand.as_mut(), unit(span));
            let taken = if reduce { taken } else { lend(taken) };
            **operand = parameter(1, &taken);
            operands.push(taken);
        }
        let function = match captures {
            Some(_) => (**callee).clone(),
            None => {
                let parameter = HirExpr::new(
                    HirExprKind::Variable(CALLEE_PARAMETER.to_string()),
                    callee.ty.clone(),
                    callee.span,
                );
                std::mem::replace(callee.as_mut(), parameter)
            }
        };
        let captures = captures.unwrap_or_default();
        *expr = match reduce {
            true => self.boxed_call(apply, operands, &captures, Some(function), span),
            false => self.call(apply, operands, &captures, Some(function), span),
        };
        true
    }

    /// `.reduce(init, f)` whose accumulator is no scalar, which no outlined body can carry, as
    /// the loop it is: `{ val r = receiver; mut acc = init; val f = f; for each position in
    /// row-major order { acc = f(acc, r[position]) }; acc }`. The operands are evaluated in
    /// the order the call writes them, and every element read is scalar code.
    fn unfold_reduce(&mut self, expr: &mut HirExpr) {
        let span = expr.span;
        let accumulator = expr.ty.clone();
        let HirExprKind::TensorApply {
            receiver,
            operand: Some(seed),
            callee,
            ..
        } = &mut expr.kind
        else {
            return;
        };
        self.rewrite(receiver);
        self.rewrite(seed);
        self.rewrite(callee);
        let receiver = lend(std::mem::replace(receiver.as_mut(), unit(span)));
        let seed = std::mem::replace(seed.as_mut(), unit(span));
        let callee = std::mem::replace(callee.as_mut(), unit(span));
        let extents: Vec<Option<usize>> = match receiver.ty.referent() {
            HirType::Tensor { shape, .. } => shape.clone(),
            _ => Vec::new(),
        };
        let receiver_local = receiver.ty.clone();
        let element = element(&receiver.ty).cloned().unwrap_or(HirType::Void);
        let local = |name: &str, ty: &HirType| {
            HirExpr::new(HirExprKind::Variable(name.to_string()), ty.clone(), span)
        };
        let declare = |name: &str, init: HirExpr, mutable: bool| HirStmt::VarDecl {
            name: name.to_string(),
            ty: init.ty.clone(),
            init: Some(init),
            mutable,
            span,
        };
        let positions = (0..extents.len())
            .map(|axis| HirTensorAxis::Position(local(&position_name(axis), &HirType::U64)))
            .collect();
        let read = HirExpr::new(
            HirExprKind::TensorIndex {
                object: Box::new(local(FOLD_RECEIVER, &receiver.ty)),
                axes: positions,
            },
            element,
            span,
        );
        let step = HirExpr::new(
            HirExprKind::Call {
                callee: Box::new(local(CALLEE_PARAMETER, &callee.ty)),
                args: vec![local(FOLD_ACCUMULATOR, &accumulator), read],
            },
            accumulator.clone(),
            span,
        );
        let mut body = vec![HirStmt::Assign {
            place: HirPlace::Var {
                name: FOLD_ACCUMULATOR.to_string(),
                ty: accumulator.clone(),
            },
            value: step,
            span,
        }];
        for (axis, extent) in extents.iter().enumerate().rev() {
            // A dynamic axis runs to the receiver's run-time extent, read from the local the
            // receiver is declared as.
            let end = match extent {
                Some(value) => index_literal(*value, span),
                None => extent_read(borrow(local(FOLD_RECEIVER, &receiver_local)), axis, span),
            };
            body = vec![HirStmt::ForRange {
                label: None,
                index: None,
                iterator: position_name(axis),
                start: index_literal(0, span),
                end,
                inclusive: false,
                reversed: false,
                step: None,
                body,
                span,
            }];
        }
        let mut stmts = vec![
            declare(FOLD_RECEIVER, receiver, false),
            declare(FOLD_ACCUMULATOR, seed, true),
            declare(CALLEE_PARAMETER, callee, false),
        ];
        stmts.extend(body);
        stmts.push(HirStmt::Expr(local(FOLD_ACCUMULATOR, &accumulator)));
        *expr = HirExpr::new(HirExprKind::Block { stmts }, accumulator, span);
    }
}
