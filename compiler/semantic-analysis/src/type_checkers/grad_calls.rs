// `grad(f(args))`: the call that runs a derivative.
//
// The wrapped call is checked as any call is, so its arguments, borrows and moves follow the
// ordinary rules and end with it. Only its type changes: from `f`'s result to the pair
// `check_grad_attributes` recorded for `f`. Each place a call reads its callee's return type
// asks `call_result`, which gives that pair in its place, so a generic callee's is
// substituted with the rest of its signature.

use ast_types::{Expr, Stmt};
use shared_types::Span;

use super::TypeChecker;
use crate::errors::TypeError;
use crate::types::Type;

/// The builtin that runs a derivative. A program's own function `grad` takes precedence.
pub(crate) const GRAD_BUILTIN: &str = "grad";

/// The tensor methods gradient slots had, still recognized so that a program written for them
/// is told what replaced each.
pub(crate) const REMOVED_METHODS: [&str; 4] = ["backward", "grad", "zero_grad", "hessian"];

/// The `grad` call being checked: the span of the call it wraps, and whether that call
/// resolved to a `@grad` function or method.
#[derive(Debug, Clone)]
pub(crate) struct GradCall {
    span: Span,
    differentiates: bool,
}

fn peel_parens(mut expr: &Expr) -> &Expr {
    while let Expr::Paren(inner, _) = expr {
        expr = inner;
    }
    expr
}

/// The call `expr` is. Arguments written out of order with effects leave it at the end of a
/// block binding them, which spans the call itself where a written block spans its braces.
fn written_call(expr: &Expr) -> Option<Span> {
    match expr {
        Expr::Call { span, .. } => Some(*span),
        Expr::Block { stmts, span } => match stmts.last() {
            Some(Stmt::Expr(last)) => written_call(last).filter(|call| call == span),
            _ => None,
        },
        _ => None,
    }
}

impl TypeChecker {
    /// Check `grad(args)`, a call at `span`.
    pub(crate) fn check_grad_call(&mut self, args: &[Expr], span: Span) -> Type {
        let [wrapped] = args else {
            self.grad_call_error(
                "takes one call to a `@grad` function, `grad(loss(&x))`",
                span,
            );
            return Type::Unknown;
        };
        let call = peel_parens(wrapped);
        let Some(call_span) = written_call(call) else {
            let _ = self.check_expr(wrapped, None);
            self.grad_call_error(
                "takes a call to a `@grad` function written in place, `grad(loss(&x))`, not a value computed before",
                wrapped.span(),
            );
            return Type::Unknown;
        };
        let outer = self.grad_call.replace(GradCall {
            span: call_span,
            differentiates: false,
        });
        let found = self.check_expr(call, None);
        let resolved = std::mem::replace(&mut self.grad_call, outer);
        if matches!(found, None | Some(Type::Unknown)) {
            return Type::Unknown;
        }
        if !resolved.is_some_and(|call| call.differentiates) {
            self.grad_call_error(
                "takes a direct call to a `@grad` function or method, and this callee has no `@grad`; a method called through a trait (`dyn Trait`, or a bound) has none, since the trait does not say which implementor's derivative to run",
                call_span,
            );
            return Type::Unknown;
        }
        found.unwrap_or(Type::Unknown)
    }

    /// What the call at `span` of the function or method `key`, declared to return `ret`,
    /// returns: the pair `grad` yields when a `grad` wraps the call.
    pub(crate) fn call_result(&mut self, key: &str, ret: Type, span: Span) -> Type {
        if self.grad_call.as_ref().is_none_or(|call| call.span != span) {
            return ret;
        }
        let Some(result) = self.grad_result(key, span) else {
            return ret;
        };
        if let Some(call) = self.grad_call.as_mut() {
            call.differentiates = true;
        }
        result
    }

    fn grad_call_error(&mut self, problem: &str, span: Span) {
        self.record_error(TypeError::GradCall {
            problem: problem.to_string(),
            span,
        });
    }

    /// Refuse a method of the gradient slots a tensor no longer has.
    pub(crate) fn refuse_slot_method(&mut self, method: &str, span: Span) -> Type {
        let remedy = match method {
            "zero_grad" => {
                "a gradient is a value now, so there is nothing to clear; delete the call"
            }
            "hessian" => {
                "take it from `val (loss, g, h) = grad(f(&x))` of a `@grad(order: 2)` function"
            }
            _ => "write `val (loss, g) = grad(f(&x))` and use `g`",
        };
        self.record_error(TypeError::SlotMethodRemoved {
            method: method.to_string(),
            remedy: remedy.to_string(),
            span,
        });
        Type::Unknown
    }
}
