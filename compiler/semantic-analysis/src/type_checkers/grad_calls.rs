// `grad(f(args))`: the call that runs a derivative.
//
// The wrapped call is checked as any call is, so its arguments, borrows and moves follow the
// ordinary rules and end with it. Only its type changes: from `f`'s result to the pair
// `check_grad_attributes` recorded for `f`. For a generic function that pair is written over
// the function's own parameters, so it is substituted with the signature
// (`check_generic_call`); for anything else it is the type itself.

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

/// The `grad` call being checked: the span of the call it wraps, and what that call
/// resolved to when it is a method.
#[derive(Debug, Clone)]
pub(crate) struct GradCall {
    span: Span,
    method: Option<String>,
}

fn peel_parens(mut expr: &Expr) -> &Expr {
    while let Expr::Paren(inner, _) = expr {
        expr = inner;
    }
    expr
}

/// The call `expr` is. Arguments written out of order with effects leave it at the end of a
/// block binding them, which spans the call itself where a written block spans its braces.
fn written_call(expr: &Expr) -> Option<(&Expr, Span)> {
    match expr {
        Expr::Call { func, span, .. } => Some((func, *span)),
        Expr::Block { stmts, span } => match stmts.last() {
            Some(Stmt::Expr(last)) => written_call(last).filter(|(_, call)| call == span),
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
        let Some((func, call_span)) = written_call(call) else {
            let _ = self.check_expr(wrapped, None);
            self.grad_call_error(
                "takes a call to a `@grad` function written in place, `grad(loss(&x))`, not a value computed before",
                wrapped.span(),
            );
            return Type::Unknown;
        };
        let outer = self.grad_call.replace(GradCall {
            span: call_span,
            method: None,
        });
        let found = self.check_expr(call, None);
        let resolved = std::mem::replace(&mut self.grad_call, outer);
        if matches!(found, None | Some(Type::Unknown)) {
            return Type::Unknown;
        }
        let key = match func {
            // A local of function type named like the function shadows it, and a call
            // through a function value runs no derivative.
            Expr::Identifier(callee) => self
                .symbols
                .lookup(&callee.name)
                .is_none()
                .then(|| callee.name.clone()),
            Expr::Path { .. } => self.callee_key(func),
            _ => resolved.and_then(|resolved| resolved.method),
        };
        let Some(result) = key.as_ref().and_then(|key| self.grad_results.get(key)) else {
            self.grad_call_error(
                "takes a direct call to a `@grad` function or method, and this callee has no `@grad`",
                call_span,
            );
            return Type::Unknown;
        };
        match key.is_some_and(|key| self.generic_funcs.contains_key(&key)) {
            // Substituted with the rest of the signature.
            true => found.unwrap_or(Type::Unknown),
            false => result.clone(),
        }
    }

    /// Whether the call at `span` is the one a `grad` wraps.
    pub(crate) fn is_differentiated_call(&self, span: Span) -> bool {
        self.grad_call
            .as_ref()
            .is_some_and(|call| call.span == span)
    }

    /// Note that the method call at `span` resolved to the method `key`.
    pub(crate) fn note_method_callee(&mut self, span: Span, key: &str) {
        if let Some(call) = self.grad_call.as_mut().filter(|call| call.span == span) {
            call.method = Some(key.to_string());
        }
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
