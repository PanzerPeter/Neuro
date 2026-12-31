//! `grad(f(args))`: a call of `f`'s derivative.
//!
//! The wrapped call is lowered as any call is, then its callee becomes `__f__rev`, or the
//! method `__m__rev` of the same receiver, which takes the same arguments and returns the
//! pair `grad` yields. So the derivative sees exactly the arguments the primal would have,
//! and the loss is computed once.
//!
//! A call passing a function value to a function-typed parameter runs a derivative
//! specialized to the targets the call names, `__f__with<N>__rev`, which takes a closure's
//! captures as trailing arguments. A closure written at the call has them read there. One
//! bound to a local took them where it was written, and the names may since stand for
//! something else, so that binding is preceded by a copy of each capture under a name of
//! its own ([`Lowerer::note_closure_binding`]).

use ast_types::Expr;
use neuro_hir::{HirCapture, HirExpr, HirExprKind, HirStmt, HirType};
use shared_types::Span;

use crate::{Lowerer, LoweringError};

use super::tape::CLONE_METHOD;
use super::{GradParams, Specialization, Target, method_key, reverse_name};

/// The builtin that runs a derivative. A program's own function `grad` takes precedence.
pub(crate) const GRAD_BUILTIN: &str = "grad";

/// Joins a `@grad` function's name to a specialization's number in the derivative's key.
const SPECIALIZATION_INFIX: &str = "__with";

/// Names the copy of a capture a local closure's derivative reads.
const CAPTURE_COPY_PREFIX: &str = "__grad_capture_";

/// What a function value passed to a `@grad` call is refused as when the call does not
/// name its target.
const UNNAMED_TARGET: &str = "a function value passed to a `@grad` call without naming its target; pass the function or the closure at the call, or a `val` bound to one";

/// What a local closure is refused as when no copy of what it captured can be kept.
const UNCOPIED_CAPTURE: &str = "a closure bound to a local that captured a value the derivative cannot copy; write the closure at the call";

/// A `val` bound to a function value whose target its initializer names.
#[derive(Debug, Clone)]
pub(crate) struct KnownTarget {
    /// How many scopes were open at the declaration.
    pub(crate) depth: usize,
    pub(crate) name: String,
    /// The target, each capture named by the binding a derivative reads it from; `None`
    /// when one of them could not be copied.
    target: Option<Passed>,
}

/// A target as a call passes it: what is differentiated, and what its captures are read from.
#[derive(Debug, Clone)]
struct Passed {
    target: Target,
    reads: Vec<HirExpr>,
}

fn variable(name: &str, ty: &HirType, span: Span) -> HirExpr {
    HirExpr::new(HirExprKind::Variable(name.to_string()), ty.clone(), span)
}

fn shared(ty: &HirType) -> HirType {
    HirType::Reference {
        inner: Box::new(ty.clone()),
        mutable: false,
    }
}

/// `&name`.
fn lent(name: &str, ty: &HirType, span: Span) -> HirExpr {
    let borrow = HirExprKind::Reference {
        operand: Box::new(variable(name, ty, span)),
        mutable: false,
    };
    HirExpr::new(borrow, shared(ty), span)
}

/// `capture` as its closure takes it where it is written: the value, or a borrow of it.
fn capture_read(capture: &HirCapture, span: Span) -> HirExpr {
    let HirType::Reference { inner, mutable } = &capture.ty else {
        return variable(&capture.name, &capture.ty, span);
    };
    if !capture.borrowed {
        return variable(&capture.name, &capture.ty, span);
    }
    let borrow = HirExprKind::Reference {
        operand: Box::new(variable(&capture.name, inner, span)),
        mutable: *mutable,
    };
    HirExpr::new(borrow, capture.ty.clone(), span)
}

impl Lowerer {
    /// Lower `grad(call)`.
    pub(crate) fn lower_grad(
        &mut self,
        args: &[Expr],
        span: Span,
    ) -> Result<HirExpr, LoweringError> {
        let [call] = args else {
            return Err(LoweringError::Malformed {
                detail: "`grad` takes one call".to_string(),
            });
        };
        let mut lowered = self.lower_expr(call, None)?;
        self.differentiate_call(&mut lowered)?;
        lowered.span = span;
        Ok(lowered)
    }

    /// Turn the call `expr` is, or ends in, into a call of its callee's derivative.
    fn differentiate_call(&mut self, expr: &mut HirExpr) -> Result<(), LoweringError> {
        // Arguments bound in source order put the call at the end of a block.
        if let HirExprKind::Block { stmts, .. } = &mut expr.kind {
            let Some(HirStmt::Expr(last)) = stmts.last_mut() else {
                return Err(not_a_call());
            };
            self.differentiate_call(last)?;
            expr.ty = last.ty.clone();
            return Ok(());
        }
        let HirExprKind::Call { callee, args } = &mut expr.kind else {
            return Err(not_a_call());
        };
        let key = grad_key(callee).ok_or_else(not_a_call)?;
        let grad = self
            .grad_params
            .get(&key)
            .cloned()
            .ok_or_else(|| LoweringError::Malformed {
                detail: format!("`grad` of a call to '{key}', which has no derivative"),
            })?;
        // `Obj::loss(&o, &x)` runs the derivative `o.loss(&x)` would: a method called by
        // path takes its receiver as the first argument, which an associated function's
        // declared parameters account for.
        if let HirExprKind::Path { member, .. } = &callee.kind
            && args.len() > grad.names.len()
        {
            let receiver = match args.remove(0) {
                HirExpr {
                    kind: HirExprKind::Reference { operand, .. },
                    ..
                } => *operand,
                receiver => receiver,
            };
            callee.kind = HirExprKind::FieldAccess {
                object: Box::new(receiver),
                field: member.clone(),
            };
        }
        let owner = grad_owner(callee).map(|owner| method_key(owner, ""));
        let (key, captured) = self.specialize(key, args, &grad)?;
        let name = owner
            .and_then(|owner| key.strip_prefix(&owner))
            .unwrap_or(&key);
        match &mut callee.kind {
            HirExprKind::Variable(function)
            | HirExprKind::Path {
                member: function, ..
            } => {
                *function = reverse_name(name);
                let HirType::Function { params, ret } = &mut callee.ty else {
                    return Err(not_a_call());
                };
                params.extend(captured.iter().map(|read| read.ty.clone()));
                **ret = grad.result.clone();
            }
            // The method-name callee carries the call's result type, as every method call's
            // does.
            HirExprKind::FieldAccess { field, .. } => {
                *field = reverse_name(name);
                callee.ty = grad.result.clone();
            }
            _ => return Err(not_a_call()),
        }
        args.extend(captured);
        expr.ty = grad.result;
        Ok(())
    }

    /// The derivative a call of `function` with `args` runs: its own, or when `args` pass
    /// function values, the one keyed by their targets, with the reads of the captures it
    /// takes after `args`. Recorded once per distinct set of targets; `lower_program`
    /// derives each.
    fn specialize(
        &mut self,
        function: String,
        args: &[HirExpr],
        grad: &GradParams,
    ) -> Result<(String, Vec<HirExpr>), LoweringError> {
        let mut targets = Vec::new();
        let mut captured = Vec::new();
        for (arg, param) in args.iter().zip(&grad.names) {
            if !matches!(arg.ty, HirType::Function { .. }) {
                continue;
            }
            let passed = self.call_site_target(arg).map_err(|construct| {
                LoweringError::NotDifferentiable {
                    function: function.clone(),
                    construct: construct.to_string(),
                    span: arg.span,
                }
            })?;
            captured.extend(passed.reads);
            targets.push((param.clone(), passed.target));
        }
        if targets.is_empty() {
            return Ok((function, captured));
        }
        let known = self
            .grad_specializations
            .iter()
            .find(|known| known.function == function && known.targets == targets);
        if let Some(known) = known {
            return Ok((known.key.clone(), captured));
        }
        let key = format!(
            "{function}{SPECIALIZATION_INFIX}{}",
            self.grad_specializations.len()
        );
        self.grad_specializations.push(Specialization {
            function,
            key: key.clone(),
            targets,
        });
        Ok((key, captured))
    }

    /// The target of the function value `arg` as the call site writes it: a closure
    /// literal, a function by name, or a `val` bound to one of those.
    fn call_site_target(&self, arg: &HirExpr) -> Result<Passed, &'static str> {
        match &arg.kind {
            HirExprKind::Closure { name, captures } => Ok(Passed {
                target: self.capturing_target(name, captures),
                reads: captures
                    .iter()
                    .map(|capture| match self.is_lent(capture) {
                        true => lent(&capture.name, &capture.ty, arg.span),
                        false => capture_read(capture, arg.span),
                    })
                    .collect(),
            }),
            HirExprKind::Variable(name) => {
                let depth = self.scopes.iter().rposition(|s| s.contains_key(name));
                let Some(depth) = depth else {
                    return match self.functions.contains_key(name) {
                        true => Ok(Passed {
                            target: Target {
                                name: name.clone(),
                                captures: Vec::new(),
                            },
                            reads: Vec::new(),
                        }),
                        false => Err(UNNAMED_TARGET),
                    };
                };
                let known = self
                    .known_targets
                    .iter()
                    .find(|known| known.depth == depth + 1 && known.name == *name)
                    .ok_or(UNNAMED_TARGET)?;
                known.target.clone().ok_or(UNCOPIED_CAPTURE)
            }
            _ => Err(UNNAMED_TARGET),
        }
    }

    /// Whether a derivative borrows what `capture` holds: the closure owns the value and
    /// releases it, so the derivative reading it beside the closure may not.
    fn is_lent(&self, capture: &HirCapture) -> bool {
        !capture.borrowed && !self.is_copy(&capture.ty)
    }

    /// The closure `name` as a derivative's target, each capture at the type the derivative
    /// takes it at.
    fn capturing_target(&self, name: &str, captures: &[HirCapture]) -> Target {
        let taken = |capture: &HirCapture| HirCapture {
            ty: match self.is_lent(capture) {
                true => shared(&capture.ty),
                false => capture.ty.clone(),
            },
            ..capture.clone()
        };
        Target {
            name: name.to_string(),
            captures: captures.iter().map(taken).collect(),
        }
    }

    /// Note that the `val` `name`, declared by the statement being lowered, is bound to the
    /// function value `init`, and place a copy of each capture ahead of it. Only a body that
    /// calls `grad`, in a program with a `@grad` function taking a function value, has a use
    /// for either.
    // shortcut: such a body clones a tensor any closure bound to a `val` moved in, even one no
    // `grad` call is passed; match the closures to the calls when that shows up in a profile.
    pub(crate) fn note_closure_binding(&mut self, name: &str, init: &HirExpr) {
        if !self.copies_captures || !matches!(init.ty, HirType::Function { .. }) {
            return;
        }
        let target = match &init.kind {
            HirExprKind::Closure { name, captures } => self
                .copied_captures(captures, init.span)
                .map(|reads| Passed {
                    target: self.capturing_target(name, captures),
                    reads,
                }),
            _ => match self.call_site_target(init) {
                Ok(passed) => Some(passed),
                Err(_) => return,
            },
        };
        self.known_targets.push(KnownTarget {
            depth: self.scopes.len(),
            name: name.to_string(),
            target,
        });
    }

    /// A read of a fresh copy of each of `captures`, declared ahead of the statement being
    /// lowered: of the borrow itself for a borrowed one, which the closure keeps in force.
    /// `None` when one owns something other than a tensor.
    fn copied_captures(&mut self, captures: &[HirCapture], span: Span) -> Option<Vec<HirExpr>> {
        let copyable = captures.iter().all(|capture| {
            capture.borrowed
                || matches!(capture.ty, HirType::Tensor { .. })
                || self.is_copy(&capture.ty)
        });
        if !copyable {
            return None;
        }
        let mut reads = Vec::with_capacity(captures.len());
        for capture in captures {
            let read = capture_read(capture, span);
            let init = match &capture.ty {
                HirType::Tensor { .. } => cloned(read),
                _ => read,
            };
            let copy = format!("{CAPTURE_COPY_PREFIX}{}", self.grad_capture_counter);
            self.grad_capture_counter += 1;
            reads.push(match self.is_lent(capture) {
                true => lent(&copy, &capture.ty, span),
                false => variable(&copy, &capture.ty, span),
            });
            self.extent_statement.before.push(HirStmt::VarDecl {
                name: copy,
                ty: capture.ty.clone(),
                init: Some(init),
                mutable: false,
                span,
            });
        }
        Some(reads)
    }
}

/// The type whose method or associated function `callee` names.
fn grad_owner(callee: &HirExpr) -> Option<&str> {
    match &callee.kind {
        HirExprKind::Path { type_name, .. } => Some(type_name),
        HirExprKind::FieldAccess { object, .. } => match object.ty.referent() {
            HirType::Struct(name) | HirType::Enum(name) | HirType::Newtype { name, .. } => {
                Some(name)
            }
            _ => None,
        },
        _ => None,
    }
}

/// The key `callee` names a derivative under: a function's own name, or `Type__name` for a
/// method called on a receiver of a known type and an associated function.
fn grad_key(callee: &HirExpr) -> Option<String> {
    match &callee.kind {
        HirExprKind::Variable(function) => Some(function.clone()),
        HirExprKind::FieldAccess { field: name, .. } | HirExprKind::Path { member: name, .. } => {
            Some(method_key(grad_owner(callee)?, name))
        }
        _ => None,
    }
}

fn not_a_call() -> LoweringError {
    LoweringError::Malformed {
        detail: "`grad` of an expression that is not a direct call to a `@grad` function"
            .to_string(),
    }
}

/// `tensor.clone()`.
fn cloned(tensor: HirExpr) -> HirExpr {
    let (ty, span) = (tensor.ty.clone(), tensor.span);
    let method = HirExprKind::FieldAccess {
        object: Box::new(tensor),
        field: CLONE_METHOD.to_string(),
    };
    let call = HirExprKind::Call {
        callee: Box::new(HirExpr::new(method, ty.clone(), span)),
        args: Vec::new(),
    };
    HirExpr::new(call, ty, span)
}
