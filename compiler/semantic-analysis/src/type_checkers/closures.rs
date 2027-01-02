//! Closure literal type-checking and capture analysis.
//!
//! A closure is type-checked as an anonymous callable of type
//! [`Type::Function`]. Free variables referenced in the body that resolve to an
//! enclosing local binding are *captures*, each settled per variable by how the body
//! uses it: a value it moves out is taken by value, a `Copy` value it only reads is
//! copied, a value it writes is borrowed `&mut`, any other value is borrowed `&`, and a
//! `move` closure takes every capture by value. The strongest use decides the closure's
//! call mode.
mod free_vars;

use std::collections::HashSet;

use ast_types::{COMPOSE_PARAM, ClosureCapture, ClosureParam, Expr, Stmt};
use shared_types::{Identifier, Span};

use super::TypeChecker;
use super::statements::function_value_position;
use crate::errors::TypeError;
use crate::symbol_table::MoveState;
use crate::types::{FunctionMode, Type};
use free_vars::free_vars;

/// The binding a built-in reads when it walks `expr`: `v` in `v`, `&v`, `v.items`,
/// `v[0]` and `v.iter()`. `None` for a temporary, which nothing else can name.
fn walked_root(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Paren(inner, _) | Expr::Reference { operand: inner, .. } => walked_root(inner),
        Expr::Call { func, .. } => match super::statements::peel_parens(func) {
            Expr::FieldAccess { object, .. } => walked_root(object),
            _ => None,
        },
        _ => TypeChecker::place_root_name(expr),
    }
}

impl TypeChecker {
    /// Type-check a closure literal, returning its [`Type::Function`] type.
    ///
    /// `expected` is the function type the closure's context gives it: the parameter it
    /// is passed to, the binding or field it initializes, the position it is returned
    /// from. A parameter without an annotation takes its type from there, and one with
    /// neither is refused. The return type is the annotation, else the context's, else
    /// the body's own: a single expression's type, or a block's last expression. An
    /// `Unknown` in `expected` fixes nothing, which is how a generic call hands over a
    /// signature it has only partly inferred. The body is checked with the parameters
    /// bound on top of the still-visible enclosing scope, so captured variables resolve
    /// normally.
    pub(crate) fn check_closure(
        &mut self,
        params: &[ClosureParam],
        ret: Option<&ast_types::Type>,
        body: &Expr,
        capture: &ClosureCapture,
        expected: Option<&Type>,
        span: Span,
    ) -> Type {
        let in_slot = self.function_value_slot == Some(span);
        let moves_before = self.symbols.snapshot_moves();
        let transients_before = self.symbols.transient_borrows();
        let receivers_before = self.mut_receivers.len();
        let (fixed_params, fixed_ret) = match expected {
            Some(Type::Function { params, ret, .. }) => (params.as_slice(), known(ret)),
            _ => (&[][..], None),
        };
        let mut param_types = Vec::with_capacity(params.len());
        for (index, p) in params.iter().enumerate() {
            let fixed = fixed_params.get(index).and_then(known);
            match (&p.ty, fixed) {
                (Some(ty), Some(fixed)) => {
                    let written = self.resolve_type(ty).unwrap_or(Type::Unknown);
                    if !matches!(written, Type::Unknown) && written != *fixed {
                        self.record_error(TypeError::Mismatch {
                            expected: fixed.clone(),
                            found: written,
                            span: p.span,
                        });
                    }
                    param_types.push(fixed.clone());
                }
                (Some(ty), None) => {
                    param_types.push(self.resolve_type(ty).unwrap_or(Type::Unknown))
                }
                (None, Some(fixed)) => param_types.push(fixed.clone()),
                (None, None) if p.name.name == COMPOSE_PARAM => {
                    let reported = self.errors.len();
                    match self.compose_param(body, span) {
                        Some(first) => param_types.push(first),
                        // The untyped composition was reported; its body would repeat it.
                        None if self.errors.len() > reported => return Type::Unknown,
                        None => param_types.push(Type::Unknown),
                    }
                }
                (None, None) => {
                    self.record_error(TypeError::ClosureParamNeedsType {
                        name: p.name.name.clone(),
                        span: p.span,
                    });
                    param_types.push(Type::Unknown);
                }
            }
        }

        // Resolve an explicit return annotation up front so the body is checked
        // against it; without one, the context's, and without that the body's type.
        let written_ret = ret.and_then(|t| self.resolve_type(t));
        let ret_ty = match (written_ret, fixed_ret) {
            (Some(written), Some(fixed)) => {
                if written != *fixed {
                    self.record_error(TypeError::Mismatch {
                        expected: fixed.clone(),
                        found: written,
                        span,
                    });
                }
                Some(fixed.clone())
            }
            (written, fixed) => written.or_else(|| fixed.cloned()),
        };

        // An early `return` inside the closure body returns from the *closure*, not the
        // enclosing function, so redirect the return-type context for the body check.
        let saved_return = self.current_function_return_type.take();
        // A closure's result is not the enclosing function's, so the function's summary
        // does not govern what the closure returns.
        let saved_governs = std::mem::replace(&mut self.flow_governs_returns, false);
        self.current_function_return_type = ret_ty.clone();
        let saved_written = std::mem::replace(&mut self.return_type_written, false);
        let saved_inferring =
            std::mem::replace(&mut self.inferring_closure_return, ret_ty.is_none());

        // For the same reason, an enclosing loop is not in scope inside the body: a
        // `break` cannot leave the closure to reach it, and letting the enclosing
        // loops stay visible passed the program to codegen, which has no such target.
        let saved_loops = std::mem::take(&mut self.loop_stack);
        // A jump in the body leaves the closure, never a pool the closure was written in.
        let saved_pool_floor = std::mem::replace(&mut self.jump_pool_floor, self.pool_stack.len());

        self.symbols.push_scope();
        // The enclosing statement's borrows in flight meet the captures once, in
        // `settle_captures`, so a single-expression body must not meet them too.
        self.symbols.clear_transient_borrows();
        // The parameter scope is fresh, so a failed define is a repeated parameter name.
        for (p, ty) in params.iter().zip(param_types.iter()) {
            self.refuse_reserved_binding_name(&p.name.name, p.name.span);
            if let Err(duplicate) = self.symbols.define(p.name.name.clone(), ty.clone(), false) {
                self.record_error(TypeError::VariableAlreadyDefined {
                    name: duplicate,
                    span: p.name.span,
                });
            }
            self.bind_function_param(&p.name.name, ty);
            if self.type_holds_reference(ty) {
                self.symbols.hold_closure_param_origin(&p.name.name);
            }
            // A function value passed in may be a plain function, so its store is judged
            // per call instead.
            if self.holds_function_value(ty) {
                self.symbols.hold_fn_param_origin(&p.name.name);
            }
        }

        // A block body is checked like a function body (a trailing expression is the
        // implicit return; a trailing `return`/`if` is fine).
        let result_ret = match body {
            Expr::Block { stmts, .. } => match ret_ty {
                Some(declared) => {
                    self.check_closure_block(stmts, &declared);
                    declared
                }
                None => self.infer_closure_block(stmts),
            },
            single => {
                let body_ty = self
                    .check_expr(single, ret_ty.as_ref())
                    .unwrap_or(Type::Unknown);
                self.refuse_dying_borrows(single, &body_ty, self.symbols.depth() - 1);
                match ret_ty {
                    Some(declared) => {
                        if !self.assignable(&body_ty, &declared) {
                            self.record_error(TypeError::Mismatch {
                                expected: declared.clone(),
                                found: body_ty,
                                span: single.span(),
                            });
                        }
                        declared
                    }
                    None => body_ty,
                }
            }
        };
        self.move_closure_result(body);

        let param_scope = self.symbols.depth() - 1;
        let sinks: Vec<(String, usize)> = params
            .iter()
            .flat_map(|p| {
                self.symbols
                    .take_fn_param_escapes(&p.name.name, param_scope)
            })
            .collect();

        self.pop_scope();
        self.current_function_return_type = saved_return;
        self.flow_governs_returns = saved_governs;
        self.return_type_written = saved_written;
        self.inferring_closure_return = saved_inferring;
        self.loop_stack = saved_loops;
        self.jump_pool_floor = saved_pool_floor;

        // The body's own statements ended its borrows as they went, and with them any
        // the enclosing statement had in flight; what the closure borrows is added below.
        self.symbols.set_transient_borrows(&transients_before);
        let mode = self.settle_captures(
            params,
            body,
            capture,
            CaptureEvidence {
                moves_before: &moves_before,
                receivers_before,
            },
            span,
        );
        // A capture taken by value is the closure's own: the closure holds what is stored.
        if sinks.iter().any(|(name, _)| capture.by_value(name)) {
            self.self_sinking_closures.insert(span);
        }
        self.function_sinks.extend(sinks);
        if self.scope_bound_closures.contains(&span) && !in_slot {
            self.record_error(TypeError::ScopeBoundClosureStored { span });
        }

        Type::Function {
            params: param_types,
            ret: Box::new(result_ret),
            mode,
        }
    }

    /// Check `callee`, the function a built-in calls per element while it walks `walked`,
    /// in a function-value position. The binding each walked expression reads is lent for
    /// the check, so a closure literal that writes one is a borrow conflict: its writes
    /// would land while the built-in reads it (and a tensor traversal marks its operands
    /// `noalias`). A literal writing anything else holds its `&mut` like a bound closure.
    pub(crate) fn check_per_element_callee(
        &mut self,
        callee: &Expr,
        context: &Type,
        walked: &[&Expr],
    ) -> Type {
        let roots: Vec<String> = walked.iter().filter_map(|expr| walked_root(expr)).collect();
        for root in &roots {
            self.symbols.add_transient_borrow(root, false);
        }
        self.function_value_slot = function_value_position(callee);
        let ty = self
            .check_expr(callee, Some(context))
            .unwrap_or(Type::Unknown);
        self.function_value_slot = None;
        for root in &roots {
            self.symbols.release_transient_borrow(root, false);
        }
        ty
    }

    /// Refuse a `once` function value given to a built-in that calls it per element: a
    /// second call would give the same capture away again.
    pub(crate) fn refuse_once_per_element(&mut self, callee: &Type, method: &str, span: Span) {
        if matches!(
            callee,
            Type::Function {
                mode: FunctionMode::Once,
                ..
            }
        ) {
            self.record_error(TypeError::OnceFunctionPerElement {
                method: method.to_string(),
                span,
            });
        }
    }

    /// A `mut` function-typed parameter is lent exclusively for the call, so its value
    /// may not leave it. A plain one is a copy and a `once` one is moved in, and any
    /// borrow either carries came in through the parameter and may leave the same way.
    pub(crate) fn bind_function_param(&mut self, name: &str, ty: &Type) {
        if matches!(
            ty,
            Type::Function {
                mode: FunctionMode::Mut,
                ..
            }
        ) {
            self.symbols.mark_scope_bound(name);
        }
    }

    /// A closure's result leaves it the way a function's does, so a place it ends with is
    /// moved out, a capture included: `|| s` gives `s` away. Runs with the parameters
    /// still bound, so a tail naming one moves that and not an outer binding.
    fn move_closure_result(&mut self, body: &Expr) {
        self.symbols.clear_transient_borrows();
        self.record_move(body);
    }

    /// Check a block-bodied closure like a function body: every statement is checked,
    /// and a trailing expression must match the declared return type. A trailing
    /// `return`/`if` statement needs no value check; its `return`s are validated
    /// against the redirected return-type context.
    fn check_closure_block(&mut self, stmts: &[Stmt], declared: &Type) {
        let params = self.symbols.depth() - 1;
        self.symbols.push_scope();
        if let Some((last, init)) = stmts.split_last() {
            for stmt in init {
                let _ = self.check_stmt(stmt);
            }
            match last {
                Stmt::Expr(e) if !matches!(declared, Type::Void) => {
                    if let Some(t) = self.check_expr(e, Some(declared))
                        && !self.assignable(&t, declared)
                    {
                        self.record_error(TypeError::Mismatch {
                            expected: declared.clone(),
                            found: t,
                            span: e.span(),
                        });
                    }
                }
                other => {
                    let _ = self.check_stmt(other);
                }
            }
            self.refuse_dying_tail(last, declared, params);
        }
        self.pop_scope();
    }

    /// Check a block-bodied closure nothing gives a return type, and return the type of
    /// what it ends with: its last expression, or a trailing `if` with an `else`. A body
    /// ending in any other statement returns nothing. `hir-lowering` infers the same.
    fn infer_closure_block(&mut self, stmts: &[Stmt]) -> Type {
        let params = self.symbols.depth() - 1;
        self.symbols.push_scope();
        let mut result = Type::Void;
        if let Some((last, init)) = stmts.split_last() {
            for stmt in init {
                let _ = self.check_stmt(stmt);
            }
            result = match last {
                Stmt::Expr(e) => self.check_expr(e, None).unwrap_or(Type::Unknown),
                Stmt::If {
                    condition,
                    then_block,
                    else_if_blocks,
                    else_block: else_block @ Some(_),
                    span,
                } => self
                    .check_if_expr(
                        condition,
                        then_block,
                        else_if_blocks,
                        else_block,
                        span,
                        None,
                    )
                    .unwrap_or(Type::Unknown),
                other => {
                    let _ = self.check_stmt(other);
                    Type::Void
                }
            };
            self.refuse_dying_tail(last, &result, params);
        }
        self.pop_scope();
        result
    }

    /// Decide how the closure holds each capture and return its call mode.
    ///
    /// Runs after the body is checked, because two uses only the body check sees decide a
    /// mode: a move out of a capture (its move state changed) and a `&mut self` call on
    /// one. A borrowed capture takes its borrow here, transient until the binding the
    /// literal initializes takes it over. A capture taken by value is moved out of its
    /// source: every non-`Copy` one of a `move` closure, and any the body moves out, which
    /// are recorded on `capture` because lowering cannot see them. Its capture walk
    /// settles the rest the same way.
    fn settle_captures(
        &mut self,
        params: &[ClosureParam],
        body: &Expr,
        capture: &ClosureCapture,
        evidence: CaptureEvidence<'_>,
        span: Span,
    ) -> FunctionMode {
        let fv = free_vars(params, body);
        let consumed: HashSet<String> = self
            .symbols
            .moves_since(evidence.moves_before)
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        let receivers: HashSet<String> = self.mut_receivers[evidence.receivers_before..]
            .iter()
            .cloned()
            .collect();
        let mutated = |name: &String| {
            fv.assigns
                .iter()
                .chain(&fv.mut_borrows)
                .any(|(n, _)| n == name)
                || receivers.contains(name)
        };

        let mut mode = FunctionMode::Shared;
        let mut borrows = Vec::new();
        let mut scope_bound = false;
        let mut seen: HashSet<&String> = HashSet::new();
        for (name, use_span) in fv.reads.iter().chain(&fv.assigns) {
            if !seen.insert(name) {
                continue;
            }
            // A reference is `Copy`, so a kernel's output handle would pass the check below.
            if self.in_kernel && self.names_kernel_out(name) {
                self.refuse_kernel_out_use(name, *use_span);
                continue;
            }
            let Some(ty) = self.symbols.lookup(name).map(|info| info.ty.clone()) else {
                continue;
            };
            // An `Fn` value is copied freely, and a copy keeps the environment alive where
            // a borrow would only point at this frame's slot.
            let shared_function = matches!(
                ty,
                Type::Function {
                    mode: FunctionMode::Shared,
                    ..
                }
            );
            let copy = shared_function || self.is_type_copy(&ty);
            // A `mut` function value is only ever called or lent, both exclusively, or moved.
            let writes = mutated(name)
                || matches!(
                    ty,
                    Type::Function {
                        mode: FunctionMode::Mut,
                        ..
                    }
                );
            if self.in_kernel {
                self.refuse_kernel_capture(name, ty, copy, *use_span);
                if writes {
                    mode = mode.max(FunctionMode::Mut);
                }
                continue;
            }
            if writes {
                mode = mode.max(FunctionMode::Mut);
            } else if shared_function {
                // Lowering cannot tell an `Fn` value from an `FnMut` one: HIR has no mode.
                capture.record_moved(name);
            }
            if consumed.contains(name) {
                mode = FunctionMode::Once;
                if !copy {
                    capture.record_moved(name);
                }
            }
            // A value lent for the call stays lent inside whatever closure holds it. A
            // reference that came in through a parameter may leave inside one: the closure
            // carries the parameter's origin, and the escape rules judge where it goes.
            scope_bound |= self
                .symbols
                .lookup(name)
                .is_some_and(|info| info.scope_bound);
            if capture.by_value(name) {
                // A body that moved it whole has met the binding's borrows already.
                let moved_whole = self
                    .symbols
                    .lookup(name)
                    .is_some_and(|info| info.moves.whole.is_some());
                if !copy && !moved_whole {
                    self.record_move(&Expr::Identifier(Identifier {
                        name: name.clone(),
                        span: *use_span,
                    }));
                }
                continue;
            }
            // A copy of a `Copy` value the body only reads is indistinguishable from a
            // borrow of it, and holds nothing the caller could trip over.
            if copy && !writes {
                continue;
            }
            self.borrow_capture(name, writes, *use_span);
            borrows.push((name.clone(), writes));
        }
        if scope_bound {
            self.scope_bound_closures.insert(span);
        }
        if !borrows.is_empty() {
            self.borrowing_closures.insert(span, borrows);
        }
        mode
    }

    /// Take the borrow a capture by reference holds, refusing one that conflicts with a
    /// borrow the enclosing statement has in flight (`f(&mut v, || v.len())`). A
    /// conflict with a borrow a binding holds was already reported where the body used
    /// the capture.
    fn borrow_capture(&mut self, name: &str, exclusive: bool, span: Span) {
        let (Some((shared, held_exclusive)), Some((held_shared, persistent_exclusive))) = (
            self.symbols.borrow_counts(name),
            self.symbols.persistent_borrow_counts(name),
        ) else {
            return;
        };
        let in_flight_shared = shared - held_shared;
        let in_flight_exclusive = held_exclusive - persistent_exclusive;
        if exclusive && in_flight_shared + in_flight_exclusive > 0 {
            self.record_error(TypeError::CannotMutablyBorrowWhileBorrowed {
                name: name.to_string(),
                span,
            });
        } else if !exclusive && in_flight_exclusive > 0 {
            self.record_error(TypeError::CannotBorrowWhileMutablyBorrowed {
                name: name.to_string(),
                span,
            });
        }
        self.symbols.add_transient_borrow(name, exclusive);
    }

    /// A kernel body lowers through MLIR, which runs a closure literal in place over the
    /// thread's own slots: it reads and writes a `Copy` capture where it lives, and takes
    /// no other kind.
    fn refuse_kernel_capture(&mut self, name: &str, ty: Type, copy: bool, span: Span) {
        if !copy {
            self.record_error(TypeError::ClosureCapturesNonCopy {
                name: name.to_string(),
                ty,
                span,
            });
        }
    }
}

/// The function type a built-in's context gives the closure literal `callee`, when it is
/// one: `params` and `ret`, apart from each type the literal writes itself, which the
/// built-in then checks against its own rule with its own diagnostic.
pub(crate) fn closure_context(callee: &Expr, params: Vec<Type>, ret: Type) -> Type {
    let literal = closure_literal(callee);
    let params = params
        .into_iter()
        .enumerate()
        .map(
            |(index, ty)| match closure_param_unannotated(callee, index) {
                true => ty,
                false => Type::Unknown,
            },
        )
        .collect();
    let ret = match literal {
        Some(Expr::Closure { ret: None, .. }) => ret,
        _ => Type::Unknown,
    };
    Type::Function {
        params,
        ret: Box::new(ret),
        mode: FunctionMode::Once,
    }
}

/// Whether `callee` is a closure literal whose parameter `index` carries no annotation.
pub(crate) fn closure_param_unannotated(callee: &Expr, index: usize) -> bool {
    matches!(closure_literal(callee), Some(Expr::Closure { params, .. })
        if params.get(index).is_some_and(|p| p.ty.is_none()))
}

/// `callee` itself, through any parentheses, when it is a closure literal.
fn closure_literal(callee: &Expr) -> Option<&Expr> {
    let mut callee = callee;
    while let Expr::Paren(inner, _) = callee {
        callee = inner;
    }
    matches!(callee, Expr::Closure { .. }).then_some(callee)
}

/// `ty`, unless it is the `Unknown` that stands for a type the context does not fix.
fn known(ty: &Type) -> Option<&Type> {
    (!matches!(ty, Type::Unknown)).then_some(ty)
}

/// What the body check left behind that capture settlement reads: the move states before
/// it, and where the receiver log stood.
struct CaptureEvidence<'a> {
    moves_before: &'a [MoveState],
    receivers_before: usize,
}

/// The names a closure reads from its enclosing scope, each once: its captures, plus any
/// module-level name the body reads, which the caller tells apart by looking it up.
pub(crate) fn closure_reads(params: &[ClosureParam], body: &Expr) -> HashSet<String> {
    free_vars(params, body)
        .reads
        .into_iter()
        .map(|(name, _)| name)
        .collect()
}

#[cfg(test)]
mod tests;
