//! The free variables of a closure body, and what the body does with each of them.

use std::collections::HashSet;

use ast_types::{ClosureParam, Expr, InterpPart, Place, Stmt, TensorIndexArg};
use shared_types::{Identifier, Span};

/// The free-variable footprint of a closure with `params` and `body`.
pub(super) fn free_vars(params: &[ClosureParam], body: &Expr) -> FreeVars {
    let mut fv = FreeVars::default();
    fv.scoped(|fv| {
        for p in params {
            fv.bind(&p.name.name);
        }
        collect_expr(body, fv);
    });
    fv
}

/// The free-variable footprint of a closure body: the identifier reads and assignment
/// roots that no scope of the body binds at that point. The scopes are the ones
/// `hir-lowering` walks to build the capture list, so the two agree on what is captured:
/// a name the body binds hides an enclosing one only after the binding and inside its
/// scope. A read before it, in a sibling arm, or outside an inner closure that binds it
/// as a parameter reaches the enclosing binding.
#[derive(Default)]
pub(super) struct FreeVars {
    /// Names bound inside the body, one set per open scope, innermost last.
    scopes: Vec<HashSet<String>>,
    pub(super) reads: Vec<(String, Span)>,
    pub(super) assigns: Vec<(String, Span)>,
    /// Bindings the body borrows `&mut` by name.
    pub(super) mut_borrows: Vec<(String, Span)>,
}

impl FreeVars {
    fn is_bound(&self, name: &str) -> bool {
        self.scopes.iter().any(|scope| scope.contains(name))
    }

    fn read(&mut self, name: &str, span: Span) {
        if !self.is_bound(name) {
            self.reads.push((name.to_string(), span));
        }
    }

    fn assign(&mut self, name: &str, span: Span) {
        if !self.is_bound(name) {
            self.assigns.push((name.to_string(), span));
        }
    }

    fn mut_borrow(&mut self, name: &str, span: Span) {
        if !self.is_bound(name) {
            self.mut_borrows.push((name.to_string(), span));
        }
    }

    fn bind(&mut self, name: &str) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name.to_string());
        }
    }

    /// Run `walk` inside a fresh scope, whose bindings end with it.
    fn scoped(&mut self, walk: impl FnOnce(&mut Self)) {
        self.scopes.push(HashSet::new());
        walk(self);
        self.scopes.pop();
    }
}

fn collect_stmt(stmt: &Stmt, fv: &mut FreeVars) {
    match stmt {
        Stmt::VarDecl { name, init, .. } => {
            if let Some(init) = init {
                collect_expr(init, fv);
            }
            fv.bind(&name.name);
        }
        Stmt::Assign {
            place, value, span, ..
        } => {
            if let Some(root) = place.root() {
                fv.assign(&root.name, *span);
            }
            collect_place(place, fv);
            collect_expr(value, fv);
        }
        Stmt::Return { value, .. } => {
            if let Some(value) = value {
                collect_expr(value, fv);
            }
        }
        Stmt::If {
            condition,
            then_block,
            else_if_blocks,
            else_block,
            ..
        } => {
            collect_expr(condition, fv);
            collect_block(then_block, fv);
            for (cond, block) in else_if_blocks {
                collect_expr(cond, fv);
                collect_block(block, fv);
            }
            if let Some(block) = else_block {
                collect_block(block, fv);
            }
        }
        Stmt::While {
            condition, body, ..
        } => {
            collect_expr(condition, fv);
            collect_block(body, fv);
        }
        Stmt::ForRange {
            index,
            iterator,
            start,
            end,
            step,
            adapters,
            body,
            ..
        } => {
            collect_expr(start, fv);
            collect_expr(end, fv);
            if let Some(step) = step {
                collect_expr(step, fv);
            }
            for adapter in adapters {
                collect_expr(&adapter.callee, fv);
            }
            collect_loop_body(index.as_ref(), iterator, body, fv);
        }
        Stmt::ForEach {
            index,
            iterator,
            iterable,
            adapters,
            body,
            ..
        } => {
            collect_expr(iterable, fv);
            for adapter in adapters {
                collect_expr(&adapter.callee, fv);
            }
            collect_loop_body(index.as_ref(), iterator, body, fv);
        }
        Stmt::Break { value, .. } => {
            if let Some(value) = value {
                collect_expr(value, fv);
            }
        }
        Stmt::Continue { .. } => {}
        Stmt::ValElse {
            pattern,
            value,
            else_binding,
            else_block,
            ..
        } => {
            collect_expr(value, fv);
            fv.scoped(|fv| {
                if let Some(binding) = else_binding {
                    fv.bind(&binding.name);
                }
                collect_block(else_block, fv);
            });
            // The pattern's bindings belong to the enclosing scope, after the `else`.
            for name in pattern.binding_names() {
                fv.bind(&name);
            }
        }
        Stmt::Const { name, value, .. } => {
            collect_expr(value, fv);
            fv.bind(&name.name);
        }
        Stmt::Expr(expr) => collect_expr(expr, fv),
    }
}

/// A block's statements, in a scope of their own.
fn collect_block(stmts: &[Stmt], fv: &mut FreeVars) {
    fv.scoped(|fv| {
        for stmt in stmts {
            collect_stmt(stmt, fv);
        }
    });
}

/// A `for` body, with the loop's position and element bindings in scope.
fn collect_loop_body(
    index: Option<&Identifier>,
    iterator: &Identifier,
    body: &[Stmt],
    fv: &mut FreeVars,
) {
    fv.scoped(|fv| {
        if let Some(index) = index {
            fv.bind(&index.name);
        }
        fv.bind(&iterator.name);
        collect_block(body, fv);
    });
}

fn collect_expr(expr: &Expr, fv: &mut FreeVars) {
    match expr {
        Expr::Literal(_, _) | Expr::Path { .. } => {}
        Expr::Instance { callee, .. } => collect_expr(callee, fv),
        Expr::Identifier(ident) => fv.read(&ident.name, ident.span),
        Expr::Binary { left, right, .. } => {
            collect_expr(left, fv);
            collect_expr(right, fv);
        }
        Expr::Call { func, args, .. } => {
            collect_expr(func, fv);
            for arg in args {
                collect_expr(arg, fv);
            }
        }
        Expr::Unary { operand, .. } => collect_expr(operand, fv),
        Expr::InterpString { parts, .. } => {
            for part in parts {
                if let InterpPart::Formatted { expr, .. } = part {
                    collect_expr(expr, fv);
                }
            }
        }
        Expr::Paren(inner, _) => collect_expr(inner, fv),
        Expr::StructLiteral { fields, base, .. } => {
            for field in fields {
                collect_expr(&field.value, fv);
            }
            if let Some(base) = base {
                collect_expr(base, fv);
            }
        }
        Expr::FieldAccess { object, .. } => collect_expr(object, fv),
        Expr::EnumStructLiteral { fields, .. } => {
            for field in fields {
                collect_expr(&field.value, fv);
            }
        }
        Expr::Cast { expr, .. } => collect_expr(expr, fv),
        Expr::If {
            condition,
            then_block,
            else_if_blocks,
            else_block,
            ..
        } => {
            collect_expr(condition, fv);
            collect_block(then_block, fv);
            for (cond, block) in else_if_blocks {
                collect_expr(cond, fv);
                collect_block(block, fv);
            }
            if let Some(block) = else_block {
                collect_block(block, fv);
            }
        }
        Expr::Block { stmts, .. }
        | Expr::Unsafe { stmts, .. }
        | Expr::Pool { stmts, .. }
        | Expr::Loop { body: stmts, .. } => collect_block(stmts, fv),
        Expr::Reference {
            operand, mutable, ..
        } => {
            if *mutable && let Some(ident) = bare_identifier(operand) {
                fv.mut_borrow(&ident.name, ident.span);
            }
            collect_expr(operand, fv)
        }
        Expr::Deref { operand, .. } => collect_expr(operand, fv),
        Expr::Try { operand, .. } => collect_expr(operand, fv),
        Expr::Range { start, end, .. } => {
            collect_expr(start, fv);
            collect_expr(end, fv);
        }
        Expr::ArrayLiteral { elements, .. } | Expr::TupleLiteral { elements, .. } => {
            for el in elements {
                collect_expr(el, fv);
            }
        }
        Expr::Index { object, index, .. } => {
            collect_expr(object, fv);
            collect_expr(index, fv);
        }
        Expr::TensorIndex {
            object, indices, ..
        } => {
            collect_expr(object, fv);
            collect_tensor_indices(indices, fv);
        }
        Expr::TupleIndex { object, .. } => collect_expr(object, fv),
        Expr::ArrayRest { array, .. } => collect_expr(array, fv),
        Expr::Match {
            scrutinee, arms, ..
        } => {
            collect_expr(scrutinee, fv);
            for arm in arms {
                fv.scoped(|fv| {
                    for pattern in &arm.patterns {
                        for name in pattern.binding_names() {
                            fv.bind(&name);
                        }
                    }
                    if let Some(guard) = &arm.guard {
                        collect_expr(guard, fv);
                    }
                    collect_expr(&arm.body, fv);
                });
            }
        }
        // A nested closure's parameters are bound in its own scope; its body may
        // reference this closure's captures, so its reads flow into the same footprint.
        Expr::Closure { params, body, .. } => fv.scoped(|fv| {
            for p in params {
                fv.bind(&p.name.name);
            }
            collect_expr(body, fv);
        }),
    }
}

/// The binding `expr` names, through any parentheses.
fn bare_identifier(expr: &Expr) -> Option<&Identifier> {
    match expr {
        Expr::Identifier(ident) => Some(ident),
        Expr::Paren(inner, _) => bare_identifier(inner),
        _ => None,
    }
}

/// Record the free variables the expressions inside an assignment place reach. The
/// root binding is recorded as an assignment by the caller, not as a read.
fn collect_place(place: &Place, fv: &mut FreeVars) {
    match place {
        Place::Var(_) => {}
        Place::Field { object, .. }
        | Place::TupleIndex { object, .. }
        | Place::Deref {
            pointer: object, ..
        } => collect_expr(object, fv),
        Place::Index { object, index, .. } => {
            collect_expr(object, fv);
            collect_expr(index, fv);
        }
        Place::TensorIndex {
            object, indices, ..
        } => {
            collect_expr(object, fv);
            collect_tensor_indices(indices, fv);
        }
    }
}

fn collect_tensor_indices(indices: &[TensorIndexArg], fv: &mut FreeVars) {
    for index in indices {
        match index {
            TensorIndexArg::Position(expr) => collect_expr(expr, fv),
            TensorIndexArg::Range {
                start, end, step, ..
            } => {
                collect_expr(start, fv);
                collect_expr(end, fv);
                if let Some(step) = step {
                    collect_expr(step, fv);
                }
            }
            TensorIndexArg::FullAxis(_) => {}
        }
    }
}
