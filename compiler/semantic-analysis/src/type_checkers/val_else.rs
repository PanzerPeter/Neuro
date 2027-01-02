// Type checking for `val PATTERN = value else |binding| { ... }`.
//
// Two rules make this more than a one-armed `match`: the pattern's bindings land in
// the ENCLOSING scope (so the rest of the block sees them), and the `else` branch must
// leave that scope: a branch that can fall through would reach code whose bindings
// were never initialized.

use ast_types::{Expr, InterpPart, Pattern, Stmt};
use shared_types::{Identifier, Span};

use super::TypeChecker;
use super::collections::OPTION_ENUM;
use crate::errors::TypeError;
use crate::symbol_table::pending_key;
use crate::types::Type;

/// The fallible enum whose `else |name|` binds a payload rather than the scrutinee.
const RESULT_ENUM: &str = "Result";
/// The `Result` variant an `else` branch is reached through.
const RESULT_FAILURE_VARIANT: &str = "Err";
/// The names a builtin call must have to end the branch on its own.
const DIVERGING_BUILTINS: &[&str] = &["panic", "unreachable"];

impl TypeChecker {
    /// Check a `val-else` statement.
    ///
    /// The scrutinee is checked first so the pattern and the `else` binding both
    /// resolve against a concrete type; the `else` branch is then checked in its own
    /// scope, and only afterwards are the pattern's bindings introduced: the branch
    /// must not see the bindings its failure means were never produced.
    pub(crate) fn check_val_else(
        &mut self,
        pattern: &Pattern,
        annotation: Option<&ast_types::Type>,
        value: &Expr,
        else_binding: Option<&Identifier>,
        else_block: &[Stmt],
        span: Span,
    ) -> Option<()> {
        // An annotation types the scrutinee, as `let PAT: T = ... else` does in Rust, so a
        // value typed by its context (`file.tensor(name)`) can be bound this way too.
        let declared = annotation.and_then(|ty| self.resolve_type(ty));
        let mut scrut_ty = self
            .check_expr(value, declared.as_ref())
            .unwrap_or(Type::Unknown);
        if let Some(declared) = declared {
            if !self.assignable(&scrut_ty, &declared) {
                self.record_type_mismatch(&declared, scrut_ty, value.span());
            }
            scrut_ty = declared;
        }

        let mut bindings: Vec<(String, Type, Span)> = Vec::new();
        self.check_pattern(pattern, &scrut_ty, &mut bindings);

        let else_binding = else_binding.filter(|ident| ident.name != "_");
        let else_binding_ty = match else_binding {
            Some(ident) => self.else_binding_type(ident, &scrut_ty),
            None => None,
        };

        self.symbols.push_scope();
        if let (Some(ident), Some(ty)) = (else_binding, else_binding_ty) {
            self.refuse_reserved_binding_name(&ident.name, ident.span);
            let _ = self.symbols.define(ident.name.clone(), ty, false);
        }
        for stmt in else_block {
            let _ = self.check_stmt(stmt);
        }
        self.pop_scope();

        if !stmts_diverge(else_block) {
            self.record_error(TypeError::ValElseMustDiverge { span });
        }

        // A binding that owns something moves the scrutinee, as an ordinary `val` does. One
        // that takes only `Copy` parts leaves it usable, as the same pattern in a `match`
        // arm does.
        if bindings
            .iter()
            .any(|(_, ty, _)| self.is_type_move_tracked(ty))
        {
            self.record_move(value);
        }
        // A binding is a part of the scrutinee, so it holds what the scrutinee borrows.
        let mut declared = std::collections::HashSet::new();
        for (name, ty, binding_span) in bindings {
            // In a program already refused, an `Unknown` binding came from an error and is
            // bound so later uses do not report it again as undefined. Otherwise it came
            // from a diverging scrutinee, which leaves nothing to bind.
            if matches!(ty, Type::Unknown) && self.errors.is_empty() {
                continue;
            }
            self.refuse_reserved_binding_name(&name, binding_span);
            if !declared.insert(name.clone()) {
                self.record_error(TypeError::VariableAlreadyDefined {
                    name,
                    span: binding_span,
                });
                continue;
            }
            // A `val` like any other: it may shadow a name of this block, the scrutinee's
            // included, so its borrows are taken while the name still means the old binding.
            self.symbols.define_pending(&name, ty.clone(), false);
            self.hold_part_borrows(&pending_key(&name), value, &ty);
            self.symbols.commit_pending(&name);
        }
        Some(())
    }

    /// The type `else |name|` binds: a `Result`'s `Err` payload, nothing for an `Option`
    /// (whose failure variant carries no payload, so the binding is reported), and the
    /// untouched scrutinee for every other type.
    fn else_binding_type(&mut self, ident: &Identifier, scrut_ty: &Type) -> Option<Type> {
        if matches!(scrut_ty, Type::Unknown) {
            return None;
        }
        let Type::Enum(instance) = scrut_ty.referent() else {
            return Some(scrut_ty.clone());
        };
        // A monomorphized `Result<i32, string>` answers with the template it came from;
        // a program shadowing the prelude with its own enum is its own base.
        let base = self
            .enum_instance_base(instance)
            .unwrap_or_else(|| instance.clone());
        match base.as_str() {
            OPTION_ENUM => {
                self.record_error(TypeError::ValElseBindingOnOption {
                    name: ident.name.clone(),
                    span: ident.span,
                });
                None
            }
            RESULT_ENUM => self
                .lookup_enum_variant(instance, RESULT_FAILURE_VARIANT)
                .and_then(|info| info.fields.first().map(|(_, ty)| ty.clone())),
            _ => Some(scrut_ty.clone()),
        }
    }
}

/// The operand whose own type decides what `expr` means: a receiver, the left side of an
/// operator, the source of a cast. A position the context types (an argument, an index, a
/// right operand) is not one.
fn type_giving_operand(expr: &Expr) -> Option<&Expr> {
    match expr {
        Expr::Binary { left, .. } => Some(left),
        Expr::FieldAccess { object, .. }
        | Expr::TupleIndex { object, .. }
        | Expr::Index { object, .. }
        | Expr::TensorIndex { object, .. } => Some(object),
        Expr::Cast { expr, .. } => Some(expr),
        Expr::Reference { operand, .. }
        | Expr::Deref { operand, .. }
        | Expr::Try { operand, .. } => Some(operand),
        Expr::Call { func, .. } => match func.as_ref() {
            Expr::FieldAccess { object, .. } => Some(object),
            _ => None,
        },
        Expr::InterpString { parts, .. } => parts.iter().find_map(|part| match part {
            InterpPart::Formatted { expr, .. } if expr_diverges(expr) => Some(expr.as_ref()),
            _ => None,
        }),
        _ => None,
    }
}

impl TypeChecker {
    /// Report an operand of `expr` that never produces the value whose type `expr` reads.
    pub(crate) fn refuse_diverging_operand(&mut self, expr: &Expr) -> bool {
        type_giving_operand(expr).is_some_and(|operand| self.refuse_untyped_exit(operand))
    }

    /// Report `value` when it never produces a value, in a position only it could type.
    pub(crate) fn refuse_untyped_exit(&mut self, value: &Expr) -> bool {
        let diverges = expr_diverges(value);
        if diverges {
            self.record_error(TypeError::DivergingOperand { span: value.span() });
        }
        diverges
    }
}

/// Whether a statement list is guaranteed to leave the enclosing scope.
///
/// Any diverging statement suffices: everything after it is unreachable, so the list
/// as a whole cannot fall through.
pub(crate) fn stmts_diverge(stmts: &[Stmt]) -> bool {
    stmts.iter().any(stmt_diverges)
}

pub(crate) fn stmt_diverges(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Return { .. } | Stmt::Break { .. } | Stmt::Continue { .. } => true,
        Stmt::If {
            then_block,
            else_if_blocks,
            else_block: Some(else_block),
            ..
        } => {
            stmts_diverge(then_block)
                && else_if_blocks.iter().all(|(_, block)| stmts_diverge(block))
                && stmts_diverge(else_block)
        }
        Stmt::Expr(expr) => expr_diverges(expr),
        // A nested `val-else` diverges only through its own else branch, which cannot
        // stand in for this one: the outer branch still falls through on a match.
        _ => false,
    }
}

pub(crate) fn expr_diverges(expr: &Expr) -> bool {
    match expr {
        Expr::Paren(inner, _) => expr_diverges(inner),
        Expr::Call { func, .. } => match func.as_ref() {
            Expr::Identifier(ident) => DIVERGING_BUILTINS.contains(&ident.name.as_str()),
            _ => false,
        },
        Expr::Block { stmts, .. } | Expr::Unsafe { stmts, .. } => stmts_diverge(stmts),
        Expr::If {
            then_block,
            else_if_blocks,
            else_block: Some(else_block),
            ..
        } => {
            stmts_diverge(then_block)
                && else_if_blocks.iter().all(|(_, block)| stmts_diverge(block))
                && stmts_diverge(else_block)
        }
        Expr::Match { arms, .. } => {
            !arms.is_empty() && arms.iter().all(|arm| expr_diverges(&arm.body))
        }
        _ => false,
    }
}
