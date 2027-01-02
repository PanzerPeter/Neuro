// Lint warnings over checked bodies, and `@allow`.

use ast_types::{Attribute, Item, MethodDef, Stmt};

use crate::warnings::{Warning, WarningCode};

use super::TypeChecker;

impl TypeChecker {
    /// Walk every function and method body emitting lint warnings.
    ///
    /// Currently implements `prefer_loop_over_while_true`: a
    /// `while true { ... }` statement is replaced by `loop { ... }` for
    /// stylistic reasons; the warning is suppressed when the enclosing
    /// function carries `@allow(prefer_loop_over_while_true)`.
    pub(super) fn run_lints(&mut self, items: &[Item]) {
        for item in items {
            match item {
                Item::Function(func) => {
                    let suppress_while_true =
                        attr_allows(&func.attributes, WarningCode::PreferLoopOverWhileTrue);
                    self.lint_block(&func.body, suppress_while_true);
                }
                Item::Impl(def) => {
                    for method in &def.methods {
                        let suppress_while_true =
                            attr_allows(&method.attributes, WarningCode::PreferLoopOverWhileTrue);
                        self.lint_method(method, suppress_while_true);
                    }
                }
                Item::Struct(_)
                | Item::Const(_)
                | Item::Enum(_)
                | Item::Newtype(_)
                | Item::Trait(_)
                | Item::Import(_)
                | Item::Module(_)
                | Item::NoPrelude(_) => {}
            }
        }
    }

    /// Drop the warnings recorded since `from` that `attributes` opt out of. The lint walk
    /// reads a body's `@allow` itself; this covers the warnings type checking raises
    /// while it is inside that body.
    pub(crate) fn drop_allowed_warnings(&mut self, from: usize, attributes: &[Attribute]) {
        let raised = self.warnings.split_off(from);
        self.warnings.extend(
            raised
                .into_iter()
                .filter(|warning| !attr_allows(attributes, warning.code)),
        );
    }

    fn lint_method(&mut self, method: &MethodDef, suppress_while_true: bool) {
        self.lint_block(&method.body, suppress_while_true);
    }

    fn lint_block(&mut self, body: &[Stmt], suppress_while_true: bool) {
        for stmt in body {
            self.lint_stmt(stmt, suppress_while_true);
        }
    }

    fn lint_stmt(&mut self, stmt: &Stmt, suppress_while_true: bool) {
        match stmt {
            Stmt::While {
                condition, body, ..
            } => {
                if !suppress_while_true && is_literal_true(condition) {
                    self.warnings.push(Warning {
                        code: WarningCode::PreferLoopOverWhileTrue,
                        message: "`while true { ... }` should be written as `loop { ... }`; \
                             silence with `@allow(prefer_loop_over_while_true)` on the \
                             enclosing function"
                            .to_string(),
                        span: condition.span(),
                    });
                }
                self.lint_block(body, suppress_while_true);
            }
            Stmt::If {
                then_block,
                else_if_blocks,
                else_block,
                ..
            } => {
                self.lint_block(then_block, suppress_while_true);
                for (_, block) in else_if_blocks {
                    self.lint_block(block, suppress_while_true);
                }
                if let Some(block) = else_block {
                    self.lint_block(block, suppress_while_true);
                }
            }
            Stmt::ForRange { body, .. } => {
                self.lint_block(body, suppress_while_true);
            }
            Stmt::Expr(ast_types::Expr::Loop { body, .. }) => {
                self.lint_block(body, suppress_while_true);
            }
            _ => {}
        }
    }
}

/// True when `expr` is the bare boolean literal `true`. Parenthesised
/// `(true)` is intentionally not matched so that authors who want to keep
/// `while true` style can do so via the explicit escape hatch.
fn is_literal_true(expr: &ast_types::Expr) -> bool {
    matches!(
        expr,
        ast_types::Expr::Literal(shared_types::Literal::Boolean(true), _)
    )
}

/// True when the attribute list contains `@allow(<warning>)` for the given
/// warning code.
fn attr_allows(attributes: &[Attribute], code: WarningCode) -> bool {
    let allow_id = code.name();
    attributes
        .iter()
        .filter(|attr| attr.name.name == "allow")
        .any(|attr| attr.args.iter().any(|arg| arg.name == allow_id))
}
