use lexical_analysis::TokenKind;
use shared_types::{Identifier, Span};

use crate::errors::{ParseError, ParseResult};
use crate::precedence::Precedence;
use ast_types::Stmt;

use super::Parser;

/// A binding pattern on the left of a destructuring `val`/`mut`. Lives only
/// during parsing: it is expanded to ordinary variable declarations and never
/// reaches the AST.
pub(super) enum DestructurePattern {
    /// `_`: matches and discards the value, binding nothing.
    Wildcard,
    /// A binding name.
    Bind(Identifier),
    /// A nested tuple pattern `(a, b, ...)`.
    Tuple(Vec<DestructurePattern>),
    /// A struct pattern `Name { field, field: pattern, .. }`: each field matched by a
    /// sub-pattern, a shorthand field by a binding of its own name. The type name is
    /// syntax-only: field access in the desugar resolves against the scrutinee's own
    /// type, so it is not retained.
    Struct {
        fields: Vec<(Identifier, DestructurePattern)>,
    },
    /// An array pattern `[p0, p1, ..rest]` binding elements positionally with an
    /// optional trailing rest.
    Array(Vec<ArrayPatternElem>),
}

/// One element of an array destructuring pattern.
pub(super) enum ArrayPatternElem {
    /// A positional sub-pattern.
    Pattern(DestructurePattern),
    /// A trailing rest `..` (discarded) or `..name` (binds the remainder).
    Rest(Option<Identifier>),
}

impl Parser {
    /// Parse a const declaration statement: `const NAME: Type = expr`
    pub(crate) fn parse_const_stmt(&mut self, start_span: Span) -> ParseResult<Stmt> {
        let name_token = self.consume(TokenKind::Identifier(String::new()), "constant name")?;
        let name = if let TokenKind::Identifier(n) = name_token.kind {
            Identifier {
                name: n,
                span: name_token.span,
            }
        } else {
            return Err(ParseError::UnexpectedToken {
                found: name_token.kind,
                expected: "constant name".to_string(),
                span: name_token.span,
            });
        };

        self.skip_newlines();
        self.consume(TokenKind::Colon, "':'")?;
        self.skip_newlines();

        let ty = self.parse_type()?;

        self.skip_newlines();
        self.consume(TokenKind::Equal, "'='")?;
        self.skip_newlines();

        let value = self.parse_expr(Precedence::Lowest)?;
        let span = start_span.merge(value.span());

        Ok(Stmt::Const {
            name,
            ty,
            value,
            span,
        })
    }
}

impl Parser {
    /// Parse a variable declaration statement (val/mut)
    pub(crate) fn parse_var_decl(&mut self, mutable: bool, start_span: Span) -> ParseResult<Stmt> {
        let name_token = self.consume(TokenKind::Identifier(String::new()), "variable name")?;

        let name = if let TokenKind::Identifier(n) = name_token.kind {
            Identifier {
                name: n,
                span: name_token.span,
            }
        } else {
            return Err(ParseError::UnexpectedToken {
                found: name_token.kind,
                expected: "identifier".to_string(),
                span: name_token.span,
            });
        };

        self.skip_newlines();
        let ty = if self.check(&TokenKind::Colon) {
            self.advance();
            self.skip_newlines();
            Some(self.parse_type()?)
        } else {
            None
        };

        self.skip_newlines();
        if !self.check(&TokenKind::Equal) {
            let end = ty.as_ref().map_or(name.span, |t| t.span());
            return Err(ParseError::MissingInitializer {
                name: name.name,
                span: start_span.merge(end),
            });
        }
        self.advance();
        self.skip_newlines();
        let value = self.parse_expr(Precedence::Lowest)?;
        let span = start_span.merge(value.span());
        let init = Some(value);

        Ok(Stmt::VarDecl {
            name,
            ty,
            init,
            mutable,
            span,
        })
    }

    pub(crate) fn parse_return_stmt(&mut self, start_span: Span) -> ParseResult<Stmt> {
        self.skip_newlines();

        let value = if self.is_at_end()
            || matches!(
                self.peek_kind(),
                // A comma is here because a match arm body is comma-terminated; no
                // expression can begin with one, so it never hides a real value.
                Some(TokenKind::Newline | TokenKind::RightBrace | TokenKind::Comma)
            ) {
            None
        } else {
            Some(self.parse_expr(Precedence::Lowest)?)
        };

        let span = value
            .as_ref()
            .map(|e| start_span.merge(e.span()))
            .unwrap_or(start_span);

        Ok(Stmt::Return { value, span })
    }
}

impl Parser {
    /// Parse a single statement
    pub(crate) fn parse_stmt(&mut self) -> ParseResult<Stmt> {
        self.skip_newlines();

        let token = self.peek().ok_or_else(|| ParseError::UnexpectedEof {
            expected: "statement".to_string(),
        })?;

        match &token.kind {
            TokenKind::Val => {
                let start_span = token.span;
                let val_else = self.starts_val_else();
                self.advance();
                self.skip_newlines();
                if val_else {
                    return self.parse_val_else(start_span);
                }
                self.parse_var_decl(false, start_span)
            }
            TokenKind::Mut => {
                let start_span = token.span;
                self.advance();
                self.skip_newlines();
                self.parse_var_decl(true, start_span)
            }
            TokenKind::Const => {
                let start_span = token.span;
                self.advance();
                self.skip_newlines();
                self.parse_const_stmt(start_span)
            }
            TokenKind::Return => {
                let start_span = token.span;
                self.advance();
                self.parse_return_stmt(start_span)
            }
            TokenKind::If => {
                let start_span = token.span;
                self.advance();
                self.parse_if_chain(start_span, true)
                    .map(super::conditionals::IfChain::into_stmt)
            }
            TokenKind::While => {
                let start_span = token.span;
                self.advance();
                self.parse_while_stmt(start_span, None)
            }
            TokenKind::Loop => {
                let start_span = token.span;
                self.advance();
                self.parse_loop_stmt(start_span, None)
            }
            TokenKind::For => {
                let start_span = token.span;
                self.advance();
                self.parse_for_stmt(start_span, None)
            }
            TokenKind::Break => {
                let span = token.span;
                self.advance();
                self.parse_break_stmt(span)
            }
            TokenKind::Continue => {
                let span = token.span;
                self.advance();
                let label = self.parse_optional_loop_label();
                Ok(Stmt::Continue { label, span })
            }
            TokenKind::Lifetime(_) => self.parse_labeled_loop(),
            TokenKind::Identifier(name) if self.unquoted_label_ahead() => {
                Err(ParseError::UnquotedLoopLabel {
                    name: name.clone(),
                    span: token.span,
                })
            }
            _ => self.parse_expr_stmt(),
        }
    }

    /// Parse a statement that begins with an expression: an assignment when an
    /// assignment operator follows the expression, and an expression statement
    /// otherwise.
    fn parse_expr_stmt(&mut self) -> ParseResult<Stmt> {
        let expr = self.parse_expr(Precedence::Lowest)?;
        if self.at_assignment_operator() {
            return self.parse_assign_tail(expr);
        }
        Ok(Stmt::Expr(expr))
    }

    /// Parse one source statement and append the resulting AST statement(s) to
    /// `out`. Most statements append exactly one node, but a tuple-destructuring
    /// bind `val (a, b) = e` desugars to several (a temp binding plus one
    /// projection per leaf), so it is spliced in here rather than forcing the
    /// single-`Stmt` shape of [`Parser::parse_stmt`].
    pub(crate) fn parse_stmt_into(&mut self, out: &mut Vec<Stmt>) -> ParseResult<()> {
        self.nested(|p| p.at_statement_level(|p| p.parse_stmt_into_here(out)))?;
        self.expect_line_end("a newline or '}' to end the statement")
    }

    /// A statement ends at a newline, the `}` closing its block, or the end of input.
    /// Anything else on the same line is a second expression the statement never
    /// read: without this, `val x = 5 6` bound 5 and parsed `6` as its own statement.
    /// A newline already consumed counts too, since `if c { }` with no `else` skips
    /// the line break while looking for one. Items obey the same rule, so `expected`
    /// names which of the two ended.
    pub(super) fn expect_line_end(&self, expected: &str) -> ParseResult<()> {
        let ended_on_newline = self
            .current
            .checked_sub(1)
            .and_then(|i| self.tokens.get(i))
            .is_some_and(|t| matches!(t.kind, TokenKind::Newline));
        match self.peek() {
            Some(token)
                if !ended_on_newline
                    && !matches!(
                        token.kind,
                        TokenKind::Newline | TokenKind::RightBrace | TokenKind::Eof
                    ) =>
            {
                Err(ParseError::UnexpectedToken {
                    found: token.kind.clone(),
                    expected: expected.to_string(),
                    span: token.span,
                })
            }
            _ => Ok(()),
        }
    }

    fn parse_stmt_into_here(&mut self, out: &mut Vec<Stmt>) -> ParseResult<()> {
        self.skip_newlines();
        if matches!(self.peek_kind(), Some(TokenKind::Val | TokenKind::Mut)) {
            let mutable = matches!(self.peek_kind(), Some(TokenKind::Mut));
            // A tuple `(`, array `[`, or struct `Name {` pattern after the keyword is a
            // destructuring bind; anything else is an ordinary variable
            // declaration (`val name`, `val name: T`).
            if self.starts_destructure_pattern() {
                let kw = self.advance().ok_or_else(|| ParseError::UnexpectedEof {
                    expected: "'val' or 'mut'".to_string(),
                })?;
                let start_span = kw.span;
                self.skip_newlines();
                return self.parse_destructure_bind(mutable, start_span, out);
            }
        }
        out.push(self.parse_stmt()?);
        Ok(())
    }

    /// Parse a block whose value nothing reads: a loop body, or the body of a function that
    /// returns nothing. Its tail is then a statement like the rest, so a tail `if val`
    /// chain may have branches of different types, as a tail `if` may.
    pub(crate) fn parse_unit_block(&mut self) -> ParseResult<Vec<Stmt>> {
        let mut statements = self.parse_block()?;
        if let Some(last) = statements.last_mut() {
            self.discard_if_val_value(last);
        }
        Ok(statements)
    }

    pub(crate) fn parse_block(&mut self) -> ParseResult<Vec<Stmt>> {
        self.consume(TokenKind::LeftBrace, "'{'")?;
        self.skip_newlines();

        let mut statements = Vec::new();

        while !self.check(&TokenKind::RightBrace) && !self.is_at_end() {
            self.parse_stmt_into(&mut statements)?;
            self.skip_newlines();
        }

        self.consume(TokenKind::RightBrace, "'}'")?;

        // Only the tail of a block is its value.
        if let Some((_, leading)) = statements.split_last_mut() {
            for stmt in leading {
                self.discard_if_val_value(stmt);
            }
        }
        Ok(statements)
    }
}

/// Extract the span from a statement: shared by span-calculation in block-ending logic.
pub(crate) fn stmt_span(stmt: &Stmt) -> shared_types::Span {
    match stmt {
        Stmt::VarDecl { span, .. } => *span,
        Stmt::ValElse { span, .. } => *span,
        Stmt::Const { span, .. } => *span,
        Stmt::Assign { span, .. } => *span,
        Stmt::Return { span, .. } => *span,
        Stmt::If { span, .. } => *span,
        Stmt::While { span, .. } => *span,
        Stmt::ForRange { span, .. } => *span,
        Stmt::ForEach { span, .. } => *span,
        Stmt::Break { span, .. } => *span,
        Stmt::Continue { span, .. } => *span,
        Stmt::Expr(e) => e.span(),
    }
}
