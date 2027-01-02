// Parser implementation using Pratt parsing for expressions

use lexical_analysis::{Token, TokenKind};

use crate::errors::{ParseError, ParseResult};
use shared_types::Span;

mod conditionals;
mod expr_index;
mod expr_infix;
mod expr_prefix;
mod expr_turbofish;
mod expressions;
mod extent_exprs;
mod interpolation;
mod item_enums;
mod item_functions;
mod item_impls;
mod item_imports;
mod item_structs;
mod items;
mod patterns;
pub(crate) mod size_params;
mod statements;
mod stmt_assignments;
mod stmt_destructure;
mod stmt_loops;
mod stmt_val_else;
mod type_aliases;
mod types;

/// Maximum nesting depth, across every recursive production, to prevent stack overflow.
const MAX_NESTING_DEPTH: usize = 256;

pub(crate) struct Parser {
    pub(super) tokens: Vec<Token>,
    pub(super) current: usize,
    /// How many nested expressions, statements, types, patterns and module blocks
    /// enclose the current position. See [`Parser::nested`].
    pub(super) nesting_depth: usize,
    /// When true, an identifier followed by `{` is NOT parsed as a struct literal.
    /// Set to true inside if/while/for conditions to prevent consuming the block's `{`.
    /// Cleared again inside a delimiter pair: see [`Parser::inside_delimiters`].
    pub(super) no_struct_lit: bool,
    /// How many `(` / `[` pairs enclose the current position since the innermost
    /// statement or match arm began. Inside one a newline never ends the expression,
    /// so a line opening with a token that could begin an expression still continues.
    pub(super) delimiter_depth: u32,
    /// Monotonic counter for the synthetic temporaries a tuple-destructuring bind
    /// (`val (a, b) = e`) desugars to. Each `__destructure_N` name is unique
    /// within a parse so nested or repeated destructures never collide.
    pub(super) destructure_counter: usize,
    /// Lifetime names the enclosing items declare, outermost first. A lifetime argument
    /// in a type application (`Ref<'a>`) is checked against it and then dropped, since
    /// nothing past the parser reads one.
    pub(super) lifetime_scope: Vec<String>,
    /// How many lifetimes have been named in type position so far, `'_` left out.
    pub(super) named_lifetimes: usize,
    /// The spans of the `match` expressions `if val` chains parsed to. A block reads it to
    /// find a chain whose value its position discards: see [`Parser::parse_block`].
    pub(super) if_val_matches: std::collections::HashSet<Span>,
    /// How the method whose body is being parsed borrows its receiver, with whether that
    /// borrow is exclusive. `None` outside a method and in one that takes `self` by value.
    pub(super) self_borrow: Option<bool>,
}

impl Parser {
    pub fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            current: 0,
            nesting_depth: 0,
            no_struct_lit: false,
            delimiter_depth: 0,
            destructure_counter: 0,
            lifetime_scope: Vec::new(),
            named_lifetimes: 0,
            if_val_matches: std::collections::HashSet::new(),
            self_borrow: None,
        }
    }

    pub(super) fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.current)
    }

    pub(super) fn peek_kind(&self) -> Option<&TokenKind> {
        self.peek().map(|t| &t.kind)
    }

    pub(super) fn is_at_end(&self) -> bool {
        matches!(self.peek_kind(), Some(TokenKind::Eof) | None)
    }

    pub(super) fn advance(&mut self) -> Option<Token> {
        if !self.is_at_end() {
            let token = self.tokens.get(self.current).cloned();
            self.current += 1;
            token
        } else {
            None
        }
    }

    /// The span of the token consumed last, `fallback` when nothing has been. After a
    /// block this is its closing `}`, which is where a block-bodied construct ends.
    pub(super) fn previous_span(&self, fallback: Span) -> Span {
        self.current
            .checked_sub(1)
            .and_then(|i| self.tokens.get(i))
            .map_or(fallback, |t| t.span)
    }

    /// Compares the variant only, not payloads: `check(&TokenKind::Identifier(String::new()))`
    /// matches any identifier.
    pub(super) fn check(&self, kind: &TokenKind) -> bool {
        if let Some(current_kind) = self.peek_kind() {
            std::mem::discriminant(current_kind) == std::mem::discriminant(kind)
        } else {
            false
        }
    }

    /// `message` is what the error reports as expected.
    pub(super) fn consume(&mut self, expected: TokenKind, message: &str) -> ParseResult<Token> {
        if self.check(&expected) {
            self.advance().ok_or_else(|| ParseError::UnexpectedEof {
                expected: message.to_string(),
            })
        } else if let Some(token) = self.peek() {
            Err(ParseError::UnexpectedToken {
                found: token.kind.clone(),
                expected: message.to_string(),
                span: token.span,
            })
        } else {
            Err(ParseError::UnexpectedEof {
                expected: message.to_string(),
            })
        }
    }

    /// Consume an identifier token, returning it as an [`Identifier`]. `role`
    /// describes what was expected (e.g. "enum name") for the error message.
    pub(super) fn consume_identifier(
        &mut self,
        role: &str,
    ) -> ParseResult<shared_types::Identifier> {
        let token = self.consume(TokenKind::Identifier(String::new()), role)?;
        if let TokenKind::Identifier(name) = token.kind {
            Ok(shared_types::Identifier {
                name,
                span: token.span,
            })
        } else {
            Err(ParseError::UnexpectedToken {
                found: token.kind,
                expected: role.to_string(),
                span: token.span,
            })
        }
    }

    /// Consume a name that may be module-qualified (`geometry::Drawable`), folding every
    /// segment into one [`Identifier`]: module resolution splits it again, exactly as it does
    /// for a qualified type or expression path.
    pub(super) fn consume_path_name(
        &mut self,
        role: &str,
    ) -> ParseResult<shared_types::Identifier> {
        let mut name = self.consume_identifier(role)?;
        while self.check(&TokenKind::ColonColon)
            && matches!(
                self.tokens.get(self.current + 1).map(|t| &t.kind),
                Some(TokenKind::Identifier(_))
            )
        {
            self.advance();
            let segment = self.consume_identifier(role)?;
            name = shared_types::Identifier {
                name: format!("{}::{}", name.name, segment.name),
                span: name.span.merge(segment.span),
            };
        }
        Ok(name)
    }

    /// Parse `f` in a guarded-header position (an `if`/`while` condition, a `for`
    /// iterable, a `match` scrutinee, a match-arm guard): a bare `Ident {` there opens
    /// the header's body block, so it must not be read as a struct literal. The
    /// previous guard state is restored afterwards, so nesting behaves.
    pub(super) fn guarded_header<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> ParseResult<T>,
    ) -> ParseResult<T> {
        self.with_struct_lit_guard(true, f)
    }

    /// Parse `f` inside a delimiter pair: `( ... )`, `[ ... ]`, or an argument list.
    /// A `{` there cannot be a header's body block, so a struct literal is unambiguous
    /// and the guard is lifted for the duration.
    pub(super) fn inside_delimiters<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> ParseResult<T>,
    ) -> ParseResult<T> {
        self.delimiter_depth += 1;
        let result = self.with_struct_lit_guard(false, f);
        self.delimiter_depth -= 1;
        result
    }

    /// Parse `f` where a newline ends a statement again: a block's statements or a
    /// match arm, even when the block itself sits inside a delimiter pair.
    pub(super) fn at_statement_level<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> ParseResult<T>,
    ) -> ParseResult<T> {
        let saved = std::mem::replace(&mut self.delimiter_depth, 0);
        let result = f(self);
        self.delimiter_depth = saved;
        result
    }

    /// Parse `f` one nesting level deeper, failing with
    /// [`ParseError::MaxDepthExceeded`] past [`MAX_NESTING_DEPTH`].
    ///
    /// Every recursive production goes through here: expressions, statements, types,
    /// patterns and module blocks each recurse on their own, so a limit on expressions
    /// alone left `if` nesting, `Vec<Vec<...>>` and `Some(Some(...))` free to overflow
    /// the stack. One counter covers them all because they nest inside one another.
    pub(super) fn nested<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> ParseResult<T>,
    ) -> ParseResult<T> {
        if self.nesting_depth >= MAX_NESTING_DEPTH {
            return Err(ParseError::MaxDepthExceeded(MAX_NESTING_DEPTH));
        }
        self.nesting_depth += 1;
        let result = f(self);
        self.nesting_depth -= 1;
        result
    }

    /// Run `f` with [`Parser::no_struct_lit`] forced to `guarded`, restoring the
    /// previous value on both the success and the error path.
    fn with_struct_lit_guard<T>(
        &mut self,
        guarded: bool,
        f: impl FnOnce(&mut Self) -> ParseResult<T>,
    ) -> ParseResult<T> {
        let saved = std::mem::replace(&mut self.no_struct_lit, guarded);
        let result = f(self);
        self.no_struct_lit = saved;
        result
    }

    pub(super) fn skip_newlines(&mut self) {
        while matches!(self.peek_kind(), Some(TokenKind::Newline)) {
            self.advance();
        }
    }

    /// Call with the cursor just past a list's `,`. Skips newlines and reports whether
    /// `close` follows, which makes that comma a trailing one. A trailing comma is
    /// accepted only when the closing delimiter sits on a later line: `f(a, b,)` on one
    /// line stays an error, reported by whatever parses the next element.
    /// Refuse a comma that its list's closing `)`, `]` or `}` follows on the same line. A
    /// trailing comma belongs to a list that spans lines. The parameter, argument and array
    /// loops refuse one as they read it, so a program that parsed has its remaining lists
    /// (fields, variants, tuples, patterns, arms, imports) checked here, by one rule.
    pub(super) fn refuse_one_line_trailing_comma(&self) -> ParseResult<()> {
        for pair in self.tokens.windows(2) {
            if pair[0].kind == TokenKind::Comma
                && matches!(
                    pair[1].kind,
                    TokenKind::RightParen | TokenKind::RightBracket | TokenKind::RightBrace
                )
            {
                return Err(ParseError::OneLineTrailingComma { span: pair[0].span });
            }
        }
        Ok(())
    }

    pub(super) fn trailing_comma_before(&mut self, close: &TokenKind) -> bool {
        let line_ended = self.check(&TokenKind::Newline);
        self.skip_newlines();
        line_ended && self.check(close)
    }

    /// The kind of the next token that is not a newline, without consuming anything.
    /// Used to decide whether a newline is a statement boundary or a continuation.
    pub(super) fn peek_next_nonnewline_kind(&self) -> Option<&TokenKind> {
        let mut i = self.current;
        while matches!(
            self.tokens.get(i).map(|t| &t.kind),
            Some(TokenKind::Newline)
        ) {
            i += 1;
        }
        self.tokens.get(i).map(|t| &t.kind)
    }
}
