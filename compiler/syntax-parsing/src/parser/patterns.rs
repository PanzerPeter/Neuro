// Parsing for `match` expressions and their patterns.

use lexical_analysis::{StringValue, TokenKind};
use shared_types::{Identifier, Literal, Span};

use crate::errors::{ParseError, ParseResult};
use crate::precedence::Precedence;
use ast_types::{ArrayPatternRest, EnumPatternPayload, Expr, FieldPattern, MatchArm, Pattern};

use super::Parser;
use super::expr_prefix::receiver_place;
use super::statements::stmt_span;
use super::types::SELF_TYPE_NAME;

impl Parser {
    /// Parse a `match` expression. The `match` keyword is already consumed;
    /// `start_span` is its span. The scrutinee is parsed with struct-literals
    /// suppressed so `match x { ... }` reads `x` as the scrutinee, not `x { ... }`.
    pub(super) fn parse_match_expr(&mut self, start_span: Span) -> ParseResult<Expr> {
        self.skip_newlines();
        let scrutinee = receiver_place(self.guarded_header(|p| p.parse_expr(Precedence::Lowest))?);
        self.skip_newlines();

        self.consume(TokenKind::LeftBrace, "'{' to open match body")?;
        self.skip_newlines();

        let mut arms = Vec::new();
        while !self.check(&TokenKind::RightBrace) && !self.is_at_end() {
            arms.push(self.at_statement_level(|p| p.parse_match_arm())?);
            self.skip_newlines();
            if self.check(&TokenKind::Comma) {
                self.advance();
                self.skip_newlines();
            }
        }

        let close = self.consume(TokenKind::RightBrace, "'}' to close match body")?;
        Ok(Expr::Match {
            scrutinee: Box::new(scrutinee),
            arms,
            span: start_span.merge(close.span),
        })
    }

    /// Parse one match arm: `pattern ('|' pattern)* ('if' guard)? '=>' body`.
    fn parse_match_arm(&mut self) -> ParseResult<MatchArm> {
        let first = self.parse_pattern()?;
        let start_span = first.span();
        let mut patterns = vec![first];
        while self.check(&TokenKind::Pipe) {
            self.advance();
            self.skip_newlines();
            patterns.push(self.parse_pattern()?);
        }

        // Optional guard. Struct literals are suppressed inside the guard so a
        // trailing brace cannot be read as one; `=>` is not an operator and always
        // ends the guard expression.
        let guard = if self.check(&TokenKind::If) {
            self.advance();
            self.skip_newlines();
            let guard = self.guarded_header(|p| p.parse_expr(Precedence::Lowest))?;
            Some(Box::new(guard))
        } else {
            None
        };

        self.skip_newlines();
        self.consume(TokenKind::FatArrow, "'=>' after match pattern")?;
        self.skip_newlines();
        // A bare `return`, `break` or `continue` is a valid arm body.
        let body = self.parse_expr_or_exit(Precedence::Lowest)?;
        let span = start_span.merge(body.span());

        Ok(MatchArm {
            patterns,
            guard,
            body: Box::new(body),
            span,
        })
    }

    /// An expression where a scope exit may stand in for a value: a match arm body or a
    /// `??` fallback. `return` / `break` / `continue` are statements, not expressions, so
    /// an unbraced one reaches the expression as the single-statement block its braced
    /// spelling already produces. The braces carry no information.
    pub(super) fn parse_expr_or_exit(&mut self, precedence: Precedence) -> ParseResult<Expr> {
        match self.peek_kind() {
            Some(TokenKind::Return | TokenKind::Break | TokenKind::Continue) => {
                let stmt = self.parse_stmt()?;
                let span = stmt_span(&stmt);
                Ok(Expr::Block {
                    stmts: vec![stmt],
                    span,
                })
            }
            _ => self.parse_expr(precedence),
        }
    }

    /// Parse a single pattern: a wildcard, binding, `@` binding, literal, range, array or
    /// enum variant pattern.
    pub(super) fn parse_pattern(&mut self) -> ParseResult<Pattern> {
        self.nested(Self::parse_pattern_here)
    }

    fn parse_pattern_here(&mut self) -> ParseResult<Pattern> {
        self.skip_newlines();
        let token = self.peek().ok_or_else(|| ParseError::UnexpectedEof {
            expected: "pattern".to_string(),
        })?;

        match &token.kind {
            TokenKind::Identifier(name) => {
                let name = name.clone();
                let span = token.span;
                self.advance();
                if name == "_" {
                    return Ok(Pattern::Wildcard(span));
                }
                if self.check(&TokenKind::ColonColon) {
                    let enum_name = Identifier { name, span };
                    return self.parse_enum_pattern(enum_name);
                }
                // `Some(n)`: a variant an import brought into scope. A payload settles
                // the reading; a bare `None` cannot be told from a binding here and is
                // resolved against the same import table during module resolution.
                if self.check(&TokenKind::LeftParen) || self.check(&TokenKind::LeftBrace) {
                    let variant = Identifier { name, span };
                    let (payload, end_span) = self.parse_variant_payload_pattern(variant.span)?;
                    return Ok(Pattern::UnqualifiedEnum {
                        span: variant.span.merge(end_span),
                        variant,
                        payload,
                    });
                }
                let name = Identifier { name, span };
                if self.check(&TokenKind::At) {
                    self.advance();
                    let pattern = self.parse_pattern()?;
                    return Ok(Pattern::At {
                        span: span.merge(pattern.span()),
                        name,
                        pattern: Box::new(pattern),
                    });
                }
                Ok(Pattern::Binding(name))
            }
            TokenKind::LeftBracket => self.parse_array_match_pattern(),
            TokenKind::LeftParen => self.parse_tuple_match_pattern(),
            // `Self::Variant` or the struct pattern `Self { .. }`: a bare `Self` would read
            // as a binding of that name.
            TokenKind::SelfUpper => {
                let span = token.span;
                self.advance();
                if self.check(&TokenKind::LeftBrace) {
                    let (fields, end_span) = self.parse_field_patterns()?;
                    return Ok(Pattern::Struct {
                        name: Identifier {
                            name: SELF_TYPE_NAME.to_string(),
                            span,
                        },
                        fields,
                        span: span.merge(end_span),
                    });
                }
                if !self.check(&TokenKind::ColonColon) {
                    return Err(ParseError::UnexpectedToken {
                        found: TokenKind::SelfUpper,
                        expected: "`::Variant` or `{` after `Self` in a pattern".to_string(),
                        span,
                    });
                }
                let enum_name = Identifier {
                    name: SELF_TYPE_NAME.to_string(),
                    span,
                };
                self.parse_enum_pattern(enum_name)
            }
            _ => {
                // A literal-headed pattern: a bare literal, or the start of a range.
                let (start_lit, start_span) = self.parse_pattern_literal()?;
                if self.check(&TokenKind::DotDot) || self.check(&TokenKind::DotDotEqual) {
                    let inclusive = self.check(&TokenKind::DotDotEqual);
                    self.advance();
                    let (end_lit, end_span) = self.parse_pattern_literal()?;
                    return Ok(Pattern::Range {
                        start: start_lit,
                        end: end_lit,
                        inclusive,
                        span: start_span.merge(end_span),
                    });
                }
                Ok(Pattern::Literal(start_lit, start_span))
            }
        }
    }

    /// A pattern inside a payload, tuple, array or field. `|` joins whole arm patterns only,
    /// so one here gets a diagnostic that says where it belongs instead of a missing `)`.
    fn parse_nested_pattern(&mut self) -> ParseResult<Pattern> {
        let pattern = self.parse_pattern()?;
        self.skip_newlines();
        if let Some(token) = self.peek().filter(|t| t.kind == TokenKind::Pipe) {
            return Err(ParseError::UnexpectedToken {
                found: TokenKind::Pipe,
                expected: "no `|` inside a pattern: alternatives join whole arm patterns, so write `Some(1) | Some(2)`, not `Some(1 | 2)`".to_string(),
                span: token.span,
            });
        }
        Ok(pattern)
    }

    /// Parse `[p0, p1, ..rest]`; the current token is the `[`. As in a destructuring
    /// `val`, a rest closes the pattern.
    fn parse_array_match_pattern(&mut self) -> ParseResult<Pattern> {
        let open = self.consume(TokenKind::LeftBracket, "'[' to open array pattern")?;
        self.skip_newlines();
        let mut elements = Vec::new();
        let mut rest = None;
        while !self.check(&TokenKind::RightBracket) && !self.is_at_end() {
            if self.check(&TokenKind::DotDot) {
                rest = Some(self.parse_array_pattern_rest()?);
                self.skip_newlines();
                if self.check(&TokenKind::Comma) {
                    self.advance();
                    self.skip_newlines();
                }
                break;
            }
            elements.push(self.parse_nested_pattern()?);
            self.skip_newlines();
            if !self.check(&TokenKind::Comma) {
                break;
            }
            self.advance();
            self.skip_newlines();
        }
        if rest.is_some()
            && let Some(token) = self.peek().filter(|t| t.kind != TokenKind::RightBracket)
        {
            return Err(ParseError::UnexpectedToken {
                found: token.kind.clone(),
                expected: "no elements after a `..` rest pattern".to_string(),
                span: token.span,
            });
        }
        let close = self.consume(TokenKind::RightBracket, "']' to close array pattern")?;
        Ok(Pattern::Array {
            elements,
            rest,
            span: open.span.merge(close.span),
        })
    }

    /// Parse `(p0, p1, ...)` or `()`; the current token is the `(`. A tuple has zero or at
    /// least two elements, and patterns have no grouping parentheses, so
    /// `(p)` and `(p,)` are refused.
    fn parse_tuple_match_pattern(&mut self) -> ParseResult<Pattern> {
        let open = self.consume(TokenKind::LeftParen, "'(' to open tuple pattern")?;
        self.skip_newlines();
        let mut elements = Vec::new();
        let mut trailing_comma = false;
        while !self.check(&TokenKind::RightParen) && !self.is_at_end() {
            elements.push(self.parse_nested_pattern()?);
            self.skip_newlines();
            trailing_comma = self.check(&TokenKind::Comma);
            if !trailing_comma {
                break;
            }
            self.advance();
            self.skip_newlines();
        }
        let close = self.consume(TokenKind::RightParen, "')' to close tuple pattern")?;
        let span = open.span.merge(close.span);
        if elements.len() == 1 {
            let expected = if trailing_comma {
                "a tuple pattern of zero or at least two elements; a one-element tuple does not exist"
            } else {
                "a tuple pattern of zero or at least two elements; patterns have no parentheses"
            };
            return Err(ParseError::UnexpectedToken {
                found: TokenKind::RightParen,
                expected: expected.to_string(),
                span,
            });
        }
        Ok(Pattern::Tuple { elements, span })
    }

    /// Parse `..` or `..name`; the current token is the `..`.
    fn parse_array_pattern_rest(&mut self) -> ParseResult<ArrayPatternRest> {
        let dots = self.consume(TokenKind::DotDot, "'..' rest pattern")?;
        if !matches!(self.peek_kind(), Some(TokenKind::Identifier(_))) {
            return Ok(ArrayPatternRest {
                binding: None,
                span: dots.span,
            });
        }
        let name = self.consume_identifier("rest binding name")?;
        Ok(ArrayPatternRest {
            span: dots.span.merge(name.span),
            binding: Some(name).filter(|n| n.name != "_"),
        })
    }

    /// Parse the `::Variant payload?` tail of an enum pattern; `enum_name` and the
    /// following `::` are already positioned (the `::` not yet consumed). A longer path
    /// (`shapes::Shape::Circle`) folds every segment before the variant into the enum
    /// name, which module resolution splits again.
    fn parse_enum_pattern(&mut self, mut enum_name: Identifier) -> ParseResult<Pattern> {
        self.advance();
        let mut variant = self.consume_identifier("enum variant name after '::'")?;
        while self.check(&TokenKind::ColonColon) {
            self.advance();
            let next = self.consume_identifier("enum variant name after '::'")?;
            enum_name = Identifier {
                name: format!("{}::{}", enum_name.name, variant.name),
                span: enum_name.span.merge(variant.span),
            };
            variant = next;
        }
        let (payload, end_span) = self.parse_variant_payload_pattern(variant.span)?;

        Ok(Pattern::Enum {
            span: enum_name.span.merge(end_span),
            enum_name,
            variant,
            payload,
        })
    }

    /// Parse a variant pattern's `(...)` / `{...}` payload, or none at all.
    /// `variant_span` ends the pattern when the variant carries no payload.
    fn parse_variant_payload_pattern(
        &mut self,
        variant_span: Span,
    ) -> ParseResult<(EnumPatternPayload, Span)> {
        let payload = if self.check(&TokenKind::LeftParen) {
            self.advance();
            self.skip_newlines();
            let mut subs = Vec::new();
            if !self.check(&TokenKind::RightParen) {
                loop {
                    subs.push(self.parse_nested_pattern()?);
                    self.skip_newlines();
                    if !self.check(&TokenKind::Comma) {
                        break;
                    }
                    self.advance();
                    self.skip_newlines();
                }
            }
            let close = self.consume(TokenKind::RightParen, "')' to close variant pattern")?;
            (EnumPatternPayload::Tuple(subs), close.span)
        } else if self.check(&TokenKind::LeftBrace) {
            let (fields, close) = self.parse_field_patterns()?;
            (EnumPatternPayload::Struct(fields), close)
        } else {
            (EnumPatternPayload::Unit, variant_span)
        };
        Ok(payload)
    }

    /// Parse `{ field, field: pattern, .. }`; the current token is the `{`. Returns the
    /// fields and the closing brace's span. Unlisted fields are ignored with or without the
    /// `..`, which only says so.
    fn parse_field_patterns(&mut self) -> ParseResult<(Vec<FieldPattern>, Span)> {
        self.consume(TokenKind::LeftBrace, "'{' to open a struct pattern")?;
        self.skip_newlines();
        let mut fields = Vec::new();
        if !self.check(&TokenKind::RightBrace) {
            loop {
                if self.check(&TokenKind::DotDot) {
                    self.advance();
                    self.skip_newlines();
                    if self.check(&TokenKind::Comma) {
                        self.advance();
                        self.skip_newlines();
                    }
                    if let Some(token) = self.peek().filter(|t| t.kind != TokenKind::RightBrace) {
                        return Err(ParseError::UnexpectedToken {
                            found: token.kind.clone(),
                            expected: "'}' after `..`: the rest closes a struct pattern"
                                .to_string(),
                            span: token.span,
                        });
                    }
                    break;
                }
                fields.push(self.parse_field_pattern()?);
                self.skip_newlines();
                if !self.check(&TokenKind::Comma) {
                    break;
                }
                self.advance();
                self.skip_newlines();
            }
        }
        let close = self.consume(TokenKind::RightBrace, "'}' to close struct pattern")?;
        Ok((fields, close.span))
    }

    /// Parse one `field` (shorthand → binds `field`) or `field: sub_pattern` entry of
    /// a struct-variant pattern.
    fn parse_field_pattern(&mut self) -> ParseResult<FieldPattern> {
        let field = self.consume_identifier("field name in struct pattern")?;
        let (pattern, span) = if self.check(&TokenKind::Colon) {
            self.advance();
            self.skip_newlines();
            let pat = self.parse_nested_pattern()?;
            let span = field.span.merge(pat.span());
            (pat, span)
        } else {
            (Pattern::Binding(field.clone()), field.span)
        };
        Ok(FieldPattern {
            field,
            pattern,
            span,
        })
    }

    /// Parse a literal in pattern position, including a leading `-` on a numeric
    /// literal. Returns the literal and its source span.
    fn parse_pattern_literal(&mut self) -> ParseResult<(Literal, Span)> {
        let token = self.advance().ok_or_else(|| ParseError::UnexpectedEof {
            expected: "literal pattern".to_string(),
        })?;

        match token.kind {
            TokenKind::Minus => {
                let num = self.advance().ok_or_else(|| ParseError::UnexpectedEof {
                    expected: "number after '-'".to_string(),
                })?;
                let span = token.span.merge(num.span);
                match num.kind {
                    TokenKind::Integer(n) => Ok((Literal::Integer(-(n as i128), None), span)),
                    TokenKind::IntegerSuffix(tok) => Ok((
                        Literal::Integer(-(tok.value as i128), Some(tok.suffix)),
                        span,
                    )),
                    TokenKind::Float(f) => Ok((Literal::Float(-f, None), span)),
                    TokenKind::FloatSuffix(tok) => {
                        Ok((Literal::Float(-tok.value, Some(tok.suffix)), span))
                    }
                    other => Err(ParseError::UnexpectedToken {
                        found: other,
                        expected: "number after '-' in pattern".to_string(),
                        span: num.span,
                    }),
                }
            }
            TokenKind::Integer(n) => Ok((Literal::Integer(n as i128, None), token.span)),
            TokenKind::IntegerSuffix(tok) => Ok((
                Literal::Integer(tok.value as i128, Some(tok.suffix)),
                token.span,
            )),
            TokenKind::Float(f) => Ok((Literal::Float(f, None), token.span)),
            TokenKind::FloatSuffix(tok) => {
                Ok((Literal::Float(tok.value, Some(tok.suffix)), token.span))
            }
            TokenKind::Char(c) => Ok((Literal::Char(c), token.span)),
            TokenKind::String(StringValue::Plain(s)) => Ok((Literal::String(s), token.span)),
            // A hole evaluates at runtime, so an interpolated literal has no
            // constant value to match against.
            TokenKind::String(StringValue::Interp(_)) => {
                Err(ParseError::InterpolationInPattern { span: token.span })
            }
            TokenKind::True => Ok((Literal::Boolean(true), token.span)),
            TokenKind::False => Ok((Literal::Boolean(false), token.span)),
            other => Err(ParseError::UnexpectedToken {
                found: other,
                expected: "a literal or variant pattern".to_string(),
                span: token.span,
            }),
        }
    }
}
