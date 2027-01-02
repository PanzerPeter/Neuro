//! Prefix position: literals, names, paths, grouping, unary operators and every other
//! expression that can start one.

use ast_types::{Expr, UnaryOp};
use lexical_analysis::{StringValue, TokenKind};
use shared_types::{Identifier, Literal};

use crate::errors::{ParseError, ParseResult};
use crate::precedence::Precedence;

use super::Parser;
use super::interpolation::parse_interp_string;
use super::types::{SELF_TYPE_NAME, TENSOR_TYPE_NAME};

/// `expr`, or the plain name `self` when `expr` is the bare `self` of a borrowing method:
/// for a position that reads or writes the receiver's place rather than the borrow of it.
pub(super) fn receiver_place(expr: Expr) -> Expr {
    match expr {
        Expr::Reference { operand, span, .. } if span == operand.span() => *operand,
        Expr::Paren(inner, span) => Expr::Paren(Box::new(receiver_place(*inner)), span),
        expr => expr,
    }
}

/// Whether `expr` is the bare `self` of a borrowing method. Only the borrow the parser adds
/// there spans no more than its operand.
pub(super) fn is_receiver_borrow(expr: &Expr) -> bool {
    match expr {
        Expr::Paren(inner, _) => is_receiver_borrow(inner),
        Expr::Reference { operand, span, .. } => *span == operand.span(),
        _ => false,
    }
}

impl Parser {
    /// Parse a prefix expression (literals, identifiers, unary operators, parentheses)
    pub(super) fn parse_prefix(&mut self) -> ParseResult<Expr> {
        let token = self.advance().ok_or_else(|| ParseError::UnexpectedEof {
            expected: "expression".to_string(),
        })?;

        // `Self { .. }` and `Self::member` take every form a type name does, so `Self`
        // enters the identifier arm under its own name for the `impl` desugar to replace.
        let kind = match token.kind {
            TokenKind::SelfUpper => TokenKind::Identifier(SELF_TYPE_NAME.to_string()),
            kind => kind,
        };
        match kind {
            TokenKind::Integer(n) => {
                Ok(Expr::Literal(Literal::Integer(n as i128, None), token.span))
            }
            TokenKind::IntegerSuffix(tok) => Ok(Expr::Literal(
                Literal::Integer(tok.value as i128, Some(tok.suffix)),
                token.span,
            )),
            TokenKind::Float(f) => Ok(Expr::Literal(Literal::Float(f, None), token.span)),
            TokenKind::FloatSuffix(tok) => Ok(Expr::Literal(
                Literal::Float(tok.value, Some(tok.suffix)),
                token.span,
            )),
            TokenKind::String(StringValue::Plain(s)) => {
                Ok(Expr::Literal(Literal::String(s), token.span))
            }
            TokenKind::String(StringValue::Interp(chunks)) => {
                parse_interp_string(&chunks, token.span, self.self_borrow)
            }
            TokenKind::Char(c) => Ok(Expr::Literal(Literal::Char(c), token.span)),
            // Only a `loop` yields a value, so it is the one loop a label may open in
            // expression position (`val x = 'outer: loop { ... }`).
            TokenKind::Lifetime(name) => self.parse_labeled_loop_expr(
                Identifier {
                    name,
                    span: token.span,
                },
                token.span,
            ),
            TokenKind::True => Ok(Expr::Literal(Literal::Boolean(true), token.span)),
            TokenKind::False => Ok(Expr::Literal(Literal::Boolean(false), token.span)),

            // Identifiers: path expressions (`Type::member`), struct literals, or plain idents
            TokenKind::Identifier(name) => {
                let ident = Identifier {
                    name,
                    span: token.span,
                };
                // `Tensor::<f32, [3, 3]>::zeros()`: the tensor constructor spelling.
                // A turbofish is otherwise the callee's own generic arguments and must
                // be followed by `(`; here it applies to the *type* that qualifies the
                // constructor, so it is followed by another `::`. `Tensor` is the only
                // name that takes this form, and the shape inside the turbofish is what
                // claims it, so a module shadowing `Tensor` is unaffected. Any other name
                // followed by `::<...>::` is an alias of `Tensor`, since no other type takes a
                // turbofish of its own.
                if self.check(&TokenKind::ColonColon)
                    && self.colon_colon_opens_turbofish()
                    && (ident.name == TENSOR_TYPE_NAME || self.turbofish_qualifies_type())
                {
                    return self.parse_tensor_qualified_call(ident);
                }
                // `::<` is a turbofish (`f::<T>(x)`), not a path member: leave it
                // for `parse_infix` to attach to the following call. Only `::member`
                // is a path here.
                if self.check(&TokenKind::ColonColon) && !self.colon_colon_opens_turbofish() {
                    // A path may carry more than two segments once modules exist
                    // (`utils::io::read`). Everything ahead of the final segment folds into
                    // one qualifier identifier; module resolution splits it again and erases
                    // the module prefix before semantic analysis sees the name.
                    let mut qualifier = ident;
                    let mut member;
                    loop {
                        self.advance();
                        let member_token = self.consume(
                            TokenKind::Identifier(String::new()),
                            "member name after '::'",
                        )?;
                        member = if let TokenKind::Identifier(n) = member_token.kind {
                            Identifier {
                                name: n,
                                span: member_token.span,
                            }
                        } else {
                            return Err(ParseError::UnexpectedToken {
                                found: member_token.kind,
                                expected: "member name".to_string(),
                                span: member_token.span,
                            });
                        };
                        // `std::prelude::Tensor::<f32, [2]>::zeros()`: a path to the standard
                        // `Tensor`, or to an alias of it, takes the constructor spelling the
                        // bare name does.
                        if self.check(&TokenKind::ColonColon)
                            && self.colon_colon_opens_turbofish()
                            && (member.name == TENSOR_TYPE_NAME || self.turbofish_qualifies_type())
                        {
                            return self.parse_tensor_qualified_call(Identifier {
                                name: format!("{}::{}", qualifier.name, member.name),
                                span: qualifier.span.merge(member.span),
                            });
                        }
                        if !self.check(&TokenKind::ColonColon) || self.colon_colon_opens_turbofish()
                        {
                            break;
                        }
                        qualifier = Identifier {
                            name: format!("{}::{}", qualifier.name, member.name),
                            span: qualifier.span.merge(member.span),
                        };
                    }
                    let ident = qualifier;
                    // `EnumName::Variant { ... }` is a struct-variant construction
                    // The trailing brace is the only enum-construction shape
                    // distinguishable at parse time. Suppressed inside a `no_struct_lit`
                    // context (an `if`/`while` condition), exactly like a struct literal.
                    if !self.no_struct_lit && self.check(&TokenKind::LeftBrace) {
                        return self.parse_enum_struct_literal(ident, member);
                    }
                    let span = ident.span.merge(member.span);
                    Ok(Expr::Path {
                        type_name: ident,
                        member,
                        span,
                    })
                } else if !self.no_struct_lit && self.check(&TokenKind::LeftBrace) {
                    self.parse_struct_literal(ident)
                } else {
                    Ok(Expr::Identifier(ident))
                }
            }

            // `self` inside a method body. `&self` is `self: &Self`, so there the bare name
            // is a borrow; a position that names the place takes it back off.
            TokenKind::SelfLower => {
                let receiver = Expr::Identifier(Identifier {
                    name: "self".to_string(),
                    span: token.span,
                });
                Ok(match self.self_borrow {
                    Some(mutable) => Expr::Reference {
                        operand: Box::new(receiver),
                        mutable,
                        span: token.span,
                    },
                    None => receiver,
                })
            }

            TokenKind::Minus => {
                let operand = self.parse_expr(Precedence::Unary)?;
                let span = token.span.merge(operand.span());
                Ok(Expr::Unary {
                    op: UnaryOp::Negate,
                    operand: Box::new(operand),
                    span,
                })
            }
            TokenKind::Bang => {
                let operand = self.parse_expr(Precedence::Unary)?;
                let span = token.span.merge(operand.span());
                Ok(Expr::Unary {
                    op: UnaryOp::Not,
                    operand: Box::new(operand),
                    span,
                })
            }
            TokenKind::Tilde => {
                let operand = self.parse_expr(Precedence::Unary)?;
                let span = token.span.merge(operand.span());
                Ok(Expr::Unary {
                    op: UnaryOp::BitNot,
                    operand: Box::new(operand),
                    span,
                })
            }

            // Borrow `&place` / `&mut place`. In prefix position `&` is
            // a borrow; as an infix operator it is bitwise-AND, handled in
            // `parse_infix`. A `mut` keyword after `&` marks a mutable borrow.
            TokenKind::Amp => {
                let mutable = self.check(&TokenKind::Mut);
                if mutable {
                    self.advance();
                }
                let operand = receiver_place(self.parse_expr(Precedence::Unary)?);
                let span = token.span.merge(operand.span());
                Ok(Expr::Reference {
                    operand: Box::new(operand),
                    mutable,
                    span,
                })
            }

            // `&&place` lexes as one logical-and token, which cannot begin an
            // expression, so in prefix position it is two borrows: `& &place`. A `mut`
            // after it belongs to the inner one, `&&mut x` being `&(&mut x)`.
            TokenKind::AmpAmp => {
                let (outer, second) = super::types::split_amp_amp(token.span);
                let mutable = self.check(&TokenKind::Mut);
                if mutable {
                    self.advance();
                }
                let operand = receiver_place(self.parse_expr(Precedence::Unary)?);
                let inner = Expr::Reference {
                    span: second.merge(operand.span()),
                    operand: Box::new(operand),
                    mutable,
                };
                Ok(Expr::Reference {
                    span: outer.merge(inner.span()),
                    operand: Box::new(inner),
                    mutable: false,
                })
            }

            // Dereference `*operand`. In prefix position `*` reads through a
            // reference; as an infix operator it is multiplication, handled in
            // `parse_infix`.
            TokenKind::Star => {
                let operand = self.parse_expr(Precedence::Unary)?;
                let span = token.span.merge(operand.span());
                Ok(Expr::Deref {
                    operand: Box::new(operand),
                    span,
                })
            }

            // `( ... )` is unit, grouping or a tuple literal. A comma after the first
            // expression makes it a tuple; otherwise it is plain grouping.
            TokenKind::LeftParen => self.inside_delimiters(|p| {
                p.skip_newlines();
                // `()` is the unit value, the tuple of no elements.
                if p.check(&TokenKind::RightParen) {
                    let close = p.consume(TokenKind::RightParen, "')'")?;
                    return Ok(Expr::TupleLiteral {
                        elements: Vec::new(),
                        span: token.span.merge(close.span),
                    });
                }
                let first = p.parse_expr(Precedence::Lowest)?;
                p.skip_newlines();
                if p.check(&TokenKind::Comma) {
                    let mut elements = vec![first];
                    while p.check(&TokenKind::Comma) {
                        p.advance();
                        p.skip_newlines();
                        // A trailing comma before `)` closes the tuple.
                        if p.check(&TokenKind::RightParen) {
                            break;
                        }
                        elements.push(p.parse_expr(Precedence::Lowest)?);
                        p.skip_newlines();
                    }
                    let close = p.consume(TokenKind::RightParen, "')' to close tuple literal")?;
                    let span = token.span.merge(close.span);
                    if elements.len() < 2 {
                        return Err(ParseError::OneElementTuple { span });
                    }
                    Ok(Expr::TupleLiteral { elements, span })
                } else {
                    let close = p.consume(TokenKind::RightParen, "')'")?;
                    let span = token.span.merge(close.span);
                    Ok(Expr::Paren(Box::new(first), span))
                }
            }),

            // Array literal `[e0, e1, ...]`. Elements parse at the lowest
            // precedence so each may be a full expression. A trailing comma closes a
            // literal whose `]` sits on a later line.
            TokenKind::LeftBracket => self.inside_delimiters(|p| {
                p.skip_newlines();
                let mut elements = Vec::new();
                if !p.check(&TokenKind::RightBracket) {
                    loop {
                        elements.push(p.parse_expr(Precedence::Lowest)?);
                        p.skip_newlines();
                        if !p.check(&TokenKind::Comma) {
                            break;
                        }
                        p.advance();
                        if p.trailing_comma_before(&TokenKind::RightBracket) {
                            break;
                        }
                    }
                }
                let close = p.consume(TokenKind::RightBracket, "']' to close array literal")?;
                let span = token.span.merge(close.span);
                Ok(Expr::ArrayLiteral { elements, span })
            }),

            TokenKind::If => self
                .parse_if_chain(token.span, false)
                .map(super::conditionals::IfChain::into_expr),

            TokenKind::LeftBrace => self.parse_block_expr(token.span),

            TokenKind::Loop => self.parse_loop_expr(token.span),

            TokenKind::Unsafe => self.parse_unsafe_expr(token.span),

            TokenKind::Pool => self.parse_pool_expr(token.span),

            TokenKind::Match => self.parse_match_expr(token.span),

            // Closure literals: `|params| body`, `|| body`, or `move |params| body`.
            // The `|` / `||` token has already been consumed as `token`; a leading
            // `move` is consumed here and the following pipe fetched.
            TokenKind::Move => {
                let pipe = self.advance().ok_or_else(|| ParseError::UnexpectedEof {
                    expected: "'|' or '||' after `move`".to_string(),
                })?;
                match pipe.kind {
                    TokenKind::Pipe => self.parse_closure(true, token.span, false),
                    TokenKind::PipePipe => self.parse_closure(true, token.span, true),
                    other => Err(ParseError::UnexpectedToken {
                        found: other,
                        expected: "'|' or '||' after `move`".to_string(),
                        span: pipe.span,
                    }),
                }
            }
            TokenKind::Pipe => self.parse_closure(false, token.span, false),
            TokenKind::PipePipe => self.parse_closure(false, token.span, true),

            found => Err(ParseError::UnexpectedToken {
                found,
                expected: "expression".to_string(),
                span: token.span,
            }),
        }
    }
}
