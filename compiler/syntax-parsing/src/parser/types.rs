use lexical_analysis::TokenKind;
use shared_types::{Identifier, Literal, Span};

use crate::errors::{ParseError, ParseResult};
use ast_types::{ArraySize, Expr, FunctionMode, GenericArg, TensorDim, TensorExtent, Type};

use super::Parser;

/// A bound's parsed `<Assoc = T, ...>` list and the span of its closing `>`, both empty
/// for the bare `Trait` form.
pub(super) type AssocBindings = (Vec<(Identifier, Type)>, Option<Span>);

/// A parsed `[d0, d1, ...]` shape argument: its extents and the span of the brackets.
/// Only `Tensor<T, [...]>` accepts one, so `parse_generic_type_args` hands it back
/// separately rather than widening [`GenericArg`] for a single type.
pub(super) type ShapeArg = (Vec<TensorDim>, Span);

/// A parsed `<...>` type-argument list: the type and const arguments, the lifetime
/// arguments ahead of them, the tensor shape when one was claimed, and the span of the `>`.
pub(super) struct TypeArgs {
    pub(super) args: Vec<GenericArg>,
    pub(super) lifetimes: Vec<Identifier>,
    pub(super) shape: Option<ShapeArg>,
    pub(super) close: Span,
}

/// The one type name that accepts a `[...]` shape argument. It is a prelude name
/// rather than a keyword, so the parser only claims it once a shape appears: a module
/// that shadows `Tensor` with its own generic type keeps parsing as before.
pub(super) const TENSOR_TYPE_NAME: &str = "Tensor";

/// The type name `Self` is spelled with in the AST. It stays a plain name until the
/// `impl` desugar or the type checker says which type it stands for.
pub(super) const SELF_TYPE_NAME: &str = "Self";

/// The contextual word that makes a function type `FnOnce`: `once (T) -> U`.
const ONCE_MODE: &str = "once";

/// The name `'_`, the anonymous lifetime, lexes to: the one lifetime no item declares.
const ANONYMOUS_LIFETIME: &str = "_";

impl Parser {
    /// The call mode a `mut` or `once` written ahead of a parenthesized type list asks
    /// for. `once` is not a keyword: it means a mode only directly before `(`, where no
    /// type named `once` could stand, so it stays free as an ordinary name everywhere.
    fn function_mode_prefix(&self) -> Option<FunctionMode> {
        let mode = match self.peek_kind()? {
            TokenKind::Mut => FunctionMode::Mut,
            TokenKind::Identifier(name) if name == ONCE_MODE => FunctionMode::Once,
            _ => return None,
        };
        let next = self.tokens.get(self.current + 1).map(|t| &t.kind);
        matches!(next, Some(TokenKind::LeftParen)).then_some(mode)
    }

    /// `mut (T) -> U` / `once (T) -> U`: the mode word, then a function type. A tuple
    /// type after it is an error, since only a callable has a call mode.
    fn parse_moded_function_type(&mut self, mode: FunctionMode) -> ParseResult<Type> {
        let prefix = self.advance().ok_or_else(|| ParseError::UnexpectedEof {
            expected: "a function type mode".to_string(),
        })?;
        match self.parse_type_here()? {
            Type::Function {
                params, ret, span, ..
            } => Ok(Type::Function {
                params,
                ret,
                mode,
                span: prefix.span.merge(span),
            }),
            other => Err(ParseError::UnexpectedToken {
                found: prefix.kind,
                expected: "a function type `(T, ...) -> R` after the call mode".to_string(),
                span: prefix.span.merge(other.span()),
            }),
        }
    }

    /// Parse a type annotation
    pub(crate) fn parse_type(&mut self) -> ParseResult<Type> {
        self.nested(Self::parse_type_here)
    }

    fn parse_type_here(&mut self) -> ParseResult<Type> {
        // Bracketed sequence type: `[T; N]` is a fixed-size array, `[T]` an unsized
        // slice. They share a prefix, so the `;` (or its absence before `]`) selects.
        if self.check(&TokenKind::LeftBracket) {
            let open = self.advance().ok_or_else(|| ParseError::UnexpectedEof {
                expected: "'['".to_string(),
            })?;
            let element = self.parse_type()?;
            if self.check(&TokenKind::RightBracket) {
                let close = self.advance().ok_or_else(|| ParseError::UnexpectedEof {
                    expected: "']'".to_string(),
                })?;
                return Ok(Type::Slice {
                    element: Box::new(element),
                    span: open.span.merge(close.span),
                });
            }
            self.consume(TokenKind::Semicolon, "';' in array type `[T; N]`")?;
            let size_token = self.advance().ok_or_else(|| ParseError::UnexpectedEof {
                expected: "array length".to_string(),
            })?;
            let size = match size_token.kind {
                TokenKind::Integer(n) => ArraySize::Literal(n),
                TokenKind::Identifier(name) => ArraySize::Const(Identifier {
                    name,
                    span: size_token.span,
                }),
                other => {
                    return Err(ParseError::UnexpectedToken {
                        found: other,
                        expected: "non-negative integer array length or const parameter name"
                            .to_string(),
                        span: size_token.span,
                    });
                }
            };
            let close = self.consume(TokenKind::RightBracket, "']' to close array type")?;
            let span = open.span.merge(close.span);
            return Ok(Type::Array {
                element: Box::new(element),
                size,
                span,
            });
        }
        if let Some(mode) = self.function_mode_prefix() {
            return self.parse_moded_function_type(mode);
        }
        // A parenthesized type list opens either a tuple type `(T1, T2, ...)` or a
        // closure/function type `(T1, ...) -> R`: disambiguated by a trailing `->`.
        // A tuple has no element or two or more; a function type accepts zero or more.
        if self.check(&TokenKind::LeftParen) {
            let open = self.advance().ok_or_else(|| ParseError::UnexpectedEof {
                expected: "'('".to_string(),
            })?;
            let mut elements = Vec::new();
            self.skip_newlines();
            if !self.check(&TokenKind::RightParen) {
                loop {
                    self.skip_newlines();
                    elements.push(self.parse_type()?);
                    self.skip_newlines();
                    if !self.check(&TokenKind::Comma) {
                        break;
                    }
                    self.advance();
                    if let ([_], Some(close)) = (elements.as_slice(), self.peek())
                        && close.kind == TokenKind::RightParen
                    {
                        return Err(ParseError::OneElementTuple {
                            span: open.span.merge(close.span),
                        });
                    }
                }
            }
            let close = self.consume(TokenKind::RightParen, "')' to close type list")?;
            if self.check(&TokenKind::Arrow) {
                self.advance();
                let ret = self.parse_type()?;
                let span = open.span.merge(ret.span());
                let ret = if ret.is_unit() {
                    Type::Named(Identifier {
                        name: "void".to_string(),
                        span: ret.span(),
                    })
                } else {
                    ret
                };
                return Ok(Type::Function {
                    params: elements,
                    ret: Box::new(ret),
                    mode: FunctionMode::Shared,
                    span,
                });
            }
            // `()` is the unit type, the tuple of no elements.
            if elements.len() == 1 {
                return Err(ParseError::UnexpectedToken {
                    found: TokenKind::RightParen,
                    expected: "a tuple type `(T1, T2, ...)` or a function type `(T1, ...) -> R`"
                        .to_string(),
                    span: close.span,
                });
            }
            let span = open.span.merge(close.span);
            return Ok(Type::Tuple { elements, span });
        }
        // Borrow type `&T` / `&mut T`, with an optional explicit lifetime
        // `&'a T` / `&'a mut T`. The referent is parsed recursively, so the `&`
        // distributes over whatever type follows. Order after `&`: an optional lifetime,
        // then an optional `mut` keyword marking a mutable borrow.
        if self.check(&TokenKind::Amp) {
            let amp = self.advance().ok_or_else(|| ParseError::UnexpectedEof {
                expected: "'&'".to_string(),
            })?;
            return self.parse_reference_type_tail(amp.span);
        }
        // `&&T` lexes as one logical-and token. In a type it can only be two borrows,
        // `& &T`, so the token is split: the second `&` takes the lifetime and `mut`.
        if self.check(&TokenKind::AmpAmp) {
            let amps = self.advance().ok_or_else(|| ParseError::UnexpectedEof {
                expected: "'&&'".to_string(),
            })?;
            let (outer, second) = split_amp_amp(amps.span);
            let inner = self.parse_reference_type_tail(second)?;
            let span = outer.merge(inner.span());
            return Ok(Type::Reference {
                inner: Box::new(inner),
                mutable: false,
                lifetime: None,
                span,
            });
        }

        // Static-dispatch bound `impl Trait`: the `impl` keyword followed by a
        // trait name. In argument position `parse_function` later rewrites it into a
        // trait-bounded generic parameter; in return position it survives to semantic.
        if self.check(&TokenKind::Impl) {
            let kw = self.advance().ok_or_else(|| ParseError::UnexpectedEof {
                expected: "'impl'".to_string(),
            })?;
            let trait_name = self.parse_trait_ref_name("trait name after `impl`")?;
            let (assoc_bindings, close_span) = self.parse_assoc_bindings()?;
            let span = kw.span.merge(close_span.unwrap_or(trait_name.span));
            return Ok(Type::ImplTrait {
                trait_name,
                assoc_bindings,
                span,
            });
        }
        // Dynamic-dispatch trait object `dyn Trait`: the `dyn` keyword followed
        // by a trait name. Valid only behind a reference; semantic rejects a bare `dyn`.
        if self.check(&TokenKind::Dyn) {
            let kw = self.advance().ok_or_else(|| ParseError::UnexpectedEof {
                expected: "'dyn'".to_string(),
            })?;
            let trait_name = self.parse_trait_ref_name("trait name after `dyn`")?;
            let (assoc_bindings, close_span) = self.parse_assoc_bindings()?;
            let span = kw.span.merge(close_span.unwrap_or(trait_name.span));
            return Ok(Type::DynTrait {
                trait_name,
                assoc_bindings,
                span,
            });
        }

        // `Self`, or the associated-type path `Self::Item`. The qualifier rides in the
        // name exactly as a module qualifier does, so no pass between here and the type
        // checker (which is the first place an implementing type is known) needs a node
        // of its own for it.
        if self.check(&TokenKind::SelfUpper) {
            let kw = self.advance().ok_or_else(|| ParseError::UnexpectedEof {
                expected: "'Self'".to_string(),
            })?;
            if !self.check(&TokenKind::ColonColon) {
                return Ok(Type::Named(Identifier {
                    name: SELF_TYPE_NAME.to_string(),
                    span: kw.span,
                }));
            }
            self.advance();
            let assoc = self.consume_identifier("associated type name after `Self::`")?;
            return Ok(Type::Named(Identifier {
                name: format!("Self::{}", assoc.name),
                span: kw.span.merge(assoc.span),
            }));
        }

        let token = self.advance().ok_or_else(|| ParseError::UnexpectedEof {
            expected: "type".to_string(),
        })?;

        match token.kind {
            TokenKind::Identifier(name) => {
                let mut span = token.span;
                let mut name = name;
                // A module-qualified type (`geometry::Point`). The qualifier rides in the
                // name until module resolution verifies and strips it; no downstream pass
                // ever sees a `::` in a type name.
                while self.check(&TokenKind::ColonColon) {
                    self.advance();
                    let segment =
                        self.consume(TokenKind::Identifier(String::new()), "type name after '::'")?;
                    if let TokenKind::Identifier(next) = segment.kind {
                        name = format!("{}::{}", name, next);
                        span = span.merge(segment.span);
                    }
                }
                let ident = Identifier { name, span };
                // Generic type application `Name<T1, T2, ...>`. Arguments may be types or
                // const (integer) values, as in `Ring<i32, 4>`.
                if self.check(&TokenKind::Less) {
                    let qualified_tensor = ident
                        .name
                        .strip_suffix(TENSOR_TYPE_NAME)
                        .is_some_and(|path| path.ends_with("::"));
                    let symbolic_extents = ident.name == TENSOR_TYPE_NAME || qualified_tensor;
                    let TypeArgs {
                        mut args,
                        lifetimes,
                        shape,
                        close: close_span,
                    } = self.parse_generic_type_args(symbolic_extents)?;
                    let span = span.merge(close_span);
                    // `std::prelude::Tensor<f32, [2, 3]>` keeps its path, so resolution can
                    // check it reaches the prelude's `Tensor` before it becomes a tensor
                    // type. A module's own `Tensor` taking a shape parameter parses the same.
                    if qualified_tensor {
                        let (shape_args, shape) = Self::bare_shape_param(true, args, shape);
                        args = shape_args;
                        if let Some((dims, shape_span)) = shape {
                            args.push(GenericArg::Shape {
                                dims,
                                span: shape_span,
                            });
                        }
                        return Ok(Type::Generic {
                            name: ident,
                            args,
                            lifetimes,
                            span,
                        });
                    }
                    let (args, shape) = Self::bare_shape_param(symbolic_extents, args, shape);
                    if let Some((dims, _)) = shape {
                        // `Tensor` declares no lifetime, so it takes no lifetime argument.
                        if !lifetimes.is_empty() {
                            return Err(ParseError::TensorTypeArity { span });
                        }
                        return Self::build_tensor_type(args, dims, span);
                    }
                    // `Ref<'a>` applies lifetimes only: still a `Generic`, so the checker can
                    // count them, though it resolves as the plain named type.
                    return Ok(Type::Generic {
                        name: ident,
                        args,
                        lifetimes,
                        span,
                    });
                }
                Ok(Type::Named(ident))
            }
            _ => Err(ParseError::UnexpectedToken {
                found: token.kind,
                expected: "type name".to_string(),
                span: token.span,
            }),
        }
    }

    /// Parse the trait name, module-qualified or not, following an `impl` / `dyn` keyword.
    fn parse_trait_ref_name(&mut self, context: &str) -> ParseResult<Identifier> {
        self.consume_path_name(context)
            .map_err(|_| ParseError::UnexpectedEof {
                expected: context.to_string(),
            })
    }

    /// Parse the optional `<Assoc = T, ...>` constraint list that follows a trait name
    /// in a bound, returning the bindings and the span of the closing `>`.
    ///
    /// Both are empty / `None` when no `<` follows, which is the bare `Trait` form. A
    /// trait's own generic parameters are not bound positionally here: every entry must
    /// name an associated type, so a positional argument is a parse error rather than a
    /// silently accepted one.
    pub(super) fn parse_assoc_bindings(&mut self) -> ParseResult<AssocBindings> {
        if !self.check(&TokenKind::Less) {
            return Ok((Vec::new(), None));
        }
        self.consume(TokenKind::Less, "'<'")?;
        self.skip_newlines();
        let mut bindings = Vec::new();
        loop {
            let name_token = self.consume(
                TokenKind::Identifier(String::new()),
                "associated type name in a `Trait<Assoc = T>` bound",
            )?;
            let TokenKind::Identifier(name) = name_token.kind else {
                return Err(ParseError::UnexpectedToken {
                    found: name_token.kind,
                    expected: "associated type name in a `Trait<Assoc = T>` bound".to_string(),
                    span: name_token.span,
                });
            };
            self.consume(TokenKind::Equal, "'=' after an associated type name")?;
            self.skip_newlines();
            let ty = self.parse_type()?;
            bindings.push((
                Identifier {
                    name,
                    span: name_token.span,
                },
                ty,
            ));
            self.skip_newlines();
            if !self.check(&TokenKind::Comma) {
                break;
            }
            self.advance();
            self.skip_newlines();
        }
        let close = self.consume(TokenKind::Greater, "'>'")?;
        Ok((bindings, Some(close.span)))
    }

    /// Parse a `<T1, N, ...>` generic-argument list in a type application. Each
    /// argument is a type or a non-negative integer const value (`Ring<i32, 4>`).
    /// Returns the arguments and the span of the closing `>`, so the caller can
    /// span the whole application: ending at the last argument leaves the `>` out
    /// of every diagnostic that points at the type.
    ///
    /// `symbolic_extents` says whether an identifier-led `[...]` argument is a shape. Only
    /// `Tensor` accepts one: everywhere else `[T]` is the slice type it has always been,
    /// so the flag is what keeps `Vec<[T]>` parsing as it did. It is about the EXTENT
    /// being a name, not about dimension names, which any shape may carry.
    pub(super) fn parse_generic_type_args(
        &mut self,
        symbolic_extents: bool,
    ) -> ParseResult<TypeArgs> {
        self.consume(TokenKind::Less, "'<'")?;
        self.skip_newlines();
        let mut args = Vec::new();
        let mut lifetimes = Vec::new();
        let mut shape: Option<ShapeArg> = None;
        loop {
            let seen_type = !args.is_empty() || shape.is_some();
            if let Some(lifetime) = self.lifetime_arg(seen_type)? {
                // Kept for the checker to count against the declaration, then erased.
                lifetimes.push(lifetime);
            } else if !symbolic_extents && self.shape_argument_ahead(false) {
                let (dims, span) = self.parse_shape_argument()?;
                args.push(GenericArg::Shape { dims, span });
            } else if self.shape_argument_ahead(symbolic_extents) {
                let parsed = self.parse_shape_argument()?;
                let parsed_span = parsed.1;
                // A second shape argument cannot be a tensor's, and `build_tensor_type`
                // only ever sees the first, so reject it here where the span is still to
                // hand rather than letting it vanish.
                if shape.replace(parsed).is_some() {
                    return Err(ParseError::TensorTypeArity { span: parsed_span });
                }
            } else if let Some(TokenKind::Integer(n)) = self.peek_kind() {
                let value = *n;
                let span =
                    self.advance()
                        .map(|t| t.span)
                        .ok_or_else(|| ParseError::UnexpectedEof {
                            expected: "const argument".to_string(),
                        })?;
                // An integer token carries a magnitude, so a negative const argument
                // is a `-` token followed by one and is rejected as an unexpected token
                // before reaching here.
                args.push(GenericArg::Const {
                    value: value as i128,
                    span,
                });
            } else {
                args.push(GenericArg::Type(self.parse_type()?));
            }
            self.skip_newlines();
            if !self.check(&TokenKind::Comma) {
                break;
            }
            self.advance();
            self.skip_newlines();
        }
        let close = self.consume(TokenKind::Greater, "'>' to close type arguments")?;
        Ok(TypeArgs {
            args,
            lifetimes,
            shape,
            close: close.span,
        })
    }

    /// Consume a lifetime argument at the cursor, if one is there, refusing a name no
    /// enclosing item declares. `'_` is the anonymous lifetime and always allowed. A lifetime
    /// goes ahead of the type arguments, so one after `seen_type` is refused.
    pub(super) fn lifetime_arg(&mut self, seen_type: bool) -> ParseResult<Option<Identifier>> {
        let Some(TokenKind::Lifetime(name)) = self.peek_kind().cloned() else {
            return Ok(None);
        };
        let span = self
            .advance()
            .map(|t| t.span)
            .ok_or_else(|| ParseError::UnexpectedEof {
                expected: "lifetime".to_string(),
            })?;
        if seen_type {
            return Err(ParseError::LifetimeAfterTypeArgument { span });
        }
        if name != ANONYMOUS_LIFETIME {
            if !self.lifetime_scope.contains(&name) {
                return Err(ParseError::UndeclaredLifetime { name, span });
            }
            self.named_lifetimes += 1;
        }
        Ok(Some(Identifier { name, span }))
    }

    /// Whether the argument at the cursor is a `[d0, d1, ...]` shape rather than an
    /// array or slice type. An integer, a `?`, or an immediate `]` can never open a
    /// type, so the token after `[` decides without backtracking.
    ///
    /// A `..` splice opens no type either, and neither does a name followed by `,`, `:` or an
    /// arithmetic operator or `.`.
    /// A lone identifier-led shape (`[N]`) is ambiguous with the slice type `[T]`, so it
    /// is claimed only under `Tensor`, where a slice cannot appear: `symbolic_extents` carries
    /// that from the caller, which already knows the name.
    pub(super) fn shape_argument_ahead(&self, symbolic_extents: bool) -> bool {
        if !self.check(&TokenKind::LeftBracket) {
            return false;
        }
        let skip_newlines = |mut i: usize| {
            while matches!(
                self.tokens.get(i).map(|t| &t.kind),
                Some(TokenKind::Newline)
            ) {
                i += 1;
            }
            i
        };
        let i = skip_newlines(self.current + 1);
        match self.tokens.get(i).map(|t| &t.kind) {
            Some(
                TokenKind::Integer(_)
                | TokenKind::RightBracket
                | TokenKind::Question
                | TokenKind::DotDot,
            ) => true,
            // An operator after the name (`[N + 1]`, `[S.count()]`) cannot continue a type either,
            // so an extent expression is a shape under an alias of `Tensor` too.
            Some(TokenKind::Identifier(_)) => {
                symbolic_extents
                    || matches!(
                        self.tokens.get(skip_newlines(i + 1)).map(|t| &t.kind),
                        Some(
                            TokenKind::Comma
                                | TokenKind::Colon
                                | TokenKind::Plus
                                | TokenKind::Minus
                                | TokenKind::Star
                                | TokenKind::Slash
                                | TokenKind::Percent
                                | TokenKind::Dot
                        )
                    )
            }
            _ => false,
        }
    }

    /// `Tensor<T, S>`: a bare name where a tensor's shape goes is a shape parameter
    /// standing for the whole shape, so it is the one-entry shape `[..S]`.
    pub(super) fn bare_shape_param(
        tensor: bool,
        mut args: Vec<GenericArg>,
        shape: Option<ShapeArg>,
    ) -> (Vec<GenericArg>, Option<ShapeArg>) {
        if !tensor || shape.is_some() {
            return (args, shape);
        }
        let [_, GenericArg::Type(Type::Named(name))] = args.as_slice() else {
            return (args, shape);
        };
        let (name, span) = (name.clone(), name.span);
        args.pop();
        let dims = vec![TensorDim {
            name: None,
            extent: TensorExtent::Splice(name),
        }];
        (args, Some((dims, span)))
    }

    /// Parse the `batch:` that may open an axis, or `None` when the axis is unnamed.
    ///
    /// The colon is what distinguishes a name from a shape parameter used as the extent,
    /// so the decision needs the token after the identifier and cannot be made from the
    /// identifier alone.
    fn parse_dimension_name(&mut self) -> ParseResult<Option<Identifier>> {
        let Some(TokenKind::Identifier(name)) = self.peek_kind() else {
            return Ok(None);
        };
        if !matches!(
            self.tokens.get(self.current + 1).map(|t| &t.kind),
            Some(TokenKind::Colon)
        ) {
            return Ok(None);
        }
        let name = name.clone();
        let span = self
            .advance()
            .map(|t| t.span)
            .ok_or_else(|| ParseError::UnexpectedEof {
                expected: "a tensor dimension name".to_string(),
            })?;
        self.advance();
        self.skip_newlines();
        Ok(Some(Identifier { name, span }))
    }

    /// Parse one shape entry: a non-negative integer literal, an extent parameter's name,
    /// a constant expression over those (`D / H`), a `..S` splice, or `?` for an axis
    /// whose extent is not known until run time.
    fn parse_tensor_extent(&mut self) -> ParseResult<TensorExtent> {
        if matches!(
            self.peek_kind(),
            Some(TokenKind::Integer(_) | TokenKind::Identifier(_) | TokenKind::LeftParen)
        ) {
            return match self.parse_extent_sum()? {
                Expr::Literal(Literal::Integer(value, _), span) => usize::try_from(value)
                    .map(TensorExtent::Literal)
                    .map_err(|_| ParseError::UnexpectedToken {
                        found: TokenKind::Integer(value as u64),
                        expected: "a non-negative integer tensor dimension".to_string(),
                        span,
                    }),
                Expr::Identifier(ident) => Ok(TensorExtent::Param(ident)),
                expr => Ok(TensorExtent::Expr(Box::new(expr))),
            };
        }
        let token = self.advance().ok_or_else(|| ParseError::UnexpectedEof {
            expected: "a tensor dimension".to_string(),
        })?;
        match token.kind {
            TokenKind::Question => match self.peek_kind() {
                Some(TokenKind::Identifier(text)) => {
                    let name = text.clone();
                    let span = self
                        .advance()
                        .map(|t| token.span.merge(t.span))
                        .unwrap_or(token.span);
                    Ok(TensorExtent::NamedDynamic(Identifier { name, span }))
                }
                _ => Ok(TensorExtent::Dynamic(token.span)),
            },
            TokenKind::DotDot => {
                let name = self.consume(
                    TokenKind::Identifier(String::new()),
                    "a shape parameter's name after `..`",
                )?;
                let TokenKind::Identifier(text) = name.kind else {
                    return Err(ParseError::UnexpectedToken {
                        found: name.kind,
                        expected: "a shape parameter's name after `..`".to_string(),
                        span: name.span,
                    });
                };
                Ok(TensorExtent::Splice(Identifier {
                    name: text,
                    span: token.span.merge(name.span),
                }))
            }
            found => Err(ParseError::UnexpectedToken {
                found,
                expected: "a tensor dimension: a non-negative integer, an extent parameter, \
                           an expression over them, `..S`, `?` or `?B`"
                    .to_string(),
                span: token.span,
            }),
        }
    }

    /// Parse a `[d0, d1, ...]` tensor shape. An axis is an extent (a non-negative
    /// integer literal, a shape parameter's name, or `?`) optionally preceded by a
    /// dimension name and a colon (`[batch: 32]`); an empty list is the rank-0 scalar
    /// shape.
    pub(super) fn parse_shape_argument(&mut self) -> ParseResult<ShapeArg> {
        let open = self.consume(TokenKind::LeftBracket, "'[' to open a tensor shape")?;
        self.skip_newlines();
        let mut dims = Vec::new();
        while !self.check(&TokenKind::RightBracket) {
            let name = self.parse_dimension_name()?;
            let extent = self.parse_tensor_extent()?;
            // A splice is any number of axes, so there is no one axis a name could label.
            if let (Some(name), TensorExtent::Splice(_)) = (&name, &extent) {
                return Err(ParseError::UnexpectedToken {
                    found: TokenKind::DotDot,
                    expected: format!("an extent after the dimension name `{}:`", name.name),
                    span: name.span,
                });
            }
            let dim = TensorDim { name, extent };
            dims.push(dim);
            self.skip_newlines();
            if !self.check(&TokenKind::Comma) {
                break;
            }
            self.advance();
            self.skip_newlines();
        }
        let close = self.consume(TokenKind::RightBracket, "']' to close a tensor shape")?;
        Ok((dims, open.span.merge(close.span)))
    }

    /// Assemble `Tensor<T, [...]>` from an argument list that carried a shape. Only
    /// `Tensor` claims a shape slot; any other type takes a shape as a
    /// `GenericArg::Shape` for its shape parameter.
    pub(super) fn build_tensor_type(
        args: Vec<GenericArg>,
        shape: Vec<TensorDim>,
        span: Span,
    ) -> ParseResult<Type> {
        let [GenericArg::Type(element_type)] =
            <[GenericArg; 1]>::try_from(args).map_err(|_| ParseError::TensorTypeArity { span })?
        else {
            return Err(ParseError::TensorTypeArity { span });
        };
        Ok(Type::Tensor {
            element_type: Box::new(element_type),
            shape,
            span,
        })
    }
}

impl Parser {
    /// Parse what follows a type's `&`: an optional lifetime, an optional `mut`, then the
    /// referent, which is parsed recursively so the `&` distributes over whatever follows.
    fn parse_reference_type_tail(&mut self, amp: Span) -> ParseResult<Type> {
        let lifetime = if let Some(TokenKind::Lifetime(name)) = self.peek().map(|t| t.kind.clone())
        {
            let lt_token = self.advance().ok_or_else(|| ParseError::UnexpectedEof {
                expected: "lifetime".to_string(),
            })?;
            if name != ANONYMOUS_LIFETIME {
                self.named_lifetimes += 1;
            }
            Some(Identifier {
                name,
                span: lt_token.span,
            })
        } else {
            None
        };
        let mutable = self.check(&TokenKind::Mut);
        if mutable {
            self.advance();
        }
        let inner = self.parse_type()?;
        let span = amp.merge(inner.span());
        Ok(Type::Reference {
            inner: Box::new(inner),
            mutable,
            lifetime,
            span,
        })
    }
}

/// The spans of the two `&`s a `&&` token stands for, one byte each.
pub(super) fn split_amp_amp(span: Span) -> (Span, Span) {
    let middle = span.start + 1;
    (Span::new(span.start, middle), Span::new(middle, span.end))
}

#[cfg(test)]
mod tests;
