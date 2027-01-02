// `impl` blocks, trait definitions, and the type arguments both accept.
//
// One of the item-kind parsers; each adds methods to the same `impl Parser` block.

use lexical_analysis::TokenKind;
use shared_types::Identifier;

use crate::errors::{ParseError, ParseResult};
use ast_types::{ImplDef, TraitDef, TraitMethod};

use super::Parser;
use super::item_functions::receiver_borrow;
use super::items::desugar_impl_trait_params;
use super::size_params::rekind_size_params;

/// What a trait's `type` item must look like, for the diagnostic that rejects a binding
/// where a declaration belongs.
const TRAIT_ASSOC_DECL_FORM: &str =
    "a newline; a trait declares `type Name`, an impl binds it with `type Name = T`";

impl Parser {
    /// Parse an `impl TypeName { … }` block
    pub(crate) fn parse_impl_def(&mut self) -> ParseResult<ImplDef> {
        let start = self.consume(TokenKind::Impl, "'impl'")?;
        // Optional impl-level generic parameters `impl<'a, T, U> ...`.
        let lifetime_mark = self.lifetime_scope.len();
        let (mut generics, lifetimes) = self.parse_generic_params()?;
        self.skip_newlines();

        // The first identifier is the struct name for an inherent `impl T`, or the
        // trait name when a `for` follows it (`impl Drop for T`). Read it, then peek
        // for `for` to decide which form this is.
        let first_ident = self.consume_path_name("type or trait name")?;

        // Optional type arguments on the first name (`impl<T> Wrapper<T>` or the
        // trait side of a trait impl). Parsed to know the type constructor's args.
        let first_args = self.parse_optional_type_args()?;

        self.skip_newlines();
        let (trait_name, trait_args, type_name, (type_args, type_lifetimes)) =
            if self.check(&TokenKind::For) {
                self.advance();
                self.skip_newlines();
                let ty = self.consume_path_name("struct name")?;
                let ty_args = self.parse_optional_type_args()?;
                (Some(first_ident), first_args.0, ty, ty_args)
            } else {
                (None, Vec::new(), first_ident, first_args)
            };

        self.skip_newlines();
        let where_predicates = self.parse_where_clause(&mut generics)?;
        self.skip_newlines();
        self.consume(TokenKind::LeftBrace, "'{'")?;
        self.skip_newlines();

        let mut methods = Vec::new();
        let mut assoc_types = Vec::new();
        while !self.check(&TokenKind::RightBrace) && !self.is_at_end() {
            // An associated-type binding `type Name = Type` (e.g. `type Output =
            // Vec2` in an operator-trait impl). Distinct from a method, so handled before
            // the attribute/method path.
            if self.check(&TokenKind::Type) {
                assoc_types.push(self.parse_assoc_type_binding()?);
                self.skip_newlines();
                continue;
            }
            let attributes = self.parse_attributes()?;
            self.skip_newlines();
            methods.push(self.parse_method_def(attributes)?);
            self.skip_newlines();
        }

        let close = self.consume(TokenKind::RightBrace, "'}'")?;
        self.lifetime_scope.truncate(lifetime_mark);

        Ok(ImplDef {
            module: 0,
            trait_name,
            trait_args,
            type_name,
            generics,
            lifetimes,
            type_args,
            type_lifetimes,
            where_predicates,
            assoc_types,
            inherited_assoc: Vec::new(),
            methods,
            span: start.span.merge(close.span),
        })
    }

    /// Parse an optional `<T1, T2, ...>` type-argument list applied to a type name, e.g. the
    /// `<T>` in `impl<T> Wrapper<T>`, and the lifetime arguments ahead of it apart. Both are
    /// empty when no `<` follows. Shares the delimiter grammar with [`Parser::parse_type`].
    pub(crate) fn parse_optional_type_args(
        &mut self,
    ) -> ParseResult<(Vec<ast_types::Type>, Vec<Identifier>)> {
        if !self.check(&TokenKind::Less) {
            return Ok((Vec::new(), Vec::new()));
        }
        self.consume(TokenKind::Less, "'<'")?;
        self.skip_newlines();
        let mut args = Vec::new();
        let mut lifetimes = Vec::new();
        loop {
            match self.lifetime_arg(!args.is_empty())? {
                Some(lifetime) => lifetimes.push(lifetime),
                None => args.push(self.parse_type()?),
            }
            self.skip_newlines();
            if !self.check(&TokenKind::Comma) {
                break;
            }
            self.advance();
            self.skip_newlines();
        }
        self.consume(TokenKind::Greater, "'>' to close type arguments")?;
        Ok((args, lifetimes))
    }

    /// Parse an associated-type binding inside an `impl` block: `type Name = Type`
    /// Used by operator-trait impls to declare their `Output`.
    pub(super) fn parse_assoc_type_binding(
        &mut self,
    ) -> ParseResult<(Identifier, ast_types::Type)> {
        self.consume(TokenKind::Type, "'type'")?;
        self.skip_newlines();
        let name = self.consume_identifier("associated type name")?;
        self.skip_newlines();
        self.consume(TokenKind::Equal, "'=' in associated type binding")?;
        self.skip_newlines();
        let ty = self.parse_type()?;
        Ok((name, ty))
    }

    /// Parse a `trait` declaration:
    /// `trait Name: Super + Super { <associated types> <method signatures> }`.
    ///
    /// Each method is either **required** (signature terminated by a newline, no body)
    /// or a **default** method (signature followed by a `{ ... }` block). An associated
    /// type is declared as a bare `type Name`: the trait names the member, each
    /// implementor binds it with `type Name = T`. Traits carry no generic parameters of
    /// their own.
    pub(crate) fn parse_trait_def(&mut self) -> ParseResult<TraitDef> {
        let start = self.consume(TokenKind::Trait, "'trait'")?;
        self.skip_newlines();
        let name = self.consume_identifier("trait name")?;
        self.skip_newlines();
        let mut supertraits = Vec::new();
        if self.check(&TokenKind::Colon) {
            self.advance();
            self.skip_newlines();
            (supertraits, _) = self.parse_trait_bounds()?;
            self.skip_newlines();
        }
        self.consume(TokenKind::LeftBrace, "'{'")?;
        self.skip_newlines();

        let mut methods = Vec::new();
        let mut assoc_types = Vec::new();
        while !self.check(&TokenKind::RightBrace) && !self.is_at_end() {
            if self.check(&TokenKind::Type) {
                assoc_types.push(self.parse_assoc_type_decl()?);
                self.skip_newlines();
                continue;
            }
            methods.push(self.parse_trait_method_def()?);
            self.skip_newlines();
        }

        let close = self.consume(TokenKind::RightBrace, "'}'")?;
        Ok(TraitDef {
            name,
            exported: false,
            supertraits,
            assoc_types,
            methods,
            span: start.span.merge(close.span),
        })
    }

    /// Parse an associated-type declaration inside a `trait` block: `type Name`.
    ///
    /// A declaration names a member and stops there; the `= T` form is the impl's
    /// binding, so writing one here is rejected rather than read as a default: a trait
    /// that could supply one would let an impl silently skip the binding the
    /// conformance check exists to demand.
    fn parse_assoc_type_decl(&mut self) -> ParseResult<Identifier> {
        self.consume(TokenKind::Type, "'type'")?;
        self.skip_newlines();
        let name = self.consume_identifier("associated type name")?;
        if self.check(&TokenKind::Equal) {
            let eq = self.consume(TokenKind::Equal, "'='")?;
            return Err(ParseError::UnexpectedToken {
                found: TokenKind::Equal,
                expected: TRAIT_ASSOC_DECL_FORM.to_string(),
                span: eq.span,
            });
        }
        Ok(name)
    }

    /// Parse one method signature inside a `trait` block.
    ///
    /// A `{` immediately after the return type opens a default-method body; otherwise the
    /// method is required and the signature ends at the newline.
    pub(super) fn parse_trait_method_def(&mut self) -> ParseResult<TraitMethod> {
        let start = self.consume(TokenKind::Func, "'func'")?;
        self.skip_newlines();
        let name = self.consume_identifier("method name")?;

        let lifetime_mark = self.lifetime_scope.len();
        let (mut generics, lifetimes) = self.parse_generic_params()?;

        self.consume(TokenKind::LeftParen, "'('")?;
        self.skip_newlines();
        let self_param = self.try_parse_self_param()?;
        if self_param.is_some() {
            self.skip_newlines();
            if self.check(&TokenKind::Comma) {
                self.advance();
                self.skip_newlines();
            }
        }

        let mut params = self.parse_parameter_list()?;
        self.consume(TokenKind::RightParen, "')'")?;

        let return_type = if self.check(&TokenKind::Arrow) {
            self.advance();
            self.skip_newlines();
            Some(self.parse_type()?)
        } else {
            None
        };

        // A required method has no `{` to end its header, so a `where` is looked for
        // across the newline that would otherwise close the signature.
        if matches!(self.peek_next_nonnewline_kind(), Some(TokenKind::Where)) {
            self.skip_newlines();
        }
        let where_predicates = self.parse_where_clause(&mut generics)?;

        let mut impl_counter = 0usize;
        for param in &mut params {
            param.ty = desugar_impl_trait_params(&param.ty, &mut impl_counter, &mut generics);
        }
        rekind_size_params(
            params.iter().map(|p| &p.ty).chain(return_type.as_ref()),
            &mut generics,
        );

        // A brace on the same logical line begins a default-method body; anything else
        // (newline, next `func`, or `}`) means this is a required method with no body.
        let default_body = if matches!(self.peek_next_nonnewline_kind(), Some(TokenKind::LeftBrace))
        {
            self.skip_newlines();
            self.self_borrow = receiver_borrow(&self_param);
            let body = match return_type {
                None => self.parse_unit_block()?,
                Some(_) => self.parse_block()?,
            };
            self.self_borrow = None;
            Some(body)
        } else {
            None
        };
        self.lifetime_scope.truncate(lifetime_mark);

        let end_span = self.previous_span(start.span);
        Ok(TraitMethod {
            name,
            generics,
            lifetimes,
            where_predicates,
            self_param,
            params,
            return_type,
            default_body,
            span: start.span.merge(end_span),
        })
    }
}
