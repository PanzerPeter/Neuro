use lexical_analysis::TokenKind;
use shared_types::{Identifier, Span};

use crate::errors::{ParseError, ParseResult};
use crate::precedence::Precedence;
use ast_types::{
    Attribute, AttributeNamedArg, BinaryOp, ConstDef, Expr, GenericParam, GenericParamKind,
    ImplDef, Item, MethodDef, ModuleDef, NewtypeDef, Stmt, TraitBound, TraitMethod, Type, UnaryOp,
};

use super::Parser;
use super::size_params::kind_passed_sizes;
use super::type_aliases::{TypeAliasDecl, expand_self, expand_type_aliases};

/// Whether an item list runs to end of input or to the `}` of an inline `module` block.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Nesting {
    File,
    Block,
}

const ITEM_EXPECTED: &str =
    "function, struct, enum, impl, const, type, newtype, module, or import definition";

/// The one attribute that is written at file scope rather than on a declaration.
const NO_PRELUDE: &str = "no_prelude";

impl Parser {
    /// Parse top-level items: function, struct, impl, const, type-alias, inline
    /// `module` block, or import definitions.
    ///
    /// Type aliases are transparent and are resolved here: each declaration
    /// is collected, then every aliased type annotation in the remaining items is
    /// rewritten to its target type before the program is returned. No alias item
    /// reaches semantic analysis or codegen, and neither does a `Self` inside an `impl`.
    pub(crate) fn parse_program(&mut self) -> ParseResult<Vec<Item>> {
        let mut alias_decls: Vec<TypeAliasDecl> = Vec::new();
        let mut items = self.parse_item_list(&mut alias_decls, Nesting::File)?;
        self.refuse_one_line_trailing_comma()?;

        // Inject trait default methods before alias expansion so the copied bodies are
        // alias-expanded along with the rest of each impl.
        inject_trait_defaults(&mut items);
        expand_self(&mut items);
        expand_type_aliases(&mut items, alias_decls)?;
        kind_passed_sizes(&mut items);
        Ok(items)
    }

    /// Parse items until the input runs out, or (inside an inline `module` block)
    /// until the closing brace.
    ///
    /// Alias declarations are collected into the caller's list rather than expanded per
    /// level: an alias and a trait default are both erased at parse time, so keeping them
    /// file-scoped means one expansion covers every nesting depth and an alias declared
    /// beside a `module` block still reads inside it.
    fn parse_item_list(
        &mut self,
        alias_decls: &mut Vec<TypeAliasDecl>,
        nesting: Nesting,
    ) -> ParseResult<Vec<Item>> {
        let mut items = Vec::new();

        self.skip_newlines();
        while !self.is_at_end() {
            if nesting == Nesting::Block && self.check(&TokenKind::RightBrace) {
                break;
            }

            // `@no_prelude` governs the whole file, so it is read before the attribute
            // list rather than through it: an attribute list is claimed by the
            // declaration that follows, and this one has none.
            if self.at_no_prelude() {
                let span = self.parse_no_prelude(nesting, items.is_empty())?;
                items.push(Item::NoPrelude(span));
                self.skip_newlines();
                continue;
            }

            let attributes = self.parse_attributes()?;
            self.skip_newlines();

            // `export` sits between the attributes and the item keyword, the position
            // `pub` takes in Rust, so `@derive(Copy)` still reads as attached to the
            // declaration rather than to the visibility marker.
            let export = self.parse_export_marker();
            self.skip_newlines();

            if self.check(&TokenKind::Func) {
                let mut func = self.parse_function(attributes)?;
                func.exported = export.is_some();
                items.push(Item::Function(func));
            } else if self.check(&TokenKind::Struct) {
                let mut s = self.parse_struct_def(attributes)?;
                s.exported = export.is_some();
                items.push(Item::Struct(s));
            } else if self.check(&TokenKind::Const) {
                let mut c = self.parse_const_def()?;
                c.exported = export.is_some();
                c.attributes = attributes;
                items.push(Item::Const(c));
            } else if !attributes.is_empty() {
                // Attributes attach only to functions, structs and constants today;
                // rejecting here gives an actionable diagnostic instead of silently
                // dropping them.
                let token = self.peek().ok_or_else(|| ParseError::UnexpectedEof {
                    expected: "function, struct or const definition after attribute".to_string(),
                })?;
                return Err(ParseError::UnexpectedToken {
                    found: token.kind.clone(),
                    expected: "function, struct or const definition after attribute".to_string(),
                    span: token.span,
                });
            } else if self.check(&TokenKind::Enum) {
                let mut e = self.parse_enum_def()?;
                e.exported = export.is_some();
                items.push(Item::Enum(e));
            } else if self.check(&TokenKind::Trait) {
                let mut trait_def = self.parse_trait_def()?;
                trait_def.exported = export.is_some();
                items.push(Item::Trait(trait_def));
            } else if self.check(&TokenKind::Impl) {
                reject_export(
                    export,
                    "an `impl` block (its methods are reachable wherever the type they extend is)",
                )?;
                let impl_def = self.parse_impl_def()?;
                items.push(Item::Impl(impl_def));
            } else if self.check(&TokenKind::Type) {
                reject_export(
                    export,
                    "a `type` alias (an alias is expanded at parse time, so no name of it survives to reach another module)",
                )?;
                alias_decls.push(self.parse_type_alias()?);
            } else if self.check(&TokenKind::Newtype) {
                let mut nt = self.parse_newtype_def()?;
                nt.exported = export.is_some();
                items.push(Item::Newtype(nt));
            } else if self.check(&TokenKind::Module) {
                let mut module = self.parse_module_block(alias_decls)?;
                module.exported = export.is_some();
                items.push(Item::Module(module));
            } else if self.check(&TokenKind::Import) {
                let import = self.parse_import(export.is_some())?;
                items.push(Item::Import(import));
            } else {
                let token = self.peek().ok_or_else(|| ParseError::UnexpectedEof {
                    expected: ITEM_EXPECTED.to_string(),
                })?;
                return Err(ParseError::UnexpectedToken {
                    found: token.kind.clone(),
                    expected: ITEM_EXPECTED.to_string(),
                    span: token.span,
                });
            }
            self.expect_line_end("a newline or '}' to end the item")?;
            self.skip_newlines();
        }

        Ok(items)
    }

    /// Parse one `module Name { ... }` block. The `module` keyword is the current token.
    fn parse_module_block(
        &mut self,
        alias_decls: &mut Vec<TypeAliasDecl>,
    ) -> ParseResult<ModuleDef> {
        let start = self.consume(TokenKind::Module, "'module'")?;
        self.skip_newlines();

        let name = self.consume_identifier("module name after 'module'")?;
        self.skip_newlines();
        self.consume(TokenKind::LeftBrace, "'{' to open a module block")?;

        let items = self.nested(|p| p.parse_item_list(alias_decls, Nesting::Block))?;

        let close = self.consume(TokenKind::RightBrace, "'}' to close the module block")?;
        Ok(ModuleDef {
            name,
            exported: false,
            items,
            span: start.span.merge(close.span),
        })
    }

    /// Is the parser looking at the `@no_prelude` file marker?
    fn at_no_prelude(&self) -> bool {
        if !self.check(&TokenKind::At) {
            return false;
        }
        matches!(
            self.tokens.get(self.current + 1).map(|token| &token.kind),
            Some(TokenKind::Identifier(name)) if name == NO_PRELUDE
        )
    }

    /// Consume `@no_prelude`, rejecting it anywhere but the top of a file.
    ///
    /// The marker opts a *file* out of the implicit prelude, so it is meaningless after a
    /// declaration (everything above it would already have been compiled with the
    /// prelude) and meaningless inside a `module` block, which is not a file.
    fn parse_no_prelude(
        &mut self,
        nesting: Nesting,
        first: bool,
    ) -> ParseResult<shared_types::Span> {
        let at = self.consume(TokenKind::At, "'@'")?;
        let name = self.consume(TokenKind::Identifier(String::new()), "'no_prelude'")?;
        let span = at.span.merge(name.span);
        if nesting == Nesting::Block || !first {
            return Err(ParseError::MisplacedNoPrelude { span });
        }
        Ok(span)
    }

    /// Consume a leading `export` marker, yielding the span it was written at.
    ///
    /// The span is what a rejection points at, so the marker is returned rather than a
    /// bare flag: an item kind that cannot be exported must name the `export` itself.
    fn parse_export_marker(&mut self) -> Option<shared_types::Span> {
        if !self.check(&TokenKind::Export) {
            return None;
        }
        self.advance().map(|token| token.span)
    }

    /// Parse zero or more `@name` / `@name(arg, ...)` attributes attached to the
    /// following item. Stops at the first token that is not `@`.
    pub(crate) fn parse_attributes(&mut self) -> ParseResult<Vec<Attribute>> {
        let mut attributes = Vec::new();
        loop {
            self.skip_newlines();
            if !self.check(&TokenKind::At) {
                break;
            }
            attributes.push(self.parse_attribute()?);
        }
        Ok(attributes)
    }

    /// Parse a single `@name` or `@name(arg, label: value, ...)` attribute. Assumes the
    /// current token is `@`.
    pub(super) fn parse_attribute(&mut self) -> ParseResult<Attribute> {
        let at = self.consume(TokenKind::At, "'@'")?;
        let name = self.consume_identifier("attribute name")?;

        let mut args: Vec<Identifier> = Vec::new();
        let mut named: Vec<AttributeNamedArg> = Vec::new();
        let mut end_span = name.span;

        if self.check(&TokenKind::LeftParen) {
            self.advance();
            self.skip_newlines();

            if !self.check(&TokenKind::RightParen) {
                loop {
                    // An identifier followed by `:` is a label, as in a call's argument
                    // list; a bare identifier is a positional argument.
                    let labelled = matches!(
                        self.tokens.get(self.current + 1).map(|t| &t.kind),
                        Some(TokenKind::Colon)
                    );
                    let arg = self.consume_identifier("attribute argument")?;
                    if labelled {
                        self.consume(TokenKind::Colon, "':'")?;
                        self.skip_newlines();
                        let value = self.parse_expr(Precedence::Lowest)?;
                        let span = arg.span.merge(value.span());
                        named.push(AttributeNamedArg {
                            label: arg,
                            value,
                            span,
                        });
                    } else {
                        args.push(arg);
                    }
                    self.skip_newlines();
                    if !self.check(&TokenKind::Comma) {
                        break;
                    }
                    self.advance();
                    self.skip_newlines();
                }
            }

            let close = self.consume(TokenKind::RightParen, "')'")?;
            end_span = close.span;
        }

        Ok(Attribute {
            name,
            args,
            named,
            span: at.span.merge(end_span),
        })
    }

    /// Parse a module-level constant: `const NAME: Type = expr`
    pub(crate) fn parse_const_def(&mut self) -> ParseResult<ConstDef> {
        let start = self.consume(TokenKind::Const, "'const'")?;
        self.skip_newlines();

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
        let span = start.span.merge(value.span());

        Ok(ConstDef {
            attributes: Vec::new(),
            name,
            exported: false,
            module: 0,
            ty,
            value,
            span,
        })
    }

    /// Parse a newtype declaration: `newtype Name = InnerType`.
    ///
    /// Unlike a `type` alias, a newtype is a distinct nominal type, so it is kept as
    /// an `Item::Newtype` for semantic analysis rather than expanded at parse time.
    pub(crate) fn parse_newtype_def(&mut self) -> ParseResult<NewtypeDef> {
        let start = self.consume(TokenKind::Newtype, "'newtype'")?;
        self.skip_newlines();

        let name = self.consume_identifier("newtype name")?;

        self.skip_newlines();
        self.consume(TokenKind::Equal, "'='")?;
        self.skip_newlines();

        let inner = self.parse_type()?;
        let span = start.span.merge(inner.span());

        Ok(NewtypeDef {
            name,
            exported: false,
            inner,
            span,
        })
    }
}

/// Reject an `export` written before an item kind that has no visibility of its own.
fn reject_export(export: Option<shared_types::Span>, what: &str) -> ParseResult<()> {
    match export {
        Some(span) => Err(ParseError::ExportNotAllowed {
            what: what.to_string(),
            span,
        }),
        None => Ok(()),
    }
}

/// Inject each trait's default methods into the `impl Trait for Type` blocks that
/// omit them, a parse-time desugar over one file (like type-alias expansion). A trait
/// and an impl in different modules meet only once names are resolved, so module
/// resolution repeats this for them.
///
/// After this pass every trait impl carries a concrete method for each trait method it
/// is expected to provide, so semantic analysis and HIR lowering treat trait methods as
/// ordinary inherent methods: traits are fully erased. A method the implementor writes
/// explicitly is left untouched (it overrides the default).
fn inject_trait_defaults(items: &mut [Item]) {
    use std::collections::HashMap;

    // Map trait name -> its default (bodied) methods.
    let mut defaults: HashMap<String, Vec<TraitMethod>> = HashMap::new();
    collect_trait_defaults(items, &mut defaults);
    apply_trait_defaults(items, &defaults);
}

/// Gather every trait's bodied methods at this file's top level. A trait or an impl inside
/// an inline `module` block is a different namespace, where a bare trait name may mean
/// another declaration, so module resolution supplies those defaults by resolved name.
fn collect_trait_defaults(
    items: &[Item],
    defaults: &mut std::collections::HashMap<String, Vec<TraitMethod>>,
) {
    for item in items.iter() {
        if let Item::Trait(def) = item {
            let bodied: Vec<TraitMethod> = def
                .methods
                .iter()
                .filter(|m| m.default_body.is_some())
                .cloned()
                .collect();
            defaults.insert(def.name.name.clone(), bodied);
        }
    }
}

fn apply_trait_defaults(
    items: &mut [Item],
    defaults: &std::collections::HashMap<String, Vec<TraitMethod>>,
) {
    for item in items.iter_mut() {
        let Item::Impl(imp) = item else { continue };
        let Some(trait_name) = imp.trait_name.clone() else {
            continue;
        };
        inject_comparison_defaults(imp, &trait_name.name);
        let Some(trait_defaults) = defaults.get(&trait_name.name) else {
            continue;
        };
        for method in trait_defaults {
            if imp.methods.iter().any(|m| m.name.name == method.name.name) {
                continue;
            }
            // A provided `func f<T>` for an `impl<T>`: module resolution copies it with its
            // `T` renamed, so the one name does not mean two parameters.
            let clashes = method
                .generics
                .iter()
                .any(|own| imp.generics.iter().any(|g| g.name.name == own.name.name));
            if clashes {
                continue;
            }
            let Some(body) = &method.default_body else {
                continue;
            };
            imp.methods.push(MethodDef {
                name: method.name.clone(),
                generics: method.generics.clone(),
                lifetimes: method.lifetimes.clone(),
                where_predicates: method.where_predicates.clone(),
                self_param: method.self_param.clone(),
                params: method.params.clone(),
                return_type: method.return_type.clone(),
                return_lifetimes: 0,
                body: body.clone(),
                attributes: Vec::new(),
                module: None,
                span: method.span,
            });
        }
    }
}

/// Inject the provided methods of the comparison traits, `ne` from `eq` and `le`, `gt`,
/// `ge` from `lt`. These traits are lang-items with no declaration to copy from, and
/// `PartialEq<Rhs>` lets the signature vary by impl, so each is cloned from the required
/// method the impl wrote. An impl missing that method gets nothing here: semantic
/// analysis reports it.
fn inject_comparison_defaults(imp: &mut ImplDef, trait_name: &str) {
    let (required, provided): (&str, &[&str]) = match trait_name {
        "PartialEq" => ("eq", &["ne"]),
        "Comparable" => ("lt", &["le", "gt", "ge"]),
        _ => return,
    };
    let Some(template) = imp
        .methods
        .iter()
        .find(|m| m.name.name == required)
        .cloned()
    else {
        return;
    };
    let Some(rhs) = template.params.first().map(|p| p.name.clone()) else {
        return;
    };
    for &name in provided {
        if imp.methods.iter().any(|m| m.name.name == name) {
            continue;
        }
        let body = provided_comparison(name, &rhs, template.span);
        imp.methods.push(MethodDef {
            name: Identifier {
                name: name.to_string(),
                span: template.name.span,
            },
            body: vec![Stmt::Expr(body)],
            ..template.clone()
        });
    }
}

/// The body of a provided comparison method, with `rhs` naming its parameter.
fn provided_comparison(name: &str, rhs: &Identifier, span: Span) -> Expr {
    let call = |method: &str| Expr::Call {
        func: Box::new(Expr::FieldAccess {
            object: Box::new(Expr::Identifier(Identifier {
                name: "self".to_string(),
                span,
            })),
            field: Identifier {
                name: method.to_string(),
                span,
            },
            span,
        }),
        type_args: Vec::new(),
        args: vec![Expr::Identifier(rhs.clone())],
        arg_labels: Default::default(),
        span,
    };
    let not = |operand: Expr| Expr::Unary {
        op: UnaryOp::Not,
        operand: Box::new(operand),
        span,
    };
    match name {
        "ne" => not(call("eq")),
        "le" => Expr::Binary {
            left: Box::new(call("lt")),
            op: BinaryOp::Or,
            right: Box::new(call("eq")),
            span,
        },
        "gt" => not(call("le")),
        _ => not(call("lt")),
    }
}

/// Rewrite argument-position `impl Trait` into fresh trait-bounded generic
/// parameters. Each `impl Trait` occurrence (including one nested inside a reference,
/// array, tuple, or generic application) becomes a distinct anonymous type parameter
/// `__implN: Trait` appended to `generics`, and the annotation is replaced by a plain
/// named reference to it. This desugar lets static dispatch reuse the ordinary
/// monomorphized-generic machinery unchanged.
pub(super) fn desugar_impl_trait_params(
    ty: &Type,
    counter: &mut usize,
    generics: &mut Vec<GenericParam>,
) -> Type {
    match ty {
        Type::ImplTrait {
            trait_name,
            assoc_bindings,
            span,
        } => {
            let name = format!("__impl{}", *counter);
            *counter += 1;
            let ident = Identifier { name, span: *span };
            generics.push(GenericParam {
                name: ident.clone(),
                kind: GenericParamKind::Type,
                bounds: vec![TraitBound {
                    trait_name: trait_name.clone(),
                    assoc_bindings: assoc_bindings.clone(),
                }],
                span: *span,
            });
            Type::Named(ident)
        }
        Type::Reference {
            inner,
            mutable,
            lifetime,
            span,
        } => Type::Reference {
            inner: Box::new(desugar_impl_trait_params(inner, counter, generics)),
            mutable: *mutable,
            lifetime: lifetime.clone(),
            span: *span,
        },
        Type::Array {
            element,
            size,
            span,
        } => Type::Array {
            element: Box::new(desugar_impl_trait_params(element, counter, generics)),
            size: size.clone(),
            span: *span,
        },
        Type::Tuple { elements, span } => Type::Tuple {
            elements: elements
                .iter()
                .map(|e| desugar_impl_trait_params(e, counter, generics))
                .collect(),
            span: *span,
        },
        other => other.clone(),
    }
}
