use lexical_analysis::{LexError, TokenKind};
use shared_types::Span;
use thiserror::Error;

/// Parse errors
#[derive(Debug, Error, PartialEq)]
pub enum ParseError {
    #[error("unexpected token {found:?}, expected {expected}")]
    UnexpectedToken {
        found: TokenKind,
        expected: String,
        span: Span,
    },

    #[error("unexpected end of file, expected {expected}")]
    UnexpectedEof { expected: String },

    #[error(
        "maximum nesting depth ({0}) exceeded: an expression, block, type or pattern is nested too deeply"
    )]
    MaxDepthExceeded(usize),

    #[error("duplicate parameter name '{name}' in function definition")]
    DuplicateParameter { name: String, span: Span },

    #[error(
        "two parameters share the call-site name '{label}'; a named argument must identify exactly one parameter"
    )]
    DuplicateParameterLabel { label: String, span: Span },

    #[error("duplicate type alias '{name}'")]
    DuplicateTypeAlias { name: String, span: Span },

    #[error("type alias '{name}' shadows a built-in type; choose a different name")]
    TypeAliasShadowsBuiltin { name: String, span: Span },

    #[error(
        "type alias '{alias}' writes the dynamic extent `?{name}`; a dynamic name is bound where a value meets it (a parameter, an annotation, a struct field, a constructor), so a type alias cannot name one"
    )]
    DynamicNameInAlias {
        alias: String,
        name: String,
        span: Span,
    },

    #[error("type alias '{name}' is defined in terms of itself (cyclic alias)")]
    CyclicTypeAlias { name: String, span: Span },

    #[error(
        "undeclared lifetime `'{name}`; declare it in the generic parameter list, e.g. `func f<'{name}>(...)`"
    )]
    UndeclaredLifetime { name: String, span: Span },

    #[error("a lifetime argument goes ahead of the type arguments, as in `Pick<'a, i32>`")]
    LifetimeAfterTypeArgument { span: Span },

    #[error(
        "a loop label is written with a leading quote, like a lifetime: `'{name}:`, and named as `break '{name}`"
    )]
    UnquotedLoopLabel { name: String, span: Span },

    #[error(
        "a tuple has zero or at least two elements: `(x,)` is not a tuple; write one value as itself"
    )]
    OneElementTuple { span: Span },

    #[error(
        "a trailing comma belongs to a list that spans lines: remove this one, or put the closing delimiter on a line of its own"
    )]
    OneLineTrailingComma { span: Span },

    #[error(
        "binding '{name}' has no initializer; a `val` or `mut` is initialized where it is declared: write `= value`"
    )]
    MissingInitializer { name: String, span: Span },

    #[error("`export` cannot be applied to {what}")]
    ExportNotAllowed { what: String, span: Span },

    #[error(
        "`@no_prelude` must be the first thing in a file; it opts that file out of the implicit prelude, so it cannot follow a declaration or sit inside a `module` block"
    )]
    MisplacedNoPrelude { span: Span },

    #[error("an interpolation hole `{{}}` must contain an expression")]
    EmptyInterpolationHole { span: Span },

    #[error("invalid format specifier `{spec}`: {reason}")]
    InvalidFormatSpec {
        spec: String,
        reason: String,
        span: Span,
    },

    #[error("string interpolation is not allowed in a pattern; a pattern must be a constant")]
    InterpolationInPattern { span: Span },

    #[error(
        "a `for` head binding a pair `(index, value)` iterates a position-yielding head; add `.enumerate()` to the iterable, or iterate `.char_indices()` for byte offsets"
    )]
    PairWithoutEnumerate { span: Span },

    #[error(
        "`.{head}()` yields a position and a value; bind both with a pair pattern `for (index, value) in ...`"
    )]
    PairHeadWithoutPair { head: String, span: Span },

    #[error(
        "`.char_indices()` is a complete `for` head: it already binds a position, so it takes no `.enumerate()` and no `.map` / `.filter` adapters"
    )]
    CharIndicesHeadDecorated { span: Span },

    #[error("`.{adapter}()` takes no arguments")]
    AdapterTakesNoArguments { adapter: String, span: Span },

    #[error("`.{adapter}()` takes exactly one argument: the function applied to each element")]
    LoopAdapterArity { adapter: String, span: Span },

    #[error("`.step()` takes exactly one argument: the positive stride, as in `(0..n).step(2)`")]
    StepArity { span: Span },

    #[error(
        "`Tensor` takes exactly two arguments: an element type and a `[...]` shape, as in `Tensor<f32, [3, 3]>`"
    )]
    TensorTypeArity { span: Span },

    #[error(
        "`{name}::<...>::` puts type arguments on a type, which only a tensor constructor does; write them after the function name, as in `{name}::new::<i32>()`"
    )]
    TypeTurbofish { name: String, span: Span },

    #[error(
        "the left of `{op}` must be a place: a variable, a field, an element (`v[i]`, `pair.0`), or `*reference`"
    )]
    NotAPlace { op: String, span: Span },

    #[error(
        "the right of `|>` must be a function value: a function name, a path `Type::function`, an instance `f::<T>`, a bound method `receiver.method`, or a parenthesized closure `(|x| ...)`"
    )]
    NotAPipelineTarget { span: Span },

    #[error(
        "the operands of `>>` must be function values: a function name, a path `Type::function`, an instance `f::<T>`, a bound method `receiver.method`, or a parenthesized closure `(|x| ...)`"
    )]
    NotAComposeOperand { span: Span },

    #[error(
        "a bound method in `>>` borrows its receiver for as long as the composed function lives, so the receiver must be a variable or one of its fields: bind it with `val` first"
    )]
    ComposeReceiverNotAPlace { span: Span },

    #[error(
        "a `move` closure in `>>` would be built again on every call of the composed function, so it could not keep what it owns: bind it with `val` first and compose the binding"
    )]
    ComposeMoveClosure { span: Span },

    #[error("lexical error: {0}")]
    LexError(#[from] LexError),
}

impl ParseError {
    /// The source range the error points at. `None` for the two errors that have no
    /// token to point at: the input ended early, or nesting ran past the limit.
    pub fn span(&self) -> Option<Span> {
        match self {
            ParseError::UnexpectedEof { .. } | ParseError::MaxDepthExceeded(_) => None,
            ParseError::LexError(error) => Some(error.span()),
            ParseError::UnexpectedToken { span, .. }
            | ParseError::DuplicateParameter { span, .. }
            | ParseError::DuplicateParameterLabel { span, .. }
            | ParseError::DuplicateTypeAlias { span, .. }
            | ParseError::TypeAliasShadowsBuiltin { span, .. }
            | ParseError::DynamicNameInAlias { span, .. }
            | ParseError::CyclicTypeAlias { span, .. }
            | ParseError::UndeclaredLifetime { span, .. }
            | ParseError::LifetimeAfterTypeArgument { span }
            | ParseError::UnquotedLoopLabel { span, .. }
            | ParseError::OneElementTuple { span }
            | ParseError::OneLineTrailingComma { span }
            | ParseError::MissingInitializer { span, .. }
            | ParseError::ExportNotAllowed { span, .. }
            | ParseError::MisplacedNoPrelude { span }
            | ParseError::EmptyInterpolationHole { span }
            | ParseError::InvalidFormatSpec { span, .. }
            | ParseError::InterpolationInPattern { span }
            | ParseError::PairWithoutEnumerate { span }
            | ParseError::PairHeadWithoutPair { span, .. }
            | ParseError::CharIndicesHeadDecorated { span }
            | ParseError::AdapterTakesNoArguments { span, .. }
            | ParseError::LoopAdapterArity { span, .. }
            | ParseError::StepArity { span }
            | ParseError::TensorTypeArity { span }
            | ParseError::TypeTurbofish { span, .. }
            | ParseError::NotAPlace { span, .. }
            | ParseError::NotAPipelineTarget { span }
            | ParseError::NotAComposeOperand { span }
            | ParseError::ComposeReceiverNotAPlace { span }
            | ParseError::ComposeMoveClosure { span } => Some(*span),
        }
    }
}

/// Result type for parsing operations
pub type ParseResult<T> = Result<T, ParseError>;
