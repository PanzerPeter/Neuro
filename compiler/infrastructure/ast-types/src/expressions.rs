use std::cell::{OnceCell, RefCell};
use std::fmt;
use std::rc::Rc;

use shared_types::{FormatSpec, Identifier, Literal, Span};

use super::statements::Stmt;
use super::types::GenericArg;

/// The parameter name of the closure a composition `f >> g` is parsed to. The `$` keeps
/// it out of every program's namespace, since no identifier token can contain one.
pub const COMPOSE_PARAM: &str = "$compose";

/// A single field initializer in a struct literal: `field_name: expr`
#[derive(Debug, Clone, PartialEq)]
pub struct FieldInit {
    pub name: Identifier,
    pub value: Box<Expr>,
    pub span: Span,
}

/// Abstract Syntax Tree node for expressions
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Literal(Literal, Span),
    Identifier(Identifier),
    Binary {
        left: Box<Expr>,
        op: BinaryOp,
        right: Box<Expr>,
        span: Span,
    },
    Call {
        func: Box<Expr>,
        /// Explicit turbofish generic arguments `f::<T, N>(...)`. Empty when the
        /// call supplies none (arguments are then inferred). Positional against the
        /// callee's generic parameter list.
        type_args: Vec<GenericArg>,
        args: Vec<Expr>,
        /// The call-site names of named arguments, and, for a method call, the
        /// positional call the type checker bound them into. See [`CallLabels`].
        arg_labels: CallLabels,
        span: Span,
    },
    Unary {
        op: UnaryOp,
        operand: Box<Expr>,
        span: Span,
    },
    Paren(Box<Expr>, Span),
    /// Struct literal: `Point { x: 1.0, y: 2.0 }`.
    ///
    /// `base` carries the functional-update source: `Point { x: 1.0, ..p }`
    /// supplies every field not listed in `fields` from `base`. `None` means a
    /// plain literal where all fields must be listed explicitly.
    StructLiteral {
        name: Identifier,
        fields: Vec<FieldInit>,
        base: Option<Box<Expr>>,
        span: Span,
    },
    /// Field access: `expr.field_name`
    FieldAccess {
        object: Box<Expr>,
        field: Identifier,
        span: Span,
    },
    /// Struct-variant enum construction: `Shape::Circle { radius: 5.0 }`.
    ///
    /// Distinct from [`Expr::StructLiteral`] (a struct name) and [`Expr::Path`] (a
    /// unit/tuple variant or associated function): only a `Type::variant { ... }`
    /// brace form lands here, because it is the one enum-construction shape the
    /// parser can distinguish syntactically. Unit and tuple variants are parsed as
    /// `Path` / `Call(Path)` and resolved against the enum table in later passes.
    EnumStructLiteral {
        enum_name: Identifier,
        variant: Identifier,
        fields: Vec<FieldInit>,
        span: Span,
    },
    /// Path expression: `TypeName::member`, used for associated function references.
    /// Appears as the `func` of `Expr::Call` when calling `Point::new(args)`.
    Path {
        type_name: Identifier,
        member: Identifier,
        span: Span,
    },
    /// Type cast (`expr as type`)
    Cast {
        expr: Box<Expr>,
        target_type: crate::Type,
        span: Span,
    },
    /// if-expression producing a value: `if cond { expr } else { expr }`
    If {
        condition: Box<Expr>,
        then_block: Vec<Stmt>,
        else_if_blocks: Vec<(Expr, Vec<Stmt>)>,
        else_block: Option<Vec<Stmt>>,
        span: Span,
    },
    /// Bare block expression: `{ stmts; trailing_expr }`
    Block {
        stmts: Vec<Stmt>,
        span: Span,
    },
    /// Infinite loop: `loop { ... }`, optionally `label`ed, optionally yielding a
    /// value via `break v`.
    ///
    /// `loop` is the sole loop form that can yield a non-unit value: it has no
    /// fall-through exit, so it leaves solely via `break`, and the loop evaluates
    /// to the value carried by its value-producing `break`s (which must all agree
    /// on type). `while`/`for` always yield unit and so have no expression form.
    ///
    /// There is deliberately no statement counterpart: a `loop` written in
    /// statement position parses to `Stmt::Expr(Expr::Loop { .. })`. A second
    /// statement-only shape would be invisible to every "is the tail statement
    /// value-producing?" test in the pipeline, which is exactly how a tail `loop`
    /// used as a function's implicit return came to be compiled as a discarded
    /// value with an unreachable exit block.
    Loop {
        label: Option<Identifier>,
        body: Vec<Stmt>,
        span: Span,
    },
    /// Unsafe block expression: `unsafe { stmts; trailing_expr }`.
    ///
    /// It type-checks and lowers exactly like a bare [`Expr::Block`]. Its one rule
    /// lives in semantic analysis: a raw element read or write of a `@kernel` output
    /// handle is accepted only inside it, because the compiler cannot prove such an
    /// access disjoint across threads and the block marks where the programmer does.
    Unsafe {
        stmts: Vec<Stmt>,
        span: Span,
    },
    /// Arena-scoped block: `pool { ... }` / `pool label { ... }`.
    ///
    /// Every allocation emitted lexically inside the body is taken from a linear
    /// bump arena that the block releases in one step at its closing brace. A
    /// callee's allocations are not the block's to reclaim and stay on the heap.
    ///
    /// `label` names the arena in diagnostics and nothing else: no expression
    /// refers to it, because a `pool` is not a value and cannot be broken out of.
    /// The block always evaluates to unit.
    Pool {
        label: Option<Identifier>,
        stmts: Vec<Stmt>,
        span: Span,
    },
    /// Borrow expression `&place` / `&mut place`: takes a non-owning
    /// reference to `operand` without moving it. The operand is a place expression
    /// (an identifier); the result has type `&T` (or `&mut T` when `mutable`).
    Reference {
        operand: Box<Expr>,
        mutable: bool,
        span: Span,
    },
    /// Dereference expression `*operand`: reads the value the reference
    /// `operand` points at. The operand must have a reference type `&T`/`&mut T`;
    /// the result has type `T`.
    Deref {
        operand: Box<Expr>,
        span: Span,
    },
    /// Range expression `start..end` (exclusive) or `start..=end` (inclusive).
    ///
    /// As the argument to `.slice` / `.char_slice` the bounds are read off the node;
    /// anywhere else it is a value of the prelude's `Range`. `for`-range loops carry
    /// their bounds directly on [`Stmt::ForRange`] and never produce this node.
    Range {
        start: Box<Expr>,
        end: Box<Expr>,
        inclusive: bool,
        span: Span,
    },
    /// Array literal `[e0, e1, ...]`. All elements must share one type; the
    /// array's length is the element count.
    ArrayLiteral {
        elements: Vec<Expr>,
        span: Span,
    },
    /// Single-argument indexing `object[index]` of an array, slice, `Vec`, or
    /// `HashMap` (or a borrow of one). A sequence index is bounds-checked in every
    /// build: an out-of-range one panics.
    Index {
        object: Box<Expr>,
        index: Box<Expr>,
        span: Span,
    },
    /// Tensor indexing `object[a0, a1, ...]`: one argument per axis, each naming a
    /// position, a sub-range, or the whole axis.
    ///
    /// Distinct from [`Expr::Index`], which carries the single integer index an
    /// array, `Vec`, or `HashMap` takes. The parser emits this node whenever the
    /// bracket holds more than one argument or any argument is a range or `..`,
    /// which no other indexable type accepts.
    TensorIndex {
        object: Box<Expr>,
        indices: Vec<TensorIndexArg>,
        span: Span,
    },
    /// Tuple literal `(e0, e1, ...)`. Always has at least two elements; a
    /// single parenthesized expression is [`Expr::Paren`] grouping instead.
    TupleLiteral {
        elements: Vec<Expr>,
        span: Span,
    },
    /// Tuple element access `object.N`, where `N` is a constant
    /// non-negative index. Distinct from [`Expr::FieldAccess`], which names a
    /// struct field by identifier.
    TupleIndex {
        object: Box<Expr>,
        index: usize,
        span: Span,
    },
    /// The trailing remainder of an array destructuring pattern: the
    /// `..rest` sub-slice produced when desugaring `val [a, b, ..rest] = arr`.
    ///
    /// Compiler-internal: never written in source. `array` is the source array
    /// `[T; N]`; the result is a fresh `[T; N - start]` holding elements
    /// `start..N`. `exact` records that the pattern had no rest binding, so the
    /// length must match precisely (`N == start`); when `false` the pattern only
    /// requires `start <= N`. The size `N` is known only after type checking,
    /// which is why this cannot be desugared to an array literal at parse time.
    ArrayRest {
        array: Box<Expr>,
        start: usize,
        exact: bool,
        span: Span,
    },
    /// Pattern-matching expression `match scrutinee { arm, ... }`. Exhaustively
    /// deconstructs `scrutinee` against each arm's pattern(s) in order; the first arm
    /// whose pattern matches (and whose guard, if any, holds) supplies the value.
    Match {
        scrutinee: Box<Expr>,
        arms: Vec<MatchArm>,
        span: Span,
    },
    /// Closure literal `|p0: T0, p1: T1| -> R { body }` (or `|p| expr`, `|| expr`,
    /// `move |p| body`). An anonymous callable capturing free variables from the
    /// enclosing scope. `ret` is `None` when the return type is inferred from the
    /// body; `body` is a single expression (a bare block for the multi-statement
    /// form). `capture` records how it holds what it captures.
    ///
    /// A composition `f >> g` is parsed to this node too: one parameter named
    /// [`COMPOSE_PARAM`] and the body `g(f(param))`. A parameter of that name that
    /// nothing else types takes the parameter type of the first stage it is passed to.
    Closure {
        params: Vec<ClosureParam>,
        ret: Option<crate::Type>,
        body: Box<Expr>,
        capture: Box<ClosureCapture>,
        span: Span,
    },
    /// An instantiated generic named as a value, `convert::<u8>`: a turbofish with no
    /// argument list after it. `callee` is the generic's name or path; applied to
    /// arguments, the pair becomes the [`Expr::Call`] it stands for.
    Instance {
        callee: Box<Expr>,
        type_args: Vec<GenericArg>,
        span: Span,
    },
    /// Error propagation `operand?`: unwraps an `Option<T>` / `Result<T, E>` to its
    /// success payload, or leaves the enclosing function carrying the failure variant
    /// on (`None` / `Err(e)`) unchanged: the error is never converted.
    ///
    /// A postfix operator rather than a binary one, which is why it is a node of its
    /// own instead of a [`BinaryOp`]: it has a single operand and its result type is
    /// derived from that operand plus the enclosing function's return type.
    Try {
        operand: Box<Expr>,
        span: Span,
    },
    /// String interpolation `"Sum: {a + b}, Product: {pi:.2}"`.
    ///
    /// The lexer splits the literal into [`InterpPart`]s (decoded text chunks and
    /// raw hole sources), and the parser re-parses each hole as a full expression
    /// plus an optional format spec, so holes carry ordinary typed expressions.
    /// The whole node has type `string`; the result is a fresh owned string.
    InterpString {
        parts: Vec<InterpPart>,
        span: Span,
    },
}

/// One segment of an interpolated string literal.
#[derive(Debug, Clone, PartialEq)]
pub enum InterpPart {
    /// Literal text with escapes (`\n`, `\{`, …) already decoded.
    Text(String),
    /// A `{expr}` hole, optionally `:{spec}`-formatted. `span` covers the hole's
    /// source text (inside the braces) in absolute file coordinates.
    Formatted {
        expr: Box<Expr>,
        spec: Option<FormatSpec>,
        span: Span,
    },
}

/// The call-site names of a call's arguments, one entry per argument, or empty when
/// nothing was named, which is every call in a program that does not use the feature.
///
/// A label is surface syntax with no meaning of its own: matching one against a parameter
/// needs the callee. A free or associated function is named by its call, so the
/// `argument-binding` pass permutes `args` into declaration order and empties the names
/// before type checking. A method is picked by its receiver's type, which only the body
/// check knows, so the checker binds a method call and records the result here: the call
/// with its arguments in declaration order, or a block that evaluates them in source order
/// first. Lowering lowers the recorded form, and a pass that reads arguments by position
/// reads it through [`Expr::resolved`].
///
/// The record is shared by clones of the node (`Rc`), since the checker checks a copy of
/// some calls (a kernel call's bound arguments) that lowering reaches through the
/// original. `argument-binding` gives every labelled method call a cell of its own first,
/// so the copies of a trait's default body in each `impl` stay independent.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CallLabels {
    pub names: Vec<Option<Identifier>>,
    bound: Rc<OnceCell<Expr>>,
    /// Set on the positional call the checker binds a labelled one into: its arguments
    /// already sit in declaration order, so it is not matched against the labels again.
    positional: bool,
}

impl CallLabels {
    /// The labels a call was written with.
    pub fn new(names: Vec<Option<Identifier>>) -> Self {
        Self {
            names,
            bound: Rc::default(),
            positional: false,
        }
    }

    /// The labels of a call the checker produced with its arguments in declaration order.
    pub fn positional() -> Self {
        Self {
            positional: true,
            ..Self::default()
        }
    }

    /// Whether this is a call the checker produced in declaration order.
    pub fn is_positional(&self) -> bool {
        self.positional
    }

    /// Whether the call named nothing.
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    /// The positional form the checker bound the call into, once it has.
    pub fn bound(&self) -> Option<&Expr> {
        self.bound.get()
    }

    /// Record the positional form. The first record stands: a node checked twice binds
    /// to the same callee both times.
    pub fn record(&self, bound: Expr) {
        let _ = self.bound.set(bound);
    }

    /// Stop sharing the record with the node this one was cloned from.
    pub fn detach(&mut self) {
        self.bound = Rc::default();
    }
}

/// Which captures a closure literal takes by value: all of them under `move`, otherwise
/// the ones its body moves out and every `Fn` value it only reads.
///
/// Only the body check can tell a move (it takes the callee's receiver mode, the operand's
/// type and every consuming position) or a function value's call mode. Lowering must
/// capture exactly what the checker moved, or a value is released twice. So the checker
/// records the names here, on the literal, and lowering reads them: a field needs no key,
/// where a side table's `Span` key would collide across modules. A copy of the literal
/// shares the record, since the checker may walk a copy of the items lowering reads.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClosureCapture {
    /// The `move` keyword.
    pub is_move: bool,
    moved: Rc<RefCell<Vec<String>>>,
}

impl ClosureCapture {
    /// The capture of a literal written with or without `move`.
    pub fn new(is_move: bool) -> Self {
        Self {
            is_move,
            moved: Rc::default(),
        }
    }

    /// Record that the literal takes `name` by value.
    pub fn record_moved(&self, name: &str) {
        self.moved.borrow_mut().push(name.to_string());
    }

    /// Whether the literal takes `name` by value.
    pub fn by_value(&self, name: &str) -> bool {
        self.is_move || self.moved.borrow().iter().any(|moved| moved == name)
    }
}

/// One parameter of a closure literal: a binding name and an optional type
/// annotation. An unannotated parameter takes the type the expected function type
/// fixes at that position; where there is no expected type, semantic analysis
/// rejects it with a diagnostic asking for the annotation.
#[derive(Debug, Clone, PartialEq)]
pub struct ClosureParam {
    pub name: Identifier,
    pub ty: Option<crate::Type>,
    pub span: Span,
}

/// One arm of a `match` expression: one or more `|`-separated patterns, an
/// optional `if` guard, and a body expression. The arm fires when any pattern matches
/// and the guard (if present) evaluates `true`.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchArm {
    /// `|`-separated alternative patterns. Every alternative binds the same names at
    /// the same types, which semantic analysis enforces.
    pub patterns: Vec<Pattern>,
    pub guard: Option<Box<Expr>>,
    pub body: Box<Expr>,
    pub span: Span,
}

/// A `match` arm pattern. Any pattern nests inside a variant payload or an array.
#[derive(Debug, Clone, PartialEq)]
pub enum Pattern {
    /// `_`: matches anything, binds nothing.
    Wildcard(Span),
    /// A bare identifier: matches anything and binds the whole scrutinee to `name`.
    Binding(Identifier),
    /// A literal value pattern: `0`, `'a'`, `true`.
    Literal(Literal, Span),
    /// A range pattern `start..end` (exclusive) / `start..=end` (inclusive) over an
    /// ordered scalar (integer or `char`).
    Range {
        start: Literal,
        end: Literal,
        inclusive: bool,
        span: Span,
    },
    /// An enum variant pattern: `Color::Red`, `Shape::Circle { radius }`, `Maybe::Some(n)`.
    Enum {
        enum_name: Identifier,
        variant: Identifier,
        payload: EnumPatternPayload,
        span: Span,
    },
    /// A payload-carrying variant pattern written without its enum: `Some(n)`.
    ///
    /// Only writable for a variant an `import Enum::{Variant}` brought into scope;
    /// module resolution rewrites it into [`Pattern::Enum`] and rejects any that no
    /// import accounts for, so later passes never see one. A payload-*less* variant
    /// (`None`) is indistinguishable from a binding at parse time and arrives as
    /// [`Pattern::Binding`] instead, rewritten by the same table.
    UnqualifiedEnum {
        variant: Identifier,
        payload: EnumPatternPayload,
        span: Span,
    },
    /// `name @ pattern`: binds the whole value at this position when `pattern` matches it.
    At {
        name: Identifier,
        pattern: Box<Pattern>,
        span: Span,
    },
    /// An array pattern `[first, second, ..rest]` over an array or a borrowed slice.
    Array {
        elements: Vec<Pattern>,
        rest: Option<ArrayPatternRest>,
        span: Span,
    },
    /// A tuple pattern `(0, b)`, or `()` for the unit value when `elements` is empty.
    Tuple { elements: Vec<Pattern>, span: Span },
    /// A struct pattern `Point { x: 0, y }`. The parser cannot tell `Name { .. }` from a
    /// variant pattern, so it arrives as [`Pattern::UnqualifiedEnum`], and module
    /// resolution rewrites it to this when `name` is a declaration rather than a variant.
    /// Unlisted fields match anything.
    Struct {
        name: Identifier,
        fields: Vec<FieldPattern>,
        span: Span,
    },
}

/// The trailing `..` / `..name` of an array pattern.
#[derive(Debug, Clone, PartialEq)]
pub struct ArrayPatternRest {
    /// The name bound to the remainder; a bare `..` discards it.
    pub binding: Option<Identifier>,
    pub span: Span,
}

/// The payload sub-patterns of an enum-variant pattern, matching the variant's
/// construction form.
#[derive(Debug, Clone, PartialEq)]
pub enum EnumPatternPayload {
    /// No payload: `Color::Red`.
    Unit,
    /// Positional payload sub-patterns: `Maybe::Some(n)`, `Pair::Two(_, y)`.
    Tuple(Vec<Pattern>),
    /// Named-field payload sub-patterns: `Shape::Circle { radius }` (shorthand binds
    /// `radius`) or `Shape::Circle { radius: r }`.
    Struct(Vec<FieldPattern>),
}

/// One `field: sub_pattern` (or shorthand `field`) entry of a struct or struct-variant
/// pattern.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldPattern {
    pub field: Identifier,
    pub pattern: Pattern,
    pub span: Span,
}

impl Pattern {
    /// The source span of this pattern.
    pub fn span(&self) -> Span {
        match self {
            Pattern::Wildcard(span) => *span,
            Pattern::Binding(ident) => ident.span,
            Pattern::Literal(_, span) => *span,
            Pattern::Range { span, .. } => *span,
            Pattern::Enum { span, .. } => *span,
            Pattern::UnqualifiedEnum { span, .. } => *span,
            Pattern::At { span, .. } => *span,
            Pattern::Array { span, .. } => *span,
            Pattern::Tuple { span, .. } => *span,
            Pattern::Struct { span, .. } => *span,
        }
    }

    /// The names this pattern binds, in declaration order. A `_` wildcard and the
    /// literal/range forms bind nothing.
    pub fn binding_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        self.collect_binding_names(&mut names);
        names
    }

    fn collect_binding_names(&self, names: &mut Vec<String>) {
        match self {
            Pattern::Wildcard(_) | Pattern::Literal(_, _) | Pattern::Range { .. } => {}
            Pattern::Binding(ident) => names.push(ident.name.clone()),
            Pattern::At { name, pattern, .. } => {
                names.push(name.name.clone());
                pattern.collect_binding_names(names);
            }
            Pattern::Array { elements, rest, .. } => {
                for element in elements {
                    element.collect_binding_names(names);
                }
                if let Some(ident) = rest.as_ref().and_then(|r| r.binding.as_ref()) {
                    names.push(ident.name.clone());
                }
            }
            Pattern::Tuple { elements, .. } => {
                for element in elements {
                    element.collect_binding_names(names);
                }
            }
            Pattern::Struct { fields, .. } => {
                for field in fields {
                    field.pattern.collect_binding_names(names);
                }
            }
            Pattern::Enum { payload, .. } | Pattern::UnqualifiedEnum { payload, .. } => {
                match payload {
                    EnumPatternPayload::Unit => {}
                    EnumPatternPayload::Tuple(subs) => {
                        for sub in subs {
                            sub.collect_binding_names(names);
                        }
                    }
                    EnumPatternPayload::Struct(fields) => {
                        for field in fields {
                            field.pattern.collect_binding_names(names);
                        }
                    }
                }
            }
        }
    }
}

impl Expr {
    /// This expression with a bound method call replaced by the positional form the checker
    /// recorded for it (see [`CallLabels`]), so a reader that pairs arguments with
    /// parameters by position pairs the right ones. Any other expression is itself.
    pub fn resolved(&self) -> &Expr {
        match self {
            Expr::Call { arg_labels, .. } => match arg_labels.bound() {
                Some(bound) => bound.resolved(),
                None => self,
            },
            _ => self,
        }
    }

    /// Get the span of this expression
    pub fn span(&self) -> Span {
        match self {
            Expr::Literal(_, span) => *span,
            Expr::Identifier(ident) => ident.span,
            Expr::Binary { span, .. } => *span,
            Expr::Call { span, .. } => *span,
            Expr::Unary { span, .. } => *span,
            Expr::Paren(_, span) => *span,
            Expr::StructLiteral { span, .. } => *span,
            Expr::FieldAccess { span, .. } => *span,
            Expr::EnumStructLiteral { span, .. } => *span,
            Expr::Path { span, .. } => *span,
            Expr::Cast { span, .. } => *span,
            Expr::If { span, .. } => *span,
            Expr::Block { span, .. } => *span,
            Expr::Loop { span, .. } => *span,
            Expr::Unsafe { span, .. } => *span,
            Expr::Pool { span, .. } => *span,
            Expr::Reference { span, .. } => *span,
            Expr::Deref { span, .. } => *span,
            Expr::Range { span, .. } => *span,
            Expr::ArrayLiteral { span, .. } => *span,
            Expr::Index { span, .. } => *span,
            Expr::TensorIndex { span, .. } => *span,
            Expr::TupleLiteral { span, .. } => *span,
            Expr::TupleIndex { span, .. } => *span,
            Expr::ArrayRest { span, .. } => *span,
            Expr::Match { span, .. } => *span,
            Expr::Closure { span, .. } => *span,
            Expr::Instance { span, .. } => *span,
            Expr::Try { span, .. } => *span,
            Expr::InterpString { span, .. } => *span,
        }
    }
}

/// One axis of a tensor index `t[a0, a1, ...]`.
///
/// The three forms are positional syntax rather than three types of value: a range
/// and a bare `..` are not expressions anywhere a tensor index is not, so they are
/// spelled out here instead of riding inside an [`Expr`].
#[derive(Debug, Clone, PartialEq)]
pub enum TensorIndexArg {
    /// A single position along the axis, `t[i]`. The axis is dropped from the
    /// result, so an index naming every axis reads one element.
    Position(Expr),
    /// A sub-range of the axis, `t[a..b]` or `t[a..=b]`. The axis survives at the
    /// range's own extent.
    ///
    /// `reversed` is `t[(a..b).rev()]`: the same sub-range, its elements read back to
    /// front. Only the order changes, so the surviving extent is the range's either way.
    ///
    /// `step` is `t[(a..b).step(n)]`: every `n`th element of that walk, so the axis
    /// survives at the range's extent divided by `n`, rounded up.
    Range {
        start: Box<Expr>,
        end: Box<Expr>,
        inclusive: bool,
        reversed: bool,
        step: Option<Box<Expr>>,
        span: Span,
    },
    /// The whole axis, `t[..]`. The axis survives at its declared extent.
    FullAxis(Span),
}

impl TensorIndexArg {
    pub fn span(&self) -> Span {
        match self {
            TensorIndexArg::Position(expr) => expr.span(),
            TensorIndexArg::Range { span, .. } => *span,
            TensorIndexArg::FullAxis(span) => *span,
        }
    }
}

/// Binary operators
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    Modulo,
    Equal,
    NotEqual,
    Less,
    Greater,
    LessEqual,
    GreaterEqual,
    And,
    Or,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    /// Matrix multiplication `a @ b`. Not element-wise: it contracts the operands' inner
    /// axis, which is why it has a precedence of its own between `as` and `*`.
    MatMul,
    NullCoalesce,
}

/// Unary operators
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Negate,
    Not,
    BitNot,
}

impl BinaryOp {
    pub fn is_comparison(&self) -> bool {
        matches!(
            self,
            BinaryOp::Less
                | BinaryOp::Greater
                | BinaryOp::LessEqual
                | BinaryOp::GreaterEqual
                | BinaryOp::Equal
                | BinaryOp::NotEqual
        )
    }
}

impl fmt::Display for BinaryOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BinaryOp::Add => write!(f, "+"),
            BinaryOp::Subtract => write!(f, "-"),
            BinaryOp::Multiply => write!(f, "*"),
            BinaryOp::Divide => write!(f, "/"),
            BinaryOp::Modulo => write!(f, "%"),
            BinaryOp::Equal => write!(f, "=="),
            BinaryOp::NotEqual => write!(f, "!="),
            BinaryOp::Less => write!(f, "<"),
            BinaryOp::Greater => write!(f, ">"),
            BinaryOp::LessEqual => write!(f, "<="),
            BinaryOp::GreaterEqual => write!(f, ">="),
            BinaryOp::And => write!(f, "&&"),
            BinaryOp::Or => write!(f, "||"),
            BinaryOp::BitAnd => write!(f, "&"),
            BinaryOp::BitOr => write!(f, "|"),
            BinaryOp::BitXor => write!(f, "^"),
            BinaryOp::Shl => write!(f, "<<"),
            BinaryOp::MatMul => write!(f, "@"),
            BinaryOp::NullCoalesce => write!(f, "??"),
        }
    }
}

impl fmt::Display for UnaryOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UnaryOp::Negate => write!(f, "-"),
            UnaryOp::Not => write!(f, "!"),
            UnaryOp::BitNot => write!(f, "~"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ident(name: &str) -> Identifier {
        Identifier::new(name.to_string(), Span::new(0, 1))
    }

    #[test]
    fn binding_names_walk_nested_payloads_in_order() {
        // Pair::Two(Some(a), Shape::Circle { radius: r, center: _ })
        let span = Span::new(0, 1);
        let pattern = Pattern::Enum {
            enum_name: ident("Pair"),
            variant: ident("Two"),
            payload: EnumPatternPayload::Tuple(vec![
                Pattern::UnqualifiedEnum {
                    variant: ident("Some"),
                    payload: EnumPatternPayload::Tuple(vec![Pattern::Binding(ident("a"))]),
                    span,
                },
                Pattern::Enum {
                    enum_name: ident("Shape"),
                    variant: ident("Circle"),
                    payload: EnumPatternPayload::Struct(vec![
                        FieldPattern {
                            field: ident("radius"),
                            pattern: Pattern::Binding(ident("r")),
                            span,
                        },
                        FieldPattern {
                            field: ident("center"),
                            pattern: Pattern::Wildcard(span),
                            span,
                        },
                    ]),
                    span,
                },
            ]),
            span,
        };
        assert_eq!(pattern.binding_names(), vec!["a", "r"]);
    }
}
