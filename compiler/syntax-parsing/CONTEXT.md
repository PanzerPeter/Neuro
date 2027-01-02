# syntax-parsing

## Purpose
Transform a Neuro token stream into a typed Abstract Syntax Tree for later compiler stages.

## Entry Point
- Type: Library function
- Input: `source: &str`
- Output: `Result<Vec<Item>, ParseError>`

- `parse_at(source, base)` parses one file at its base in the program's offset space
  (`shared_types::SourceMap`), so every span names that file. `parse(source)` is
  `parse_at(source, 0)`.
- `kind_passed_sizes(items: &mut [Item])` is the second pipeline entry point: the driver runs it
  over the resolved program (see **Size parameters** below).
- `parse_expr(source)` is public for `tests/error_tests.rs` only, which asserts on the error a bare
  fragment produces.
- `ParseError::span()` is `None` for `UnexpectedEof` and `MaxDepthExceeded`.

The crate re-exports the `ast-types` nodes, so a caller that only parses needs one dependency.

## Shared Kernel
- ast-types: owns the AST node definitions
- shared-types: `Span`, `Identifier`, `Literal`, `FormatSpec` used throughout the grammar
- lexical-analysis: direct consumer; `parse()` calls `tokenize()` internally. The one allowlisted
  cross-slice dependency: this slice is the only token consumer

## Notes

### Standing obligation when adding a node
A new `Expr` / `Stmt` / `Type` variant has three homes, and missing one fails silently:
1. the parser production;
2. `stmt_span` (for a `Stmt`);
3. the alias-substitution walker in `parser/type_aliases.rs`, or an aliased type inside the node
   never expands.

A new recursive production enters `Parser::nested`, the one depth counter (256 levels combined).

### An assignment target is classified, not predicted
`parse_stmt` parses an expression and, if an assignment operator follows, `place_from_expr`
classifies it as a `Place`. A new assignable form is one new arm there. An unknown form is
`ParseError::NotAPlace`.

### Parse-time desugars
Downstream passes never learn these forms existed. The passes run in this order: trait defaults,
`Self`, type aliases.
- **Trait default methods.** `inject_trait_defaults` copies a trait's defaults into the impls that
  omit them, within one file's top level. `module-resolution` handles every other pairing,
  including a default whose type parameters clash with the impl's. `PartialEq` and `Comparable`
  have no declaration to copy from, so `inject_comparison_defaults` writes `ne` from `eq` and
  `le` / `gt` / `ge` from `lt`, cloning the signature the impl wrote.
- **`Self` inside an `impl`** (`expand_self`) is an alias scoped to one block. It runs after
  injection, so a default naming `Self` reads as each implementor. Outside an `impl` it survives
  for the type checker.
- **Type aliases** (`expand_type_aliases`) are expanded in type positions only, keeping the
  use-site span. A generic parameter shadows an alias of the same name. An alias target holding a
  named dynamic extent `?B` is `DynamicNameInAlias`, because expansion would bind the name at every
  use.
- **Argument-position `impl Trait`** becomes an anonymous generic `__implN: Trait`. Return position
  is not desugared: the body chooses that type.
- **Destructuring** expands to one projection per leaf from a `__destructure_N` temporary. A place
  on the right (`p`, `p.f`) gets no temporary, so a leaf moves only its own part, unless the
  pattern rebinds the place's root name. A rest-less array pattern adds a discarded
  `ArrayRest { exact: true }` as an arity check. A head this grammar refuses is read again as a
  `val-else` before its error is reported.
- **`|>` and `>>`.** `apply_stage` turns `value |> target` into the call the target stands for; any
  target it cannot is `NotAPipelineTarget`. `f >> g` becomes one closure over `COMPOSE_PARAM`, and
  a composition applied in place is the nested calls. Its stages are evaluated per call, so the two
  operands where that would be observable are refused (`ComposeReceiverNotAPlace`,
  `ComposeMoveClosure`).
- **`if val` / `while val`** (`parser/conditionals.rs`) become a `match`, and
  `while (true) { match ... }`. The `(true)` avoids the `prefer_loop_over_while_true` lint. An
  `if val` whose value is unused may have branches of different types, so its branches get an
  empty-block tail (`discard_if_val_value`, `parse_unit_block`). `if_val_matches` records which
  `match`es the parser built, so a user's own is not touched.

- **Bare `self` in a borrowing method** is parsed as `&self` or `&mut self`, as the method declares
  (`Parser::self_borrow`). A position that names the receiver's place takes the borrow back off with
  `receiver_place`: `.`, `[`, a call, the operand of `&`, a scrutinee, an assignment target. A new
  such position must do so too. The added borrow's span equals its operand's, which no written `&`
  has, and the checker and lowering recognize it by that to reborrow as a parameter asks.

**Not desugared:** `place OP= rhs`, because the choice is type-directed, and `newtype`, which is a
distinct nominal type.

### Ambiguities the grammar resolves
**Statements and lines**
- **Newline before `(` `[` `*` `-` `&` `|` `@` ends the statement.** Each can begin an expression
  (`@` an attribute). The line that ended decides: a continuing one ends with an operator, a comma
  or an open delimiter. A leading `.` continues. Inside an unclosed `(` or `[` every line
  continues; `at_statement_level` resets that for a block's statements and a match arm.
- **`expect_line_end`**: a statement or item ends at a newline, its block's `}` or end of input.
- **Trailing commas** need a line break before the closing delimiter. `parse_program` scans the
  token stream once for violations; list loops ask `trailing_comma_before(close)`.
- **A valueless `return` / `break` may end at a comma**, since a match arm and a `??` fallback
  accept them through `parse_expr_or_exit`.

**Braces**
- **`no_struct_lit`** is raised while parsing a guarded header, so `Name {` opens the body. Only
  `guarded_header` (raises) and `inside_delimiters` (lifts, for `(` and `[`) assign it, and both
  restore it on the error path.

**Operators**
- `&&` in type or prefix position is split into two borrows (`split_amp_amp`).
- `>>` is **not a token**: `at_compose` recognizes two touching `>`, so nested generics close
  without splitting anything. Right shift is `.shr(n)`.
- `as` renames in an import only when an identifier follows.

**Brackets in types**
- `[T]` and `[T; N]` part at the `;`. Whether a slice is legal there is the checker's question.
- `shape_argument_ahead` decides shape or type on the tokens after `[`: an integer, `?`, `..`, an
  immediate `]`, or a name followed by `,` `:` `.` or an arithmetic operator is a shape. A lone
  `[N]` is a shape only under the name `Tensor`; elsewhere it parses as a slice and later passes
  re-read it.
- `Tensor` is a prelude name, not a keyword. The parser claims it only once a shape appears, so a
  program's own `Tensor<T>` stays a `Type::Generic`. A path ending in `::Tensor` also stays one,
  for module resolution to check.
- `[N]` is an extent and `[batch: N]` names an axis: the colon decides, so an axis name never
  becomes a generic parameter.
- Extent expressions have their own grammar (`parser/extent_exprs.rs`). A lone literal or name
  collapses to `Literal` / `Param`, so one extent has one spelling.
- `mut (T) -> U` and `once (T) -> U`: `once` is a mode only before `(` and otherwise an ordinary
  name.

**Turbofish**
- `Tensor::<f32, [3]>::zeros()` is the only turbofish that qualifies a type
  (`parse_tensor_qualified_call`). It becomes a plain `Call` whose one `type_args` entry is the
  `Type::Tensor`. Another name in that shape is taken as an alias of `Tensor`. One with no `(`
  after it is `Expr::Instance`.

**Index brackets**
- One plain expression is `Expr::Index`; a list, a range or `..` is `Expr::TensorIndex`. No other
  indexable type accepts those.

**`val` heads**
- `starts_val_else` fires on `Name::` or `Name(` and is checked ahead of the destructure test.
  `val Name {` stays a destructure and `val None =` a binding. `val [first, ..] = s else { }` opens
  as a destructure and is reparsed when the `else` appears.

**`for` heads**
- `.enumerate()`, `.map(f)`, `.filter(p)`, `.step(n)` and `.rev()` are grammar here, because a range
  or an array has no iterator type to call them on. They are peeled outside-in: `.enumerate()`
  outermost only, then adapters, then `.step`, then `.rev`. The last two only on a range literal; on
  any other receiver they stay method calls. The cost: a user type with its own one-argument
  `.map` cannot be a bare `for` head.
- A pair head over anything but `.enumerate()` or `.char_indices()` binds the item whole and opens
  the body with two projections (`bind_pair_item`).
- `.char_indices()` stays in the tree. Its head must be a pair and takes no other adapter, which
  would desynchronise the offsets from the scalars.
- `(0..n).enumerate()` needs the parentheses: `..` binds looser than a call.

**`@no_prelude`** is checked before attributes, since an attribute list belongs to the declaration
after it. It is legal only as the first thing in a file.

### Size parameters
A bare name used as an array length or tensor extent is a size parameter. `rekind_size_params`
(`parser/size_params.rs`) turns such an unbounded `Type` parameter into `Extent`, or `Shape` when it
is spliced into a shape; a name used both ways is a shape, and the checker refuses the extent use.
Parameters with bounds and written `const` ones are left alone.

A name only passed on to another type (`impl<S> Layer<S>`) is settled by `kind_passed_sizes` from
that type's declaration. It runs per file, and again over the resolved program, where names are
canonical and aliased tensors have become `Type::Tensor`. `loss::Grad<N>` is settled from the `@grad`
function's own parameters, since the struct is only declared after parsing. A method's needs a second
pass: it lists the block's parameters too, and the first pass is what gives those their kinds.

### Items
- `parse_item_list` serves both a file and a `module { }` block. Aliases from every nesting level
  go into one list.
- `export` sits between the attributes and the keyword. It is rejected on an `impl` and a `type`
  alias. The parser records visibility and enforces nothing.
- Any attribute name is accepted; semantic analysis owns their meaning.
- A trait's `type Name = T` is rejected: a default would let an impl skip the binding the
  conformance check demands.
- One `parse_parameter_list` serves functions, methods and trait methods, so a rule added there
  reaches all three. `parse_call_arguments` returns labels parallel to the arguments and resolves
  nothing.

### Expressions
- **Paths** fold every segment but the last into one qualifier name holding `::`;
  `module-resolution` splits it again.
- **`()`** is the unit type and value. There is no one-element tuple.
- **Patterns** have no grouping parentheses, `|` never nests, and an array rest comes last.
- **Interpolation holes** are re-lexed at their absolute offset and parsed by a nested `Parser`.
  The format specifier is read from raw text, because `08d` is not a token sequence.
- **Loop labels** arrive as `Lifetime` tokens. After `break` or `continue` a label must be on the
  same line. A pool label is a bare identifier, since nothing jumps to it.
- **Spans of block-bodied constructs** end at `Parser::previous_span`, the closing `}`. A
  `Type::Generic` span covers its closing `>`.

### Precedence facts worth knowing
- All comparisons share one level, below `|` `^` `&`: `x & 3 == 2` is `(x & 3) == 2`.
- `@` sits with `*`, looser than `as`. `?` binds like a call. `??` is right-associative, between
  `Lowest` and `LogicalOr`. `..` sits below `??`.
- `|>` is below every other binary operator and `>>` one level tighter, so `x |> f >> g` applies the
  composition to `x`.

### Lifetimes in generics
Lifetimes go into a vector apart from `generics`, because they do not monomorphize.
`Parser::lifetime_scope` holds the names in scope and is truncated when an item ends; a name outside
it is `UndeclaredLifetime`. Written lifetime arguments are kept for the checker to count. A bound
takes only `<Assoc = T>` bindings: a trait's own parameters cannot be bound there.
