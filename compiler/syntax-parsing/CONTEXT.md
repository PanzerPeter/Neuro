# syntax-parsing

## Purpose
Transform a Neuro token stream into a typed Abstract Syntax Tree for later compiler stages.

## Entry Point
- Type: Library function
- Input: `source: &str`
- Output: `Result<Vec<Item>, ParseError>`

`parse_at(source, base)` parses one file of a multi-file program at its base in the program's
offset space (`shared_types::SourceMap`), through `tokenize_at`, so every span in the items and
in an error names that file. `parse(source)` is `parse_at(source, 0)`.

`ParseError::span()` gives the range an error points at, `None` for `UnexpectedEof` and
`MaxDepthExceeded`, which have no token to point at. A wrapped `LexError` answers with its own.

`kind_passed_sizes(items: &mut [Item])` is the second pipeline entry point: the driver runs it
over the resolved program (see **Size parameters are decided here** below).

`parse_expr(source: &str) -> Result<Expr, ParseError>` is also public. It is not a second
pipeline entry point: no slice and no driver calls it. It exists so `tests/error_tests.rs`
can drive the Pratt parser over a bare expression and assert on the `ParseError` a fragment
produces, which `parse()` cannot express because every fragment would first have to be
wrapped in an item.

The crate also re-exports the `ast-types` node types (`Item`, `Expr`, `Stmt`, `Type` and the
rest) and the alias `ParseResult`, so a caller that only parses can name the tree it gets back
without a second dependency. The types stay owned by `ast-types`.

## Shared Kernel
- ast-types: owns the AST node definitions, so semantic-analysis and the backends consume the
  tree without depending on this slice
- shared-types: `Span`, `Identifier`, `Literal`, `FormatSpec` used throughout the grammar
- lexical-analysis: direct consumer; `parse()` calls `tokenize()` internally

The `lexical-analysis` dependency is deliberate intra-pipeline coupling, not a VSA violation:
syntax-parsing is the sole token-stream consumer, and externalising tokenisation would add an
unnecessary neuroc coordination step. The architecture test allowlists this pairing.

## Notes

### Standing obligation when adding a node
A Pratt parser plus two whole-program walkers means every new `Expr` / `Stmt` / `Type` variant
has three homes, and missing one fails silently rather than loudly:
1. the parser production itself;
2. `stmt_span` (for a `Stmt`), so diagnostics can point at it;
3. the alias-substitution walker in `parser/type_aliases.rs`, or an aliased type inside the new
   node never expands.

### An assignment target is classified, not predicted
`parse_stmt` does **not** look ahead over raw tokens to decide whether a statement is an
assignment. It parses an expression, and if an assignment operator follows, `place_from_expr`
classifies that expression as a `Place`. This works because the shapes that can be written to
are a subset of the shapes that can be read, so the classification is a match over nodes the
parser has already built.

The consequence worth knowing: adding a new assignable form means adding an arm to
`place_from_expr` and nothing else (`Expr::TupleIndex` became `Place::TupleIndex` that way). There is no lookahead table to keep in sync, and a form the
classifier does not know reports `ParseError::NotAPlace` naming what a place is, rather than
falling through to an expression statement that leaves `=` unconsumed.

### Parse-time desugars: what never reaches ast-types
These run before any other slice sees the tree, so downstream passes never learn the sugar
existed. **Compound assignment is not among them**: `place OP= rhs` is emitted as
`Stmt::Assign { place, op: Some(op), value }` unchanged, because the choice between
`place = place OP rhs` and an in-place `*Assign` update is type-directed and the parser has
no types.
- **Type aliases**: collected separately from `items`, then `expand_type_aliases`
  (`parser/type_aliases.rs`) resolves alias chains (rejecting cycles, duplicates, and built-in
  shadows) and substitutes every aliased annotation across items/statements/expressions,
  preserving the use-site span. An alias inside another alias's target (`type Pair = (Elem,
  Elem)`) is expanded too, by a memoized depth-first walk that reports a cycle through any
  type position (`type L = Vec<L>`) against an alias on the cycle. Scope is type-annotation
  positions only (var / const / param / return / field / cast / turbofish argument / impl type
  argument and `type Output = T` binding / const-parameter type / bound `<Assoc = T>` binding);
  an alias as a value constructor or path name is out of scope. A generic parameter shadows an
  alias of the same name inside the item that declares it. An
  unknown target hits the existing `UnknownTypeName` check downstream. A target that writes a
  named dynamic extent `?B` anywhere in it is `DynamicNameInAlias` at the declaration: expansion
  would bind that name at every use, where the type checker refuses names outside the positions
  the language lists. Anonymous `?` aliases are accepted.
- **Trait default methods**: `inject_trait_defaults` copies each trait's defaults into the
  `impl Trait for Type` blocks that omit them, never replacing a method the implementor wrote.
  It runs *before* `expand_type_aliases`, so injected bodies are alias-expanded too, and the
  trait's own default bodies are expanded as well, for the copies module resolution makes. A
  default whose own type parameters share a name with the impl's is left to module resolution,
  which copies it with those parameters renamed. Downstream
  passes therefore see trait methods as ordinary inherent methods. `PartialEq` and `Comparable`
  are lang-items with no declaration to copy from, so `inject_comparison_defaults` writes their
  provided methods itself: `ne` from `eq`, and `le`, `gt`, `ge` from `lt`, each cloning the
  signature of the required method the impl wrote, since `Rhs` varies by impl. Without that
  method nothing is written, and semantic analysis reports it missing. Injection covers one file's
  top level only: a trait and an impl in different modules, or inside `module` blocks, are matched
  by `module-resolution` once their names are canonical, since a bare trait name may mean another
  declaration there.
- **`Self` inside an `impl`**: `expand_self` (`parser/type_aliases.rs`) runs between default
  injection and alias expansion and treats `Self` as an alias scoped to one block. It reuses the
  alias walker: type positions take the whole target (`Cell<T>` for `impl<T> Cell<T>`), and the
  name positions an alias never touches (struct literal, `Self::member` path, struct-variant
  literal, `Self::Variant` pattern) take the target's name. Running after injection is what lets
  a trait default naming `Self` read as each implementor. `Self` reaches this pass as an ordinary
  name: `parse_type` and `parse_prefix` spell the keyword `Self`, and `parse_pattern` accepts only
  `Self::Variant`, since a bare `Self` there would read as a binding. A `Self` in a trait, or
  anywhere outside an `impl`, survives for the type checker.
- **Argument-position `impl Trait`**: `parse_function` rewrites each occurrence (including
  nested under `&`/`&mut`, arrays, and tuples) into a fresh anonymous generic parameter
  `__implN: Trait` appended to the function's `generics`. Static dispatch then reuses the
  existing monomorphization machinery unchanged, and each `impl Trait` parameter is
  independently inferred. Return-position `impl Trait` is deliberately **not** desugared: it is
  one concrete type chosen by the body, not a caller-inferred parameter, and is resolved by
  semantic-analysis.
- **Bindings**: `parse_var_decl` requires `= value` after a `val` / `mut` name and its optional
  `: T`. A binding is initialized where it is declared, so a missing initializer is
  `MissingInitializer` at the declaration; `Stmt::VarDecl`'s `init` is always `Some` from here.
- **Destructuring binds**: `parse_stmt_into` detects `val`/`mut` followed by a tuple `(`, array
  `[`, or struct `Name {` pattern and routes to `parse_destructure_bind`, which binds the RHS to
  a `__destructure_N` temp and expands one projection per leaf through a parse-local
  `DestructurePattern` (supporting `_` wildcards and nesting). A struct field is a shorthand
  binding or `field: pattern`, and a closing `..` is accepted; each becomes a `FieldAccess`
  projection. A place right-hand side (`p`, `p.f`, `p.0`) gets no temp: each leaf projects from the place
  itself, so a leaf moves only its own part and one that takes a `Copy` part leaves the value
  usable, as a `match` arm does. A pattern that rebinds the place's root name keeps the temp. Array elements become `Index` binds. A head the destructuring grammar refuses
  (`P { x: 0, y }`, a literal inside) is read again as a `val-else` before its error is reported. A trailing rest expands to
  `Expr::ArrayRest { exact: false }`, and a rest-less array pattern adds a discarded
  `ArrayRest { exact: true }` as an arity assertion.
- **Struct literal shorthand and functional update**: a field with no `: value` desugars to
  `field: field`; a trailing `..expr` sets `StructLiteral.base` and ends the field list.
- **The pipeline operator**: `value |> target` becomes the call `target` already
  stands for, so `|>` reaches no other stage and needs no AST node. `apply_stage`
  (`parser/expr_infix.rs`) builds it: an `Identifier`, `Path` or `FieldAccess` target becomes
  the call written with it, an `Expr::Instance` the call carrying its turbofish, and a closure
  literal a call of the literal in place. Any other target is `ParseError::NotAPipelineTarget`,
  which keeps `x |> f(a)` a diagnostic about `|>` rather than a type error about calling a
  non-callable further down.

- **The composition operator**: `f >> g` becomes the closure `|$compose| g(f($compose))`
  (`ast_types::COMPOSE_PARAM`), each stage applied by `apply_stage`. A composition operand is
  applied by substituting into its body, so a chain stays one closure, and a composition applied
  where it is written (`(f >> g)(x)` via `finish_call`, `x |> f >> g` via `pipe_into`) is just
  the nested calls. The body evaluates each stage per call, which matches a composition's own
  semantics for every spelling but two, both refused here: a bound method on a non-place
  receiver (`ComposeReceiverNotAPlace`) and a `move` closure (`ComposeMoveClosure`). Any other
  non-function-value operand is `NotAComposeOperand`, which makes `1 >> 2` a diagnostic about
  composition rather than a stray comparison.
- **Instances**: a turbofish with no `(` after it is `Expr::Instance`, the generic named as a
  value.
- **`if val` and `while val`** (`parser/conditionals.rs`): `if val P = e { A } else { B }`
  becomes `match e { P => { A }, _ => { B } }`, so both take every pattern a `match` arm does
  and reuse its move, borrow and exhaustiveness rules. An `else if val` link makes the rest of
  the chain the `_` arm (or the `else` of the plain `if` before it), nested through `nested()`
  so a long chain hits the depth limit instead of the stack. A chain with no final `else` is
  unit, as an `if` is: each branch whose last statement is a value gets an empty-block tail, or
  the `match` arms would have to agree. A chain with an `else` that is not its block's tail is a
  statement whose value is unused, so `parse_block` gives each of its branches the same tail,
  through `else if val` links and the plain `if` chains around them (`discard_if_val_value`):
  its branches may then differ in type, as a plain `if` statement's may. A block nothing reads
  (a loop body, the body of a function or method with no return type) is read by
  `parse_unit_block`, which gives its tail chain the same treatment. The parser keeps the
  spans of the `match`es it built for `if val` (`if_val_matches`) to tell them from a `match`
  the user wrote, whose arms still agree. `while val P = e { B }` becomes
  `while (true) { match e { P => { B }, _ => break } }`: a `while` so `break` still carries no
  value, and `(true)` because the bare literal is what `prefer_loop_over_while_true` flags.

`newtype` is the deliberate counter-example: unlike a `type` alias it is a distinct nominal type,
so it stays an `Item::Newtype`. Construction `Name(value)` reuses the call parse and `.0` reuses
the tuple-index parse, so it needs no expression grammar of its own.

### Ambiguities the grammar resolves, and how
- **Struct literal vs. block body.** `Parser` carries `no_struct_lit: bool`, raised while parsing
  a guarded header (an `if`/`else if`/`while` condition, a `for` iterable, a `match` scrutinee, a
  match-arm guard, a `where`-clause value predicate) so `Identifier { ... }` does not consume the
  `{` opening the body block (Rust's strategy). Two scoped helpers own the flag and nothing else
  assigns it: `guarded_header` raises it, `inside_delimiters` lifts it for `( ... )` and `[ ... ]`
  (grouping, tuple literals, call and turbofish argument lists, array literals, index brackets),
  where a `{` cannot be a body block. Both restore the previous value on the error path too, so
  nesting composes: `if check(Point { x: 1 }) && flag { }` reads the literal inside the argument
  list and the trailing brace as the body.
- **A statement or an item ends at a newline, its block's `}`, or end of input.** `parse_stmt_into`
  and the item loop check what follows (`expect_line_end`), so `struct A {} struct B {}` is an
  error and `val x = 5 6` is an `UnexpectedToken` rather than a binding of `5` followed by a
  stray statement `6`; a malformed literal the lexer splits (`0b102`) is caught the same way. A
  newline already consumed counts, because an `if` with no `else` skips the line break while
  looking for one. An `if` in *expression* position skips newlines after a block only when an
  `else` follows (`skip_newlines_before_else`), so the boundary rule below still applies to the
  line after it.
- **`&&` in a type or prefix position is two borrows.** The lexer emits one logical-and token;
  `parse_reference_type_tail` and the prefix arm split it (`split_amp_amp`, one byte of span
  each), so `&&i32` and `&&a` read as `& &i32` and `& &a`.
- **Statement boundaries.** `parse_expr_inner` treats a newline followed by `(`, `[`, `*`, `-`,
  `&`, `|` or `@` as a statement boundary: each can also begin an expression. `-`, `&` and `|`
  joined the set with BUG-069, before which a tail `-x` folded into the line above as a
  subtraction. The boundary applies only at `delimiter_depth` 0: `inside_delimiters` raises the
  depth, so inside an unclosed `(` or `[` every line continues, and `at_statement_level` resets it
  for a block's statements and a match arm, where a newline ends a statement again even inside a
  call's argument list. `@` is there because it spells both the matmul operator and the opening
  of an attribute: without it a module `const`'s initializer reads the `@derive` on the next line
  as a matrix product against `derive(Debug)`. The rule is that **the line that ENDED decides**: a continuing line ends
  with an operator, a comma, or an opening delimiter, all of which arrive here with no pending
  newline. Consulting the *following* token instead inverted it: `val a = f()` followed by a line
  `(2 + 3)` parsed as `f()(2 + 3)`, and a following `[1, 2]` as an index, both of which
  type-checked with a callable on the left. A leading `.` still continues, since it cannot start a
  statement.
- **A trailing comma needs a line break before the closing delimiter.** `parse_program` ends with
  `refuse_one_line_trailing_comma`, a scan of the token stream for a comma that `)`, `]` or `}`
  directly follows (`OneLineTrailingComma`), so every list keeps the rule whatever loop parsed it.
  Parameter lists, generic
  parameter lists, closure parameters, call arguments and array literals ask
  `trailing_comma_before(close)` after each `,`: it accepts the comma as the list's last token
  only when a newline separated it from the delimiter, so `f(a, b,)` on one line is still an
  error, reported by whatever parses the next element.
- **`@` (matmul) sits at `Precedence::Product`** with `*` `/` `%`: Appendix B row 4, as in PEP
  465, so a mix groups left to right (`a * b @ c` is `(a * b) @ c`), and looser than `as` so
  `a @ b as f32` casts the right operand. It is an ordinary left-associative infix in `is_binary_op` /
  `token_to_binary_op`; attributes are read by `parse_attributes` at item level only, so the
  statement-boundary rule above is the whole of the disambiguation.
- **Associated types are two productions, not one.** `parse_trait_def` reads a bare `type Name`
  into `TraitDef.assoc_types` and rejects `type Name = T` there, while `parse_impl_def` reads
  exactly the binding form into `ImplDef.assoc_types`: a trait that could supply a default
  would let an impl skip the binding the conformance check exists to demand. In type position
  `parse_type` folds the `Self::Name` form into a `Type::Named` whose name carries the
  qualifier, and a bare `Self` into a `Type::Named` spelled `Self`.
- **`dyn` bindings.** After `dyn Trait`, `parse_type` reads the same `<Assoc = T, ...>` list a
  bound takes (`parse_assoc_bindings`) into `Type::DynTrait`'s `assoc_bindings`. Whether every
  associated type is bound is the checker's question.
- **Array type vs. slice type.** `[T; N]` and `[T]` share their opening bracket, so `parse_type`
  parses the element type first and then looks at what follows: a `]` closes an unsized
  `Type::Slice`, anything else must be the `;` of a sized `Type::Array`. Whether the slice is
  legal where it was written is not decided here: semantic analysis rejects one outside a
  reference, exactly as it does for a bare `dyn Trait`.
- **Function type modes.** `mut (T) -> U` and `once (T) -> U` set `Type::Function`'s `mode`.
  `once` is no keyword: `function_mode_prefix` reads it (and `mut`) as a mode only when `(`
  follows, a place no type named `once` could stand, so `once` stays an ordinary name. A tuple
  type after the mode is an error.
- **Shape argument vs. array/slice type argument.** `Tensor<f32, [2, 3]>` takes a shape where
  a type would go, and so does a type with a shape parameter (`Layer<[2, 3]>`) or a turbofish
  (`f::<[2, 3]>()`), all sharing the opening bracket with `Box<[T; N]>` / `Box<[T]>`.
  `shape_argument_ahead` decides on the tokens after `[`: an integer, a `?`, a `..`, an
  immediate `]`, or a name followed by `,` or `:` can never open a type, so a shape needs no
  backtracking. `parse_generic_type_args` takes a `symbolic_extents` flag (set under `Tensor`)
  and returns `(args, Option<ShapeArg>, close_span)`: under `Tensor` the shape fills the
  tensor's slot and `build_tensor_type` turns it plus one type argument into `Type::Tensor`;
  elsewhere a shape is a `GenericArg::Shape`. `bare_shape_param` reads `Tensor<T, S>`, a bare
  name in the shape's place, as the one-entry shape `[..S]`. `Tensor` is a prelude name, not a
  keyword, so the parser only claims it once a shape appears: a module declaring its own
  generic `Tensor<T>` keeps parsing as `Type::Generic`. A path ending in `::Tensor`
  (`std::prelude::Tensor<f32, S>`) reads its shape the same way but stays a `Type::Generic`
  with the shape as a `GenericArg::Shape`, so module resolution can check where the path lands
  before it becomes a tensor type. A shape with no element type, or with a
  second type argument, is `ParseError::TensorTypeArity`. A shape is a list of
  `TensorDim { name, extent }`: the extent is a non-negative integer literal
  (`TensorExtent::Literal`), an extent parameter's name (`TensorExtent::Param`), a constant
  expression over those (`TensorExtent::Expr`), a `..S` splice
  (`TensorExtent::Splice`, which takes no dimension name), or `?` (`TensorExtent::Dynamic`),
  and the optional name is the `batch:` of a named dimension, which a `?` axis may carry like
  any other. A lone identifier-led `[N]` is ambiguous with the slice type `[T]`, so it is read
  as a shape only under the name `Tensor`: everywhere else `Foo<[T]>` parses as it always did,
  and the checker reads a slice of an extent name as that shape.
- **An extent expression has its own grammar.** `parser/extent_exprs.rs` reads a shape entry
  that starts with a literal, a name or `(` as `+ -` over `* / %` over operands, where an
  operand is a literal, a name, a parenthesized sum or a shape parameter's `S.count()` (built as
  the `Expr::Call` the body would parse). Nothing else is an operand, so a call or a comparison
  in a shape is a parse error and the shape stays a type. A result that is a lone literal or name
  is `Literal` / `Param`, so one extent has one spelling. `rekind_size_params` reads every name
  an expression uses as an extent use, and a counted one as a shape use.
- **A dimension name is decided by the colon after it.** `[N]` names the extent and `[batch: N]`
  names the axis, so `parse_dimension_name` looks one token past the identifier and claims the
  name only when a `:` follows. Nothing else distinguishes the two spellings, and the
  distinction matters downstream: `rekind_shape_params` collects extents only, so an axis name
  never becomes a generic parameter.
- **Methods take a parameter list and a `where` clause.** `parse_method_def` reads `<...>`
  after the method name with the function parser's `parse_generic_params`, then `where`,
  `desugar_impl_trait_params` and `rekind_shape_params`, so a method's own parameters, an
  argument-position `impl Trait` among them, reach the checker as a function's do.
  `parse_trait_method_def` does the same, looking for `where` past the newline because a
  required method has no `{` to end its header, and `inject_trait_defaults` copies all three
  fields into the impl. An impl method's parameters shadow a `type` alias of the same name, as a
  function's do.
- **Size parameters are decided here.** A bare name used as an array length or a tensor
  extent is a size parameter, so `rekind_size_params` (`parser/size_params.rs`) rewrites every
  bound-less `GenericParamKind::Type` that a function or method signature, a struct's fields or
  an enum's payloads use that way into `GenericParamKind::Extent`, and one they splice into a
  tensor shape (`Tensor<T, S>`, `[..S, N]`) into `GenericParamKind::Shape`; a name used both
  ways is a shape, and the checker refuses the extent use. This is the same shape of
  rewrite `desugar_impl_trait_params` does, and for the same reason: one representation reaches
  every later pass. A parameter carrying trait bounds is left alone (a bound names a type), and
  so is a written `const` one, which the checker then refuses in the size position.
  An `impl` header, a signature or a field passing a name to a type declared elsewhere
  (`impl<S> Layer<S>`, `func f<N>(r: &Ring<N>)`) is settled by `kind_passed_sizes` from that
  declaration's kinds: `parse_program` runs it over the file, skipping a name the
  file declares twice, and `neuroc` runs it again over the resolved program, where every name is
  canonical and a type from another module is in reach. That run also re-kinds each
  declaration's own sizes again, since resolution turns a tensor written through an alias
  (`T<f32, [N]>`, parsed as a slice) into a `Type::Tensor` only then. An identifier-led `[...]`
  whose name is followed by `,`, `:`, an arithmetic operator or `.` is a shape under any name,
  since no type continues that way (`T<f32, [N + 1]>`).
- **Tensor constructor turbofish.** `Tensor::<f32, [3, 3]>::zeros()` is the one turbofish that
  qualifies a *type* rather than a callee, so `parse_tensor_qualified_call` handles it in the
  identifier-primary arm instead of the general infix `::` arm (which still requires a `(`
  right after the `>`). It reuses `parse_generic_type_args` / `build_tensor_type` and emits an
  ordinary `Expr::Call` on an `Expr::Path { Tensor, ctor }` whose single `type_args` entry is
  the assembled `Type::Tensor`: no AST node of its own, because a turbofish already carries
  exactly that. The parser claims the form on the name `Tensor` followed by `::<`, bare or as
  the last segment of a path (`std::prelude::Tensor::<f32, [2]>::zeros()`), whose qualifier
  becomes the `Path`'s type name. Any other name whose turbofish is followed by `::`
  (`turbofish_qualifies_type`) is an alias of `Tensor`, no other type taking one, and a shapeless
  one is `ParseError::TypeTurbofish`, which points at the function's turbofish. A turbofish
  with no shape in it is `ParseError::TensorTypeArity`. The shape-free spelling
  `Tensor::scalar(v)` stays a plain `Path` call, resolved against the annotation by semantic
  analysis, which is what keeps a program's own `Tensor` type working.
- **Index bracket: one form or two.** `object[...]` holds either the single index an array,
  `Vec`, or `HashMap` takes, or the per-axis tensor index a tensor takes. `parse_index_arguments`
  (`parser/expr_index.rs`) parses the comma-separated contents and decides on shape alone, with
  no types: one plain expression stays `Expr::Index`, and a list, a range, or a bare `..`
  becomes `Expr::TensorIndex`. That works because no other indexable type accepts any of the
  three, so an array written `xs[0..2]` is a type error naming `.slice(a..b)` rather than a
  parse ambiguity. A bare `..` opening an argument is unambiguous by position: no range,
  spread, or rest binding can start one. A range inside one layer of parentheses is peeled, so
  `t[(0..3)]` names the same axis range as `t[0..3]`.
- **Prefix vs. infix `&` and `*`.** Purely parser position: prefix `&` is a borrow
  (`Expr::Reference`, operand at `Precedence::Unary`), infix `&` is `BinaryOp::BitAnd`; prefix
  `*` is `Expr::Deref`, infix `*` is multiply. A leading `*` in statement position is a deref
  expression statement, or a `Place::Deref` when an assignment operator follows.
- **`as` is both a cast and an import rename.** An import reads it as a rename marker only when
  an identifier follows; a cast keeps its meaning.
- **`val-else` vs. a plain binding or a destructure.** `starts_val_else` fires on an `Identifier`
  followed by `ColonColon` or `LeftParen` after the keyword. That two-token marker is unambiguous
  because a binding name is only ever followed by `:`, `=`, or a newline, and a payload therefore
  makes the reading certain. It is checked *ahead of* `starts_destructure_pattern`, so
  `val Point { x, y } = p` still desugars as a struct destructure while
  `val Shape::Circle { r } = s else { ... }` parses as a `val-else`. A `val Name {` stays a struct
  destructure and a payload-less `val None = ...` stays a binding, both because a bare `None`
  pattern is ambiguous until module resolution. The `|name|` after `else` is a dedicated
  production, not a closure literal. An optional `: TYPE` between the pattern and `=` is the
  scrutinee's annotation (`ValElse.ty`), and the alias rewrite expands it like any annotation.
  `val [first, ..] = s else { ... }` opens as a destructure;
  `parse_destructure_bind` reparses it from the pattern as a `val-else` when an `else` follows.
- **`.enumerate()` in a `for` head is grammar, not a method call.** `parse_for_stmt` reads the
  head as one loop variable or the pair `(index, value)`, then strips a trailing `.enumerate()`
  off the iterable into `Stmt::ForRange`/`ForEach`'s `index` field. It cannot be left as an
  expression for semantic analysis to resolve: a range has no value form to be the receiver of a
  method, and there is no iterator type for one to return. `.enumerate()` without a pair head is
  `PairHeadWithoutPair`; a pair over a range is `PairWithoutEnumerate`, a range yielding integers.
- **A pair head over any other iterable destructures the item.** `bind_pair_item` binds the item
  whole under a `__destructure_N` name and opens the body with `val a = item.0` / `val b = item.1`
  (a `_` binds nothing), the same expansion `val (a, b) = e` gets. `Stmt::ForEach::pair` marks
  the loop so the checker can name a non-pair item once (`PairHeadOverNonPair`): only the type
  says whether the item is a two-element tuple, as a map entry is.
  `(0..n).enumerate()` must be parenthesised: `..` binds looser than a call, so the parenthesised
  range is unwrapped here into the range loop's bounds, and `for i in (0..n)` follows from the
  same unwrap.
- **`.char_indices()` is the second pair-yielding head.** It is left in the tree rather than
  stripped (it names an intrinsic on a `string` receiver, so the passes downstream resolve it)
  and all the parser decides is arity: `is_char_indices_head` makes a pair head legal over one,
  and mandatory (`PairHeadWithoutPair` names the head that produced the error). A head wearing one
  takes no `.enumerate()` and no adapters, since it already binds a position and an adapter would
  desynchronise the offsets from the scalars actually yielded; either is
  `CharIndicesHeadDecorated`.
- **`.map(f)` / `.filter(p)` in a `for` head are grammar too.** `strip_adapters` peels the whole
  chain outside-in (an outermost `.enumerate()` first, then any number of `.map` / `.filter`
  calls) and reverses it into source order on `Stmt::ForRange`/`ForEach`'s `adapters` field. Each
  takes exactly one argument (`LoopAdapterArity` otherwise). `.enumerate()` is recognised only at
  the outermost position: it yields pairs, so nothing beneath one could be handed a single element.
- **`.rev()` on a range literal is a head form, and the innermost one.** `strip_rev` peels it
  beneath the whole adapter chain into `Stmt::ForRange`'s `reversed` field, and
  `index_argument_from` (`expr_index.rs`) peels the same call off an index axis into
  `TensorIndexArg::Range`'s. On any other receiver it stays a method call: a `Range` value has a
  `.rev()` of its own, and the type checker names the range and `.iter()` spellings on a receiver that has
  none. `AdapterTakesNoArguments` covers `.rev(x)` on a literal and `.enumerate(x)` alike.
- **`.step(n)` sits directly above `.rev()`.** `strip_step` peels it off a range literal, reversed
  or not, before `strip_rev` runs, into `Stmt::ForRange`'s `step`, and `expr_index.rs` does the
  same for `TensorIndexArg::Range`. It takes one argument (`StepArity`). Any other receiver keeps
  the call, so `(a..b).step(n).rev()` is a `.rev()` on a `Step` value, which the checker refuses:
  the language defines only the other order, and the two walk different values.
  The cost of resolving them here is the same one `.enumerate()` pays (a user type with its own
  one-argument `.map` method cannot be a bare `for` head), and it buys the adapters over ranges and
  arrays, neither of which is an `Iterator` impl with a method to call.
- **`@no_prelude` vs. an attribute list.** `parse_item_list` checks for the marker *before*
  reading attributes, because an attribute list is claimed by the declaration that follows it and
  this marker has none. It is accepted only as the first thing in a file (not after a
  declaration, and not inside a `module { }` block, which is not a file), reported as
  `ParseError::MisplacedNoPrelude`. An attribute list may precede a `func`, a `struct` or a
  `const` (whose `ConstDef.attributes` carries it); before anything else it is a parse error.
- **Nested generics close cleanly.** `>` closes an argument list one token at a time; nested
  `Foo<Bar<T>>` lexes as two separate `>` tokens, never a `>>`. The `::<` turbofish check wins at
  every step, so `f::<i32>(x)` and `math::helper::<i32>(x)` both parse.
- **A valueless `return`/`break` may end at a comma.** A match arm body and a `??` fallback
  both go through `parse_expr_or_exit`, which dispatches `Return`/`Break`/`Continue` to
  `parse_stmt` and wraps the result in `Expr::Block`: exactly the node a braced arm already
  produced, so nothing downstream sees a new shape. A `Comma` therefore
  has to end a valueless `return`/`break`, which is safe because a comma cannot begin an
  expression (BUG-012).

### Items
`parse_program` delegates to `parse_item_list`, which runs to end of input at file level and to
the closing brace inside a `module Name { ... }` block, so a block body is parsed by the same code
as the file around it and blocks nest for free. Type-alias declarations from every nesting level
are collected into one list and expanded in a single pass, which is what makes an alias declared
beside a block still read inside it.

`export` is consumed between the attributes and the item keyword (the position `pub` takes in
Rust, so `@derive(Copy)` still reads as attached to the declaration) and per field inside
`parse_struct_def`, since an exported struct may keep a field to itself. It is rejected on an
`impl` block (which declares no name) and on a `type` alias (expanded at parse time, so nothing of
it survives to reach another module), both through `ParseError::ExportNotAllowed`. On a `module`
block it sets `ModuleDef.exported`. Nothing here *enforces* visibility: the parser records what
was written.

`parse_attributes` collects `@name` / `@name(arg, label: value, ...)` ahead of every `func`
(free and impl methods) and `struct`. An identifier followed by `:` is a label and its value any
expression (`parse_expr`), the same test a call's argument list uses; a bare identifier is a
positional argument. Any attribute name is accepted, so a future `@gpu` needs no grammar churn;
semantics live in semantic-analysis. An attribute preceding neither is rejected
(`UnexpectedToken`).

`parse_import` (`parser/item_imports.rs`) reads all five surface forms into one `Item::Import`: an
optional leading `./` or one or more `../` (`ImportDef.relative`, `ImportDef.parents`), a
`::`-separated path, then an optional `{a, b as c}` list or a trailing `as` alias.

`parse_impl_def` accepts both inherent `impl TypeName { … }` and trait `impl TraitName for
TypeName { … }` (a `for` after the first identifier selects the trait form). Its body loop takes
associated-type bindings `type Name = Type` alongside methods, collected into
`ImplDef.assoc_types`, which is how an operator-trait impl declares its `type Output = T`. Each
method goes through `parse_method_def`, which calls `try_parse_self_param` to detect
`&self` / `&mut self` / `self` before the parameter list.

`parse_trait_def` reads an optional `: A + B` supertrait list through `parse_trait_bounds`, then
method signatures via `parse_trait_method_def`: a `{` after the return type opens a default-method
body, otherwise the method is required and ends at the newline.

### Parameters and call arguments
One `parse_parameter_list` serves `parse_function`, `parse_method_def`, and
`parse_trait_method_def`. It accepts the external-label forms: a second identifier before the `:`
is the internal name, making the first the call-site label, and a first identifier of `_`
suppresses the call-site name entirely. Two parameters answering to one call-site name is
`ParseError::DuplicateParameterLabel`, because a named argument must identify exactly one
parameter. Sharing the loop is also what gave methods and trait methods the duplicate-name check
that only free functions had.

`parse_call_arguments` returns the argument expressions plus a **parallel label list**, reading
`ident :` at the start of an argument as a label (`::` is one token, so a qualified path cannot be
mistaken for one) and clearing the list when nothing was named. The parser records what was
written and resolves nothing: matching a label to a parameter needs the callee, which is
`argument-binding`'s job.

### Expressions
- **Paths.** When `parse_prefix` sees `Identifier` `::`, it produces `Expr::Path`. A path may
  carry more than two segments now that modules exist (`utils::io::read`): the loop folds
  everything ahead of the final segment into one qualifier identifier whose `name` holds the `::`
  separators, and `parse_type` does the same for a qualified type annotation. `consume_path_name`
  folds a qualified trait or type name the same way in an `impl` header, a bound, and an `impl` /
  `dyn` type, and `parse_enum_pattern` folds every segment before the variant into the enum name
  (`shapes::Shape::Circle`). No AST node changed: `module-resolution` splits the qualifier again
  and rewrites the whole path to the canonical name of the declaration it reaches. A qualified
  struct-variant-shaped literal with a `..base` is a struct literal from the start, since a variant
  takes no base.
- **Closures.** A leading `|` / `||` / `move` in prefix position parses as a closure literal.
  Parameters take an optional `: T`; an optional `-> R` follows; the body is a brace block or a
  single expression at `Precedence::Lowest`, so it stops at a `,`, `)`, or newline. `parse_type`
  reads a parenthesized type list followed by `->` as `Type::Function` (zero or more params),
  keeping the tuple form for a list with no arrow: none or two and more. `()` is the unit type and
  the unit value, and `-> ()` reads as no return type. A one-element tuple literal `(x,)` is
  `OneElementTuple`: there is no one-element tuple, so the value is written as itself.
- **Match.** `parse_match_expr` parses the scrutinee with struct literals suppressed, then arms of
  the form `pattern ('|' pattern)* ('if' guard)? '=>' body`. `parse_pattern` reads
  wildcard / binding / `name @ pattern` / literal (a plain string included) / range / array /
  tuple / `E::V` variant patterns with `(tuple)` or `{ named, .. }` payloads. A tuple pattern
  has zero (`()`, the unit value) or at least two elements: `(p)` and `(p,)` are refused, since
  patterns have no grouping parentheses; `parse_array_match_pattern` keeps a rest last, as the
  destructuring form does, and `|` stays at the arm, so it never nests. A leading `-` on a numeric literal and the `..` / `..=` range forms are handled in
  `parse_pattern_literal`. A bare identifier followed by `(` or `{` becomes
  `Pattern::UnqualifiedEnum`, sharing the payload parser with the qualified form; module
  resolution turns `Name { .. }` into a struct pattern when `Name` is not a variant.
  `Self { .. }` is a `Pattern::Struct` from the start, its name renamed with every other
  `Self`. A bare
  `None` stays `Pattern::Binding`, since nothing at parse time tells the two apart.
- **String interpolation.** `parser/interpolation.rs` turns the lexer's text/hole chunks into
  `Expr::InterpString`: each hole's raw source is re-lexed, its token spans shifted onto absolute
  file coordinates, and parsed by a nested `Parser` at `Precedence::Lowest`, so a hole may hold a
  call, a struct literal, or an `if`, and any diagnostic inside it points at the real file column.
  Anything after the expression must be `:` plus a specifier, which is read from the **raw text**
  rather than tokens (`.2`, `08d`, `<10` are not well-formed token sequences) and parsed into a
  `FormatSpec`. Errors: `EmptyInterpolationHole`, `InvalidFormatSpec`, and
  `InterpolationInPattern`: an interpolated literal is not a constant, so it cannot be a pattern.
- **Loops and labels.** A label takes the lifetime spelling, so it arrives as the lexer's
  `Lifetime` token and the stored name drops the quote. A statement opening with one goes to
  `parse_labeled_loop`, which requires `:` and then `for`, `while` or `loop`; in expression
  position only `'name: loop` is accepted, since only a `loop` yields a value. Labels keep no
  scope in the parser: `parse_optional_loop_label` takes a same-line `Lifetime` after `break` /
  `continue` with no newline skip, so a line-final `break` is never labeled, and any other token
  after `break` begins its value. Whether the label names an enclosing loop is semantic
  analysis' question. `ident : <for|while|loop>`, the label without its quote, is
  `UnquotedLoopLabel`, which shows the quoted spelling. `parse_loop_stmt` returns
  `Stmt::Expr(Expr::Loop { .. })`.

- **Pool blocks.** `parse_pool_expr` reads `pool` then an optional label then a brace block,
  producing `Expr::Pool`. The label follows the keyword instead of preceding it the way a loop
  label does, and is a bare identifier: a loop label is a jump target `break` names, so it is
  introduced where a jump can see it and carries the quote that tells it from a value, while a
  pool label is quoted only in a diagnostic and nothing names it. A `pool`
  in statement position needs no case in `parse_stmt`: it falls through to expression parsing, as
  `unsafe` does.

### Nesting limit
`Parser::nested` is the one depth counter: `parse_expr`, `parse_stmt_into`, `parse_type`,
`parse_pattern`, the destructure `parse_pattern_element` and a `module` block's item list each
enter it, and nesting past 256 levels of them combined is `ParseError::MaxDepthExceeded`. Each
recurses on its own, so a limit on expressions alone let `if` nesting, `Vec<Vec<...>>` or
`Some(Some(...))` overflow the stack. A new recursive production goes through it too.

### Spans of block-bodied constructs
A function, method, trait method, `if`, `while`, `for` and `loop` span ends at the token
consumed last (`Parser::previous_span`), which after a body is its closing `}`; ending at the
last statement left a diagnostic one brace short and an empty body covering the keyword only.

### Precedence table facts worth knowing
The comparisons `< > <= >= == !=` share one level (`Precedence::Comparison`), and `|`, `^`, `&`
sit above it (Appendix B rows 8 to 11), so `x & 3 == 2` is `(x & 3) == 2` and `a == b < c`
reads as the chain `(a == b) < c` that semantic analysis rejects.

`?` maps to `Precedence::Call`: postfix, binding as tightly as a call or index, so `f(x)? + 1`
adds to the unwrapped payload and `parse(s)?.field` reads a field of it. No new level was needed.
`??` sits at `Precedence::NullCoalesce`, between `Lowest` and `LogicalOr`, and gets its
right-to-left associativity by recursing on the right operand at `Precedence::Lowest`. `..` /
`..=` sit at `Precedence::Range`, below `??`; `parse_for` parses its range start bound at
`Precedence::Range` so the loop's own separator is not swallowed. Indexing `a[i]` is at call
precedence. `|>` sits at `Precedence::Pipeline`, below `Range` and so below every other
binary operator (Appendix B row 17): the whole expression on its left is what gets piped.
Its target is parsed at `Precedence::Pipeline` too, which is where left-associativity comes
from: a following `|>` ends the target and re-enters the loop with the call as its new left.
The multi-line chain form puts the newline *before* the operator, and needs nothing
extra: `|>` is not one of the four tokens the statement-boundary rule breaks on.
`>>` sits one level tighter at `Precedence::Compose` (Appendix B row 16), which is what makes
`x |> f >> g` apply the composition to `x` rather than compose `x |> f` with `g`. It is **not a
token**: `at_compose` recognizes two `>` whose spans touch, and `infix_precedence` exists solely
to offer that pair's precedence where only a single token's kind is in hand. Lexing `>>` would
have made `Vec<Vec<i32>>` end in one token every generic-closing site had to split, and two
adjacent `>` cost nothing, because right shift is the `.shr(n)` method and no comparison has `>`
as the first token of its right operand.

### Generics
`parse_generic_params` returns `(Vec<GenericParam>, Vec<Identifier>)`: a leading `Lifetime`
token in a `<...>` list is collected into a separate `lifetimes` vector, kept apart from
type/const generics because a lifetime does not monomorphize, with a duplicate-lifetime check.
It also accepts `const N: T` (setting `GenericParamKind::Const`). Bounds after `:` are
`+`-separated `TraitBound`s (`parse_trait_bounds`, shared with `where` and supertrait lists), each
an optionally-constrained trait name: `parse_trait_bound`
reads the name then `parse_assoc_bindings`, which takes the `<Assoc = T, ...>` form and rejects
a positional argument, since a trait's own generic parameters are not bindable in a bound.
`parse_where_clause` folds trait
bounds into the matching parameter and collects value predicates. `parse_type`'s reference branch
parses an optional lifetime after `&` and before `mut` (`&'a T` / `&'a mut T`).

Every item that declares lifetimes (function, method, struct, enum, `impl`) pushes them onto
`Parser::lifetime_scope` in `parse_generic_params` and truncates it back when the item ends, so
a method sees its impl's lifetimes and the next item sees none. A lifetime argument in a type
application (`View<'a>`, `Pick<'a, i32>`, the impl header's `S<'a>`) is consumed by
`lifetime_arg`: `'_` always passes, any other name must be in that scope or the parse fails
with `UndeclaredLifetime`, and one after a type argument is `LifetimeAfterTypeArgument`. The
arguments are kept (`Type::Generic::lifetimes`, `ImplDef::type_lifetimes`) for the checker to
count against the declaration; an application of lifetimes only is a `Type::Generic` with no
`args`, which every later pass reads as the named type. A type alias given lifetimes
(`V<'a>` for `type V = View`) hands them to its target. A parse error ends the parse, so a scope an early return leaves behind is never
read.

`Type::Generic`'s span covers its **closing `>`**: `parse_generic_type_args` returns the closing
token's span alongside the arguments. When it ended at the last argument instead, every
diagnostic pointing at a generic type application underlined one byte short.
