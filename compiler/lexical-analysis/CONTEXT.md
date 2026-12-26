# lexical-analysis

## Purpose
Transform raw Neuro source text into a validated token stream as the first stage of the compiler pipeline.

## Entry Point
- Type: Library function
- Input: `source: &str`
- Output: `Result<Vec<Token>, LexError>`, also exported as the alias `LexResult<Vec<Token>>`

`tokenize_at(source, base)` is the same tokenizer for the file that starts `base` bytes into a
program's offset space (`shared_types::SourceMap`): every span it returns, errors and
interpolation holes included, moves by `base`. The parser re-lexes a hole's text through it.

`LexError::span()` locates every variant, so the messages carry no position.

## Shared Kernel
- shared-types: `Span` for the byte range on every token, plus `IntSuffix` / `FloatSuffix`

## Notes
`TokenKind::Reserved` carries the words the language holds back (`async`, `extern`, `macro`, ...).
No parser rule consumes it. A word leaves the variant when its construct gets its own token.

`classify_error` exists because logos reports all unrecognised input as one generic error.

### Adding a pattern under logos 0.16
The matcher rejects unbounded greedy repetition over a dot-equivalent class (`.*`, `[^\n]*`).
Narrow the class first. Opt in with `allow_greedy = true` only when the run is provably bounded,
as `_LineComment` does. Lazy quantifiers are no alternative: `*?` parses but matches greedily.

### Declaration order and longest-match ties
Logos resolves overlaps by longest match, then by declaration order and explicit `priority`.
These depend on it and regress silently if reordered:
- `<<` is declared before `<`, and `|>` before `|`. `??` is one token, so `a ?? b` never lexes as
  two `?` propagations.
- Integer tokens carry a **magnitude** (`u64`), never a sign: `-1` is `Minus` then `Integer(1)`.
  That is what makes `9223372036854775808` lexable. What a magnitude means is the type checker's.
- Suffixed literals outrank the plain ones by `priority`, so `42i64` is one token.
  `split_float_suffix` tests `bf16` before `f16`, because `…bf16` also ends in `f16`.
- `'a'` is a char and `'a` a lifetime only because the char literal is the longer match.
- The float regex wins `0.1` in `t.0.1`, so `split_tuple_indices` splits a plain `digits.digits`
  float that directly follows a `.`. A float with an exponent or a separator there is left whole,
  and the parser reports it.

### Strings
- **One token variant covers plain and interpolated strings** (`StringValue::Plain` / `Interp`),
  because a logos callback picks a variant's payload, never the variant.
- Each hole is recorded with its **absolute** file span, so the parser's sub-parse reports at real
  columns. `hole_end` scans brace depth and steps over nested string and char literals, so holes
  nest to any depth.
- The string regex stops at the first unescaped `"`. When the content holds a `{`, `literal_end`
  finds the real end and the callback bumps the lexer to it.
- An ordinary literal, its holes included, ends on its line. Only a block string spans lines.
- `"""` is a bare `#[token]` whose callback scans the body itself: a regex ending in `"""` would
  run to the last `"""` in the file.
- `dedent_block_body` **drops characters from an indexed `(absolute_offset, char)` vector** rather
  than rebuilding a `String`, which keeps hole spans exact. The newlines after the opening
  delimiter and before the closing one are punctuation. Text on the opening line is exempt from
  the dedent check, a whitespace-only line normalizes to empty, and a trailing `\r` is dropped so
  CRLF and LF sources give identical values.

### Block comments nest
`/*` is a bare `#[token]` whose callback counts depth, since a regex cannot. It raises
`UnterminatedBlockComment` itself, which is why `classify_error` leaves a failure on `/*` alone.
A comment body is raw text: a `*/` inside a string literal within it still counts.

### Editor grammar sync
`neuro-language-toolkit/syntaxes/neuro.tmLanguage.json` re-describes this lexer for editors, and
`tests/tmlanguage_sync.rs` is the only link. It checks that every keyword is covered, that the
grammar invents none, and that declaration rules precede `#keywords` (and `#chars` precedes
`#lifetimes`): TextMate breaks ties by array position, not match length. It also holds the
extension's attribute completion list to `IMPLEMENTED_ATTRIBUTES` in `semantic-analysis`.

String bodies, escapes, holes, numeric shapes, `#types` and `#constants` are not checked and need
updating by hand. `tools/tmlanguage_scopes.mjs` shows what the grammar produces for a file. It
stays out of CI so the workspace keeps no Node dependency.

Three grammar rules are easy to break:
- the escape rule must match `\u{...}` and `\xNN` whole, or the interpolation rule reads the
  codepoint's brace as a hole;
- `#interpolation_body` includes `#triple_strings` and `#strings`, matching `hole_end`;
- `#block_comment` includes only itself, not `#comments`, or the line rule would consume the `*/`
  that closes it.
