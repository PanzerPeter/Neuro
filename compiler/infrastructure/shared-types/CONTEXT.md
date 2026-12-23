# shared-types

## Purpose
Provide the lightweight, zero-business-logic data structures used universally across compiler slices: source spans, identifiers, literal values, and format specifiers.

## Entry Point
- Type: Library (no entry function: pure data)
- Public types: `Span`, `SourceMap`, `SourceFile`, `Identifier`, `Literal`, `IntSuffix`, `FloatSuffix`, `FormatSpec`,
  `FormatAlign`, `FormatKind`
- Constants: `MAX_FORMAT_WIDTH`, `MAX_FORMAT_PRECISION`

## Shared Kernel
None. This is the lowest-level crate in the workspace.

## Notes
- **`SourceMap`** lays a program's files end to end in one offset space, one byte apart, so a
  `Span` alone names its file. A file's end-of-input offset belongs to it; the separating byte
  belongs to no file.
- **A literal's suffix is optional, and `None` vs `Some` is the inference contract.** `None`
  leaves the type to context; `Some` pins it. Half-precision floats always carry a suffix: they
  have no contextual default.
- **`Literal::Integer` holds an `i128`** because no narrower type spans both `u64::MAX` and the
  magnitude `9223372036854775808` that `i64::MIN` is written with. It is non-negative as parsed
  (`-1` is a negation over `1`), except where the parser folds a negation into a match-pattern
  literal.
- **`FormatSpec` is validated in two places**: the parser checks the written grammar, the type
  checker checks it against the value's type and the `MAX_FORMAT_*` ceilings.
