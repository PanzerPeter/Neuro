// Operator precedence definitions for Pratt parsing

/// Operator precedence for Pratt parsing
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Precedence {
    Lowest,
    Pipeline,     // |>, looser than every other binary operator
    Compose,      // >>, looser than range, tighter than |>
    Range,        // .. ..=, looser than ??, tighter than >>
    NullCoalesce, // ??, looser than ||, tighter than range
    LogicalOr,    // ||
    LogicalAnd,   // &&
    Comparison,   // < > <= >= == != (one level, no chaining)
    BitwiseOr,    // | (bitwise operators bind tighter than comparison)
    BitwiseXor,   // ^
    BitwiseAnd,   // &
    Shift,        // <<
    Sum,          // + -
    Product,      // * / % @ (left-associative, as in PEP 465)
    Cast,         // as
    Unary,        // - ! ~
    Call,         // function calls
    FieldAccess,  // . (member access, binds tighter than call)
}
