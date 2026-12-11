use super::super::*;
use super::*;

#[test]
fn string_len_resolves_to_u64() {
    let mut checker = TypeChecker::new();

    // "hello".len()
    let expr = Expr::Call {
        func: Box::new(Expr::FieldAccess {
            object: Box::new(Expr::Literal(
                Literal::String("hello".to_string()),
                Span::new(0, 7),
            )),
            field: make_ident("len"),
            span: Span::new(0, 11),
        }),
        arg_labels: Default::default(),
        type_args: Vec::new(),
        args: vec![],
        span: Span::new(0, 13),
    };

    let ty = checker.check_expr(&expr, None);
    assert_eq!(ty, Some(Type::U64));
    assert!(
        !checker.has_errors(),
        "string.len() should type-check cleanly, got: {:?}",
        checker.into_errors()
    );
}

#[test]
fn string_len_with_argument_rejected() {
    let mut checker = TypeChecker::new();

    // "hello".len(1): len takes no arguments
    let expr = Expr::Call {
        func: Box::new(Expr::FieldAccess {
            object: Box::new(Expr::Literal(
                Literal::String("hello".to_string()),
                Span::new(0, 7),
            )),
            field: make_ident("len"),
            span: Span::new(0, 11),
        }),
        arg_labels: Default::default(),
        type_args: Vec::new(),
        args: vec![Expr::Literal(Literal::Integer(1, None), Span::new(12, 13))],
        span: Span::new(0, 14),
    };

    checker.check_expr(&expr, None);
    assert!(checker.has_errors());
    let errors = checker.into_errors();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::ArgumentCountMismatch { .. })),
        "Expected ArgumentCountMismatch, got: {:?}",
        errors
    );
}

#[test]
fn string_clone_resolves_to_string() {
    let mut checker = TypeChecker::new();

    // "hello".clone()
    let expr = Expr::Call {
        func: Box::new(Expr::FieldAccess {
            object: Box::new(Expr::Literal(
                Literal::String("hello".to_string()),
                Span::new(0, 7),
            )),
            field: make_ident("clone"),
            span: Span::new(0, 13),
        }),
        arg_labels: Default::default(),
        type_args: Vec::new(),
        args: vec![],
        span: Span::new(0, 15),
    };

    let ty = checker.check_expr(&expr, None);
    assert_eq!(ty, Some(Type::String));
    assert!(
        !checker.has_errors(),
        "string.clone() should type-check cleanly, got: {:?}",
        checker.into_errors()
    );
}

#[test]
fn string_clone_with_argument_rejected() {
    let mut checker = TypeChecker::new();

    // "hello".clone(1): clone takes no arguments
    let expr = Expr::Call {
        func: Box::new(Expr::FieldAccess {
            object: Box::new(Expr::Literal(
                Literal::String("hello".to_string()),
                Span::new(0, 7),
            )),
            field: make_ident("clone"),
            span: Span::new(0, 13),
        }),
        arg_labels: Default::default(),
        type_args: Vec::new(),
        args: vec![Expr::Literal(Literal::Integer(1, None), Span::new(14, 15))],
        span: Span::new(0, 16),
    };

    checker.check_expr(&expr, None);
    assert!(checker.has_errors());
    let errors = checker.into_errors();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::ArgumentCountMismatch { .. })),
        "Expected ArgumentCountMismatch, got: {:?}",
        errors
    );
}

#[test]
fn string_slice_resolves_to_string_reference() {
    let mut checker = TypeChecker::new();

    // "hello".slice(0..3)
    let expr = Expr::Call {
        func: Box::new(Expr::FieldAccess {
            object: Box::new(Expr::Literal(
                Literal::String("hello".to_string()),
                Span::new(0, 7),
            )),
            field: make_ident("slice"),
            span: Span::new(0, 13),
        }),
        arg_labels: Default::default(),
        type_args: Vec::new(),
        args: vec![Expr::Range {
            start: Box::new(Expr::Literal(Literal::Integer(0, None), Span::new(14, 15))),
            end: Box::new(Expr::Literal(Literal::Integer(3, None), Span::new(17, 18))),
            inclusive: false,
            span: Span::new(14, 18),
        }],
        span: Span::new(0, 19),
    };

    let ty = checker.check_expr(&expr, None);
    assert_eq!(
        ty,
        Some(Type::Reference {
            inner: Box::new(Type::String),
            mutable: false,
        })
    );
    assert!(
        !checker.has_errors(),
        "string.slice(range) should type-check cleanly, got: {:?}",
        checker.into_errors()
    );
}

#[test]
fn string_slice_without_range_is_rejected() {
    let mut checker = TypeChecker::new();

    // "hello".slice(3): the argument must be a range, not a bare integer
    let expr = Expr::Call {
        func: Box::new(Expr::FieldAccess {
            object: Box::new(Expr::Literal(
                Literal::String("hello".to_string()),
                Span::new(0, 7),
            )),
            field: make_ident("slice"),
            span: Span::new(0, 13),
        }),
        arg_labels: Default::default(),
        type_args: Vec::new(),
        args: vec![Expr::Literal(Literal::Integer(3, None), Span::new(14, 15))],
        span: Span::new(0, 16),
    };

    checker.check_expr(&expr, None);
    let errors = checker.into_errors();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::SliceExpectsRange { .. })),
        "Expected SliceExpectsRange, got: {:?}",
        errors
    );
}

/// `.char_slice(range)` shares `.slice`'s type contract exactly: one range in, a
/// borrowed `&string` out. The two differ only in the unit their indices count, which
/// is settled in the backend and invisible to the type checker.
#[test]
fn char_slice_resolves_to_a_string_reference() {
    let mut checker = TypeChecker::new();

    // "hello".char_slice(0..3)
    let expr = Expr::Call {
        func: Box::new(Expr::FieldAccess {
            object: Box::new(Expr::Literal(
                Literal::String("hello".to_string()),
                Span::new(0, 7),
            )),
            field: make_ident("char_slice"),
            span: Span::new(0, 18),
        }),
        arg_labels: Default::default(),
        type_args: Vec::new(),
        args: vec![Expr::Range {
            start: Box::new(Expr::Literal(Literal::Integer(0, None), Span::new(19, 20))),
            end: Box::new(Expr::Literal(Literal::Integer(3, None), Span::new(22, 23))),
            inclusive: false,
            span: Span::new(19, 23),
        }],
        span: Span::new(0, 24),
    };

    let ty = checker.check_expr(&expr, None);
    assert_eq!(
        ty,
        Some(Type::Reference {
            inner: Box::new(Type::String),
            mutable: false,
        })
    );
    assert!(
        !checker.has_errors(),
        "string.char_slice(range) should type-check cleanly, got: {:?}",
        checker.into_errors()
    );
}

#[test]
fn char_slice_without_range_is_rejected() {
    let mut checker = TypeChecker::new();

    // "hello".char_slice(3): the argument must be a range, not a bare integer
    let expr = Expr::Call {
        func: Box::new(Expr::FieldAccess {
            object: Box::new(Expr::Literal(
                Literal::String("hello".to_string()),
                Span::new(0, 7),
            )),
            field: make_ident("char_slice"),
            span: Span::new(0, 18),
        }),
        arg_labels: Default::default(),
        type_args: Vec::new(),
        args: vec![Expr::Literal(Literal::Integer(3, None), Span::new(19, 20))],
        span: Span::new(0, 21),
    };

    checker.check_expr(&expr, None);
    let errors = checker.into_errors();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::SliceExpectsRange { .. })),
        "Expected SliceExpectsRange, got: {:?}",
        errors
    );
}

/// A range value is the prelude's `Range`, which a bare checker does not declare.
#[test]
fn range_value_without_the_prelude_range_is_rejected() {
    let mut checker = TypeChecker::new();

    let expr = Expr::Range {
        start: Box::new(Expr::Literal(Literal::Integer(0, None), Span::new(0, 1))),
        end: Box::new(Expr::Literal(Literal::Integer(5, None), Span::new(3, 4))),
        inclusive: false,
        span: Span::new(0, 4),
    };

    checker.check_expr(&expr, None);
    let errors = checker.into_errors();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::RangeNotAllowed { .. })),
        "Expected RangeNotAllowed, got: {:?}",
        errors
    );
}

/// `string + string` type-checks to `string` (concatenation), distinct from
/// the numeric arithmetic path.
#[test]
fn string_concat_yields_string() {
    let mut checker = TypeChecker::new();

    let concat = Expr::Binary {
        left: Box::new(Expr::Literal(
            Literal::String("foo".to_string()),
            Span::new(0, 5),
        )),
        op: BinaryOp::Add,
        right: Box::new(Expr::Literal(
            Literal::String("bar".to_string()),
            Span::new(8, 13),
        )),
        span: Span::new(0, 13),
    };

    let ty = checker.check_expr(&concat, None);
    assert_eq!(ty, Some(Type::String));
    assert!(!checker.has_errors(), "got: {:?}", checker.into_errors());
}

/// Only `+` joins strings; `string - string` is an invalid-operator error.
#[test]
fn string_subtract_is_rejected() {
    let mut checker = TypeChecker::new();

    let sub = Expr::Binary {
        left: Box::new(Expr::Literal(
            Literal::String("foo".to_string()),
            Span::new(0, 5),
        )),
        op: BinaryOp::Subtract,
        right: Box::new(Expr::Literal(
            Literal::String("bar".to_string()),
            Span::new(8, 13),
        )),
        span: Span::new(0, 13),
    };

    let ty = checker.check_expr(&sub, None);
    assert_eq!(ty, Some(Type::Unknown));
    assert!(
        checker
            .into_errors()
            .iter()
            .any(|e| matches!(e, TypeError::InvalidBinaryOperator { .. }))
    );
}

/// Mixing a string with a non-string under `+` is rejected (no silent coercion).
#[test]
fn string_plus_integer_is_rejected() {
    let mut checker = TypeChecker::new();

    let mixed = Expr::Binary {
        left: Box::new(Expr::Literal(
            Literal::String("foo".to_string()),
            Span::new(0, 5),
        )),
        op: BinaryOp::Add,
        right: Box::new(Expr::Literal(Literal::Integer(1, None), Span::new(8, 9))),
        span: Span::new(0, 9),
    };

    let ty = checker.check_expr(&mixed, None);
    assert_eq!(ty, Some(Type::Unknown));
    assert!(
        checker
            .into_errors()
            .iter()
            .any(|e| matches!(e, TypeError::InvalidBinaryOperator { .. }))
    );
}

/// A string literal takes `&string` from its context, and only that reference type.
#[test]
fn string_literal_takes_a_shared_string_reference_from_context() {
    let lit = Expr::Literal(Literal::String("text".to_string()), Span::new(0, 6));
    let view = Type::Reference {
        inner: Box::new(Type::String),
        mutable: false,
    };
    let exclusive = Type::Reference {
        inner: Box::new(Type::String),
        mutable: true,
    };
    let mut checker = TypeChecker::new();
    assert_eq!(checker.check_expr(&lit, Some(&view)), Some(view));
    assert_eq!(
        checker.check_expr(&lit, Some(&exclusive)),
        Some(Type::String)
    );
    assert_eq!(checker.check_expr(&lit, None), Some(Type::String));
    assert!(!checker.has_errors());
}
