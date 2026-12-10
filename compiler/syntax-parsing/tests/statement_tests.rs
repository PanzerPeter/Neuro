// Statement parsing tests

use syntax_parsing::{BinaryOp, Expr, Item, Place, Stmt, parse};

/// Count the statements the first function body desugars to.
fn first_fn_body_len(source: &str) -> usize {
    let items = parse(source).expect("parse failed");
    for item in &items {
        if let Item::Function(func) = item {
            return func.body.len();
        }
    }
    panic!("no function found");
}

#[test]
fn test_tuple_destructure_desugars_to_temp_plus_bindings() {
    // `val (a, b) = e` expands to a temp binding plus one bind per leaf, so
    // three statements here. A `_` wildcard binds nothing. A place is projected
    // directly, with no temp.
    let three = r#"
        func test() {
            val (a, b) = pair()
        }
    "#;
    // temp + a + b = 3
    assert_eq!(first_fn_body_len(three), 3);

    let wildcard = r#"
        func test() {
            val (_, keep, _) = triple()
        }
    "#;
    // temp + keep = 2 (the two `_` leaves bind nothing)
    assert_eq!(first_fn_body_len(wildcard), 2);

    let place = r#"
        func test() {
            val (a, b) = pair.inner
        }
    "#;
    assert_eq!(first_fn_body_len(place), 2);

    // A pattern that rebinds the place's own name keeps the temp, so the second
    // projection does not read the new binding.
    let shadow = r#"
        func test() {
            val (pair, b) = pair
        }
    "#;
    assert_eq!(first_fn_body_len(shadow), 3);
}

#[test]
fn test_struct_destructure_desugars_to_temp_plus_field_binds() {
    // `val Point { x, y } = p` expands to a temp binding plus one field bind
    // per name: temp + x + y = 3 statements.
    let source = r#"
        func test() {
            val Point { x, y } = p()
        }
    "#;
    assert_eq!(first_fn_body_len(source), 3);
}

#[test]
fn test_array_destructure_with_rest_desugars() {
    // `val [a, b, ..rest] = arr` → temp + a + b + rest bind = 4 statements.
    let with_rest = r#"
        func test() {
            val [a, b, ..rest] = arr()
        }
    "#;
    assert_eq!(first_fn_body_len(with_rest), 4);

    // A rest-less pattern adds a discarded arity-assert statement:
    // temp + a + b + arity-assert = 4.
    let exact = r#"
        func test() {
            val [a, b] = arr()
        }
    "#;
    assert_eq!(first_fn_body_len(exact), 4);

    // A bare `..` binds nothing but keeps a bounds-assert statement:
    // temp + a + bounds-assert = 3.
    let bare_rest = r#"
        func test() {
            val [a, ..] = arr()
        }
    "#;
    assert_eq!(first_fn_body_len(bare_rest), 3);
}

#[test]
fn test_array_destructure_rejects_elements_after_rest() {
    let source = r#"
        func test() {
            val [a, ..rest, b] = arr
        }
    "#;
    let err = parse(source)
        .expect_err("an element after a `..` rest pattern must be a parse error")
        .to_string();
    assert!(
        err.contains("no elements after a `..` rest pattern"),
        "{err}"
    );
}

#[test]
fn test_array_destructure_rejects_two_rests() {
    let source = r#"
        func test() {
            val [a, .., ..] = arr
        }
    "#;
    let err = parse(source)
        .expect_err("more than one `..` rest pattern must be a parse error")
        .to_string();
    assert!(err.contains("at most one `..` rest pattern"), "{err}");
}

#[test]
fn test_tuple_destructure_temp_is_a_var_decl() {
    let source = r#"
        func test() {
            val (a, b) = pair
        }
    "#;
    let items = parse(source).expect("parse failed");
    let Item::Function(func) = &items[0] else {
        panic!("expected function");
    };
    assert!(
        matches!(func.body.first(), Some(Stmt::VarDecl { .. })),
        "first desugared statement should be the temp VarDecl"
    );
}

#[test]
fn test_parse_val_declaration_with_type_and_init() {
    let source = r#"
        func test() {
            val x: i32 = 42
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_val_declaration_with_init_no_type() {
    let source = r#"
        func test() {
            val x = 42
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn regression_val_with_type_and_no_initializer_is_refused() {
    let source = r#"
        func test() {
            val x: i32
        }
    "#;
    let result = parse(source);
    assert!(
        matches!(
            result,
            Err(syntax_parsing::ParseError::MissingInitializer { .. })
        ),
        "a binding with no initializer must be refused: {result:?}"
    );
}

#[test]
fn regression_val_with_no_type_and_no_initializer_is_refused() {
    let source = r#"
        func test() {
            val x
        }
    "#;
    let result = parse(source);
    assert!(
        matches!(
            result,
            Err(syntax_parsing::ParseError::MissingInitializer { .. })
        ),
        "a binding with no initializer must be refused: {result:?}"
    );
}

#[test]
fn test_parse_mut_declaration() {
    let source = r#"
        func test() {
            mut counter: i32 = 0
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_assignment_statement() {
    let source = r#"
        func test() {
            mut x: i32 = 0
            x = 42
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_assignment_with_expression() {
    let source = r#"
        func test() {
            mut x: i32 = 0
            x = 2 + 3 * 4
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_return_with_value() {
    let source = r#"
        func test() -> i32 {
            return 42
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_return_without_value() {
    let source = r#"
        func test() {
            return
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_return_with_expression() {
    let source = r#"
        func test() -> i32 {
            return 2 + 3
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_if_statement() {
    let source = r#"
        func test() {
            if true {
                val x = 1
            }
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_if_else_statement() {
    let source = r#"
        func test() {
            if true {
                val x = 1
            } else {
                val x = 2
            }
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_if_else_if_statement() {
    let source = r#"
        func test() {
            if x < 0 {
                val sign = -1
            } else if x > 0 {
                val sign = 1
            } else {
                val sign = 0
            }
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_multiple_else_if() {
    let source = r#"
        func test() {
            if x == 1 {
                val a = 1
            } else if x == 2 {
                val a = 2
            } else if x == 3 {
                val a = 3
            } else {
                val a = 0
            }
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_nested_if_statements() {
    let source = r#"
        func test() {
            if x > 0 {
                if y > 0 {
                    val result = 1
                }
            }
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_while_statement() {
    let source = r#"
        func test() {
            mut x: i32 = 0
            while x < 10 {
                x = x + 1
            }
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_nested_while_in_if() {
    let source = r#"
        func test() {
            mut x: i32 = 0
            if true {
                while x < 3 {
                    x = x + 1
                }
            }
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_loop_statement() {
    let source = r#"
        func test() {
            mut x: i32 = 0
            loop {
                x = x + 1
                if x > 5 {
                    break
                }
            }
        }
    "#;
    let items = parse(source).expect("loop statement should parse");
    let ast_types::Item::Function(func) = &items[0] else {
        panic!("expected a function item");
    };
    assert!(
        matches!(
            func.body.get(1),
            Some(ast_types::Stmt::Expr(ast_types::Expr::Loop { .. }))
        ),
        "second statement should be a Stmt::Loop, got {:?}",
        func.body.get(1)
    );
}

#[test]
fn test_parse_for_range_statement() {
    let source = r#"
        func test() {
            for i in 0..10 {
                val x = i
            }
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_expression_statement() {
    let source = r#"
        func test() {
            foo()
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_multiple_statements() {
    let source = r#"
        func test() {
            val x = 1
            val y = 2
            val z = x + y
            return z
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_statements_with_newlines() {
    let source = r#"
        func test() {

            val x = 1


            val y = 2

            return x + y
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_complex_if_condition() {
    let source = r#"
        func test() {
            if x > 0 && y < 10 || z == 5 {
                val result = true
            }
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_statement_with_multiline_expression() {
    let source = r#"
        func test() {
            val result = x +
                         y *
                         z
        }
    "#;
    let result = parse(source);
    assert!(result.is_ok(), "Parse error: {:?}", result.err());
}

#[test]
fn test_parse_labeled_for_with_labeled_break() {
    let source = r#"
        func test() {
            'outer: for i in 0..10 {
                for j in 0..10 {
                    if i * j > 5 {
                        break 'outer
                    }
                }
            }
        }
    "#;
    let items = parse(source).expect("labeled for with labeled break should parse");
    let ast_types::Item::Function(func) = &items[0] else {
        panic!("expected a function item");
    };
    let Some(ast_types::Stmt::ForRange { label, body, .. }) = func.body.first() else {
        panic!("first statement should be a labeled for-range");
    };
    assert_eq!(label.as_ref().map(|l| l.name.as_str()), Some("outer"));

    let Some(ast_types::Stmt::ForRange { body: inner, .. }) = body.first() else {
        panic!("inner statement should be a for-range");
    };
    let Some(ast_types::Stmt::If { then_block, .. }) = inner.first() else {
        panic!("inner loop should contain an if");
    };
    assert!(
        matches!(
            then_block.first(),
            Some(ast_types::Stmt::Break { label: Some(l), .. }) if l.name == "outer"
        ),
        "expected `break 'outer`, got {:?}",
        then_block.first()
    );
}

#[test]
fn test_parse_labeled_loop_and_while() {
    let source = r#"
        func test() {
            'search: loop {
                continue 'search
            }
            'spin: while true {
                break 'spin
            }
        }
    "#;
    let items = parse(source).expect("labeled loop and while should parse");
    let ast_types::Item::Function(func) = &items[0] else {
        panic!("expected a function item");
    };
    assert!(matches!(
        func.body.first(),
        Some(ast_types::Stmt::Expr(ast_types::Expr::Loop { label: Some(l), .. }))
            if l.name == "search"
    ));
    assert!(matches!(
        func.body.get(1),
        Some(ast_types::Stmt::While { label: Some(l), .. }) if l.name == "spin"
    ));
}

/// The quote is what marks a label, so an identifier after `break` is always a value,
/// even when a loop label of the same name is in scope.
#[test]
fn test_break_identifier_is_a_value_beside_a_same_named_label() {
    let source = r#"
        func test() -> i32 {
            val outer = 1
            'outer: loop {
                break outer
            }
        }
    "#;
    let items = parse(source).expect("a same-named label and value should parse");
    let Item::Function(func) = &items[0] else {
        panic!("expected a function item");
    };
    let Some(Stmt::Expr(ast_types::Expr::Loop { label, body, .. })) = func.body.get(1) else {
        panic!("second statement should be a labeled loop");
    };
    assert_eq!(label.as_ref().map(|l| l.name.as_str()), Some("outer"));
    assert!(
        matches!(
            body.first(),
            Some(Stmt::Break {
                label: None,
                value: Some(_),
                ..
            })
        ),
        "`break outer` carries the value `outer`, got {:?}",
        body.first()
    );
}

#[test]
fn test_labeled_loop_in_value_position_carries_its_label() {
    let source = r#"
        func test() -> i32 {
            val r = 'outer:
                loop { break 'outer 3 }
            r
        }
    "#;
    let items = parse(source).expect("a labeled value loop should parse");
    let Item::Function(func) = &items[0] else {
        panic!("expected a function item");
    };
    let Some(Stmt::VarDecl {
        init: Some(ast_types::Expr::Loop { label, body, .. }),
        ..
    }) = func.body.first()
    else {
        panic!("first statement should bind a labeled loop");
    };
    assert_eq!(label.as_ref().map(|l| l.name.as_str()), Some("outer"));
    assert!(matches!(
        body.first(),
        Some(Stmt::Break { label: Some(l), value: Some(_), .. }) if l.name == "outer"
    ));
}

#[test]
fn test_unquoted_loop_label_is_rejected_with_the_quoted_spelling() {
    let error = parse("func test() {\n    outer: for i in 0..3 { }\n}")
        .expect_err("a label without its quote must not parse");
    assert!(
        matches!(&error, syntax_parsing::ParseError::UnquotedLoopLabel { name, .. } if name == "outer"),
        "got {error:?}"
    );
    assert!(error.to_string().contains("`'outer:`"), "got {error}");
}

#[test]
fn test_label_on_a_non_loop_is_rejected() {
    let error = parse("func test() {\n    'a: if true { }\n}")
        .expect_err("a label names a loop and nothing else");
    assert!(
        matches!(
            error,
            syntax_parsing::ParseError::UnexpectedToken { ref expected, .. }
                if expected.contains("after a loop label")
        ),
        "got {error:?}"
    );
}

#[test]
fn test_unlabeled_break_has_no_label() {
    let source = r#"
        func test() {
            loop {
                break
            }
        }
    "#;
    let items = parse(source).expect("plain break should still parse");
    let ast_types::Item::Function(func) = &items[0] else {
        panic!("expected a function item");
    };
    let Some(ast_types::Stmt::Expr(ast_types::Expr::Loop { body, .. })) = func.body.first() else {
        panic!("expected a loop");
    };
    assert!(matches!(
        body.first(),
        Some(ast_types::Stmt::Break {
            label: None,
            value: None,
            ..
        })
    ));
}

#[test]
fn test_parse_loop_value_expression() {
    let source = r#"
        func test() -> i32 {
            val x = loop {
                break 5
            }
            return x
        }
    "#;
    let items = parse(source).expect("loop value expression should parse");
    let ast_types::Item::Function(func) = &items[0] else {
        panic!("expected a function item");
    };
    let Some(ast_types::Stmt::VarDecl {
        init: Some(init), ..
    }) = func.body.first()
    else {
        panic!("first statement should be a var decl");
    };
    let ast_types::Expr::Loop { body, .. } = init else {
        panic!("initializer should be a loop expression, got {:?}", init);
    };
    // The `break 5` carries an integer value rather than being read as a label.
    assert!(matches!(
        body.first(),
        Some(ast_types::Stmt::Break {
            label: None,
            value: Some(_),
            ..
        })
    ));
}

#[test]
fn test_break_value_is_not_parsed_as_label() {
    // A bare identifier after `break` that is not an in-scope loop label is the
    // start of a value expression, not a label.
    let source = r#"
        func test() -> i32 {
            mut n: i32 = 7
            val x = loop {
                break n
            }
            return x
        }
    "#;
    let items = parse(source).expect("break with a non-label identifier value should parse");
    let ast_types::Item::Function(func) = &items[0] else {
        panic!("expected a function item");
    };
    let Some(ast_types::Stmt::VarDecl {
        init: Some(ast_types::Expr::Loop { body, .. }),
        ..
    }) = func.body.get(1)
    else {
        panic!("second statement should be a loop-value var decl");
    };
    assert!(matches!(
        body.first(),
        Some(ast_types::Stmt::Break {
            label: None,
            value: Some(ast_types::Expr::Identifier(_)),
            ..
        })
    ));
}

/// The place forms an assignment target may take. Each one is classified from the
/// expression the statement parser already read, so a shape that parses as an
/// expression and is not listed here is a diagnostic, not a silent expression
/// statement.
fn first_stmt(source: &str) -> Stmt {
    let items = parse(source).expect("parse failed");
    for item in &items {
        if let Item::Function(func) = item {
            return func.body.first().expect("empty body").clone();
        }
    }
    panic!("no function found");
}

#[test]
fn test_assignment_targets_parse_as_places() {
    let cases = [
        ("x = 1", "Var"),
        ("x += 1", "Var"),
        ("p.x = 1", "Field"),
        ("p.inner.x -= 1", "Field"),
        ("pair.0 = 1", "TupleIndex"),
        ("pair.1 += 1", "TupleIndex"),
        ("(t.0).1 = 1", "TupleIndex"),
        ("arr[0] = 1", "Index"),
        ("arr[0] *= 2", "Index"),
        ("t[0, 1] = 1", "TensorIndex"),
        ("*r = 1", "Deref"),
        ("*r /= 2", "Deref"),
    ];
    for (line, expected) in cases {
        let source = format!("func test() {{\n    {line}\n}}");
        let Stmt::Assign { place, .. } = first_stmt(&source) else {
            panic!("`{line}` did not parse as an assignment");
        };
        let actual = match place {
            Place::Var(_) => "Var",
            Place::Field { .. } => "Field",
            Place::TupleIndex { .. } => "TupleIndex",
            Place::Index { .. } => "Index",
            Place::TensorIndex { .. } => "TensorIndex",
            Place::Deref { .. } => "Deref",
        };
        assert_eq!(actual, expected, "`{line}` resolved to the wrong place");
    }
}

#[test]
fn test_compound_assignment_keeps_its_operator() {
    let Stmt::Assign { op, .. } = first_stmt("func test() {\n    p.x += 1\n}") else {
        panic!("not an assignment");
    };
    assert_eq!(op, Some(BinaryOp::Add));

    let Stmt::Assign { op, .. } = first_stmt("func test() {\n    p.x = 1\n}") else {
        panic!("not an assignment");
    };
    assert_eq!(op, None);
}

#[test]
fn test_bitwise_compound_assignment_keeps_its_operator() {
    let cases = [
        ("flags &= m", BinaryOp::BitAnd),
        ("p.flags |= m", BinaryOp::BitOr),
        ("arr[0] ^= m", BinaryOp::BitXor),
        ("*r <<= 2", BinaryOp::Shl),
    ];
    for (line, expected) in cases {
        let source = format!("func test() {{\n    {line}\n}}");
        let Stmt::Assign { op, .. } = first_stmt(&source) else {
            panic!("`{line}` did not parse as an assignment");
        };
        assert_eq!(op, Some(expected), "`{line}` kept the wrong operator");
    }
}

#[test]
fn test_bitwise_compound_assignment_continues_past_a_newline() {
    let Stmt::Assign { op, value, .. } = first_stmt("func test() {\n    x |=\n        1 << 3\n}")
    else {
        panic!("not an assignment");
    };
    assert_eq!(op, Some(BinaryOp::BitOr));
    assert!(matches!(
        value,
        Expr::Binary {
            op: BinaryOp::Shl,
            ..
        }
    ));
}

#[test]
fn test_a_call_result_is_not_an_assignment_target() {
    let error = parse("func test() {\n    f() = 1\n}").expect_err("a call result is not a place");
    assert!(
        matches!(error, syntax_parsing::ParseError::NotAPlace { .. }),
        "got {error:?}"
    );
}

#[test]
fn test_a_method_call_statement_is_still_an_expression() {
    let stmt = first_stmt("func test() {\n    q.translate(1, 2)\n}");
    assert!(matches!(stmt, Stmt::Expr(_)), "got {stmt:?}");
}

/// A line opening with `-`, `&` or `|` begins a new statement: a negation, a borrow or a
/// closure literal, never a subtraction, a bitwise AND or a bitwise OR continuing the line
/// above. `-scaled` used to fold into `val scaled = a * 2 - scaled`.
#[test]
fn test_bug_069_a_line_opening_with_minus_amp_or_pipe_is_a_new_statement() {
    for opener in ["-scaled", "&scaled", "|x: i32| -> i32 { x }"] {
        let source = format!("func f(a: i32) {{\n    val scaled = a * 2\n    {opener}\n}}\n");
        assert_eq!(
            first_fn_body_len(&source),
            2,
            "`{opener}` on its own line is a statement of its own"
        );
    }
}

/// The two ways to continue across one of those operators still work: end the line with
/// it, or stay inside an unclosed `(` or `[`, where a newline ends nothing.
#[test]
fn test_bug_069_a_trailing_operator_or_an_open_delimiter_still_continues() {
    let trailing = "func f(a: i32, b: i32) {\n    val t = a -\n        b\n}\n";
    assert_eq!(first_fn_body_len(trailing), 1);
    let parenthesized = "func f(a: i32, b: i32) {\n    val t = (a\n        - b\n        * 2)\n    g(a,\n        b\n        - 1)\n}\n";
    assert_eq!(first_fn_body_len(parenthesized), 2);
}

fn stmt_span(stmt: &Stmt) -> shared_types::Span {
    match stmt {
        Stmt::VarDecl { span, .. }
        | Stmt::ValElse { span, .. }
        | Stmt::Const { span, .. }
        | Stmt::Assign { span, .. }
        | Stmt::Return { span, .. }
        | Stmt::If { span, .. }
        | Stmt::While { span, .. }
        | Stmt::ForRange { span, .. }
        | Stmt::ForEach { span, .. }
        | Stmt::Break { span, .. }
        | Stmt::Continue { span, .. } => *span,
        Stmt::Expr(e) => e.span(),
    }
}

/// The source text a statement's span covers, for every statement of the first
/// function body, plus the function's own.
fn body_spans(source: &str) -> (String, Vec<String>) {
    let items = parse(source).expect("parse failed");
    let Some(Item::Function(func)) = items.first() else {
        panic!("no function found");
    };
    let text = |span: shared_types::Span| source[span.start..span.end].to_string();
    (
        text(func.span),
        func.body.iter().map(|s| text(stmt_span(s))).collect(),
    )
}

#[test]
fn test_block_statement_spans_reach_the_closing_brace() {
    // A block-bodied construct ended its span at its last statement, so a diagnostic
    // underlining one stopped short of the `}` and an empty one covered the keyword only.
    let source = "func main() {\n    if c { a } else { b }\n    while c { a }\n    for i in 0..3 { a }\n    loop { break }\n    val x = if c { 1 } else { 2 }\n    if c { }\n}";
    let (func, stmts) = body_spans(source);
    assert_eq!(func, source);
    assert_eq!(
        stmts,
        [
            "if c { a } else { b }",
            "while c { a }",
            "for i in 0..3 { a }",
            "loop { break }",
            "val x = if c { 1 } else { 2 }",
            "if c { }",
        ]
    );
}

#[test]
fn test_if_expression_without_else_keeps_the_newline_that_ends_it() {
    // An `if` value with no `else` skipped the newlines after its block looking for
    // one, so a following line opening with `-` was folded in as a subtraction.
    let source = "func main() -> i32 {\n    val u = if c { n = 2 }\n    -n\n}";
    let (_, stmts) = body_spans(source);
    assert_eq!(stmts, ["val u = if c { n = 2 }", "-n"]);
}
