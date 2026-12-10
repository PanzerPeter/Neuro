// Parsing for the `val PATTERN = value else |binding| { ... }` statement.

use syntax_parsing::{EnumPatternPayload, Item, Pattern, Stmt, parse};

/// The statements of the first function body in `source`.
fn first_fn_body(source: &str) -> Vec<Stmt> {
    let items = parse(source).expect("source should parse");
    for item in &items {
        if let Item::Function(func) = item {
            return func.body.clone();
        }
    }
    panic!("no function found");
}

/// The sole `val-else` in the first function body.
fn only_val_else(source: &str) -> Stmt {
    let body = first_fn_body(source);
    body.into_iter()
        .find(|stmt| matches!(stmt, Stmt::ValElse { .. }))
        .expect("expected a val-else statement")
}

#[test]
fn parses_a_tuple_variant_pattern_with_an_else_binding() {
    let stmt = only_val_else(
        r#"
        func test() {
            val Result::Ok(data) = parse(raw) else |err| { return err }
        }
    "#,
    );

    let Stmt::ValElse {
        pattern,
        else_binding,
        else_block,
        ..
    } = stmt
    else {
        panic!("expected a val-else");
    };

    let Pattern::Enum {
        enum_name,
        variant,
        payload,
        ..
    } = pattern
    else {
        panic!("expected an enum pattern");
    };
    assert_eq!(enum_name.name, "Result");
    assert_eq!(variant.name, "Ok");
    assert!(matches!(payload, EnumPatternPayload::Tuple(subs) if subs.len() == 1));

    assert_eq!(
        else_binding.map(|b| b.name),
        Some("err".to_string()),
        "the `|err|` after `else` is an else-binding, not a closure"
    );
    assert_eq!(else_block.len(), 1);
    assert!(matches!(else_block[0], Stmt::Return { .. }));
}

#[test]
fn an_annotation_after_the_pattern_types_the_scrutinee() {
    let stmt = only_val_else(
        r#"
        func test() {
            val Ok(w): Result<Tensor<f32, [2]>, IoError> = file.tensor("w") else |e| { return 1 }
        }
    "#,
    );
    let Stmt::ValElse { ty, .. } = stmt else {
        panic!("expected a val-else");
    };
    assert!(
        matches!(ty, Some(syntax_parsing::Type::Generic { ref name, .. }) if name.name == "Result"),
        "annotation: {ty:?}"
    );
}

#[test]
fn parses_without_an_else_binding() {
    let stmt = only_val_else(
        r#"
        func test() {
            val Option::Some(config) = load() else { return 0 }
        }
    "#,
    );
    let Stmt::ValElse { else_binding, .. } = stmt else {
        panic!("expected a val-else");
    };
    assert!(else_binding.is_none());
}

#[test]
fn parses_a_wildcard_else_binding() {
    // `|_|` is a written binding that names nothing: distinct from omitting the
    // form entirely, which is what lets the Option rule reject `|name|` but accept this.
    let stmt = only_val_else(
        r#"
        func test() {
            val Option::Some(v) = load() else |_| { return 0 }
        }
    "#,
    );
    let Stmt::ValElse { else_binding, .. } = stmt else {
        panic!("expected a val-else");
    };
    assert_eq!(else_binding.map(|b| b.name), Some("_".to_string()));
}

#[test]
fn parses_a_struct_variant_pattern() {
    let stmt = only_val_else(
        r#"
        func test() {
            val Shape::Circle { radius } = shape else |s| { return 0 }
        }
    "#,
    );
    let Stmt::ValElse { pattern, .. } = stmt else {
        panic!("expected a val-else");
    };
    let Pattern::Enum { payload, .. } = pattern else {
        panic!("expected an enum pattern");
    };
    let EnumPatternPayload::Struct(fields) = payload else {
        panic!("expected a struct-variant payload");
    };
    assert_eq!(fields.len(), 1);
    assert_eq!(fields[0].field.name, "radius");
}

#[test]
fn an_ordinary_val_is_still_a_var_decl() {
    // The `Name::` head is the only marker; a plain binding must not be diverted.
    let body = first_fn_body(
        r#"
        func test() {
            val x = 1
            val y: i32 = 2
        }
    "#,
    );
    assert_eq!(body.len(), 2);
    assert!(body.iter().all(|s| matches!(s, Stmt::VarDecl { .. })));
}

#[test]
fn a_struct_destructure_is_still_a_destructure() {
    // `val Point { x, y } = p` shares the brace shape with a struct-variant pattern
    // but has no `::`, so it must keep desugaring to a temp plus one bind per field.
    let body = first_fn_body(
        r#"
        func test() {
            val Point { x, y } = p()
        }
    "#,
    );
    assert!(body.iter().all(|s| !matches!(s, Stmt::ValElse { .. })));
    assert_eq!(body.len(), 3, "temp + x + y");
}

#[test]
fn rejects_a_val_else_without_an_else_branch() {
    let err = parse(
        r#"
        func test() {
            val Option::Some(v) = load()
        }
    "#,
    )
    .expect_err("a `val-else` pattern requires an `else`")
    .to_string();
    assert!(
        err.contains("expected 'else' after a `val-else` scrutinee"),
        "{err}"
    );
}

#[test]
fn parses_an_unqualified_variant_pattern() {
    // `Name(` is the second `val-else` marker: a binding name is never followed by
    // `(`, so the unqualified spelling the prelude makes idiomatic is unambiguous.
    let stmt = only_val_else(
        r#"
        func test() {
            val Some(v) = load() else { return 1 }
        }
    "#,
    );

    let Stmt::ValElse { pattern, .. } = stmt else {
        panic!("expected a val-else");
    };
    let Pattern::UnqualifiedEnum {
        variant, payload, ..
    } = pattern
    else {
        panic!("expected an unqualified enum pattern");
    };
    assert_eq!(variant.name, "Some");
    assert!(matches!(payload, EnumPatternPayload::Tuple(subs) if subs.len() == 1));
}

#[test]
fn parses_an_unqualified_variant_pattern_with_an_else_binding() {
    let stmt = only_val_else(
        r#"
        func test() {
            val Ok(data) = parse(raw) else |err| { return err }
        }
    "#,
    );

    let Stmt::ValElse {
        pattern,
        else_binding,
        ..
    } = stmt
    else {
        panic!("expected a val-else");
    };
    assert!(matches!(
        pattern,
        Pattern::UnqualifiedEnum { ref variant, .. } if variant.name == "Ok"
    ));
    assert_eq!(else_binding.map(|b| b.name), Some("err".to_string()));
}

#[test]
fn rejects_an_unqualified_val_else_without_an_else_branch() {
    // Widening the marker to `Name(` means this now reaches the `val-else` parser,
    // so the diagnostic must name the missing `else` rather than the `=`.
    let err = parse(
        r#"
        func test() {
            val Some(v) = load()
        }
    "#,
    )
    .expect_err("a `val-else` pattern requires an `else`");
    let message = err.to_string();
    assert!(
        message.contains("else"),
        "diagnostic should name the missing `else`, got: {message}"
    );
}

#[test]
fn a_payload_less_val_is_still_a_var_decl() {
    // `val None = ...` stays a binding: without a payload it is indistinguishable
    // from a name, exactly as a bare `None` pattern is.
    let body = first_fn_body(
        r#"
        func test() {
            val None = 1
        }
    "#,
    );
    assert_eq!(body.len(), 1);
    assert!(matches!(body[0], Stmt::VarDecl { .. }));
}
