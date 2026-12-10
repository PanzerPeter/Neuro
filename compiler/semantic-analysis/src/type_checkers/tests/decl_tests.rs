use super::*;

use ast_types::{FieldDef, Item, MethodDef, StructDef};

fn struct_item(name: &str, fields: &[(&str, &str)]) -> Item {
    Item::Struct(StructDef {
        name: make_ident(name),
        exported: false,
        module: 0,
        generics: Vec::new(),
        lifetimes: Vec::new(),
        where_predicates: Vec::new(),
        fields: fields
            .iter()
            .map(|(fname, fty)| FieldDef {
                name: make_ident(fname),
                exported: false,
                ty: make_type(fty),
                span: Span::new(0, 0),
            })
            .collect(),
        attributes: Vec::new(),
        span: Span::new(0, 0),
    })
}

fn impl_item(type_name: &str, method_names: &[&str]) -> Item {
    Item::Impl(ast_types::ImplDef {
        module: 0,
        trait_name: None,
        trait_args: Vec::new(),
        type_name: make_ident(type_name),
        generics: Vec::new(),
        lifetimes: Vec::new(),
        where_predicates: Vec::new(),
        type_args: Vec::new(),
        type_lifetimes: Vec::new(),
        assoc_types: Vec::new(),
        inherited_assoc: Vec::new(),
        methods: method_names
            .iter()
            .map(|m| MethodDef {
                name: make_ident(m),
                generics: Vec::new(),
                lifetimes: Vec::new(),
                where_predicates: Vec::new(),
                self_param: Some(ast_types::SelfParam::Ref),
                params: Vec::new(),
                return_type: None,
                return_lifetimes: 0,
                body: Vec::new(),
                attributes: Vec::new(),
                module: None,
                span: Span::new(0, 0),
            })
            .collect(),
        span: Span::new(0, 0),
    })
}

fn reserved_names(errors: &[TypeError]) -> Vec<String> {
    errors
        .iter()
        .filter_map(|e| match e {
            TypeError::ReservedNameSeparator { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn single_underscore_names_are_accepted() {
    // The reservation covers `__` only; ordinary snake_case must stay legal.
    let mut checker = TypeChecker::new();
    let items = vec![
        struct_item("my_point", &[("x_pos", "i32")]),
        impl_item("my_point", &["get_x"]),
    ];

    let _ = checker.check_program(&items);

    assert!(reserved_names(&checker.into_errors()).is_empty());
}

#[test]
fn double_underscore_in_declared_names_is_rejected() {
    // Each of these would mint a symbol indistinguishable from a compiler-generated
    // `Receiver__method`, so all four are reported.
    let mut checker = TypeChecker::new();
    let items = vec![
        struct_item("My__Point", &[("x__pos", "i32")]),
        impl_item("My__Point", &["get__x"]),
        Item::Function(make_function("do__work", vec![], None, vec![])),
    ];

    let _ = checker.check_program(&items);

    let mut reported = reserved_names(&checker.into_errors());
    reported.sort();
    assert_eq!(reported, vec!["My__Point", "do__work", "get__x", "x__pos"]);
}

#[test]
fn a_user_method_cannot_forge_a_generic_instance_symbol() {
    // An instance's name carries `$`, which no name can, so a method can no longer spell
    // one. A `__` in a method name is still refused: `g_i32__push` on `Pair` would lower
    // to `Pair__g_i32__push`, which the backend splits at the wrong `__`.
    let mut checker = TypeChecker::new();
    let items = vec![
        struct_item("Pair", &[("first", "i32")]),
        impl_item("Pair", &["g_i32__push"]),
    ];

    let _ = checker.check_program(&items);

    assert_eq!(reserved_names(&checker.into_errors()), vec!["g_i32__push"]);
}

/// A binding whose initializer was already reported is still bound, at `Unknown`, so its
/// later uses stay quiet. An undefined name in the initializer left it unbound, and each
/// use then reported it undefined, uninitialized and of the wrong type.
#[test]
fn regression_an_errored_initializer_reports_once() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val q = undefined_thing
    if q > 3 { return 1 }
    while !q { return 2 }
    0
}
"#,
    );
    assert_eq!(
        errors.len(),
        1,
        "only the undefined name is an error; got {errors:?}"
    );
}

#[test]
fn a_value_an_earlier_error_left_unknown_reports_nothing_further() {
    // `b` binds at `Unknown` after the move error, and `b.sum()` once made `c` a `void`
    // binding, then an undefined name.
    let errors = semantic_errors(
        "func f(a: Tensor<f32, [2]>) -> f32 {\n    val b = a + a\n    val c = b.sum()\n    c\n}\nfunc main() -> i32 { 0 }\n",
    );
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(
        matches!(errors[0], TypeError::UseOfMovedValue { .. }),
        "{errors:?}"
    );
}

#[test]
fn a_refused_return_type_is_reported_once_not_at_each_call() {
    let errors = semantic_errors(
        "func get() -> Opton<i32> { 1 }\nfunc main() -> i32 {\n    val x = get() ?? 0\n    val y = get() ?? 1\n    x + y\n}\n",
    );
    assert_eq!(errors.len(), 1, "{errors:?}");
}

#[test]
fn a_diverging_initializer_is_still_no_value_to_bind() {
    let errors = semantic_errors(
        "func g() -> Opton<i32> { 1 }\nfunc main() -> i32 {\n    val x = panic(\"no\")\n    0\n}\n",
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::VoidBinding { .. })),
        "{errors:?}"
    );
}
