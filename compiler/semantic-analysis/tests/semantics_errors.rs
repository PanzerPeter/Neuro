// Integration tests: General type-checking error cases

use semantic_analysis::{TypeError, type_check};

#[test]
fn error_undefined_variable() {
    let source = r#"func test() -> i32 {
        return undefined_var
    }"#;
    let items = syntax_parsing::parse(source).unwrap();
    let result = type_check(&items);
    assert!(result.is_err());
    let errors = result.unwrap_err();
    assert_eq!(errors.len(), 1);
    assert!(matches!(errors[0], TypeError::UndefinedVariable { .. }));
}

#[test]
fn error_array_destructure_length_mismatch() {
    // A rest-less array pattern must bind every element. Binding two from a
    // four-element array is an arity error.
    let source = r#"func test() -> i32 {
        val arr: [i32; 4] = [1, 2, 3, 4]
        val [a, b] = arr
        return a + b
    }"#;
    let items = syntax_parsing::parse(source).unwrap();
    let result = type_check(&items);
    assert!(result.is_err());
    let errors = result.unwrap_err();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::ArrayPatternLengthMismatch { .. }))
    );
}

#[test]
fn error_array_destructure_too_many_before_rest() {
    // A pattern that binds more leading elements than the array holds, even with a
    // rest, is an arity error.
    let source = r#"func test() -> i32 {
        val arr: [i32; 2] = [1, 2]
        val [a, b, c, ..rest] = arr
        return a
    }"#;
    let items = syntax_parsing::parse(source).unwrap();
    let result = type_check(&items);
    assert!(result.is_err());
    let errors = result.unwrap_err();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::ArrayPatternLengthMismatch { .. }))
    );
}

#[test]
fn error_type_mismatch() {
    let source = r#"func test() -> i32 {
        val x: i32 = true
        return x
    }"#;
    let items = syntax_parsing::parse(source).unwrap();
    let result = type_check(&items);
    assert!(result.is_err());
    let errors = result.unwrap_err();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::Mismatch { .. }))
    );
}

#[test]
fn error_wrong_operator_type() {
    let source = r#"func test() -> i32 {
        return true + false
    }"#;
    let items = syntax_parsing::parse(source).unwrap();
    let result = type_check(&items);
    assert!(result.is_err());
    let errors = result.unwrap_err();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::InvalidBinaryOperator { .. }))
    );
}

#[test]
fn error_return_type_mismatch() {
    let source = r#"func test() -> i32 {
        return true
    }"#;
    let items = syntax_parsing::parse(source).unwrap();
    let result = type_check(&items);
    assert!(result.is_err());
    let errors = result.unwrap_err();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::ReturnTypeMismatch { .. }))
    );
}

#[test]
fn error_argument_count_mismatch() {
    let source = r#"
        func add(a: i32, b: i32) -> i32 {
            return a + b
        }

        func main() -> i32 {
            return add(5)
        }
    "#;
    let items = syntax_parsing::parse(source).unwrap();
    let result = type_check(&items);
    assert!(result.is_err());
    let errors = result.unwrap_err();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::ArgumentCountMismatch { .. }))
    );
}

#[test]
fn error_argument_type_mismatch() {
    let source = r#"
        func add(a: i32, b: i32) -> i32 {
            return a + b
        }

        func main() -> i32 {
            return add(5, true)
        }
    "#;
    let items = syntax_parsing::parse(source).unwrap();
    let result = type_check(&items);
    assert!(result.is_err());
    let errors = result.unwrap_err();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::Mismatch { .. }))
    );
}

#[test]
fn error_undefined_function() {
    let source = r#"func main() -> i32 {
        return undefined_func()
    }"#;
    let items = syntax_parsing::parse(source).unwrap();
    let result = type_check(&items);
    assert!(result.is_err());
    let errors = result.unwrap_err();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::UndefinedFunction { .. }))
    );
}

/// BUG-026: a later binding in the same block may reuse a name, and may change its type.
/// It was refused as a redefinition.
#[test]
fn regression_bug_026_same_block_shadowing_is_accepted() {
    let source = r#"func test() -> i32 {
        val x = "text"
        val x: i32 = 2
        return x
    }"#;
    let items = syntax_parsing::parse(source).unwrap();
    assert!(type_check(&items).is_ok());
}

/// A name bound twice by one closure's parameter list is a redefinition, as it is
/// in a function's. It compiled, and the body read the last argument.
#[test]
fn regression_bug_090_closure_repeated_parameter_is_rejected() {
    let source = r#"func test() -> i32 {
        val g = |a: i32, a: i32| a
        return g(5, 6)
    }"#;
    let items = syntax_parsing::parse(source).unwrap();
    let errors = type_check(&items).unwrap_err();
    let second = source.rfind("a: i32").unwrap();
    assert!(
        errors.iter().any(|e| matches!(
            e,
            TypeError::VariableAlreadyDefined { name, span } if name == "a" && span.start == second
        )),
        "expected a redefinition at the second `a`, got {errors:?}"
    );
}

/// A name bound twice by one match arm's pattern is a redefinition, as it is in a
/// destructuring `val`. It compiled, and the arm read the last payload.
#[test]
fn regression_bug_090_match_pattern_repeated_binding_is_rejected() {
    let source = r#"
        enum E { P(i32, i32) }
        func test() -> i32 {
            val e = E::P(1, 2)
            match e {
                E::P(q, q) => q
            }
        }"#;
    let items = syntax_parsing::parse(source).unwrap();
    let errors = type_check(&items).unwrap_err();
    let second = source.find("q, q").unwrap() + 3;
    assert!(
        errors.iter().any(|e| matches!(
            e,
            TypeError::VariableAlreadyDefined { name, span } if name == "q" && span.start == second
        )),
        "expected a redefinition at the second `q`, got {errors:?}"
    );
}

#[test]
fn error_duplicate_function() {
    let source = r#"
        func test() -> i32 {
            return 1
        }

        func test() -> i32 {
            return 2
        }
    "#;
    let items = syntax_parsing::parse(source).unwrap();
    let result = type_check(&items);
    assert!(result.is_err());
    let errors = result.unwrap_err();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::FunctionAlreadyDefined { .. }))
    );
}

#[test]
fn error_unknown_type_name() {
    let source = r#"func test(x: unknown_type) -> i32 {
        return 0
    }"#;
    let items = syntax_parsing::parse(source).unwrap();
    let result = type_check(&items);
    assert!(result.is_err());
    let errors = result.unwrap_err();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::UnknownTypeName { .. }))
    );
}

#[test]
fn error_unmatchable_scrutinee_reports_once() {
    // A float scrutinee is rejected up front. The literal patterns must not then be
    // re-checked against it: doing so produced a second, nonsensical pattern mismatch
    // against a type already refused.
    let source = r#"func test() -> i32 {
        val s: f64 = 1.5
        return match s {
            1 => 1,
            _ => 0,
        }
    }"#;
    let items = syntax_parsing::parse(source).unwrap();
    let result = type_check(&items);
    assert!(result.is_err());
    let errors = result.unwrap_err();
    assert_eq!(errors.len(), 1);
    assert!(matches!(
        errors[0],
        TypeError::UnsupportedMatchScrutinee { .. }
    ));
}

#[test]
fn regression_failed_binding_does_not_cascade_into_undefined_variable() {
    // A binding whose initializer does not type-check is still bound, at
    // `Type::Unknown`, exactly as a parameter whose type failed to resolve is.
    // Leaving the name undefined turned every later use into a second,
    // misleading `UndefinedVariable` report chasing an error already given.
    let source = r#"func test() -> i32 {
        val a: i32 = 1
        val b: bool = true
        val c = a + b
        return c + c
    }"#;
    let items = syntax_parsing::parse(source).unwrap();
    let result = type_check(&items);
    assert!(result.is_err());
    let errors = result.unwrap_err();
    assert!(
        !errors
            .iter()
            .any(|e| matches!(e, TypeError::UndefinedVariable { .. })),
        "the failed binding cascaded into an undefined-variable report: {errors:?}"
    );
    assert_eq!(
        errors.len(),
        1,
        "expected only the initializer's own error: {errors:?}"
    );
}

#[test]
fn regression_diverging_initializer_is_rejected_as_a_valueless_binding() {
    // `panic(...)` types as `Type::Unknown` because it diverges, not because an
    // error was reported for it. Binding it produced a name with no value, which
    // the checker passed and codegen could only answer as an internal error.
    let source = r#"func test() -> i32 {
        val x = panic("boom")
        return 0
    }"#;
    let items = syntax_parsing::parse(source).unwrap();
    let result = type_check(&items);
    assert!(result.is_err(), "a valueless binding must not type-check");
    let errors = result.unwrap_err();
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::VoidBinding { .. })),
        "expected a VoidBinding diagnostic, got: {errors:?}"
    );
}

#[test]
fn regression_generic_template_prints_with_its_own_parameters() {
    // Inside `bad<T>`, `Cell<T>` is the template at its own parameters, which the checker
    // writes as the bare name. A diagnostic must still print the parameters.
    let source = r#"struct Cell<T> { v: T }
    func bad<T>(x: T) -> Cell<T> {
        Cell { v: 1 }
    }"#;
    let items = syntax_parsing::parse(source).unwrap();
    let errors = type_check(&items).unwrap_err();
    let message = errors[0].to_string();
    assert!(
        message.contains("expected Cell<T>, found Cell<i32>"),
        "{message}"
    );
}

#[test]
fn regression_a_store_below_a_failed_place_reports_one_error() {
    // The object of the place already failed to type-check, so it is `Type::Unknown`.
    // A field or an index below it used to report against `<error>` as well.
    for store in ["m[1].name = \"x\"", "m[1][0] = 2", "m[1].0 = 3"] {
        let source = format!(
            "struct Row {{ name: string }}\n\
             func test() {{\n    mut m: HashMap<i32, Row> = HashMap::new()\n    {store}\n}}"
        );
        let items = syntax_parsing::parse(&source).unwrap();
        let errors = type_check(&items).unwrap_err();
        assert_eq!(errors.len(), 1, "{store}: {errors:?}");
        assert!(
            matches!(errors[0], TypeError::NotIndexable { .. }),
            "{store}: {errors:?}"
        );
    }
}

#[test]
fn regression_method_with_unresolved_return_type_cascaded_as_void() {
    // A method whose return type does not resolve was registered as returning `void`, so its
    // own `return` and every caller binding its result reported errors of their own. A free
    // function's unresolved return type is `Unknown`, which reports nothing further. An
    // `impl Shape` whose body is no `Shape` is the one error its own check reports.
    for return_type in ["Nope", "impl Shape"] {
        let source = format!(
            r#"trait Shape {{ func area(&self) -> i32 }}
    struct S {{ x: i32 }}
    impl S {{
        func f(&self) -> {return_type} {{
            if self.x > 0 {{ return self.x }}
            self.x
        }}
    }}
    func test() -> i32 {{
        val s = S {{ x: 1 }}
        val a = s.f()
        0
    }}"#
        );
        let items = syntax_parsing::parse(&source).unwrap();
        let errors = type_check(&items).unwrap_err();
        assert_eq!(errors.len(), 1, "-> {return_type}: {errors:?}");
        assert!(
            matches!(
                errors[0],
                TypeError::UnknownTypeName { .. } | TypeError::ImplReturnDoesNotImplement { .. }
            ),
            "-> {return_type}: {errors:?}"
        );
    }
}

#[test]
fn regression_for_item_over_failed_head_cascaded_as_undefined() {
    // A `for` head that fails to type left its item unbound, so every use of the item in
    // the body reported a second `UndefinedVariable` chasing the head's own error. A pair
    // head was already bound at `Unknown`; a plain item now is too.
    for head in ["nothing", "nothing.iter()", "5"] {
        let source = format!(
            r#"func test() -> i32 {{
        mut t = 0
        for x in {head} {{ t += x }}
        t
    }}"#
        );
        let items = syntax_parsing::parse(&source).unwrap();
        let errors = type_check(&items).unwrap_err();
        assert_eq!(errors.len(), 1, "for x in {head}: {errors:?}");
        assert!(
            matches!(
                errors[0],
                TypeError::UndefinedVariable { ref name, .. } if name == "nothing"
            ) || matches!(errors[0], TypeError::NotIterable { .. }),
            "for x in {head}: {errors:?}"
        );
    }
}

#[test]
fn regression_generic_variant_pattern_over_failed_scrutinee_bound_template_parameter() {
    // A scrutinee that failed to type matched `Opt::Has(a)` against the enum's template, so
    // `a` was bound at its parameter `T` and every use reported `expected i32, found T`.
    for test in [
        "if val Opt::Has(a) = nothing { t += a }",
        "while val Opt::Has(a) = nothing { t += a }",
        "match nothing { Opt::Has(a) => { t += a } _ => {} }",
        "val Opt::Has(a) = nothing else { return 0 }\n        t += a",
    ] {
        let source = format!(
            r#"enum Opt<T> {{ Has(T), Empty }}
    func test() -> i32 {{
        mut t = 0
        {test}
        t
    }}"#
        );
        let items = syntax_parsing::parse(&source).unwrap();
        let errors = type_check(&items).unwrap_err();
        assert_eq!(errors.len(), 1, "{test}: {errors:?}");
        assert!(
            matches!(errors[0], TypeError::UndefinedVariable { ref name, .. } if name == "nothing"),
            "{test}: {errors:?}"
        );
    }
}

#[test]
fn regression_interpolation_hole_with_its_own_error_reported_twice() {
    // A hole whose expression already failed (`x.item()` on a scalar) types as `Unknown`,
    // and interpolation refused that too, printing a second error about a value of type
    // `<error>`.
    let source = r#"func test() -> string {
        val x: f32 = 1.0
        "{x.item()} {nothing}"
    }"#;
    let items = syntax_parsing::parse(source).unwrap();
    let errors = type_check(&items).unwrap_err();
    assert_eq!(errors.len(), 2, "{errors:?}");
    assert!(
        !errors
            .iter()
            .any(|e| matches!(e, TypeError::UnformattableType { .. })),
        "{errors:?}"
    );
}

#[test]
fn regression_val_else_over_mismatched_scrutinee_left_bindings_undefined() {
    // A `val-else` whose pattern does not fit the scrutinee reported the mismatch and then
    // left its bindings undefined, so each later use was a second `UndefinedVariable`.
    let source = r#"enum Opt<T> { Has(T), Empty }
    func test(x: i32) -> i32 {
        val Opt::Has(a) = x else { return 0 }
        a + 1
    }"#;
    let items = syntax_parsing::parse(source).unwrap();
    let errors = type_check(&items).unwrap_err();
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(
        matches!(errors[0], TypeError::PatternTypeMismatch { .. }),
        "{errors:?}"
    );
}

#[test]
fn error_binding_poisoned_by_an_earlier_error_is_not_reported_again_in_interpolation() {
    // `z` is `Unknown` after its initializer failed; the hole reading it must not add an
    // error naming `<error>`. The undefined name in the other hole still reports.
    let source = r#"func test() -> i32 {
        val z = undefined_a
        println("{z} {undefined_b}")
        return 0
    }"#;
    let items = syntax_parsing::parse(source).unwrap();
    let errors = type_check(&items).unwrap_err();
    assert_eq!(errors.len(), 2, "{errors:?}");
    assert!(
        errors
            .iter()
            .all(|e| matches!(e, TypeError::UndefinedVariable { .. })),
        "{errors:?}"
    );
}

/// BUG-185: an unknown bound and an undefined borrow operand are each reported once. A call
/// on the parameter whose only bound is unknown, and the borrow of the undefined name, used
/// to add an error each; `step` used to add the range stride error.
#[test]
fn regression_unknown_bound_and_undefined_borrow_report_once() {
    let source = r#"func total(a: &impl Shape) -> f64 { a.area() }
func walk<T: Missing>(t: T) -> i32 { t.step(2) }

func main() -> i32 {
    val x = &mut nope
    0
}"#;
    let items = syntax_parsing::parse(source).unwrap();
    let errors = type_check(&items).unwrap_err();
    assert_eq!(errors.len(), 3, "{errors:?}");
    assert!(matches!(errors[0], TypeError::UnknownTrait { .. }));
    assert!(matches!(errors[1], TypeError::UnknownTrait { .. }));
    assert!(matches!(errors[2], TypeError::UndefinedVariable { .. }));
}

/// BUG-185: a dynamic name in a `@gpu` signature is refused with a message that says the
/// listed positions exclude such signatures; it used to list the very positions it was in.
#[test]
fn regression_dynamic_name_in_gpu_signature_says_why() {
    let source = r#"@gpu
func twice(a: &Tensor<f32, [?B, 3]>) -> Tensor<f32, [?B, 3]> {
    a * 2.0f32
}"#;
    let items = syntax_parsing::parse(source).unwrap();
    let errors = type_check(&items).unwrap_err();
    let refused = errors
        .iter()
        .find(|e| matches!(e, TypeError::DynamicNameNotAllowed { .. }))
        .expect("dynamic name refused");
    assert!(
        refused
            .to_string()
            .contains("outside `@grad`, `@gpu` and `@kernel` signatures"),
        "{refused}"
    );
}
