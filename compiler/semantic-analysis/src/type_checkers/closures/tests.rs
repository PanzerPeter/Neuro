use super::super::tests::semantic_errors;
use crate::errors::TypeError;

/// Whether the closure borrows the outer `s`, which shows as the move after it being
/// refused while the closure lives.
fn captures_non_copy(body: &str) -> bool {
    let errors = semantic_errors(&format!(
        "enum E {{ A(i32), B }}
func main() -> i32 {{
    val s = \"ab\" + \"cd\"
    val o = E::B
    val g = |a: i32| -> u64 {{
        {body}
    }}
    val t = s
    0
}}"
    ));
    errors
        .iter()
        .any(|e| matches!(e, TypeError::CannotMoveWhileBorrowed { name, .. } if name == "s"))
}

/// A name the body binds hides an enclosing one only after the binding and inside its
/// scope, which is where lowering resolves it to the inner binding too. A read
/// anywhere else captures the enclosing `string`.
#[test]
fn a_read_outside_the_inner_binding_is_a_capture() {
    for body in [
        // Read before the shadowing declaration.
        "val y = s.len()\n val s = 1\n y",
        // A sibling arm binds the name.
        "match o {\n E::A(s) => 0,\n E::B => s.len()\n }",
        // An inner closure's parameter binds it.
        "val h = |s: i32| -> i32 { s }\n s.len()",
        // Read only in an assignment target's index.
        "mut buf = [0, 0]\n buf[s.len()] = a\n val s = 1\n 0",
        // A block's binding ends with the block.
        "{\n val s = 1\n }\n s.len()",
    ] {
        assert!(captures_non_copy(body), "{body}: expected a capture of 's'");
    }
}

#[test]
fn a_read_of_the_inner_binding_is_not_a_capture() {
    for body in [
        "val s = 1\n s as u64",
        "match o {\n E::A(s) => s as u64,\n E::B => 0\n }",
        "val h = |s: i32| -> i32 { s }\n h(1) as u64",
    ] {
        assert!(!captures_non_copy(body), "{body}: 's' is the inner binding");
    }
}

/// A closure that writes a capture is `mut`, so a slot asking for a plain function
/// refuses it, and one asking for `mut` or `once` takes it.
#[test]
fn a_written_capture_makes_the_closure_mut() {
    let refused = semantic_errors(
        "func want(f: () -> void) { f() }
func main() -> i32 {
    mut c = 0
    want(|| -> void { c += 1 })
    0
}",
    );
    assert!(
        refused
            .iter()
            .any(|e| matches!(e, TypeError::Mismatch { .. })),
        "{refused:?}"
    );
    let accepted = semantic_errors(
        "func want(f: mut () -> void) { f() }
func last(f: once () -> void) { f() }
func main() -> i32 {
    mut c = 0
    want(|| -> void { c += 1 })
    last(|| -> void { c += 1 })
    c
}",
    );
    assert!(accepted.is_empty(), "{accepted:?}");
}

/// Calling a captured `mut` function value writes its environment, so the closure is
/// `mut` too and holds the value exclusively while it lives.
#[test]
fn a_called_mut_capture_makes_the_closure_mut() {
    let errors = semantic_errors(
        "func want(f: () -> void) { f() }
func main() -> i32 {
    mut c = 0
    val f = || -> void { c += 1 }
    val h = || -> void { f() }
    want(h)
    f()
    h()
    0
}",
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::Mismatch { .. })),
        "{errors:?}"
    );
    assert!(
        errors.iter().any(
            |e| matches!(e, TypeError::CannotMutablyBorrowWhileBorrowed { name, .. } if name == "f")
        ),
        "{errors:?}"
    );
}

/// A `Copy` value the body only reads is copied, so the binding stays free to change.
#[test]
fn a_read_only_copy_capture_holds_no_borrow() {
    let errors = semantic_errors(
        "func main() -> i32 {
    mut x = 1
    val f = |y: i32| -> i32 { x + y }
    x = 2
    f(x)
}",
    );
    assert!(errors.is_empty(), "{errors:?}");
}

/// A `&mut self` call on a capture writes it: the closure borrows it exclusively.
#[test]
fn a_mutating_method_on_a_capture_borrows_it_exclusively() {
    let errors = semantic_errors(
        "func main() -> i32 {
    mut v: Vec<i32> = Vec::new()
    val push = |x: i32| -> void { v.push(x) }
    push(1)
    v.len() as i32
}",
    );
    assert!(
        errors.iter().any(
            |e| matches!(e, TypeError::CannotUseWhileMutablyBorrowed { name, .. } if name == "v")
        ),
        "{errors:?}"
    );
}

/// A `move` closure takes its non-`Copy` captures, and one that gives a capture away
/// is `once`: its binding is used up by the first call.
#[test]
fn a_move_closure_owns_its_captures_and_a_consuming_one_is_called_once() {
    let errors = semantic_errors(
        "func consume(s: string) -> u64 { s.len() }
func main() -> i32 {
    val s = \"a\" + \"b\"
    val f = move || -> u64 { consume(s) }
    val n = s.len()
    val a = f()
    (a + f()) as i32
}",
    );
    let moved: Vec<&str> = errors
        .iter()
        .filter_map(|e| match e {
            TypeError::UseOfMovedValue { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(moved, ["s", "f"], "{errors:?}");
}

/// A capture the body moves out is taken by value without `move`, and only that one:
/// the source is gone from the closure on, its neighbour is still borrowed, and the
/// closure can run once.
#[test]
fn a_moved_capture_is_taken_by_value_and_its_neighbours_stay_borrowed() {
    let errors = semantic_errors(
        "func consume(s: string) -> u64 { s.len() }
func main() -> i32 {
    val s = \"a\" + \"b\"
    val kept = \"c\" + \"d\"
    val f = || -> u64 { consume(s) + kept.len() }
    val n = s.len() + kept.len()
    val a = f()
    (a + f() + n) as i32
}",
    );
    let moved: Vec<&str> = errors
        .iter()
        .filter_map(|e| match e {
            TypeError::UseOfMovedValue { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(moved, ["s", "f"], "{errors:?}");
}

/// The body's move meets a live borrow of the capture, and taking the capture must not
/// report the same conflict a second time.
#[test]
fn moving_a_borrowed_capture_is_reported_once() {
    let errors = semantic_errors(
        "func consume(s: string) -> u64 { s.len() }
func main() -> i32 {
    val s = \"a\" + \"b\"
    val r = &s
    val f = || -> u64 { consume(s) }
    println(r)
    0
}",
    );
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(matches!(
        errors[0],
        TypeError::CannotMoveWhileBorrowed { .. }
    ));
}

/// A built-in calls its function per element, so one that gives a capture away would
/// give it away again on the second element.
#[test]
fn a_once_function_is_refused_where_a_built_in_calls_per_element() {
    for head in ["move |x: f32| -> f32 {", "|x: f32| -> f32 {"] {
        let errors = semantic_errors(&format!(
            "func consume(s: string) -> u64 {{ s.len() }}
func main() -> i32 {{
    val s = \"a\" + \"b\"
    val t: Tensor<f32, [2]> = Tensor::zeros()
    val u = t.map({head}
        val n = consume(s)
        x
    }})
    0
}}"
        ));
        assert!(
            errors
                .iter()
                .any(|e| matches!(e, TypeError::OnceFunctionPerElement { .. })),
            "{head}: {errors:?}"
        );
    }
}

/// A `mut` function-typed parameter is lent exclusively, so neither it nor a closure
/// over it may leave the call.
#[test]
fn a_mut_function_parameter_cannot_leave_the_call() {
    for body in ["f", "|| f()", "move || f()"] {
        let errors = semantic_errors(&format!(
            "func keep(f: mut () -> i32) -> mut () -> i32 {{ {body} }}
func main() -> i32 {{ 0 }}"
        ));
        assert!(
            errors
                .iter()
                .any(|e| matches!(e, TypeError::ScopeBoundClosureStored { .. })),
            "{body}: {errors:?}"
        );
    }
}

/// A borrowing closure is a holder: it may be stored while its borrowee outlives the
/// place, and each store is checked against the scope that declares the borrowee.
#[test]
fn a_borrowing_closure_may_be_stored_where_its_borrowee_lives() {
    for stored in [
        "mut g = |x: i32| -> u64 { 0 }\n    g = |x: i32| -> u64 { s.len() }",
        "val f = |x: i32| -> u64 { s.len() }\n    val pair = (f, 1)",
        "val g = {\n        |x: i32| -> u64 { s.len() }\n    }",
    ] {
        let errors = semantic_errors(&format!(
            "func main() -> i32 {{
    val s = \"a\" + \"b\"
    {stored}
    0
}}"
        ));
        assert!(errors.is_empty(), "{stored}: {errors:?}");
    }
}

/// A parameter with no annotation takes its type from the function type the context
/// gives the literal, and the body's result is the closure's return type.
#[test]
fn a_closure_takes_its_signature_from_its_context() {
    let errors = semantic_errors(
        "func twice(f: (i32) -> i32, x: i32) -> i32 { f(f(x)) }
func main() -> i32 {
    val square: (i32) -> i32 = |x| x * x
    val wide = |x: i32| {
        val y = x * 2
        y as i64
    }
    val w: i64 = wide(3)
    twice(|x| x + 1, square(2))
}",
    );
    assert!(errors.is_empty(), "{errors:?}");
}

/// A closure holding a reference from a parameter may leave its call, copied or taken by
/// `move`, as the reference itself may (LIM-264). It may not be stored where a caller does
/// not keep the reference: a holder of function values only takes no `&` argument. One
/// over a local's slot is refused as a borrow of that local.
#[test]
fn a_closure_holding_a_parameter_reference_may_be_returned() {
    for body in [
        "|| s.len()",
        "move || s.len()",
        "{\n    val r = s\n    move || r.len()\n}",
    ] {
        let errors = semantic_errors(&format!(
            "struct H {{ f: () -> u64 }}
func len_of(s: &string) -> () -> u64 {{ {body} }}
func held(s: &string) -> H {{ H {{ f: || s.len() }} }}
func main() -> i32 {{ 0 }}"
        ));
        assert!(errors.is_empty(), "{body}: {errors:?}");
    }
    for item in [
        "func keep(h: &mut H, s: &string) { h.f = move || s.len() }",
        "struct P { n: string }\nfunc keep(h: &mut H, p: &P) {\n    val r = &p.n\n    h.f = move || r.len()\n}",
        "func put(h: &mut H, f: () -> u64) { h.f = f }\nfunc keep(h: &mut H, s: &string) { put(h, || s.len()) }",
        "impl H {\n    func keep(&mut self, s: &string) { self.f = || s.len() }\n}",
    ] {
        let errors = semantic_errors(&format!(
            "struct H {{ f: () -> u64 }}\n{item}\nfunc main() -> i32 {{ 0 }}"
        ));
        assert!(
            errors
                .iter()
                .any(|e| matches!(e, TypeError::StoresBorrowOfUnnamedLifetime { .. })),
            "{item}: {errors:?}"
        );
    }
    // A function value goes in, and so does the closure once both types name a lifetime.
    let errors = semantic_errors(
        "struct H { f: () -> u64 }
struct G<'a> { f: () -> u64, r: &'a string }
func put(h: &mut H, f: () -> u64) { h.f = f }
func keep<'a>(g: &mut G<'a>, s: &'a string) { g.f = || s.len() }
func main() -> i32 { 0 }",
    );
    assert!(errors.is_empty(), "{errors:?}");
    let errors = semantic_errors(
        "func len_of(s: string) -> () -> u64 { || s.len() }
func main() -> i32 { 0 }",
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::ReturnsReferenceToLocal { .. })),
        "{errors:?}"
    );
}
