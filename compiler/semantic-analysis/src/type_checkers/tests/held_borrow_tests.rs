//! Borrows held inside a value: a struct field, an enum payload, `Option<&T>`, a tuple or
//! array element. The value's binding holds them, so the borrowee rules, the scope rule
//! and the returned-reference rule all see them.

use super::semantic_errors;
use crate::errors::TypeError;

/// `Option` is prelude source, which these programs do not load, so they declare it.
const DECLS: &str = "
enum Option<T> { Some(T), None }
struct H<'a> { r: &'a string }
enum E<'a, T> { A(&'a T), B(T) }
func first(s: &string) -> Option<&string> { Option::Some(s) }
func set(h: &mut H, s: &string) { h.r = s }
";

fn errors_of(body: &str) -> Vec<TypeError> {
    semantic_errors(&format!("{DECLS}{body}"))
}

fn outlives(errors: &[TypeError], place: &str) -> bool {
    errors
        .iter()
        .any(|e| matches!(e, TypeError::BorrowOutlivesPlace { place: p, .. } if p == place))
}

#[test]
fn a_struct_holding_a_borrow_freezes_its_borrowee() {
    let errors = errors_of(
        "func main() -> i32 {
    mut s = \"hi\"
    val h = H { r: &s }
    s = \"bye\"
    val t = s
    val m = &mut s
    h.r.len() as i32
}",
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::CannotAssignWhileBorrowed { name, .. } if name == "s")),
        "{errors:?}"
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::CannotMoveWhileBorrowed { name, .. } if name == "s")),
        "{errors:?}"
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::CannotMutablyBorrowWhileBorrowed { .. })),
        "{errors:?}"
    );
}

#[test]
fn every_holder_shape_takes_the_borrow() {
    // A variant constructor, a call result, a tuple, an array and a struct-variant
    // literal each hold `s`, so moving it afterwards is refused once per holder.
    for init in [
        "E::A(&s)",
        "first(&s)",
        "(&s, 1)",
        "[&s, &s]",
        "{ val inner = H { r: &s }\n inner }",
    ] {
        let errors = errors_of(&format!(
            "func main() -> i32 {{
    val s = \"hi\"
    val held = {init}
    val t = s
    0
}}"
        ));
        assert!(
            errors
                .iter()
                .any(|e| matches!(e, TypeError::CannotMoveWhileBorrowed { .. })),
            "`val held = {init}` must keep `s` borrowed; got {errors:?}"
        );
    }
}

#[test]
fn a_holder_releases_its_borrow_with_its_scope() {
    let errors = errors_of(
        "func main() -> i32 {
    val s = \"hi\"
    {
        val h = H { r: &s }
    }
    val t = s
    t.len() as i32
}",
    );
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn a_holder_may_not_outlive_its_borrowee() {
    for store in ["h = H { r: &s }", "h.r = &s", "set(&mut h, &s)"] {
        let errors = errors_of(&format!(
            "func main() -> i32 {{
    val t = \"x\"
    mut h = H {{ r: &t }}
    {{
        val s = \"a\" + \"b\"
        {store}
    }}
    h.r.len() as i32
}}"
        ));
        assert!(
            outlives(&errors, "s"),
            "`{store}` must be refused; got {errors:?}"
        );
    }
}

#[test]
fn a_holder_in_the_borrowee_scope_is_accepted() {
    for store in ["h = H { r: &s }", "h.r = &s", "set(&mut h, &s)"] {
        let errors = errors_of(&format!(
            "func main() -> i32 {{
    val t = \"x\"
    val s = \"a\" + \"b\"
    mut h = H {{ r: &t }}
    {store}
    h.r.len() as i32
}}"
        ));
        assert!(
            errors.is_empty(),
            "`{store}` must be accepted; got {errors:?}"
        );
    }
}

#[test]
fn test_bug_109_a_reference_assigned_in_an_inner_block_is_refused() {
    let errors = semantic_errors(
        "func main() -> i32 {
    val t: Vec<i32> = Vec::new()
    mut b: &Vec<i32> = &t
    {
        mut v: Vec<i32> = Vec::new()
        v.push(41)
        b = &v
    }
    return b[0]
}",
    );
    assert!(outlives(&errors, "v"), "{errors:?}");
}

#[test]
fn a_pattern_binding_carries_the_scrutinee_borrow() {
    let errors = errors_of(
        "func main() -> i32 {
    val t = \"x\"
    mut out = &t
    {
        val s = \"a\" + \"b\"
        val o = Option::Some(&s)
        match o { Option::Some(r) => { out = r }, Option::None => {} }
    }
    out.len() as i32
}",
    );
    assert!(outlives(&errors, "s"), "{errors:?}");
}

#[test]
fn test_bug_099_a_struct_returned_through_a_binding_is_checked() {
    let errors = errors_of(
        "func make() -> H {
    val s = \"he\" + \"llo\"
    val h = H { r: &s }
    h
}
func main() -> i32 { 0 }",
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::ReturnsReferenceToLocal { name, .. } if name == "s")),
        "{errors:?}"
    );
}

#[test]
fn returning_what_a_local_holder_borrows_is_refused() {
    for tail in [
        "h.r",
        "o ?? &t",
        "match o { Option::Some(r) => r, Option::None => &t }",
        "s.slice(0..1)",
    ] {
        let errors = errors_of(&format!(
            "func pick(t: &string) -> &string {{
    val s = \"he\" + \"llo\"
    val h = H {{ r: &s }}
    val o = Option::Some(&s)
    {tail}
}}
func main() -> i32 {{ 0 }}"
        ));
        assert!(
            errors
                .iter()
                .any(|e| matches!(e, TypeError::ReturnsReferenceToLocal { .. })),
            "returning `{tail}` must be refused; got {errors:?}"
        );
    }
}

#[test]
fn returning_a_holder_of_parameter_borrows_is_accepted() {
    let errors = errors_of(
        "func wrap<'a>(s: &'a string) -> H<'a> {
    val h = H { r: s }
    h
}
func pass(s: &string) -> Option<&string> {
    val o = first(s)
    o
}
func main() -> i32 {
    val s = \"hi\"
    val h = wrap(&s)
    val o = pass(&s)
    h.r.len() as i32 + (o ?? &s).len() as i32
}",
    );
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn storing_a_local_borrow_through_a_parameter_is_refused() {
    let errors = errors_of(
        "func fill(h: &mut H, r: &mut &string, keep: &string) {
    val s = \"a\" + \"b\"
    h.r = &s
    *r = &s
    h.r = keep
}
func main() -> i32 { 0 }",
    );
    let stores = errors
        .iter()
        .filter(|e| matches!(e, TypeError::StoresReferenceToLocal { name, .. } if name == "s"))
        .count();
    assert_eq!(stores, 2, "{errors:?}");
}

#[test]
fn a_type_lifetime_must_be_declared() {
    let errors = semantic_errors("struct H<'a> { r: &'b string }\nfunc main() -> i32 { 0 }");
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::UndeclaredLifetime { name, .. } if name == "b")),
        "{errors:?}"
    );
    let errors = semantic_errors("enum E<'a> { A(&'a string) }\nfunc main() -> i32 { 0 }");
    assert!(errors.is_empty(), "{errors:?}");
}

fn escapes(errors: &[TypeError], param: &str, holder: &str) -> bool {
    errors.iter().any(|e| {
        matches!(e, TypeError::ClosureParamOutlivesCall { param: p, holder: h, .. }
            if p == param && h == holder)
    })
}

#[test]
fn regression_bug_183_a_closure_reference_parameter_may_not_reach_a_capture() {
    let errors = errors_of(
        "func main() -> i32 {
    mut held: Vec<&string> = Vec::new()
    mut slot: Option<&string> = Option::None
    val outer = \"o\"
    mut r: &string = &outer
    mut boxes: Vec<H> = Vec::new()
    mut keep = |x: &string| -> i32 {
        held.push(x)
        slot = Option::Some(x)
        r = x
        boxes.push(H { r: x })
        1
    }
    val s = \"hi\"
    keep(&s)
}",
    );
    for holder in ["held", "slot", "r", "boxes"] {
        assert!(escapes(&errors, "x", holder), "{holder}: {errors:?}");
    }
}

#[test]
fn regression_bug_183_a_closure_may_return_or_locally_hold_its_parameter() {
    let errors = errors_of(
        "func main() -> i32 {
    val f = |x: &string| -> &string { x }
    val g = |x: &string| -> &string {
        val y = x
        y
    }
    val n = |x: &string, y: &string| -> i32 {
        mut tmp: Vec<&string> = Vec::new()
        tmp.push(x)
        tmp.push(y)
        tmp.len() as i32
    }
    val s = \"hi\"
    f(&s).len() as i32 + g(&s).len() as i32 + n(&s, &s)
}",
    );
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn regression_bug_184_a_call_lends_a_stored_function_argument_to_the_capture() {
    let errors = errors_of(
        "func double(x: i32) -> i32 { x * 2 }
func main() -> i32 {
    mut stored: (i32) -> i32 = double
    {
        mut set = |f: (i32) -> i32| { stored = f }
        set(double)
        {
            val s = \"hi\"
            set(|x: i32| -> i32 { x + s.len() as i32 })
        }
    }
    stored(1)
}",
    );
    let outlives = |e: &TypeError| {
        matches!(e, TypeError::BorrowOutlivesPlace { place, holder, .. }
            if place == "s" && holder == "stored")
    };
    assert!(errors.iter().any(outlives), "{errors:?}");
    assert_eq!(errors.len(), 1, "{errors:?}");
}

/// A call argument that is itself a call returning a value no borrow fits in (`id(&t)` gives
/// an `i32`, `s.clone()` a `string`) hands the outer result nothing, as binding it first does.
/// An argument that does carry a borrow still freezes its borrowee.
#[test]
fn regression_a_call_result_that_holds_no_borrow_lends_nothing_to_an_outer_call() {
    let errors = errors_of(
        "func id(x: &i32) -> i32 { *x }
func make(n: i32) -> () -> i32 { move || n }
func owned(s: string) -> () -> u64 { move || s.len() }
func main() -> i32 {
    mut t = 3
    val f = make(id(&t))
    t = 4
    val s = \"hi\".clone()
    val g = owned(s.clone())
    val u = s
    val p = (first(&u), id(&t))
    t = 5
    f() + g() as i32 + t
}",
    );
    assert!(errors.is_empty(), "{errors:?}");

    let errors = errors_of(
        "func keep(s: &string) -> () -> u64 { move || s.len() }
func pass(s: &string) -> &string { s }
func main() -> i32 {
    mut s = \"hi\"
    val f = keep(pass(&s))
    s = \"bye\"
    f() as i32
}",
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::CannotAssignWhileBorrowed { name, .. } if name == "s")),
        "{errors:?}"
    );
}

/// A call returning an enum or struct with a function value in it keeps the borrows its
/// arguments took, as a call returning the function value does: moving `s` later in the same
/// argument list left the closure in the `Option` reading freed memory.
#[test]
fn regression_a_function_value_inside_an_argument_keeps_its_borrow_for_the_call() {
    for (wrapped, decls) in [
        ("Option::Some(|| s.len())", ""),
        (
            "wrap(|| s.len())",
            "struct B { f: () -> u64 }\nfunc wrap(f: () -> u64) -> B { B { f: f } }\n",
        ),
    ] {
        let errors = errors_of(&format!(
            "{decls}func take<T>(o: T, s: string) -> u64 {{ s.len() }}
func main() -> i32 {{
    val s = \"hello\".clone()
    take({wrapped}, s) as i32
}}"
        ));
        assert!(
            errors.iter().any(
                |e| matches!(e, TypeError::CannotMoveWhileBorrowed { name, .. } if name == "s")
            ),
            "{wrapped}: {errors:?}"
        );
    }
}
