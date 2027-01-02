// Moves and borrows a method's receiver takes: `&mut self` and by-value `self`.

use super::errors;

#[test]
fn mut_self_method_type_checks_and_allows_field_write() {
    // A `&mut self` method may assign to `self.field`, and calling it on
    // a `mut` binding is sound.
    let errs = errors(
        r#"
            struct Counter { value: i32 }
            impl Counter {
                func increment(&mut self) { self.value = self.value + 1 }
            }
            func main() -> i32 {
                mut c = Counter { value: 0 }
                c.increment()
                return 0
            }
            "#,
    );
    assert!(errs.is_empty(), "&mut self must type-check; got {errs:?}");
}

#[test]
fn mut_self_field_write_through_self_in_ref_self_is_rejected() {
    // A `&self` method is read-only: assigning to `self.field` must fail.
    let errs = errors(
        r#"
            struct Counter { value: i32 }
            impl Counter {
                func bad(&self) { self.value = 1 }
            }
            func main() -> i32 { 0 }
            "#,
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("immutable") || e.contains("cannot assign")),
        "writing self.field in a &self method must be rejected; got {errs:?}"
    );
}

#[test]
fn mut_self_on_immutable_binding_is_rejected() {
    let errs = errors(
        r#"
            struct Counter { value: i32 }
            impl Counter {
                func increment(&mut self) { self.value = self.value + 1 }
            }
            func main() -> i32 {
                val c = Counter { value: 0 }
                c.increment()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("cannot mutably borrow 'c'")),
        "calling &mut self on a val must be rejected; got {errs:?}"
    );
}

#[test]
fn mut_self_call_while_shared_borrowed_is_rejected() {
    let errs = errors(
        r#"
            struct Counter { value: i32 }
            impl Counter {
                func increment(&mut self) { self.value = self.value + 1 }
            }
            func main() -> i32 {
                mut c = Counter { value: 0 }
                val r = &c
                c.increment()
                return r.value
            }
            "#,
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("cannot borrow 'c' as mutable")),
        "calling &mut self while shared-borrowed must conflict; got {errs:?}"
    );
}

#[test]
fn mut_self_on_field_of_immutable_binding_is_rejected() {
    // Mutating `o.inner` through a `&mut self` method needs the *root* binding
    // `o` to be mutable; a `val` root is rejected. Semantic-only: nested
    // struct fields are not lowered yet, so this exercises the check in isolation.
    let errs = errors(
        r#"
            struct Inner { v: i32 }
            struct Outer { inner: Inner }
            impl Inner {
                func bump(&mut self) { self.v = self.v + 1 }
            }
            func main() -> i32 {
                val o = Outer { inner: Inner { v: 0 } }
                o.inner.bump()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("cannot mutably borrow 'o'")),
        "a &mut self call rooted in a val binding must be rejected; got {errs:?}"
    );
}

#[test]
fn mut_self_on_temporary_receiver_is_rejected() {
    // A call-result receiver has no place to borrow, so a `&mut self` call on it
    // is rejected like any `&mut` of a temporary value.
    let errs = errors(
        r#"
            struct C { v: i32 }
            impl C {
                func new() -> C { C { v: 0 } }
                func bump(&mut self) { self.v = self.v + 1 }
            }
            func main() -> i32 {
                C::new().bump()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("cannot borrow")),
        "a &mut self call on a temporary must be rejected; got {errs:?}"
    );
}

#[test]
fn a_consuming_call_moves_its_receiver() {
    let errs = errors(
        r#"
            struct Wrapper { label: string }
            impl Wrapper {
                func unwrap(self) -> string { self.label }
            }
            func main() -> i32 {
                val w = Wrapper { label: "x" }
                val a = w.unwrap()
                val b = w.unwrap()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("use of moved value 'w'")),
        "a consuming call must move its receiver; got {errs:?}"
    );
}

#[test]
fn a_copy_receiver_is_not_consumed() {
    // `self` on a `Copy` struct duplicates rather than moves, which is what lets an
    // operator-trait method keep its operand usable after the call.
    let errs = errors(
        r#"
            @derive(Copy, Clone)
            struct P { v: i32 }
            impl P {
                func into_v(self) -> i32 { self.v }
            }
            func main() -> i32 {
                val p = P { v: 1 }
                val a = p.into_v()
                return p.into_v()
            }
            "#,
    );
    assert!(
        errs.is_empty(),
        "a Copy receiver is not consumed; got {errs:?}"
    );
}

#[test]
fn a_borrowing_method_cannot_consume_its_receiver() {
    let errs = errors(
        r#"
            struct Wrapper { label: string }
            impl Wrapper {
                func unwrap(self) -> string { self.label }
                func leak(&self) -> string { self.unwrap() }
            }
            func main() -> i32 { 0 }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("cannot move out of 'self'")),
        "a `&self` body owns nothing to give away; got {errs:?}"
    );
}

#[test]
fn a_consuming_method_may_move_a_field_out_of_self() {
    let errs = errors(
        r#"
            struct Wrapper { label: string }
            impl Wrapper {
                func unwrap(self) -> string { self.label }
            }
            func main() -> i32 { 0 }
            "#,
    );
    assert!(
        errs.is_empty(),
        "a consuming receiver owns its fields; got {errs:?}"
    );
}

#[test]
fn a_reference_receiver_cannot_be_consumed() {
    let errs = errors(
        r#"
            struct Wrapper { label: string }
            impl Wrapper {
                func unwrap(self) -> string { self.label }
            }
            func take(w: &Wrapper) -> string { w.unwrap() }
            func main() -> i32 { 0 }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("cannot move out of 'w'")),
        "a `&Wrapper` parameter owns nothing to give away; got {errs:?}"
    );
}

#[test]
fn a_consuming_method_may_not_return_a_reference_into_self() {
    // The receiver is destroyed when the method returns, so a borrow of it would
    // outlive the value it points at.
    let errs = errors(
        r#"
            struct Wrapper { label: string }
            impl Wrapper {
                func peek(self) -> &string { &self.label }
            }
            func main() -> i32 { 0 }
            "#,
    );
    assert!(
        !errs.is_empty(),
        "a reference into a consumed receiver must be rejected; got {errs:?}"
    );
}
