mod receivers;

use crate::type_check;
use syntax_parsing::parse;

fn errors(source: &str) -> Vec<String> {
    let ast = parse(source).expect("source should parse");
    match type_check(&ast) {
        Ok(_) => Vec::new(),
        Err(errs) => errs.iter().map(|e| e.to_string()).collect(),
    }
}

#[test]
fn move_then_use_is_rejected() {
    let errs = errors(
        r#"
            func main() -> i32 {
                val s1: string = "Hello"
                val s2: string = s1
                val n: u64 = s1.len()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("use of moved value 's1'")),
        "expected use-of-moved diagnostic, got {errs:?}"
    );
}

#[test]
fn move_into_call_then_use_is_rejected() {
    let errs = errors(
        r#"
            func consume(s: string) -> i32 { 0 }
            func main() -> i32 {
                val greeting: string = "Hi"
                val r: i32 = consume(greeting)
                val n: u64 = greeting.len()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("use of moved value 'greeting'")),
        "expected use-of-moved diagnostic, got {errs:?}"
    );
}

#[test]
fn clone_does_not_move_receiver() {
    let errs = errors(
        r#"
            func main() -> i32 {
                val a: string = "hello"
                val b: string = a.clone()
                if a == b {
                    return 1
                }
                return 0
            }
            "#,
    );
    assert!(errs.is_empty(), "clone must not move; got {errs:?}");
}

#[test]
fn copy_scalars_do_not_move() {
    let errs = errors(
        r#"
            func main() -> i32 {
                val a: i32 = 5
                val b: i32 = a
                val c: i32 = a + b
                return c
            }
            "#,
    );
    assert!(errs.is_empty(), "scalars are Copy; got {errs:?}");
}

#[test]
fn a_move_in_one_branch_is_a_move_after_the_branch() {
    // `s` is moved only when the `if` runs its arm, so after the `if` it may be gone
    // and the later read is a use of a moved value. Accepting it read a buffer the
    // callee had already released.
    let errs = errors(
        r#"
            func consume(s: string) -> i32 { 0 }
            func main() -> i32 {
                val s: string = "hi"
                if true {
                    val r: i32 = consume(s)
                }
                val n: u64 = s.len()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("use of moved value 's'")),
        "a conditional move must reach past the branch; got {errs:?}"
    );
}

#[test]
fn a_move_in_a_branch_that_leaves_does_not_reach_past_it() {
    // The arm that moved `s` returns, so every path reaching the read kept `s`. The
    // same holds for a sibling arm, for a `match` arm, and for an arm that gives
    // the binding a fresh value before it ends.
    let errs = errors(
        r#"
            enum E { A, B }
            func consume(s: string) -> i32 { 0 }
            func main() -> i32 {
                mut s: string = "hi"
                val e = E::A
                if false {
                    return consume(s)
                } else if true {
                    val r: i32 = consume(s)
                    s = "again"
                }
                match e {
                    E::A => { return consume(s) },
                    E::B => {}
                }
                return s.len() as i32
            }
            "#,
    );
    assert!(errs.is_empty(), "no path moved `s`; got {errs:?}");
}

#[test]
fn a_move_in_one_match_arm_is_a_move_after_the_match() {
    let errs = errors(
        r#"
            enum E { A, B }
            func consume(s: string) -> i32 { 0 }
            func main() -> i32 {
                val s: string = "hi"
                val e = E::A
                val k = match e {
                    E::A => consume(s),
                    E::B => 1
                }
                return s.len() as i32 + k
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("use of moved value 's'")),
        "a move in one arm must reach past the match; got {errs:?}"
    );
}

#[test]
fn non_copy_struct_move_then_use_is_rejected() {
    let errs = errors(
        r#"
            struct Point { x: i32, y: i32 }
            func main() -> i32 {
                val a = Point { x: 1, y: 2 }
                val b = a
                val r = a.x
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("use of moved value 'a'")),
        "a non-Copy struct must move; got {errs:?}"
    );
}

#[test]
fn copy_struct_does_not_move() {
    let errs = errors(
        r#"
            @derive(Copy, Clone)
            struct Point { x: i32, y: i32 }
            func main() -> i32 {
                val a = Point { x: 1, y: 2 }
                val b = a
                val r = a.x
                return 0
            }
            "#,
    );
    assert!(errs.is_empty(), "a Copy struct must not move; got {errs:?}");
}

#[test]
fn move_in_a_tail_expression_is_counted_once() {
    // The tail expression is the implicit return, and it is the last use of `p`.
    // Checking it twice would see the move it performed itself.
    let errs = errors(
        r#"
            struct Point { x: i32, y: i32 }
            func total(p: Point) -> i32 { p.x + p.y }
            func main() -> i32 {
                val p = Point { x: 1, y: 2 }
                total(p)
            }
            "#,
    );
    assert!(
        errs.is_empty(),
        "a move in the tail expression must not report itself; got {errs:?}"
    );
}

#[test]
fn move_in_a_tail_method_expression_is_counted_once() {
    let errs = errors(
        r#"
            struct Sink { n: i32 }
            impl Sink {
                func swallow(&self, s: string) -> i32 { self.n }
            }
            func main() -> i32 {
                val s: Sink = Sink { n: 1 }
                val text: string = "hi"
                s.swallow(text)
            }
            "#,
    );
    assert!(
        errs.is_empty(),
        "a move in a tail method call must not report itself; got {errs:?}"
    );
}

#[test]
fn a_real_use_after_move_in_a_tail_expression_is_reported_once() {
    // The genuine error still fires, and only once, since the tail is no
    // longer checked twice.
    let errs = errors(
        r#"
            func consume(s: string) -> i32 { 0 }
            func main() -> i32 {
                val s: string = "hi"
                val first: i32 = consume(s)
                consume(s)
            }
            "#,
    );
    let moved: Vec<_> = errs
        .iter()
        .filter(|e| e.contains("use of moved value 's'"))
        .collect();
    assert_eq!(
        moved.len(),
        1,
        "expected exactly one use-of-moved diagnostic, got {errs:?}"
    );
}

#[test]
fn derive_copy_with_non_copy_field_is_rejected() {
    let errs = errors(
        r#"
            @derive(Copy)
            struct Holder { name: string }
            func main() -> i32 { 0 }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("cannot be `Copy`")),
        "Copy with a string field must be rejected; got {errs:?}"
    );
}

#[test]
fn struct_clone_does_not_move_receiver() {
    let errs = errors(
        r#"
            @derive(Clone)
            struct Point { x: i32, y: i32 }
            func main() -> i32 {
                val a = Point { x: 1, y: 2 }
                val b = a.clone()
                val r = a.x
                return r
            }
            "#,
    );
    assert!(
        errs.is_empty(),
        "clone must not move the receiver; got {errs:?}"
    );
}

#[test]
fn clone_on_non_clone_struct_is_rejected() {
    let errs = errors(
        r#"
            struct Point { x: i32, y: i32 }
            func main() -> i32 {
                val a = Point { x: 1, y: 2 }
                val b = a.clone()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("method") || e.contains("clone")),
        "clone on a non-Clone struct must be rejected; got {errs:?}"
    );
}

#[test]
fn borrowing_a_string_does_not_move_it() {
    // Passing `&s` borrows rather than moves, so `s` stays usable afterward.
    let errs = errors(
        r#"
            func describe(s: &string) -> u64 { s.len() }
            func main() -> i32 {
                val s: string = "hello"
                val n: u64 = describe(&s)
                val m: u64 = describe(&s)
                return 0
            }
            "#,
    );
    assert!(errs.is_empty(), "borrowing must not move; got {errs:?}");
}

#[test]
fn borrowing_a_struct_does_not_move_it() {
    let errs = errors(
        r#"
            struct Point { x: i32, y: i32 }
            func read(p: &Point) -> i32 { p.x }
            func main() -> i32 {
                val pt = Point { x: 1, y: 2 }
                val a: i32 = read(&pt)
                val b: i32 = read(&pt)
                return 0
            }
            "#,
    );
    assert!(
        errs.is_empty(),
        "borrowing a struct must not move it; got {errs:?}"
    );
}

#[test]
fn borrowing_a_temporary_is_rejected() {
    let errs = errors(
        r#"
            func main() -> i32 {
                val r = &5
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("cannot borrow")),
        "borrowing a literal must be rejected; got {errs:?}"
    );
}

#[test]
fn mutable_borrow_of_a_mut_binding_is_accepted() {
    // `&mut` of a `mut` binding type-checks, and `*r` reads/writes through it.
    let errs = errors(
        r#"
            func main() -> i32 {
                mut x: i32 = 5
                val r: &mut i32 = &mut x
                *r = 9
                return *r
            }
            "#,
    );
    assert!(
        errs.is_empty(),
        "&mut of a mut binding is valid; got {errs:?}"
    );
}

#[test]
fn mutable_borrow_of_a_val_binding_is_rejected() {
    let errs = errors(
        r#"
            func main() -> i32 {
                val x: i32 = 5
                val r: &mut i32 = &mut x
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("cannot mutably borrow")),
        "&mut of a val must be rejected; got {errs:?}"
    );
}

#[test]
fn dereferencing_a_non_reference_is_rejected() {
    let errs = errors(
        r#"
            func main() -> i32 {
                val x: i32 = 5
                val y: i32 = *x
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("cannot dereference")),
        "deref of a non-reference must be rejected; got {errs:?}"
    );
}

#[test]
fn writing_through_an_immutable_reference_is_rejected() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut x: i32 = 5
                val r: &i32 = &x
                *r = 9
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("immutable reference")),
        "writing through &T must be rejected; got {errs:?}"
    );
}

#[test]
fn moving_a_field_marks_the_whole_binding() {
    // A struct with a field moved out is partially moved and unusable as a
    // whole, so the root binding is what the diagnostic names.
    let errs = errors(
        r#"
            struct Holder { name: string }
            func consume(s: string) -> i32 { 0 }
            func main() -> i32 {
                val h = Holder { name: "hi" }
                val r: i32 = consume(h.name)
                val n: u64 = h.name.len()
                return 0
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("use of moved value 'h'")),
        "a moved-out field must move its struct; got {errs:?}"
    );
}

#[test]
fn moving_a_copy_field_moves_nothing() {
    let errs = errors(
        r#"
            struct Point { x: i32, y: i32 }
            func consume(v: i32) -> i32 { v }
            func main() -> i32 {
                val p = Point { x: 1, y: 2 }
                val r: i32 = consume(p.x)
                return p.y
            }
            "#,
    );
    assert!(errs.is_empty(), "a Copy field moves nothing; got {errs:?}");
}

#[test]
fn moving_a_field_out_of_a_borrowed_receiver_is_rejected() {
    let errs = errors(
        r#"
            struct Holder { name: string }
            func consume(s: string) -> i32 { 0 }
            impl Holder {
                func give(&self) -> i32 { consume(self.name) }
            }
            func main() -> i32 { 0 }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("cannot move out of 'self'")),
        "a &self receiver owns nothing to give away; got {errs:?}"
    );
}

#[test]
fn reading_a_borrowee_while_mutably_borrowed_is_rejected() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut n: i32 = 1
                val r: &mut i32 = &mut n
                val read: i32 = n
                *r = 5
                return 0
            }
            "#,
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("cannot use 'n' while it is mutably borrowed")),
        "reading a place under a live &mut must be rejected; got {errs:?}"
    );
}

#[test]
fn reading_a_borrowee_while_shared_borrowed_is_accepted() {
    let errs = errors(
        r#"
            func main() -> i32 {
                val n: i32 = 1
                val r: &i32 = &n
                val read: i32 = n
                return read + *r
            }
            "#,
    );
    assert!(
        errs.is_empty(),
        "a shared borrow must still allow reads; got {errs:?}"
    );
}

#[test]
fn moving_a_borrowee_while_shared_borrowed_is_rejected() {
    let errs = errors(
        r#"
            func consume(s: string) -> u64 { s.len() }
            func main() -> i32 {
                val s: string = "hello"
                val b: &string = &s
                val n: u64 = consume(s)
                return 0
            }
            "#,
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("cannot move out of 's' while it is borrowed")),
        "moving out from under a live & must be rejected; got {errs:?}"
    );
}

#[test]
fn moving_a_borrowed_field_names_the_root_binding() {
    let errs = errors(
        r#"
            struct Holder { name: string }
            func consume(s: string) -> u64 { s.len() }
            func main() -> i32 {
                val h = Holder { name: "hi" }
                val b: &Holder = &h
                val n: u64 = consume(h.name)
                return 0
            }
            "#,
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("cannot move out of 'h' while it is borrowed")),
        "a borrowed struct must not give a field away; got {errs:?}"
    );
}

#[test]
fn assigning_to_a_borrowee_is_rejected() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut n: i32 = 1
                val r: &i32 = &n
                n = 5
                return *r
            }
            "#,
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("cannot assign to 'n' while it is borrowed")),
        "writing a place under a live borrow must be rejected; got {errs:?}"
    );
}

#[test]
fn taking_a_borrow_is_not_a_borrowee_read() {
    // `&x` names `x` in order to borrow it; that is the borrow site's own rule,
    // not an access through the name, so only one diagnostic may fire here.
    let errs = errors(
        r#"
            func main() -> i32 {
                mut n: i32 = 1
                val a: &mut i32 = &mut n
                val b: &mut i32 = &mut n
                return 0
            }
            "#,
    );
    assert!(
        !errs
            .iter()
            .any(|e| e.contains("cannot use 'n' while it is mutably borrowed")),
        "a borrow operand must not report a borrowee read; got {errs:?}"
    );
}

#[test]
fn a_borrow_released_at_scope_exit_frees_the_name() {
    let errs = errors(
        r#"
            func main() -> i32 {
                mut n: i32 = 1
                if true {
                    val r: &mut i32 = &mut n
                    *r = 5
                }
                return n
            }
            "#,
    );
    assert!(
        errs.is_empty(),
        "a borrow that has left scope must not freeze the name; got {errs:?}"
    );
}

#[test]
fn a_transient_borrow_does_not_freeze_the_name_for_the_statement() {
    // `bump(&mut n)` has returned by the time the next operand is evaluated, so
    // its borrow is over even though the statement is not.
    let errs = errors(
        r#"
            func bump(n: &mut i32) -> i32 {
                *n = *n + 1
                return *n
            }
            func combine(a: i32, b: i32) -> i32 { a + b }
            func main() -> i32 {
                mut n: i32 = 1
                return combine(bump(&mut n), n)
            }
            "#,
    );
    assert!(
        errs.is_empty(),
        "a returned call's borrow must not outlive the call; got {errs:?}"
    );
}

#[test]
fn an_operators_borrowed_operand_ends_with_the_operator() {
    // `&y * 2.0` is a fresh tensor holding no borrow, so `y` may move after it in the
    // same expression; a borrow a binding holds still blocks the move.
    let ok = errors(
        r#"
            func main() -> i32 {
                val y: Tensor<f32, [2]> = [1.0, 2.0]
                val a = &y * 2.0 + (1.0 - y)
                return 0
            }
            "#,
    );
    assert!(ok.is_empty(), "the product holds no borrow; got {ok:?}");
    let held = errors(
        r#"
            func main() -> i32 {
                val y: Tensor<f32, [2]> = [1.0, 2.0]
                val r = &y
                val a = r * 2.0 + (1.0 - y)
                return 0
            }
            "#,
    );
    assert!(
        held.iter()
            .any(|e| e.contains("cannot move out of 'y' while it is borrowed")),
        "a held borrow must still block the move; got {held:?}"
    );
}

#[test]
fn reassigning_a_mut_revives_the_binding() {
    let errs = errors(
        r#"
            func consume(s: string) -> i32 { 0 }
            func main() -> i32 {
                mut s: string = "a"
                val r: i32 = consume(s)
                s = "b"
                val n: u64 = s.len()
                return 0
            }
            "#,
    );
    assert!(
        errs.is_empty(),
        "reassignment should clear the moved state; got {errs:?}"
    );
}

#[test]
fn sibling_sub_places_are_moved_independently() {
    let errs = errors(
        r#"
            struct Two { a: string, b: string }
            func main() -> i32 {
                val t: Two = Two { a: "x", b: "y" }
                val first: string = t.a
                val second: string = t.b
                val pair: (string, string) = ("p", "q")
                val left: string = pair.0
                val right: string = pair.1
                return 0
            }
            "#,
    );
    assert!(
        errs.is_empty(),
        "two different elements are two different moves; got {errs:?}"
    );
}

#[test]
fn a_partially_moved_aggregate_may_not_be_read_whole() {
    let errs = errors(
        r#"
            struct Two { a: string, b: string }
            func take(t: Two) -> i32 { 0 }
            func main() -> i32 {
                val t: Two = Two { a: "x", b: "y" }
                val first: string = t.a
                return take(t)
            }
            "#,
    );
    assert!(
        errs.iter().any(|e| e.contains("use of moved value 't'")),
        "the whole value is gone once a part of it is; got {errs:?}"
    );
}

#[test]
fn a_runtime_index_move_takes_the_whole_array() {
    // No static path names the element that left, so the binding as a whole goes.
    let errs = errors(
        r#"
            func main() -> i32 {
                val names: [string; 2] = ["a", "b"]
                mut i: i32 = 0
                val taken: string = names[i]
                val other: string = names[1]
                return 0
            }
            "#,
    );
    assert!(
        errs.iter()
            .any(|e| e.contains("use of moved value 'names'")),
        "a move through a runtime index must be conservative; got {errs:?}"
    );
}
