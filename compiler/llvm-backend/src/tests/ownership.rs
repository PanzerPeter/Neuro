// Who frees a string or a collection: bindings, temporaries, arguments and results.

use super::{function_body, module_ir};
use crate::OptimizationLevelSetting;

/// The number of `__neuro_release` calls emitted in the function named `name`.
fn free_calls(ir: &str, name: &str) -> usize {
    function_body(ir, name)
        .matches("call void @__neuro_release(")
        .count()
}

#[test]
fn an_interpolated_temporary_is_freed() {
    // `println` copies the bytes out to fd 1 and keeps none of them, so both buffers
    // the argument cost (the rendered hole and the joined result) are dead on
    // return. A loop around this is what made the leak unbounded.
    let source = r#"
        func main() -> i32 {
            mut i: i32 = 0
            while i < 3 {
                println("line {i}")
                i += 1
            }
            return 0
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);

    assert!(
        free_calls(&ir, "main") >= 2,
        "the rendered hole and the joined string must both be released:\n{}",
        function_body(&ir, "main")
    );
}

#[test]
fn a_borrowed_argument_is_never_freed() {
    // A literal lives in `.rodata`. Handing that pointer to `free` would abort, so
    // the ownership test has to answer `false` for everything it cannot prove.
    let source = r#"
        func main() -> i32 {
            println("line")
            return 0
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);

    assert_eq!(
        free_calls(&ir, "main"),
        0,
        "a `.rodata` literal must not be freed:\n{}",
        function_body(&ir, "main")
    );
}

#[test]
fn a_heap_initialized_string_binding_is_freed_at_scope_exit() {
    // The binding outlives the statement that built it, so its buffer is released by
    // the scope-exit machinery rather than at the point of use.
    let source = r#"
        func main() -> i32 {
            val greeting = "a" + "b"
            println(greeting)
            return 0
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");

    assert!(
        free_calls(&ir, "main") >= 1,
        "a binding initialized by concatenation owns its buffer:\n{}",
        body
    );
    assert!(
        body.contains("drop.flag"),
        "the release must be flag-guarded, so a moved value is not freed twice:\n{}",
        body
    );
}

/// A `string` release tests the owner bit in the top of its length, so a literal that
/// reaches one is skipped at run time and needs no compile-time proof that it is one.
#[test]
fn a_string_release_tests_the_owner_bit() {
    let source = r#"
        func main() -> i32 {
            val s = "static"
            return s.len() as i32
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    assert!(
        body.contains("icmp slt i64") && body.contains("select i1"),
        "the release must pick the buffer only when the owner bit is set:\n{body}"
    );
}

/// Every reader of a `string`'s length masks the owner bit off, and every allocation
/// sets it.
#[test]
fn a_length_read_masks_the_owner_bit_an_allocation_sets() {
    let source = r#"
        func main() -> i32 {
            val a = "left"
            val s = a + "right"
            return s.len() as i32
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    assert!(
        body.contains(", 9223372036854775807"),
        "`.len()` must mask the owner bit:\n{body}"
    );
    assert!(
        body.contains(", -9223372036854775808"),
        "a concatenation must set the owner bit:\n{body}"
    );
}

#[test]
fn a_reassigned_string_binding_frees_its_prior_buffer() {
    // Two owners pass through one binding, so two buffers are released: the first at
    // the reassignment that displaces it, the second at scope exit.
    let source = r#"
        func main() -> i32 {
            mut s = "a" + "b"
            s = s + "!"
            println(s)
            return 0
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");

    assert_eq!(
        free_calls(&ir, "main"),
        2,
        "the displaced buffer is released as well as the final one:\n{body}"
    );
    assert_eq!(
        body.matches("store i1 true, ptr %drop.flag,").count(),
        2,
        "the declaration arms the flag and the reassignment re-arms it:\n{body}"
    );
}

#[test]
fn a_reassigned_collection_binding_frees_its_prior_buffer() {
    // A collection owns its buffer by type, so the re-armed flag is unconditional and
    // both the displaced and the final vector are released.
    let source = r#"
        func main() -> i32 {
            mut v: Vec<i32> = Vec::new()
            v.push(1)
            v = Vec::new()
            return v.len() as i32
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);

    assert_eq!(
        free_calls(&ir, "main"),
        2,
        "the displaced vector's buffer is released as well as the final one:\n{}",
        function_body(&ir, "main")
    );
}

#[test]
fn a_pass_through_transform_frees_only_what_it_replaced() {
    // `__neuro_pad` returns its input untouched when the text already fills the
    // field, so the result can be the same buffer that was handed in. The release
    // is therefore guarded by a pointer comparison rather than emitted outright.
    let source = r#"
        func main() -> i32 {
            val n = 7
            println("{n:>8}")
            return 0
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");

    assert!(
        body.contains("interp.same"),
        "a padded hole must compare the two pointers before freeing either:\n{}",
        body
    );
}

/// An operand built for a comparison, a `.len()` receiver built for its call, and a
/// concatenation in statement position all hand their buffer to a consumer that copies
/// nothing out of it, so each is released where it is consumed rather than leaking.
#[test]
fn a_string_temporary_is_released_at_the_consumer_that_discards_it() {
    let cases = [
        r#"if a + a == a { return 1 }"#,
        r#"return (a + a).len() as i32"#,
        r#"a + a"#,
    ];
    for case in cases {
        let source = format!(
            r#"
        func main() -> i32 {{
            val a = "one"
            {case}
            return 0
        }}
    "#
        );
        let ir = module_ir(&source, OptimizationLevelSetting::O0);
        let body = function_body(&ir, "main");
        assert!(
            body.contains("call void @__neuro_release("),
            "`{case}` leaves its operand unreleased:\n{body}"
        );
    }
}

/// A function that hands back its own `string` parameter yields a buffer its caller owns
/// exactly when the argument was, which the owner bit carries through the call. Once the
/// result was bound as owning nothing and every call leaked the buffer. Two releases in
/// `main`: one for the argument's binding, which the move disarms, and one for the
/// result's.
#[test]
fn test_bug_039_a_forwarded_parameter_is_owned_by_the_result() {
    let cases = [
        r#"
        func keep(s: string) -> string { s }
        func main() -> i32 {
            val s = "one" + "two"
            val r = keep(s)
            return r.len() as i32
        }
        "#,
        // Through a second forwarder.
        r#"
        func keep(s: string) -> string { s }
        func relay(s: string) -> string { return keep(s) }
        func main() -> i32 {
            val s = "one" + "two"
            val r = relay(s)
            return r.len() as i32
        }
        "#,
        // A method, keyed by the name its call mangles.
        r#"
        struct W { n: i32 }
        impl W {
            func pass(&self, s: string) -> string { s }
        }
        func main() -> i32 {
            val w = W { n: 1 }
            val s = "one" + "two"
            val r = w.pass(s)
            return r.len() as i32
        }
        "#,
    ];
    for case in cases {
        let ir = module_ir(case, OptimizationLevelSetting::O0);
        assert_eq!(
            free_calls(&ir, "main"),
            2,
            "the argument's binding and the result's each release once, in:\n{}",
            function_body(&ir, "main")
        );
    }
}

/// A `string` binding owns what a move hands it and what a reassignment hands it,
/// whatever it was initialized from. `val u = t` and `s = t` carry the source's runtime
/// flag over before the move clears it, and a `mut` binding initialized from a literal
/// still has a flag for a later `s = a + b` to arm. Each shape used to leave the buffer
/// owned by nobody.
#[test]
fn a_moved_or_reassigned_string_binding_owns_its_buffer() {
    let moves = [
        r#"
        func main() -> i32 {
            val a = "one"
            val t = a + a
            val u = t
            return u.len() as i32
        }
        "#,
        r#"
        func main() -> i32 {
            val a = "one"
            mut s = a + a
            val t = a + a
            s = t
            return s.len() as i32
        }
        "#,
    ];
    for case in moves {
        let ir = module_ir(case, OptimizationLevelSetting::O0);
        let body = function_body(&ir, "main");
        assert!(
            body.contains("str.owns"),
            "the move carries the source's ownership flag, in:\n{body}"
        );
    }
    let reassigned = r#"
        func main() -> i32 {
            val a = "one"
            mut s = "lit"
            s = a + a
            return s.len() as i32
        }
    "#;
    let ir = module_ir(reassigned, OptimizationLevelSetting::O0);
    assert!(
        free_calls(&ir, "main") > 0,
        "a `mut` binding begun from a literal releases what a reassignment gives it:\n{}",
        function_body(&ir, "main")
    );
}

/// A newtype is its inner value, so wrapping an allocation in one leaves the binding
/// owning the buffer exactly as the bare allocation would (BUG-083).
#[test]
fn test_bug_083_a_newtype_over_an_owned_string_releases_it() {
    let source = r#"
        newtype Name = string

        func main() -> i32 {
            val n = Name("ab" + "c")
            return n.0.len() as i32
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    assert_eq!(
        free_calls(&ir, "main"),
        1,
        "the wrapped buffer is released when `n` leaves scope:\n{}",
        function_body(&ir, "main")
    );

    // A function returning the newtype hands the buffer to its caller the same way.
    let returned = r#"
        newtype Name = string

        func make(k: i32) -> Name {
            Name("id-{k}")
        }

        func main() -> i32 {
            val n = make(4)
            return n.0.len() as i32
        }
    "#;
    let ir = module_ir(returned, OptimizationLevelSetting::O0);
    assert_eq!(
        free_calls(&ir, "main"),
        1,
        "the caller owns the buffer `make` returns:\n{}",
        function_body(&ir, "main")
    );
}

/// A tail `if`, `match` or block exits through each branch's tail, so a function whose
/// every branch allocates is a producer like one whose every `return` does. A branch
/// yielding a literal is copied, exactly as a literal `return` is.
#[test]
fn a_branching_tail_allocates_when_every_branch_does() {
    let branches = [
        r#"
        func picked(a: string, flag: bool) -> string {
            if flag { a + "x" } else if a.len() > 3 { a + a } else { "{a}!" }
        }
        func main() -> i32 {
            val s = picked("l", true)
            return s.len() as i32
        }
        "#,
        r#"
        func picked(a: string, n: i32) -> string {
            match n {
                0 => a + "0",
                _ => {
                    val k = n * 2
                    a + "{k}"
                }
            }
        }
        func main() -> i32 {
            val s = picked("l", 1)
            return s.len() as i32
        }
        "#,
    ];
    for case in branches {
        let ir = module_ir(case, OptimizationLevelSetting::O0);
        assert_eq!(
            free_calls(&ir, "main"),
            1,
            "the caller releases what every branch allocated:\n{}",
            function_body(&ir, "main")
        );
    }
    let one_literal = r#"
        func picked(a: string, flag: bool) -> string {
            if flag { "static" } else { a + a }
        }
        func main() -> i32 {
            val s = picked("l", true)
            return s.len() as i32
        }
    "#;
    assert_eq!(
        free_calls(
            &module_ir(one_literal, OptimizationLevelSetting::O0),
            "main"
        ),
        1,
        "a literal branch is copied, so the caller owns every result"
    );
}

/// A buffer handed to a parameter the callee only reads is dead when the call returns,
/// so the caller releases it there.
#[test]
fn an_owned_argument_to_a_reading_parameter_is_released_after_the_call() {
    let reads = r#"
        func show(s: string) {
            println(s)
        }

        func main() -> i32 {
            val a = "x"
            show(a + a)
            return 0
        }
    "#;
    let ir = module_ir(reads, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    let call = body
        .find("call void @neuro.fn.show")
        .expect("the call is emitted");
    let release = body[call..]
        .find("call void @__neuro_release(")
        .expect("the argument is released after the call");
    assert_eq!(
        free_calls(&ir, "main"),
        1,
        "exactly one release, and it is the argument's:\n{body}"
    );
    assert!(release > 0, "the release follows the call:\n{body}");

    let retains = r#"
        struct Label { text: string }

        func keep(s: string) -> Label {
            return Label { text: s }
        }

        func main() -> i32 {
            val a = "x"
            val l = keep(a + a)
            return l.text.len() as i32
        }
    "#;
    let ir = module_ir(retains, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    let entry = &body[..body.find("\ndrop.run:").unwrap_or(body.len())];
    assert!(
        !entry.contains("call void @__neuro_release("),
        "a callee that stores the parameter keeps the buffer alive past the call, so \
         the caller must not release it there:\n{body}"
    );
    // `keep` stores its parameter unchanged on every path, so the holder's position is
    // owned exactly when the argument was: a fresh concatenation here.
}

/// A collection of `string` elements copies the bytes into slots of its own and walks
/// those slots when it is destroyed, so no element it holds outlives it unreleased.
#[test]
fn a_string_collection_releases_the_elements_it_owns() {
    let source = r#"
        func main() -> i32 {
            mut v: Vec<string> = Vec::new()
            v.push("one")
            return v.len() as i32
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    assert!(
        ir.contains("define private void @__neuro_vec_drop_elems_string("),
        "the instantiation's element-release helper is emitted:\n{ir}"
    );
    let body = function_body(&ir, "main");
    assert!(
        body.contains("call void @__neuro_vec_drop_elems_string("),
        "and called before the buffer is freed:\n{body}"
    );
}

/// A collection whose elements are `Copy` owns nothing beyond its buffer, so it emits
/// no element walk at all.
#[test]
fn a_copy_element_collection_emits_no_element_release() {
    let source = r#"
        func main() -> i32 {
            mut v: Vec<i32> = Vec::new()
            v.push(1)
            return v.len() as i32
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    assert!(
        !ir.contains("drop_elems"),
        "a `Vec<i32>` costs exactly what it did before:\n{ir}"
    );
}

/// An element read names the slot in place: a receiver reads the slot's own bytes, so
/// nothing is copied out and the collection's release is the only one.
#[test]
fn an_element_read_reads_the_slot_in_place() {
    let source = r#"
        func main() -> i32 {
            mut v: Vec<string> = Vec::new()
            v.push("one")
            return v[0].len() as i32
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    let after_push = body.split("vec.len1").nth(1).unwrap_or_default();
    assert!(
        !after_push.contains("str.dup"),
        "the read copies nothing out of the slot:\n{body}"
    );
    assert_eq!(
        body.matches("call void @__neuro_release(").count(),
        1,
        "only the collection's buffer is released here; the element walk releases the \
         slot through its own helper:\n{body}"
    );
}

/// An operand the expression itself allocated is adopted instead of copied: there is no
/// second owner to keep it alive, so a copy would allocate twice and free once.
#[test]
fn an_insertion_adopts_a_buffer_built_for_it() {
    let source = r#"
        func main() -> i32 {
            val a = "one"
            mut v: Vec<string> = Vec::new()
            v.push(a + a)
            return v.len() as i32
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let body = function_body(&ir, "main");
    assert!(
        !body.contains("str.dup"),
        "a concatenation built for the push is stored as it is:\n{body}"
    );
}

/// A method and an associated function return a buffer to their caller exactly as a free
/// function does, so the binding that takes it releases it. Only free functions were
/// summarized, so each call through `value.method()` or `Type::f()` leaked its result.
#[test]
fn test_bug_062_a_method_returning_an_owned_string_hands_it_to_the_caller() {
    let prelude = r#"
        struct Tally { n: i32 }
        impl Tally {
            func render(&self) -> string { "n={self.n}" }
            func make(n: i32) -> string { "n={n}" }
            func relay(&self) -> string { return self.render() }
        }
    "#;
    for call in ["t.render()", "Tally::make(7)", "t.relay()"] {
        let source = format!(
            "{prelude}
            func main() -> i32 {{
                val t = Tally {{ n: 7 }}
                val s = {call}
                return s.len() as i32
            }}"
        );
        let ir = module_ir(&source, OptimizationLevelSetting::O0);
        assert!(
            free_calls(&ir, "main") > 0,
            "`{call}` hands its caller a buffer the caller releases:\n{}",
            function_body(&ir, "main")
        );
    }
}

/// A function whose only exit forwards another producer's result is itself a producer,
/// whether or not that call takes arguments. The summary required an empty argument
/// list, so `outer(n)` leaked each call while `outer0()` did not.
#[test]
fn test_bug_063_forwarding_a_producer_called_with_arguments_hands_the_buffer_on() {
    let source = r#"
        func inner(n: i32) -> string { "v{n}" }
        func outer(n: i32) -> string { inner(n) }
        func main() -> i32 {
            val s = outer(1)
            return s.len() as i32
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    assert!(
        free_calls(&ir, "main") > 0,
        "the caller releases what `outer` forwarded:\n{}",
        function_body(&ir, "main")
    );
}

/// A map lookup compares its key and keeps none of it, so a key built for the call has no
/// reader left once the lookup returns. `get`, `contains_key` and `remove` share one
/// lookup path; `contains_key` stands for all three because the other two return an
/// `Option`, which needs the prelude.
#[test]
fn test_bug_064_a_map_lookup_releases_a_key_built_for_it() {
    let lookup = |key: &str| {
        format!(
            r#"
            func main() -> i32 {{
                mut m: HashMap<string, i32> = HashMap::new()
                val k = "a"
                val hit = m.contains_key({key})
                return 0
            }}
            "#
        )
    };
    let bound = free_calls(
        &module_ir(&lookup("k"), OptimizationLevelSetting::O0),
        "main",
    );
    let built_ir = module_ir(&lookup(r#"k + "b""#), OptimizationLevelSetting::O0);
    assert_eq!(
        free_calls(&built_ir, "main"),
        bound + 1,
        "`m.contains_key(k + \"b\")` releases the key it built:\n{}",
        function_body(&built_ir, "main")
    );
}

/// An enum's own method returns a buffer to its caller exactly as a struct's does.
/// The return summary was consulted for struct receivers only, so each call leaked.
#[test]
fn regression_an_enum_method_returning_an_owned_string_hands_it_to_the_caller() {
    let source = r#"
        enum Kind { A, B }
        impl Kind {
            func label(&self, n: i32) -> string { "k{n}" }
        }
        func main() -> i32 {
            val k = Kind::A
            val s = k.label(3)
            return s.len() as i32
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    assert!(
        free_calls(&ir, "main") > 0,
        "the caller releases the label:\n{}",
        function_body(&ir, "main")
    );
}
