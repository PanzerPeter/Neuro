// End-to-end tests for borrows held inside values: a struct field, an enum payload,
// `Option<&T>`. A struct or enum may declare lifetime parameters for them, and the
// binding that holds such a value holds its borrows: the borrowee stays frozen while
// it lives, the holder may not outlive the borrowee, and it may not leave the
// function carrying a borrow of a local.
use crate::compile_harness::{CompileTest, assert_check_error};

#[test]
fn a_struct_with_a_lifetime_parameter_runs() {
    let test = CompileTest::new();
    let source = r#"
struct View<'a> { text: &'a string, from: u64 }

impl<'a> View<'a> {
    func rest(&self) -> u64 { self.text.len() - self.from }
    func source(&self) -> &'a string { self.text }
}

func view<'a>(text: &'a string, from: u64) -> View<'a> {
    View { text: text, from: from }
}

func main() -> i32 {
    val line = "neuro compiler"
    val v = view(&line, 6)
    val again: View<'_> = View { text: v.source(), from: 2 }
    (v.rest() + again.rest()) as i32
}
"#;
    let exit = test
        .compile_and_run("held_struct_view.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 8 + 12);
}

#[test]
fn an_enum_payload_and_option_hold_references() {
    let test = CompileTest::new();
    let source = r#"
enum Pick<'a, T> { Borrowed(&'a T), Owned(T) }

func value(p: &Pick<'_, i32>) -> i32 {
    match p {
        Pick::Borrowed(r) => *r,
        Pick::Owned(v) => v,
    }
}

func longer<'a>(a: &'a string, b: &'a string) -> Option<&'a string> {
    if a.len() == b.len() { None } else if a.len() > b.len() { Some(a) } else { Some(b) }
}

func main() -> i32 {
    val n = 30
    val held = Pick::Borrowed(&n)
    val own: Pick<i32> = Pick::Owned(4)
    val x = "short"
    val y = "much longer"
    val tie = "tie!"
    val best = longer(&x, &y)
    val none = longer(&tie, &tie)
    val len = match best { Some(s) => s.len() as i32, None => 0 }
    val fallback = (none ?? &x).len() as i32
    val mapped = best.map(|s| s.len()).ok_or(0u64) ?? 0
    value(&held) + value(&own) + len + fallback + mapped as i32
}
"#;
    let exit = test
        .compile_and_run("held_enum_option.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 30 + 4 + 11 + 5 + 11);
}

#[test]
fn a_held_mutable_borrow_writes_through_and_releases_with_its_scope() {
    let test = CompileTest::new();
    let source = r#"
struct Counter<'a> { hits: &'a mut i32 }

impl<'a> Counter<'a> {
    func bump(&mut self, by: i32) { *self.hits = *self.hits + by }
}

func main() -> i32 {
    mut total = 1
    {
        mut c = Counter { hits: &mut total }
        c.bump(10)
        c.bump(20)
    }
    total = total + 1
    total
}
"#;
    let exit = test
        .compile_and_run("held_counter.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 32);
}

fn refused(test: &CompileTest, name: &str, source: &str, message: &str) {
    let err = test
        .check(name, source)
        .expect_err("the program must be refused");
    assert!(err.contains(message), "expected `{message}` in:\n{err}");
}

#[test]
fn a_held_borrowee_cannot_be_moved_or_replaced() {
    let test = CompileTest::new();
    refused(
        &test,
        "held_move.nr",
        r#"
struct H { r: &string }
func main() -> i32 {
    val s = "hi"
    val h = H { r: &s }
    val t = s
    h.r.len() as i32
}
"#,
        "cannot move out of 's' while it is borrowed",
    );
    refused(
        &test,
        "held_assign.nr",
        r#"
func main() -> i32 {
    mut s = "hi"
    val o = Some(&s)
    s = "bye"
    0
}
"#,
        "cannot assign to 's' while it is borrowed",
    );
}

#[test]
fn test_bug_099_a_struct_returned_through_a_binding_is_refused() {
    let test = CompileTest::new();
    refused(
        &test,
        "bug_099.nr",
        r#"
struct H { r: &string }

func make() -> H {
    val s = "he" + "llo"
    val h = H { r: &s }
    h
}

func main() -> i32 {
    val h = make()
    h.r.len() as i32
}
"#,
        "cannot return a reference to 's'",
    );
}

#[test]
fn test_bug_109_a_holder_cannot_outlive_its_borrowee() {
    let test = CompileTest::new();
    refused(
        &test,
        "bug_109.nr",
        r#"
func main() -> i32 {
    val t: Vec<i32> = Vec::new()
    mut b: &Vec<i32> = &t
    {
        mut v: Vec<i32> = Vec::new()
        v.push(41)
        b = &v
    }
    return b[0]
}
"#,
        "'v' does not live long enough",
    );
    refused(
        &test,
        "held_outlives_call.nr",
        r#"
struct H { r: &string }
func set(h: &mut H, s: &string) { h.r = s }
func main() -> i32 {
    val t = "x"
    mut h = H { r: &t }
    {
        val s = "a" + "b"
        set(&mut h, &s)
    }
    h.r.len() as i32
}
"#,
        "'s' does not live long enough",
    );
    // Declared beside the borrowee, the same store compiles and runs.
    let exit = test
        .compile_and_run(
            "held_same_scope.nr",
            r#"
struct H { r: &string }
func set(h: &mut H, s: &string) { h.r = s }
func main() -> i32 {
    val t = "x"
    val s = "a" + "b"
    mut h = H { r: &t }
    set(&mut h, &s)
    h.r.len() as i32
}
"#,
        )
        .expect("compile/run failed");
    assert_eq!(exit, 2);
}

#[test]
fn a_local_borrow_cannot_be_stored_through_a_parameter() {
    let test = CompileTest::new();
    refused(
        &test,
        "held_store_param.nr",
        r#"
struct H { r: &string }
func fill(h: &mut H) {
    val s = "a" + "b"
    h.r = &s
}
func main() -> i32 { 0 }
"#,
        "cannot store a borrow of 's' through a reference",
    );
}

#[test]
fn an_undeclared_lifetime_argument_is_refused() {
    let test = CompileTest::new();
    refused(
        &test,
        "held_undeclared.nr",
        r#"
struct H<'a> { r: &'a string }
func len(h: H<'b>) -> i32 { h.r.len() as i32 }
func main() -> i32 { 0 }
"#,
        "undeclared lifetime `'b`",
    );
}

/// A `loop`'s value holds what its `break`s borrow, so the borrowee stays frozen while the
/// binding lives, through a copied borrow too.
#[test]
fn regression_a_break_value_carries_its_borrow_to_the_loop_binding() {
    for (name, body) in [
        ("break_direct.nr", "break &s"),
        ("break_copied.nr", "val q = &s\n        break q"),
        ("break_nested.nr", "break loop { break &s }"),
    ] {
        let source = format!(
            r#"
func main() -> i32 {{
    val s = "ab" + "c"
    val r = loop {{
        {body}
    }}
    val t = s
    println(r)
    0
}}
"#
        );
        assert_check_error(name, &source, "cannot move out of 's' while it is borrowed");
    }
}

/// A `break` may not carry a borrow of a binding its loop declares, which dies as the
/// `break` leaves.
#[test]
fn regression_a_break_value_may_not_borrow_a_loop_local() {
    assert_check_error(
        "break_local.nr",
        r#"
func main() -> i32 {
    val v = [1, 2, 3]
    val n = 'outer: loop {
        val w = [4, 5, 6]
        loop {
            break 'outer &w
        }
    }
    n[0]
}
"#,
        "'w' does not live long enough",
    );
}

#[test]
fn a_break_value_borrowing_an_outer_binding_runs() {
    let source = r#"
struct H<'a> { r: &'a string }

func main() -> i32 {
    val s = "ab" + "c"
    val v = [1, 2, 3]
    val r = loop { break &s }
    val h = loop {
        val q = &s
        break H { r: q }
    }
    val n = 'outer: loop {
        mut i = 0
        loop {
            i += 1
            if i == 2 { break 'outer &v }
        }
    }
    val e = loop {
        val z = &v
        break z[1]
    }
    r.len() as i32 + h.r.len() as i32 + n[2] + e
}
"#;
    let test = CompileTest::new();
    // 3 + 3 + 3 + 2.
    assert_eq!(test.run_leak_checked("break_outer_borrow.nr", source), 11);
}

#[test]
fn regression_an_aggregate_field_reads_through_a_held_borrow() {
    let test = CompileTest::new();
    let source = r#"
struct Bag { n: i32, items: Vec<i32> }
struct Held<'a> { bag: &'a Bag }

impl Bag {
    func view(&self) -> Held<'_> { Held { bag: &self } }
}

func main() -> i32 {
    mut b = Bag { n: 5, items: Vec::new() }
    b.items.push(3)
    b.items.push(4)
    val held = Held { bag: &b }
    val again = b.view()
    val first = held.bag.items[0] + held.bag.items[1]
    val arr = [&b]
    val pair = (&b, 3)
    val held_len = held.bag.items.len() + again.bag.items.len()
    held_len as i32 + first + held.bag.n + arr[0].items.len() as i32 + pair.0.items.len() as i32
}
"#;
    let exit = test
        .compile_and_run("held_borrow_aggregate_read.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 2 + 2 + 7 + 5 + 2 + 2);
}

#[test]
fn regression_a_store_and_a_call_reach_through_a_held_mutable_borrow() {
    let test = CompileTest::new();
    let source = r#"
struct Bag { n: i32, items: Vec<i32>, pair: (i32, i32) }
struct Writer<'a> { bag: &'a mut Bag, cell: &'a mut (i32, i32) }

func main() -> i32 {
    mut b = Bag { n: 5, items: Vec::new(), pair: (1, 2) }
    mut t = (10, 20)
    {
        val w = Writer { bag: &mut b, cell: &mut t }
        w.bag.n = 9
        w.bag.items.push(7)
        w.bag.pair.1 = 6
        w.cell.0 = 11
    }
    b.n + b.items[0] + b.pair.1 + b.items.len() as i32 + t.0
}
"#;
    let exit = test
        .compile_and_run("held_borrow_aggregate_write.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 9 + 7 + 6 + 1 + 11);
}

/// A reference a call returns through a reference binding borrows what that binding points
/// at, so the binding cannot be written through while the result lives. Only the
/// `&self` method on an owned binding or on `self` was held; through a `&mut` parameter or
/// a local `&mut` binding, and for a call by path or a free function, the pushes moved the
/// buffer the result pointed into. A `&mut self` call or a bare `&mut` argument through
/// the binding was not checked against any held borrow of it, a direct `&v.items[0]`
/// included.
#[test]
fn regression_bug_182_a_reference_returned_through_a_reference_is_held() {
    let source = |body: &str| {
        format!(
            r#"
struct V {{ items: Vec<i64> }}
struct O {{ inner: V }}
impl V {{
    func first(&self) -> &i64 {{ &self.items[0] }}
    func first_mut(&mut self) -> &mut i64 {{ &mut self.items[0] }}
    func grow(&mut self) {{ self.items.push(7) }}
}}
func view(v: &V) -> &i64 {{ &v.items[0] }}
func view_mut(v: &mut V) -> &mut i64 {{ &mut v.items[0] }}
func touch(v: &mut V) {{ v.items.push(7) }}
{body}
func main() -> i32 {{ 0 }}
"#
        )
    };
    for (name, body, place) in [
        (
            "method",
            "func f(v: &mut V) -> i64 {\n    val r = v.first()\n    v.items.push(7)\n    *r\n}",
            "v",
        ),
        (
            "method_mut_call",
            "func f(v: &mut V) -> i64 {\n    val r = v.first()\n    v.grow()\n    *r\n}",
            "v",
        ),
        (
            "passed_on",
            "func f(v: &mut V) -> i64 {\n    val r = v.first()\n    touch(v)\n    *r\n}",
            "v",
        ),
        (
            "field_receiver",
            "func f(o: &mut O) -> i64 {\n    val r = o.inner.first()\n    o.inner.items.push(7)\n    *r\n}",
            "o",
        ),
        (
            "local_reference",
            "func f() -> i64 {\n    mut v = V { items: Vec::new() }\n    v.items.push(1)\n    val p = &mut v\n    val r = p.first()\n    p.items.push(7)\n    *r\n}",
            "p",
        ),
        (
            "by_path",
            "func f(v: &mut V) -> i64 {\n    val r = V::first(v)\n    v.items.push(7)\n    *r\n}",
            "v",
        ),
        (
            "free_function",
            "func f(v: &mut V) -> i64 {\n    val r = view(v)\n    v.items.push(7)\n    *r\n}",
            "v",
        ),
        (
            "by_path_mut",
            "func f(v: &mut V) -> i64 {\n    val r = V::first_mut(v)\n    v.items.push(7)\n    *r\n}",
            "v",
        ),
        (
            "free_function_mut",
            "func f(v: &mut V) -> i64 {\n    val r = view_mut(v)\n    v.items.push(7)\n    *r\n}",
            "v",
        ),
        (
            "block_tail",
            "func f(v: &mut V) -> i64 {\n    val r = { view(v) }\n    v.items.push(7)\n    *r\n}",
            "v",
        ),
        (
            "in_a_value",
            "func f(v: &mut V) -> i64 {\n    val r = Some(view(v))\n    v.items.push(7)\n    match r { Some(x) => *x, None => 0 }\n}",
            "v",
        ),
        // A direct borrow through the reference was not checked against these writes either.
        (
            "direct_passed_on",
            "func f(v: &mut V) -> i64 {\n    val r = &v.items[0]\n    touch(v)\n    *r\n}",
            "v",
        ),
        (
            "direct_method_mut_call",
            "func f(v: &mut V) -> i64 {\n    val r = &v.items[0]\n    v.grow()\n    *r\n}",
            "v",
        ),
        (
            "direct_builtin",
            "func f(v: &mut Vec<i64>) -> i64 {\n    val r = &v[0]\n    v.push(7)\n    *r\n}",
            "v",
        ),
    ] {
        assert_check_error(
            &format!("bug_182_{name}.nr"),
            &source(body),
            &format!("'{place}'"),
        );
    }

    // Reading through the binding, a second shared result, a result that ends with its
    // block, and returning the result all stay legal.
    let test = CompileTest::new();
    let program = source(
        r#"
func both(v: &mut V) -> i64 {
    val r = v.first()
    val q = V::first(v)
    val s = view(v)
    *r + *q + *s + v.items.len() as i64
}
func scoped(v: &mut V) -> i64 {
    val x = {
        val r = view(v)
        *r
    }
    v.items.push(7)
    x + v.items.len() as i64
}
func back(v: &mut V) -> &i64 {
    val r = v.first()
    r
}
func back_by_path(v: &mut V) -> &i64 { V::first(v) }
func shared(v: &V) -> i64 {
    val p = v
    val r = p.first()
    *r + *view(v)
}
func run() -> i64 {
    mut v = V { items: Vec::new() }
    v.items.push(5)
    val a = both(&mut v)
    val b = scoped(&mut v)
    val c = *back(&mut v)
    val d = *back_by_path(&mut v)
    a + b + c + d + shared(&v)
}
"#,
    )
    .replace(
        "func main() -> i32 { 0 }",
        "func main() -> i32 { run() as i32 }",
    );
    let exit = test.run_leak_checked("bug_182_legal.nr", &program);
    // both: 5 + 5 + 5 + 1; scoped: 5 + 2; back: 5 + 5; shared: 5 + 5
    assert_eq!(exit, 16 + 7 + 10 + 10);
}

#[test]
fn regression_bug_183_a_closure_parameter_cannot_reach_a_capture() {
    let test = CompileTest::new();
    let message = "closure parameter 'x' does not live long enough";
    refused(
        &test,
        "bug_183_push.nr",
        r#"
func main() -> i32 {
    mut held: Vec<&i32> = Vec::new()
    {
        val keep = |x: &i32| -> i32 {
            held.push(x)
            1
        }
        {
            val local = 5
            val _kept = keep(&local)
        }
    }
    *held[0]
}
"#,
        message,
    );
    refused(
        &test,
        "bug_183_assign.nr",
        r#"
func main() -> i32 {
    val outer = 1
    mut r: &i32 = &outer
    {
        mut set = |x: &i32| { r = x }
        {
            val local = 5
            set(&local)
        }
    }
    *r
}
"#,
        message,
    );
    refused(
        &test,
        "bug_183_adapter.nr",
        r#"
func main() -> i32 {
    mut held: Vec<&i32> = Vec::new()
    val v = [1, 2, 3]
    for k in (&v).map(|x: &i32| -> i32 {
        held.push(x)
        1
    }) {
        println("{k}")
    }
    held.len() as i32
}
"#,
        message,
    );
    // Returned from the closure, or held by a binding the closure body declares, the
    // parameter stays within its call.
    let exit = test.run_leak_checked(
        "bug_183_legal.nr",
        r#"
func main() -> i32 {
    val f = |x: &i32| -> &i32 { x }
    val g = |x: &i32| -> &i32 {
        val y = x
        y
    }
    val sum = |x: &i32, y: &i32| -> i32 {
        mut tmp: Vec<&i32> = Vec::new()
        tmp.push(x)
        tmp.push(y)
        *tmp[0] + *tmp[1]
    }
    val a = 4
    val b = 5
    *f(&a) + *g(&b) + sum(&a, &b)
}
"#,
    );
    assert_eq!(exit, 4 + 5 + 9);
}

#[test]
fn regression_bug_184_a_stored_function_parameter_keeps_its_argument_borrow() {
    let test = CompileTest::new();
    let message = "'s' does not live long enough";
    // The same store through an assignment, a `Vec`, an `Option`, a struct field, and a
    // closure that forwards its own parameter to one that stores it.
    let stores = [
        (
            "assign",
            "mut stored: (i32) -> i32 = double",
            "stored = f",
            "stored(1)",
        ),
        (
            "push",
            "mut stored: Vec<(i32) -> i32> = Vec::new()",
            "stored.push(f)",
            "stored[0](1)",
        ),
        (
            "option",
            "mut stored: Option<(i32) -> i32> = Option::None",
            "stored = Option::Some(f)",
            "match stored { Option::Some(g) => g(1), Option::None => 0 }",
        ),
        (
            "field",
            "mut stored = H { f: double }",
            "stored.f = f",
            "(stored.f)(1)",
        ),
    ];
    for (name, decl, store, read) in stores {
        for forward in [false, true] {
            let (call, fwd) = if forward {
                ("fwd", "mut fwd = |g: (i32) -> i32| { set(g) }")
            } else {
                ("set", "")
            };
            let source = format!(
                r#"
struct H {{ f: (i32) -> i32 }}
func double(x: i32) -> i32 {{ x * 2 }}
func main() -> i32 {{
    {decl}
    {{
        mut set = |f: (i32) -> i32| {{
            {store}
        }}
        {fwd}
        {{
            val s = "abcdef" + "ghi"
            {call}(|x: i32| -> i32 {{
                println("{{s}}")
                x
            }})
        }}
    }}
    {read}
}}
"#
            );
            refused(
                &test,
                &format!("bug_184_{name}_{call}.nr"),
                &source,
                message,
            );
        }
    }
    // Reached through a function the closure is handed to, a copy of the closure, an
    // array holding it, and a capture the closure keeps by value.
    for (name, source) in [
        (
            "via",
            r#"
func double(x: i32) -> i32 { x * 2 }
func apply(g: mut ((i32) -> i32) -> (), f: (i32) -> i32) { g(f) }
func main() -> i32 {
    mut stored: (i32) -> i32 = double
    {
        mut set = |f: (i32) -> i32| { stored = f }
        {
            val s = "abcdef" + "ghi"
            apply(set, |x: i32| -> i32 {
                println("{s}")
                x
            })
        }
    }
    println("{stored(1)}")
    0
}
"#,
        ),
        (
            "copy",
            r#"
func double(x: i32) -> i32 { x * 2 }
func main() -> i32 {
    mut stored: (i32) -> i32 = double
    {
        mut set = |f: (i32) -> i32| { stored = f }
        mut other = set
        {
            val s = "abcdef" + "ghi"
            other(|x: i32| -> i32 {
                println("{s}")
                x
            })
        }
    }
    println("{stored(1)}")
    0
}
"#,
        ),
        (
            "array",
            r#"
func double(x: i32) -> i32 { x * 2 }
func main() -> i32 {
    mut stored: (i32) -> i32 = double
    {
        val set = |f: (i32) -> i32| { stored = f }
        mut fs = [set]
        {
            val s = "abcdef" + "ghi"
            fs[0](|x: i32| -> i32 {
                println("{s}")
                x
            })
        }
    }
    println("{stored(1)}")
    0
}
"#,
        ),
        (
            "own",
            r#"
func double(x: i32) -> i32 { x * 2 }
func main() -> i32 {
    mut set = {
        mut stored: (i32) -> i32 = double
        move |f: (i32) -> i32| -> i32 {
            val r = stored(1)
            stored = f
            r
        }
    }
    {
        val s = "abcdef" + "ghi"
        set(|x: i32| -> i32 {
            println("{s}")
            x
        })
    }
    println("{set(double)}")
    0
}
"#,
        ),
    ] {
        refused(
            &test,
            &format!("bug_184_{name}.nr"),
            source,
            "does not live long enough",
        );
    }
    // A plain function, a closure over a binding that outlives the store, and one that
    // owns what it captures leave nothing to dangle, wherever the store goes.
    let exit = test.run_leak_checked(
        "bug_184_legal.nr",
        r#"
func double(x: i32) -> i32 { x * 2 }
func keeper() -> mut ((i32) -> i32) -> i32 {
    mut stored: (i32) -> i32 = double
    move |f: (i32) -> i32| -> i32 {
        val r = stored(1)
        stored = f
        r
    }
}
func apply(g: mut ((i32) -> i32) -> i32, f: (i32) -> i32) -> i32 { g(f) }
func main() -> i32 {
    val s = "abcdef" + "ghi"
    mut k = keeper()
    val a = k(|x: i32| -> i32 { x + s.len() as i32 })
    val b = k(double)
    mut op: (i32) -> i32 = double
    mut run = |f: (i32) -> i32| -> i32 {
        op = f
        op(1)
    }
    val c = apply(run, |x: i32| -> i32 { x + s.len() as i32 })
    mut v: Vec<(i32) -> i32> = Vec::new()
    {
        mut push = |f: (i32) -> i32| { v.push(f) }
        val t = 3
        push(move |x: i32| -> i32 { x + t })
    }
    val d = v[0](1)
    // 2 + 10 + 10 + 4
    a + b + c + d
}
"#,
    );
    assert_eq!(exit, 2 + 10 + 10 + 4);
}

/// A function value built from a call argument that is itself a call returning an owned
/// tensor holds no borrow of that call's receiver, so the receiver may move afterwards. The
/// inline form and the bound form agree. Worked by hand: row 2 of the table sums to 11, row
/// 0 to 3, and the clamped concat `[1, 2, 3, 4, 4, 4]` twice sums to 36, so each round gives
/// 50 and both forms together 100.
#[test]
fn regression_a_cloned_argument_leaves_the_function_value_borrow_free() {
    let source = r#"
func make_lookup(table: Tensor<f32, [3, 2]>) -> (i32) -> f32 {
    move |row| {
        val ids: Tensor<i32, [1]> = [row]
        table.gather(&ids).sum()
    }
}

func make_joined(table: Tensor<f32, [3, 2]>) -> () -> f32 {
    move || Tensor::concat([&table, &table], axis: 0).clamp(0.0f32, 4.0f32).sum()
}

func inline() -> f32 {
    val t: Tensor<f32, [3, 2]> = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    val f = make_lookup(t.clone())
    val g = make_joined(t)
    f(2) + f(0) + g()
}

func bound() -> f32 {
    val t: Tensor<f32, [3, 2]> = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    val copy = t.clone()
    val f = make_lookup(copy)
    val g = make_joined(t)
    f(2) + f(0) + g()
}

func main() -> i32 {
    mut total = 0.0f32
    for k in 0..10 {
        total += inline() + bound()
    }
    (total / 10.0f32) as i32
}
"#;
    let test = CompileTest::new();
    assert_eq!(test.run_leak_checked("cloned_argument.nr", source), 100);
}

/// A closure that borrows `s` inside an `Option` or a struct argument keeps the borrow for the
/// whole call, so `s` cannot move into a later argument. Accepting it let the callee drop `s`
/// and then run the closure, which printed freed memory.
#[test]
fn regression_a_closure_inside_an_argument_freezes_its_borrowee_for_the_call() {
    let test = CompileTest::new();
    for (name, value, run) in [
        (
            "option",
            "Option::Some(|| {\n        println(\"{s}\")\n        s.len()\n    })",
            "match o {\n        Option::Some(f) => f(),\n        Option::None => 0,\n    }",
        ),
        (
            "field",
            "wrap(|| {\n        println(\"{s}\")\n        s.len()\n    })",
            "(o.f)()",
        ),
    ] {
        let o_ty = if name == "option" {
            "Option<() -> u64>"
        } else {
            "B"
        };
        let source = format!(
            r#"
struct B {{ f: () -> u64 }}

func wrap(f: () -> u64) -> B {{ B {{ f: f }} }}

func take(o: {o_ty}, s: string) -> u64 {{
    {{
        val gone = s
    }}
    {run}
}}

func main() -> i32 {{
    val s = "hello world, long enough".clone()
    take({value}, s) as i32
}}
"#
        );
        refused(
            &test,
            &format!("closure_in_{name}.nr"),
            &source,
            "cannot move out of 's' while it is borrowed",
        );
    }
}
