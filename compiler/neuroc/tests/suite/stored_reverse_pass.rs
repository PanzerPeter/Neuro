//! The reverse pass of a `@grad` function reads what the forward pass stored: every loop
//! body and every differentiated callee runs once, whatever the nesting, and no stored
//! value is lost or freed twice.
//!
//! Losses, gradients and Hessians are worked out by hand in each test; `grad_differential`
//! checks the same machinery against finite differences.
use crate::compile_harness::{CompileTest, stdout_of};

/// A `@no_grad` call cannot be differentiated away, so what it prints counts the runs. The
/// loop body, its nested loop, its branch, and a chain and a recursion of callees each
/// print once per run of the undifferentiated program.
#[test]
fn the_forward_computation_runs_once() {
    let source = r#"
@no_grad
func tick(tag: &string) -> i32 {
    print("{tag} ")
    1
}

func inner(x: f32) -> f32 {
    val a = tick("i")
    x * x * (a as f32)
}

func middle(x: f32) -> f32 {
    val a = tick("m")
    inner(x) * x * (a as f32)
}

func outer(x: f32) -> f32 {
    val a = tick("o")
    middle(x) + (a as f32)
}

func down(x: f32, n: i32) -> f32 {
    val a = tick("d")
    if n == 0 { return x }
    down(x * 1.5, n - 1) * x * (a as f32)
}

@grad
func loss(w: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut s = w[0]
    for i in 0..2 {
        val t = tick("L")
        s = s * w[1] * (t as f32)
        for j in 0..2 {
            val u = tick("n")
            s = s * (u as f32)
        }
        if s > 3.0 {
            val b = tick("b")
            s = s * s * (b as f32)
        }
    }
    Tensor::scalar(s + outer(w[0]) + down(w[1], 2))
}

func main() -> i32 {
    mut w: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(loss(&w))
    println("| {l.sum()} {g[0]} {g[1]}")
    0
}
"#;
    // s: 1 -> 2 (no branch) -> 4 -> 16, so s = (a b^2)^2; outer = a^3 + 1;
    // down(b, 2) = 2.25 b * 1.5 b * b = 3.375 b^3.
    // loss = 16 + 2 + 27; d/da = 2 a b^4 + 3 a^2 = 35; d/db = 4 a^2 b^3 + 10.125 b^2 = 72.5.
    assert_eq!(
        stdout_of("runs_once.nr", source),
        "L n n L n n b o m i d d d | 45.0 35.0 72.5\n"
    );
}

/// `h = h * w` four times, from `h = w * 0 + 1`: the loss is `a^4 + b^4`, so at `[2, 3]` it
/// is 97 with gradient `4 w^3` and Hessian diagonal `12 w^2`. A `for`, a `while`, a `loop`
/// with a run-time exit, nested loops, a stride, a branch in the body, a callee, a recursive
/// callee and a closure all agree, on both derivatives, and nothing leaks.
#[test]
fn equivalent_forms_of_a_recurrence_agree_twice() {
    let bodies = [
        ("by_for", "for i in 0..4 { h = &h * w }"),
        (
            "by_while",
            "mut i = 0
    while i < 4 {
        val next = &h * w
        h = next
        i = i + 1
    }",
        ),
        (
            "by_exit",
            "mut i = 0
    loop {
        if i == 4 { break }
        i = i + 1
        h = &h * w
    }",
        ),
        (
            "by_nesting",
            "for i in 0..2 { for j in 0..2 { h = &h * w } }",
        ),
        ("by_stride", "for i in (0..8).step(n) { h = &h * w }"),
        (
            "by_branch",
            "for i in 0..4 {
        h = if i % n == 0 { &h * w } else {
            val held = h.clone()
            &held * w
        }
    }",
        ),
        ("by_callee", "for i in 0..4 { h = times(&h, w) }"),
        ("by_recursion", "h = grown(&h, w, 4)"),
        (
            "by_closure",
            "for i in 0..4 {
        val f = |t: &Tensor<f32, [2]>| -> Tensor<f32, [2]> { times(t, w) }
        h = f(&h)
    }",
        ),
    ];
    let mut functions = String::new();
    let mut calls = String::new();
    let mut expected = String::new();
    for (name, body) in bodies {
        for order in [1, 2] {
            functions.push_str(&format!(
                "@grad(order: {order})
func {name}{order}(w: &Tensor<f32, [2]>, n: i32) -> Tensor<f32, []> {{
    mut h = w * 0.0 + 1.0
    {body}
    Tensor::scalar(h.sum())
}}
"
            ));
            calls.push_str(&format!(
                "        val (l, g{}) = grad({name}{order}(&w, 2))
        show(\"{name}{order}\", l.sum(), &g)
",
                if order == 2 { ", h" } else { "" }
            ));
            expected.push_str(&format!("{name}{order} 97.0 32.0 108.0\n"));
            if order == 2 {
                calls.push_str("        curve(&h)\n");
                expected.push_str("48.0 0.0 0.0 108.0\n");
            }
        }
    }
    let source = format!(
        "func times(h: &Tensor<f32, [2]>, w: &Tensor<f32, [2]>) -> Tensor<f32, [2]> {{ h * w }}

func grown(h: &Tensor<f32, [2]>, w: &Tensor<f32, [2]>, n: i32) -> Tensor<f32, [2]> {{
    if n == 0 {{ return h * 1.0 }}
    val next = h * w
    grown(&next, w, n - 1)
}}

func show(name: &string, l: f32, g: &Tensor<f32, [2]>) {{
    println(\"{{name}} {{l}} {{g[0]}} {{g[1]}}\")
}}

func curve(h: &Tensor<f32, [2, 2]>) {{
    println(\"{{h[0, 0]}} {{h[0, 1]}} {{h[1, 0]}} {{h[1, 1]}}\")
}}

{functions}
func main() -> i32 {{
    for round in 0..2 {{
        mut w: Tensor<f32, [2]> = [2.0, 3.0]
{calls}    }}
    0
}}
"
    );
    assert_eq!(
        stdout_of("recurrence_forms.nr", &source),
        expected.repeat(2)
    );
    assert_eq!(
        CompileTest::new().run_leak_checked("recurrence_forms_asan.nr", &source),
        0
    );
}

/// Values that are not one tensor per iteration: an enum carried across iterations, a
/// tensor a closure captured and the body then moved on from, an early return out of the
/// loop, and a tuple returned by a callee.
#[test]
fn records_hold_enums_captures_and_tuples() {
    let source = r#"
enum Shape { Flat, Bent(f32), Pair(f32, f32) }

@grad
func enums(w: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut s = w[0]
    mut shape = Shape::Flat
    for i in 0..3 {
        s = match shape {
            Shape::Flat => s * w[1]
            Shape::Bent(a) => s + a * w[0]
            Shape::Pair(a, b) => s + a * b
        }
        shape = if i % 2 == 0 { Shape::Bent(s) } else { Shape::Pair(s, w[1]) }
    }
    Tensor::scalar(s)
}

@grad(wrt: [w])
func captured(w: &Tensor<f32, [2]>, stop: f32) -> Tensor<f32, []> {
    mut t = w * 1.0
    for i in 0..3 {
        val scale = t.sum()
        t = t.map(|x| x * scale)
        if t.sum() > stop { return Tensor::scalar(t.sum()) }
    }
    Tensor::scalar(0.0)
}

func split(t: &Tensor<f32, [2]>) -> (Tensor<f32, [2]>, f32) {
    val doubled = t * 2.0
    val total = (&doubled * &doubled).sum()
    (doubled, total)
}

@grad
func tuples(w: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut t = w * 1.0
    mut total = 0.0f32
    for i in 0..2 {
        val (next, part) = split(&t)
        t = next
        total = total + part
    }
    Tensor::scalar(total + t.sum())
}

func show(l: f32, g: &Tensor<f32, [2]>) { println("{l} {g[0]} {g[1]}") }

func main() -> i32 {
    for round in 0..2 {
        mut w: Tensor<f32, [2]> = [2.0, 3.0]
        val (a, g) = grad(enums(&w))
        show(a.sum(), &g)
        val (b, g) = grad(captured(&w, 30.0))
        show(b.sum(), &g)
        val (c, g) = grad(tuples(&w))
        show(c.sum(), &g)
    }
    0
}
"#;
    // enums: s = ab; then ab + a^2 b; then that times (1 + b): ab(1 + a)(1 + b) = 72,
    //   d/da = b(1 + 2a)(1 + b) = 60, d/db = a(1 + a)(1 + 2b) = 42.
    // captured: the sum p squares each time; 5 -> 25 -> 625 returns, p^4, gradient 4 p^3.
    // tuples: 4|w|^2 + 16|w|^2 + 4 sum = 260 + 20, gradient 40 w + 4.
    assert_eq!(
        stdout_of("records.nr", source),
        "72.0 60.0 42.0\n625.0 500.0 500.0\n280.0 84.0 124.0\n".repeat(2)
    );
    assert_eq!(
        CompileTest::new().run_leak_checked("records_asan.nr", source),
        0
    );
}

/// A borrow a `@no_grad` call returned is not taken again in the reverse pass, since taking
/// it means calling again: what it lends is stored instead.
#[test]
fn a_borrow_returned_by_a_no_grad_call_is_kept_not_retaken() {
    let source = r#"
@no_grad
func pick(a: &Tensor<f32, [2]>, b: &Tensor<f32, [2]>) -> &Tensor<f32, [2]> {
    print("pick ")
    b
}

@grad(wrt: [w])
func loss(w: &Tensor<f32, [2]>, k: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut t = w * 1.0
    for i in 0..3 {
        val c = pick(k, k)
        t = &t * c
    }
    Tensor::scalar(t.sum())
}

func main() -> i32 {
    mut w: Tensor<f32, [2]> = [1.0, 2.0]
    val k: Tensor<f32, [2]> = [2.0, 3.0]
    val (l, g) = grad(loss(&w, &k))
    println("{l.sum()} {g[0]} {g[1]}")
    0
}
"#;
    // loss = 8 a + 27 b.
    assert_eq!(
        stdout_of("lent.nr", source),
        "pick pick pick 62.0 8.0 27.0\n"
    );
    assert_eq!(
        CompileTest::new().run_leak_checked("lent_asan.nr", source),
        0
    );
}

/// A struct, an array, a collection or a slice a `@no_grad` call lends is read again by the
/// reverse pass without a second call, in each of five settings: a loop, a callee, a value the
/// forward function gives up, a recursion, and both orders.
///
/// With `w = [1, 2]` and the rows `[2, 3]` and `[1, 4]`, each loss is `sum w^2 row`, over both rows
/// `3 a^2 + 7 b^2`, which is 31 with the gradient `[6, 28]`.
#[test]
fn what_a_no_grad_call_lends_is_kept_whatever_it_is() {
    let kinds = [
        ("&Row", "&self.rows[i]", "&r.t"),
        ("&Vec<Row>", "&self.rows", "&r[i].t"),
        ("&[Row]", "self.rows.slice(0..2)", "&r[i].t"),
        ("&[Tensor<f64, [2]>; 2]", "&self.pair", "&r[i]"),
        ("&(f64, Tensor<f64, [2]>)", "&self.tuples[i]", "&r.1"),
        ("&Tensor<f64, [2]>", "&self.rows[i].t", "r"),
    ];
    for (at, (ty, lent, read)) in kinds.into_iter().enumerate() {
        let source = format!(
            r#"
struct Row {{ t: Tensor<f64, [2]>, tags: Vec<string> }}
struct Data {{ rows: Vec<Row>, pair: [Tensor<f64, [2]>; 2], tuples: Vec<(f64, Tensor<f64, [2]>)> }}

func row(a: f64, b: f64) -> Row {{
    mut tags: Vec<string> = Vec::new()
    tags.push("row {{a}}")
    Row {{ t: [a, b], tags: tags }}
}}

@no_grad
func data() -> Data {{
    mut rows: Vec<Row> = Vec::new()
    rows.push(row(2.0, 3.0))
    rows.push(row(1.0, 4.0))
    mut tuples: Vec<(f64, Tensor<f64, [2]>)> = Vec::new()
    tuples.push((0.0, [2.0, 3.0]))
    tuples.push((0.0, [1.0, 4.0]))
    Data {{ rows: rows, pair: [[2.0, 3.0], [1.0, 4.0]], tuples: tuples }}
}}

impl Data {{
    @no_grad
    func lend(&self, i: i32) -> {ty} {{
        print(".")
        {lent}
    }}
}}

func over(w: &Tensor<f64, [2]>, d: &Data) -> f64 {{
    mut total = 0.0
    for i in 0..2 {{
        val r = d.lend(i)
        total += (w * {read} * w).sum()
    }}
    total
}}

func down(w: &Tensor<f64, [2]>, d: &Data, i: i32) -> f64 {{
    if i < 0 {{ return 0.0 }}
    val r = d.lend(i)
    (w * {read} * w).sum() + down(w, d, i - 1)
}}

@grad(wrt: [w])
func looped(w: &Tensor<f64, [2]>, d: &Data) -> f64 {{
    mut total = 0.0
    for i in 0..2 {{
        val r = d.lend(i)
        total += (w * {read} * w).sum()
    }}
    total
}}

@grad(wrt: [w])
func called(w: &Tensor<f64, [2]>, d: &Data) -> f64 {{ over(w, d) }}

@grad(wrt: [w])
func given_up(w: &Tensor<f64, [2]>, d: &Data) -> f64 {{
    mut total = 0.0
    for once in 0..1 {{
        val own = data()
        total += over(w, &own)
    }}
    total
}}

@grad(wrt: [w])
func recursive(w: &Tensor<f64, [2]>, d: &Data) -> f64 {{ down(w, d, 1) }}

@grad(wrt: [w], order: 2)
func twice(w: &Tensor<f64, [2]>, d: &Data) -> f64 {{ over(w, d) }}

func main() -> i32 {{
    val w: Tensor<f64, [2]> = [1.0, 2.0]
    val d = data()
    val (l0, g0) = grad(looped(&w, &d))
    println(" {{l0}} {{g0[0]}} {{g0[1]}}")
    val (l1, g1) = grad(called(&w, &d))
    println(" {{l1}} {{g1[0]}} {{g1[1]}}")
    val (l2, g2) = grad(given_up(&w, &d))
    println(" {{l2}} {{g2[0]}} {{g2[1]}}")
    val (l3, g3) = grad(recursive(&w, &d))
    println(" {{l3}} {{g3[0]}} {{g3[1]}}")
    val (l4, g4, h4) = grad(twice(&w, &d))
    println(" {{l4}} {{g4[0]}} {{g4[1]}} {{h4[0, 0]}} {{h4[0, 1]}} {{h4[1, 1]}}")
    0
}}
"#
        );
        let once = ".. 31.0 6.0 28.0\n".repeat(4);
        // The value and the gradient, then a product per row of the Hessian.
        let twice = "...... 31.0 6.0 28.0 6.0 0.0 14.0\n";
        assert_eq!(
            stdout_of(&format!("lends{at}.nr"), &source),
            format!("{once}{twice}"),
            "{ty}"
        );
        assert_eq!(
            CompileTest::new().run_leak_checked(&format!("lends_asan{at}.nr"), &source),
            0
        );
    }
}

/// A struct a loop rebuilds from its parts has no storage until a call borrows it, and what the
/// call lends back used to be read after that storage was gone. The row stays the first one, so the loss is
/// `3 * 2 w0 + 3`.
#[test]
fn a_struct_the_body_rebuilt_lends_what_outlives_the_call() {
    let source = r#"
struct Row { k: f64, t: Tensor<f64, [2]>, name: string }

@no_grad
func same(row: &Row) -> &Row { row }

@grad(wrt: [w])
func loss(w: &Tensor<f64, [2]>, first: &Row, n: i32) -> f64 {
    mut row = first
    mut total = 0.0
    for i in 0..3 {
        row = same(row)
        total += row.t[0] * w[0] * row.k + row.name.len() as f64 * 0.2
    }
    total
}

func main() -> i32 {
    val w: Tensor<f64, [2]> = [1.0, 2.0]
    val (l, g) = grad(loss(&w, &Row { k: 0.5, t: [4.0, 5.0], name: "first" }, 3))
    println("{l} {g[0]} {g[1]}")
    0
}
"#;
    assert_eq!(stdout_of("rebuilt_lends.nr", source), "9.0 6.0 0.0\n");
    assert_eq!(
        CompileTest::new().run_leak_checked("rebuilt_lends_asan.nr", source),
        0
    );
}

/// The reverse pass works a loop's counter out from the iteration's number, whatever the
/// range: `acc = acc w[p] + w[q]` over the positions each loop visits. The first six visit
/// 0, 1, 2 in order or reversed; the last four have counters that must be kept or that start
/// near the end of their type.
#[test]
fn a_counter_worked_out_again_is_the_one_the_loop_had() {
    // From 1 at `w = [2, 3, 5]`. In order: 2+1, 9+1, 50+1 = 51 with `dw = [15, 15, 10]`.
    // Reversed: 5+1, 18+1, 38+1 = 39 with `dw = [19, 12, 6]`.
    let forward = "51.0 15.0 15.0 10.0";
    let backward = "39.0 19.0 12.0 6.0";
    let forms = [
        ("range", "for i in 0..3 { a = a * w[i] + 1.0 }", forward),
        (
            "inclusive",
            "for i in 0..=2 { a = a * w[i] + 1.0 }",
            forward,
        ),
        (
            "reversed",
            "for i in (0..3).rev() { a = a * w[i] + 1.0 }",
            backward,
        ),
        (
            "strided",
            "for i in (0..6).step(2) { a = a * w[i / 2] + 1.0 }",
            forward,
        ),
        (
            "from_n",
            "for i in n..n + 3 { a = a * w[i - n] + 1.0 }",
            forward,
        ),
        (
            "written_out",
            "mut i = 0\n    while i < 3 { i += 1\n        a = a * w[i - 1] + 1.0 }",
            forward,
        ),
        (
            "counted_down",
            "mut i = 2\n    while i >= 0 { a = a * w[i] + 1.0\n        i -= 1 }",
            backward,
        ),
        (
            "skipping",
            "for i in 0..6 { if i % 2 == 1 { continue }\n        a = a * w[i / 2] + 1.0 }",
            forward,
        ),
        // The whole of `i8`, further from its start than an `i8` reaches: only 0, 1, 2 count.
        (
            "signed_ends",
            "for i in (-128i8)..=127i8 { if i >= 0i8 && i < 3i8 { a = a * w[i] + 1.0 } }",
            forward,
        ),
        // A tensor each pass of the outer loop builds is gone when the reverse pass runs.
        (
            "inner_tensor",
            "for k in 0..1 {\n        val t = w * (k as f32 + 1.0)\n        \
             for i in 0..3 { a = a * t[i] + 1.0 }\n    }",
            forward,
        ),
    ];
    let mut functions = String::new();
    let mut calls = String::new();
    let mut expected = String::new();
    for (name, body, values) in forms {
        functions.push_str(&format!(
            "@checkpoint\nfunc kept_{name}(w: &Tensor<f32, [3]>, n: i32) -> f32 {{\n    \
             mut a = 1.0f32\n    {body}\n    a\n}}\n\
             @grad\nfunc {name}(w: &Tensor<f32, [3]>, n: i32) -> Tensor<f32, []> {{\n    \
             mut a = 1.0f32\n    {body}\n    Tensor::scalar(a)\n}}\n\
             @grad\nfunc again_{name}(w: &Tensor<f32, [3]>, n: i32) -> Tensor<f32, []> \
             {{ Tensor::scalar(kept_{name}(w, n)) }}\n"
        ));
        for call in [name.to_string(), format!("again_{name}")] {
            calls.push_str(&format!(
                "    {{\n        mut w: Tensor<f32, [3]> = [2.0, 3.0, 5.0]\n        \
                 val (l, g) = grad({call}(&w, 4))\n        \
                 println(\"{name} {{l.item()}} {{g[0]}} {{g[1]}} {{g[2]}}\")\n    }}\n"
            ));
            expected.push_str(&format!("{name} {values}\n"));
        }
    }
    let source = format!("{functions}\nfunc main() -> i32 {{\n{calls}    0\n}}\n");
    assert_eq!(stdout_of("counters.nr", &source), expected);
}
