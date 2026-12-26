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
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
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
    val l = loss(&mut w)
    l.backward()
    println("| {l.sum()} {w.grad()[0]} {w.grad()[1]}")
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
func {name}{order}(w: &mut Tensor<f32, [2]>, n: i32) -> Tensor<f32, []> {{
    mut h = w * 0.0 + 1.0
    {body}
    Tensor::scalar(h.sum())
}}
"
            ));
            calls.push_str(&format!(
                "        val {name}{order}_l = {name}{order}(&mut w, 2)
        {name}{order}_l.backward()
        show(\"{name}{order}\", {name}{order}_l.sum(), &w)
"
            ));
            expected.push_str(&format!("{name}{order} 97.0 32.0 108.0\n"));
            if order == 2 {
                calls.push_str("        curve(&w)\n");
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

func show(name: &string, l: f32, w: &Tensor<f32, [2]>) {{
    println(\"{{name}} {{l}} {{w.grad()[0]}} {{w.grad()[1]}}\")
}}

func curve(w: &Tensor<f32, [2]>) {{
    val h: &Tensor<f32, [2, 2]> = w.hessian()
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
func enums(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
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

@grad
func captured(w: &mut Tensor<f32, [2]>, stop: f32) -> Tensor<f32, []> {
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
func tuples(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut t = w * 1.0
    mut total = 0.0f32
    for i in 0..2 {
        val (next, part) = split(&t)
        t = next
        total = total + part
    }
    Tensor::scalar(total + t.sum())
}

func show(l: f32, w: &Tensor<f32, [2]>) { println("{l} {w.grad()[0]} {w.grad()[1]}") }

func main() -> i32 {
    for round in 0..2 {
        mut w: Tensor<f32, [2]> = [2.0, 3.0]
        val a = enums(&mut w)
        a.backward()
        show(a.sum(), &w)
        val b = captured(&mut w, 30.0)
        b.backward()
        show(b.sum(), &w)
        val c = tuples(&mut w)
        c.backward()
        show(c.sum(), &w)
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
func loss(w: &mut Tensor<f32, [2]>, k: &Tensor<f32, [2]>) -> Tensor<f32, []> {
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
    val l = loss(&mut w, &k)
    l.backward()
    println("{l.sum()} {w.grad()[0]} {w.grad()[1]}")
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
             @grad\nfunc {name}(w: &mut Tensor<f32, [3]>, n: i32) -> Tensor<f32, []> {{\n    \
             mut a = 1.0f32\n    {body}\n    Tensor::scalar(a)\n}}\n\
             @grad\nfunc again_{name}(w: &mut Tensor<f32, [3]>, n: i32) -> Tensor<f32, []> \
             {{ Tensor::scalar(kept_{name}(w, n)) }}\n"
        ));
        for call in [name.to_string(), format!("again_{name}")] {
            calls.push_str(&format!(
                "    {{\n        mut w: Tensor<f32, [3]> = [2.0, 3.0, 5.0]\n        \
                 val l = {call}(&mut w, 4)\n        l.backward()\n        val g = w.grad()\n        \
                 println(\"{name} {{l.item()}} {{g[0]}} {{g[1]}} {{g[2]}}\")\n    }}\n"
            ));
            expected.push_str(&format!("{name} {values}\n"));
        }
    }
    let source = format!("{functions}\nfunc main() -> i32 {{\n{calls}    0\n}}\n");
    assert_eq!(stdout_of("counters.nr", &source), expected);
}
