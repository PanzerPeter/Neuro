//! A call in a `@grad` body chained to one derivative per callee: recursion, mutual
//! recursion and a shared helper differentiate, a closure reads a borrowed capture, and
//! the same computation agrees however the body is written.
//!
//! The gradients are worked out by hand in each test; `grad_differential` checks the
//! same machinery against finite differences.
use crate::compile_harness::{CompileTest, stdout_of};
use std::process::Command;

const HELPERS: &str = r#"
func power(x: f32, n: i32) -> f32 {
    if n == 0 { return 1.0 }
    x * power(x, n - 1)
}

func ping(n: i32, x: f32) -> f32 {
    if n == 0 { return x }
    pong(n - 1, x * 2.0)
}

func pong(n: i32, x: f32) -> f32 {
    if n == 0 { return x * x }
    ping(n - 1, x + 1.0)
}

func grown(t: &Tensor<f32, [2]>, n: i32) -> Tensor<f32, [2]> {
    if n == 0 { return t * 1.0 }
    val u = t * 1.5
    grown(&u, n - 1)
}
"#;

#[test]
fn recursion_and_mutual_recursion_differentiate() {
    let source = format!(
        "{HELPERS}
@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {{
    val g = grown(w, 2)
    Tensor::scalar(power(w[0], 3) + ping(3, w[1]) + g.sum())
}}

func main() -> i32 {{
    mut w: Tensor<f32, [2]> = [2.0, 0.5]
    val l = loss(&mut w)
    l.backward()
    val g = w.grad()
    println(\"{{l.sum()}} {{g[0]}} {{g[1]}}\")
    0
}}
"
    );
    // power = w0^3; ping(3, x) = (4x + 2)^2; grown(w, 2) = 2.25 w.
    // l = 8 + 16 + 5.625; dl/dw0 = 12 + 2.25; dl/dw1 = 8 (4 w1 + 2) + 2.25.
    assert_eq!(
        stdout_of("grad_recursion.nr", &source),
        "29.625 14.25 34.25\n"
    );
}

#[test]
fn a_helper_called_from_many_sites_is_derived_once() {
    let test = CompileTest::new();
    let source = r#"
func sq(t: &Tensor<f32, [3]>) -> f32 {
    (t * t).sum()
}

@grad
func loss(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    val v = w * 2.0
    Tensor::scalar(sq(w) + sq(&v) + sq(w) * 3.0)
}
"#;
    let path = test.write_source("grad_shared.nr", source);
    let ir_path = path.with_extension("ll");
    let output = Command::new(env!("CARGO_BIN_EXE_neuroc"))
        .args(["compile", "--emit", "llvm-ir", "-o"])
        .arg(&ir_path)
        .arg(&path)
        .output()
        .expect("run neuroc");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let ir = std::fs::read_to_string(&ir_path).expect("read IR");
    let defined = |prefix: &str| {
        ir.lines()
            .filter(|line| line.starts_with("define") && line.contains(prefix))
            .count()
    };
    assert_eq!(defined("@__ad_fwd"), 1, "{ir}");
    assert_eq!(defined("@__ad_rev"), 1, "{ir}");
}

#[test]
fn a_closure_reads_a_borrowed_capture() {
    let source = r#"
@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val scale = w * 2.0
    val f = || (w * scale.clone()).mean()
    val g = || scale.mean()
    Tensor::scalar(f() + g())
}

func main() -> i32 {
    mut w: Tensor<f32, [2]> = [1.0, 2.0]
    val l = loss(&mut w)
    l.backward()
    val g = w.grad()
    println("{l.sum()} {g[0]} {g[1]}")
    0
}
"#;
    // f = mean(2 w^2), g = mean(2 w): l = 5 + 3, dl/dw = 2 w + 1.
    assert_eq!(
        stdout_of("grad_borrowed_capture.nr", source),
        "8.0 3.0 5.0\n"
    );
}

/// The recursive `power(x, 3)` as a tail expression, bound and returned, in an `if` arm,
/// through a closure and as a call argument: every form has the gradient 3 x^2 = 12.
#[test]
fn equivalent_forms_of_a_recursive_call_agree() {
    let source = format!(
        "{HELPERS}
@grad
func tail(w: &mut Tensor<f32, [1]>) -> Tensor<f32, []> {{
    Tensor::scalar(power(w[0], 3))
}}

@grad
func bound(w: &mut Tensor<f32, [1]>) -> Tensor<f32, []> {{
    val p = power(w[0], 3)
    return Tensor::scalar(p)
}}

@grad
func arm(w: &mut Tensor<f32, [1]>) -> Tensor<f32, []> {{
    val p = if w[0] > 0.0 {{ power(w[0], 3) }} else {{ 0.0 }}
    Tensor::scalar(p)
}}

@grad
func through_closure(w: &mut Tensor<f32, [1]>) -> Tensor<f32, []> {{
    val f = |x: f32| -> f32 {{ power(x, 3) }}
    Tensor::scalar(f(w[0]))
}}

@grad
func argument(w: &mut Tensor<f32, [1]>) -> Tensor<f32, []> {{
    Tensor::scalar(power(power(w[0], 1), 3))
}}

func main() -> i32 {{
    mut w: Tensor<f32, [1]> = [2.0]
    val a = tail(&mut w)
    a.backward()
    print(\"{{w.grad()[0]}} \")
    val b = bound(&mut w)
    b.backward()
    print(\"{{w.grad()[0]}} \")
    val c = arm(&mut w)
    c.backward()
    print(\"{{w.grad()[0]}} \")
    val d = through_closure(&mut w)
    d.backward()
    print(\"{{w.grad()[0]}} \")
    val e = argument(&mut w)
    e.backward()
    println(\"{{w.grad()[0]}}\")
    0
}}
"
    );
    assert_eq!(
        stdout_of("grad_forms.nr", &source),
        "12.0 12.0 12.0 12.0 12.0\n"
    );
}

#[test]
fn recursive_derivatives_in_a_loop_leak_nothing() {
    let test = CompileTest::new();
    let source = format!(
        "{HELPERS}
@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {{
    val g = grown(w, 3)
    Tensor::scalar(g.sum() + power(w[1], 2))
}}

func main() -> i32 {{
    mut w: Tensor<f32, [2]> = [1.0, 2.0]
    mut i = 0
    while i < 50 {{
        val l = loss(&mut w)
        l.backward()
        i = i + 1
    }}
    w.grad()[1] as i32
}}
"
    );
    // dl/dw1 = 1.5^3 + 2 w1 = 7.375.
    assert_eq!(test.run_leak_checked("grad_recursion_leaks.nr", &source), 7);
}

#[test]
fn recursion_under_order_two_is_reported_where_it_recurses() {
    let test = CompileTest::new();
    let source = r#"
func halve(x: f32, n: i32) -> f32 {
    if n > 0 { return halve(x * 0.5, n - 1) }
    return x
}

@grad(order: 2)
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    return Tensor::scalar(halve(w.sum(), 3))
}
"#;
    let diagnostics = test
        .check("grad_recursion_order_two.nr", source)
        .expect_err("a second derivative still inlines its calls");
    assert!(diagnostics.contains("recursive call"), "{diagnostics}");
    assert!(diagnostics.contains(":3:23"), "{diagnostics}");
}

const APPLY: &str = r#"
func square(v: f32) -> f32 { v * v }

func cube(v: f32) -> f32 { v * v * v }

func apply(f: (f32) -> f32, x: f32, n: i32) -> f32 {
    if n == 0 { return f(x) }
    apply(f, x * 2.0, n - 1)
}

func twice(f: (f32) -> f32, x: f32) -> f32 { apply(f, apply(f, x, 0), 0) }
"#;

/// A call passing a function value gets a pair per function it names, so recursion through
/// it differentiates, a closure's active capture gets its adjoint, and a function value
/// passed on to another helper keeps its target.
#[test]
fn a_call_passing_a_function_value_recurses() {
    let source = format!(
        "{APPLY}
@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {{
    val k = w[1]
    val t = w * 1.0
    val scaled = |v: f32| -> f32 {{ v * k }}
    val weighted = |v: f32| -> f32 {{ v * t.sum() }}
    Tensor::scalar(apply(square, w[0], 2) + apply(scaled, w[0], 1) + apply(|v| v * k, w[1], 0) + twice(cube, w[0]) + apply(weighted, 1.0, 0))
}}

func main() -> i32 {{
    mut w: Tensor<f32, [2]> = [1.5, 3.0]
    val l = loss(&mut w)
    l.backward()
    val g = w.grad()
    println(\"{{l.sum()}} {{g[0]}} {{g[1]}}\")
    0
}}
"
    );
    // (4 w0)^2 + 2 w0 w1 + w1^2 + w0^9 + w0 + w1 at w = (1.5, 3):
    // l = 36 + 9 + 9 + 38.443359375 + 4.5; dl/dw0 = 48 + 6 + 9 w0^8 + 1, dl/dw1 = 3 + 6 + 1.
    assert_eq!(
        stdout_of("grad_function_value.nr", &source),
        "96.94336 285.66016 10.0\n"
    );
}

#[test]
fn a_helper_gets_one_pair_per_function_passed() {
    let test = CompileTest::new();
    let source = format!(
        "{APPLY}
@grad
func loss(w: &mut Tensor<f32, [1]>) -> Tensor<f32, []> {{
    Tensor::scalar(apply(square, w[0], 1) + apply(square, w[0] * 2.0, 3) + apply(cube, w[0], 1))
}}
"
    );
    let path = test.write_source("grad_function_pairs.nr", &source);
    let ir_path = path.with_extension("ll");
    let output = Command::new(env!("CARGO_BIN_EXE_neuroc"))
        .args(["compile", "--emit", "llvm-ir", "-o"])
        .arg(&ir_path)
        .arg(&path)
        .output()
        .expect("run neuroc");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let ir = std::fs::read_to_string(&ir_path).expect("read IR");
    let defined = |prefix: &str| {
        ir.lines()
            .filter(|line| line.starts_with("define") && line.contains(prefix))
            .count()
    };
    // `apply` at `square` and at `cube`; `square` and `cube` themselves are called through
    // the bound parameter, so each gets its own pair too.
    assert_eq!(defined("@__ad_fwd"), 4, "{ir}");
    assert_eq!(defined("@__ad_rev"), 4, "{ir}");
}

/// `apply(|v| v * k, x, 1)` = 2 x k at x = 2, k = 3, written five ways: every form has the
/// gradient (2 k, 2 x) = (6, 4).
#[test]
fn equivalent_forms_of_a_function_value_call_agree() {
    let source = format!(
        "{APPLY}
@grad
func tail(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {{
    val k = w[1]
    Tensor::scalar(apply(|v| v * k, w[0], 1))
}}

@grad
func bound(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {{
    val k = w[1]
    val f = |v: f32| -> f32 {{ v * k }}
    val p = apply(f, w[0], 1)
    return Tensor::scalar(p)
}}

@grad
func arm(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {{
    val k = w[1]
    val p = if k > 0.0 {{ apply(|v| v * k, w[0], 1) }} else {{ 0.0 }}
    Tensor::scalar(p)
}}

@grad
func nested(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {{
    val k = w[1]
    Tensor::scalar(apply(|v| v * k, apply(|v| v, w[0], 0), 1))
}}

@grad
func through_closure(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {{
    val k = w[1]
    val run = |x: f32| -> f32 {{ apply(|v| v * k, x, 1) }}
    Tensor::scalar(run(w[0]))
}}

func main() -> i32 {{
    mut w: Tensor<f32, [2]> = [2.0, 3.0]
    val a = tail(&mut w)
    a.backward()
    print(\"{{w.grad()[0]}},{{w.grad()[1]}} \")
    val b = bound(&mut w)
    b.backward()
    print(\"{{w.grad()[0]}},{{w.grad()[1]}} \")
    val c = arm(&mut w)
    c.backward()
    print(\"{{w.grad()[0]}},{{w.grad()[1]}} \")
    val d = nested(&mut w)
    d.backward()
    print(\"{{w.grad()[0]}},{{w.grad()[1]}} \")
    val e = through_closure(&mut w)
    e.backward()
    println(\"{{w.grad()[0]}},{{w.grad()[1]}}\")
    0
}}
"
    );
    assert_eq!(
        stdout_of("grad_function_forms.nr", &source),
        "6.0,4.0 6.0,4.0 6.0,4.0 6.0,4.0 6.0,4.0\n"
    );
}
