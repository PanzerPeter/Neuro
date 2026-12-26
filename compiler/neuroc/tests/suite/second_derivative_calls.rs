//! Every call under `@grad(order: 2)` chained to one derivative per callee: a recursive
//! callee differentiates twice, and the Hessian agrees however the body is written.
//!
//! The Hessians are worked out by hand in each test; `grad_differential` checks the same
//! machinery against finite differences of the compiled gradient.
use crate::compile_harness::{CompileTest, stdout_of};

const HELPERS: &str = r#"
func halve(x: f32, n: i32) -> f32 {
    if n > 0 { return halve(x * 0.5, n - 1) }
    return x
}

func power(x: f32, n: i32) -> f32 {
    if n == 0 { return 1.0 }
    x * power(x, n - 1)
}

func grown(t: &Tensor<f32, [2]>, n: i32) -> Tensor<f32, [2]> {
    if n == 0 { return t * t }
    val u = t * 1.5
    grown(&u, n - 1)
}

func mix(a: f32, b: f32) -> f32 { a * a * b }
"#;

#[test]
fn a_recursive_callee_differentiates_twice() {
    let source = format!(
        "{HELPERS}
@grad(order: 2)
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {{
    val g = grown(w, 2)
    return Tensor::scalar(halve(w.sum(), 3) + power(w[0], 3) + g.sum() + mix(w[0], w[1]))
}}

func main() -> i32 {{
    mut w: Tensor<f32, [2]> = [2.0, 0.5]
    val l = loss(&mut w)
    l.backward()
    val g = w.grad()
    val h: &Tensor<f32, [2, 2]> = w.hessian()
    println(\"{{l.sum()}} {{g[0]}} {{g[1]}} {{h[0, 0]}} {{h[0, 1]}} {{h[1, 0]}} {{h[1, 1]}}\")
    0
}}
"
    );
    // halve = (a + b) / 8; power = a^3; grown = sum((2.25 w)^2) = 5.0625 (a^2 + b^2);
    // mix = a^2 b. At (2, 0.5): H = [[12 + 10.125 + 2b, 2a], [2a, 10.125]].
    assert_eq!(
        stdout_of("hessian_recursion.nr", &source),
        "31.828125 34.375 9.1875 23.125 4.0 4.0 10.125\n"
    );
}

/// The recursive `power(x, 3)` as a tail expression, bound and returned, in an `if` arm,
/// through a closure and as a call argument: every form has the second derivative 6 x = 12.
#[test]
fn equivalent_forms_of_a_recursive_call_agree_twice() {
    let source = format!(
        "{HELPERS}
@grad(order: 2)
func tail(w: &mut Tensor<f32, [1]>) -> Tensor<f32, []> {{
    Tensor::scalar(power(w[0], 3))
}}

@grad(order: 2)
func bound(w: &mut Tensor<f32, [1]>) -> Tensor<f32, []> {{
    val p = power(w[0], 3)
    return Tensor::scalar(p)
}}

@grad(order: 2)
func arm(w: &mut Tensor<f32, [1]>) -> Tensor<f32, []> {{
    val p = if w[0] > 0.0 {{ power(w[0], 3) }} else {{ 0.0 }}
    Tensor::scalar(p)
}}

@grad(order: 2)
func through_closure(w: &mut Tensor<f32, [1]>) -> Tensor<f32, []> {{
    val f = |x: f32| -> f32 {{ power(x, 3) }}
    Tensor::scalar(f(w[0]))
}}

@grad(order: 2)
func argument(w: &mut Tensor<f32, [1]>) -> Tensor<f32, []> {{
    Tensor::scalar(power(power(w[0], 1), 3))
}}

func show(w: &Tensor<f32, [1]>) {{
    val h: &Tensor<f32, [1, 1]> = w.hessian()
    print(\"{{w.grad()[0]}}/{{h[0, 0]}} \")
}}

func main() -> i32 {{
    mut w: Tensor<f32, [1]> = [2.0]
    val a = tail(&mut w)
    a.backward()
    show(&w)
    val b = bound(&mut w)
    b.backward()
    show(&w)
    val c = arm(&mut w)
    c.backward()
    show(&w)
    val d = through_closure(&mut w)
    d.backward()
    show(&w)
    val e = argument(&mut w)
    e.backward()
    show(&w)
    println(\"\")
    0
}}
"
    );
    assert_eq!(
        stdout_of("hessian_forms.nr", &source),
        "12.0/12.0 12.0/12.0 12.0/12.0 12.0/12.0 12.0/12.0 \n"
    );
}

#[test]
fn second_derivatives_through_recursion_in_a_loop_leak_nothing() {
    let test = CompileTest::new();
    let source = format!(
        "{HELPERS}
@grad(order: 2)
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {{
    val g = grown(w, 2)
    Tensor::scalar(g.sum() + power(w[1], 3) + mix(w[0], w[1]))
}}

func main() -> i32 {{
    mut w: Tensor<f32, [2]> = [1.0, 2.0]
    mut i = 0
    while i < 50 {{
        val l = loss(&mut w)
        l.backward()
        i = i + 1
    }}
    val h: &Tensor<f32, [2, 2]> = w.hessian()
    h[1, 1] as i32
}}
"
    );
    // d2/dw1^2 = 10.125 + 6 w1 = 22.125.
    assert_eq!(
        test.run_leak_checked("hessian_recursion_leaks.nr", &source),
        22
    );
}

/// An element read at a run-time position, in a chained callee and in a loop of the body.
/// `w1^2 + w0^2 w1^2` at `(2, 3)`: 45, gradient `[2 w0 w1^2, 2 w1 + 2 w0^2 w1] = [36, 30]`,
/// Hessian `[[2 w1^2, 4 w0 w1], [.., 2 + 2 w0^2]] = [[18, 24], [24, 10]]`.
#[test]
fn a_run_time_element_read_differentiates_twice() {
    let source = r#"
func pick(t: &Tensor<f32, [2]>, i: i64) -> f32 { t[i] * t[i] }

@grad(order: 2)
func loss(w: &mut Tensor<f32, [2]>, i: i64) -> Tensor<f32, []> {
    mut product = 1.0f32
    for k in 0..2 {
        product = product * w[k] * w[k]
    }
    Tensor::scalar(pick(w, i) + product)
}

func main() -> i32 {
    mut w: Tensor<f32, [2]> = [2.0, 3.0]
    val l = loss(&mut w, 1)
    l.backward()
    val g = w.grad()
    val h: &Tensor<f32, [2, 2]> = w.hessian()
    println("{l.item()} {g[0]} {g[1]} {h[0, 0]} {h[0, 1]} {h[1, 0]} {h[1, 1]}")
    0
}
"#;
    assert_eq!(
        stdout_of("hessian_run_time_read.nr", source),
        "45.0 36.0 30.0 18.0 24.0 24.0 10.0\n"
    );
}

/// A run-time slice inside a chained callee is refused at the slice.
#[test]
fn a_run_time_slice_in_a_callee_under_order_two_is_reported_at_the_slice() {
    let test = CompileTest::new();
    let source = r#"
func pick(t: &Tensor<f32, [2, 2]>, i: i64) -> f32 { t[i, ..].sum() }

@grad(order: 2)
func loss(w: &mut Tensor<f32, [2, 2]>, i: i64) -> Tensor<f32, []> {
    val s = pick(w, i)
    Tensor::scalar(s * s)
}
"#;
    let diagnostics = test
        .check("hessian_run_time_slice.nr", source)
        .expect_err("a run-time slice has no second derivative");
    assert!(
        diagnostics.contains("a slice at a position known only at run time"),
        "{diagnostics}"
    );
    assert!(diagnostics.contains(":2:53"), "{diagnostics}");
}
