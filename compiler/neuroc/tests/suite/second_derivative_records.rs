//! Records under `@grad(order: 2)`: the second derivative carries a tangent through what the
//! first one stored, so a called function's forward computation runs once per pass over the
//! body, and a sum lent to a traversal's function is lent there too.
//!
//! Expected Hessians are worked out by hand in each test.
use std::fs;
use std::process::Command;

use crate::compile_harness::{CompileTest, neuroc_path, stdout_of};

/// `(x0 x1)^3` at `[2, 1]`, with `u = x0 x1 = 2`: value 8, gradient `3 u^2 (x1, x0)`, Hessian
/// `6 u x1^2`, `3 u^2 + 6 u^2` and `6 u x0^2`.
const CUBE: &str = "8.0 12.0 24.0 12.0 36.0 36.0 48.0\n";

fn hessian_of(name: &str, helpers: &str, body: &str) -> String {
    let source = format!(
        "{helpers}
@grad(order: 2)
func loss(x: &Tensor<f64, [2]>) -> f64 {{
{body}
}}

func main() -> i32 {{
    val x: Tensor<f64, [2]> = [2.0, 1.0]
    val (l, g, h) = grad(loss(&x))
    println(\"{{l}} {{g[0]}} {{g[1]}} {{h[0, 0]}} {{h[0, 1]}} {{h[1, 0]}} {{h[1, 1]}}\")
    0
}}
"
    );
    stdout_of(name, &source)
}

/// A `@no_grad` call cannot be differentiated away, so what it prints counts the runs: one for
/// the gradient and one per row of the Hessian, at every depth.
#[test]
fn a_nested_callee_runs_forward_once_per_pass() {
    let source = r#"
@no_grad
func tick(depth: i32) { println("t{depth}") }

func inner(x: &Tensor<f64, [2]>) -> Tensor<f64, [2]> {
    tick(3)
    x * x
}
func middle(x: &Tensor<f64, [2]>) -> Tensor<f64, [2]> {
    tick(2)
    inner(x) * x
}
func outer(x: &Tensor<f64, [2]>) -> Tensor<f64, [2]> {
    tick(1)
    middle(x).sin()
}
func down(x: f64, n: i32) -> f64 {
    tick(9)
    if n == 0 { x } else { down(x * x, n - 1) * x }
}

@grad(order: 2)
func loss(x: &Tensor<f64, [2]>) -> f64 { outer(x).sum() + down(x[0], 5) }

func main() -> i32 {
    val x: Tensor<f64, [2]> = [0.5, 0.25]
    val (l, g, h) = grad(loss(&x))
    if h[0, 1] == 0.0 { 0 } else { 1 }
}
"#;
    let output = stdout_of("second_records_count.nr", source);
    let count = |line: &str| output.lines().filter(|l| *l == line).count();
    assert_eq!([count("t1"), count("t2"), count("t3")], [3, 3, 3]);
    assert_eq!(count("t9"), 3 * 6);
}

#[test]
fn equivalent_forms_of_a_record_agree() {
    let cube = "func cube(u: f64) -> f64 { u * u * u }";
    let forms = [
        ("tail", cube, "    cube(x[0] * x[1])"),
        (
            "bound",
            cube,
            "    val u = x[0] * x[1]\n    val c = cube(u)\n    c",
        ),
        (
            "arm",
            "enum Side { Low(f64), High(f64, f64) }
func cube(u: f64) -> f64 {
    val side = if u > 1.0 { Side::High(u, u * u) } else { Side::Low(u) }
    match side { Side::Low(a) => a, Side::High(a, b) => a * b }
}",
            "    val u = x[0] * x[1]\n    if u > 0.0 { if u > 1.0 { cube(u) } else { u } } else { 0.0 }",
        ),
        (
            "generic",
            "func grow<N>(x: &Tensor<f64, [N]>, by: f64) -> Tensor<f64, [N]> { x * by * by }",
            "    val u = x[0] * x[1]\n    grow(x, u)[0] * x[1]",
        ),
        (
            "closure",
            "func twice(f: (f64) -> f64, u: f64) -> f64 { f(f(u)) }",
            "    val u = x[0] * x[1]\n    twice(|a| a * u, u)",
        ),
        (
            "recursive",
            "func raise(u: f64, n: i32) -> f64 { if n == 0 { 1.0 } else { u * raise(u, n - 1) } }",
            "    raise(x[0] * x[1], 3)",
        ),
        (
            "recursive_pair",
            "func raise(u: f64, n: i32) -> (f64, f64) {
    if n == 0 { return (1.0, u) }
    val (a, b) = raise(u, n - 1)
    (a * b, b)
}",
            "    val (a, _) = raise(x[0] * x[1], 3)\n    a",
        ),
        (
            "loop",
            "func raise(u: f64) -> f64 {
    mut p = 1.0
    for i in 0..9 {
        if i % 3 != 0 { continue }
        p = p * u
    }
    p
}",
            "    raise(x[0] * x[1])",
        ),
        (
            "checkpoint",
            "@checkpoint
func raise(u: f64, n: i32) -> f64 {
    if n == 0 { return 1.0 }
    mut p = 1.0
    for i in 0..1 { p = p * u }
    p * raise(u, n - 1)
}",
            "    raise(x[0] * x[1], 3)",
        ),
        (
            "traversal",
            "",
            "    val w = x * 1.0
    val y = x.map(|a| a * w[0] * w[1])
    y[0] * x[1] * w[0] * w[1]",
        ),
    ];
    for (form, helpers, body) in forms {
        let name = format!("second_records_{form}.nr");
        assert_eq!(hessian_of(&name, helpers, body), CUBE, "{form}");
    }
}

/// The element a `.max()`, a sort or a `.topk()` picks, and a slice, carry their tangent from
/// where they were read. `f = x0^2 x1` at `[2, 1]`: Hessian `2 x1`, `2 x0` and 0.
#[test]
fn picked_elements_carry_their_tangent() {
    let bodies = [
        ("max", "    val s = x * x\n    s.max() * x[1]"),
        (
            "sort",
            "    val s = (x * x).sort(descending: true)\n    s[0] * x[1]",
        ),
        (
            "top",
            "    val (v, _) = (x * x).topk(k: 1)\n    v[0] * x[1]",
        ),
        (
            "axis",
            "    val m = Tensor::stack([&(x * x), x], axis: 0)\n    m.max(axis: 1)[0] * x[1]",
        ),
        ("slice", "    val s = x * x\n    s[0..1].sum() * x[1]"),
    ];
    for (form, body) in bodies {
        let name = format!("second_picked_{form}.nr");
        let output = hessian_of(&name, "", body);
        assert_eq!(output, "4.0 4.0 4.0 2.0 4.0 4.0 0.0\n", "{form}");
    }
}

/// A tensor of run-time extent the derivative reads is no obstacle to a second one:
/// `f = c^2 (1 + 2 + 3)`, whose second derivative is 12.
#[test]
fn a_constant_of_dynamic_shape_differentiates_twice() {
    let source = r#"
@grad(wrt: [c], order: 2)
func loss(x: &Tensor<f64, [?]>, c: f64) -> f64 {
    val y = x * c
    (&y * c).sum()
}
func main() -> i32 {
    val held: Tensor<f64, [3]> = [1.0, 2.0, 3.0]
    val x: Tensor<f64, [?]> = held
    val (l, g, h) = grad(loss(&x, 2.0))
    println("{l} {g} {h}")
    0
}
"#;
    assert_eq!(stdout_of("second_dynamic.nr", source), "24.0 24.0 12.0\n");
}

const MIXED: &str = r#"
func fold(x: &Tensor<f64, [8]>, n: i32) -> Tensor<f64, [8]> {
    if n == 0 { return x.sin() }
    val y = fold(&(x * 0.9), n - 1)
    val w = y.map(|a| a * x[1] + x[2])
    if n % 2 == 0 { &w * x } else { w.sort() }
}

@checkpoint
func run(x: &Tensor<f64, [8]>, n: i32) -> Tensor<f64, [8]> {
    mut s = x * 1.0
    for i in 0..n {
        for j in 0..i { s = (&s * x).tanh() }
        s = s + fold(x, 2)
    }
    s
}

@grad(order: 2)
func loss(x: &Tensor<f64, [8]>) -> f64 { (run(x, 6) * fold(x, 3)).sum() }

func main() -> i32 {
    mut x: Tensor<f64, [8]> = Tensor::<f64, [8]>::ones() * 0.5
    for round in 0..5 {
        val (l, g, h) = grad(loss(&x))
        x -= 0.0001 * g
        if h[1, 2] != h[1, 2] { return 1 }
    }
    0
}
"#;

#[test]
fn records_with_tangents_leak_nothing() {
    let test = CompileTest::new();
    assert_eq!(test.run_leak_checked("second_records_leak.nr", MIXED), 0);
}

/// A tensor the function of a `.map` reads gets its partial, and that partial's tangent, added
/// into sums it is lent. By value, each element would allocate a tensor of the capture's size.
#[test]
fn a_traversal_lends_its_sums_to_both_derivatives() {
    let source = r#"
@grad(wrt: [w], order: 2)
func loss(x: &Tensor<f32, [64]>, w: &Tensor<f32, [4]>) -> f32 {
    x.map(|v| v * w[0] * w[1] + w[2] * w[2]).sum()
}
func main() -> i32 {
    val x = Tensor::<f32, [64]>::ones()
    val w = Tensor::<f32, [4]>::ones()
    val (l, g, h) = grad(loss(&x, &w))
    println("{h[0, 1]} {h[2, 2]} {h[3, 3]}")
    0
}
"#;
    assert_eq!(stdout_of("second_lent.nr", source), "64.0 128.0 0.0\n");
    let test = CompileTest::new();
    let path = test.write_source("second_lent_ir.nr", source);
    let out = path.with_extension("ll");
    let status = Command::new(neuroc_path())
        .args(["compile", "--emit", "llvm-ir", "-O", "0", "-o"])
        .args([&out, &path])
        .status()
        .expect("neuroc runs");
    assert!(status.success());
    let ir = fs::read_to_string(&out).expect("the IR is written");
    let generated = |line: &&str| {
        line.starts_with("define")
            && (line.contains("fn.__ad_joint") || line.contains("fn.__ad_tan"))
    };
    let lines: Vec<&str> = ir.lines().filter(generated).collect();
    assert!(!lines.is_empty(), "no generated function in the IR");
    for line in lines {
        let result = line.split('@').next().unwrap_or_default();
        assert!(!result.contains("ptr"), "returns a tensor: {line}");
    }
}
