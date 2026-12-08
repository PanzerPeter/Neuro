// Elementwise math: `.exp()`, `.log()`, `.sqrt()`, `.tanh()`, `.sin()`, `.cos()`, `.erf()`,
// `.abs()`, `.pow(p)` and `.clamp(lo, hi)` on float scalars and float tensors, and their
// derivatives in a `@grad` body.
//
// Every program answers through its exit code, one digit or bit per check, so a wrong
// value is identifiable from the code alone. Values are compared within a tolerance
// wide enough for `f32` rounding and far too narrow for a wrong function.
use crate::compile_harness::{CompileTest, compile_tagged, stdout_of};

/// `|a - b| < 1e-4`, written in Neuro so every program can share it.
const CLOSE: &str = r#"
func close(a: f64, b: f64) -> bool {
    val d = a - b
    return d < 0.0001 && d > -0.0001
}
"#;

fn run(test: &CompileTest, name: &str, body: &str) -> i32 {
    let source = format!("{CLOSE}{body}");
    test.compile_and_run(name, &source)
        .unwrap_or_else(|e| panic!("{name} failed: {e}"))
}

#[test]
fn scalar_math_computes_each_function() {
    let test = CompileTest::new();
    let exit = run(
        &test,
        "math_scalars.nr",
        r#"
func main() -> i32 {
    val x: f64 = 2.0
    val h: f32 = 0.25
    mut code: i32 = 0
    if close(x.exp(), 7.38905609893065) { code += 1 }
    if close(x.log(), 0.6931471805599453) { code += 2 }
    if close(x.sqrt(), 1.4142135623730951) { code += 4 }
    if close(x.tanh(), 0.9640275800758169) { code += 8 }
    if close((0.0 - x).abs(), 2.0) { code += 16 }
    if close(x.pow(10.0), 1024.0) { code += 32 }
    if close((h.sqrt() + h.pow(0.5)) as f64, 1.0) { code += 64 }
    return code
}
"#,
    );
    assert_eq!(exit, 127);
}

#[test]
fn tensor_math_applies_per_element_and_keeps_the_receiver() {
    let test = CompileTest::new();
    // `t` is read by every call and is still whole at the end; the chained `.exp().log()`
    // releases its temporary and gives back the input.
    let exit = run(
        &test,
        "math_tensors.nr",
        r#"
func main() -> i32 {
    val t: Tensor<f64, [2, 2]> = [[1.0, -4.0], [0.0, 9.0]]
    val roots = t.abs().sqrt()
    val round_trip = (&t * 1.0).exp().log()
    val squares = t.pow(2.0)
    mut code: i32 = 0
    if close(roots[0, 1], 2.0) && close(roots[1, 1], 3.0) && close(roots[1, 0], 0.0) { code += 1 }
    if close(round_trip.sum(), t.sum()) { code += 2 }
    if close(squares.sum(), 98.0) { code += 4 }
    if close(t.tanh()[0, 0], 0.7615941559557649) { code += 8 }
    return code
}
"#,
    );
    assert_eq!(exit, 15);
}

#[test]
fn half_precision_tensors_are_computed_widened() {
    let test = CompileTest::new();
    let exit = run(
        &test,
        "math_half.nr",
        r#"
func main() -> i32 {
    val b: Tensor<bf16, [2]> = [4.0bf16, 16.0bf16]
    val h: Tensor<f16, [2]> = [0.5f16, 1.5f16]
    val roots = b.sqrt()
    val powered = b.pow(0.5bf16)
    val curved = h.tanh()
    mut code: i32 = 0
    if roots[0] as f64 == 2.0 && roots[1] as f64 == 4.0 { code += 1 }
    if powered[1] as f64 == 4.0 { code += 2 }
    // f16 carries about three decimal digits.
    val d = curved[1] as f64 - 0.9051482536448664
    if d < 0.001 && d > -0.001 { code += 4 }
    return code
}
"#,
    );
    assert_eq!(exit, 7);
}

#[test]
fn out_of_domain_inputs_follow_ieee_754() {
    let test = CompileTest::new();
    let exit = run(
        &test,
        "math_domain.nr",
        r#"
func main() -> i32 {
    val zero: f64 = 0.0
    val minus: f64 = 0.0 - 1.0
    mut code: i32 = 0
    if zero.log() < 0.0 - 1.0e300 { code += 1 }
    if minus.log().is_nan() { code += 2 }
    if minus.sqrt().is_nan() { code += 4 }
    return code
}
"#,
    );
    assert_eq!(exit, 7);
}

#[test]
fn every_rule_differentiates_through_backward() {
    let test = CompileTest::new();
    // The hand derivative of each term at w = [0.5, 1.0, 2.0]: exp, 1/x, 1/(2 sqrt x),
    // 1 - tanh^2 and 3 x^2 per element, plus exp + 2x + sign for the scalar terms of w0.
    let exit = run(
        &test,
        "math_grad.nr",
        r#"
@grad
func loss(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    val e = w.exp()
    val l = w.log()
    val s = w.sqrt()
    val t = w.tanh()
    val p = w.pow(3.0)
    val x = w[0]
    val scalar = x.exp() + x.pow(2.0) + x.abs()
    return Tensor::scalar(e.sum() + l.sum() + s.sum() + t.sum() + p.sum() + scalar)
}

func main() -> i32 {
    mut w: Tensor<f32, [3]> = [0.5, 1.0, 2.0]
    val l = loss(&mut w)
    l.backward()
    val g = w.grad()
    mut code: i32 = 0
    if close(g[0] as f64, 9.540997055552731) { code += 1 }
    if close(g[1] as f64, 7.6382561700730705) { code += 2 }
    if close(g[2] as f64, 20.31326031437709) { code += 4 }
    return code
}
"#,
    );
    assert_eq!(exit, 7);
}

#[test]
fn the_gradient_of_abs_is_zero_at_exactly_zero() {
    let test = CompileTest::new();
    let exit = run(
        &test,
        "math_abs_grad.nr",
        r#"
@grad
func l1(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    return Tensor::scalar(w.abs().sum())
}

func main() -> i32 {
    mut w: Tensor<f32, [3]> = [-2.0, 0.0, 3.0]
    val l = l1(&mut w)
    l.backward()
    val g = w.grad()
    mut code: i32 = 0
    if g[0] == -1.0 { code += 1 }
    if g[1] == 0.0 { code += 2 }
    if g[2] == 1.0 { code += 4 }
    return code
}
"#,
    );
    assert_eq!(exit, 7);
}

#[test]
fn math_on_half_precision_in_a_grad_body_is_refused_where_it_is() {
    let test = CompileTest::new();
    let source = r#"
@grad(wrt: [w])
func loss(w: &mut Tensor<f32, [2]>, h: &Tensor<bf16, [2]>) -> Tensor<f32, []> {
    val r = h.sqrt()
    return Tensor::scalar(w.sum())
}
"#;
    let diagnostics = test
        .check("math_grad_half.nr", source)
        .expect_err("half-precision elements have no derivative");
    assert!(
        diagnostics.contains("elementwise math on half-precision elements"),
        "{diagnostics}"
    );
    assert!(diagnostics.contains(":4:13"), "{diagnostics}");
}

#[test]
fn an_integer_receiver_has_no_math() {
    let test = CompileTest::new();
    let source = r#"
func main() -> i32 {
    val n: i32 = 9
    return n.sqrt()
}
"#;
    let diagnostics = test
        .check("math_integer.nr", source)
        .expect_err("an integer has no `.sqrt()`");
    assert!(diagnostics.contains("sqrt"), "{diagnostics}");
}

#[test]
fn sin_cos_erf_and_clamp_match_reference_values_and_ieee_754() {
    let test = CompileTest::new();
    // `clamp` is `min(max(x, lo), hi)` with NaN propagating: a NaN `x` stays NaN, `lo > hi`
    // gives `hi`, and `-0.0` raised to a `0.0` bound is `+0.0`.
    let exit = run(
        &test,
        "math_trig.nr",
        r#"
func main() -> i32 {
    val x: f64 = 0.75
    val y: f32 = -2.25
    val h: f16 = 1.5 as f16
    val nan: f64 = 0.0 / 0.0
    mut code: i32 = 0
    if close(x.sin(), 0.6816387600233341) && close(x.cos(), 0.7316888688738209) { code += 1 }
    if close(x.erf(), 0.7111556336535151) && close((y.erf()) as f64, -0.998537283) { code += 2 }
    if x.clamp(-0.5, 0.5) == 0.5 && y.clamp(-1.0, 1.0) == -1.0 && x.clamp(0.0, 1.0) == x { code += 4 }
    if nan.clamp(0.0, 1.0).is_nan() && (5.0).clamp(2.0, 1.0) == 1.0 { code += 8 }
    if 1.0 / (-0.0).clamp(0.0, 1.0) > 0.0 { code += 16 }
    if close(h.sin() as f64, 0.99755859375) && h.clamp(0.0 as f16, 1.0 as f16) == 1.0 as f16 { code += 32 }
    return code
}
"#,
    );
    assert_eq!(exit, 63);
}

/// `.erf()` and `.clamp(lo, hi)` on a tensor give the scalar function's bits at every element,
/// written five ways: as a tail expression, bound then returned, in a `match` arm, through a
/// `.map` closure, and through a generic function. Any form that disagrees with the scalar
/// loop sets its own bit.
#[test]
fn erf_and_clamp_agree_bit_for_bit_across_equivalent_forms() {
    let test = CompileTest::new();
    let exit = run(
        &test,
        "math_forms.nr",
        r#"
func tail(t: &Tensor<f32, [6]>) -> Tensor<f32, [6]> {
    t.erf().clamp(-0.5, 0.75)
}

func bound(t: &Tensor<f32, [6]>) -> Tensor<f32, [6]> {
    val e = t.erf()
    val k = e.clamp(-0.5, 0.75)
    return k
}

func arm(t: &Tensor<f32, [6]>, pick: i32) -> Tensor<f32, [6]> {
    match pick {
        0 => t.erf().clamp(-0.5, 0.75),
        _ => t.clone(),
    }
}

func generic<T: Float>(t: &Tensor<T, [6]>, lo: T, hi: T) -> Tensor<T, [6]> {
    t.erf().clamp(lo, hi)
}

func agrees(r: &Tensor<f32, [6]>, t: &Tensor<f32, [6]>) -> bool {
    mut i = 0
    while i < 6 {
        if r[i] != t[i].erf().clamp(-0.5, 0.75) { return false }
        i += 1
    }
    true
}

func main() -> i32 {
    val t: Tensor<f32, [6]> = [-3.0, -0.4, 0.0, 0.3, 0.8, 2.5]
    mut code: i32 = 0
    if agrees(&tail(&t), &t) { code += 1 }
    if agrees(&bound(&t), &t) { code += 2 }
    if agrees(&arm(&t, 0), &t) { code += 4 }
    if agrees(&t.map(|x: f32| -> f32 { x.erf().clamp(-0.5, 0.75) }), &t) { code += 8 }
    if agrees(&generic(&t, -0.5f32, 0.75f32), &t) { code += 16 }
    return code
}
"#,
    );
    assert_eq!(exit, 31);
}

#[test]
fn sin_cos_erf_and_clamp_differentiate_through_backward() {
    let test = CompileTest::new();
    // At w = [0.25, -0.75, 2.0], each element's derivative is cos(w) - sin(w) +
    // 2/sqrt(pi) exp(-w^2) + (1 inside [-0.75, 1.0], else 0): the lower bound itself is
    // inside, and 2.0 is clamped away.
    let exit = run(
        &test,
        "math_trig_grad.nr",
        r#"
@grad
func loss(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    val s = w.sin()
    val c = w.cos()
    val e = w.erf()
    val k = w.clamp(-0.75, 1.0)
    return Tensor::scalar(s.sum() + c.sum() + e.sum() + k.sum())
}

func main() -> i32 {
    mut w: Tensor<f32, [3]> = [0.25, -0.75, 2.0]
    val l = loss(&mut w)
    l.backward()
    val g = w.grad()
    mut code: i32 = 0
    if close(g[0] as f64, 2.7815225918) { code += 1 }
    if close(g[1] as f64, 3.0562586981) { code += 2 }
    if close(g[2] as f64, -1.3047772780) { code += 4 }
    return code
}
"#,
    );
    assert_eq!(exit, 7);
}

/// An infinite input on an infinite bound is inside the range, so the gradient passes
/// through it: scaled by zero it is 0, not the NaN `inf - inf` would give. Tensor and scalar
/// forms, on the upper and the lower bound; a finite input past an infinite bound's
/// neighbour is still blocked.
#[test]
fn regression_clamp_gradient_on_an_infinite_bound_is_not_nan() {
    let test = CompileTest::new();
    let exit = run(
        &test,
        "clamp_infinite_bound_grad.nr",
        r#"
@grad
func loss(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    val inf = 1.0f32 / 0.0f32
    val t = w.clamp(-inf, inf).sum() * 0.0f32
    val s = w[1].clamp(-inf, 1.0f32) * 2.0f32
    Tensor::scalar(t + s)
}

func main() -> i32 {
    val inf = 1.0f32 / 0.0f32
    mut w: Tensor<f32, [3]> = [inf, -inf, 5.0]
    val l = loss(&mut w)
    l.backward()
    val g = w.grad()
    mut code: i32 = 0
    if g[0] == 0.0f32 { code += 1 }
    if g[1] == 2.0f32 { code += 2 }
    if g[2] == 0.0f32 { code += 4 }
    return code
}
"#,
    );
    assert_eq!(exit, 7);
}

#[test]
fn clamp_takes_two_bounds_of_the_element_type() {
    let test = CompileTest::new();
    for (name, call, needle) in [
        ("clamp_arity.nr", "x.clamp(1.0)", "clamp"),
        ("clamp_type.nr", "x.clamp(true, 1.0)", "bool"),
        ("sin_arity.nr", "x.sin(1.0)", "sin"),
        ("clamp_integer.nr", "n.clamp(0, 1)", "clamp"),
    ] {
        let source = format!(
            "func main() -> i32 {{\n    val x: f32 = 0.5\n    val n: i32 = 3\n    val r = {call}\n    return 0\n}}\n"
        );
        let diagnostics = test.check(name, &source).expect_err(call);
        assert!(diagnostics.contains(needle), "{call}: {diagnostics}");
    }
}

/// Neuro's own host math, one input per function and width, printed in full. Every value is
/// the correctly rounded result (the `f32` ones as their `f64` widening prints) except two
/// `f64` ones a unit in the last place below it: `tanh(0.5)` (exact 0.46211715726000974)
/// and `2^0.5` (exact 1.4142135623730951). Pinning the bits pins the library: they are the
/// same on every host OS and CPU.
#[test]
fn host_math_computes_the_same_bits_everywhere() {
    let out = stdout_of(
        "math_bits.nr",
        r#"
func main() -> i32 {
    val one: f64 = 1.0
    val big: f64 = 1e22
    val half: f64 = 0.5
    val ten: f64 = 10.0
    val two: f64 = 2.0
    println("{one.exp()} {ten.log()} {half.tanh()} {big.sin()} {one.cos()} {half.erf()} {two.pow(0.5)}")
    val o: f32 = 1.0
    val h: f32 = 0.5
    val t: f32 = 10.0
    val w: f32 = 2.0
    println("{o.exp()} {t.log()} {h.tanh()} {t.sin()} {o.cos()} {h.erf()} {w.pow(0.5f32)}")
    return 0
}
"#,
    );
    assert_eq!(
        out,
        "2.718281828459045 2.302585092994046 0.4621171572600097 -0.8522008497671888 \
         0.5403023058681398 0.5204998778130465 1.414213562373095\n\
         2.718281745910645 2.302585124969482 0.4621171653270721 -0.5440211296081543 \
         0.5403022766113281 0.5204998850822449 1.414213538169861\n"
    );
}

/// Each function written five ways must agree bit for bit: the tensor method, the scalar
/// method on a bound element, `.map` with a closure, a generic function over `Float`, and the
/// scalar method as an `if` arm. A tensor body is lowered through MLIR and vectorized, a scalar
/// call is the LLVM backend's, so a disagreement is the two paths computing different bits.
#[test]
fn host_math_agrees_across_equivalent_forms() {
    let functions = [
        ("exp", "exp()"),
        ("log", "log()"),
        ("tanh", "tanh()"),
        ("sin", "sin()"),
        ("cos", "cos()"),
        ("erf", "erf()"),
        ("pow", "pow(1.7T)"),
    ];
    for (ty, suffix) in [("f64", ""), ("f32", "f32")] {
        let mut generics = String::new();
        let mut checks = String::new();
        for (name, call) in functions {
            let call = call.replace('T', suffix);
            // `log` and `pow` read the positive inputs, the rest the signed ones.
            let input = if matches!(name, "log" | "pow") {
                "p"
            } else {
                "t"
            };
            // A generic cannot name a `T` literal, so `pow` takes its exponent as an argument.
            let (generic, via) = match name {
                "pow" => (
                    "func via_pow<T: Float>(x: T, e: T) -> T { x.pow(e) }\n".to_string(),
                    format!("via_pow(v, 1.7{suffix})"),
                ),
                _ => (
                    format!("func via_{name}<T: Float>(x: T) -> T {{ x.{call} }}\n"),
                    format!("via_{name}(v)"),
                ),
            };
            generics.push_str(&generic);
            checks.push_str(&format!(
                "    val {name}_t = {input}.{call}\n    \
                 val {name}_m = {input}.map(|x| x.{call})\n    \
                 for i in 0..8 {{\n        \
                 val v = {input}[i]\n        \
                 val arm = if i >= 0 {{ v.{call} }} else {{ 0.0{suffix} }}\n        \
                 if v.{call} != {name}_t[i] || {name}_m[i] != {name}_t[i] || {via} != {name}_t[i] || arm != {name}_t[i] {{ bad += 1 }}\n    \
                 }}\n"
            ));
        }
        let source = format!(
            "{generics}\nfunc main() -> i32 {{\n    \
             val t: Tensor<{ty}, [8]> = [-3.7{suffix}, -0.4{suffix}, 0.0001{suffix}, 0.6{suffix}, 1.3{suffix}, 2.9{suffix}, 7.5{suffix}, 31.0{suffix}]\n    \
             val p = t.abs() + 0.25{suffix}\n    \
             mut bad = 0\n{checks}    return bad\n}}\n"
        );
        for level in ["0", "2"] {
            let exe = compile_tagged(&source, &format!("math_forms_{ty}_O{level}"), level);
            let status = std::process::Command::new(&exe)
                .status()
                .expect("run the program");
            assert_eq!(status.code(), Some(0), "{ty} at -O{level}:\n{source}");
        }
    }
}

/// No compiled program reaches the platform's C math library for these functions, scalar or
/// tensor, `f32` or `f64`: a call there would bring the platform's bits back.
#[test]
fn host_math_calls_no_c_library_function() {
    let source = r#"
func main() -> i32 {
    val t: Tensor<f32, [64]> = Tensor::ones()
    val d: Tensor<f64, [64]> = Tensor::ones()
    val x: f32 = 0.5
    val y: f64 = 0.5
    val a = t.exp() + t.log() + t.tanh() + t.sin() + t.cos() + t.erf() + t.pow(2.5f32)
    val b = d.exp() + d.log() + d.tanh() + d.sin() + d.cos() + d.erf() + d.pow(2.5)
    val s = x.exp() + x.log() + x.tanh() + x.sin() + x.cos() + x.erf() + x.pow(2.5f32)
    val r = y.exp() + y.log() + y.tanh() + y.sin() + y.cos() + y.erf() + y.pow(2.5)
    return (a.sum() + s) as i32 + (b.sum() + r) as i32
}
"#;
    let test = CompileTest::new();
    let path = test.write_source("math_calls.nr", source);
    for level in ["0", "2"] {
        let ir = path.with_extension(format!("O{level}.ll"));
        let output = std::process::Command::new(crate::compile_harness::neuroc_path())
            .args(["compile", "--emit", "llvm-ir", "-O", level, "-o"])
            .arg(&ir)
            .arg(&path)
            .output()
            .expect("run neuroc");
        assert!(output.status.success(), "{output:?}");
        let text = std::fs::read_to_string(&ir).expect("read the IR");
        for function in ["exp", "log", "tanh", "sin", "cos", "erf", "pow"] {
            for name in [
                format!("@{function}("),
                format!("@{function}f("),
                format!("@llvm.{function}."),
            ] {
                assert!(!text.contains(&name), "-O{level} reaches `{name}`:\n{text}");
            }
        }
    }
}
