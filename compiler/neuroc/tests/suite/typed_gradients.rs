//! `grad(call)`: the value and the gradient of a call to a `@grad` function, as values.
//!
//! The expected numbers are worked out by hand beside each program; `grad_differential`
//! checks the derivatives themselves against finite differences.
use crate::combinations_5d::{Row, check};
use crate::compile_harness::{CompileTest, stdout_of};

/// Runs `source`, compares what it printed, and runs it again under AddressSanitizer.
fn prints(name: &str, source: &str, expected: &str) {
    assert_eq!(stdout_of(name, source), expected);
    assert_eq!(
        CompileTest::new().run_leak_checked(&format!("asan_{name}"), source),
        0
    );
}

/// Each `(program, message)` is refused with a diagnostic containing the message.
fn refuses(cases: &[(&str, &str)]) {
    for (source, message) in cases {
        let test = CompileTest::new();
        let path = test.write_source("refused.nr", source);
        let error = test
            .compile(&path)
            .expect_err("the program compiled, but it must be refused");
        assert!(error.contains(message), "{source}\n{error}");
    }
}

/// A free function, a method, a path call and a generic function; one differentiated
/// parameter gives its tangent bare, several a struct, `order: 2` a third element.
#[test]
fn every_kind_of_callee_returns_its_value_and_gradient() {
    let source = r#"
struct Lin { export w: Tensor<f64, [2]>, export hs: [Tensor<f64, [2]>; 2], bias: f64 }

impl Lin {
    @grad(wrt: [self.w, self.hs[1], k])
    func loss(&self, x: &Tensor<f64, [2]>, k: f64) -> f64 {
        (&self.w * x).sum() * k + (&self.hs[1] * &self.w).sum() + self.bias
    }
    @grad
    func one(&self, x: &Tensor<f64, [2]>) -> Tensor<f64, []> {
        Tensor::scalar((&self.w * x * x).sum())
    }
}

@grad(wrt: [w, b])
func loss(x: &Tensor<f64, [2]>, w: &Tensor<f64, [2]>, b: f64) -> f64 {
    val e = (x * w).sum() + b
    e * e
}

@grad
func sq(x: f64) -> f64 { x * x * x }

@grad
func idy(x: &f64) -> f64 { *x }

@grad
func gen<N>(w: &Tensor<f64, [N]>, v: &Tensor<f64, [N]>) -> f64 { (w * v).sum() }

@grad(order: 2)
func en<N>(x: &Tensor<f64, [N]>) -> f64 {
    val s = x.sum()
    s * s * s
}

@grad(order: 2)
func two(x: &Tensor<f64, [2]>, y: f64) -> f64 { (x * x).sum() * y * y }

func take(g: &loss::Grad) -> f64 { g.b }
func take2(g: Lin::loss::Grad) -> f64 { g.k + g.hs_1[0] }

func main() -> i32 {
    val x: Tensor<f64, [2]> = [1.0, 2.0]
    mut w: Tensor<f64, [2]> = [3.0, 4.0]
    val (l, g) = grad(loss(&x, &w, 0.5))
    println("{l} {g.w[0]} {g.w[1]} {g.b} {take(&g)}")
    w -= 0.1 * g.w
    println("{w[0]}")
    val (c, d) = grad(sq(2.0))
    println("{c} {d}")
    val q = 7.0f64
    val (c2, d2) = grad(idy(&q))
    println("{c2} {d2}")
    val (a, ga) = grad(gen(&x, &w))
    println("{a} {ga.w[0]} {ga.v[1]}")
    val (e, ge, h) = grad(en(&x))
    println("{e} {ge[0]} {h[0, 1]}")
    val (e2, g2, h2) = grad(two(&x, 3.0))
    println("{e2} {g2.x[1]} {g2.y} {h2.x[1, 1]} {h2.x[0, 1]} {h2.y}")
    val m = Lin { w: [1.0, 2.0], hs: [[0.0, 0.0], [5.0, 6.0]], bias: 1.0 }
    val (ml, mg) = grad(m.loss(&x, 2.0))
    println("{ml} {mg.w[0]} {mg.k} {mg.hs_1[1]}")
    println("{take2(mg)}")
    val (pl, pg) = grad(Lin::one(&m, &x))
    println("{pl.item()} {pg[1]}")
    println("{grad(sq(1.5)).1}")
    0
}
"#;
    let expected = "\
132.25 23.0 46.0 23.0 23.0
0.6999999999999997
8.0 12.0
7.0 1.0
-0.5000000000000013 0.6999999999999997 2.0
27.0 27.0 18.0
45.0 36.0 30.0 18.0 0.0 10.0
28.0 7.0 5.0 2.0
6.0
9.0 8.0
6.75
";
    prints("callees.nr", source, expected);
}

/// `d/dw sum(w^3 k)` = `3 w^2 k`, with the call written in every position an expression has.
#[test]
fn equivalent_forms_of_one_grad_call_agree() {
    let source = r#"
@grad(wrt: [w])
func loss<N>(w: &Tensor<f64, [N]>, k: f64) -> f64 { (w * w * w).sum() * k }

func tail(w: &Tensor<f64, [2]>) -> (f64, Tensor<f64, [2]>) { grad(loss(w, 2.0)) }

func bound(w: &Tensor<f64, [2]>) -> (f64, Tensor<f64, [2]>) {
    val pair = grad(loss(w, 2.0))
    return pair
}

func arm(w: &Tensor<f64, [2]>, n: i32) -> (f64, Tensor<f64, [2]>) {
    if n > 0 {
        match n {
            1 => grad(loss(w, 2.0)),
            _ => grad(loss(w, 0.0))
        }
    } else { grad(loss(w, 1.0)) }
}

func generic<N>(w: &Tensor<f64, [N]>) -> (f64, Tensor<f64, [N]>) { grad(loss(w, 2.0)) }

func reordered(w: &Tensor<f64, [2]>) -> (f64, Tensor<f64, [2]>) {
    grad(loss(k: two(), w: w))
}

func two() -> f64 { 2.0 }

func show(pair: (f64, Tensor<f64, [2]>)) { println("{pair.0} {pair.1[0]} {pair.1[1]}") }

func main() -> i32 {
    val w: Tensor<f64, [2]> = [1.0, 2.0]
    show(tail(&w))
    show(bound(&w))
    show(arm(&w, 1))
    show(generic(&w))
    show(reordered(&w))
    val closure = || grad(loss(&w, 2.0))
    show(closure())
    show(grad(loss(&w, 2.0)))
    show(grad((loss(&w, 2.0))))
    0
}
"#;
    prints("forms.nr", source, &"18.0 6.0 24.0\n".repeat(8));
}

/// A closure bound to a local reads the values it captured where it was written: the outer
/// `k` = 3 behind a shadow, a borrowed tensor, a moved one, one per iteration. A `@grad`
/// method takes a function value as a free function does.
#[test]
fn a_local_closure_passed_to_grad_keeps_what_it_captured() {
    let source = r#"
@grad(wrt: [x])
func apply(x: &Tensor<f64, [2]>, f: (f64) -> f64) -> f64 { f(x[0]) + f(x[1]) * 2.0 }
struct M { export w: Tensor<f64, [2]> }
impl M {
    @grad(wrt: [self.w])
    func run(&self, x: &Tensor<f64, [2]>, f: (f64) -> f64) -> f64 { f((&self.w * x).sum()) }
}
func cube(v: f64) -> f64 { v * v * v }
func main() -> i32 {
    val x: Tensor<f64, [2]> = [1.0, 2.0]
    val k = 3.0
    val g = |v: f64| -> f64 { v * v * k }
    val (l, d) = grad(apply(&x, g))
    println("{l} {d[0]} {d[1]}")
    {
        val k = 100.0
        val (l2, d2) = grad(apply(&x, g))
        println("{l2} {d2[0]} {d2[1]} {k}")
    }
    for i in 0..2 {
        val h = |v: f64| -> f64 { v * k * ((i + 1) as f64) }
        val (l2, d2) = grad(apply(&x, h))
        println("{l2} {d2[0]} {d2[1]}")
    }
    val t: Tensor<f64, [2]> = [2.0, 5.0]
    val u = |v: f64| -> f64 { v * t[1] }
    val (l3, d3) = grad(apply(&x, u))
    println("{l3} {d3[0]} {d3[1]} {u(1.0)}")
    val m = M { w: [1.0, 1.0] }
    val (l4, d4) = grad(m.run(&x, g))
    println("{l4} {d4[0]} {d4[1]}")
    val (l5, d5) = grad(m.run(&x, cube))
    println("{l5} {d5[0]} {d5[1]}")
    val (l6, d6) = grad(m.run(&x, |v: f64| v * k))
    println("{l6} {d6[0]} {d6[1]}")
    val owned: Tensor<f64, [2]> = [2.0, 5.0]
    val moved = move |v: f64| -> f64 { v * owned[1] }
    for i in 0..2 { println("{grad(apply(&x, moved)).1[1]}") }
    val al = g
    println("{grad(apply(&x, al)).0}")
    0
}
"#;
    let expected = "\
27.0 6.0 24.0
27.0 6.0 24.0 100.0
15.0 3.0 6.0
30.0 6.0 12.0
25.0 5.0 10.0 5.0
27.0 18.0 36.0
27.0 27.0 54.0
9.0 3.0 6.0
10.0
10.0
27.0
";
    prints("captures.nr", source, expected);
}

/// A constant loss, an identity, owned parameters, order 2 over a number and a tensor, named
/// arguments, receivers that are not bindings, a generic caller and generic gradient types.
#[test]
fn values_receivers_and_generic_types() {
    let source = r#"
@grad
func f(x: f64) -> f64 { 4.0 }
@grad
func id(x: f64) -> f64 { x }
@grad(order: 2)
func id2(x: f64) -> f64 { x }
@grad
func own(w: Tensor<f64, [2]>) -> f64 { w.sum() * w.sum() }
@grad(order: 2)
func own2(w: Tensor<f64, [2]>, k: f64) -> f64 { (&w * &w * &w).sum() * k }
@grad(order: 2)
func sc(x: f64) -> f64 { x * x * x }
@grad(wrt: [b])
func nm(a: f64, b: &Tensor<f64, [2]>, c: f64) -> f64 { a * b.sum() - c }
struct M { export w: Tensor<f64, [2]> }
impl M {
    @grad(wrt: [self.w])
    func run(&self, x: &Tensor<f64, [2]>) -> f64 { (&self.w * x).sum() }
    @grad(wrt: [x])
    func rx(&self, x: &Tensor<f64, [2]>) -> f64 { (&self.w * x).sum() }
}
func mk() -> M { M { w: [3.0, 4.0] } }
struct H { m: M, v: Vec<M> }
func gc<N>(x: &Tensor<f64, [N]>) -> f64 { val (l, g) = grad(gen(x, 2.0))
 l + g.w[0] * 10.0 + g.k * 1000.0 }
@grad
func gen<N>(w: &Tensor<f64, [N]>, k: f64) -> f64 { w.sum() * k }
func tk<N>(g: &gen::Grad<N>) -> f64 { g.w[0] + g.k }
func tw(g: gen::Grad<2>) -> f64 { g.w[0] + g.k }
func main() -> i32 {
    val (a, b) = grad(f(1.0))
    println("{a} {b}")
    val (a, b) = grad(id(1.5))
    println("{a} {b}")
    val (a, b, c) = grad(id2(1.5))
    println("{a} {b} {c}")
    val (a, b) = grad(own([1.0, 2.0]))
    println("{a} {b[0]} {b[1]}")
    val w: Tensor<f64, [2]> = [1.0, 2.0]
    val (a, b, c) = grad(own2(w.clone(), 2.0))
    println("{a} {b.w[1]} {b.k} {c.w[1, 1]} {c.w[0, 1]} {c.k}")
    val (a, b, c) = grad(own2(w, 2.0))
    println("{a}")
    val (a, b, c) = grad(sc(2.0))
    println("{a} {b} {c}")
    val x: Tensor<f64, [2]> = [1.0, 2.0]
    val (a, b) = grad(nm(c: 1.0, b: &x, a: 2.0))
    println("{a} {b[0]}")
    val (a, b) = grad(mk().run(&x))
    println("{a} {b[1]}")
    mut vv: Vec<M> = Vec::new()
    vv.push(mk())
    val h = H { m: mk(), v: vv }
    val (a, b) = grad(h.m.rx(&x))
    println("{a} {b[1]}")
    val (a, b) = grad(h.v[0].rx(&x))
    println("{a} {b[1]}")
    println("{gc(&x)}")
    val (a, b) = grad(gen(&x, 2.0))
    println("{tk(&b)} {tw(b)}")
    val c = || -> f64 { val (l, g) = grad(sc2(3.0))
 l + g }
    println("{c()}")
    0
}
@grad
func sc2(x: f64) -> f64 { x * x * x }
"#;
    let expected = "\
4.0 0.0
1.5 1.0
1.5 1.0 0.0
9.0 6.0 6.0
18.0 24.0 9.0 24.0 0.0 0.0
18.0
8.0 12.0 12.0
5.0 2.0
11.0 2.0
11.0 4.0
11.0 4.0
3026.0
5.0 5.0
54.0
";
    prints("values.nr", source, expected);
}

/// Arguments run once, in source order; `?` in one leaves before the derivative runs; the
/// gradient is an ordinary value to accumulate.
#[test]
fn arguments_run_once_in_source_order() {
    let source = r#"
func note(k: i32) -> f64 { println("arg {k}")
 k as f64 }
@grad(wrt: [b])
func f(a: f64, b: f64) -> f64 { a * b * b }
func opt(b: bool) -> Option<f64> { if b { Option::Some(3.0) } else { Option::None } }
func try_it(b: bool) -> Option<f64> {
    val (l, g) = grad(f(a: 2.0, b: opt(b)?))
    Option::Some(l + g)
}
func main() -> i32 {
    val (l, g) = grad(f(b: note(3), a: note(2)))
    println("{l} {g}")
    match try_it(true) { Option::Some(v) => println("{v}"), Option::None => println("none") }
    match try_it(false) { Option::Some(v) => println("{v}"), Option::None => println("none") }
    val t = if l > 1.0 { grad(f(1.0, 2.0)) } else { grad(f(1.0, 1.0)) }
    println("{t.0} {t.1}")
    val v = match true { true => grad((f(1.0, 5.0))).1, false => 0.0 }
    println("{v}")
    mut acc = 0.0
    for i in 0..3 { acc += grad(f(1.0, i as f64)).1 }
    println("{acc}")
    0
}
"#;
    let expected = "\
arg 3
arg 2
18.0 12.0
30.0
none
4.0 4.0
10.0
6.0
";
    prints("order.nr", source, expected);
}

/// A gradient computed in a `pool` is freed with its binding, and an update reads it there.
#[test]
fn a_training_step_in_a_pool_releases_its_gradient() {
    let source = r#"
@grad
func loss(w: &Tensor<f64, [3]>, scale: f64) -> f64 { (w * w).sum() * scale }

func main() -> i32 {
    mut w: Tensor<f64, [3]> = [1.0, 2.0, 4.0]
    mut scaled = 0.0
    for step in 0..3 {
        pool {
            val (_, g) = grad(loss(&w, 1.0))
            w -= 0.25 * &g.w
            scaled = g.scale
        }
    }
    println("{w[0]} {w[2]} {scaled}")
    grad(loss(&w, 1.0))
    0
}
"#;
    // Each step halves w; the last gradient in `scale` is |w|^2 at [0.25, 0.5, 1].
    prints("pool.nr", source, "0.125 0.5 1.3125\n");
}

/// The gradient types of another module's function and method, by path and by alias.
#[test]
fn gradient_types_are_named_across_modules() {
    check(&Row {
        name: "gradient_types_are_named_across_modules",
        files: &[
            (
                "gradient_types_are_named_across_modules.nr",
                r##"import gradmod
import gradmod::{Model, loss as cost}
func a(g: &gradmod::loss::Grad<2>) -> f64 { g.k }
func b(g: &gradmod::Model::loss::Grad) -> f64 { g.k }
func c(g: &Model::loss::Grad) -> f64 { g.w[1] }
func d<N>(g: &cost::Grad<N>) -> f64 { g.w[1] }
func main() -> i32 {
    val x: Tensor<f64, [2]> = [1.0, 2.0]
    // k = sum = 3, w = 2.
    val (_, g) = grad(gradmod::loss(&x, 2.0))
    val free = a(&g) + d(&g)
    // k = 1 + 4 = 5, w[1] = 2 * 2 = 4.
    val m = Model::new()
    val (_, h) = grad(m.loss(&x, 2.0))
    val (_, p) = grad(gradmod::Model::loss(&m, &x, 2.0))
    (free + b(&h) * 10.0 + c(&p)) as i32
}
"##,
            ),
            (
                "gradmod.nr",
                r##"export struct Model { export w: Tensor<f64, [2]> }
impl Model {
    func new() -> Model { Model { w: [1.0, 2.0] } }
    @grad(wrt: [self.w, k])
    func loss(&self, x: &Tensor<f64, [2]>, k: f64) -> f64 { (&self.w * x).sum() * k }
}
@grad
export func loss<N>(w: &Tensor<f64, [N]>, k: f64) -> f64 { w.sum() * k }
"##,
            ),
        ],
        exit: 59,
        device: false,
    });
}

/// A program's own `grad` is an ordinary function.
#[test]
fn a_function_named_grad_takes_precedence() {
    let source = r#"
func grad(x: i32) -> i32 { x + 1 }
func main() -> i32 { println("{grad(2)}")
    0 }
"#;
    assert_eq!(stdout_of("own_grad.nr", source), "3\n");
}

#[test]
fn grad_refuses_what_is_not_a_call_of_a_grad_function() {
    let main = |body: &str| {
        format!(
            "@grad\nfunc f(x: f64) -> f64 {{ x }}\nfunc plain(x: f64) -> f64 {{ x }}\n\
             func main() -> i32 {{\n{body}\n    0\n}}\n"
        )
    };
    let not_a_call = "written in place";
    let no_derivative = "this callee has no `@grad`";
    let programs = [
        (main("    val g = grad(f)"), not_a_call),
        (main("    val v = f(1.0)\n    val g = grad(v)"), not_a_call),
        (main("    val g = grad({ val v = 1.0\n f(v) })"), not_a_call),
        (main("    val g = grad()"), "takes one call"),
        (main("    val g = grad(plain(1.0))"), no_derivative),
        (
            main("    val h = f\n    val g = grad(h(1.0))"),
            no_derivative,
        ),
    ];
    let cases: Vec<(&str, &str)> = programs.iter().map(|(s, m)| (s.as_str(), *m)).collect();
    refuses(&cases);
}

#[test]
fn a_grad_inside_a_differentiated_function_names_order_two() {
    refuses(&[(
        "@grad\nfunc sq(x: f64) -> f64 { x * x }\n@grad\nfunc outer(x: f64) -> f64 { grad(sq(x)).1 }\n\
         func main() -> i32 { grad(outer(1.0)).0 as i32 }\n",
        "`@grad(order: 2)`",
    )]);
}

#[test]
fn signatures_grad_cannot_differentiate_are_refused() {
    let main = "\nfunc main() -> i32 { 0 }\n";
    let programs = [
        (
            "@grad\nfunc f(x: &mut Tensor<f64, [2]>) -> f64 { x.sum() }",
            "borrows them shared",
        ),
        (
            "struct M { export w: Tensor<f64, [2]> }\nimpl M {\n@grad(wrt: [self.w])\n\
             func f(&mut self) -> f64 { self.w.sum() }\n}",
            "borrows its receiver shared",
        ),
        (
            "struct L { export w: Tensor<f64, [2]> }\nstruct M { export ls: [L; 2] }\nimpl M {\n\
             @grad(wrt: [self.ls[0].w, self.ls[1].w])\n\
             func f(&self) -> f64 { self.ls[0].w.sum() * self.ls[1].w.sum() }\n}",
            "would be named 'w'",
        ),
        (
            "@grad\nfunc f(x: f16) -> f16 { x }",
            "only an `f32` or `f64` scalar or tensor",
        ),
        ("@grad\nfunc f(x: f64) -> i32 { 1 }", "returns 'i32'"),
        (
            "@grad\nfunc f(n: i32) -> f64 { 1.0 }",
            "no float scalar or float tensor parameter",
        ),
    ];
    for (source, message) in programs {
        refuses(&[(&format!("{source}{main}"), message)]);
    }
}

#[test]
fn each_removed_slot_method_names_its_replacement() {
    let call = |method: &str| {
        format!(
            "func main() -> i32 {{\n    val w: Tensor<f32, [2]> = [1.0, 2.0]\n    w.{method}()\n    0\n}}\n"
        )
    };
    for (method, message) in [
        ("backward", "write `val (loss, g) = grad(f(&x))`"),
        ("grad", "write `val (loss, g) = grad(f(&x))`"),
        ("zero_grad", "nothing to clear"),
        ("hessian", "`@grad(order: 2)`"),
    ] {
        refuses(&[(&call(method), message)]);
    }
}

/// A closure that owns something other than a tensor cannot be read twice, so it is written
/// at the call.
#[test]
fn a_local_closure_owning_a_string_must_be_written_at_the_call() {
    let program = |call: &str| {
        format!(
            "@grad(wrt: [x])\nfunc f(x: f64, g: (f64) -> f64) -> f64 {{ g(x) }}\n\
             func main() -> i32 {{\n    val s = \"ab\" + \"c\"\n{call}    0\n}}\n"
        )
    };
    refuses(&[(
        &program("    val g = move |v: f64| v * (s.len() as f64)\n    val p = grad(f(1.0, g))\n"),
        "write the closure at the call",
    )]);
    let direct = program("    println(\"{grad(f(1.0, move |v: f64| v * (s.len() as f64))).1}\")\n");
    prints("direct.nr", &direct, "3.0\n");
}

/// A closure calling a captured closure, in the body of a function with several gradients:
/// `2 w0 sum(w)` at `w = [1, 2, 3, 4]`, `y = 2`.
#[test]
fn regression_a_captured_closure_beside_a_gradient_struct_was_refused() {
    let source = r#"
@grad
func two(w: &Tensor<f32, [4]>, y: f32) -> f32 {
    val f = |t: f32| -> f32 { t * w[0] }
    w.map(|x| f(x)).sum() * y
}
func main() -> i32 {
    val w: Tensor<f32, [4]> = [1.0, 2.0, 3.0, 4.0]
    val (l, g) = grad(two(&w, 2.0))
    println("{l} {g.w[0]} {g.w[1]} {g.y}")
    0
}
"#;
    assert_eq!(
        stdout_of(
            "regression_a_captured_closure_beside_a_gradient_struct_was_refused.nr",
            source
        ),
        "20.0 22.0 2.0 10.0\n"
    );
}
