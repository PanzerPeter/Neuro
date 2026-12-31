//! `.detach()` and `@no_grad` end to end: a detached value and a `@no_grad` call's result
//! are constants to the derivative, at both orders, and a detach outside any derivative is
//! a move that forgets the gradient.
//!
//! The gradients here are analytic, so each program pins its result in its exit code;
//! `grad_differential` checks the first-order fences against finite differences of the
//! function with the fenced values frozen.
use crate::compile_harness::{CompileTest, stdout_of};

fn run(test: &CompileTest, name: &str, source: &str) -> i32 {
    test.compile_and_run(name, source)
        .expect("compile/run failed")
}

fn refused(test: &CompileTest, name: &str, source: &str) -> String {
    let path = test.write_source(name, source);
    test.compile(&path)
        .expect_err("the program compiled, but it must be refused")
}

#[test]
fn a_detached_value_and_a_no_grad_result_are_constants() {
    let test = CompileTest::new();
    let exit = run(
        &test,
        "fenced.nr",
        r#"
@no_grad
func halved(x: &Tensor<f32, [3]>) -> Tensor<f32, [3]> {
    x * 0.5
}

@no_grad
func weight(x: Tensor<f32, [3]>) -> f32 {
    x.max()
}

@grad
func loss(w: &Tensor<f32, [3]>) -> Tensor<f32, []> {
    val doubled = w * 2.0
    val z = doubled.detach()
    val h = halved(w)
    val owned = w * 1.0
    val k = weight(owned)
    val total = &z * w + &h * w
    Tensor::scalar(total.sum() * k)
}

func main() -> i32 {
    mut w: Tensor<f32, [3]> = [1.0, 2.0, 3.0]
    val (_, g) = grad(loss(&w))
    // (z + h) k with z = 2w, h = w / 2 and k = max(w) = 3: 7.5 w. Through the fences it
    // would be 4.5 w k + |w|^2 at the maximum, nothing like it.
    return (g[0] * 2.0 + g[2] * 2.0) as i32
}
"#,
    );
    assert_eq!(exit, 15 + 45);
}

#[test]
fn the_fences_hold_for_the_second_derivative() {
    let test = CompileTest::new();
    let exit = run(
        &test,
        "fenced_hessian.nr",
        r#"
@no_grad
func peak(x: &Tensor<f32, [2]>) -> f32 {
    x.max()
}

// z w^2 with z = w^2 frozen: the gradient is 2 z w and the Hessian 2 z, both on the
// diagonal. A fence that only held at first order would give 6 w^2.
@grad(order: 2)
func detached(w: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val squared = w * w
    val z = squared.detach()
    val cubic = &z * w * w
    Tensor::scalar(cubic.sum())
}

// m |w|^2 with m = max(w) a constant: gradient 2 m w, Hessian 2 m I.
@grad(order: 2)
func scaled(w: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val m = peak(w)
    val squares = w * w
    Tensor::scalar(squares.sum() * m)
}

func main() -> i32 {
    mut w: Tensor<f32, [2]> = [1.0, 2.0]
    val (_, g, h) = grad(detached(&w))
    assert(g[0] == 2.0f32 && g[1] == 16.0f32)
    assert(h[0, 0] == 2.0f32 && h[1, 1] == 8.0f32 && h[0, 1] == 0.0f32)

    mut v: Tensor<f32, [2]> = [1.0, 3.0]
    val (_, gv, k) = grad(scaled(&v))
    assert(gv[1] == 18.0f32)
    return (k[0, 0] + k[1, 1] + k[0, 1]) as i32
}
"#,
    );
    assert_eq!(exit, 12);
}

#[test]
fn a_detached_tensor_is_moved() {
    let test = CompileTest::new();
    let moved = refused(
        &test,
        "detach_moved.nr",
        r#"
func main() -> i32 {
    val t: Tensor<f32, [2]> = [1.0, 2.0]
    val d = t.detach()
    return (t[0] + d[0]) as i32
}
"#,
    );
    assert!(moved.contains("moved"), "{moved}");
}

/// A borrow is read into a fresh tensor, which no gradient flows back through: the
/// derivative of `w * w.detach()` is `w.detach()`, not `2w`.
#[test]
fn a_borrowed_tensor_is_detached_by_a_copy() {
    let test = CompileTest::new();
    let exit = run(
        &test,
        "detach_borrowed.nr",
        r#"
@grad
func fenced(w: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val y = w * w.detach()
    Tensor::scalar(y.sum())
}

func fence(t: &Tensor<f32, [2]>) -> Tensor<f32, [2]> {
    t.detach()
}

func main() -> i32 {
    mut v: Tensor<f32, [2]> = [3.0, 5.0]
    val (_, g) = grad(fenced(&v))
    val d = (&v).detach()
    return (g[0] * 10.0 + g[1] + fence(&v)[0] + d[1] + v[0]) as i32
}
"#,
    );
    assert_eq!(exit, 46);
}

#[test]
fn no_grad_is_bare_on_a_free_function_that_is_not_grad() {
    let test = CompileTest::new();
    for (name, source, expected) in [
        (
            "no_grad_with_grad.nr",
            "@grad\n@no_grad\nfunc f(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {\n    Tensor::scalar(w.sum())\n}\nfunc main() -> i32 { 0 }\n",
            "cannot share a function with `@grad`",
        ),
        (
            "no_grad_argument.nr",
            "@no_grad(fast)\nfunc f(x: f32) -> f32 { x }\nfunc main() -> i32 { 0 }\n",
            "takes no arguments",
        ),
        (
            "no_grad_method.nr",
            "struct S { x: f32 }\nimpl S {\n    @no_grad\n    func get(&self) -> f32 { self.x }\n}\nfunc main() -> i32 { 0 }\n",
            "on a method is not supported yet",
        ),
    ] {
        let error = refused(&test, name, source);
        assert!(error.contains(expected), "{name}: {error}");
    }
}

#[test]
fn a_no_grad_call_may_not_write_through_its_argument() {
    let test = CompileTest::new();
    let error = refused(
        &test,
        "no_grad_mut.nr",
        r#"
@no_grad
func bump(x: &mut Tensor<f32, [2]>) -> f32 {
    x.sum()
}

@grad
func loss(w: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut t = w.clone()
    val k = bump(&mut t)
    Tensor::scalar(w.sum() * k)
}

func main() -> i32 {
    mut w: Tensor<f32, [2]> = [1.0, 2.0]
    val (_, _) = grad(loss(&w))
    return 0
}
"#,
    );
    assert!(error.contains("borrows mutably"), "{error}");
}

/// BUG-088: a misspelled attribute compiled and did nothing, so `@no_grda` left a call
/// differentiated. The attribute set is fixed and an unknown name is an error.
#[test]
fn regression_bug_088_unknown_attribute_is_a_compile_error() {
    let test = CompileTest::new();
    let source = r#"
@no_grda
func scale() -> f32 { 2.0f32 }
func main() -> i32 { scale() as i32 }
"#;
    let err = test
        .check("unknown_attribute.nr", source)
        .expect_err("an unknown attribute must be refused");
    assert!(err.contains("`@no_grda` is not an attribute"), "got: {err}");
}

/// A `@no_grad` function is a constant under every traversal: `x.reduce` and `x.map` of one
/// at `x = [1, 2]` add 3 and 11 and no gradient, and `sum(x)` alone gives `[1, 1]`. Its body
/// is never differentiated, so `bucket` may hold a `match`. Under `order: 2`,
/// `sum(x^2) * 3 = 15` has gradient `6 x` and Hessian `6 I`.
#[test]
fn regression_a_no_grad_function_in_a_traversal_was_differentiated() {
    let source = r#"
@no_grad
func add(a: f32, b: f32) -> f32 { a + b }

@no_grad
func bucket(v: f32) -> f32 {
    match v as i32 { 1 => 5.0, 2 => 6.0, _ => 9.0 }
}

@no_grad
func pick(v: f32, w: f32) -> f32 {
    match v as i32 { 1 => 0.0, _ => w - w }
}

@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val folded = x.reduce(0.0, add)
    Tensor::scalar(folded + x.map(bucket).sum() + x.zip(x, pick).sum() + x.sum())
}

@grad(order: 2)
func g(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    Tensor::scalar((x * x).sum() * x.reduce(0.0, add))
}

func main() -> i32 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, d) = grad(f(&x))
    println("{l.item()} {d[0]} {d[1]}")
    mut y: Tensor<f32, [2]> = [1.0, 2.0]
    val (m, e, h) = grad(g(&y))
    println("{m.item()} {e[0]} {e[1]} {h[0, 0]} {h[0, 1]} {h[1, 1]}")
    0
}
"#;
    assert_eq!(
        stdout_of("no_grad_traversal.nr", source),
        "17.0 1.0 1.0\n15.0 6.0 12.0 6.0 0.0 6.0\n"
    );
}

/// What a loop's condition writes or declares reaches the body and the code after the loop.
/// The condition's last run counts too, although no body follows it. At `x = [1, 2]`:
/// `after` is `4 x * 3`, `overwritten` the same with the body resetting what the condition
/// wrote, `written` is `8 x`, `declared` is `4 x * 10` past a shadow, `tensor` is `3 * 4 x`,
/// and `nested` is `(1 + 4 + 27) x * 4`. `twice` is `3 * (4 x)^2`, so its gradient is `96 x`
/// and its Hessian `96 I`.
#[test]
fn regression_a_loop_condition_that_writes_lost_the_write() {
    let source = r#"
@grad
func after(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut i: i32 = 0
    mut y = x * 1.0
    loop {
        i = i + 1
        if !(i < 3) { break }
        y = y * 2.0
    }
    Tensor::scalar((y * (i as f32)).sum())
}

@grad
func overwritten(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut n: i32 = 0
    mut i: i32 = 0
    mut y = x * 1.0
    while { i = n + 1
        i < 3 } {
        y = y * 2.0
        n = n + 1
        i = 0
    }
    Tensor::scalar((y * (i as f32)).sum())
}

@grad
func written(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut i: i32 = 0
    mut y = x * 1.0
    loop {
        y = y * 2.0
        i = i + 1
        if !(i < 3) { break }
    }
    Tensor::scalar(y.sum())
}

@grad
func declared(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val a: f32 = 10.0
    mut i: i32 = 0
    mut y = x * 1.0
    loop {
        val a: f32 = 2.0
        if !(i < 2) { break }
        y = y * a
        i = i + 1
    }
    Tensor::scalar((y * a).sum())
}

@grad
func tensor(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut n: i32 = 0
    mut y = x * 1.0
    mut w = x * 1.0
    while { w = &y * 3.0
        n < 2 } {
        y = y * 2.0
        w = &y * 7.0
        n = n + 1
    }
    Tensor::scalar(w.sum())
}

func total(x: &Tensor<f32, [2]>) -> f32 {
    mut n: i32 = 0
    mut sum = x * 0.0
    while { n = n + 1
        n < 4 } {
        mut j: i32 = 0
        mut p = x * 1.0
        loop {
            val limit = n
            j = j + 1
            if !(j < limit) { break }
            p = p * (limit as f32)
        }
        sum = sum + p * (j as f32)
    }
    (sum * (n as f32)).sum()
}

@grad
func nested(x: &Tensor<f32, [2]>) -> Tensor<f32, []> { Tensor::scalar(total(x)) }

@grad(order: 2)
func twice(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut n: i32 = 0
    mut i: i32 = 0
    mut y = x * 1.0
    while { i = n + 1
        i < 3 } {
        y = y * 2.0
        n = n + 1
        i = 0
    }
    val z = &y * &y
    Tensor::scalar((z * (i as f32)).sum())
}

func main() -> i32 {
    mut a: Tensor<f32, [2]> = [1.0, 2.0]
    mut b: Tensor<f32, [2]> = [1.0, 2.0]
    mut c: Tensor<f32, [2]> = [1.0, 2.0]
    mut d: Tensor<f32, [2]> = [1.0, 2.0]
    mut e: Tensor<f32, [2]> = [1.0, 2.0]
    mut g: Tensor<f32, [2]> = [1.0, 2.0]
    mut h: Tensor<f32, [2]> = [1.0, 2.0]
    val (la, ga) = grad(after(&a))
    println("{la.item()} {ga[0]} {ga[1]}")
    val (lb, gb) = grad(overwritten(&b))
    println("{lb.item()} {gb[0]} {gb[1]}")
    val (lc, gc) = grad(written(&c))
    println("{lc.item()} {gc[0]} {gc[1]}")
    val (ld, gd) = grad(declared(&d))
    println("{ld.item()} {gd[0]} {gd[1]}")
    val (le, ge) = grad(tensor(&e))
    println("{le.item()} {ge[0]} {ge[1]}")
    val (lg, gg) = grad(nested(&g))
    println("{lg.item()} {gg[0]} {gg[1]}")
    val (lh, gh, hh) = grad(twice(&h))
    println("{lh.item()} {gh[1]} {hh[0, 0]} {hh[0, 1]}")
    0
}
"#;
    assert_eq!(
        stdout_of("loop_condition_writes.nr", source),
        "36.0 12.0 12.0\n36.0 12.0 12.0\n24.0 8.0 8.0\n120.0 40.0 40.0\n36.0 12.0 12.0\n\
         384.0 128.0 128.0\n240.0 192.0 96.0 0.0\n"
    );
}
