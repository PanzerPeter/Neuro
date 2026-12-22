//! `.map` and `.zip` in a `@grad` body differentiated by a traversal of their own: no
//! element cap, the same derivative however the traversal is written, and twice under
//! `order: 2`. A `.reduce` is still unrolled and capped.
//!
//! Every expected value is worked out by hand in the test.
use crate::compile_harness::{CompileTest, stdout_of};

/// A `[64, 64]` traversal, four times the old unrolling cap. With `w = 0.5`, `v = 2` and
/// `s = 0.001 * sum(w) = 2.048`, `l = s * sum(w^2) + sum(w v)`, so `dl/dw = 2 w s +
/// 0.001 sum(w^2) + v = 5.072` and `dl/dv = w`.
#[test]
fn a_traversal_past_the_unrolling_cap_differentiates() {
    let source = r#"
@grad
func loss(w: &mut Tensor<f32, [64, 64]>, v: &mut Tensor<f32, [64, 64]>) -> Tensor<f32, []> {
    val s = w.sum() * 0.001f32
    val a = w.map(|x: f32| -> f32 { x * x * s })
    val b = w.zip(v, |x: f32, y: f32| -> f32 { x * y })
    return Tensor::scalar(a.sum() + b.sum())
}

func main() -> i32 {
    mut w = Tensor::<f32, [64, 64]>::ones() * 0.5f32
    mut v = Tensor::<f32, [64, 64]>::ones() * 2.0f32
    val l = loss(&mut w, &mut v)
    l.backward()
    println("{l.sum()} {w.grad()[0, 0]} {w.grad()[63, 63]} {v.grad()[5, 7]}")
    0
}
"#;
    assert_eq!(
        stdout_of("traversal_large.nr", source),
        "6193.1533 5.0720005 5.0720005 0.5\n"
    );
}

/// `3 x^2` summed over a `[40, 40]` tensor at `x = 0.5`: the loss is 1200 and each gradient
/// element `6 x = 3`, whether the traversal's function is a closure literal, a bound
/// closure, a named function, or the traversal sits in a callee, an `if` arm, a call
/// argument or a pipeline stage.
#[test]
fn equivalent_forms_of_a_traversal_agree() {
    const FORMS: &str = r#"
func triple_square(x: f32) -> f32 { 3.0 * x * x }

func mapped(t: &Tensor<f32, [40, 40]>) -> Tensor<f32, [40, 40]> {
    t.map(triple_square)
}

func total(t: Tensor<f32, [40, 40]>) -> f32 { t.sum() }

@grad
func literal(w: &mut Tensor<f32, [40, 40]>) -> Tensor<f32, []> {
    Tensor::scalar(w.map(|x: f32| -> f32 { 3.0 * x * x }).sum())
}

@grad
func bound(w: &mut Tensor<f32, [40, 40]>) -> Tensor<f32, []> {
    val f = |x: f32| -> f32 { 3.0 * x * x }
    val t = w.map(f)
    return Tensor::scalar(t.sum())
}

@grad
func named(w: &mut Tensor<f32, [40, 40]>) -> Tensor<f32, []> {
    Tensor::scalar(w.map(triple_square).sum())
}

@grad
func callee(w: &mut Tensor<f32, [40, 40]>) -> Tensor<f32, []> {
    Tensor::scalar(mapped(w).sum())
}

@grad
func arm(w: &mut Tensor<f32, [40, 40]>) -> Tensor<f32, []> {
    val t = if w[0, 0] > 0.0 { w.zip(w, |x: f32, y: f32| -> f32 { 3.0 * x * y }) } else { w.map(|x: f32| -> f32 { x }) }
    Tensor::scalar(t.sum())
}

@grad
func argument(w: &mut Tensor<f32, [40, 40]>) -> Tensor<f32, []> {
    Tensor::scalar(total(w.map(triple_square)))
}

@grad
func piped(w: &mut Tensor<f32, [40, 40]>) -> Tensor<f32, []> {
    val t = w |> |u: &Tensor<f32, [40, 40]>| -> Tensor<f32, [40, 40]> { u.map(triple_square) }
    Tensor::scalar(t.sum())
}

"#;
    let mut source = FORMS.to_string();
    let mut main = String::from("func main() -> i32 {\n");
    for form in [
        "literal", "bound", "named", "callee", "arm", "argument", "piped",
    ] {
        source.push_str(&format!(
            "func run_{form}() -> f32 {{\n    mut w = Tensor::<f32, [40, 40]>::ones() * 0.5f32\n    val l = {form}(&mut w)\n    l.backward()\n    l.sum() + w.grad()[17, 23]\n}}\n"
        ));
        main.push_str(&format!("    println(\"{{run_{form}()}}\")\n"));
    }
    source.push_str(&main);
    source.push_str("    0\n}\n");
    assert_eq!(
        stdout_of("traversal_forms.nr", &source),
        "1203.0\n".repeat(7)
    );
}

/// Under `order: 2` the generated traversals are differentiated again. With `a = w0`,
/// `b = w1` and `s = b`: `l = b (a^2 + b^2) + (a^3 + b^3) + b (a^3 + b^3)`, so at
/// `(2, 0.5)` the Hessian is `[[2b + 6a + 6ab, 2a + 3a^2], [.., 12b + 12b^2]]`.
#[test]
fn a_traversal_differentiates_twice() {
    let source = r#"
func cube(x: f32) -> f32 { x * x * x }

@grad(order: 2)
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val s = w[1]
    val a = w.map(|x: f32| -> f32 { x * x * s })
    val c = w.map(cube)
    val z = w.zip(a, |x: f32, y: f32| -> f32 { x * y })
    return Tensor::scalar(a.sum() + c.sum() + z.sum())
}

func main() -> i32 {
    mut w: Tensor<f32, [2]> = [2.0, 0.5]
    val l = loss(&mut w)
    l.backward()
    val g = w.grad()
    val h: &Tensor<f32, [2, 2]> = w.hessian()
    println("{l.sum()} {g[0]} {g[1]} {h[0, 0]} {h[0, 1]} {h[1, 0]} {h[1, 1]}")
    0
}
"#;
    assert_eq!(
        stdout_of("traversal_twice.nr", source),
        "14.3125 20.0 14.0 19.0 16.0 16.0 9.0\n"
    );
}

/// A traversal's generated closures, their environments and every partial are released:
/// the derivative runs in a loop under the leak checker. `dl/dw = 2 w s + sum(w^2) = 2.5`.
#[test]
fn traversal_derivatives_in_a_loop_leak_nothing() {
    let test = CompileTest::new();
    let source = r#"
@grad
func loss(w: &mut Tensor<f32, [4, 4]>, v: &mut Tensor<f32, [4, 4]>) -> Tensor<f32, []> {
    val s = w[0, 0]
    val a = w.map(|x: f32| -> f32 { x * x * s })
    val b = w.zip(v, |x: f32, y: f32| -> f32 { x * y })
    return Tensor::scalar(a.sum() + b.sum() * 0.0)
}

func main() -> i32 {
    mut w = Tensor::<f32, [4, 4]>::ones() * 0.5f32
    mut v = Tensor::<f32, [4, 4]>::ones()
    mut i = 0
    while i < 50 {
        val l = loss(&mut w, &mut v)
        l.backward()
        i += 1
    }
    (w.grad()[1, 1] * 10.0) as i32
}
"#;
    // dl/dw11 = 2 * 0.5 * 0.5 = 0.5; dl/dw00 adds sum(w^2) = 4.
    assert_eq!(test.run_leak_checked("traversal_leaks.nr", source), 5);
}

/// What is still unrolled keeps the cap: a `.reduce`, and a `.map` whose function reads a
/// tensor the derivative depends on.
#[test]
fn an_unrolled_traversal_past_the_cap_is_reported_at_the_traversal() {
    let test = CompileTest::new();
    for (name, line) in [
        (
            "reduce",
            "w.reduce(0.0f32, |a: f32, x: f32| -> f32 { a + x })",
        ),
        ("capture", "w.map(|x: f32| -> f32 { x * w[0, 0] }).sum()"),
    ] {
        let source = format!(
            "
@grad
func loss(w: &mut Tensor<f32, [64, 64]>) -> Tensor<f32, []> {{
    Tensor::scalar({line})
}}
"
        );
        let diagnostics = test
            .check(&format!("traversal_cap_{name}.nr"), &source)
            .expect_err("an unrolled traversal past the cap is refused");
        assert!(
            diagnostics.contains("more than 1024 elements"),
            "{diagnostics}"
        );
        assert!(diagnostics.contains(":4:20"), "{diagnostics}");
    }
}

/// `sum(x k0) + sum(x k0)` at `x = [1, 2]`, `k = [2, 3]`: 12, `dl/dk = [6, 0]`. The closure
/// reaches the `wrt:` field through `self`, and through a borrow of the struct holding it.
#[test]
fn regression_a_traversal_closure_reading_a_wrt_field_lost_its_gradient() {
    let source = r#"
struct Layer { export k: Tensor<f32, [2]> }
struct Model { export layer: Layer }

impl Model {
    @grad(wrt: [self.layer.k])
    func loss(&mut self, x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
        val layer = &self.layer
        val a = x.map(|v| v * self.layer.k[0]).sum()
        val b = x.zip(x, |v, _w| v * layer.k[0]).sum()
        Tensor::scalar(a + b)
    }
}

func main() -> i32 {
    mut m = Model { layer: Layer { k: [2.0, 3.0] } }
    val x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = m.loss(&x)
    l.backward()
    val g = m.layer.k.grad()
    println("{l.item()} {g[0]} {g[1]}")
    0
}
"#;
    assert_eq!(
        stdout_of("traversal_wrt_capture.nr", source),
        "12.0 6.0 0.0\n"
    );
}

/// `sum(3 x) + sum(4 x)` at `x = [1, 2]`, the factors read through borrows of a nested
/// struct and an array element: `9 + 12 = 21`, gradient `[7, 7]`.
#[test]
fn regression_a_traversal_closure_over_a_borrowed_struct_place_compiles() {
    let source = r#"
struct Inner { k: f32 }
struct Outer { one: Inner, many: [Inner; 2] }

@grad
func f(x: &mut Tensor<f32, [2]>, o: &Outer) -> Tensor<f32, []> {
    val one = &o.one
    val second = &o.many[1]
    Tensor::scalar(x.map(|v| v * one.k).sum() + x.zip(x, |v, _w| v * second.k).sum())
}

func main() -> i32 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val o = Outer { one: Inner { k: 3.0 }, many: [Inner { k: 9.0 }, Inner { k: 4.0 }] }
    val l = f(&mut x, &o)
    l.backward()
    val g = x.grad()
    println("{l.item()} {g[0]} {g[1]}")
    0
}
"#;
    assert_eq!(stdout_of("traversal_place.nr", source), "21.0 7.0 7.0\n");
}
