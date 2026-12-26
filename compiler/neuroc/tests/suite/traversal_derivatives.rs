//! `.map`, `.zip` and `.reduce` in a `@grad` body, whatever their function captures: no
//! element cap, run-time shapes, the same derivative however the traversal is written, and
//! twice under `order: 2`.
//!
//! Every expected value is worked out by hand in the test.
use crate::compile_harness::{CompileTest, compile_rejected, stdout_of};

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

/// Every kind of traversal over 262144 elements, each function reading a tensor the
/// derivative depends on. A tensor of the capture's size per element would be 2^36 writes, so
/// this also pins that a partial is added in place. At `w = 0.5`, `v = [3, 2]`, `n = 2^18`:
/// `sum(w w00)` is `n / 4` with `dw00 = n / 2 + 1 / 2` and `dw = 1 / 2` elsewhere; the zip is
/// `v1 sum(w^2) = n / 2` with `dw = 2 v1 w = 2` and `dv1 = n / 4`; the fold is
/// `v0 sum(w) = 3 n / 2` with `dw = 3` and `dv0 = n / 2`.
#[test]
fn a_function_reading_an_active_tensor_adds_its_partials_in_place() {
    let source = r#"
@grad
func mapped(w: &mut Tensor<f32, [512, 512]>) -> Tensor<f32, []> {
    Tensor::scalar(w.map(|x: f32| -> f32 { x * w[0, 0] }).sum())
}

@grad
func zipped(w: &mut Tensor<f32, [512, 512]>, v: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    Tensor::scalar(w.zip(w, |x: f32, y: f32| -> f32 { if x > 0.0 { x * y * v[1] } else { v[0] } }).sum())
}

@grad
func folded(w: &mut Tensor<f32, [512, 512]>, v: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    Tensor::scalar(w.reduce(0.0f32, |acc: f32, x: f32| -> f32 { acc + x * v[0] }))
}

func main() -> i32 {
    mut a = Tensor::<f32, [512, 512]>::ones() * 0.5f32
    val la = mapped(&mut a)
    la.backward()
    println("{la.item()} {a.grad()[0, 0]} {a.grad()[511, 511]}")
    mut b = Tensor::<f32, [512, 512]>::ones() * 0.5f32
    mut v: Tensor<f32, [2]> = [3.0, 2.0]
    val lb = zipped(&mut b, &mut v)
    lb.backward()
    println("{lb.item()} {b.grad()[0, 0]} {b.grad()[511, 511]} {v.grad()[0]} {v.grad()[1]}")
    mut c = Tensor::<f32, [512, 512]>::ones() * 0.5f32
    mut u: Tensor<f32, [2]> = [3.0, 2.0]
    val lc = folded(&mut c, &mut u)
    lc.backward()
    println("{lc.item()} {c.grad()[0, 0]} {c.grad()[511, 511]} {u.grad()[0]} {u.grad()[1]}")
    0
}
"#;
    assert_eq!(
        stdout_of("traversal_active_capture.nr", source),
        "65536.0 131072.5 0.5\n\
         131072.0 2.0 2.0 0.0 65536.0\n\
         393216.0 3.0 3.0 131072.0 0.0\n"
    );
}

/// A recursive function that adds into a sum it was lent, and one tensor lent to a call for
/// two of its inputs, which must not be the same sum twice. At `w = [1, 2, 3]`: `r(0) = w0`,
/// `r(n) = s w1 + r(n-1) w2` with `s` the sum of `w`, so `s r(2) = 342`; and
/// `sum(w0 w1 x) = 12`.
#[test]
fn a_sum_is_lent_through_a_recursion_and_once_per_call() {
    let source = r#"
func deeper(w: &Tensor<f32, [3]>, n: i32) -> f32 {
    if n == 0 { return w[0] }
    w.map(|x| x * w[1]).sum() + deeper(w, n - 1) * w[2]
}

func pick(a: &Tensor<f32, [3]>, b: &Tensor<f32, [3]>, x: f32) -> f32 { a[0] * b[1] * x }

@grad
func recursive(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    Tensor::scalar(w.map(|x| x * deeper(w, 2)).sum())
}

@grad
func shared(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    Tensor::scalar(w.reduce(0.0f32, |acc, x| acc + pick(w, w, x)))
}

func main() -> i32 {
    mut w: Tensor<f32, [3]> = [1.0, 2.0, 3.0]
    val l = recursive(&mut w)
    l.backward()
    println("{l.item()} {w.grad()[0]} {w.grad()[1]} {w.grad()[2]}")
    mut u: Tensor<f32, [3]> = [1.0, 2.0, 3.0]
    val m = shared(&mut u)
    m.backward()
    println("{m.item()} {u.grad()[0]} {u.grad()[1]} {u.grad()[2]}")
    0
}
"#;
    assert_eq!(
        stdout_of("lent_sums.nr", source),
        "342.0 159.0 249.0 213.0\n12.0 14.0 8.0 2.0\n"
    );
}

/// A block run again changes no bit of the result, a traversal in its loop included.
#[test]
fn a_checkpointed_loop_of_traversals_gives_the_same_bits() {
    let source = r#"
func step(h: &Tensor<f32, [4]>, w: &Tensor<f32, [4]>) -> Tensor<f32, [4]> {
    val scale = h.reduce(0.1f32, |acc, x| acc * w[3] + x * x)
    val f = |t: f32| -> f32 { t * w[0] }
    h.zip(w, |x, y| (f(x) + y * w[1]) / (1.0 + scale))
}

func run(w: &Tensor<f32, [4]>) -> f32 {
    mut h = w * 0.7
    for i in 0..40 { h = step(&h, w) }
    h.sum()
}

@checkpoint
func run_again(w: &Tensor<f32, [4]>) -> f32 {
    mut h = w * 0.7
    for i in 0..40 { h = step(&h, w) }
    h.sum()
}

@grad
func plain(w: &mut Tensor<f32, [4]>) -> Tensor<f32, []> { Tensor::scalar(run(w)) }

@grad
func marked(w: &mut Tensor<f32, [4]>) -> Tensor<f32, []> { Tensor::scalar(run_again(w)) }

func main() -> i32 {
    mut w: Tensor<f32, [4]> = [1.1, 0.7, 0.3, 0.9]
    mut u: Tensor<f32, [4]> = [1.1, 0.7, 0.3, 0.9]
    val l = plain(&mut w)
    l.backward()
    val m = marked(&mut u)
    m.backward()
    mut same = l.item() == m.item()
    for i in 0..4 { same = same && w.grad()[i] == u.grad()[i] && w.grad()[i] != 0.0 }
    println("{same}")
    0
}
"#;
    assert_eq!(stdout_of("checkpoint_traversals.nr", source), "true\n");
}

/// A fold whose every step matters: `acc = acc x + v1` from 1 over `[2, 3, 4]` at `v1 = 5`
/// goes 7, 26, 109, so `dx = [12, 28, 26]` and `dv1 = 12 + 4 + 1 = 17`. The same fold as a
/// tail, bound, in an arm, in a callee, through a generic, as an argument and as the loop it
/// is.
#[test]
fn equivalent_forms_of_a_reduce_agree() {
    const FORMS: &str = r#"
func fold(t: &Tensor<f32, [3]>, v: &Tensor<f32, [2]>) -> f32 {
    t.reduce(1.0f32, |a, x| a * x + v[1])
}

func fold_any<N>(t: &Tensor<f32, [N]>, k: f32) -> f32 {
    t.reduce(1.0f32, |a, x| a * x + k)
}

func same(x: f32) -> f32 { x }

@grad
func tail(w: &mut Tensor<f32, [3]>, v: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    Tensor::scalar(w.reduce(1.0f32, |a, x| a * x + v[1]))
}

@grad
func bound(w: &mut Tensor<f32, [3]>, v: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val step = |a: f32, x: f32| -> f32 { a * x + v[1] }
    val total = w.reduce(1.0f32, step)
    return Tensor::scalar(total)
}

@grad
func arm(w: &mut Tensor<f32, [3]>, v: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val total = if w[0] > 0.0 {
        if v[0] > 0.0 { w.reduce(1.0f32, |a, x| a * x + v[1]) } else { 0.0 }
    } else { v[0] }
    Tensor::scalar(total)
}

@grad
func callee(w: &mut Tensor<f32, [3]>, v: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    Tensor::scalar(fold(w, v))
}

@grad
func generic(w: &mut Tensor<f32, [3]>, v: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    Tensor::scalar(fold_any(w, v[1]))
}

@grad
func argument(w: &mut Tensor<f32, [3]>, v: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    Tensor::scalar(same(w.reduce(1.0f32, |a, x| a * x + v[1])))
}

@grad
func written(w: &mut Tensor<f32, [3]>, v: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut a = 1.0f32
    for i in 0..3 { a = a * w[i] + v[1] }
    Tensor::scalar(a)
}

"#;
    let forms = [
        "tail", "bound", "arm", "callee", "generic", "argument", "written",
    ];
    let mut source = FORMS.to_string();
    let mut main = String::from("func main() -> i32 {\n");
    for form in forms {
        source.push_str(&format!(
            "func run_{form}() {{\n    mut w: Tensor<f32, [3]> = [2.0, 3.0, 4.0]\n    mut v: Tensor<f32, [2]> = [3.0, 5.0]\n    val l = {form}(&mut w, &mut v)\n    l.backward()\n    val g = w.grad()\n    val h = v.grad()\n    println(\"{{l.item()}} {{g[0]}} {{g[1]}} {{g[2]}} {{h[0]}} {{h[1]}}\")\n}}\n"
        ));
        main.push_str(&format!("    run_{form}()\n"));
    }
    source.push_str(&main);
    source.push_str("    0\n}\n");
    assert_eq!(
        stdout_of("reduce_forms.nr", &source),
        "109.0 12.0 28.0 26.0 0.0 17.0\n".repeat(forms.len())
    );
}

/// Second derivatives of a fold and of a `.map` reading the tensor it walks, at `(2, 3)`.
/// `a^2 b^2`: 36, `[2ab^2, 2a^2b] = [36, 24]`, `[[2b^2, 4ab], [.., 2a^2]]`. `(a^2 + b^2) a`:
/// 26, `[3a^2 + b^2, 2ab] = [21, 12]`, `[[6a, 2b], [.., 2a]]`.
#[test]
fn a_reduce_and_an_active_capture_differentiate_twice() {
    let source = r#"
@grad(order: 2)
func folded(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    Tensor::scalar(w.reduce(1.0f32, |a: f32, x: f32| -> f32 { a * x * x }))
}

@grad(order: 2)
func mapped(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    Tensor::scalar(w.map(|x: f32| -> f32 { x * x * w[0] }).sum())
}

func main() -> i32 {
    mut w: Tensor<f32, [2]> = [2.0, 3.0]
    val l = folded(&mut w)
    l.backward()
    val h: &Tensor<f32, [2, 2]> = w.hessian()
    println("{l.item()} {w.grad()[0]} {w.grad()[1]} {h[0, 0]} {h[0, 1]} {h[1, 0]} {h[1, 1]}")
    mut u: Tensor<f32, [2]> = [2.0, 3.0]
    val m = mapped(&mut u)
    m.backward()
    val k: &Tensor<f32, [2, 2]> = u.hessian()
    println("{m.item()} {u.grad()[0]} {u.grad()[1]} {k[0, 0]} {k[0, 1]} {k[1, 0]} {k[1, 1]}")
    0
}
"#;
    assert_eq!(
        stdout_of("reduce_twice.nr", source),
        "36.0 36.0 24.0 18.0 24.0 24.0 8.0\n26.0 21.0 12.0 12.0 6.0 6.0 4.0\n"
    );
}

const CAPTURES: &str = r#"
struct Layer { export k: Tensor<f32, [2]> }
struct Model { export layer: Layer }

func twice(f: (f32) -> f32, x: f32) -> f32 { f(f(x)) }

impl Model {
    @grad(wrt: [self.layer.k])
    func loss(&mut self, x: &Tensor<f32, [40, 40]>, d: &Tensor<f32, [?]>) -> Tensor<f32, []> {
        val layer = &self.layer
        val a = x.map(|v| v * self.layer.k[0]).sum()
        val b = x.zip(x, |v, _w| v * layer.k[1]).sum()
        val c = x.reduce(0.0f32, |acc, v| acc + v * layer.k[1])
        val e = d.map(|v| v * layer.k[0]).reduce(0.0f32, |p, q| p + q)
        val scale = |t: f32| -> f32 { t * layer.k[0] }
        val h = d.map(|v| twice(scale, v)).reduce(0.0f32, |p, q| p + q)
        val m = d.map(|v| v * layer.k[0]).mean()
        Tensor::scalar(a + b + c + e + h + m)
    }
}
"#;

/// Captures no call can pass (a struct holding the `wrt:` field, a function value) and
/// tensors of run-time shape, past the old cap. At `k = [2, 3]` over 1600 and 4 ones: `1600 k0
/// + 1600 k1 + 1600 k1 + 4 k0 + 4 k0^2 + k0 = 12826`, `dk = [1605 + 8 k0, 3200]`.
#[test]
fn any_capture_and_a_run_time_shape_differentiate() {
    let main = r#"
func main() -> i32 {
    mut m = Model { layer: Layer { k: [2.0, 3.0] } }
    val x = Tensor::<f32, [40, 40]>::ones()
    val d: Tensor<f32, [?]> = Tensor::<f32, [4]>::ones()
    val l = m.loss(&x, &d)
    l.backward()
    val g = m.layer.k.grad()
    println("{l.item()} {g[0]} {g[1]}")
    0
}
"#;
    assert_eq!(
        stdout_of("traversal_captures.nr", &format!("{CAPTURES}{main}")),
        "12826.0 1621.0 3200.0\n"
    );
}

/// The records, the filled tensors and the sums a call is lent are all released.
#[test]
fn walked_traversals_in_a_loop_leak_nothing() {
    let test = CompileTest::new();
    let main = r#"
func main() -> i32 {
    mut m = Model { layer: Layer { k: [2.0, 3.0] } }
    val x = Tensor::<f32, [40, 40]>::ones()
    val d: Tensor<f32, [?]> = Tensor::<f32, [4]>::ones()
    mut i = 0
    while i < 20 {
        val l = m.loss(&x, &d)
        l.backward()
        i += 1
    }
    (m.layer.k.grad()[0] - 1600.0) as i32
}
"#;
    let source = format!("{CAPTURES}{main}");
    assert_eq!(test.run_leak_checked("walk_leaks.nr", &source), 21);
}

/// The derivative of a `.reduce` keeps what its reverse pass reads, so its function runs once
/// per element.
#[test]
fn a_reduce_runs_its_function_once_per_element() {
    let source = r#"
@no_grad
func seen(x: f32) -> f32 {
    println("{x}")
    x
}

@grad
func loss(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    Tensor::scalar(w.reduce(1.0f32, |a, x| a * x * seen(x)))
}

func main() -> i32 {
    mut w: Tensor<f32, [3]> = [1.0, 2.0, 3.0]
    val l = loss(&mut w)
    l.backward()
    println("{l.item()} {w.grad()[2]}")
    0
}
"#;
    // `prod(x s)` with each `s` a constant: `d/dw2 = 1 * 4 * 3`.
    assert_eq!(
        stdout_of("reduce_runs_once.nr", source),
        "1.0\n2.0\n3.0\n36.0 12.0\n"
    );
}

const DYNAMIC: &str = r#"
func total(t: &Tensor<f32, [?, 2]>) -> f32 { t.reduce(0.0f32, |a, x| a + x) }

@grad(wrt: [k])
func loss(k: &mut Tensor<f32, [2]>, d: &Tensor<f32, [?, 2]>) -> Tensor<f32, []> {
    val a = d.map(|v| v * k[0])
    BODY
}

func main() -> i32 {
    mut k: Tensor<f32, [2]> = [2.0, 3.0]
    val d: Tensor<f32, [?, 2]> = Tensor::<f32, [3, 2]>::ones()
    val l = loss(&mut k, &d)
    l.backward()
    println("{l.item()} {k.grad()[0]} {k.grad()[1]}")
    0
}
"#;

/// A tensor of run-time shape carried through a loop, a branch and a callee. `a` is six times
/// `k0`, so the loss is `6 k0 k1^2 = 108`, `dk = [54, 72]`.
#[test]
fn an_active_dynamic_tensor_passes_through_control_flow() {
    let body = "mut b = a.clone()
    for i in 0..2 { b = b.map(|x| x * k[1]) }
    val c = if k[0] > 5.0 { a } else { b }
    Tensor::scalar(total(&c))";
    assert_eq!(
        stdout_of("dynamic_flow.nr", &DYNAMIC.replace("BODY", body)),
        "108.0 54.0 72.0\n"
    );
}

/// How far an operand was stretched has to be known to sum its adjoint back.
#[test]
fn an_operator_stretching_an_operand_to_a_dynamic_shape_is_reported() {
    let source = DYNAMIC.replace("BODY", "Tensor::scalar((&a * k).sum())");
    let error = compile_rejected("dynamic_stretch.nr", &source);
    assert!(error.contains("known only at run time"), "{error}");
    assert!(error.contains(":7:21"), "{error}");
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
