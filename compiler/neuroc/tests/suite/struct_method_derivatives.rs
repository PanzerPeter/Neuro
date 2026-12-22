//! Struct values and method calls in a `@grad` body: a method or associated function is
//! differentiated through like any callee, a struct the body builds carries its active
//! fields, a tensor field is read through a borrow, a `@no_grad` call may take a struct by
//! value or return nothing, and `order: 2` lends a by-value struct to its Hessian.
//!
//! Every expected value is worked out by hand in the test.
use crate::compile_harness::{CompileTest, compile_rejected, stdout_of};

/// `y = x * w * 2 + 0.5` with `w = [1, 2]`, `x = [1, -1]`: `y = [2.5, -3.5]` and the loss
/// `3 sum(y^2) = 55.5`. The method reads the `wrt:` field, so `dl/dw = 12 y x = [30, 42]`.
#[test]
fn a_method_reading_a_wrt_field_passes_its_gradient_back() {
    let source = r#"
struct Layer {
    export w: Tensor<f32, [2]>,
    scale: f32
}

impl Layer {
    func forward(&self, x: &Tensor<f32, [2]>) -> Tensor<f32, [2]> {
        x * &self.w * self.scale
    }
    func make(v: f32) -> f32 { v * 3.0 }
}

struct Model {
    export layer: Layer,
    bias: Tensor<f32, [2]>
}

impl Model {
    @grad(wrt: [self.layer.w])
    func loss(&mut self, x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
        val y = self.layer.forward(x) + &self.bias
        Tensor::scalar((&y * &y).sum() * Layer::make(1.0))
    }
}

func main() -> i32 {
    mut m = Model { layer: Layer { w: [1.0, 2.0], scale: 2.0 }, bias: [0.5, 0.5] }
    val x: Tensor<f32, [2]> = [1.0, -1.0]
    val l = m.loss(&x)
    l.backward()
    val g = m.layer.w.grad()
    println("{l.sum()} {g[0]} {g[1]}")
    return 0
}
"#;
    assert_eq!(stdout_of("method_wrt.nr", source), "55.5 30.0 42.0\n");
}

/// `x = [1, 2]`. A recursive method (`p(x0) = 1 + 2 x0 + 3 x0^2 = 6`), an associated
/// function (`2 x1 = 4`), a struct returned by a helper (`sum(3x) * 3 = 27`) and a struct
/// literal with a method (`sum((2x)^2) + 1 = 21`): the loss is 58, `dl/dx0 = 8 + 9 + 8`
/// and `dl/dx1 = 2 + 9 + 16`. The `@no_grad` calls take a struct by value and return
/// nothing.
#[test]
fn methods_and_struct_values_differentiate_together() {
    let source = r#"
struct Poly {
    c: Tensor<f32, [3]>,
    name: string
}

impl Poly {
    // Horner by recursion through a method: chained, not inlined.
    func at(&self, x: f32, i: i32) -> f32 {
        if i == 2 { return self.c[2] }
        self.c[i] + x * self.at(x, i + 1)
    }
    func double(v: f32) -> f32 { v * 2.0 }
}

struct Pair {
    a: Tensor<f32, [2]>,
    b: f32
}

func make(x: &Tensor<f32, [2]>, k: f32) -> Pair {
    Pair { a: x * k, b: k }
}

func total(p: &Pair) -> f32 {
    p.a.sum() * p.b
}

impl Pair {
    func weighted(&self) -> f32 { (&self.a * &self.a).sum() + self.b }
}

@no_grad
func report(p: Poly) -> f32 {
    println("report {p.name}")
    p.c.sum()
}

@no_grad
func note(v: f32) {
    println("note {v}")
}

@grad
func f(x: &mut Tensor<f32, [2]>, p: &Poly, cfg: Poly) -> Tensor<f32, []> {
    val s = p.at(x[0], 0) + Poly::double(x[1])
    val pair = make(x, 3.0)
    val q = Pair { a: x * 2.0, b: 1.0 }
    note(s)
    val r = report(cfg)
    Tensor::scalar(s + total(&pair) + q.weighted() + pair.a[1] * r * 0.0)
}

func main() -> i32 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val p = Poly { c: [1.0, 2.0, 3.0], name: "p" }
    val l = f(&mut x, &p, Poly { c: [1.0, 1.0, 1.0], name: "cfg" })
    l.backward()
    val g = x.grad()
    println("{l.sum()} {g[0]} {g[1]}")
    return 0
}
"#;
    assert_eq!(
        stdout_of("struct_values.nr", source),
        "note 10.0\nreport cfg\n58.0 25.0 27.0\n"
    );
}

/// `x = [1, -1]`, every dot product with it `-1`: the loss is `-1 - 3 - 1 - 1 = -6`. The
/// field `a` is read twice and `heads[1]` four times (a loop, an inlined method's branch),
/// so their gradients are `2x` and `4x`.
#[test]
fn wrt_fields_read_in_loops_branches_and_methods_meet_in_one_gradient() {
    let source = r#"
struct Net {
    export a: Tensor<f32, [2]>,
    export heads: [Tensor<f32, [2]>; 2],
    export pick: bool
}

impl Net {
    func head(&self, i: i32) -> Tensor<f32, [2]> {
        if i == 0 { self.heads[0].clone() } else { self.heads[1].clone() }
    }

    // a . x  +  sum over 3 iterations of heads[1] . x  +  (a or heads[0]) . x
    @grad(wrt: [self.a, self.heads[1]])
    func loss(&mut self, x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
        mut total = (x * &self.a).sum()
        for k in 0..3 {
            total = total + (&self.heads[1] * x).sum()
        }
        val w = if self.pick { self.a.clone() } else { self.heads[0].clone() }
        total = total + (&w * x).sum() + (self.head(1) * x).sum()
        Tensor::scalar(total)
    }
}

func main() -> i32 {
    mut n = Net { a: [1.0, 2.0], heads: [[3.0, 4.0], [5.0, 6.0]], pick: true }
    val x: Tensor<f32, [2]> = [1.0, -1.0]
    val l = n.loss(&x)
    l.backward()
    val ga = n.a.grad()
    val gh = n.heads[1].grad()
    println("{l.item()} {ga[0]} {ga[1]} {gh[0]} {gh[1]}")
    return 0
}
"#;
    assert_eq!(
        stdout_of("wrt_fields.nr", source),
        "-6.0 2.0 -2.0 4.0 -4.0\n"
    );
}

/// `f = 0.5 sum(a w^2) + w0 w1` with `a = [1, 3]`, `w = [1, 2]`: 8.5, gradient `[3, 7]`,
/// Hessian `[[1, 1], [1, 3]]`. The struct is taken by value under `order: 2`.
#[test]
fn a_struct_taken_by_value_is_differentiated_twice() {
    let source = r#"
struct Coef {
    a: Tensor<f32, [2]>,
    k: f32,
    label: string
}

impl Coef {
    func eval(&self, w: &Tensor<f32, [2]>) -> f32 {
        (&self.a * w * w).sum() * self.k
    }
}

// f(w) = k * sum(a * w^2) + w0 * w1 ; H = [[2 k a0, 1], [1, 2 k a1]]
@grad(order: 2)
func f(w: &mut Tensor<f32, [2]>, c: Coef) -> Tensor<f32, []> {
    Tensor::scalar(c.eval(w) + w[0] * w[1])
}

func main() -> i32 {
    mut w: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut w, Coef { a: [1.0, 3.0], k: 0.5, label: "c" })
    l.backward()
    val g = w.grad()
    val h = w.hessian()
    println("{l.item()} {g[0]} {g[1]} {h[0, 0]} {h[0, 1]} {h[1, 0]} {h[1, 1]}")
    return 0
}
"#;
    assert_eq!(
        stdout_of("hessian_struct.nr", source),
        "8.5 3.0 7.0 1.0 1.0 1.0 3.0\n"
    );
}

/// `p(w0) w1` with `p = 1 + 2x + 3x^2` through a recursive method, at `w = [1, 2]`: 12,
/// gradient `[p'(1) 2, p(1)] = [16, 6]`, Hessian `[[p''(1) 2, p'(1)], [p'(1), 0]]`.
#[test]
fn a_recursive_method_is_differentiated_twice() {
    let source = r#"
struct Poly {
    c: Tensor<f32, [3]>
}

impl Poly {
    func at(&self, x: f32, i: i32) -> f32 {
        if i == 2 { return self.c[2] }
        self.c[i] + x * self.at(x, i + 1)
    }
}

// p(x0) * x1 with p = 1 + 2x + 3x^2
@grad(order: 2)
func f(w: &mut Tensor<f32, [2]>, p: &Poly) -> Tensor<f32, []> {
    Tensor::scalar(p.at(w[0], 0) * w[1])
}

func main() -> i32 {
    mut w: Tensor<f32, [2]> = [1.0, 2.0]
    val p = Poly { c: [1.0, 2.0, 3.0] }
    val l = f(&mut w, &p)
    l.backward()
    val g = w.grad()
    val h = w.hessian()
    println("{l.item()} {g[0]} {g[1]} {h[0, 0]} {h[0, 1]} {h[1, 0]} {h[1, 1]}")
    return 0
}
"#;
    assert_eq!(
        stdout_of("hessian_method.nr", source),
        "12.0 16.0 6.0 12.0 8.0 8.0 0.0\n"
    );
}

/// Struct values built by an associated function and a method, nested, read by field
/// and passed to `@no_grad` calls, under `order: 2`. At `x = [1, 2]`: `10 + 30 + 3 = 43`,
/// gradient `[4 + 12 + 6, 8 + 24]`, Hessian diagonal `[22, 16]`.
#[test]
fn nested_struct_values_are_differentiated_twice() {
    let source = r#"
struct Scale { k: f32 }

struct Pair {
    a: Tensor<f32, [2]>,
    s: Scale
}

impl Pair {
    func new(x: &Tensor<f32, [2]>, k: f32) -> Pair {
        Pair { a: x * x, s: Scale { k: k } }
    }
    func value(&self) -> f32 { self.a.sum() * self.s.k }
    func scaled(&self, by: f32) -> Pair {
        Pair { a: &self.a * by, s: Scale { k: self.s.k } }
    }
}

@no_grad
func peek(p: Pair) -> f32 { p.a.sum() }

@no_grad
func peek_ref(p: &Pair) -> f32 { p.s.k }

// v = sum(x^2) * 2 ; then scaled by 3: sum(3 x^2) * 2 ; inner.a[0] read directly.
@grad(order: 2)
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val p = Pair::new(x, 2.0)
    val q = p.scaled(3.0)
    val inner = Pair { a: q.a.clone(), s: Scale { k: 1.0 } }
    val c = peek(Pair { a: x * 1.0, s: Scale { k: 5.0 } }) * 0.0 + peek_ref(&inner)
    Tensor::scalar(p.value() + q.value() + inner.a[0] * c)
}

func main() -> i32 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
    val h = x.hessian()
    println("{l.item()} {g[0]} {g[1]} {h[0, 0]} {h[0, 1]} {h[1, 1]}")
    return 0
}
"#;
    assert_eq!(
        stdout_of("struct_values_twice.nr", source),
        "43.0 22.0 32.0 22.0 0.0 16.0\n"
    );
}

/// `3 sum(w x^2)` with `w = [1, 2]`, `x = [1, 2]`: 27, gradient `6 w x = [6, 24]`, written
/// as a method call, an associated function, the body inline, a method on a struct the
/// body built, a helper in an `if` arm, and a closure calling the method.
#[test]
fn equivalent_forms_of_a_method_call_agree() {
    let source = r#"
struct Layer {
    w: Tensor<f32, [2]>,
    k: f32
}

impl Layer {
    func apply(&self, x: &Tensor<f32, [2]>) -> f32 {
        self.k * (&self.w * x * x).sum()
    }
    func apply_to(layer: &Layer, x: &Tensor<f32, [2]>) -> f32 {
        layer.apply(x)
    }
}

func apply(layer: &Layer, x: &Tensor<f32, [2]>) -> f32 {
    layer.k * (&layer.w * x * x).sum()
}

@grad
func method(x: &mut Tensor<f32, [2]>, layer: &Layer) -> Tensor<f32, []> {
    Tensor::scalar(layer.apply(x))
}

@grad
func assoc(x: &mut Tensor<f32, [2]>, layer: &Layer) -> Tensor<f32, []> {
    val v = Layer::apply_to(layer, x)
    return Tensor::scalar(v)
}

@grad
func inline(x: &mut Tensor<f32, [2]>, layer: &Layer) -> Tensor<f32, []> {
    Tensor::scalar(layer.k * (&layer.w * x * x).sum())
}

@grad
func built(x: &mut Tensor<f32, [2]>, layer: &Layer) -> Tensor<f32, []> {
    val copy = Layer { w: layer.w.clone(), k: layer.k }
    Tensor::scalar(copy.apply(x))
}

@grad
func arm(x: &mut Tensor<f32, [2]>, layer: &Layer) -> Tensor<f32, []> {
    val v = if layer.k > 0.0 { apply(layer, x) } else { 0.0 }
    Tensor::scalar(v)
}

@grad
func closure(x: &mut Tensor<f32, [2]>, layer: &Layer) -> Tensor<f32, []> {
    val f = |t: &Tensor<f32, [2]>| -> f32 { layer.apply(t) }
    Tensor::scalar(f(x))
}

func show(name: string, l: Tensor<f32, []>, x: &Tensor<f32, [2]>) {
    println("{name} {l.item()} {x.grad()[0]} {x.grad()[1]}")
}

func main() -> i32 {
    val layer = Layer { w: [1.0, 2.0], k: 3.0 }
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val a = method(&mut x, &layer)
    a.backward()
    show("method", a, &x)
    val b = assoc(&mut x, &layer)
    b.backward()
    show("assoc", b, &x)
    val c = inline(&mut x, &layer)
    c.backward()
    show("inline", c, &x)
    val d = built(&mut x, &layer)
    d.backward()
    show("built", d, &x)
    val e = arm(&mut x, &layer)
    e.backward()
    show("arm", e, &x)
    val f = closure(&mut x, &layer)
    f.backward()
    show("closure", f, &x)
    return 0
}
"#;
    let expected: String = ["method", "assoc", "inline", "built", "arm", "closure"]
        .iter()
        .map(|form| format!("{form} 27.0 6.0 24.0\n"))
        .collect();
    assert_eq!(stdout_of("method_forms.nr", source), expected);
}

/// The struct copies and field borrows the derivative makes free what they own.
#[test]
fn struct_values_and_field_borrows_do_not_leak() {
    let source = r#"
struct Poly {
    c: Tensor<f32, [3]>,
    name: string
}

impl Poly {
    // Horner by recursion through a method: chained, not inlined.
    func at(&self, x: f32, i: i32) -> f32 {
        if i == 2 { return self.c[2] }
        self.c[i] + x * self.at(x, i + 1)
    }
    func double(v: f32) -> f32 { v * 2.0 }
}

struct Pair {
    a: Tensor<f32, [2]>,
    b: f32
}

func make(x: &Tensor<f32, [2]>, k: f32) -> Pair {
    Pair { a: x * k, b: k }
}

func total(p: &Pair) -> f32 {
    p.a.sum() * p.b
}

impl Pair {
    func weighted(&self) -> f32 { (&self.a * &self.a).sum() + self.b }
}

@no_grad
func report(p: Poly) -> f32 {
    p.c.sum()
}

@no_grad
func note(v: f32) {
    assert(v > 0.0)
}

@grad
func f(x: &mut Tensor<f32, [2]>, p: &Poly, cfg: Poly) -> Tensor<f32, []> {
    val s = p.at(x[0], 0) + Poly::double(x[1])
    val pair = make(x, 3.0)
    val q = Pair { a: x * 2.0, b: 1.0 }
    note(s)
    val r = report(cfg)
    Tensor::scalar(s + total(&pair) + q.weighted() + pair.a[1] * r * 0.0)
}

func main() -> i32 {
    for _ in 0..50 { step() }
    return 0
}

func step() {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val p = Poly { c: [1.0, 2.0, 3.0], name: "p" }
    val l = f(&mut x, &p, Poly { c: [1.0, 1.0, 1.0], name: "cfg" })
    l.backward()
    val g = x.grad()
    assert(g[0] == 25.0)
}
"#;
    assert_eq!(
        CompileTest::new().run_leak_checked("struct_leaks.nr", source),
        0
    );
}

/// A recursive method on a receiver holding a `wrt:` field is inlined to see the field, and
/// inlining cannot unfold recursion.
#[test]
fn recursion_through_a_receiver_holding_a_wrt_field_is_refused() {
    let source = r#"
struct Net {
    export w: Tensor<f32, [2]>
}

impl Net {
    func deep(&self, x: &Tensor<f32, [2]>, n: i32) -> f32 {
        if n == 0 { return (&self.w * x).sum() }
        self.deep(x, n - 1)
    }
    @grad(wrt: [self.w])
    func loss(&mut self, x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
        Tensor::scalar(self.deep(x, 2))
    }
}

func main() -> i32 {
    mut n = Net { w: [1.0, 2.0] }
    val x: Tensor<f32, [2]> = [1.0, -1.0]
    val l = n.loss(&x)
    l.backward()
    return 0
}
"#;
    let err = compile_rejected("recursive_wrt.nr", source);
    assert!(
        err.contains("a recursive call passing a struct that holds a `wrt:` field"),
        "{err}"
    );
}

/// A `mut` binding that starts as a copy of a parameter or a field, or as a borrow an `if`
/// chooses, is reassigned in a loop and a branch: `8 sum(w)` twice plus `sum(w)` at
/// `w = [1, 2]` is 51, gradient `[17, 17]`.
#[test]
fn regression_a_cloned_parameter_carried_out_of_a_loop_was_refused() {
    let source = r#"
struct Model { export w: Tensor<f32, [2]>, other: Tensor<f32, [2]> }

func grow(x: &Tensor<f32, [2]>, n: i32) -> Tensor<f32, [2]> {
    mut cur = x.clone()
    for i in 0..n { cur = &cur * 2.0 }
    cur
}

impl Model {
    @grad(wrt: [self.w])
    func loss(&mut self, n: i32) -> Tensor<f32, []> {
        mut cur = self.w.clone()
        for i in 0..n { cur = &cur * 2.0 }
        if n > 1 { cur = &cur * 1.0 }
        val chosen = if n > 1 { &self.w } else { &self.other }
        Tensor::scalar(cur.sum() + grow(&self.w, n).sum() + chosen.sum())
    }
}

func main() -> i32 {
    mut m = Model { w: [1.0, 2.0], other: [9.0, 9.0] }
    val l = m.loss(3)
    l.backward()
    val g = m.w.grad()
    println("{l.item()} {g[0]} {g[1]}")
    0
}
"#;
    assert_eq!(stdout_of("cloned_slot.nr", source), "51.0 17.0 17.0\n");
}

/// `sum((2 (3 x))^2) = 36 sum(x^2)` at `x = [1, 2]`: 180, gradient `72 x`. Every tensor
/// argument is a borrowed temporary, one of them a method's own call result.
#[test]
fn regression_a_borrowed_temporary_argument_was_refused() {
    let source = r#"
struct Scale { k: f32 }

impl Scale {
    func apply(&self, x: &Tensor<f32, [2]>) -> Tensor<f32, [2]> { x * self.k }
}

func square_sum(x: &Tensor<f32, [2]>) -> f32 { (x * x).sum() }

@grad
func f(x: &mut Tensor<f32, [2]>, s: &Scale) -> Tensor<f32, []> {
    Tensor::scalar(square_sum(&s.apply(&(x * 2.0))))
}

func main() -> i32 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x, &Scale { k: 3.0 })
    l.backward()
    val g = x.grad()
    println("{l.item()} {g[0]} {g[1]}")
    0
}
"#;
    assert_eq!(
        stdout_of("borrowed_temporary.nr", source),
        "180.0 72.0 144.0\n"
    );
}
