//! `@grad` on an associated function, a trait `impl` method, a generic `impl` and a generic
//! method: `grad(...)` differentiates each where the receiver's type is known, one
//! derivative per instance, at order 1 and 2.
//!
//! Every expected value is worked out by hand in the test.
use crate::compile_harness::{compile_rejected, stdout_of};

/// Hand values, at `w = [1, 2]`, `s = 3`, `x = [4, 5]`: `sq = 2 * 41`, `fit = 3 (4 + 10)` with
/// `dw = 3x` and `dx = 3w`, `gen = 3 * 41`, `curve = 3 x^3` (first `9 x^2`, second `18 x`),
/// `bend = sum(w^3)` with Hessian `diag(6w)`, `both = x^2 sum(w^2)`.
#[test]
fn every_method_form_has_a_gradient() {
    let source = r#"
struct Line { export w: Tensor<f64, [2]>, export b: Tensor<f64, []> , export s: f64 }
trait Fit {
    func fit(&self, x: &Tensor<f64, [2]>) -> f64
}
impl Fit for Line {
    @grad(wrt: [self.w, x])
    func fit(&self, x: &Tensor<f64, [2]>) -> f64 { (&self.w * x).sum() * self.s }
}
impl Line {
    @grad
    func sq(x: &Tensor<f64, [2]>, k: f64) -> f64 { (x * x).sum() * k }
    @grad
    func gen<N>(&self, x: &Tensor<f64, [N]>) -> f64 { (x * x).sum() * self.s }
    @grad(order: 2)
    func curve(&self, x: f64) -> f64 { x * x * x * self.s }
    @grad(wrt: [self.w], order: 2)
    func bend(&self) -> f64 { (&self.w * &self.w * &self.w).sum() }
    @grad(wrt: [self.w, x], order: 2)
    func both(&self, x: f64) -> f64 { (&self.w * &self.w).sum() * x * x }
}
func named(l: &Line, x: &Tensor<f64, [2]>) -> Line::fit::Grad {
    val (_, g) = grad(l.fit(x))
    g
}
func main() -> i32 {
    val l = Line { w: Tensor::from([1.0f64, 2.0]), b: Tensor::zeros(), s: 3.0 }
    val x: Tensor<f64, [2]> = Tensor::from([4.0f64, 5.0])
    val (a, g) = grad(Line::sq(&x, 2.0))
    println("{a} {g.x[0]} {g.x[1]} {g.k}")
    val (b, h) = grad(l.fit(&x))
    println("{b} {h.w[0]} {h.w[1]} {h.x[0]} {h.x[1]}")
    val n = named(&l, &x)
    println("{n.w[0]}")
    val (b2, h2) = grad(Line::fit(&l, &x))
    println("{b2} {h2.w[1]}")
    val (c, d) = grad(l.gen(&x))
    println("{c} {d[0]} {d[1]}")
    val (e, f1, f2) = grad(l.curve(2.0))
    println("{e} {f1} {f2}")
    val (p, q, r) = grad(l.bend())
    println("{p} {q[0]} {q[1]} {r[0, 0]} {r[0, 1]} {r[1, 1]}")
    val (s, t, u) = grad(l.both(3.0))
    println("{s} {t.w[0]} {t.w[1]} {t.x} {u.w[0, 0]} {u.w[0, 1]} {u.x}")
    0
}
"#;
    assert_eq!(
        stdout_of("every_method_form_has_a_gradient.nr", source),
        "82.0 16.0 20.0 41.0\n\
         42.0 12.0 15.0 3.0 6.0\n\
         12.0\n\
         42.0 15.0\n\
         123.0 24.0 30.0\n\
         24.0 36.0 36.0\n\
         9.0 3.0 12.0 6.0 0.0 12.0\n\
         45.0 18.0 36.0 30.0 18.0 0.0 10.0\n"
    );
}

/// With every weight 1 and `x = [1, 2, 3]`, `y = x @ w + b = [6, 6]`: the loss is `72 + 6`,
/// `dw[2, 1] = 2 * 6 * 3`, `db = 12`, and `hs[1]` receives `x`. The gradient struct is named with
/// the instance's extent, and a generic function differentiates the method of its own instance.
#[test]
fn a_generic_impl_has_one_derivative_per_instance() {
    let source = r#"
struct Lin<A, B> { export w: Tensor<f32, [A, B]> }
struct Net<N> { export enc: Lin<N, 2>, export b: Tensor<f32, [2]>, export hs: [Tensor<f32, [N]>; 2] }
impl<N> Net<N> {
    @grad(wrt: [self.enc.w, self.b, self.hs[1]])
    func loss(&self, x: &Tensor<f32, [N]>) -> f32 {
        ((x.reshape([1, N]) @ &self.enc.w + &self.b).pow(2.0)).sum() + (&self.hs[1] * x).sum()
    }
    @grad
    func pure(x: &Tensor<f32, [N]>) -> f32 { (x * x).sum() }
    @grad(wrt: [self.b])
    func one(&self, k: f32) -> f32 { (&self.b * &self.b).sum() * k }
    @grad(wrt: [self.b, y])
    func more<M>(&self, y: &Tensor<f32, [M]>) -> f32 { self.b.sum() * y.sum() }
}
func keep(g: Net::loss::Grad<3>) -> f32 { g.w.sum() }
func through<N>(n: &Net<N>, x: &Tensor<f32, [N]>) -> f32 {
    val (_, g) = grad(n.loss(x))
    g.b.sum()
}
func main() -> i32 {
    val n = Net { enc: Lin { w: Tensor::<f32, [3, 2]>::ones() }, b: Tensor::<f32, [2]>::zeros(), hs: [Tensor::<f32, [3]>::ones(), Tensor::<f32, [3]>::ones()] }
    val x: Tensor<f32, [3]> = Tensor::from([1.0f32, 2.0, 3.0])
    val (l, g) = grad(n.loss(&x))
    println("{l} {g.w[2, 1]} {g.b[0]} {g.hs_1[2]}")
    println("{keep(g)}")
    println("{through(&n, &x)}")
    val (a, b) = grad(Net::pure::<3>(&x))
    println("{a} {b[2]}")
    val (c, d) = grad(Net::pure(&x))
    println("{c} {d[1]}")
    val (e, f) = grad(n.one(2.0))
    println("{e} {f[0]}")
    val (h, i) = grad(n.more(&x))
    println("{h} {i.b[0]} {i.y[0]}")
    0
}
"#;
    assert_eq!(
        stdout_of("a_generic_impl_has_one_derivative_per_instance.nr", source),
        "78.0 36.0 12.0 3.0\n\
         144.0\n\
         24.0\n\
         14.0 6.0\n\
         14.0 4.0\n\
         0.0 0.0\n\
         0.0 6.0 0.0\n"
    );
}

/// One loss written seven ways: `sum((w x)^2)` at `w = [1, 2]`, `x = [3, 1]` is 13 with
/// `dw = 2 w x^2 = [18, 4]`.
#[test]
fn equivalent_method_forms_agree() {
    let source = r#"
struct Net<N> { export w: Tensor<f64, [N]>, export s: f64 }
trait Loss { func loss(&self, x: &Tensor<f64, [2]>) -> f64 }
struct P { export w: Tensor<f64, [2]> }

impl Loss for P {
    @grad(wrt: [self.w])
    func loss(&self, x: &Tensor<f64, [2]>) -> f64 { (&self.w * x).pow(2.0).sum() }
}
impl P {
    @grad(wrt: [w])
    func assoc(w: &Tensor<f64, [2]>, x: &Tensor<f64, [2]>) -> f64 {
        val p = w * x
        val r = (&p * &p).sum()
        r
    }
}
func sq(w: &Tensor<f64, [2]>, x: &Tensor<f64, [2]>) -> f64 { (w * x).pow(2.0).sum() }
impl<N> Net<N> {
    @grad(wrt: [self.w])
    func nested(&self, x: &Tensor<f64, [N]>, deep: bool) -> f64 {
        if deep { if self.s > 0.0 { (&self.w * x).pow(2.0).sum() } else { 0.0 } } else { match 1 { 1 => { val q = &self.w * x
                    (&q * &q).sum() } _ => 0.0 } }
    }
    @grad(wrt: [self.w])
    func looped<M>(&self, x: &Tensor<f64, [N]>, _t: &Tensor<f64, [M]>) -> f64 {
        mut t = 0.0
        for i in 0..2 { val q = self.w[i] * x[i]
            t += q * q }
        t
    }
}
func show(r: (f64, Tensor<f64, [2]>)) { println("{r.0} {r.1[0]} {r.1[1]}") }
func gen<N>(n: &Net<N>, x: &Tensor<f64, [N]>) -> (f64, Tensor<f64, [N]>) { grad(n.nested(x, true)) }
func main() -> i32 {
    val x: Tensor<f64, [2]> = Tensor::from([3.0f64, 1.0])
    val p = P { w: Tensor::<f64, [2]>::from([1.0f64, 2.0]) }
    val n = Net { w: Tensor::<f64, [2]>::from([1.0f64, 2.0]), s: 1.0 }
    show(grad(p.loss(&x)))
    show(grad(P::loss(&p, &x)))
    val r = grad(P::assoc(&p.w, &x))
    show(r)
    show(gen(&n, &x))
    show(if x[0] > 0.0 { grad(n.nested(&x, false)) } else { grad(n.nested(&x, true)) })
    show(grad(n.looped(&x, &x)))
    val f = |k: &Tensor<f64, [2]>| grad(n.nested(k, true))
    show(f(&x))
    0
}
"#;
    assert_eq!(
        stdout_of("equivalent_method_forms_agree.nr", source),
        "13.0 18.0 4.0\n\
         13.0 18.0 4.0\n\
         13.0 18.0 4.0\n\
         13.0 18.0 4.0\n\
         13.0 18.0 4.0\n\
         13.0 18.0 4.0\n\
         13.0 18.0 4.0\n"
    );
}

/// An enum and a newtype are receivers as a struct is, and `.0` of a newtype is a constant.
#[test]
fn an_enum_and_a_newtype_receiver_have_derivatives() {
    let source = r#"
enum Act { Lin(f64), Sq }
impl Act {
    @grad
    func run(&self, x: f64) -> f64 { match self { Act::Lin(k) => x * k, Act::Sq => x * x } }
}
newtype Rate = f64
impl Rate {
    @grad
    func scaled(&self, x: f64) -> f64 { x * x * self.0 }
}
func main() -> i32 {
    val (a, g) = grad(Act::Lin(3.0).run(2.0))
    println("{a} {g}")
    val s = Act::Sq
    val (b, h) = grad(s.run(5.0))
    println("{b} {h}")
    val r = Rate(2.0)
    val (c, i) = grad(r.scaled(3.0))
    println("{c} {i}")
    0
}
"#;
    assert_eq!(
        stdout_of("an_enum_and_a_newtype_receiver_have_derivatives.nr", source),
        "6.0 3.0\n\
         25.0 10.0\n\
         18.0 12.0\n"
    );
}

/// `f(v) = 3v` applied three times is `27 x`; `f(s) = s^2` on `s = 3` times 2 gives `2 * 2 * 3`.
#[test]
fn a_function_parameter_reaches_an_associated_and_a_generic_method() {
    let source = r#"
struct M { export s: f64 }
impl M {
    @grad(wrt: [x])
    func rep(f: (f64) -> f64, x: f64, n: i32) -> f64 { mut v = x
        for i in 0..n { v = f(v) }
        v }
    @grad(wrt: [x])
    func on<N>(&self, f: (f64) -> f64, x: &Tensor<f64, [N]>) -> f64 { f(x.sum()) * self.s }
}
func main() -> i32 {
    val k = 3.0
    val (a, g) = grad(M::rep(|v: f64| v * k, 2.0, 3))
    println("{a} {g}")
    val m = M { s: 2.0 }
    val t: Tensor<f64, [2]> = Tensor::from([1.0f64, 2.0])
    val (b, h) = grad(m.on(|v: f64| v * v, &t))
    println("{b} {h[0]} {h[1]}")
    0
}
"#;
    assert_eq!(
        stdout_of(
            "a_function_parameter_reaches_an_associated_and_a_generic_method.nr",
            source
        ),
        "54.0 27.0\n\
         18.0 12.0 12.0\n"
    );
}

/// `Self::X` in the signature is the impl's own type: `2 k x^2` at `x = 3`, `k = 1`.
#[test]
fn an_associated_type_parameter_is_differentiated() {
    let source = r#"
trait Eval { type X
    func eval(&self, x: Self::X, k: f64) -> f64 }
struct A { export s: f64 }
struct B { export s: f64 }
impl Eval for A { type X = f64
    @grad
    func eval(&self, x: Self::X, k: f64) -> f64 { x * x * self.s * k } }
impl Eval for B { type X = Tensor<f64, [2]>
    @grad
    func eval(&self, x: Self::X, k: f64) -> f64 { (&x * &x).sum() * self.s * k } }
func main() -> i32 {
    val a = A { s: 2.0 }
    val (l, g) = grad(a.eval(3.0, 1.0))
    println("{l} {g.x} {g.k}")
    0
}
"#;
    assert_eq!(
        stdout_of("an_associated_type_parameter_is_differentiated.nr", source),
        "18.0 12.0 18.0\n"
    );
}

/// `cube = sum(w^3) sum(y^2)` at `w = [1, 2]`, `y = [1, 1, 2]` is `9 * 6`; its Hessian blocks are
/// `diag(6 w) * 6` and `2 * 9` on the diagonal. `sq = sum(y^3)` has Hessian `diag(6 y)`.
#[test]
fn order_two_on_a_generic_method_and_an_associated_function() {
    let source = r#"
struct Net<N> { export w: Tensor<f64, [N]> }
impl<N> Net<N> {
    @grad(wrt: [self.w, y], order: 2)
    func cube<M>(&self, y: &Tensor<f64, [M]>) -> f64 { (&self.w * &self.w * &self.w).sum() * (y * y).sum() }
    @grad(order: 2)
    func sq(x: &Tensor<f64, [N]>) -> f64 { (x * x * x).sum() }
}
func main() -> i32 {
    val n = Net { w: Tensor::<f64, [2]>::from([1.0f64, 2.0]) }
    val y: Tensor<f64, [3]> = Tensor::from([1.0f64, 1.0, 2.0])
    val (l, g, h) = grad(n.cube(&y))
    println("{l} {g.w[1]} {g.y[2]} {h.w[1, 1]} {h.w[0, 1]} {h.y[2, 2]}")
    val (a, b, c) = grad(Net::sq(&y))
    println("{a} {b[2]} {c[2, 2]} {c[0, 1]}")
    0
}
"#;
    assert_eq!(
        stdout_of(
            "order_two_on_a_generic_method_and_an_associated_function.nr",
            source
        ),
        "54.0 72.0 36.0 72.0 0.0 18.0\n\
         10.0 12.0 12.0 0.0\n"
    );
}

/// Two impls for two instances may each declare the method; each `grad` runs its own.
#[test]
fn two_pattern_impls_each_have_their_derivative() {
    let source = r#"
struct Net<T> { export w: T }
impl Net<f64> {
    @grad
    func l(&self, x: f64) -> f64 { x * self.w } }
impl Net<f32> {
    @grad
    func l(&self, x: f64) -> f64 { x * 8.0 } }
func main() -> i32 {
    val a = Net { w: 4.0f64 }
    val b = Net { w: 1.0f32 }
    val (l, g) = grad(a.l(2.0))
    val (m, h) = grad(b.l(2.0))
    println("{l} {g} {m} {h}")
    0 }
"#;
    assert_eq!(
        stdout_of("two_pattern_impls_each_have_their_derivative.nr", source),
        "8.0 4.0 16.0 8.0\n"
    );
}

/// A newtype held by a struct, an enum and an array is read by `.0`, passed by value and
/// returned by a `@no_grad` call, all constants: `23 x` and `15 x` at `x = 2`.
#[test]
fn newtype_constants_are_read_in_a_derivative() {
    let source = r#"
newtype Name = string
newtype Rate = f64
enum Pick { A(Rate), B(Name) }
@no_grad
func use_n(n: Name) -> f64 { n.0.len() as f64 }
@no_grad
func mk(s: &string) -> Name { Name(s.clone()) }
func inner(r: Rate, x: f64) -> f64 { x * r.0 }
@grad(wrt: [x])
func a(r: Rate, n: Name, p: &Pick, rs: &[Rate; 2], x: f64, k: i32) -> f64 {
    val s = match p { Pick::A(q) => x * q.0, Pick::B(_) => x * 2.0 }
    mut t = 0.0
    for i in 0..k { t += x * rs[i].0 }
    val m = mk("wxyz")
    val u = if k > 1 { inner(r, x) } else { x }
    s + t + u + x * use_n(n) + x * m.0.len() as f64 }
func main() -> i32 {
    val rs = [Rate(1.0), Rate(2.0)]
    for i in 0..2 {
        val (l, g) = grad(a(Rate(2.0), Name("abc{i}"), &Pick::A(Rate(10.0)), &rs, 2.0, 2))
        val (m, h) = grad(a(Rate(2.0), Name("abc{i}"), &Pick::B(Name("q{i}")), &rs, 2.0, 2))
        println("{l} {g} {m} {h}") }
    0 }
"#;
    assert_eq!(
        stdout_of("newtype_constants_are_read_in_a_derivative.nr", source),
        "46.0 23.0 30.0 15.0\n\
         46.0 23.0 30.0 15.0\n"
    );
}

/// A trait object hides which implementor's derivative to run.
#[test]
fn grad_through_a_trait_object_is_refused() {
    let source = r#"
trait Fit { func fit(&self, x: f64) -> f64 }
struct A { export s: f64 }
impl Fit for A {
    @grad
    func fit(&self, x: f64) -> f64 { x * self.s } }
func d(a: &dyn Fit) -> f64 { val (l, g) = grad(a.fit(1.0))
    l + g }
func main() -> i32 { 0 }
"#;
    let error = compile_rejected("grad_through_a_trait_object_is_refused.nr", source);
    assert!(
        error.contains("called through a trait (`dyn Trait`, or a bound)"),
        "{error}"
    );
}

/// So does a bound, whose trait does not promise a derivative.
#[test]
fn grad_through_a_bound_is_refused() {
    let source = r#"
trait Fit { func fit(&self, x: f64) -> f64 }
struct A { export s: f64 }
impl Fit for A {
    @grad
    func fit(&self, x: f64) -> f64 { x * self.s } }
func d<T: Fit>(a: &T) -> f64 { val (l, g) = grad(a.fit(1.0))
    l + g }
func main() -> i32 { 0 }
"#;
    let error = compile_rejected("grad_through_a_bound_is_refused.nr", source);
    assert!(
        error.contains("called through a trait (`dyn Trait`, or a bound)"),
        "{error}"
    );
}

/// A generic method of a generic impl returned a struct sized by both, which was refused as a
/// turbofish of the wrong kind.
#[test]
fn regression_a_generic_method_returning_a_struct_of_both_extents_was_refused() {
    let source = r#"
struct Pair<A, B> { export a: Tensor<f32, [A]>, export b: Tensor<f32, [B]> }
struct Net<N> { export b: Tensor<f32, [N]> }
impl<N> Net<N> {
    func more<M>(&self, y: &Tensor<f32, [M]>) -> Pair<N, M> { Pair { a: self.b.clone(), b: y.clone() } }
}
func main() -> i32 {
    val n = Net { b: Tensor::<f32, [2]>::ones() }
    val x: Tensor<f32, [3]> = Tensor::from([1.0f32, 2.0, 3.0])
    val p = n.more(&x)
    println("{p.b[2]}")
    0
}
"#;
    assert_eq!(
        stdout_of(
            "regression_a_generic_method_returning_a_struct_of_both_extents_was_refused.nr",
            source
        ),
        "3.0\n"
    );
}

/// An extent turbofish on an associated function of an extent-generic type was refused.
#[test]
fn regression_an_extent_turbofish_on_an_associated_function_was_refused() {
    let source = r#"
struct Net<N> { export b: Tensor<f32, [N]> }
impl<N> Net<N> {
    func pure(x: &Tensor<f32, [N]>) -> f32 { (x * x).sum() }
    func more<M>(&self, y: &Tensor<f32, [M]>) -> f32 { self.b.sum() * y.sum() }
}
func main() -> i32 {
    val n = Net { b: Tensor::<f32, [2]>::ones() }
    val x: Tensor<f32, [3]> = Tensor::from([1.0f32, 2.0, 3.0])
    println("{Net::pure(&x)}")
    println("{Net::pure::<3>(&x)}")
    println("{n.more(&x)}")
    0
}
"#;
    assert_eq!(
        stdout_of(
            "regression_an_extent_turbofish_on_an_associated_function_was_refused.nr",
            source
        ),
        "14.0\n\
         14.0\n\
         12.0\n"
    );
}
