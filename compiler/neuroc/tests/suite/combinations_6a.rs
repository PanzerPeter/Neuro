// The 6A combination sweep: each row is a small program that meets the sub-phase's autodiff
// features (one derivative per callee, function value arguments, `order: 2` through calls,
// `.map` / `.zip` traversals, struct values and methods) with each other and with older ones:
// loops, branches, generics, trait bounds, imports, closures, shadowing, borrows. The last rows
// meet older language features with each other. Every row's exit code was worked by hand before
// it first ran: a `@grad` row folds its loss, gradient and Hessian into one number whose terms
// its comment lists. The harness is the 5D sweep's: `-O 0` and `-O 2` must agree, and on Linux
// the `-O 0` binary runs again under AddressSanitizer.

use crate::combinations_5d::{Row, check};
use crate::compile_harness::{CompileTest, stdout_of};
use crate::gradient_borrows::forms_over;

/// A program whose equivalent forms print one value each, at `-O 0` and under AddressSanitizer.
pub(crate) fn prints(name: &str, source: &str, expected: &str) {
    assert_eq!(stdout_of(name, source), expected);
    if cfg!(target_os = "linux") {
        CompileTest::new().run_leak_checked(&format!("asan_{name}"), source);
    }
}

#[test]
fn no_grad_functions_through_map_helper_and_closure() {
    check(&Row {
        name: "no_grad_functions_through_map_helper_and_closure",
        files: &[(
            "no_grad_functions_through_map_helper_and_closure.nr",
            r##"// a `@no_grad` function named to `.map`, passed to a helper, called in a closure and beside an active tensor capture.
// oracle: loss 28, g0 5, g1 2, weighted 1, 2, 3: 44 % 256 = 44
@no_grad
func dbl(a: f32) -> f32 { a * 2.0 }
func app(g: (f32) -> f32, v: f32) -> f32 { g(v) }
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val a = x.map(dbl).sum()
    val b = app(dbl, x[0])
    val c = x.map(|v| dbl(v) + v).sum()
    val d = x.map(|v| v * x[0] + dbl(x[1])).sum()
    Tensor::scalar(a + b + c + d)
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 44,
        device: false,
    });
}

#[test]
fn a_closure_capture_survives_a_shadow() {
    check(&Row {
        name: "a_closure_capture_survives_a_shadow",
        files: &[(
            "a_closure_capture_survives_a_shadow.nr",
            r##"// a captured scalar shadowed in the same block and a nested one (C7, C4).
// oracle: loss 20, g0 20, g1 10, weighted 1, 2, 3: 90 % 256 = 90
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val k = x[0]
    val g = |v: f32| v * k
    val k: f32 = 10.0
    val r = { val k: f32 = 3.0
      g(x[1]) * k / 3.0 }
    Tensor::scalar(r * k)
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 90,
        device: false,
    });
}

#[test]
fn a_traversal_capturing_a_loop_slot() {
    check(&Row {
        name: "a_traversal_capturing_a_loop_slot",
        files: &[(
            "a_traversal_capturing_a_loop_slot.nr",
            r##"// `.map` capturing the slot of a loop, inside an `if` arm (C6): s = (1 + sum x)^3.
// oracle: loss 64, g0 48, g1 48, weighted 1, 2, 3: 304 % 256 = 48
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut s: f32 = 1.0
    for i in 0..3 {
        if i < 5 { s = s + x.map(|v| v * s).sum() } else { s = 0.0 }
    }
    Tensor::scalar(s)
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 48,
        device: false,
    });
}

#[test]
fn a_traversal_capturing_a_built_struct() {
    check(&Row {
        name: "a_traversal_capturing_a_built_struct",
        files: &[(
            "a_traversal_capturing_a_built_struct.nr",
            r##"// `.map` closures over an inactive and an active field of a struct the body built.
// oracle: loss 9, g0 6, g1 3, weighted 1, 2, 3: 30 % 256 = 30
struct Pair { a: Tensor<f32, [2]>, b: f32 }
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val p = Pair { a: x * 1.0, b: 2.0 }
    Tensor::scalar(x.map(|v| v * p.b).sum() + x.map(|v| v * p.a[0]).sum())
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 30,
        device: false,
    });
}

#[test]
fn traversals_across_element_types() {
    check(&Row {
        name: "traversals_across_element_types",
        files: &[(
            "traversals_across_element_types.nr",
            r##"// `.map` from f32 to f64 and a `.zip` of a tensor with itself.
// oracle: loss 14, g0 5, g1 7, weighted 1, 2, 3: 45 % 256 = 45
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val a = x.map(|v| (v as f64) * 3.0).sum() as f32
    val b = x.zip(x, |v, w| v * w).sum()
    Tensor::scalar(a + b)
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 45,
        device: false,
    });
}

#[test]
fn trait_bound_and_generic_struct_methods() {
    check(&Row {
        name: "trait_bound_and_generic_struct_methods",
        files: &[(
            "trait_bound_and_generic_struct_methods.nr",
            r##"// a trait method through a bound, a generic struct at two instances, an operator bound, all defined after use (C9, C10, C13).
// oracle: loss 23, g0 9, g1 11, weighted 1, 2, 3: 74 % 256 = 74
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val b = Box2 { v: 2.0, tag: 7 }
    val c = Box2 { v: 3.0, tag: true }
    Tensor::scalar(via(&b, x) + via(&c, x) + both(x[0], x[1]) + b.app(x))
}
func both<T: Mul<Output = T> + Copy>(a: T, b: T) -> T { a * b * b }
func via<S: Net>(s: &S, x: &Tensor<f32, [2]>) -> f32 { s.run(x) * 1.0 }
trait Net { func run(&self, x: &Tensor<f32, [2]>) -> f32 }
impl<T> Net for Box2<T> { func run(&self, x: &Tensor<f32, [2]>) -> f32 { (x * self.v).sum() } }
impl<T> Box2<T> { func app(&self, x: &Tensor<f32, [2]>) -> f32 { x[1] * self.v } }
struct Box2<T> { v: f32, tag: T }

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 74,
        device: false,
    });
}

#[test]
fn one_input_passed_twice() {
    check(&Row {
        name: "one_input_passed_twice",
        files: &[(
            "one_input_passed_twice.nr",
            r##"// one tensor in two arguments and one scalar captured twice.
// oracle: loss 11, g0 7, g1 13, weighted 1, 2, 3: 64 % 256 = 64
func h(a: &Tensor<f32, [2]>, b: &Tensor<f32, [2]>) -> f32 { (a * b * b).sum() }
func app(g: (f32) -> f32, v: f32) -> f32 { g(v) }
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val k = x[0]
    Tensor::scalar(h(x, x) + app(|v| v * k * k, x[1]))
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 64,
        device: false,
    });
}

#[test]
fn a_method_traversal_differentiated_twice() {
    check(&Row {
        name: "a_method_traversal_differentiated_twice",
        files: &[(
            "a_method_traversal_differentiated_twice.nr",
            r##"// order 2: a method running a `.map` with an active capture; x0^3 + x0 x1^2.
// oracle: loss 5, g0 7, g1 4, h00 6, h01 4, h10 4, h11 2, weighted 1, 2, 3, 5, 7, 11, 13: 159 % 256 = 159
struct Q { p: f32 }
impl Q { func run(&self, x: &Tensor<f32, [2]>, k: f32) -> f32 { x.map(|v| v * v * k * self.p).sum() } }
@grad(order: 2)
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val q = Q { p: 1.0 }
    Tensor::scalar(q.run(x, x[0]))
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g, h) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0 + h[0, 0] * 5.0 + h[0, 1] * 7.0 + h[1, 0] * 11.0 + h[1, 1] * 13.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 159,
        device: false,
    });
}

#[test]
fn mutual_recursion_on_borrowed_temporaries_twice() {
    check(&Row {
        name: "mutual_recursion_on_borrowed_temporaries_twice",
        files: &[(
            "mutual_recursion_on_borrowed_temporaries_twice.nr",
            r##"// order 2: mutually recursive helpers taking `&(x * k)`; 36 sum(x^2).
// oracle: loss 180, g0 72, g1 144, h00 72, h01 0, h10 0, h11 72, weighted 1, 2, 3, 5, 7, 11, 13: 2052 % 256 = 4
func ev(x: &Tensor<f32, [2]>, n: i32) -> f32 {
    if n == 0 { return (x * x).sum() }
    od(&(x * 2.0), n - 1)
}
func od(x: &Tensor<f32, [2]>, n: i32) -> f32 {
    if n == 0 { return 0.0 }
    ev(&(x * 3.0), n - 1)
}
@grad(order: 2)
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> { Tensor::scalar(ev(x, 2)) }

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g, h) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0 + h[0, 0] * 5.0 + h[0, 1] * 7.0 + h[1, 0] * 11.0 + h[1, 1] * 13.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 4,
        device: false,
    });
}

#[test]
fn fences_inside_a_callee_twice() {
    check(&Row {
        name: "fences_inside_a_callee_twice",
        files: &[(
            "fences_inside_a_callee_twice.nr",
            r##"// order 2: `.detach()` and a `@no_grad` call inside a chained callee.
// oracle: loss 9, g0 2, g1 8, h00 2, h01 0, h10 0, h11 4, weighted 1, 2, 3, 5, 7, 11, 13: 99 % 256 = 99
@no_grad
func c(x: &Tensor<f32, [2]>) -> f32 { x.sum() }
func h(x: &Tensor<f32, [2]>) -> f32 { (x.detach() * x * x).sum() + c(x) * 0.0 }
@grad(order: 2)
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> { Tensor::scalar(h(x)) }

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g, h) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0 + h[0, 0] * 5.0 + h[0, 1] * 7.0 + h[1, 0] * 11.0 + h[1, 1] * 13.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 99,
        device: false,
    });
}

#[test]
fn a_parallel_swap_of_tensor_slots() {
    check(&Row {
        name: "a_parallel_swap_of_tensor_slots",
        files: &[(
            "a_parallel_swap_of_tensor_slots.nr",
            r##"// two tensor slots exchanged through a temporary in a loop; 5x.
// oracle: loss 15, g0 5, g1 5, weighted 1, 2, 3: 40 % 256 = 40
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut a = x * 1.0
    mut b = x * 2.0
    for i in 0..3 {
        val t = &a + &b
        a = b
        b = t
    }
    Tensor::scalar(a.sum())
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 40,
        device: false,
    });
}

#[test]
fn nested_loops_with_calls_in_the_condition() {
    check(&Row {
        name: "nested_loops_with_calls_in_the_condition",
        files: &[(
            "nested_loops_with_calls_in_the_condition.nr",
            r##"// nested loops, an early return in a callee, a call and `&&` in a `while` condition.
// oracle: loss 140, g0 128, g1 456, weighted 1, 2, 3: 1764 % 256 = 228
func g(v: f32, i: i32) -> f32 {
    if i == 1 { return v * v }
    v * 2.0
}
func small(v: f32) -> bool { v < 100.0 }
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut s: f32 = 0.0
    for i in 0..3 { for j in 0..2 { s += g(x[1], i) * (j as f32) } }
    mut v = x[0]
    while small(v) && v > 0.0 { v = v * x[1] }
    Tensor::scalar(s + v)
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 228,
        device: false,
    });
}

#[test]
fn a_composition_and_a_pipeline() {
    check(&Row {
        name: "a_composition_and_a_pipeline",
        files: &[(
            "a_composition_and_a_pipeline.nr",
            r##"// `>>` and `|>` over named functions.
// oracle: loss 6, g0 2, g1 4, weighted 1, 2, 3: 22 % 256 = 22
func sq(v: f32) -> f32 { v * v }
func inc(v: f32) -> f32 { v + 1.0 }
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val h = sq >> inc
    Tensor::scalar(h(x[0]) + (x[1] |> sq))
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 22,
        device: false,
    });
}

#[test]
fn structs_moved_through_consuming_methods() {
    check(&Row {
        name: "structs_moved_through_consuming_methods",
        files: &[(
            "structs_moved_through_consuming_methods.nr",
            r##"// a derived clone, `self` by value, a struct returned and passed on.
// oracle: loss 7, g0 9, g1 2, weighted 1, 2, 3: 31 % 256 = 31
@derive(Clone)
struct P { a: Tensor<f32, [2]>, b: f32 }
impl P {
    func into(self) -> Tensor<f32, [2]> { self.a * self.b }
    func grow(self, k: f32) -> P { P { a: self.a, b: self.b * k } }
}
func both(p: P, q: P) -> f32 { p.into().sum() + q.b }
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val p = P { a: x * 1.0, b: x[0] }
    val q = p.clone()
    Tensor::scalar(both(p.grow(2.0), q))
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 31,
        device: false,
    });
}

#[test]
fn identity_ownership_forms() {
    check(&Row {
        name: "identity_ownership_forms",
        files: &[(
            "identity_ownership_forms.nr",
            r##"// a returned borrow, an owned round trip and a clone, as callees.
// oracle: loss 13, g0 5, g1 9, weighted 1, 2, 3: 50 % 256 = 50
func id(x: &Tensor<f32, [2]>) -> &Tensor<f32, [2]> { x }
func own(x: Tensor<f32, [2]>) -> Tensor<f32, [2]> { x }
func cl(x: &Tensor<f32, [2]>) -> Tensor<f32, [2]> { x.clone() }
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val a = own(x * 2.0)
    val b = cl(x)
    Tensor::scalar((id(x) * &a + &b).sum())
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 50,
        device: false,
    });
}

#[test]
fn traversals_in_branch_arms() {
    check(&Row {
        name: "traversals_in_branch_arms",
        files: &[(
            "traversals_in_branch_arms.nr",
            r##"// an `else if` chain whose arms are a `.map`, a `.zip` and a clone, and a short-circuit condition (C2).
// oracle: loss 13, g0 5, g1 9, weighted 1, 2, 3: 50 % 256 = 50
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val y = if x[0] > 5.0 { x.map(|v| v * 2.0) } else if x[1] > 1.0 { { val d = x * 2.0 
 x.zip(&d, |a, b| a * b) } } else { x.clone() }
    val z = if x[0] < 5.0 && x[1] < 1.0 { x * 9.0 } else { x.clone() }
    Tensor::scalar(y.sum() + z.sum())
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 50,
        device: false,
    });
}

#[test]
fn a_reduce_with_an_active_capture() {
    check(&Row {
        name: "a_reduce_with_an_active_capture",
        files: &[(
            "a_reduce_with_an_active_capture.nr",
            r##"// `.reduce` multiplying in a captured element; x0 x1^3.
// oracle: loss 8, g0 8, g1 12, weighted 1, 2, 3: 60 % 256 = 60
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val k = x[1]
    Tensor::scalar(x.reduce(1.0, |a, v| a * v * k))
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 60,
        device: false,
    });
}

#[test]
fn closures_over_nested_struct_and_array_parameters() {
    check(&Row {
        name: "closures_over_nested_struct_and_array_parameters",
        files: &[(
            "closures_over_nested_struct_and_array_parameters.nr",
            r##"// `.map` closures reading an array and a nested struct of a borrowed parameter (C12).
// oracle: loss 34, g0 10, g1 10, weighted 1, 2, 3: 84 % 256 = 84
struct C { ks: [f32; 2], dd: D }
struct D { t: Tensor<f32, [2]>, z: f32 }
func h(c: &C, x: &Tensor<f32, [2]>) -> f32 { 
    x.map(|v| v * c.ks[1] + c.dd.z).sum() + x.map(|v| v * c.dd.t[1]).sum() }
@grad
func f(x: &Tensor<f32, [2]>, c: &C) -> Tensor<f32, []> {
    val d = &c.dd
    Tensor::scalar(h(c, x) + x.map(|v| v * c.ks[1] + c.dd.z).sum() * d.z)
}
func main() -> i32 {
    mut total = 0
    val c = C { ks: [1.0, 2.0], dd: D { t: [5.0, 6.0], z: 1.0 } }
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x, &c))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    total % 256
}
"##,
        )],
        exit: 84,
        device: false,
    });
}

#[test]
fn a_reshaped_product() {
    check(&Row {
        name: "a_reshaped_product",
        files: &[(
            "a_reshaped_product.nr",
            r##"// a reshape and a matrix product; sum((x m)^2).
// oracle: loss 149, g0 54, g1 122, weighted 1, 2, 3: 623 % 256 = 111
@no_grad
func say(s: string, n: u64) -> f32 { s.len() as f32 + n as f32 }
struct W { m: Tensor<f32, [2, 2]>, s: string }
impl W { func ap(&self, x: &Tensor<f32, [2]>) -> Tensor<f32, [1, 2]> { x.clone().reshape([1, 2]) @ &self.m } }
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val m: Tensor<f32, [2, 2]> = [[1.0, 2.0], [3.0, 4.0]]
    val y = x.clone().reshape([1, 2]) @ &m
    Tensor::scalar((&y * &y).sum())
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 111,
        device: false,
    });
}

#[test]
fn compound_assignment_from_a_clone() {
    check(&Row {
        name: "compound_assignment_from_a_clone",
        files: &[(
            "compound_assignment_from_a_clone.nr",
            r##"// `*=`, `+= &w` and `-=` on a binding cloned from the parameter; 3x.
// oracle: loss 9, g0 3, g1 3, weighted 1, 2, 3: 24 % 256 = 24
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut w = x.clone()
    w *= 2.0
    w += &w
    w -= x
    Tensor::scalar(w.sum())
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 24,
        device: false,
    });
}

#[test]
fn loops_that_run_zero_times() {
    check(&Row {
        name: "loops_that_run_zero_times",
        files: &[(
            "loops_that_run_zero_times.nr",
            r##"// a power loop inside a branch of a callee, at n = 0, 3 and nested.
// oracle: loss 25, g0 0, g1 44, weighted 1, 2, 3: 157 % 256 = 157
func p(v: f32, n: i32) -> f32 {
    mut r: f32 = 1.0
    if n > 0 { for i in 0..n { r = r * v } }
    r
}
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    Tensor::scalar(p(x[0], 0) + p(x[1], 3) + p(p(x[1], 2), 2))
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 157,
        device: false,
    });
}

#[test]
fn a_no_grad_call_returning_a_struct() {
    check(&Row {
        name: "a_no_grad_call_returning_a_struct",
        files: &[(
            "a_no_grad_call_returning_a_struct.nr",
            r##"// a `@no_grad` helper returning a struct of tensors and a string, read by a method argument and a place.
// oracle: loss 16, g0 2, g1 7, weighted 1, 2, 3: 41 % 256 = 41
struct S { a: [Tensor<f32, [2]>; 2], n: string }
@no_grad
func eat(s: S, t: Tensor<f32, [2]>, k: [f32; 2]) -> f32 { s.a[1].sum() + t.sum() + k[1] + s.n.len() as f32 }
@no_grad
func mkp(x: &Tensor<f32, [2]>) -> S { S { a: [x * 2.0, x * 3.0], n: "ab" + "c" } }
func g(x: &Tensor<f32, [2]>, s: &S) -> f32 { (x * &s.a[0]).sum() }
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val s = mkp(x)
    Tensor::scalar(g(x, &s) + s.a[1][0] * x[1])
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 41,
        device: false,
    });
}

#[test]
fn no_grad_copies_of_aggregates() {
    check(&Row {
        name: "no_grad_copies_of_aggregates",
        files: &[(
            "no_grad_copies_of_aggregates.nr",
            r##"// a struct holding tensors and a string, a tensor and an array, all by value to a `@no_grad` call.
// oracle: loss 15, g0 15, g1 0, weighted 1, 2, 3: 45 % 256 = 45
struct S { a: [Tensor<f32, [2]>; 2], n: string }
@no_grad
func eat(s: S, t: Tensor<f32, [2]>, k: [f32; 2]) -> f32 { s.a[1].sum() + t.sum() + k[1] + s.n.len() as f32 }
@grad
func f(x: &Tensor<f32, [2]>, s: S, k: [f32; 2]) -> Tensor<f32, []> {
    val c = eat(s, x.clone(), k)
    Tensor::scalar(c * x[0])
}
func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x, S { a: [[1.0, 1.0], [2.0, 3.0]], n: "ab" + "c" }, [1.0, 4.0]))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 45,
        device: false,
    });
}

#[test]
fn extent_and_type_generic_callees() {
    check(&Row {
        name: "extent_and_type_generic_callees",
        files: &[(
            "extent_and_type_generic_callees.nr",
            r##"// a callee generic over its extent at two sizes, a generic scalar one and a `const`.
// oracle: loss 43, g0 37, g1 36, weighted 1, 2, 3: 225 % 256 = 225
const K: f32 = 3.0
func score<N>(x: &Tensor<f32, [N]>) -> f32 { (x * x).sum() * K }
func pair<T>(v: T, w: T) -> T { v }
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val y: Tensor<f32, [3]> = [x[0], x[1], x[0] * x[1]]
    Tensor::scalar(score(x) + score(&y) + pair(x[0], x[1]))
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 225,
        device: false,
    });
}

#[test]
fn a_cloned_slot_differentiated_twice() {
    check(&Row {
        name: "a_cloned_slot_differentiated_twice",
        files: &[(
            "a_cloned_slot_differentiated_twice.nr",
            r##"// order 2: a loop whose slot starts as a clone; sum(x^3).
// oracle: loss 9, g0 3, g1 12, h00 6, h01 0, h10 0, h11 12, weighted 1, 2, 3, 5, 7, 11, 13: 237 % 256 = 237
@grad(order: 2)
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut cur = x.clone()
    for i in 0..2 { cur = &cur * x }
    Tensor::scalar(cur.sum())
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g, h) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0 + h[0, 0] * 5.0 + h[0, 1] * 7.0 + h[1, 0] * 11.0 + h[1, 1] * 13.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 237,
        device: false,
    });
}

#[test]
fn a_struct_place_and_a_fence_in_a_traversal_twice() {
    check(&Row {
        name: "a_struct_place_and_a_fence_in_a_traversal_twice",
        files: &[(
            "a_struct_place_and_a_fence_in_a_traversal_twice.nr",
            r##"// order 2: a `.map` reading a borrowed struct place and calling a `@no_grad` function.
// oracle: loss 15, g0 6, g1 12, h00 6, h01 0, h10 0, h11 6, weighted 1, 2, 3, 5, 7, 11, 13: 171 % 256 = 171
struct I { k: f32 }
struct O { i: I }
@no_grad
func z(v: f32) -> f32 { v - v }
@grad(order: 2)
func f(x: &Tensor<f32, [2]>, o: &O) -> Tensor<f32, []> {
    val i = &o.i
    Tensor::scalar(x.map(|v| v * v * i.k + z(v)).sum() + x.map(z).sum())
}
func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val o = O { i: I { k: 3.0 } }
    val (l, g, h) = grad(f(&x, &o))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0 + h[0, 0] * 5.0 + h[0, 1] * 7.0 + h[1, 0] * 11.0 + h[1, 1] * 13.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 171,
        device: false,
    });
}

#[test]
fn a_detached_capture_in_a_zip() {
    check(&Row {
        name: "a_detached_capture_in_a_zip",
        files: &[(
            "a_detached_capture_in_a_zip.nr",
            r##"// a detached copy as the second operand and as a capture.
// oracle: loss 7, g0 1, g1 2, weighted 1, 2, 3: 15 % 256 = 15
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val c = x.detach()
    Tensor::scalar(x.zip(&c, |a, b| a * b + c[0]).sum())
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 15,
        device: false,
    });
}

#[test]
fn a_borrow_chosen_by_a_branch() {
    check(&Row {
        name: "a_borrow_chosen_by_a_branch",
        files: &[(
            "a_borrow_chosen_by_a_branch.nr",
            r##"// an `if` choosing between two borrows, one of a temporary, and a loop that may reassign it.
// oracle: loss 20, g0 8, g1 16, weighted 1, 2, 3: 84 % 256 = 84
func big(a: &Tensor<f32, [2]>, b: &Tensor<f32, [2]>) -> f32 {
    val c = if a.sum() > b.sum() { a } else { b }
    mut d = c
    while d.sum() < 0.0 { d = a }
    (c * d).sum()
}
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> { Tensor::scalar(big(x, &(x * 2.0))) }

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 84,
        device: false,
    });
}

#[test]
fn closures_reading_wrt_fields() {
    check(&Row {
        name: "closures_reading_wrt_fields",
        files: &[(
            "closures_reading_wrt_fields.nr",
            r##"// closures reading a `wrt:` field, called directly and through a helper.
// oracle: loss 9, g0 5, g1 2, weighted 1, 2, 3: 25 % 256 = 25
struct M { export k: Tensor<f32, [2]>, c: f32 }
func app(g: (f32) -> f32, v: f32) -> f32 { g(v) }
impl M {
    @grad(wrt: [self.k])
    func loss(&self) -> Tensor<f32, []> {
        val g = |v: f32| v * self.k[1]
        Tensor::scalar(app(|v| v * self.k[0], 5.0) + g(2.0))
    }
}
func main() -> i32 {
    mut total = 0
    mut m = M { k: [1.0, 2.0], c: 2.0 }
    val (l, g) = grad(m.loss())
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    total % 256
}
"##,
        )],
        exit: 25,
        device: false,
    });
}

#[test]
fn wrt_elements_of_an_array_of_layers() {
    check(&Row {
        name: "wrt_elements_of_an_array_of_layers",
        files: &[(
            "wrt_elements_of_an_array_of_layers.nr",
            r##"// a method chaining two layers of an array, each layer listed by a `wrt:` of its own.
// oracle: loss 11, a0 3, a1 4, b0 1, b1 2, weighted 1, 2, 3, 5, 7: 48 % 256 = 48
struct L { export w: Tensor<f32, [2]>, name: string }
impl L { func forward(&self, x: &Tensor<f32, [2]>) -> Tensor<f32, [2]> { x * &self.w } }
struct M { export ls: [L; 2] }
impl M {
    func fwd(&self, x: &Tensor<f32, [2]>) -> Tensor<f32, [2]> { self.ls[1].forward(&self.ls[0].forward(x)) }
    @grad(wrt: [self.ls[0].w])
    func loss(&self, x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
        val y = self.fwd(x)
        val s = y.map(|v| v * 1.0).sum()
        Tensor::scalar(s)
    }
    @grad(wrt: [self.ls[1].w])
    func again(&self, x: &Tensor<f32, [2]>) -> Tensor<f32, []> { self.loss(x) }
}
func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut m = M { ls: [L { w: [1.0, 2.0], name: "a" + "b" }, L { w: [3.0, 4.0], name: "b" }] }
    val x: Tensor<f32, [2]> = [1.0, 1.0]
    val (l, a) = grad(m.loss(&x))
    val (_, b) = grad(m.again(&x))
    total = (l.item() + a[0] * 2.0 + a[1] * 3.0 + b[0] * 5.0 + b[1] * 7.0) as i32
    }
    total % 256
}
"##,
        )],
        exit: 48,
        device: false,
    });
}

#[test]
fn an_imported_method_and_recursion() {
    check(&Row {
        name: "an_imported_method_and_recursion",
        files: &[
            (
                "an_imported_method_and_recursion.nr",
                r##"// a method and a recursive function of another module, whose private helper shares a local name (C11).
// oracle: loss 7, g0 5, g1 2, weighted 1, 2, 3: 23 % 256 = 23
import lib6::{Lay, pw}
func inner(x: &Tensor<f32, [2]>) -> f32 { x.sum() * 100.0 }
@grad
func f(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val l = Lay { k: 2.0 }
    Tensor::scalar(pw(x[0], 3) + l.go(x) + inner(x) * 0.0)
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val (l, g) = grad(f(&x))
    total = (l.item() + g[0] * 2.0 + g[1] * 3.0) as i32
    }
    total % 256
}
"##,
            ),
            (
                "lib6.nr",
                r##"export struct Lay { export k: f32 }
impl Lay { func go(&self, x: &Tensor<f32, [2]>) -> f32 { inner(&(x * self.k)) } }
func inner(x: &Tensor<f32, [2]>) -> f32 { x.sum() }
export func pw(v: f32, n: i32) -> f32 { if n == 0 { return 1.0 }
 v * pw(v, n - 1) }
"##,
            ),
        ],
        exit: 23,
        device: false,
    });
}

#[test]
fn upcast_trait_objects_and_bounds() {
    check(&Row {
        name: "upcast_trait_objects_and_bounds",
        files: &[(
            "upcast_trait_objects_and_bounds.nr",
            r##"// supertrait default method through a bound, a closure on a trait object and an upcast.
// oracle: 21
trait Named { func name(&self) -> string
  func len2(&self) -> u64 { self.name().len() } }
trait Ent: Named { func id(&self) -> u64 }
struct A { n: string, i: u64 }
impl Named for A { func name(&self) -> string { self.n.clone() } }
impl Ent for A { func id(&self) -> u64 { self.i } }
func up(e: &dyn Ent) -> &dyn Named { e }
func st<T: Ent>(t: &T) -> u64 { t.len2() + t.id() }
func main() -> i32 {
    mut t: u64 = 0
    for r in 0..10 {
        val a = A { n: "ab" + "c", i: 4 }
        val e: &dyn Ent = &a
        val f = |z: &dyn Ent| up(z).len2() + z.id()
        t += st(&a) + f(e) + (up(e).name().len() + e.id())
    }
    (t / 10) as i32
}
"##,
        )],
        exit: 21,
        device: false,
    });
}

#[test]
fn stepped_and_reversed_string_walks() {
    check(&Row {
        name: "stepped_and_reversed_string_walks",
        files: &[(
            "stepped_and_reversed_string_walks.nr",
            r##"// `.step`, `.rev` with a `break` over owned strings, nested interpolation, a value from `loop`.
// oracle: 16
func mk() -> Vec<string> { mut v: Vec<string> = Vec::new()
  v.push("a" + "") 
  v.push("b" + "b")
  v.push("c" + "cc")
  v.push("d" + "ddd")
  v }
func main() -> i32 {
    mut t: u64 = 0
    for r in 0..10 {
        val v = mk()
        for w in v.iter().step(2) { t += w.len() }
        mut out = "" + ""
        for w in v.rev() { if w.len() == 2 { break }
            out = out + "{if w.len() > 3 { "x{w}" } else { w.clone() }}" }
        t += out.len()
        val d = loop { val q = mk()
           for s in q { if s.len() == 3 { break } }
           break mk().len() }
        t += d
    }
    (t / 10) as i32
}
"##,
        )],
        exit: 16,
        device: false,
    });
}

#[test]
fn a_drop_enum_displaced_and_moved() {
    check(&Row {
        name: "a_drop_enum_displaced_and_moved",
        files: &[(
            "a_drop_enum_displaced_and_moved.nr",
            r##"// an enum with `Drop` in an `Option` field, displaced by an element store and a field store, moved by a closure and a call.
// oracle: 107
struct Cn { n: i32 }
enum H { A(i32), B }
impl Drop for H { func drop(&mut self) { println("d") } }
struct Hold { h: Option<H>, s: string }
func take(h: Hold) -> i32 { match &h.h { Option::Some(H::A(s)) => s, Option::Some(H::B) => 100, Option::None => 1000 } }
func main() -> i32 {
    val a = Hold { h: Option::Some(H::A(3)), s: "q" + "" }
    val f = || take(a)
    mut v: Vec<Hold> = Vec::new()
    v.push(Hold { h: Option::Some(H::B), s: "k" + "k" })
    v.push(Hold { h: Option::None, s: "k" + "k" })
    v[1].h = Option::Some(H::A(4))
    v[0] = Hold { h: Option::None, s: "z" + "" }
    val n = f() + take(v.pop() ?? Hold { h: Option::None, s: "" + "" })
    n + take(Hold { h: Option::Some(H::B), s: "" + "w" })
}
"##,
        )],
        exit: 107,
        device: false,
    });
}

#[test]
fn shadowed_destructuring_of_owners() {
    check(&Row {
        name: "shadowed_destructuring_of_owners",
        files: &[(
            "shadowed_destructuring_of_owners.nr",
            r##"// `val ... else`, a struct pattern and nested blocks each shadowing the owner they read.
// oracle: 17
struct P { a: string, b: Vec<i32> }
func g(i: i32) -> Option<P> { if i > 0 { mut b: Vec<i32> = Vec::new()
   b.push(i)
   Option::Some(P { a: "n{i}" + "!", b: b }) } else { Option::None } }
func h(i: i32) -> i32 {
    val p = g(i)
    val Option::Some(p) = p else { return 7 }
    val P { a, b: b } = p
    val a = &a
    val b = { val b = b
       b[0] + a.len() as i32 }
    { val a = b
      a + b }
}
func main() -> i32 { mut t = 0
  for r in 0..10 { t += h(2) + h(0) }
  t / 10 }
"##,
        )],
        exit: 17,
        device: false,
    });
}

#[test]
fn operator_bound_over_an_array_extent() {
    check(&Row {
        name: "operator_bound_over_an_array_extent",
        files: &[(
            "operator_bound_over_an_array_extent.nr",
            r##"// an operator bound over `[T; N]` at a derived struct and an integer.
// oracle: 20
func total<T: Add<Output = T> + Copy, N>(xs: [T; N], z: T) -> T { mut a = z
  for x in xs { a = a + x }
  a }
@derive(Copy, Clone, PartialEq, Debug)
struct C { r: i32, i: i32 }
impl Add for C { type Output = C
 func add(self, o: C) -> C { C { r: self.r + o.r, i: self.i + o.i } } }
func main() -> i32 {
    val c = total([C { r: 1, i: 2 }, C { r: 3, i: 4 }], C { r: 0, i: 0 })
    val k = total([1, 2, 3], 10)
    val s = "{c:?}"
    if s.len() == 16 && c == (C { r: 4, i: 6 }) { k + c.r } else { 0 }
}
"##,
        )],
        exit: 20,
        device: false,
    });
}

#[test]
fn operators_on_borrowed_temporaries() {
    check(&Row {
        name: "operators_on_borrowed_temporaries",
        files: &[(
            "operators_on_borrowed_temporaries.nr",
            r##"// `+ &M` and `+= &M` on closures returning owners, and a shadowing block.
// oracle: 16
// closure owning captures in Vec of fn, borrowed temporaries in operator, compound assign, shadow
struct M { v: Vec<i32> }
impl AddAssign<&M> for M { func add_assign(&mut self, o: &M) { for x in &o.v { self.v.push(*x) } } }
impl Add<&M> for M { type Output = M
  func add(self, o: &M) -> M { mut s = self
    s += o
    s } }
func mk(n: i32) -> M { mut v: Vec<i32> = Vec::new()
  for i in 0..n { v.push(i) }
  M { v: v } }
func ap(f: (i32) -> M, n: i32) -> M { f(n) + &f(n) }
func main() -> i32 {
    mut t = 0
    for r in 0..10 {
        val base = mk(2)
        val f = |k: i32| mk(k) + &base
        mut m = ap(f, 1)
        m += &(mk(1) + &mk(1))
        val m = { val m = m
           m + &mk(3) }
        for x in m.v { t += x + 1 }
    }
    t / 10
}
"##,
        )],
        exit: 16,
        device: false,
    });
}

#[test]
fn tensor_slices_from_match_arms() {
    check(&Row {
        name: "tensor_slices_from_match_arms",
        files: &[(
            "tensor_slices_from_match_arms.nr",
            r##"// a row slice, a scaled one and a `break` value as `match` arms, under a closure and an element store.
// oracle: 38
// tensors: closure result, slices in if tails, reduce/any chain, dyn extents generics, in match arms & break values
func pick(k: i32, t: &Tensor<f32, [2, 3]>) -> Tensor<f32, [3]> {
    match k { 0 => t[0, ..], 1 => { val u = t[1, ..]
        u * 2.0 }, _ => loop { break t.sum(axis: 0) } }
}
func main() -> i32 {
    mut s: f32 = 0.0
    for r in 0..10 {
        val t: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        val f = |k: i32| pick(k, &t)
        mut a = f(0)
        a += f(1)
        a = if a.sum() > 0.0 { a + f(2) } else { f(0) }
        a[1] = a[0] * 0.0
        s += a.sum()
    }
    (s / 10.0) as i32
}
"##,
        )],
        exit: 38,
        device: false,
    });
}

#[test]
fn trait_objects_over_an_owning_map() {
    check(&Row {
        name: "trait_objects_over_an_owning_map",
        files: &[(
            "trait_objects_over_an_owning_map.nr",
            r##"// `&dyn` array walking a map from strings to string vectors, one key replaced.
// oracle: 56
// HashMap with owned key/values through trait object and nested closure returns
trait Op { func run(&self, m: &HashMap<string, Vec<string>>) -> u64 }
struct Cnt { key: string }
impl Op for Cnt { func run(&self, m: &HashMap<string, Vec<string>>) -> u64 { match m.get(self.key.clone()) { Option::Some(v) => v.len() + v[0].len(), Option::None => 50 } } }
func main() -> i32 {
    mut t: u64 = 0
    for r in 0..10 {
        mut m: HashMap<string, Vec<string>> = HashMap::new()
        for k in ["a", "bb", "a"] {
            mut v: Vec<string> = Vec::new()
            v.push(k + "x")
            v.push(k + "yy")
            m.insert(k + "", v)
        }
        val a = Cnt { key: "a" + "" }
        val b = Cnt { key: "zz" + "" }
        val ops: [&dyn Op; 2] = [&a, &b]
        for o in ops { t += o.run(&m) }
        t += m.len()
    }
    (t / 10) as i32
}
"##,
        )],
        exit: 56,
        device: false,
    });
}

#[test]
fn an_associated_type_bound_drained() {
    check(&Row {
        name: "an_associated_type_bound_drained",
        files: &[(
            "an_associated_type_bound_drained.nr",
            r##"// `S: Src<Item = string>` drained by `val ... else` in a `loop` with an early return.
// oracle: 26
// generic struct inst + trait assoc type + closures capturing mut + early return x defers
trait Src { type Item
  func nxt(&mut self) -> Option<Self::Item> }
struct Cd { n: i32, log: Vec<string> }
impl Src for Cd { type Item = string
  func nxt(&mut self) -> Option<string> { if self.n == 0 { return Option::None }
    self.n -= 1
    self.log.push("l{self.n}")
    Option::Some("i{self.n}" + "!") } }
func drain<S: Src<Item = string>>(s: &mut S, lim: u64) -> u64 { mut c: u64 = 0
  loop { val Option::Some(x) = s.nxt() else { break }
    if x.len() > 100 { return 0 }
    c += x.len()
    if c > lim { return c * 2 } }
  c }
func main() -> i32 {
  mut t: u64 = 0
  for r in 0..10 { mut s = Cd { n: 3, log: Vec::new() }
    t += drain(&mut s, 100) + s.log.len()
    mut q = Cd { n: 5, log: Vec::new() }
    t += drain(&mut q, 4) + q.log.len() }
  (t / 10) as i32 }
"##,
        )],
        exit: 26,
        device: false,
    });
}

#[test]
fn writes_inside_conditions_and_operands() {
    check(&Row {
        name: "writes_inside_conditions_and_operands",
        files: &[(
            "writes_inside_conditions_and_operands.nr",
            r##"// a block in an `if` condition, a taken and a skipped `&&` operand, an operand, an argument and a value, each writing a binding read later; an early return past a loop, a stepped `.enumerate()`, an `f64` detour.
// oracle, loss + first partial: cond 6 + 2, skipped 9 + 3, taken 30 + 10, operand 9 + 3, argument 36 + 12, value 18 + 6, early 12 + 4, stepped 27 + 9, wide 3 + 2: 201
func g(p: f32, q: f32) -> f32 { p * 10.0 + q }
@grad
func cond(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut i: i32 = 0
    mut y = x * 1.0
    if { i = i + 1
        i > 0 } { y = y * 2.0 }
    Tensor::scalar((y * (i as f32)).sum())
}
@grad
func skipped(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut i: i32 = 0
    mut y = x * 1.0
    if i > 0 && { i = i + 5
        i > 0 } { y = y * 2.0 }
    Tensor::scalar((y * ((i + 3) as f32)).sum())
}
@grad
func taken(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut i: i32 = 0
    mut y = x * 1.0
    if i == 0 && { i = i + 5
        i > 0 } { y = y * 2.0 } else if { i = i + 100
        true } { y = y * 9.0 }
    Tensor::scalar((y * (i as f32)).sum())
}
@grad
func operand(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut a: f32 = 1.0
    val r = a + { a = a * 2.0
        a }
    Tensor::scalar((x * r).sum())
}
@grad
func argument(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut a: f32 = 1.0
    val r = g(a, { a = a * 2.0
        a })
    Tensor::scalar((x * r).sum())
}
@grad
func value(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut y = x * 1.0
    val s = { y = y * 2.0
        3.0f32 }
    Tensor::scalar((y * s).sum())
}
@grad
func early(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut y = x * 1.0
    for i in 0..2 { y = y * 2.0 }
    if y.sum() > 2.0 { return Tensor::scalar(y.sum()) }
    Tensor::scalar((y * 5.0).sum())
}
@grad
func stepped(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut y = x * 0.0
    for (k, i) in (0..5).step(2).enumerate() { y = y + x * ((i as f32) + (k as f32)) }
    Tensor::scalar(y.sum())
}
@grad
func wide(x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val h = x[0] as f64
    Tensor::scalar((h * h) as f32 + x[1])
}
func main() -> i32 {
    mut t: f32 = 0.0
    for r in 0..10 {
        mut a: Tensor<f32, [2]> = [1.0, 2.0]
        val (la, ga) = grad(cond(&a))
        mut b: Tensor<f32, [2]> = [1.0, 2.0]
        val (lb, gb) = grad(skipped(&b))
        mut c: Tensor<f32, [2]> = [1.0, 2.0]
        val (lc, gc) = grad(taken(&c))
        mut d: Tensor<f32, [2]> = [1.0, 2.0]
        val (ld, gd) = grad(operand(&d))
        mut e: Tensor<f32, [2]> = [1.0, 2.0]
        val (le, ge) = grad(argument(&e))
        mut h: Tensor<f32, [2]> = [1.0, 2.0]
        val (lh, gh) = grad(value(&h))
        mut i: Tensor<f32, [2]> = [1.0, 2.0]
        val (li, gi) = grad(early(&i))
        mut j: Tensor<f32, [2]> = [1.0, 2.0]
        val (lj, gj) = grad(stepped(&j))
        mut k: Tensor<f32, [2]> = [1.0, 2.0]
        val (lk, gk) = grad(wide(&k))
        t += la.item() + lb.item() + lc.item() + ld.item() + le.item() + lh.item() + li.item() + lj.item() + lk.item()
        t += ga[0] + gb[0] + gc[0] + gd[0] + ge[0] + gh[0] + gi[0] + gj[0] + gk[0]
    }
    (t / 10.0) as i32
}
"##,
        )],
        exit: 201,
        device: false,
    });
}

/// `&mut` borrows picked by generic functions, a trait bound, a nested tail and a held slot, each then written (C2, C9, C13).
#[test]
fn mutable_borrows_chosen_by_generic_code() {
    forms_over(
        r#"
struct Cell { held: f64, other: f64 }
enum Side { Left, Right }
trait Slot { func slot(&mut self, first: bool) -> &mut f64
  func mul(&mut self, k: f64) { val s = self.slot(true)
    *s = *s * k } }
impl Slot for Cell { func slot(&mut self, first: bool) -> &mut f64 { if first { &mut self.held } else { &mut self.other } } }
func pick<T>(a: &mut T, b: &mut T, first: bool) -> &mut T { if first { a } else { b } }
func times(t: &mut f64, k: f64) { *t = *t * k }
func grow<S: Slot>(s: &mut S, k: f64) { s.mul(k) }
func deep(a: &mut f64, b: &mut f64, n: i32) -> &mut f64 {
    if n > 0 { match n { 1 => { if n == 1 { b } else { a } }, _ => a } } else { a }
}
struct Box2<T> { at: T, k: i32 }
"#,
        "mutable_borrows_chosen_by_generic_code.nr",
        &[
            (
                "generic",
                r#"  mut a = w[0]
  mut b = w[1]
  if true { val r = pick(&mut a, &mut b, n > 1)
    *r = *r * w[2] }
  a * b"#,
            ),
            (
                "generic_struct",
                r#"  mut a = Cell { held: w[0], other: 1.0 }
  mut b = Cell { held: 1.0, other: w[1] }
  if true { val r = pick(&mut a, &mut b, n > 1)
    r.other = r.other * w[2]
    r.held *= 1.0 }
  a.held * b.other * a.other * b.held"#,
            ),
            (
                "generic_array",
                r#"  mut a = [w[0], 1.0]
  mut b = [1.0, w[1]]
  if true { val r = pick(&mut a, &mut b, n > 1)
    r[n] = r[n] * w[2] }
  a[0] * b[1] * a[1] * b[0]"#,
            ),
            (
                "bound",
                r#"  mut c = Cell { held: w[0], other: w[1] }
  grow(&mut c, w[2])
  c.held * c.other"#,
            ),
            (
                "nested_tail",
                r#"  mut a = w[0]
  mut b = w[1]
  if true { val r = deep(&mut a, &mut b, n)
    times(r, w[2]) }
  a * b"#,
            ),
            (
                "twice",
                r#"  mut a = w[0]
  mut b = w[1]
  for i in 1..3 { times(pick(&mut a, &mut b, i == 1), if i == 1 { w[2] } else { 1.0 }) }
  a * b"#,
            ),
            (
                "swap",
                r#"  mut a = w[0]
  mut b = w[1]
  if true {
    val x = &mut a
    val y = &mut b
    val t = *x
    *x = *y
    *y = t * w[2]
  }
  a * b"#,
            ),
            (
                "self_slot",
                r#"  mut c = Cell { held: w[0], other: w[1] }
  if true { val s = c.slot(n > 3)
    *s *= w[2] }
  c.held * c.other"#,
            ),
            (
                "boxed",
                r#"  mut a = w[0]
  mut b = w[1]
  if true { mut h = Box2 { at: &mut a, k: 0 }
    for i in 0..2 { if i == n { h.at = &mut b } }
    *h.at = *h.at * w[2] }
  a * b"#,
            ),
        ],
    );
}

/// bindings that shadow what a borrow or a pattern still names, in every binding form (C5, C6).
#[test]
fn shadows_of_what_is_still_borrowed() {
    forms_over(
        r#"
struct Cell { held: f64, other: f64 }
enum Side { Left, Right }
trait Slot { func slot(&mut self, first: bool) -> &mut f64
  func mul(&mut self, k: f64) { val s = self.slot(true)
    *s = *s * k } }
impl Slot for Cell { func slot(&mut self, first: bool) -> &mut f64 { if first { &mut self.held } else { &mut self.other } } }
func pick<T>(a: &mut T, b: &mut T, first: bool) -> &mut T { if first { a } else { b } }
func times(t: &mut f64, k: f64) { *t = *t * k }
func grow<S: Slot>(s: &mut S, k: f64) { s.mul(k) }
func deep(a: &mut f64, b: &mut f64, n: i32) -> &mut f64 {
    if n > 0 { match n { 1 => { if n == 1 { b } else { a } }, _ => a } } else { a }
}
struct Box2<T> { at: T, k: i32 }
"#,
        "shadows_of_what_is_still_borrowed.nr",
        &[
            (
                "param",
                r#"  val w0 = w[0]
  val w = [w0, w[1], w[2]]
  val w0 = w0 * w[1]
  w0 * w[2]"#,
            ),
            (
                "mutshadow",
                r#"  mut a = w[0]
  if true { val r = &mut a
    val a = w[1]
    *r = *r * a
    { val a = w[2]
      *r *= a } }
  a"#,
            ),
            (
                "armshadow",
                r#"  val a = Option::Some(w[0])
  val b = match a { Option::Some(a) => { val a = a * w[1]
      a }, Option::None => 0.0 }
  b * w[2]"#,
            ),
            (
                "loopshadow",
                r#"  mut t = 1.0
  for i in 0..3 { val t2 = t
    val t = w[i]
    val u = t2 * t
    if i > 9 { return u } }
  for w in w { t = t * w }
  t"#,
            ),
            (
                "letelse",
                r#"  val a = Option::Some(w[0])
  val Option::Some(a) = a else { return 0.0 }
  val b = Option::Some((w[1], w[2]))
  val Option::Some((b, c)) = b else { return 0.0 }
  a * b * c"#,
            ),
            (
                "tuples",
                r#"  val (a, b) = (w[0], w[1])
  val (b, a) = (a, b)
  val (a, b) = (b * a, w[2])
  a * b"#,
            ),
        ],
    );
}

/// element stores read back, swapped and carried through loops and an early return (C3, C6).
#[test]
fn element_stores_read_back() {
    forms_over(
        r#"
struct Cell { held: f64, other: f64 }
enum Side { Left, Right }
trait Slot { func slot(&mut self, first: bool) -> &mut f64
  func mul(&mut self, k: f64) { val s = self.slot(true)
    *s = *s * k } }
impl Slot for Cell { func slot(&mut self, first: bool) -> &mut f64 { if first { &mut self.held } else { &mut self.other } } }
func pick<T>(a: &mut T, b: &mut T, first: bool) -> &mut T { if first { a } else { b } }
func times(t: &mut f64, k: f64) { *t = *t * k }
func grow<S: Slot>(s: &mut S, k: f64) { s.mul(k) }
func deep(a: &mut f64, b: &mut f64, n: i32) -> &mut f64 {
    if n > 0 { match n { 1 => { if n == 1 { b } else { a } }, _ => a } } else { a }
}
struct Box2<T> { at: T, k: i32 }
"#,
        "element_stores_read_back.nr",
        &[
            (
                "swapel",
                r#"  mut xs = [w[0], w[1], w[2]]
  for i in 0..2 { val t = xs[i]
    xs[i] = xs[i + 1]
    xs[i + 1] = t }
  xs[2] * xs[0] * xs[1]"#,
            ),
            (
                "swapt",
                r#"  mut m = w * 1.0
  for i in 0..2 { val t = m[i]
    m[i] = m[i + 1]
    m[i + 1] = t }
  m[2] * m[0] * m[1]"#,
            ),
            (
                "field",
                r#"  mut c = (w * 1.0, 1.0)
  for i in 0..3 { c.1 = c.1 * c.0[i]
    c.0[i] = 1.0 }
  c.1 * c.0[0] * c.0[1]"#,
            ),
            (
                "nested",
                r#"  mut m: Tensor<f64, [3, 3]> = Tensor::ones()
  for i in 0..3 { for j in 0..3 { if j < i { continue }
      m[i, j] = if i == j { w[i] } else { m[i, j - 1] } } }
  m[0, 2] * m[1, 2] * m[2, 2]"#,
            ),
            (
                "whilew",
                r#"  mut m: Tensor<f64, [4]> = Tensor::ones()
  mut i = 0
  while i < 3 { m[i + 1] = m[i] * w[i]
    i += 1 }
  m[3]"#,
            ),
            (
                "double",
                r#"  mut xs = [1.0, 1.0]
  for i in 0..3 { xs[i % 2] *= w[i]
    xs[n] = xs[n] * 1.0 }
  xs[0] * xs[1]"#,
            ),
            (
                "copied",
                r#"  mut m = w * 1.0
  val old = m.clone()
  m[n] = 7.0
  old[0] * old[1] * m[2]"#,
            ),
            (
                "whole",
                r#"  mut m = w * 1.0
  m[0] = m[0] * m[1]
  m = m * 1.0
  m[1] = 1.0
  m[0] * m[1] * m[2]"#,
            ),
            (
                "early",
                r#"  mut m = w * 1.0
  for i in 1..3 { m[0] = m[0] * m[i]
    if i == 2 { return m[0] } }
  m[1]"#,
            ),
        ],
    );
}

/// selections inside loops, joins, folds and captures (C6, C7).
#[test]
fn selections_in_loops_and_captures() {
    forms_over(
        r#"
struct Cell { held: f64, other: f64 }
enum Side { Left, Right }
trait Slot { func slot(&mut self, first: bool) -> &mut f64
  func mul(&mut self, k: f64) { val s = self.slot(true)
    *s = *s * k } }
impl Slot for Cell { func slot(&mut self, first: bool) -> &mut f64 { if first { &mut self.held } else { &mut self.other } } }
func pick<T>(a: &mut T, b: &mut T, first: bool) -> &mut T { if first { a } else { b } }
func times(t: &mut f64, k: f64) { *t = *t * k }
func grow<S: Slot>(s: &mut S, k: f64) { s.mul(k) }
func deep(a: &mut f64, b: &mut f64, n: i32) -> &mut f64 {
    if n > 0 { match n { 1 => { if n == 1 { b } else { a } }, _ => a } } else { a }
}
struct Box2<T> { at: T, k: i32 }
"#,
        "selections_in_loops_and_captures.nr",
        &[
            (
                "sortp",
                r#"  val s = (w * 1.0).sort(descending: true)
  s[0] * s[1] * s[2]"#,
            ),
            (
                "maxs",
                r#"  mut m = w * 1.0
  mut t = 1.0
  for i in 0..3 { t = t * m.max()
    m[m.argmax(axis: 0).item()] = 1.0 }
  t"#,
            ),
            (
                "joined",
                r#"  mut t = 1.0
  val j = Tensor::concat([&(w * 1.0), &(w * 2.0)], axis: 0)
  for i in 0..3 { t *= j[i] }
  t"#,
            ),
            (
                "stacked",
                r#"  val j = Tensor::stack([&(w * 1.0), &(w * 2.0)], axis: 0)
  j[0, 0] * j[0, 1] * j[0, 2]"#,
            ),
            (
                "detach",
                r#"  val d = (w * 1.0).detach()
  val k = d[0] - d[0] + 1.0
  w[0] * w[1] * w[2] * k"#,
            ),
            ("reduce", r#"  (w * 1.0).reduce(1.0, |a, b| a * b)"#),
            (
                "mapcap",
                r#"  val k = w[0]
  val m = w.map(|x| x * k)
  m[1] * w[2]"#,
            ),
        ],
    );
}

/// a closure writing through its `&mut` parameter (C7).
#[test]
fn a_closure_writing_through_its_parameter() {
    forms_over(
        r#"
struct Cell { held: f64, other: f64 }
enum Side { Left, Right }
trait Slot { func slot(&mut self, first: bool) -> &mut f64
  func mul(&mut self, k: f64) { val s = self.slot(true)
    *s = *s * k } }
impl Slot for Cell { func slot(&mut self, first: bool) -> &mut f64 { if first { &mut self.held } else { &mut self.other } } }
func pick<T>(a: &mut T, b: &mut T, first: bool) -> &mut T { if first { a } else { b } }
func times(t: &mut f64, k: f64) { *t = *t * k }
func grow<S: Slot>(s: &mut S, k: f64) { s.mul(k) }
func deep(a: &mut f64, b: &mut f64, n: i32) -> &mut f64 {
    if n > 0 { match n { 1 => { if n == 1 { b } else { a } }, _ => a } } else { a }
}
struct Box2<T> { at: T, k: i32 }
"#,
        "a_closure_writing_through_its_parameter.nr",
        &[(
            "through_param",
            r#"  mut a = w[0]
  val f = |t: &mut f64, x: f64| { *t = *t * x }
  f(&mut a, w[1])
  f(&mut a, w[2])
  a"#,
        )],
    );
}

#[test]
fn outside_values_reached_through_borrows() {
    prints(
        "outside_values_reached_through_borrows.nr",
        r##"// borrows of outside values reached through bounds, generics, `@no_grad` methods, aliases and an `Option` (C5, C9, C13).
enum Layer { Dense(Tensor<f64, [3]>), Scale(f64), Names(Vec<f64>), Nil }
struct Row { k: f64, items: Vec<f64> }
struct Net { a: Tensor<f64, [3]>, b: Tensor<f64, [3]>, rows: Vec<Row>, layers: Vec<Layer> }
trait Pickable { func best(&self, n: i32) -> &Tensor<f64, [3]> }
impl Pickable for Net { func best(&self, n: i32) -> &Tensor<f64, [3]> { val me = self
    if n > 1 { &me.a } else { me.second() } } }
impl Net { func second(&self) -> &Tensor<f64, [3]> { &self.b }
  func me(&self) -> &Net { self }
  @no_grad
  func row(&self, i: i32) -> &Row { val s = self
     &s.rows[i] }
  @no_grad
  func part(&self, n: i32) -> &[f64] { self.rows[n].items.slice(0..2) } }
func choose<P: Pickable>(p: &P, n: i32) -> &Tensor<f64, [3]> { p.best(n) }
func either<T>(a: &T, b: &T, first: bool) -> &T { if first { a } else { b } }
@no_grad
func lend(n: &Net, i: i32) -> &Layer { &n.layers[i] }
@no_grad
func largest(rows: &Vec<Row>) -> &Row { mut b = &rows[0]
  for r in rows { if r.k > b.k { b = r } }
  b }
func net() -> Net {
  mut rows: Vec<Row> = Vec::new()
  mut i0: Vec<f64> = Vec::new()
  i0.push(7.0)
  i0.push(8.0)
  mut i1: Vec<f64> = Vec::new()
  i1.push(2.0)
  i1.push(0.5)
  rows.push(Row { k: 1.0, items: i0 })
  rows.push(Row { k: 9.0, items: i1 })
  mut ls: Vec<Layer> = Vec::new()
  ls.push(Layer::Scale(2.0))
  ls.push(Layer::Dense([1.0, 1.0, 0.5]))
  mut v: Vec<f64> = Vec::new()
  v.push(1.0)
  ls.push(Layer::Names(v))
  Net { a: [9.0, 9.0, 9.0], b: [1.0, 1.0, 1.0], rows: rows, layers: ls }
}

@grad(wrt: [w])
func bound(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  val t = choose(d, n)
  w[0] * w[1] * w[2] * t[0]
}
@checkpoint
func bound_b(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  val t = choose(d, n)
  w[0] * w[1] * w[2] * t[0]
}
@grad(order: 2, wrt: [w])
func bound_2(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 { bound_b(w, d, n) }

@grad(wrt: [w])
func gen(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  val t = either(&d.a, &d.b, n > 1)
  (w * t)[0] * w[1] * w[2]
}
@checkpoint
func gen_b(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  val t = either(&d.a, &d.b, n > 1)
  (w * t)[0] * w[1] * w[2]
}
@grad(order: 2, wrt: [w])
func gen_2(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 { gen_b(w, d, n) }

@grad(wrt: [w])
func looped(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  mut t = &d.a
  for i in 0..3 { if i == n { t = &d.b } }
  mut p = 1.0
  for i in 0..3 { p *= w[i] * t[i] }
  p
}
@checkpoint
func looped_b(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  mut t = &d.a
  for i in 0..3 { if i == n { t = &d.b } }
  mut p = 1.0
  for i in 0..3 { p *= w[i] * t[i] }
  p
}
@grad(order: 2, wrt: [w])
func looped_2(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 { looped_b(w, d, n) }

@grad(wrt: [w])
func through_me(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  val m = d.me()
  val t = if n > 1 { &m.a } else { m.me().second() }
  (t * w)[0] * w[1] * w[2]
}
@checkpoint
func through_me_b(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  val m = d.me()
  val t = if n > 1 { &m.a } else { m.me().second() }
  (t * w)[0] * w[1] * w[2]
}
@grad(order: 2, wrt: [w])
func through_me_2(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 { through_me_b(w, d, n) }

@grad(wrt: [w])
func rowed(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  val r = d.row(n)
  w[0] * w[1] * w[2] * r.items[0] * r.items[1]
}
@checkpoint
func rowed_b(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  val r = d.row(n)
  w[0] * w[1] * w[2] * r.items[0] * r.items[1]
}
@grad(order: 2, wrt: [w])
func rowed_2(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 { rowed_b(w, d, n) }

@grad(wrt: [w])
func sliced(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  mut p = w[0] * w[1] * w[2]
  for x in d.part(n) { p *= *x }
  p
}
@checkpoint
func sliced_b(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  mut p = w[0] * w[1] * w[2]
  for x in d.part(n) { p *= *x }
  p
}
@grad(order: 2, wrt: [w])
func sliced_2(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 { sliced_b(w, d, n) }

@grad(wrt: [w])
func large(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  val r = largest(&d.rows)
  match r.items.slice(0..2) { [a, ..rest] => w[0] * a * w[1] * rest[0] * w[2], _ => 0.0 }
}
@checkpoint
func large_b(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  val r = largest(&d.rows)
  match r.items.slice(0..2) { [a, ..rest] => w[0] * a * w[1] * rest[0] * w[2], _ => 0.0 }
}
@grad(order: 2, wrt: [w])
func large_2(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 { large_b(w, d, n) }

@grad(wrt: [w])
func lent(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  mut p = w[0]
  for i in 0..3 { match lend(d, i) {
      Layer::Scale(k) => { p = p * k * w[1] },
      Layer::Dense(_) => { p = p * w[2] * 0.5 },
      _ => {} } }
  p
}
@checkpoint
func lent_b(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  mut p = w[0]
  for i in 0..3 { match lend(d, i) {
      Layer::Scale(k) => { p = p * k * w[1] },
      Layer::Dense(_) => { p = p * w[2] * 0.5 },
      _ => {} } }
  p
}
@grad(order: 2, wrt: [w])
func lent_2(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 { lent_b(w, d, n) }

@grad(wrt: [w])
func walked(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  mut p = w[0]
  for l in &d.layers { p = match l { Layer::Scale(k) => p * k * w[1], Layer::Dense(_) => { val q = w[2] * 0.5
      p * q }, _ => p } }
  p
}
@checkpoint
func walked_b(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  mut p = w[0]
  for l in &d.layers { p = match l { Layer::Scale(k) => p * k * w[1], Layer::Dense(_) => { val q = w[2] * 0.5
      p * q }, _ => p } }
  p
}
@grad(order: 2, wrt: [w])
func walked_2(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 { walked_b(w, d, n) }

@grad(wrt: [w])
func optional(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  mut held: Option<&Tensor<f64, [3]>> = Option::None
  for i in 0..3 { if i == n { held = Option::Some(&d.b) } }
  match held { Option::Some(t) => w[0] * w[1] * w[2] * t[2], Option::None => w[0] }
}
@checkpoint
func optional_b(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 {
  mut held: Option<&Tensor<f64, [3]>> = Option::None
  for i in 0..3 { if i == n { held = Option::Some(&d.b) } }
  match held { Option::Some(t) => w[0] * w[1] * w[2] * t[2], Option::None => w[0] }
}
@grad(order: 2, wrt: [w])
func optional_2(w: &Tensor<f64, [3]>, d: &Net, n: i32) -> f64 { optional_b(w, d, n) }
func main() -> i32 {
 val d = net()
 for r in 0..3 {
 val w: Tensor<f64, [3]> = [2.0, 3.0, 5.0]
  val p0 = bound(&w, &d, 1)
  val (l0, g0) = grad(bound(&w, &d, 1))
  val (m0, k0, h0) = grad(bound_2(&w, &d, 1))
  if r == 2 { println("bound {p0} {l0}: {g0[0]} {g0[1]} {g0[2]} | {m0}: {k0[0]} {k0[1]} {k0[2]} {h0[0, 1]} {h0[1, 2]} {h0[2, 2]}") }
  val p1 = gen(&w, &d, 1)
  val (l1, g1) = grad(gen(&w, &d, 1))
  val (m1, k1, h1) = grad(gen_2(&w, &d, 1))
  if r == 2 { println("gen {p1} {l1}: {g1[0]} {g1[1]} {g1[2]} | {m1}: {k1[0]} {k1[1]} {k1[2]} {h1[0, 1]} {h1[1, 2]} {h1[2, 2]}") }
  val p2 = looped(&w, &d, 1)
  val (l2, g2) = grad(looped(&w, &d, 1))
  val (m2, k2, h2) = grad(looped_2(&w, &d, 1))
  if r == 2 { println("looped {p2} {l2}: {g2[0]} {g2[1]} {g2[2]} | {m2}: {k2[0]} {k2[1]} {k2[2]} {h2[0, 1]} {h2[1, 2]} {h2[2, 2]}") }
  val p3 = through_me(&w, &d, 1)
  val (l3, g3) = grad(through_me(&w, &d, 1))
  val (m3, k3, h3) = grad(through_me_2(&w, &d, 1))
  if r == 2 { println("through_me {p3} {l3}: {g3[0]} {g3[1]} {g3[2]} | {m3}: {k3[0]} {k3[1]} {k3[2]} {h3[0, 1]} {h3[1, 2]} {h3[2, 2]}") }
  val p4 = rowed(&w, &d, 1)
  val (l4, g4) = grad(rowed(&w, &d, 1))
  val (m4, k4, h4) = grad(rowed_2(&w, &d, 1))
  if r == 2 { println("rowed {p4} {l4}: {g4[0]} {g4[1]} {g4[2]} | {m4}: {k4[0]} {k4[1]} {k4[2]} {h4[0, 1]} {h4[1, 2]} {h4[2, 2]}") }
  val p5 = sliced(&w, &d, 1)
  val (l5, g5) = grad(sliced(&w, &d, 1))
  val (m5, k5, h5) = grad(sliced_2(&w, &d, 1))
  if r == 2 { println("sliced {p5} {l5}: {g5[0]} {g5[1]} {g5[2]} | {m5}: {k5[0]} {k5[1]} {k5[2]} {h5[0, 1]} {h5[1, 2]} {h5[2, 2]}") }
  val p6 = large(&w, &d, 1)
  val (l6, g6) = grad(large(&w, &d, 1))
  val (m6, k6, h6) = grad(large_2(&w, &d, 1))
  if r == 2 { println("large {p6} {l6}: {g6[0]} {g6[1]} {g6[2]} | {m6}: {k6[0]} {k6[1]} {k6[2]} {h6[0, 1]} {h6[1, 2]} {h6[2, 2]}") }
  val p7 = lent(&w, &d, 1)
  val (l7, g7) = grad(lent(&w, &d, 1))
  val (m7, k7, h7) = grad(lent_2(&w, &d, 1))
  if r == 2 { println("lent {p7} {l7}: {g7[0]} {g7[1]} {g7[2]} | {m7}: {k7[0]} {k7[1]} {k7[2]} {h7[0, 1]} {h7[1, 2]} {h7[2, 2]}") }
  val p8 = walked(&w, &d, 1)
  val (l8, g8) = grad(walked(&w, &d, 1))
  val (m8, k8, h8) = grad(walked_2(&w, &d, 1))
  if r == 2 { println("walked {p8} {l8}: {g8[0]} {g8[1]} {g8[2]} | {m8}: {k8[0]} {k8[1]} {k8[2]} {h8[0, 1]} {h8[1, 2]} {h8[2, 2]}") }
  val p9 = optional(&w, &d, 1)
  val (l9, g9) = grad(optional(&w, &d, 1))
  val (m9, k9, h9) = grad(optional_2(&w, &d, 1))
  if r == 2 { println("optional {p9} {l9}: {g9[0]} {g9[1]} {g9[2]} | {m9}: {k9[0]} {k9[1]} {k9[2]} {h9[0, 1]} {h9[1, 2]} {h9[2, 2]}") }
 }
 0
}
"##,
        r##"bound 30.0 30.0: 15.0 10.0 6.0 | 30.0: 15.0 10.0 6.0 5.0 2.0 0.0
gen 30.0 30.0: 15.0 10.0 6.0 | 30.0: 15.0 10.0 6.0 5.0 2.0 0.0
looped 30.0 30.0: 15.0 10.0 6.0 | 30.0: 15.0 10.0 6.0 5.0 2.0 0.0
through_me 30.0 30.0: 15.0 10.0 6.0 | 30.0: 15.0 10.0 6.0 5.0 2.0 0.0
rowed 30.0 30.0: 15.0 10.0 6.0 | 30.0: 15.0 10.0 6.0 5.0 2.0 0.0
sliced 30.0 30.0: 15.0 10.0 6.0 | 30.0: 15.0 10.0 6.0 5.0 2.0 0.0
large 30.0 30.0: 15.0 10.0 6.0 | 30.0: 15.0 10.0 6.0 5.0 2.0 0.0
lent 30.0 30.0: 15.0 10.0 6.0 | 30.0: 15.0 10.0 6.0 5.0 2.0 0.0
walked 30.0 30.0: 15.0 10.0 6.0 | 30.0: 15.0 10.0 6.0 5.0 2.0 0.0
optional 30.0 30.0: 15.0 10.0 6.0 | 30.0: 15.0 10.0 6.0 5.0 2.0 0.0
"##,
    );
}

/// `@checkpoint` on mutual recursion, value loops, a `&mut` argument and a chained `&mut self` method (C3, C6).
#[test]
fn checkpoints_over_every_exit() {
    forms_over(
        r#"
@checkpoint
func even(n: i32, t: f64, w: &Tensor<f64, [3]>) -> f64 { if n == 3 { return t }
  odd(n + 1, t * w[n], w) }
func odd(n: i32, t: f64, w: &Tensor<f64, [3]>) -> f64 { if n == 3 { return t }
  even(n + 1, t * w[n], w) }
@checkpoint
func search(w: &Tensor<f64, [3]>, lim: f64) -> f64 { mut t = 1.0
  mut i = 0
  val r = loop { t = t * w[i]
    i += 1
    if t > lim { break t } }
  r }
@checkpoint
func store(w: &Tensor<f64, [3]>) -> Tensor<f64, [4]> { mut m: Tensor<f64, [4]> = Tensor::ones()
  for i in 0..3 { m[i + 1] = m[i] * w[i] }
  m }
@checkpoint
func bump(t: &mut f64, w: &Tensor<f64, [3]>) { for x in w { *t = *t * x } }
struct Acc { t: f64, n: i32 }
impl Acc { @checkpoint
  func feed(&mut self, x: f64) { self.t *= x
    self.n += 1 }
  func feed2(&mut self, x: f64) -> &mut Acc { self.t *= x
    self } }
"#,
        "checkpoints_over_every_exit.nr",
        &[
            ("mutual", r#"  even(0, 1.0, w)"#),
            ("breaks", r#"  search(w, 20.0)"#),
            ("stored", r#"  store(w)[3]"#),
            (
                "muts",
                r#"  mut t = 1.0
  bump(&mut t, w)
  t"#,
            ),
            (
                "meth",
                r#"  mut a = Acc { t: 1.0, n: 0 }
  for x in w { a.feed(*x) }
  a.t * (a.n as f64) / 3.0"#,
            ),
            (
                "chain",
                r#"  mut a = Acc { t: 1.0, n: 0 }
  a.feed2(w[0]).feed2(w[1]).feed2(w[2])
  a.t"#,
            ),
            (
                "nestedloops",
                r#"  mut t = 1.0
  for i in 0..3 { for j in 0..3 { if j != i { continue }
      t *= w[j]
      break } }
  t"#,
            ),
            (
                "pooled",
                r#"  mut t = 1.0
  for i in 0..3 { val m = w * 1.0
    t = t * m[i] }
  t"#,
            ),
            (
                "chain2",
                r#"  mut a = Acc { t: 1.0, n: 0 }
  for i in 0..3 { a.feed2(w[i]).feed2(1.0) }
  a.t"#,
            ),
        ],
    );
}

#[test]
fn grad_in_every_position() {
    prints(
        "grad_in_every_position.nr",
        r##"// `grad` in a tail, a nested tail, a `return`, a closure, a `break`, a collection, a trait object and generic code (C1 to C9, C13).
struct Fit<T> { l: f64, g: T }
trait Loss { func run(&self, w: &Tensor<f64, [3]>) -> (f64, Tensor<f64, [3]>) }
struct Plain { k: f64 }
impl Loss for Plain { func run(&self, w: &Tensor<f64, [3]>) -> (f64, Tensor<f64, [3]>) { grad(loss(w, self.k)) } }
func tail(w: &Tensor<f64, [3]>) -> (f64, Tensor<f64, [3]>) { grad(loss(w, 1.0)) }
func early(w: &Tensor<f64, [3]>, n: i32) -> (f64, Tensor<f64, [3]>) { if n > 0 { return grad(loss(w, 1.0)) }
  grad(loss(w, 2.0)) }
func nest(w: &Tensor<f64, [3]>, n: i32) -> (f64, Tensor<f64, [3]>) { if n > 0 { match n { 1 => grad(loss(w, 1.0)), _ => grad(loss(w, 3.0)) } } else { grad(loss(w, 2.0)) } }
func gen<L: Loss>(l: &L, w: &Tensor<f64, [3]>) -> (f64, Tensor<f64, [3]>) { l.run(w) }
func dy(l: &dyn Loss, w: &Tensor<f64, [3]>) -> (f64, Tensor<f64, [3]>) { l.run(w) }
func wide<N>(w: &Tensor<f64, [N]>) -> (f64, Tensor<f64, [N]>) { grad(prod(w)) }
func show(r: (f64, Tensor<f64, [3]>), on: bool) { val (l, g) = r
  if on { println("{l as i32} {g[0] as i32} {g[1] as i32} {g[2] as i32}") } }
@grad(wrt: [w])
func prod<N>(w: &Tensor<f64, [N]>) -> f64 { mut p = 1.0
  for x in w { p *= x }
  p }
func main() -> i32 {
  for r in 0..4 { val on = r == 3
    val w: Tensor<f64, [3]> = [2.0, 3.0, 5.0]
    show(tail(&w), on)
    show(early(&w, 1), on)
    show(nest(&w, 1), on)
    show(gen(&Plain { k: 1.0 }, &w), on)
    show(dy(&Plain { k: 1.0 }, &w), on)
    show(wide(&w), on)
    val f = || grad(loss(&w, 1.0))
    show(f(), on)
    mut i = 0
    val b = loop { i += 1
      if i == 3 { break grad(loss(&w, 1.0)) } }
    show(b, on)
    mut v: Vec<(f64, Tensor<f64, [3]>)> = Vec::new()
    v.push(grad(loss(&w, 7.0)))
    v[0] = grad(loss(&w, 1.0))
    val fit = Fit { l: v[0].0, g: v[0].1.clone() }
    show((fit.l, fit.g), on)
    val o: Option<(f64, Tensor<f64, [3]>)> = if r > 9 { Option::None } else { Option::Some(grad(loss(&w, 1.0))) }
    match o { Option::Some(p) => show(p, on), Option::None => {} }
  }
  0
}
@grad(wrt: [w])
func loss(w: &Tensor<f64, [3]>, k: f64) -> f64 { w[0] * w[1] * w[2] * k }
"##,
        r##"30 15 10 6
30 15 10 6
30 15 10 6
30 15 10 6
30 15 10 6
30 15 10 6
30 15 10 6
30 15 10 6
30 15 10 6
30 15 10 6
"##,
    );
}

#[test]
fn a_bare_self_in_every_position() {
    prints(
        "a_bare_self_in_every_position.nr",
        r##"// a bare `self` in a closure, a holder, a collection, a `break`, a default trait method and chains (C6, C7, C8, C13).
struct D { v: Vec<string>, n: i32 }
struct H<'a> { r: &'a D, k: i32 }
enum E { A(string), B(i32) }
trait Look {
  func num(&self) -> i32
  func me(&self) -> &Self { self }
  func via(&self) -> i32 { val s = self
    s.me().num() }
}
impl Look for D { func num(&self) -> i32 { self.n + self.v.len() as i32 } }
func ask<T: Look>(t: &T) -> i32 { t.me().num() }
trait Num { func nn(&self) -> i32 }
impl Num for D { func nn(&self) -> i32 { val s = self
  ask(s) } }
func dy(t: &dyn Num) -> i32 { t.nn() }
func first(d: &D) -> &string { &d.v[0] }
impl D {
  func tail(&self) -> i32 { val h = H { r: self, k: 0 }
    h.r.num() + h.k }
  func clos(&self) -> i32 { val f = || self
    val g = |d: &D| d.num()
    g(f()) }
  func coll(&self) -> i32 { mut v: Vec<&D> = Vec::new()
    v.push(self)
    v.push(self)
    val o = Option::Some(self)
    val Option::Some(x) = o else { return 0 }
    (v[0].num() + v[1].num() + x.num()) / 3 }
  func brk(&self) -> i32 { mut i = 0
    val r = loop { i += 1
      if i == 3 { break self } }
    r.num() }
  func asdyn(&self) -> i32 { dy(self) }
  func gen(&self) -> i32 { ask(self) }
  func name(&self) -> &string { val d = self
    if d.n > 3 { first(d) } else { first(self) } }
  func add(&mut self, k: i32) -> &mut D { self.n += k
    self }
  func add2(&mut self, k: i32) -> &mut D { val m = self
    m.n += k
    m }
  func push(&mut self, s: string) -> &mut D { self.v.push(s)
    return self }
  func addloop(&mut self) { for i in 0..2 { bump(self) } }
  func inner(&mut self) { { val s = self
       s.n += 1 }
    self.n += 1 }
  func swapv(&mut self) { val s = self
    s.v[0] = s.v[1].clone()
    s.v = { mut w: Vec<string> = Vec::new()
      w.push(s.v[0] + "!")
      w.push("b" + "")
      w } }
}
func bump(d: &mut D) { d.n = d.n + 1 }
impl E {
  func size(&self) -> i32 { match self { E::A(_) => 4, E::B(n) => n + 0 } }
  func size2(&self) -> i32 { val e = self
    match e { E::A(_) => { val t = e
        t.size() }, E::B(n) => n + 0 } }
  func size3(&self) -> i32 { if val E::B(n) = self { n + 0 } else { self.size() } }
  func me(&self) -> &E { match self { E::A(_) => self, _ => { self } } }
}
func mk() -> D { mut v: Vec<string> = Vec::new()
  v.push("ab" + "c")
  v.push("de" + "f")
  D { v: v, n: 9 } }
func main() -> i32 {
  for r in 0..10 {
    val d = mk()
    if r == 9 { println("{d.tail()} {d.clos()} {d.coll()} {d.brk()} {d.asdyn()} {d.gen()} {d.via()}") }
    mut a = mk()
    a.n = 0
    a.add(1).add(6)
    mut b = mk()
    b.n = 0
    b.add2(1).add2(6)
    mut c = mk()
    c.n = 3
    c.addloop()
    c.inner()
    mut e = mk()
    e.n = 5
    e.push("z" + "").push("y" + "")
    mut f = mk()
    f.n = 3
    f.add(1).add2(1).push("q" + "").add(2)
    if r == 9 { println("{a.n} {b.n} {c.n} {e.n + e.v.len() as i32 - 2} {f.n}") }
    a.swapv()
    b.swapv()
    b.me().me()
    if r == 9 { println("{a.v[0].len() + a.v.len() * 4} {b.v[0].len() + b.v.len() * 4} {a.name().len() + 8}") }
    val x = E::A("qw" + "er")
    if r == 9 { println("{x.size()} {x.size2()} {x.size3()} {x.me().me().size()}") }
  }
  0
}
"##,
        r##"11 11 11 11 11 11 11
7 7 7 7 7
12 12 12
4 4 4 4
"##,
    );
}

#[test]
fn a_bare_self_in_gradient_methods() {
    prints(
        "a_bare_self_in_gradient_methods.nr",
        r##"// a bare `self` in `@grad` methods, generic and newtype impls and comparisons (C9, C12).
@derive(PartialEq, Clone)
struct Nm { s: string, n: i32 }
impl Nm { func eq2(&self, o: &Nm) -> bool { self == o }
  func eq3(&self, o: &Nm) -> bool { val a = self
    a == o }
  func ne2(&self, o: &Nm) -> bool { !(self == o) }
  func eq4(&self, o: &Nm) -> bool { o == self && *self == *o } }
newtype Meters = Vec<i32>
impl Meters { func sum(&self) -> i32 { mut t = 0
    val m = self
    for x in &m.0 { t += *x }
    t }
  func me(&self) -> &Meters { self }
  func add(&mut self, x: i32) -> &mut Meters { self.0.push(x)
    self } }
struct G<T, N> { xs: [T; N], k: T }
impl<T: Numeric, N> G<T, N> { func me(&self) -> &G<T, N> { self }
  func total(&self) -> T { val s = self.me()
    mut t = s.k
    for x in &s.xs { t = t + *x }
    t } }
struct Net { export w: Tensor<f64, [3]>, c: f64 }
func prod(n: &Net) -> f64 { n.w[0] * n.w[1] * n.w[2] * n.c }
impl Net {
  @grad(wrt: [self.w])
  func a(&self, k: f64) -> f64 { val s = self
    s.w[0] * self.w[1] * s.w[2] * k }
  @grad(wrt: [self.w])
  func b(&self, k: f64) -> f64 { prod(self) * k }
  @grad(wrt: [self.w])
  func c2(&self, k: f64) -> f64 { self.me().inner(k) }
  @grad(wrt: [self.w])
  func d(&self, k: f64) -> f64 { mut t = k
    mut s = self
    for i in 0..3 { s = s.me()
      t = t * s.w[i] }
    t }
  func me(&self) -> &Net { self }
  func inner(&self, k: f64) -> f64 { val f = |i: i32| self.w[i]
    f(0) * f(1) * f(2) * k }
}
func main() -> i32 {
  for r in 0..10 {
    val a = Nm { s: "a" + "b", n: 1 }
    val b = a.clone()
    val c = [a.eq2(&b), a.eq3(&b), a.ne2(&b), a.eq4(&b)]
    if r == 9 { println("{c[0]} {c[1]} {c[2]} {c[3]}") }
    mut m = Meters(Vec::new())
    m.add(4).add(5).add(6)
    val g = G { xs: [4, 5], k: 6 }
    if r == 9 { println("{m.sum()} {m.me().me().sum()} {g.total()} {g.me().total()}") }
    val n = Net { w: [2.0, 3.0, 5.0], c: 1.0 }
    val (l, h) = grad(n.a(1.0))
    val (l2, h2) = grad(n.b(1.0))
    val (l3, h3) = grad(n.c2(1.0))
    val (l4, h4) = grad(n.d(1.0))
    if r == 9 { println("{l}: {h[0]} {h[1]} {h[2]}")
      println("{l2}: {h2[0]} {h2[1]} {h2[2]}")
      println("{l3}: {h3[0]} {h3[1]} {h3[2]}")
      println("{l4}: {h4[0]} {h4[1]} {h4[2]}") }
  }
  0
}
"##,
        r##"true true false true
15 15 15 15
30.0: 15.0 10.0 6.0
30.0: 15.0 10.0 6.0
30.0: 15.0 10.0 6.0
30.0: 15.0 10.0 6.0
"##,
    );
}

#[test]
fn owners_through_shadows_and_chains() {
    prints(
        "owners_through_shadows_and_chains.nr",
        r##"// owners moved through shadows, patterns, maps and chained methods (C4, C5, C8, C12).
newtype Names = Vec<string>
struct Rec { name: string, tags: Vec<string>, at: (string, i32) }
enum Ev { Add(Rec), Two(string, string), Nil }
impl Names { func put(&mut self, s: string) -> &mut Names { self.0.push(s)
    self }
  func total(&self) -> u64 { mut t: u64 = 0
    for s in &self.0 { t += s.len() }
    t }
  func join(&self) -> string { mut o = ""
    for (i, s) in (&self.0).enumerate() { o = if i == 0 { s.clone() } else { o + "|" + s } }
    o } }
impl Rec { func rename(&mut self, s: string) -> &mut Rec { self.name = s
    self }
  func tag(&mut self, s: string) -> &mut Rec { self.tags.push(s)
    self }
  func len(&self) -> u64 { val m = self
    mut t = m.name.len() + m.at.0.len()
    for s in &m.tags { t += s.len() }
    t } }
func mk(a: string) -> Rec { mut v: Vec<string> = Vec::new()
  v.push(a + "1")
  Rec { name: a + "xyz", tags: v, at: (a + "q", 1) } }
func size(e: Ev) -> u64 { match e { Ev::Add(r) => r.len(), Ev::Two(a, b) => { val a = a + b
      a.len() }, Ev::Nil => 0 } }
func main() -> i32 {
  for r in 0..6 { val on = r == 5
    mut n = Names(Vec::new())
    n.put("ab" + "").put("cd" + "").put("e" + "f")
    mut recs: Vec<Rec> = Vec::new()
    recs.push(mk("k"))
    recs[0].rename("n" + "m").tag("lm" + "no").tag("p" + "q")
    mut a = [mk("k"), mk("j")]
    a[1].rename("n" + "m").tag("lmn" + "opq")
    mut t = (mk("k"), 1)
    t.0.tag("t" + "u").tag("vw" + "x").rename("")
    val nn = t.0
    mut h: HashMap<string, Rec> = HashMap::new()
    h.insert("a" + "", nn)
    if val Option::Some(z) = h.get_mut("a") { z.tag("w" + "").rename("ab" + "cd") }
    val hl = match h.get("a") { Option::Some(z) => z.len(), Option::None => 0 }
    val x = { val x = mk("k")
      val y = x
      val x = y.at.0
      x }
    if on { println("{recs[0].len()} {a[1].len()} {hl - 2} {n.total() * 2}") }
    val e = Ev::Two("abcd" + "", "efghi" + "")
    val e2 = Ev::Add(mk("kk"))
    val s = size(e)
    val s2 = size(e2) - 2
    mut acc = "x" + ""
    for i in 0..8 { val acc2 = acc + "y"
      acc = acc2 }
    val f = { val pre = "abc" + "def"
      move |k: string| pre.len() + k.len() }
    if on { println("{s} {s2} {acc.len()} {f("ghi" + "")}") }
    val o = Option::Some("he" + "llo")
    val p = o ?? "zz" + ""
    val q = match Option::Some(("hel" + "lo", 1)) { Option::Some((w, _)) => w, Option::None => "" }
    val (c, d) = ("hell" + "o", "no" + "")
    val c = { val d = c
      d }
    val Option::Some(ww) = Option::Some("wo" + "rld") else { return 1 }
    if on { println("{p.len()} {q.len()} {c.len()} {ww.len()}") }
    val j = n.join()
    val g = || n.join()
    val u = n.0[0].clone() + "|" + n.0[1] + "|" + n.0[2].clone()
    if on { println("{j} {g()} {u}") }
  }
  0
}
"##,
        r##"12 12 12 12
9 9 9 9
5 5 5 5
ab|cd|ef ab|cd|ef ab|cd|ef
"##,
    );
}

#[test]
fn dynamic_extents_held_and_lent() {
    prints(
        "dynamic_extents_held_and_lent.nr",
        r##"// dynamic extents held in a generic struct and read through borrows (C9, C12).
struct Bat<T, N> { xs: Tensor<T, [?, N]>, k: T }
impl<T: Float, N> Bat<T, N> {
  func total(&self) -> T { val s = self
    s.rowsum().sum() * s.k }
  func rowsum(&self) -> Tensor<T, [?]> { self.xs.sum(axis: 1) }
  func again(&self) -> T { val f = || self.xs.sum()
    f() }
  func first(&self) -> &Tensor<T, [?, N]> { val me = self
    &me.xs }
}
func tot<T: Float, S>(x: &Tensor<T, [..S]>) -> T { x.sum() }
func half(x: &Tensor<f64, [?B, 3]>) -> Tensor<f64, [?B]> { val (a, b) = x.split_at(1, 1)
  a.sum(axis: 1) + b.sum(axis: 1) }
func main() -> i32 {
  for r in 0..5 { val on = r == 4
    val t: Tensor<f64, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    val d: Tensor<f64, [?, 3]> = t.clone()
    val b = Bat { xs: d.clone(), k: 1.0 }
    mut lp = 0.0
    for row in &t { for x in row { lp += x } }
    if on { println("{b.total() as i32} {tot(&t) as i32} {half(&d).sum() as i32} {lp as i32}") }
    val m = (&t > 3.0).select(&(&t * 0.0), &t)
    val s = t.sort(axis: 1, descending: true)
    if on { println("{m.sum() as i32} {t[0..1, 0..3].sum() as i32} {s[1, 0] as i32} {d[0, ..].sum() as i32}") }
    val c = { val z = Tensor::concat([&t, &t], axis: 0)
      if z[2, 0] > 0.5 { z[0, 0] + z[1, 2] + z[2, 2] } else { 0.0 } }
    val q = match r { 9 => 0.0, _ => t[1, 0] + t[1, 2] }
    if on { println("{q as i32} {c as i32} {(t[0, 0] + t[1, 1] + t[1, 0]) as i32} {(t[1, ..].max() + t[1, ..].min()) as i32}") }
    val f = Bat { xs: Tensor::concat([&d, &d], axis: 0), k: 1.0 }
    val x = f.first()
    if on { println("{f.total() as i32} {f.again() as i32} {x.sum() as i32} {f.first().sum() as i32}") }
  }
  0
}
"##,
        r##"21 21 21 21
6 6 6 6
10 10 10 10
42 42 42 42
"##,
    );
}

#[test]
fn chosen_borrows_from_an_imported_module() {
    check(&Row {
        name: "chosen_borrows_from_an_imported_module",
        files: &[
            (
                "main.nr",
                r##"// borrows chosen by functions of another module (C11, C10), generic and `@no_grad` ones.
// oracle, four losses of w0 w1 w2 at [2, 3, 5]: 30 and gradient 15 10 6 each, so 4 agree.
import parts::{Cell, pick, either, widest, cell}

func main() -> i32 {
    mut agreed = 0
    for r in 0..3 {
        mut cells: Vec<Cell> = Vec::new()
        cells.push(cell(1, 9.0))
        cells.push(cell(3, 1.0))
        val w: Tensor<f64, [3]> = [2.0, 3.0, 5.0]
        val ones: Tensor<f64, [3]> = [1.0, 1.0, 1.0]
        val nines: Tensor<f64, [3]> = [9.0, 9.0, 9.0]
        agreed = same(grad(written(&w, 1))) + same(grad(lent(&w, &cells)))
        agreed += same(grad(shared(&w, &ones, &nines, 1))) + same(grad(chained(&w)))
    }
    agreed
}

func same(r: (f64, Tensor<f64, [3]>)) -> i32 {
    if r.0 == 30.0 && r.1[0] == 15.0 && r.1[1] == 10.0 && r.1[2] == 6.0 { 1 } else { 0 }
}

@grad(wrt: [w])
func written(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    mut a = w[0]
    mut b = w[1]
    if n > 0 {
        val r = pick(&mut a, &mut b, n > 5)
        *r = *r * w[2]
    }
    a * b
}

@grad(wrt: [w])
func lent(w: &Tensor<f64, [3]>, cells: &Vec<Cell>) -> f64 {
    val c = widest(cells)
    mut t = c.held
    for (i, x) in (&c.rows).enumerate() { t *= w[i] * x }
    t
}

@grad(wrt: [w])
func shared(w: &Tensor<f64, [3]>, a: &Tensor<f64, [3]>, b: &Tensor<f64, [3]>, n: i32) -> f64 {
    val t = either(a, b, n > 0)
    (w * t)[0] * w[1] * (w * t)[2]
}

@grad(wrt: [w])
func chained(w: &Tensor<f64, [3]>) -> f64 {
    mut c = cell(1, 1.0)
    c.scale(w[0]).scale(w[1]).scale(w[2])
    c.me().held
}
"##,
            ),
            (
                "parts.nr",
                r##"// The imported half of `chosen_borrows_from_an_imported_module`.
export struct Cell { export held: f64, export rows: Vec<f64> }
export func pick<T>(a: &mut T, b: &mut T, first: bool) -> &mut T { if first { a } else { b } }
export func either<T>(a: &T, b: &T, first: bool) -> &T { if first { a } else { b } }
@no_grad
export func widest(cells: &Vec<Cell>) -> &Cell {
    mut best = &cells[0]
    for c in cells { if c.rows.len() > best.rows.len() { best = c } }
    best
}
impl Cell {
    func me(&self) -> &Cell { self }
    func scale(&mut self, k: f64) -> &mut Cell {
        self.held *= k
        self
    }
}
@no_grad
export func cell(count: i32, each: f64) -> Cell {
    mut rows: Vec<f64> = Vec::new()
    for i in 0..count { rows.push(each) }
    Cell { held: 1.0, rows: rows }
}
"##,
            ),
        ],
        exit: 4,
        device: false,
    });
}

// Rows of the 2027-01-02 pass.

#[test]
fn handovers_across_a_module() {
    check(&Row {
        name: "handovers_across_a_module",
        files: &[
            (
                "handovers_main.nr",
                r##"// guards, a `.filter` head, an early exit beside operands and a slice store, all defined in an imported module.
// oracle: 6 when the text matches the one worked by hand
import handovers_lib::{Tok, Row, mk, s, classify, keep, row, fill}
func main() -> i32 {
    mut o: string = ""
    for r in 0..8 {
        o = ""
        o = o + classify(mk(3), 3u64) + classify(mk(3), 9u64) + classify(Tok::W(s(5)), 1u64) + classify(Tok::End, 1u64)
        mut v: Vec<Row> = Vec::new()
        for k in 0..5 { match row(k) { Option::Some(x) => v.push(x), Option::None => { o = o + "-" } } }
        v.push(Row { id: 9, ..Row { id: 1, name: s(70) } })
        o = o + keep(v, 1)
        mut a = [s(1), s(2)]
        fill(&mut a, 40 + r)
        o = o + a[0] + a[1]
    }
    if o != "s3!others5!other---s3!s3!s70!s47!s47!" {
        return 1
    }
    6
}
"##,
            ),
            (
                "handovers_lib.nr",
                r##"export enum Tok { W(string), T(i32, string), End }
export struct Row { export id: i32, export name: string }
export func s(k: i32) -> string { "s{k}" + "!" }
export func mk(k: i32) -> Tok { Tok::T(k, s(k)) }
export func classify(t: Tok, lim: u64) -> string {
    match t { Tok::T(n, w) if w.len() > lim + s(n).len() => "long", Tok::T(n, w) if w.len() == lim => w, Tok::W(w) => w, _ => "other" }
}
export func keep(v: Vec<Row>, lim: i32) -> string {
    mut out: string = ""
    for r in v.filter(|r: &Row| r.id > lim) { out = out + r.name }
    out
}
export func need(k: i32) -> Option<string> { if k % 2 == 0 { Option::None } else { Option::Some(s(k)) } }
export func row(k: i32) -> Option<Row> { Option::Some(Row { id: k, name: s(k) + need(k)? }) }
export func fill(xs: &mut [string], k: i32) { for i in 0..xs.len() { xs[i] = s(k) } }
"##,
            ),
        ],
        exit: 6,
        device: false,
    });
}

/// The ownership of guards, `&mut self` writes and by-value methods through a bound, a trait
/// object and a generic struct, in a loop.
#[test]
fn guards_and_stores_through_bounds_and_trait_objects() {
    prints(
        "guards_and_stores_through_bounds_and_trait_objects.nr",
        r##"trait Shape { func name(&self) -> string
    func grow(&mut self, by: string) -> u64 }
trait Pick { func pick(self, lim: u64) -> Option<string> }
struct Box2 { a: string, b: string }
impl Shape for Box2 {
    func name(&self) -> string { match self.b.len() { 0u64 => "none", n if n > 3 && (self.a + "x").len() > 2 => "big" + self.a, _ => self.b.clone() } }
    func grow(&mut self, by: string) -> u64 { self.b = self.b + by
        self.name().len() }
}
impl Pick for Box2 {
    func pick(self, lim: u64) -> Option<string> { match self { Box2 { a, b } if b.len() > lim => Option::Some(a + b), Box2 { a, .. } if a.len() > lim => Option::Some(a), _ => Option::None } }
}
struct Cell<T> { v: Vec<T>, tag: string }
impl<T: Shape + Pick> Cell<T> {
    func total(&self) -> u64 { mut n = 0u64
        for x in &self.v { n = n + x.name().len() }
        n }
    func first(self, lim: u64) -> Option<string> { mut out: Option<string> = Option::None
        for x in self.v { out = match x.pick(lim) { Option::Some(y) if out.is_none() => Option::Some(y + self.tag), _ => out } }
        out }
}
func s(k: i32) -> string { "s{k}" + "!" }
func bound<T: Shape>(x: &mut T, k: i32) -> string { x.grow(s(k))
    x.name() + x.name() }
func dynn(x: &mut dyn Shape, k: i32) -> string { x.grow(s(k))
    x.name() + x.name() }
func main() -> i32 {
    mut o: string = ""
    for r in 0..8 {
        mut a = Box2 { a: s(1), b: "" }
        mut b = Box2 { a: s(1), b: "" }
        o = a.name() + bound(&mut a, 2) + dynn(&mut b, 2) + bound(&mut a, 3) + dynn(&mut b, 3)
        mut v: Vec<Box2> = Vec::new()
        v.push(a)
        v.push(b)
        val c = Cell { v: v, tag: "#" }
        o = o + " {c.total()} {c.first(4u64) ?? "nil"}"
    }
    println(o)
    0
}
"##,
        "nones2!s2!s2!s2!bigs1!bigs1!bigs1!bigs1! 12 s1!s2!s3!#\n",
    );
}

/// Early exits, slice stores and guards over tensors, inside a `pool` and outside one.
#[test]
fn tensors_handed_over_inside_and_outside_a_pool() {
    prints(
        "tensors_handed_over_inside_and_outside_a_pool.nr",
        r##"struct M { w: Tensor<f32, [2]>, n: string }
func s(k: i32) -> string { "s{k}" + "!" }
func t(k: f32) -> Tensor<f32, [2]> { Tensor::<f32, [2]>::ones() * k }
func need(k: i32) -> Option<f32> { if k > 2 { Option::None } else { Option::Some(k as f32) } }
func sum2(a: Tensor<f32, [2]>, b: Tensor<f32, [2]>) -> f32 { (a + b).sum() }
func early(k: i32) -> Option<f32> { Option::Some(sum2(t(1.0), t(need(k)?))) }
func st(k: i32) -> Option<M> { Option::Some(M { w: t(3.0), n: s(need(k)? as i32) }) }
func put(xs: &mut [Tensor<f32, [2]>], k: f32) { xs[1] = t(k) }
func g(m: M, lim: f32) -> f32 { match m { M { w, n } if w.sum() > lim => w.sum(), M { w, .. } if t(2.0).sum() > lim => -1.0, _ => 0.0 } }
func main() -> i32 {
    mut acc = 0.0f32
    for i in 0..5 {
        acc = acc + (early(i) ?? 100.0)
        acc = acc + (match st(i) { Option::Some(m) => m.w.sum(), Option::None => 1000.0 })
        mut a = [t(1.0), t(2.0)]
        put(&mut a, 5.0)
        acc = acc + a[1].sum()
        acc = acc + g(M { w: t(1.0), n: s(1) }, 1.0) + g(M { w: t(1.0), n: s(1) }, 3.0) + g(M { w: t(1.0), n: s(1) }, 9.0)
        pool { val b = early(i) ?? 7.0
            mut c = [t(1.0), t(2.0)]
            put(&mut c, 4.0)
            acc = acc + b + c[1].sum() + g(M { w: t(1.0), n: s(1) }, 1.0) }
    }
    println("{acc}")
    0
}
"##,
        "2361.0\n",
    );
}

/// `@grad` bodies over a guarded `match`, a refilled array, `continue`, a slice head and a
/// diverging arm. Values and gradients worked by hand.
#[test]
fn gradients_through_guards_and_diverging_arms() {
    prints(
        "gradients_through_guards_and_diverging_arms.nr",
        r##"enum K { A, B(f32) }
func need(k: i32) -> Option<f32> { if k > 2 { Option::None } else { Option::Some(k as f32) } }
@grad
func g1(x: &f32, k: K) -> f32 { match k { K::B(c) if c > 2.0 => *x * c, K::B(c) => x * *x * c, K::A => *x } }
@grad
func g2(x: &f32, k: i32) -> f32 { mut a = [*x, *x * 2.0]
    a[1] = a[0] * 3.0
    val s: f32 = if k > 1 { a[1] * *x } else { a[0] + a[1] }
    s }
@grad
func g3(x: &f32, n: i32) -> f32 { mut s = 0.0f32
    for i in 0..n { if i % 2 == 0 { continue }
        s += *x * (i as f32) }
    s }
@grad
func g4(x: &f32, v: &[f32]) -> f32 { mut s = 0.0f32
    for c in v { if *c > 2.0 { s += *x * *x * *c } else { s += *x } }
    s }
@grad
func g5(x: &f32, k: i32) -> f32 { val c: f32 = need(k) ?? 5.0
    val y: f32 = if c > 100.0 { panic("no") } else { *x * c }
    y * y }
func main() -> i32 {
    val x = 3.0f32
    val (a, ga) = grad(g1(&x, K::B(4.0)))
    val (b, gb) = grad(g1(&x, K::B(2.0)))
    val (c, gc) = grad(g1(&x, K::A))
    val (d, gd) = grad(g2(&x, 2))
    val (e, ge) = grad(g2(&x, 1))
    val (f, gf) = grad(g3(&x, 6))
    val v = [1.0f32, 3.0, 2.0, 5.0]
    val (h, gh) = grad(g4(&x, &v))
    val (i, gi) = grad(g5(&x, 2))
    val (j, gj) = grad(g5(&x, 7))
    println("{a} {ga} {b} {gb} {c} {gc} {d} {gd} {e} {ge} {f} {gf} {h} {gh} {i} {gi} {j} {gj}")
    0
}
"##,
        "12.0 4.0 18.0 12.0 3.0 1.0 27.0 18.0 12.0 4.0 27.0 9.0 78.0 50.0 36.0 24.0 225.0 150.0\n",
    );
}

/// Owning iterators consumed whole, half way, strided, reversed and through adapters.
#[test]
fn consuming_iterators_in_every_head_form() {
    prints(
        "consuming_iterators_in_every_head_form.nr",
        r##"// consuming adapters over owners, cut short at every end
struct Names { left: Vec<string>, made: i32 }
impl Iterator for Names { type Item = string
    func next(&mut self) -> Option<string> { self.made += 1
        self.left.pop() } }
func names(n: i32) -> Names { mut v: Vec<string> = Vec::new()
    for i in 0..n { v.push("n{i}" + "!") }
    Names { left: v, made: 0 } }
func total(v: &Vec<string>) -> u64 { mut t: u64 = 0
    for s in v { t += s.len() }
    t }
func all(it: impl Iterator<Item = string>) -> string { mut o = "" + ""
    for s in it { o = o + s }
    o }
func main() -> i32 {
    for r in 0..8 { val on = r == 7
        val a = all(names(5))
        val e = all(names(5).filter(|s| s.len() > 2).map(|s| s + "?"))
        mut it = names(6)
        for s in &mut it { if s == "n4!" { break } }
        val k = all(it)
        val l = all(names(7).step(3))
        mut seen: Vec<string> = Vec::new()
        for (i, s) in names(5).enumerate() { if i == 3 { break }
            if i == 1 { continue }
            seen.push(s) }
        val pre = "p" + "q"
        mut n = 0
        for s in names(4).map(|s| pre + s).filter(|s| { n += 1
                s != "pqn1!" }) { seen.push(s) }
        val m = all(names(3).enumerate().filter(|p| p.0 % 2 == 0).map(|p| p.1))
        val z = seen.iter().rev().step(2)
        mut zz = "" + ""
        for s in z { zz = zz + s + "." }
        val arr = [names(2), names(3)]
        mut t = 0
        for w in arr { for x in w { t += x.len() as i32
                if x == "n1!" { break } } }
        if on { println("{a} {e} {k} {l} {m} {n} {zz} {t} {total(&seen)}") }
    }
    0
}
"##,
        "n4!n3!n2!n1!n0! n4!?n3!?n2!?n1!?n0!? n3!n2!n1!n0! n6!n3!n0! n2!n0! 4 pqn0!.pqn3!.n4!. 9 21\n",
    );
}

/// Binding alternatives, `@`, guards, nested payloads and slice patterns over values that own.
#[test]
fn owning_patterns_in_every_match_form() {
    prints(
        "owning_patterns_in_every_match_form.nr",
        r##"// or-patterns that bind owners, guards, `@`, nested enums, slices
enum Tok { Word(string), Pair(string, string), Num { v: i32, tag: string }, End }
func mk(k: i32) -> Tok { if k == 0 { Tok::Word("w" + "0") } else if k == 1 { Tok::Pair("a" + "b", "c" + "d") } else if k == 2 { Tok::Num { v: 7, tag: "t" + "g" } } else if k == 3 { Tok::Num { v: 40, tag: "u" + "v" } } else { Tok::End } }
func name(t: Tok) -> string { match t {
        Tok::Pair(_, s) | Tok::Word(s) | Tok::Num { tag: s, v: 0..=9 } => s,
        Tok::Num { v, .. } if v > 50 => "big",
        Tok::Num { v: n @ 10..=45, tag } => "{tag}{n}",
        Tok::Num { .. } => "rest",
        Tok::End => "end" } }
func name2(t: Tok) -> string {
    if val Tok::Pair(_, s) = t { return s } else { return "no" } }
func name3(o: Option<Tok>) -> string {
    val Option::Some(Tok::Word(w)) = o else { return "miss" }
    w }
func name4(o: Result<Option<Tok>, string>) -> string { match o {
        Result::Ok(Option::Some(whole @ Tok::Pair(_, _))) => name(whole) + "P",
        Result::Ok(Option::Some(Tok::Word(a))) => a + "W",
        Result::Ok(Option::None) => "none",
        Result::Err(e) => e,
        Result::Ok(_) => "other" } }
func sl(s: &[string]) -> string { match s {
        [] => "empty",
        [_] => s[0].clone(),
        [_, _, ..rest] if rest.len() == 1 => s[0] + rest[0],
        [_, ..rest] => s[0] + sl(rest) } }
func main() -> i32 {
    for r in 0..8 { val on = r == 7
        mut o = "" + ""
        for k in 0..5 { o = o + name(mk(k)) + "," + name2(mk(k)) + "," + name3(Option::Some(mk(k))) + "," + name4(Result::Ok(Option::Some(mk(k)))) + ";" }
        val p = name4(Result::Err("er" + "r")) + name4(Result::Ok(Option::None)) + name3(Option::None)
        mut v: Vec<string> = Vec::new()
        mut q = sl(&v)
        for i in 0..5 { v.push("{i}" + "x")
            q = q + "/" + sl(&v) }
        if on { println("{o}")
            println("{p} {q}") }
    }
    0
}
"##,
        "w0,no,w0,w0W;cd,cd,miss,cdP;tg,no,miss,other;uv40,no,miss,other;end,no,miss,other;\nerrnonemiss empty/0x/0x1x/0x2x/0x1x3x/0x1x2x4x\n",
    );
}

/// Operators, compound assignment and comparisons over values that own.
#[test]
fn owning_operands_of_every_operator() {
    prints(
        "owning_operands_of_every_operator.nr",
        r##"// operator impls by argument list, through bounds and OP=, on owners
struct M { v: Vec<i32>, n: string }
impl Clone for M { func clone(&self) -> M { mut v: Vec<i32> = Vec::new()
        for x in &self.v { v.push(*x) }
        M { v, n: self.n.clone() } } }
impl PartialEq for M { func eq(&self, rhs: &M) -> bool { self.n == rhs.n && self.v.len() == rhs.v.len() } }
func m(a: i32) -> M { mut v: Vec<i32> = Vec::new()
    v.push(a)
    M { v, n: "m{a}" } }
impl Add for M { type Output = M
    func add(self, rhs: M) -> M { mut s = self
        for x in rhs.v { s.v.push(x) }
        s.n = s.n + "+" + rhs.n
        s } }
impl Add<&M> for M { type Output = M
    func add(self, rhs: &M) -> M { mut s = self
        for x in &rhs.v { s.v.push(*x) }
        s.n = s.n + "&" + rhs.n
        s } }
impl Add<i32> for M { type Output = M
    func add(self, rhs: i32) -> M { mut s = self
        s.v.push(rhs)
        s } }
impl AddAssign<string> for M { func add_assign(&mut self, rhs: string) { self.n = self.n + rhs } }
impl Neg for M { type Output = M
    func neg(self) -> M { M { v: self.v, n: "-" + self.n } } }
func twice<T: Add<Output = T> + Clone>(a: &T) -> T { a.clone() + a.clone() }
func grow(a: &mut M, s: string) { *a += s }
struct H { ms: Vec<M>, one: M, t: (M, i32) }
func main() -> i32 {
    for r in 0..8 { val on = r == 7
        val a = m(1)
        val b = a.clone() + &a + m(2) + 3
        val c = -(b.clone() + &b)
        val d = twice(&b)
        mut h = H { ms: Vec::new(), one: m(5), t: (m(6), 1) }
        h.ms.push(m(7))
        h.ms[0] += "x" + "y"
        h.one += "z" + "{r}"
        h.t.0 += "w" + ""
        grow(&mut h.ms[0], "g" + "h")
        grow(&mut h.t.0, "ij" + "")
        h.one = h.one + m(8)
        h.one = h.one.clone() + &h.t.0
        mut e = m(9)
        e = e + m(1) + 4
        e += "q" + "q"
        val same = e == e.clone()
        val f = (m(1) + 2).v.len() + (-m(3)).n.len()
        if on { println("{b.n} {b.v.len()} {c.n} {c.v.len()} {d.v.len()} {h.ms[0].n} {h.one.n} {h.t.0.n}")
            println("{e.v[0]}{e.v[1]}{e.v[2]}{e.n} {same} {f}") }
    }
    0
}
"##,
        "m1&m1+m2 4 -m1&m1+m2&m1&m1+m2 8 8 m7xygh m5z7+m8&m6wij m6wij\n914m9+m1qq true 5\n",
    );
}

/// Destructor order over moves, shadowing, loops and early exits.
#[test]
fn destructors_across_moves_and_exits() {
    prints(
        "destructors_across_moves_and_exits.nr",
        r##"// destructor order and count over early exits, updates, partial moves and replaced values
struct D { id: i32 }
impl Drop for D { func drop(&mut self) { print("{self.id} ") } }
struct P { a: D, b: D, k: i32 }
enum E { One(D), Two(D, D), Nil }
impl Drop for E { func drop(&mut self) { print("E ") } }
func q(n: i32) -> Result<i32, D> { val x = D { id: 10 + n }
    if n == 1 { return Result::Err(x) }
    val y = D { id: 20 + n }
    Result::Ok(y.id) }
func run(n: i32) -> Result<i32, D> { val g = D { id: 30 + n }
    val v = q(n)?
    val h = D { id: 40 + n }
    Result::Ok(v + h.id) }
func pick(c: bool) -> D { val a = D { id: 1 }
    val b = D { id: 2 }
    if c { a } else { b } }
func main() -> i32 {
    val r0 = run(0)
    println("| a")
    val r1 = run(1)
    println("| b")
    { val x = pick(true)
        println("| c") }
    println("| d")
    { val p = P { a: D { id: 3 }, b: D { id: 4 }, k: 1 }
        val p2 = P { a: D { id: 5 }, ..p }
        println("| e") }
    println("| f")
    { mut v: Vec<D> = Vec::new()
        for i in 50..54 { v.push(D { id: i }) }
        v[1] = D { id: 60 }
        val z = v.swap_remove(0)
        v.remove(2)
        println("| g") }
    println("| h")
    for i in 0..4 { val d = D { id: 70 + i }
        if i == 1 { continue }
        if i == 2 { break }
        print("b ") }
    println("| i")
    { mut e = E::Two(D { id: 80 }, D { id: 81 })
        e = E::One(D { id: 82 })
        println("| j") }
    println("| k")
    { val _ = D { id: 90 }
        val (a, _) = (D { id: 91 }, D { id: 92 })
        println("| l") }
    println("| m")
    val w = loop { val d = D { id: 95 }
        val f = D { id: 96 }
        break d }
    println("| n")
    match Option::Some(D { id: 97 }) { Option::Some(_) => print("arm "), Option::None => print("no ") }
    println("| o")
    0
}
"##,
        "20 10 40 30 | a\n31 | b\n2 | c\n1 | d\n| e\n5 4 3 | f\n51 52 | g\n50 53 60 | h\nb 70 71 72 | i\nE 80 81 | j\nE 82 | k\n| l\n91 92 90 | m\n96 | n\n97 arm | o\n95 11 ",
    );
}

/// Owners built in `while val`, `if val` chains, conditions and labelled loops.
#[test]
fn owners_built_in_loop_and_branch_heads() {
    prints(
        "owners_built_in_loop_and_branch_heads.nr",
        r##"// owners built in `while val`, `if val` chains, conditions and labelled loops
struct Q { v: Vec<string>, polls: i32 }
impl Q { func take(&mut self) -> Option<string> { self.polls += 1
        self.v.pop() }

    func last2(&self) -> Option<&string> { self.v.get(0) } }
func fill(n: i32) -> Q { mut v: Vec<string> = Vec::new()
    for i in 0..n { v.push("q{i}") }
    Q { v, polls: 0 } }
func cls(o: Option<string>, r: Result<string, string>) -> string {
    if val Option::Some(a) = o { a + "1" } else if val Result::Ok(b) = r { b + "2" } else if r2(&("z" + "")) { "3" } else { "4" } }
func r2(s: &string) -> bool { s.len() == 9 }
func main() -> i32 { for r in 0..6 { val on = r == 5
        mut q = fill(5)
        mut o = "" + ""
        while val Option::Some(s) = q.take() { if s == "q3" { continue }
            o = o + s
            if s == "q1" { break } }
        mut w = fill(4)
        'a: loop { val Option::Some(x) = w.take() else { break }
            for c in x.chars() { if c == '2' { continue 'a }
                if c == '0' { break 'a } }
            o = o + "/" + x }
        val n = while2(&mut w)
        val p = cls(Option::Some("a" + "b"), Result::Ok("c" + "d")) + cls(Option::None, Result::Ok("c" + "d")) + cls(Option::None, Result::Err("c" + "d"))
        val z = if ("a" + "b").len() == 2 && ("c" + "d") == "cd" { "T" + "U" } else { "F" }
        val best = loop { val Option::Some(t) = (loop { mut f3 = fill(3)
                    break f3.take() }) else { break "none" + "" }
            val Option::Some(u) = { mut f2 = fill(2)
                f2.take() } else { continue }
            break t + u }
        if on { println("{o} {q.polls} {w.v.len()} {n} {p} {z} {best}") } }
    0 }
func while2(q: &mut Q) -> u64 { mut n = 0u64
    for s in &q.v { n += s.len() }
    while q.v.len() < 3 { q.v.push("zz" + "z") }
    n + q.v.len() }
"##,
        "q4q2q1/q3/q1 4 3 3 ab1cd24 TU q2q1\n",
    );
}

/// Generic structs, functions and methods instantiated with owning types.
#[test]
fn owning_instances_of_generic_containers() {
    prints(
        "owning_instances_of_generic_containers.nr",
        r##"// generic containers with size parameters, associated types and `impl Trait` results over owners
struct Ring<T, CAP> { data: [Option<T>; CAP], head: u64, n: u64 }
trait Shape { type Out
    func out(&self) -> Self::Out
    func twice(&self) -> (Self::Out, Self::Out) { (self.out(), self.out()) } }
struct A { s: string }
struct B<T> { t: T, k: i32 }
impl Shape for A { type Out = string
    func out(&self) -> string { self.s + "o" } }
impl<T: Clone> Shape for B<T> { type Out = Option<T>
    func out(&self) -> Option<T> { if self.k > 0 { Option::Some(self.t.clone()) } else { Option::None } } }
func use2<O, S: Shape<Out = O>>(s: &S) -> O { val (a, _) = s.twice()
    a }
func naturals(n: i32) -> impl Iterator<Item = string> { (0..n).map(|i| "n{i}") }
func pipe<T>(it: impl Iterator<Item = T>, skip: i32) -> impl Iterator<Item = (u64, T)> { it.enumerate().filter(move |p| p.0 as i32 != skip) }
impl<T, CAP> Ring<T, CAP> {
    func put(&mut self, x: T) { val i = (self.head + self.n) % CAP
        if self.n == CAP { self.head = (self.head + 1) % CAP } else { self.n += 1 }
        self.data[i] = Option::Some(x) }
    func total(&self, f: (&Option<T>) -> u64) -> u64 { mut t = 0u64
        for i in 0..self.n { t = t * 10 + f(&self.data[(self.head + i) % CAP]) }
        t } }
func main() -> i32 { for r in 0..6 { val on = r == 5
        mut ring: Ring<string, 3> = Ring { data: [Option::None, Option::None, Option::None], head: 0, n: 0 }
        mut w = "" + ""
        for i in 0..5 { w = w + "x"
            ring.put(w.clone()) }
        if on { println("{ring.total(|s| if s.is_some() { 3u64 } else { 1u64 })} {ring.head}") }
        val a = A { s: "a" + "b" }
        val b = B { t: "x" + "y", k: 1 }
        val c = B { t: 5, k: 0 }
        val d = use2(&b) ?? "none"
        val e = use2(&c) ?? 7
        mut o = use2(&a) + d
        for (i, s) in pipe(naturals(5), 2) { o = o + "{i}" + s }
        if on { println("{o} {e}") } }
    0 }
"##,
        "333 2\naboxy0n01n13n34n4 7\n",
    );
}

/// Arguments, operands, literals and stores evaluated in the order they are written.
#[test]
fn evaluation_order_of_arguments_places_and_operands() {
    prints(
        "evaluation_order_of_arguments_places_and_operands.nr",
        r##"// evaluation order of named, defaulted and reordered arguments, struct literals, updates, operators, indexes
struct P { a: i32, b: i32, c: string }
struct Log { s: string }
impl Log { func t(&mut self, k: i32) -> i32 { self.s = self.s + "{k}"
        k }
    func st(&mut self, k: i32) -> string { self.s = self.s + "{k}"
        "s{k}" }
    func m(&self, x x: i32, y y: i32, z: i32) -> i32 { x * 100 + y * 10 + z } }
func f(a: i32, b bb: i32, c cc: i32) -> i32 { a * 100 + bb * 10 + cc }
func g(a: string, b b: string) -> string { a + b }
func base(l: &mut Log) -> P { P { a: l.t(7), b: l.t(8), c: l.st(9) } }
func main() -> i32 { for r in 0..6 { val on = r == 5
        mut l = Log { s: "" + "" }
        val x = f(l.t(1), c: l.t(2), b: l.t(3))
        val y = f(l.t(1), b: l.t(3), c: 9)
        val z = g(l.st(1), b: l.st(2))
        l.s = l.s + "|"
        val p = P { b: l.t(1), a: l.t(2), ..base(&mut l) }
        l.s = l.s + "|"
        mut v = [1, 2, 3, 4]
        v[l.t(1) as u64] += l.t(2)
        v[l.t(0) as u64] = l.t(3) + l.t(4) * l.t(5)
        l.s = l.s + "|"
        val s = l.t(1) < l.t(2) && l.t(3) > l.t(4) || l.t(5) == 5
        val t = (l.t(6), [l.t(7), l.t(8)], l.st(9))
        val q = Log { s: "" + "" }.m(z: 1, x: 2, y: 4) + Log { s: "" + "" }.m(x: 3, z: 5, y: 4)
        if on { println("{l.s} {x} {y} {z} {p.a}{p.b}{p.c} {v[0]} {v[1]} {s} {t.1[1]} {q}") } }
    0 }
"##,
        "1231312|78912|1213450|123456789 132 139 s1s2 21s9 23 4 true 8 586\n",
    );
}

/// Casts, checked and saturating methods and narrow types at their edges.
#[test]
fn integer_edges_through_casts_and_checked_methods() {
    prints(
        "integer_edges_through_casts_and_checked_methods.nr",
        r##"// one computation as const, run-time, generic and method forms, over widths and casts
const A: i32 = (7 - 20) / 4 * 3 % 5
const B: u8 = (200 as u8) ^ 0x5F & 0x3C | 1
const C: i64 = -5 as i64 << 3
const D: f32 = 1.0 / 3.0
const E: i32 = 3000000000.7 as u32 as i32
const F: u8 = -1 as i8 as u8
const G: bool = 3 < 4 && !(2 == 3)
func i(x: i32) -> i32 { x }
func id<T>(x: T) -> T { x }
func md<T: Integer>(a: T, b: T) -> T { a % b - a / b }
func av<T: Float>(a: T, b: T) -> T { (a + b) / (T::one() + T::one()) }
func main() -> i32 {
    val a = (i(7) - i(20)) / i(4) * i(3) % i(5)
    val b = id(200u8) ^ id(0x5Fu8) & id(0x3Cu8) | 1
    val c = id(-5i64) << 3
    val d = id(1.0f32) / 3.0
    val e = id(3000000000.7) as u32 as i32
    val f = id(-1) as i8 as u8
    println("{A} {a} {B} {b} {C} {c} {D} {d} {E} {e} {F} {f} {G}")
    println("{md(-17, 5)} {md(19u8, 5u8)} {md(-17i64, -5i64)} {av(1.0f16, 2.0)} {av(0.1f32, 0.2)} {av(0.1, 0.2)}")
    val m = -128i8
    val u = 255u8
    println("{m as i32} {m as u8} {m as u32} {u as i8} {u as i64} {m.wrapping_sub(1)} {m.saturating_sub(1)} {u.wrapping_add(3)} {m.wrapping_mul(-1)}")
    println("{u.shr(3)} {m.shr(3)} {(m as i32).shr(3)} {1u32 << 31} {(1i32 << 30).shr(29)} {~0u16} {~5i8}")
    println("{m.checked_sub(1).is_none()} {u.checked_add(0) ?? 1} {(300.9f32).to_checked::<u8>() ?? 9} {(-0.5f64).to_checked::<u8>() ?? 9} {id(1e10f32) as i32} {id(0.0) / id(0.0) as f64 == 1.0}")
    println("{255u8:x} {m:x} {m:b} {5:08b} {-42:+d} {-42:08d} {3.14159:.2} {3.14159:10.3}| {"ab":<5}| {"ab":^5}| {'c':>3}| {1e21} {1e-7} {123456789.0f32} {0.1f32} {-0.0}")
    val i8min = id(-9223372036854775807i64) - 1
    println("{i8min} {i8min as u64} {i8min as f64} {18446744073709551615u64 as f32} {id(18446744073709551615u64) as f64 as u64}")
    0 }
"##,
        "-4 -4 213 213 -40 -40 0.33333334 0.33333334 -1294967296 -1294967296 255 255 true\n1 1 -5 1.5 0.15 0.15000000000000002\n-128 128 4294967168 -1 255 127 -128 2 -128\n31 -16 -16 2147483648 2 65535 -6\ntrue 255 9 0 2147483647 false\nff 80 10000000 00000101 -42 -0000042 3.14      3.142| ab   |  ab  |   c| 1e+21 1e-07 123456790.0 0.1 -0.0\n-9223372036854775808 9223372036854775808 -9.223372036854776e+18 1.8446744e+19 18446744073709551615\n",
    );
}
