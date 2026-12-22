// The 6A combination sweep: each row is a small program that meets the sub-phase's autodiff
// features (one derivative per callee, function value arguments, `order: 2` through calls,
// `.map` / `.zip` traversals, struct values and methods) with each other and with older ones:
// loops, branches, generics, trait bounds, imports, closures, shadowing, borrows. The last rows
// meet older language features with each other. Every row's exit code was worked by hand before
// it first ran: a `@grad` row folds its loss, gradient and Hessian into one number whose terms
// its comment lists. The harness is the 5D sweep's: `-O 0` and `-O 2` must agree, and on Linux
// the `-O 0` binary runs again under AddressSanitizer.

use crate::combinations_5d::{Row, check};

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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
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
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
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
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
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
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val p = Pair { a: x * 1.0, b: 2.0 }
    Tensor::scalar(x.map(|v| v * p.b).sum() + x.map(|v| v * p.a[0]).sum())
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val a = x.map(|v| (v as f64) * 3.0).sum() as f32
    val b = x.zip(x, |v, w| v * w).sum()
    Tensor::scalar(a + b)
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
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
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val k = x[0]
    Tensor::scalar(h(x, x) + app(|v| v * k * k, x[1]))
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val q = Q { p: 1.0 }
    Tensor::scalar(q.run(x, x[0]))
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
    val h = x.hessian()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> { Tensor::scalar(ev(x, 2)) }

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
    val h = x.hessian()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> { Tensor::scalar(h(x)) }

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
    val h = x.hessian()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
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
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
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
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val h = sq >> inc
    Tensor::scalar(h(x[0]) + (x[1] |> sq))
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val p = P { a: x * 1.0, b: x[0] }
    val q = p.clone()
    Tensor::scalar(both(p.grow(2.0), q))
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val a = own(x * 2.0)
    val b = cl(x)
    Tensor::scalar((id(x) * &a + &b).sum())
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val y = if x[0] > 5.0 { x.map(|v| v * 2.0) } else if x[1] > 1.0 { { val d = x * 2.0 
 x.zip(&d, |a, b| a * b) } } else { x.clone() }
    val z = if x[0] < 5.0 && x[1] < 1.0 { x * 9.0 } else { x.clone() }
    Tensor::scalar(y.sum() + z.sum())
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val k = x[1]
    Tensor::scalar(x.reduce(1.0, |a, v| a * v * k))
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>, c: &C) -> Tensor<f32, []> {
    val d = &c.dd
    Tensor::scalar(h(c, x) + x.map(|v| v * c.ks[1] + c.dd.z).sum() * d.z)
}
func main() -> i32 {
    mut total = 0
    val c = C { ks: [1.0, 2.0], dd: D { t: [5.0, 6.0], z: 1.0 } }
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x, &c)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val m: Tensor<f32, [2, 2]> = [[1.0, 2.0], [3.0, 4.0]]
    val y = x.clone().reshape([1, 2]) @ &m
    Tensor::scalar((&y * &y).sum())
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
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
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    Tensor::scalar(p(x[0], 0) + p(x[1], 3) + p(p(x[1], 2), 2))
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val s = mkp(x)
    Tensor::scalar(g(x, &s) + s.a[1][0] * x[1])
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>, s: S, k: [f32; 2]) -> Tensor<f32, []> {
    val c = eat(s, x.clone(), k)
    Tensor::scalar(c * x[0])
}
func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x, S { a: [[1.0, 1.0], [2.0, 3.0]], n: "ab" + "c" }, [1.0, 4.0])
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val y: Tensor<f32, [3]> = [x[0], x[1], x[0] * x[1]]
    Tensor::scalar(score(x) + score(&y) + pair(x[0], x[1]))
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut cur = x.clone()
    for i in 0..2 { cur = &cur * x }
    Tensor::scalar(cur.sum())
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
    val h = x.hessian()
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
func f(x: &mut Tensor<f32, [2]>, o: &O) -> Tensor<f32, []> {
    val i = &o.i
    Tensor::scalar(x.map(|v| v * v * i.k + z(v)).sum() + x.map(z).sum())
}
func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val o = O { i: I { k: 3.0 } }
    val l = f(&mut x, &o)
    l.backward()
    val g = x.grad()
    val h = x.hessian()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val c = x.detach()
    Tensor::scalar(x.zip(&c, |a, b| a * b + c[0]).sum())
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> { Tensor::scalar(big(x, &(x * 2.0))) }

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
    func loss(&mut self) -> Tensor<f32, []> {
        val g = |v: f32| v * self.k[1]
        Tensor::scalar(app(|v| v * self.k[0], 5.0) + g(2.0))
    }
}
func main() -> i32 {
    mut total = 0
    mut m = M { k: [1.0, 2.0], c: 2.0 }
    val l = m.loss()
    l.backward()
    val g = m.k.grad()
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
            r##"// a method chaining two layers of an array, each layer listed in `wrt:`.
// oracle: loss 11, a0 3, a1 4, b0 1, b1 2, weighted 1, 2, 3, 5, 7: 48 % 256 = 48
struct L { export w: Tensor<f32, [2]>, name: string }
impl L { func forward(&self, x: &Tensor<f32, [2]>) -> Tensor<f32, [2]> { x * &self.w } }
struct M { export ls: [L; 2] }
impl M {
    func fwd(&self, x: &Tensor<f32, [2]>) -> Tensor<f32, [2]> { self.ls[1].forward(&self.ls[0].forward(x)) }
    @grad(wrt: [self.ls[0].w, self.ls[1].w])
    func loss(&mut self, x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
        val y = self.fwd(x)
        val s = y.map(|v| v * 1.0).sum()
        Tensor::scalar(s)
    }
}
func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut m = M { ls: [L { w: [1.0, 2.0], name: "a" + "b" }, L { w: [3.0, 4.0], name: "b" }] }
    val x: Tensor<f32, [2]> = [1.0, 1.0]
    val l = m.loss(&x)
    l.backward()
    val a = m.ls[0].w.grad()
    val b = m.ls[1].w.grad()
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
func f(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val l = Lay { k: 2.0 }
    Tensor::scalar(pw(x[0], 3) + l.go(x) + inner(x) * 0.0)
}

func main() -> i32 {
    mut total = 0
    for r in 0..10 {
    mut x: Tensor<f32, [2]> = [1.0, 2.0]
    val l = f(&mut x)
    l.backward()
    val g = x.grad()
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
func cond(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut i: i32 = 0
    mut y = x * 1.0
    if { i = i + 1
        i > 0 } { y = y * 2.0 }
    Tensor::scalar((y * (i as f32)).sum())
}
@grad
func skipped(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut i: i32 = 0
    mut y = x * 1.0
    if i > 0 && { i = i + 5
        i > 0 } { y = y * 2.0 }
    Tensor::scalar((y * ((i + 3) as f32)).sum())
}
@grad
func taken(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut i: i32 = 0
    mut y = x * 1.0
    if i == 0 && { i = i + 5
        i > 0 } { y = y * 2.0 } else if { i = i + 100
        true } { y = y * 9.0 }
    Tensor::scalar((y * (i as f32)).sum())
}
@grad
func operand(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut a: f32 = 1.0
    val r = a + { a = a * 2.0
        a }
    Tensor::scalar((x * r).sum())
}
@grad
func argument(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut a: f32 = 1.0
    val r = g(a, { a = a * 2.0
        a })
    Tensor::scalar((x * r).sum())
}
@grad
func value(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut y = x * 1.0
    val s = { y = y * 2.0
        3.0f32 }
    Tensor::scalar((y * s).sum())
}
@grad
func early(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut y = x * 1.0
    for i in 0..2 { y = y * 2.0 }
    if y.sum() > 2.0 { return Tensor::scalar(y.sum()) }
    Tensor::scalar((y * 5.0).sum())
}
@grad
func stepped(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut y = x * 0.0
    for (k, i) in (0..5).step(2).enumerate() { y = y + x * ((i as f32) + (k as f32)) }
    Tensor::scalar(y.sum())
}
@grad
func wide(x: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val h = x[0] as f64
    Tensor::scalar((h * h) as f32 + x[1])
}
func main() -> i32 {
    mut t: f32 = 0.0
    for r in 0..10 {
        mut a: Tensor<f32, [2]> = [1.0, 2.0]
        val la = cond(&mut a)
        la.backward()
        mut b: Tensor<f32, [2]> = [1.0, 2.0]
        val lb = skipped(&mut b)
        lb.backward()
        mut c: Tensor<f32, [2]> = [1.0, 2.0]
        val lc = taken(&mut c)
        lc.backward()
        mut d: Tensor<f32, [2]> = [1.0, 2.0]
        val ld = operand(&mut d)
        ld.backward()
        mut e: Tensor<f32, [2]> = [1.0, 2.0]
        val le = argument(&mut e)
        le.backward()
        mut h: Tensor<f32, [2]> = [1.0, 2.0]
        val lh = value(&mut h)
        lh.backward()
        mut i: Tensor<f32, [2]> = [1.0, 2.0]
        val li = early(&mut i)
        li.backward()
        mut j: Tensor<f32, [2]> = [1.0, 2.0]
        val lj = stepped(&mut j)
        lj.backward()
        mut k: Tensor<f32, [2]> = [1.0, 2.0]
        val lk = wide(&mut k)
        lk.backward()
        t += la.item() + lb.item() + lc.item() + ld.item() + le.item() + lh.item() + li.item() + lj.item() + lk.item()
        t += a.grad()[0] + b.grad()[0] + c.grad()[0] + d.grad()[0] + e.grad()[0] + h.grad()[0] + i.grad()[0] + j.grad()[0] + k.grad()[0]
    }
    (t / 10.0) as i32
}
"##,
        )],
        exit: 201,
        device: false,
    });
}
