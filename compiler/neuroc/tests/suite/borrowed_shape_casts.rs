// Shape casts and `.detach()` on a borrowed receiver, and `.t()` at any rank of at least
// two, spliced shapes included (Phase 5D).
//
// A borrowed receiver is read and stays usable, so every test reads the borrowed tensor
// again after the cast. Each transpose is checked by reading elements back, since a cast
// that only relabelled the axes would have the right shape and the wrong numbers.

use crate::compile_harness::{CompileTest, assert_check_error, stdout_of};

/// `x @ w.t()` on a borrowed `w`, written six ways. `x = [[1, 0, 2]]` and
/// `w = [[1, 2, 3], [4, 5, 6]]`, so every form is `[[7, 16]]`.
#[test]
fn a_borrowed_transpose_agrees_across_equivalent_forms() {
    let source = r#"
func tail(x: &Tensor<f32, [1, 3]>, w: &Tensor<f32, [2, 3]>) -> Tensor<f32, [1, 2]> {
    x @ w.t()
}

func bound(x: &Tensor<f32, [1, 3]>, w: &Tensor<f32, [2, 3]>) -> Tensor<f32, [1, 2]> {
    val t = w.t()
    val y = x @ t
    y
}

func batch_t<S, M, N>(w: &Tensor<f32, [..S, M, N]>) -> Tensor<f32, [..S, N, M]> {
    w.t()
}

func show(y: &Tensor<f32, [1, 2]>) -> string {
    "{y[0, 0]} {y[0, 1]}"
}

func main() -> i32 {
    val x: Tensor<f32, [1, 3]> = [[1.0, 0.0, 2.0]]
    val w: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    val k = 1
    val arm = match k {
        0 => Tensor::<f32, [1, 2]>::zeros(),
        _ => &x @ (&w).t(),
    }
    val transpose = |m: &Tensor<f32, [2, 3]>| -> Tensor<f32, [3, 2]> { m.t() }
    println(show(&tail(&x, &w)))
    println(show(&bound(&x, &w)))
    println(show(&arm))
    println(show(&(&x @ batch_t(&w))))
    println(show(&(&x @ transpose(&w))))
    println(show(&(&x @ (&w).permute([1, 0]))))
    println("{w[1, 2]}")
    return 0
}
"#;
    assert_eq!(
        stdout_of("borrowed_forms.nr", source),
        "7.0 16.0\n".repeat(6) + "6.0\n"
    );
}

/// The order-preserving casts read a borrow into a copy of its own, so the borrowed
/// tensor and the result are separate buffers.
#[test]
fn a_borrowed_reshape_flatten_and_detach_copy_the_receiver() {
    let source = r#"
func main() -> i32 {
    mut w: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    val r = (&w).reshape([3, 2])
    val f = (&w).flatten()
    val d = (&w).detach()
    w[0, 0] = 9.0
    println("{r[2, 1]} {r[0, 0]} {f[4]} {d[0, 0]} {d[1, 2]} {w[0, 0]}")
    return 0
}
"#;
    assert_eq!(
        stdout_of("borrowed_copies.nr", source),
        "6.0 1.0 5.0 1.0 6.0 9.0\n"
    );
}

/// Past rank two `.t()` transposes each matrix of the batch, and a shape-generic body
/// over `[..S, M, N]` does the same at every rank it is instantiated at.
#[test]
fn a_transpose_swaps_the_last_two_axes_at_every_rank() {
    let source = r#"
func batch_t<S, M, N>(x: Tensor<f32, [..S, M, N]>) -> Tensor<f32, [..S, N, M]> {
    x.t()
}

func main() -> i32 {
    val a: Tensor<f32, [2, 2, 3]> = [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]]
    val t = (&a).t()
    val g = batch_t(a.clone())
    val m: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    val h = batch_t(m)
    val q = Tensor::<f32, [2, 1, 2, 3]>::ones()
    val r: Tensor<f32, [2, 1, 3, 2]> = batch_t(q)
    println("{t[1, 2, 0]} {t[0, 0, 1]} {g[1, 0, 1]} {g[0, 2, 1]} {h[2, 0]} {r[1, 0, 2, 1]} {a[1, 0, 2]}")
    return 0
}
"#;
    assert_eq!(
        stdout_of("batched_transpose.nr", source),
        "9.0 4.0 10.0 6.0 3.0 1.0 9.0\n"
    );
}

/// A borrowed transpose under `@grad` passes the gradient back to the borrowed weight:
/// `d/dw sum(w.t() * c)` is `c.t()`.
#[test]
fn a_gradient_flows_back_through_a_borrowed_transpose() {
    let source = r#"
@grad
func loss(w: &mut Tensor<f32, [2, 2]>) -> Tensor<f32, []> {
    val c: Tensor<f32, [2, 2]> = [[1.0, 2.0], [3.0, 4.0]]
    val y = w.t() * c
    Tensor::scalar(y.sum())
}

func main() -> i32 {
    mut w: Tensor<f32, [2, 2]> = [[1.0, 1.0], [1.0, 1.0]]
    val l = loss(&mut w)
    l.backward()
    val g = w.grad()
    println("{g[0, 0]} {g[0, 1]} {g[1, 0]} {g[1, 1]}")
    return 0
}
"#;
    assert_eq!(stdout_of("borrowed_grad.nr", source), "1.0 3.0 2.0 4.0\n");
}

/// The casts run in a loop under AddressSanitizer: a borrowed receiver is never released
/// by the cast, and every copy it reads into is released once.
#[test]
fn borrowed_casts_neither_leak_nor_free_the_receiver() {
    let test = CompileTest::new();
    let source = r#"
func main() -> i32 {
    mut total: f32 = 0.0
    for k in 0..50 {
        val w: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        val a = (&w).t()
        val r = (&w).reshape([3, 2])
        val d = (&w).detach()
        val x: Tensor<f32, [1, 3]> = [[1.0, 1.0, 1.0]]
        val y = x @ (&w).t()
        total = total + a[2, 1] + r[2, 1] + d[1, 2] + y[0, 1] + w[1, 2]
    }
    return (total / 50.0) as i32
}
"#;
    assert_eq!(test.run_leak_checked("borrowed_leaks.nr", source), 39);
}

#[test]
fn a_transpose_below_rank_two_is_refused() {
    assert_check_error(
        "transpose_vector.nr",
        "func main() -> i32 {\n    val v: Tensor<f32, [3]> = [1.0, 2.0, 3.0]\n    val t = (&v).t()\n    0\n}\n",
        "`.t()` swaps the last two axes, but this tensor has rank 1",
    );
}

#[test]
fn a_borrow_still_cannot_be_narrowed() {
    assert_check_error(
        "as_shape_borrowed.nr",
        "func f(x: &Tensor<f32, [?]>) -> u64 {\n    val y = x.as_shape::<[3]>()\n    0\n}\nfunc main() -> i32 { 0 }\n",
        "as_shape",
    );
}
