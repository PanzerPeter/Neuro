//! Derivatives of the operations that pick, join and convert elements: `.max()` / `.min()`,
//! `.select`, `.gather`, `.sort` / `.topk`, `concat` / `stack`, `.cast`, slices, a diagonal
//! `einsum`, and random tensors as constants.
//!
//! `tools/grad_differential.py` checks each rule against finite differences. These pin what it
//! cannot reach: ties and NaN, where a difference quotient straddles the point, the forms a
//! rule can be reached through, `@checkpoint`, and memory.
use std::process::Command;

use crate::compile_harness::{CompileTest, neuroc_path, stdout_of};

/// A tie sends the whole gradient to the lowest index, and a NaN is never the extreme unless
/// every element is one.
#[test]
fn an_extreme_sends_its_gradient_to_the_first_of_the_equal_elements() {
    let source = r#"
@grad
func whole(x: &Tensor<f32, [2, 2]>) -> f32 { x.max() * 3.0 + x.min() }

@grad
func rows(x: &Tensor<f32, [2, 2]>) -> f32 { x.max(axis: 1).sum() }

@grad
func rank_zero(x: &Tensor<f32, []>) -> f32 { x.max() * 2.0 }

func show(g: &Tensor<f32, [2, 2]>) { println("{g[0, 0]} {g[0, 1]} {g[1, 0]} {g[1, 1]}") }

func main() -> i32 {
    val tied: Tensor<f32, [2, 2]> = [[1.0, 4.0], [4.0, 1.0]]
    show(&grad(whole(&tied)).1)
    val level: Tensor<f32, [2, 2]> = [[5.0, 5.0], [2.0, 2.0]]
    show(&grad(rows(&level)).1)
    val nan = 0.0f32 / 0.0
    val holed: Tensor<f32, [2, 2]> = [[nan, 7.0], [nan, nan]]
    show(&grad(rows(&holed)).1)
    show(&grad(whole(&holed)).1)
    val none: Tensor<f32, [2, 2]> = [[nan, nan], [nan, nan]]
    show(&grad(whole(&none)).1)
    val one: Tensor<f32, []> = Tensor::scalar(3.0)
    println("{grad(rank_zero(&one)).1.item()}")
    0
}
"#;
    assert_eq!(
        stdout_of("extreme_ties.nr", source),
        "1.0 3.0 0.0 0.0\n1.0 0.0 1.0 0.0\n0.0 1.0 1.0 0.0\n0.0 4.0 0.0 0.0\n\
         4.0 0.0 0.0 0.0\n2.0\n"
    );
}

/// One computation, `3 max(x)` plus twice the kept elements plus the gathered ones, reached
/// through every form that lowers differently. All print one gradient, worked out by hand:
/// `[0, 3, 0, 0] + [0, 2, 2, 2] + [1, 0, 2, 0]`.
#[test]
fn every_form_of_a_selection_gives_one_gradient() {
    let source = r#"
func inner(x: &Tensor<f32, [4]>) -> f32 {
    val ids: Tensor<i32, [3]> = [2, 0, 2]
    x.max() * 3.0 + (x > 1.5).select(x * 2.0, 0.0).sum() + x.gather(ids).sum()
}

func sized<N>(x: &Tensor<f32, [N]>) -> f32 {
    val ids: Tensor<i32, [3]> = [2, 0, 2]
    x.max() * 3.0 + (x > 1.5).select(x * 2.0, 0.0).sum() + x.gather(ids).sum()
}

@grad
func tail(x: &Tensor<f32, [4]>) -> f32 {
    val ids: Tensor<i32, [3]> = [2, 0, 2]
    x.max() * 3.0 + (x > 1.5).select(x * 2.0, 0.0).sum() + x.gather(ids).sum()
}

@grad
func bound(x: &Tensor<f32, [4]>) -> f32 {
    val top = x.max()
    val mask = x > 1.5
    val kept = mask.select(x * 2.0, 0.0)
    val ids: Tensor<i32, [3]> = [2, 0, 2]
    val taken = x.gather(&ids)
    val total = top * 3.0 + kept.sum() + taken.sum()
    total
}

@grad
func branched(x: &Tensor<f32, [4]>, k: i32) -> f32 {
    if k > 0 {
        match k {
            1 => inner(x),
            _ => 0.0
        }
    } else {
        x.sum()
    }
}

@grad
func called(x: &Tensor<f32, [4]>) -> f32 { inner(x) }

@grad
func generic(x: &Tensor<f32, [4]>) -> f32 { sized(x) }

@grad
func closed(x: &Tensor<f32, [4]>) -> f32 {
    val f = |t: &Tensor<f32, [4]>| -> f32 { inner(t) }
    f(x)
}

func show(l: f32, g: &Tensor<f32, [4]>) { println("{l} {g[0]} {g[1]} {g[2]} {g[3]}") }

func main() -> i32 {
    val x: Tensor<f32, [4]> = [1.0, 4.0, 2.0, 4.0]
    val (l, g) = grad(tail(&x))
    show(l, &g)
    val (l, g) = grad(bound(&x))
    show(l, &g)
    val (l, g) = grad(branched(&x, 1))
    show(l, &g)
    val (l, g) = grad(called(&x))
    show(l, &g)
    val (l, g) = grad(generic(&x))
    show(l, &g)
    val (l, g) = grad(closed(&x))
    show(l, &g)
    0
}
"#;
    assert_eq!(
        stdout_of("selection_forms.nr", source),
        "37.0 1.0 5.0 4.0 2.0\n".repeat(6)
    );
}

const LOOPED: &str = r#"
    mut h: Tensor<f32, [4]> = Tensor::zeros()
    for i in 0..3 {
        val r = m[ids[i], ..]
        h = (&r > &h).select(&r, &h * 0.5)
        h = Tensor::concat([h[1..4], h[0..1]], axis: 0)
    }
    h.sum() + h.max() + m.gather(ids).max(axis: 0).sum() + m.sort(axis: 0)[0, 1]
"#;

/// Positions and masks a loop stores, or `@checkpoint` works out again. The gradient was
/// followed through the three iterations by hand.
#[test]
fn a_loop_of_selections_gives_one_gradient_with_and_without_checkpoint() {
    let source = format!(
        r#"
@grad
func stored(m: &Tensor<f32, [3, 4]>, ids: &Tensor<i32, [3]>) -> f32 {{{LOOPED}}}

@grad
@checkpoint
func rerun(m: &Tensor<f32, [3, 4]>, ids: &Tensor<i32, [3]>) -> f32 {{{LOOPED}}}

@checkpoint
func block(m: &Tensor<f32, [3, 4]>, ids: &Tensor<i32, [3]>) -> f32 {{{LOOPED}}}

@grad
func outer(m: &Tensor<f32, [3, 4]>, ids: &Tensor<i32, [3]>) -> f32 {{ block(m, ids) }}

func show(l: f32, g: &Tensor<f32, [3, 4]>) {{
    print("{{l}}")
    for r in g {{ print(" | {{r[0]}} {{r[1]}} {{r[2]}} {{r[3]}}") }}
    println("")
}}

func main() -> i32 {{
    val m: Tensor<f32, [3, 4]> = [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0], [2.5, 0.5, 2.25, 0.25]]
    val ids: Tensor<i32, [3]> = [1, 0, 2]
    val (l, g) = grad(stored(&m, &ids))
    show(l, &g)
    val (l, g) = grad(rerun(&m, &ids))
    show(l, &g)
    val (l, g) = grad(outer(&m, &ids))
    show(l, &g)
    0
}}
"#
    );
    assert_eq!(
        stdout_of("selection_loop.nr", &source),
        "24.0 | 0.0 0.0 1.5 1.0 | 1.0 1.25 0.0 0.0 | 2.0 1.0 1.0 0.0\n".repeat(3)
    );
}

/// A dropout mask drawn in the body is the one the plain call draws, once per iteration, and
/// the gradient is the mask: the loss is linear in `x`, so it equals `<g, x>`.
#[test]
fn a_random_tensor_is_a_constant_drawn_once() {
    let source = r#"
@grad(wrt: [x])
func dropout(x: &Tensor<f32, [64]>, rng: Rng) -> f32 {
    mut r = rng
    mut t = 0.0f32
    for _ in 0..3 {
        val keep = Tensor::<f32, [64]>::random_uniform(&mut r, low: 0.0, high: 1.0)
        t += ((keep < 0.5).select(x, 0.0) * 2.0).sum()
    }
    t
}

func main() -> i32 {
    val x = Tensor::<f32, [64]>::ones()
    val plain = dropout(&x, Rng::seed(7))
    val (l, g) = grad(dropout(&x, Rng::seed(7)))
    println("{l == plain} {l == (&g * &x).sum()} {g.max() > g.min()}")
    0
}
"#;
    assert_eq!(stdout_of("dropout.nr", source), "true true true\n");
}

/// The rules allocate positions, masks and picked copies, and add into a sum in place.
#[test]
fn selections_free_what_they_allocate_at_both_orders() {
    let test = CompileTest::new();
    let source = r#"
@grad(order: 2)
func loss(m: &Tensor<f32, [3, 2]>, ids: &Tensor<i32, [2]>) -> f32 {
    mut t = 0.0f32
    for i in 0..2 {
        val r = m[ids[i], ..]
        t += (&r * &r).sum()
    }
    val (top, _) = m.topk(k: 1, axis: 0)
    val s = m.sort(axis: 1)
    val g = m.gather(ids)
    val both = Tensor::stack([&g, &g], axis: 0)
    val kept = (&s > 2.0).select(&s * &s, 0.0)
    t + (&top * &top).sum() + kept.sum() + both.sum() + m.max() * m.min()
}

func main() -> i32 {
    val m: Tensor<f32, [3, 2]> = [[1.0, 2.0], [5.0, 4.0], [3.0, 6.0]]
    val ids: Tensor<i32, [2]> = [2, 0]
    mut total = 0.0f32
    for _ in 0..3 {
        val (l, g, h) = grad(loss(&m, &ids))
        total = l + g.sum() + h.sum()
    }
    println("{total}")
    // 50 + 61 + 86 + 24 + 6 = 227; the gradient sums to 24 + 22 + 36 + 8 + 7 = 97; the
    // Hessian to 8 + 4 + 8 + 2 = 22.
    if total == 346.0 { 0 } else { 1 }
}
"#;
    assert_eq!(test.run_leak_checked("selection_leaks.nr", source), 0);
}

/// A row's adjoint is added where the row was, by a vectorized loop. A zero tensor per read
/// would make a loop over rows quadratic.
#[test]
fn a_row_is_added_in_place_by_a_vectorized_loop() {
    let test = CompileTest::new();
    let source = r#"
@grad
func loss(w: &Tensor<f32, [256, 64]>, n: i32) -> f32 {
    mut t = 0.0f32
    for i in 0..n {
        val r = w[i, ..]
        t += (&r * &r).sum()
    }
    t
}

func main() -> i32 {
    val (l, g) = grad(loss(&Tensor::ones(), 256))
    (l + g[3, 3]) as i32
}
"#;
    let source_path = test.write_source("row_adjoint.nr", source);
    let ir_path = source_path.with_extension("ll");
    let output = Command::new(neuroc_path())
        .args(["compile", "--emit", "llvm-ir", "-O3", "-o"])
        .arg(&ir_path)
        .arg(&source_path)
        .output()
        .expect("run neuroc");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let ir = std::fs::read_to_string(&ir_path).expect("read IR");
    let (_, body) = ir
        .split_once("define void @neuro.fn.__ad_region0(")
        .expect("a function adds a row");
    let body = body.split("\n}").next().unwrap_or(body);
    assert!(body.contains("fadd <"), "{body}");
    assert!(!body.contains("alloc("), "{body}");
}
