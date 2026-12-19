// A growth curve fitted by Newton's method through recursion. Integration example:
// `@grad(order: 2)` with `.hessian()`, a recursive helper differentiated twice, a closure
// over a tensor of the loss, a recursive helper that takes a function value, `pool` around
// every step, a `Vec` of `Copy` structs recording the run, and string interpolation.

// (1 + r)^t, compounding one period per call.
func compound(r: f32, t: i32) -> f32 {
    if t == 0 { return 1.0 }
    (1.0 + r) * compound(r, t - 1)
}

// f applied n times, so `repeat(square, x, 1)` is x^2.
func repeat(f: (f32) -> f32, x: f32, n: i32) -> f32 {
    if n == 0 { return x }
    repeat(f, f(x), n - 1)
}

func square(v: f32) -> f32 { v * v }

// p is (a, r): the model is a (1 + r)^t, fitted to four yearly values of 2 (1.1)^t.
@grad(order: 2)
func fit_loss(p: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val a = p[0]
    val r = p[1]
    val e1 = a * compound(r, 1) - 2.2
    val e2 = a * compound(r, 2) - 2.42
    val e3 = a * compound(r, 3) - 2.662
    val e4 = a * compound(r, 4) - 2.9282
    // A light pull towards a = 2, read through a closure that borrows `prior`.
    val prior: Tensor<f32, [2]> = [2.0, 0.1]
    val pull = || ((p - prior.clone()) * (p - prior.clone())).sum()
    val errors = repeat(square, e1, 1) + repeat(square, e2, 1) + square(e3) + square(e4)
    return Tensor::scalar(errors + pull() * 0.001)
}

@derive(Copy, Clone)
struct Step {
    loss: f32,
    a: f32,
    r: f32
}

func main() -> i32 {
    mut p: Tensor<f32, [2]> = [1.8, 0.13]
    mut history: Vec<Step> = Vec::new()
    for _ in 0..6 {
        mut measured = 0.0f32
        val (a, r) = (p[0], p[1])
        pool {
            val loss = fit_loss(&mut p)
            loss.backward()
            val (g0, g1) = (p.grad()[0], p.grad()[1])
            val (h00, h01) = (p.hessian()[0, 0], p.hessian()[0, 1])
            val (h10, h11) = (p.hessian()[1, 0], p.hessian()[1, 1])
            // The Newton step solves H d = g for the 2 x 2 Hessian.
            val det = h00 * h11 - h01 * h10
            measured = loss.item()
            p[0] = p[0] - (h11 * g0 - h01 * g1) / det
            p[1] = p[1] - (h00 * g1 - h10 * g0) / det
        }
        history.push(Step { loss: measured, a: a, r: r })
    }
    for i in 0..history.len() {
        val s = history[i]
        println("step {i}: loss {s.loss:.6}, a = {s.a:.4}, r = {s.r:.4}")
    }
    println("a = {p[0]:.4}, r = {p[1]:.4}")
    return (p[1] * 100.0 + 0.5) as i32
}
