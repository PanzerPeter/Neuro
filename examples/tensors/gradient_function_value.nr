// Gradients through a recursive helper that takes a function value. `iterate(f, x, n)`
// applies `f` to `x` n times by recursion. Each function passed to it gets its own
// derivative of `iterate`, shared by every call that passes the same function, and a
// closure's captured parameters get their gradients like any other input.

func iterate(f: (f32) -> f32, x: f32, n: i32) -> f32 {
    if n == 0 { return x }
    iterate(f, f(x), n - 1)
}

func damp(v: f32) -> f32 {
    v * 0.9
}

// Fits the affine map `v -> c[0] * v + c[1]` so that applying it twice, then damping
// the result once, sends x to 0.225 x + 1.35: the twice-applied map is 0.25 x + 1.5,
// which c = [0.5, 1.0] gives.
@grad
func fit(c: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val a = c[0]
    val b = c[1]
    val xs: Tensor<f32, [4]> = [-2.0, 0.0, 1.0, 3.0]
    mut total = 0.0f32
    for k in 0..4 {
        val twice = iterate(|v| a * v + b, xs[k], 2)
        val error = iterate(damp, twice, 1) - (0.225 * xs[k] + 1.35)
        total = total + error * error
    }
    return Tensor::scalar(total)
}

func main() -> i32 {
    mut c: Tensor<f32, [2]> = [0.4, 0.8]
    mut steps = 0
    mut loss = fit(&mut c).sum()
    while loss > 0.000001 && steps < 2000 {
        val l = fit(&mut c)
        l.backward()
        c -= c.grad() * 0.01
        loss = l.sum()
        steps = steps + 1
    }
    println("{steps} steps, loss {loss:.6}, c = [{c[0]:.3}, {c[1]:.3}]")
    return steps % 256
}
