// Second derivatives through a recursive helper. `@grad(order: 2)` fills `.hessian()` beside
// `.grad()`, and the helper is differentiated twice where it recurses, so Newton's method can
// minimise a polynomial written with it.

// x^n, by recursion on n.
func power(x: f32, n: i32) -> f32 {
    if n == 0 { return 1.0 }
    x * power(x, n - 1)
}

// f(x) = x^4 - 3 x^2 + x, so f'(x) = 4 x^3 - 6 x + 1 and f''(x) = 12 x^2 - 6.
@grad(order: 2)
func f(w: &mut Tensor<f32, [1]>) -> Tensor<f32, []> {
    val x = w[0]
    Tensor::scalar(power(x, 4) - 3.0 * power(x, 2) + x)
}

func main() -> i32 {
    mut w: Tensor<f32, [1]> = [2.0]
    for step in 0..5 {
        val value = f(&mut w)
        value.backward()
        val slope = w.grad()[0]
        val curvature = w.hessian()[0, 0]
        println("step {step}: x = {w[0]:.5}, f = {value.item():.5}, f' = {slope:.5}, f'' = {curvature:.4}")
        w[0] = w[0] - slope / curvature
    }
    // The local minimum near x = 1.13.
    return (w[0] * 100.0) as i32
}
