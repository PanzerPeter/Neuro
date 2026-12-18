// Gradients through recursive functions. A `@grad` body may call a function that calls
// itself, or two functions that call each other. Each callee gets one derivative, shared by
// every call site, and the recursion runs inside it the way it runs in the function.

// Horner's rule as recursion: c[i] + x * (c[i + 1] + x * (...)).
func horner(c: &Tensor<f32, [3]>, x: f32, i: i32) -> f32 {
    if i == 2 { return c[2] }
    c[i] + x * horner(c, x, i + 1)
}

// The squared error of the quadratic `c` against y = 1 + 2x - x^2 at four points.
@grad
func fit(c: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    val xs: Tensor<f32, [4]> = [-1.0, 0.0, 1.0, 2.0]
    val ys: Tensor<f32, [4]> = [-2.0, 1.0, 2.0, 1.0]
    mut total = 0.0f32
    for k in 0..4 {
        val error = horner(c, xs[k], 0) - ys[k]
        total = total + error * error
    }
    return Tensor::scalar(total)
}

func main() -> i32 {
    mut c: Tensor<f32, [3]> = [0.0, 0.0, 0.0]
    mut steps = 0
    mut loss = fit(&mut c).sum()
    while loss > 0.0001 {
        val l = fit(&mut c)
        l.backward()
        c -= c.grad() * 0.02
        loss = l.sum()
        steps = steps + 1
    }
    println("{steps} steps, c = [{c[0]:.3}, {c[1]:.3}, {c[2]:.3}]")
    return steps % 256
}
