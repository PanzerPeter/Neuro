// Gradients through a recursive filter that fills its output one element at a time,
// `y[i] = a y[i-1] + b x[i]`, with respect to the signal and both coefficients.

@grad(wrt: [x, a, b])
func loss(x: &Tensor<f32, [1000000]>, a: f32, b: f32) -> f32 {
    mut y: Tensor<f32, [1000000]> = Tensor::zeros()
    y[0] = b * x[0]
    for i in 1..1000000 { y[i] = a * y[i - 1] + b * x[i] }
    (&y * &y).mean()
}

func main() -> i32 {
    mut x = Tensor::<f32, [1000000]>::ones() * 0.5
    mut total = 0.0f32
    for round in 0..40 {
        val (l, g) = grad(loss(&x, 0.75, 0.25))
        total = l + g.a + g.b + g.x[999999] * 1000000.0
        x -= &g.x * 0.5
    }
    println("{total:.2}")
    0
}
