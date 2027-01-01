// The Hessian of a loss with respect to the 16 inputs of a 2,000-step recurrence, each step two
// calls deep: `@grad(order: 2)`, whose every row runs the recurrence and its reverse pass once.

func mix(a: &Tensor<f64, [16, 16]>, h: &Tensor<f64, [16]>) -> Tensor<f64, [16]> {
    einsum("ij,j->i", a, h)
}

func cell(
    a: &Tensor<f64, [16, 16]>,
    h: &Tensor<f64, [16]>,
    x: &Tensor<f64, [16]>,
) -> Tensor<f64, [16]> {
    (mix(a, h) + x).tanh()
}

@grad(wrt: [x], order: 2)
func loss(a: &Tensor<f64, [16, 16]>, x: &Tensor<f64, [16]>, steps: i32) -> f64 {
    mut h: Tensor<f64, [16]> = Tensor::zeros()
    for t in 0..steps {
        h = cell(a, &h, x)
    }
    (&h * &h).sum()
}

func main() -> i32 {
    mut a: Tensor<f64, [16, 16]> = Tensor::zeros()
    for i in 0..16 {
        for j in 0..16 {
            a[i, j] = ((i * 5 + j * 3) % 7) as f64 * 0.02 - 0.04
        }
    }
    mut x: Tensor<f64, [16]> = Tensor::zeros()
    for i in 0..16 {
        x[i] = i as f64 * 0.05 - 0.3
    }
    mut total = 0.0
    for round in 0..30 {
        val (l, g, h) = grad(loss(&a, &x, 2000))
        total = l + g.sum() + h[3, 5] + h[7, 7]
        x = &x - &g * 0.001
    }
    println("{total:.6}")
    0
}
