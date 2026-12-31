// Gradients through a 500-step recurrence `h = tanh(W h + u x)`, whose reverse pass reads
// back the state of every step.

@grad(wrt: [w, u])
func loss(
    w: &Tensor<f32, [64, 64]>,
    u: &Tensor<f32, [64]>,
    xs: &Tensor<f32, [500, 64]>,
) -> Tensor<f32, []> {
    mut h: Tensor<f32, [64]> = Tensor::zeros()
    for x in xs {
        h = (einsum("ij,j->i", w, &h) + u * x).tanh()
    }
    Tensor::scalar((&h * &h).sum())
}

func main() -> i32 {
    mut w: Tensor<f32, [64, 64]> = Tensor::<f32, [64, 64]>::identity() * 0.875
    mut u: Tensor<f32, [64]> = Tensor::<f32, [64]>::ones() * 0.125
    val xs: Tensor<f32, [500, 64]> = Tensor::<f32, [500, 64]>::ones() * 0.5
    mut total = 0.0f32
    for round in 0..100 {
        val (l, g) = grad(loss(&w, &u, &xs))
        total = l.sum() + g.w[3, 5] + g.u[2]
        w = &w - &g.w * 0.0001
    }
    println("{total:.3}")
    0
}
