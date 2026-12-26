// Gradients through a 20,000-step recurrence `h = tanh(W h + u x)` under `@checkpoint`: the
// states of some steps are kept, and the reverse pass runs each stretch between them again.

@checkpoint
func run(w: &Tensor<f32, [64, 64]>, u: &Tensor<f32, [64]>, steps: i32) -> Tensor<f32, [64]> {
    mut h: Tensor<f32, [64]> = Tensor::zeros()
    for t in 0..steps {
        h = (einsum("ij,j->i", w, &h) + u * 0.5).tanh()
    }
    h
}

@grad(wrt: [w, u])
func loss(
    w: &mut Tensor<f32, [64, 64]>,
    u: &mut Tensor<f32, [64]>,
    steps: i32,
) -> Tensor<f32, []> {
    val h = run(w, u, steps)
    Tensor::scalar((&h * &h).sum())
}

func main() -> i32 {
    mut w: Tensor<f32, [64, 64]> = Tensor::<f32, [64, 64]>::identity() * 0.875
    mut u: Tensor<f32, [64]> = Tensor::<f32, [64]>::ones() * 0.125
    mut total = 0.0f32
    for round in 0..4 {
        val l = loss(&mut w, &mut u, 20000)
        l.backward()
        total = l.sum() + w.grad()[3, 5] + u.grad()[2]
        w = &w - w.grad() * 0.0001
    }
    println("{total:.3}")
    0
}
