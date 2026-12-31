// Gradients through `.map`, `.zip` and `.reduce` over a million elements, each function reading
// a small tensor that is differentiated too.

@grad
func loss(w: &Tensor<f32, [1024, 1024]>, k: &Tensor<f32, [4]>) -> Tensor<f32, []> {
    val a = w.map(|x| x * x * k[0] + x * k[1])
    val b = w.zip(a, |x, y| x * y * k[2])
    Tensor::scalar(b.reduce(0.0f32, |acc, x| acc * k[3] + x))
}

func main() -> i32 {
    mut w = Tensor::<f32, [1024, 1024]>::ones() * 0.5
    mut k: Tensor<f32, [4]> = [0.5, 0.25, 2.0, 0.999999]
    mut total = 0.0f32
    for round in 0..50 {
        val (l, g) = grad(loss(&w, &k))
        total = l.sum() + g.w[1023, 1023] + g.k[0]
        w = &w - &g.w * 0.0001
    }
    println("{total / 100000.0:.2}")
    0
}
