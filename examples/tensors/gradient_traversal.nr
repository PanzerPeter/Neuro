// Gradients through `.map` and `.zip` over a 2048-element tensor. Each traversal is
// differentiated as a traversal of its own: the function's derivative runs once per
// element, so a larger tensor makes a longer loop, not a larger derivative. A closure's
// captured value (`shift` here) gets the sum of its partials over every element.

func soften(v: f32) -> f32 {
    v - v * v * v * 0.1
}

// A gain per pixel and one shared shift, fitted so that every softened pixel reads 0.6.
@grad
func fit(gain: &mut Tensor<f32, [32, 64]>, bias: &mut Tensor<f32, [1]>) -> Tensor<f32, []> {
    val pixels = Tensor::<f32, [32, 64]>::ones() * 0.5f32
    val shift = bias[0]
    val scaled = gain.zip(pixels, |g: f32, p: f32| -> f32 { g * p })
    val out = scaled.map(|v: f32| -> f32 { soften(v) + shift })
    val errors = out.map(|o: f32| -> f32 { (o - 0.6) * (o - 0.6) })
    return Tensor::scalar(errors.sum() / 2048.0)
}

func main() -> i32 {
    mut gain = Tensor::<f32, [32, 64]>::ones() * 0.2f32
    mut bias: Tensor<f32, [1]> = [0.0]
    mut steps = 0
    mut loss = fit(&mut gain, &mut bias).sum()
    while loss > 0.000001 && steps < 500 {
        val l = fit(&mut gain, &mut bias)
        l.backward()
        gain -= gain.grad() * 1000.0
        bias -= bias.grad() * 0.5
        loss = l.sum()
        steps = steps + 1
    }
    println("{steps} steps, loss {loss:.6}, gain {gain[0, 0]:.3}, shift {bias[0]:.3}")
    return steps % 256
}
