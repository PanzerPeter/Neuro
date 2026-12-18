// A forecaster fitted by gradient descent through recursion. Integration example: a
// recursive helper and a pair of mutually recursive ones inside a `@grad` loss, a closure
// reading a tensor it borrows from the loss, `.backward()` in a `pool` on every step, a `Vec`
// of `Copy` structs recording the run, and string interpolation. Each helper has one
// derivative, called from every place the loss calls the helper, and the recursion runs
// inside it the way it runs in the helper itself.

// Exponential smoothing as recursion: level(i) = a x(i) + (1 - a) level(i - 1).
func level(xs: &Tensor<f32, [8]>, a: f32, i: i32) -> f32 {
    if i == 0 { return xs[0] }
    a * xs[i] + (1.0 - a) * level(xs, a, i - 1)
}

// How much the error at step i counts: later steps count more, the weight alternating
// between two growth rates. A pair that calls each other, with no float input, so the
// derivative calls it as a constant.
func even_weight(i: i32) -> f32 {
    if i == 0 { return 1.0 }
    1.5 * odd_weight(i - 1)
}

func odd_weight(i: i32) -> f32 {
    if i == 0 { return 1.0 }
    1.25 * even_weight(i - 1)
}

// `p` is (a, trend): each step forecasts the next value as level + trend.
@grad
func forecast_loss(p: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val xs: Tensor<f32, [8]> = [1.0, 1.6, 2.1, 2.9, 3.4, 4.2, 4.8, 5.5]
    // A pull towards a = 0.5, trend = 0.5, read through a closure that borrows `center`.
    val center: Tensor<f32, [2]> = [0.5, 0.5]
    val shrink = || ((p - center.clone()) * (p - center.clone())).sum()
    mut total = 0.0f32
    for i in 0..7 {
        val error = level(&xs, p[0], i) + p[1] - xs[i + 1]
        total = total + even_weight(i) * error * error
    }
    return Tensor::scalar(total / 20.0 + shrink() * 0.01)
}

@derive(Copy, Clone)
struct Checkpoint {
    step: i32,
    loss: f32
}

func main() -> i32 {
    mut p: Tensor<f32, [2]> = [0.5, 0.0]
    mut history: Vec<Checkpoint> = Vec::new()
    mut step = 0
    while step < 300 {
        mut measured = 0.0f32
        pool {
            val loss = forecast_loss(&mut p)
            loss.backward()
            p -= p.grad() * 0.05
            measured = loss.item()
        }
        if step % 100 == 0 {
            history.push(Checkpoint { step: step, loss: measured })
        }
        step += 1
    }
    for i in 0..history.len() {
        val mark = history[i]
        println("step {mark.step:>3}: loss {mark.loss:.4}")
    }
    println("a = {p[0]:.3}, trend = {p[1]:.3}")
    // The trend lands above the mean step of the data, about 0.64, to make up for the
    // lag of the smoothed level behind the latest value.
    return (p[1] * 10.0) as i32
}
