// Control flow inside a `@grad` body. The model is a list of enum layers: the loss walks it
// with `for`, picks each layer's operation with `match`, skips a disabled layer with
// `continue` and stops at `Layer::End` with `break`. The derivative follows the path the
// call took, so the same loss trains with or without the middle layer.

enum Layer {
    // Multiplies by the weight at a position.
    Weight(i32),
    Shift(f32),
    Square,
    Disabled,
    End
}

// The weight a layer scales by, `None` for a layer that has none.
func weight_of(w: &Tensor<f32, [2]>, layer: &Layer) -> Option<f32> {
    match layer {
        Layer::Weight(at) => Option::Some(w[at]),
        _ => Option::None
    }
}

func forward(w: &Tensor<f32, [2]>, layers: &[Layer], x: &Tensor<f32, [4]>) -> Tensor<f32, [4]> {
    mut h = x * 1.0
    for layer in layers {
        val Option::Some(k) = weight_of(w, layer) else {
            h = match layer {
                Layer::Shift(by) => &h + by,
                Layer::Square => &h * &h,
                Layer::End => { break },
                _ => { continue }
            }
            continue
        }
        h = &h * k
    }
    h
}

// The mean squared error, capped by an early `return` for a model that has blown up.
@grad(wrt: [w])
func loss(w: &mut Tensor<f32, [2]>, layers: &[Layer], y: &Tensor<f32, [4]>) -> Tensor<f32, []> {
    val x: Tensor<f32, [4]> = [-1.0, 0.0, 1.0, 2.0]
    val error = forward(w, layers, &x) - y
    val mean = (&error * &error).mean()
    if mean > 1000.0 { return Tensor::scalar(1000.0) }
    Tensor::scalar(mean)
}

func train(layers: &[Layer], y: &Tensor<f32, [4]>) -> i32 {
    mut w: Tensor<f32, [2]> = [0.4, 2.0]
    mut steps = 0
    loop {
        val l = loss(&mut w, layers, y)
        if l.item() < 0.001 { break }
        l.backward()
        w -= w.grad() * 0.005
        steps += 1
    }
    println("{steps} steps: w = [{w[0]:.2}, {w[1]:.2}]")
    steps
}

func main() -> i32 {
    // 3 (x / 2 + 1)^2, with a layer after the end that never runs.
    val curved = [
        Layer::Weight(0), Layer::Shift(1.0), Layer::Square, Layer::Weight(1), Layer::End,
        Layer::Shift(100.0)
    ]
    val a = train(&curved, &[0.75, 3.0, 6.75, 12.0])

    // The same loss without the square: 3 (x / 2 + 1).
    val straight = [Layer::Weight(0), Layer::Shift(1.0), Layer::Disabled, Layer::Weight(1)]
    val b = train(&straight, &[1.5, 3.0, 4.5, 6.0])
    return (a + b) % 256
}
