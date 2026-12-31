// What `grad(...)` returns. It takes a call to a `@grad` function and gives back the call's value
// and its gradient, an ordinary value the program owns. With one differentiated parameter the
// gradient has that parameter's type. With several it is a struct named after the function,
// which a signature can name. The loss may be a plain number, and so may its parameters.

// One number in, one number out: the gradient is an `f64`.
@grad
func cube(x: f64) -> f64 {
    x * x * x
}

// Two differentiated numbers: the gradient is `miss::Grad`, with the fields `slope` and `offset`.
@grad(wrt: [slope, offset])
func miss(slope: f64, offset: f64, x: f64, y: f64) -> f64 {
    val error = slope * x + offset - y
    error * error
}

// Gradients of separate samples add up like any other values.
func add(total: &mut miss::Grad, sample: &miss::Grad) {
    total.slope += sample.slope
    total.offset += sample.offset
}

// One tensor: the gradient is a `Tensor<f32, [2]>`.
@grad(wrt: [w])
func batch_loss(w: &Tensor<f32, [2]>, batch: &Tensor<f32, [2]>) -> f32 {
    val error = w * batch - 1.0
    (&error * &error).sum()
}

func main() -> i32 {
    // d/dx x^3 = 3x^2, which is 12 at 2.
    val (value, slope) = grad(cube(2.0))
    println("cube: {value} rising by {slope}")

    // Fit y = 2x + 1 by the gradient summed over four samples.
    val xs = [0.0, 1.0, 2.0, 3.0]
    mut line = (0.0, 0.0)
    for _ in 0..200 {
        mut total = grad(miss(line.0, line.1, xs[0], 1.0)).1
        for i in 1..4 {
            val (_, sample) = grad(miss(line.0, line.1, xs[i], 2.0 * xs[i] + 1.0))
            add(&mut total, &sample)
        }
        line = (line.0 - 0.05 * total.slope, line.1 - 0.05 * total.offset)
    }
    println("line: y = {line.0:.3}x + {line.1:.3}")

    // Two batches, one update: the second gradient is added to the first.
    mut w: Tensor<f32, [2]> = [0.0, 0.0]
    val first: Tensor<f32, [2]> = [1.0, 2.0]
    val second: Tensor<f32, [2]> = [3.0, 1.0]
    mut summed = grad(batch_loss(&w, &first)).1
    summed += grad(batch_loss(&w, &second)).1
    // At w = 0 each batch gives -2 * batch, so the sum is [-8, -6].
    println("summed: [{summed[0]}, {summed[1]}]")
    w -= summed * 0.125
    println("weights: [{w[0]}, {w[1]}]")
    return slope as i32
}
