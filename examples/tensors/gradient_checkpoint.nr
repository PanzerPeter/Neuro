// A gradient that trades memory for time. A derivative keeps a record per loop iteration, so
// a long loop holds memory for all of them at once. `@checkpoint` on the function keeps the
// loop's state every so often instead, and the reverse pass runs the loop again one stretch at
// a time. The result is the same number; the `@no_grad` marks show the second run.

@no_grad
func mark(step: i32) -> f32 {
    if step % 100 == 0 { print("[{step}] ") }
    1.0
}

// A damped oscillator, 300 steps of it. `p` is (stiffness, damping).
@checkpoint
func swing(p: &Tensor<f32, [2]>, verbose: bool) -> f32 {
    mut position = 1.0f32
    mut speed = 0.0f32
    for step in 0..300 {
        val pull = -p[0] * position - p[1] * speed
        speed = speed + pull * 0.05
        position = position + speed * 0.05
        if verbose { position = position * mark(step) }
    }
    position
}

@grad
func miss(p: &mut Tensor<f32, [2]>, target: f32, verbose: bool) -> Tensor<f32, []> {
    val error = swing(p, verbose) - target
    Tensor::scalar(error * error)
}

func main() -> i32 {
    mut p: Tensor<f32, [2]> = [1.0, 0.1]
    val first = miss(&mut p, 0.25, true)
    first.backward()
    println("")
    println("miss {first.item():.4}, gradient ({p.grad()[0]:.3}, {p.grad()[1]:.3})")

    mut steps = 0
    mut last = first.item()
    while last > 0.0001 && steps < 200 {
        val l = miss(&mut p, 0.25, false)
        l.backward()
        p -= p.grad() * 0.01
        last = l.item()
        steps += 1
    }
    println("{steps} steps, the swing ends at {swing(&p, false):.2}")
    return steps
}
