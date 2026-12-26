// The gradient of a long recurrence. A derivative stores what its reverse pass reads, one
// record per iteration, so the loop body runs once and a loop of 300 steps costs 300 steps.
// The `@no_grad` progress line shows it: one call of the loss prints each mark once.

// One step of a leaky integrator, the state and its running energy.
func leak(state: f32, input: f32, decay: f32) -> (f32, f32) {
    val next = state * decay + input
    (next, next * next)
}

@no_grad
func mark(step: i32) { print("[{step}] ") }

// `p` is (decay, gain). The state is compared with the target every `stride` steps, a
// number the caller picks at run time.
@grad
func fit(p: &mut Tensor<f32, [2]>, target: f32, stride: i32, verbose: bool) -> Tensor<f32, []> {
    mut state = 0.0f32
    mut energy = 0.0f32
    mut total = 0.0f32
    for window in (0..300).step(stride) {
        if verbose { mark(window) }
        for t in 0..stride {
            val (next, spent) = leak(state, p[1], p[0])
            state = next
            energy = energy + spent
        }
        val error = state - target
        total = total + error * error
    }
    Tensor::scalar(total * 0.1 + energy * 0.00001)
}

func main() -> i32 {
    mut p: Tensor<f32, [2]> = [0.5, 0.1]
    val first = fit(&mut p, 2.0, 100, true)
    first.backward()
    println("loss {first.item():.3}, gradient ({p.grad()[0]:.3}, {p.grad()[1]:.3})")

    mut steps = 0
    mut loss = first.item()
    while loss > 0.02 && steps < 200 {
        val l = fit(&mut p, 2.0, 100, false)
        l.backward()
        p -= p.grad() * 0.02
        loss = l.item()
        steps += 1
    }
    println("{steps} steps, the state settles at {p[1] / (1.0 - p[0]):.2}")
    return steps
}
