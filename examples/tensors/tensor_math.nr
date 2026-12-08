// Elementwise math: `.exp()`, `.log()`, `.sqrt()`, `.tanh()`, `.sin()`, `.cos()`, `.erf()`,
// `.abs()`, `.pow(p)` and `.clamp(lo, hi)`. They are methods on every float scalar and on a
// float tensor. A tensor applies them element by element into a fresh tensor of the same
// shape, and a scalar returns a scalar. `.pow(p)` takes its exponent and `.clamp(lo, hi)` its
// bounds as scalars of the element type. The receiver is read, not moved. Out-of-domain inputs follow IEEE 754 and are not diagnosed: `.log()` of 0 is
// `-inf`, and `.sqrt()` of a negative is NaN. `f16` and `bf16` compute in `f32` and round
// once. On the host `.exp()`, `.log()`, `.tanh()`, `.sin()`, `.cos()`, `.erf()` and `.pow(p)` are
// Neuro's own, within one unit in the last place, so a tensor element and the scalar call give
// the same bits on every OS. In a `@grad` body each is differentiated by its own rule (see
// `integration/training/logistic_fit.nr`).

// A borrowed receiver: `x` stays with the caller.

func softplus_total(x: &Tensor<f64, [3]>) -> f64 {
    (x.exp() + 1.0).log().sum()
}

// GELU, the activation transformers use: `x * (1 + erf(x / sqrt 2)) / 2`.
func gelu(x: &Tensor<f64, [3]>) -> Tensor<f64, [3]> {
    x * ((x * 0.7071067811865476).erf() + 1.0) * 0.5
}

func main() -> i32 {
    val a: f64 = 3.0
    val b: f64 = 4.0
    val hypotenuse = (a * a + b * b).sqrt()
    println("hypotenuse {hypotenuse}")
    println("e^1 = {(1.0).exp():.6}, ln 10 = {(10.0).log():.6}, 2^10 = {(2.0).pow(10.0)}")

    val x: Tensor<f64, [3]> = [-1.0, 0.0, 2.0]
    val magnitude = x.abs()
    val squashed = x.tanh()
    val squared = x.pow(2.0)
    println("abs   [{magnitude[0]}, {magnitude[1]}, {magnitude[2]}]")
    println("tanh  [{squashed[0]:.4}, {squashed[1]:.4}, {squashed[2]:.4}]")
    println("x^2   [{squared[0]}, {squared[1]}, {squared[2]}]")
    println("softplus total {softplus_total(&x):.4}, x still sums to {x.sum()}")
    val g = gelu(&x)
    val clipped = x.clamp(-0.5, 1.5)
    println("gelu  [{g[0]:.4}, {g[1]:.4}, {g[2]:.4}]")
    println("clamp [{clipped[0]}, {clipped[1]}, {clipped[2]}]")
    val turn: f64 = 3.141592653589793 / 3.0
    println("sin {turn.sin():.4}, cos {turn.cos():.4}")

    // The tensor form and the scalar form are one library: element for element, the same bits.
    val grid: Tensor<f32, [4]> = [-2.0f32, -0.5f32, 0.75f32, 3.0f32]
    val waves = grid.sin()
    mut same = 0
    for i in 0..4 {
        if waves[i] == grid[i].sin() {
            same += 1
        }
    }
    println("tensor sin matches the scalar sin at {same} of 4 elements")

    val halves: Tensor<bf16, [2]> = [9.0bf16, 25.0bf16]
    val roots = halves.sqrt()
    println("bf16 roots [{roots[0] as f32}, {roots[1] as f32}]")

    val zero: f64 = 0.0
    println("log 0 = {zero.log()}, sqrt -1 is NaN: {(zero - 1.0).sqrt().is_nan()}")
    return hypotenuse as i32 + (roots[1] as f32) as i32
}
