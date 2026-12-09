// Random numbers come from an `Rng` the program seeds and passes where it is used. There is no
// hidden generator, so a run is reproducible from its seed. `Rng` is Philox 4x32 with 10
// rounds, a counter-based generator: every draw is a pure function of the seed, a stream number
// and a position, and a tensor fill gives element `i` the draw at the generator's position plus
// `i`. Drawing takes `&mut`, and `.clone()` is the only way two consumers see the same numbers.

// A layer initializer that borrows the caller's generator and moves it past its draws.
func init_weights(rng: &mut Rng) -> Tensor<f32, [4, 3]> {
    Tensor::<f32, [4, 3]>::random_normal(rng, mean: 0.0f32, std: 0.5f32)
}

func main() -> i32 {
    mut rng = Rng::seed(42)

    // A uniform `f64` in [0, 1), then the generator's (seed, stream, position).
    val coin = rng.uniform()
    val (seed, stream, position) = rng.state()
    println("coin {coin:.6} at seed {seed}, stream {stream}, position {position}")

    // Fills: normal with a mean and standard deviation, uniform over [low, high). Twelve
    // weights move the position twelve on.
    val w = init_weights(&mut rng)
    val bias = Tensor::<f64, [3]>::random_uniform(&mut rng, low: -1.0, high: 1.0)
    println("w[0, 0] {w[0, 0]:.6}, bias {bias[0]:.6} {bias[1]:.6} {bias[2]:.6}")
    println("position after the fills: {rng.state().2}")

    // A shuffled 0..n as `i32` indices, what a data loader reorders a dataset with.
    val order = rng.permutation(8)
    print("order")
    for k in 0..8 {
        print(" {order[k]}")
    }
    println("")

    // `.split()` hands out an independent stream and moves `rng` past one draw: one per layer,
    // per task or per epoch, and no two overlap.
    mut dropout_rng = rng.split()
    val mask = Tensor::<f32, [6]>::random_uniform(&mut dropout_rng, low: 0.0f32, high: 1.0f32)
    mut kept = 0
    for k in 0..6 {
        if mask[k] >= 0.5f32 {
            kept += 1
        }
    }
    println("split stream keeps {kept} of 6")

    // A checkpoint records `state()`, and `Rng::from_state` resumes exactly there.
    val saved = rng.state()
    val next = rng.uniform()
    mut resumed = Rng::from_state(saved)
    println("resumed draw matches: {resumed.uniform() == next}")

    // The same seed draws the same tensor.
    mut again = Rng::seed(42)
    again.uniform()
    val w2 = init_weights(&mut again)
    println("same seed, same weights: {w2[3, 2] == w[3, 2]}")
    return kept
}
