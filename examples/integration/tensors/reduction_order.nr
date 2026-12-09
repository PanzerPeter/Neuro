// Float reductions in the language's fixed order. Integration example: `.sum()`, `.mean()` and
// `.max()` folding a run in 32 lanes and a halving tree, the same bits through a `?B` dynamic
// run, a static one, an axis reduction and a `Float`-generic function, `keep:` reductions
// broadcasting back in a softmax, `.argmax(axis:)` reading its winners, a GELU whose `.erf()`
// gives every element the scalar method's bits, a run past 4096 folding in 4096 lanes
// first, and seeded random weights whose mean prints in the digits of its own type and
// reads back from that text as the same value.

// Element `i` is `((37 i) mod 101) / 7.3`, uneven enough that the order of the additions
// shows in the last bits.
func values(n: u64) -> Tensor<f32, [?]> {
    mut x = Tensor::<f32, [?]>::zeros(dims: [n])
    mut i: u64 = 0
    while i < n {
        x[i] = ((i * 37) % 101) as f32 / 7.3
        i += 1
    }
    x
}

func mean_of<T: Float>(x: &Tensor<T, [?B]>) -> T {
    x.mean()
}

func main() -> i32 {
    // The same 100 values in a dynamic run and a static row fold in the same lanes.
    val run = values(100)
    mut row = Tensor::<f32, [1, 100]>::zeros()
    mut logits = Tensor::<f32, [2, 100]>::zeros()
    mut i: u64 = 0
    while i < 100 {
        row[0, i] = run[i]
        logits[0, i] = run[i] / 10.0
        logits[1, i] = run[i] / 5.0
        i += 1
    }
    println("dynamic sum = {run.sum()}, static sum = {row.sum()}, row sum = {row.sum(axis: 1)[0]}")
    println("mean through a generic = {mean_of(&run)}")

    // A softmax: the row maximum and the row total keep their axis and broadcast back.
    val peaks = logits.max(axis: 1, keep: true)
    val e = (&logits - &peaks).exp()
    val totals_kept = e.sum(axis: 1, keep: true)
    val p = &e / &totals_kept
    val winners = p.argmax(axis: 1)
    val totals = p.sum(axis: 1)
    println("winners {winners[0]} and {winners[1]}, probabilities summing to {totals[0]:.4} and {totals[1]:.4}")

    // GELU through `.erf()`: host math is the same library in a tensor loop and in a scalar
    // call, so every element matches the scalar form bit for bit, and the total folds in lanes.
    val gelu = &row * ((&row * 0.70710677f32).erf() + 1.0f32) * 0.5f32
    mut agree: u64 = 0
    i = 0
    while i < 100 {
        val v = row[0, i]
        if gelu[0, i] == v * ((v * 0.70710677f32).erf() + 1.0f32) * 0.5f32 {
            agree += 1
        }
        i += 1
    }
    println("gelu total = {gelu.sum()}, {agree} of 100 elements match the scalar form")

    // Past 4096 elements: 4096 lanes, then their totals folded in 32.
    println("long sum = {values(10000).sum()}")

    // `{x}` prints the shortest text that reads back as the same value of x's own type, so a
    // log line is a checkpoint: parsing it returns the bits, in `f32` and in `f16`.
    mut rng = Rng::seed(7)
    val w = Tensor::<f32, [64, 64]>::random_normal(&mut rng, mean: 0.0f32, std: 0.02f32)
    val m = w.mean()
    val half = w.cast::<f16>().mean()
    val m_back = "{m}".parse::<f32>() ?? 0.0f32
    val half_back = "{half}".parse::<f16>() ?? 0.0f16
    println("weight mean {m} in f32, {half} in f16, both read back: {m_back == m && half_back == half}")
    return winners[0] + winners[1]
}
