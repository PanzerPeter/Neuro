// Causal self-attention weights over a short sequence. Integration example: a triangle mask
// and `.select` inside a function generic over the float type and the sequence length, a
// row softmax with `keep:` reductions, `.argmax` read back through `.cast`, a mask counted
// and combined with `&`, and the results matched with tuple, struct and string patterns.
// The exit code counts the attended pairs whose weight passes the threshold.

struct Summary {
    focus: i32,
    strong: u64
}

// Position i may look at positions 0..=i only. Masked scores become -inf, so their weight
// after the softmax is exactly zero; the diagonal keeps every row non-empty.
func causal_softmax<T: Float, N>(scores: &Tensor<T, [N, N]>) -> Tensor<T, [N, N]> {
    val visible = Tensor::<bool, [N, N]>::lower_triangle()
    val masked = visible.select(scores, T::zero() - T::one() / T::zero())
    val peak = (&masked).max(axis: 1, keep: true)
    val shifted = &masked - &peak
    (&shifted).exp() / shifted.exp().sum(axis: 1, keep: true)
}

func summarize(weights: &Tensor<f32, [4, 4]>, threshold: f32) -> Summary {
    val last_row = weights[3, ..]
    val focus = (&last_row).argmax(axis: 0)
    val strong = (weights > threshold) & Tensor::<bool, [4, 4]>::lower_triangle()
    Summary { focus: focus.cast::<i32>().sum(), strong: strong.count() }
}

func describe(summary: &Summary) -> string {
    match (summary.focus, summary.strong) {
        (3, _) => "attends to itself",
        (0, 0) => "attends to the start, nothing strong",
        (f, s) => "attends to {f}, {s} strong"
    }
}

func level(mode: &string) -> f32 {
    match mode {
        "strict" => 0.5,
        "loose" => 0.2,
        _ => 1.0
    }
}

func main() -> i32 {
    val scores: Tensor<f32, [4, 4]> = [
        [1.0, 0.0, 0.0, 0.0],
        [2.0, 0.0, 9.0, 9.0],
        [0.0, 1.0, 1.0, 5.0],
        [1.0, 3.0, 0.0, 2.0]
    ]
    val weights = causal_softmax(&scores)
    println("row 1: {weights[1, 0]:.4} {weights[1, 1]:.4} {weights[1, 2]:.4} {weights[1, 3]:.4}")
    println("row 3: {weights[3, 0]:.4} {weights[3, 1]:.4} {weights[3, 2]:.4} {weights[3, 3]:.4}")
    println("each row sums to one: {((&weights).sum(axis: 1) - 1.0).abs().max() < 1e-6}")

    val wide: Tensor<f64, [2, 2]> = [[0.0, 7.0], [0.0, 0.0]]
    val halves = causal_softmax(&wide)
    println("f64, two positions: {halves[0, 0]} {halves[0, 1]} {halves[1, 0]} {halves[1, 1]}")

    mut strong_total: u64 = 0
    for mode in ["strict".clone(), "loose".clone()] {
        val summary = summarize(&weights, level(&mode))
        val Summary { focus: f, strong: s } = summary
        println("{mode}: {describe(&Summary { focus: f, strong: s })}")
        strong_total += s
    }
    strong_total as i32
}
