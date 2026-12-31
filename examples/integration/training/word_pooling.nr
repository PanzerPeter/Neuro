// A sentence classifier with an embedding table. Each sentence is four word numbers; the
// table rows of its words are rectified, max-pooled over the sentence, joined with a feature
// of the sentence itself, and scored against two classes. Words 1 and 2 mark the class.
//
// Features meeting here: `.gather`, a mask with `.select`, `.max(axis:)` and `Tensor::concat`
// inside one `@grad` loss, dropout drawn from an `Rng` passed by value, a cross-entropy
// summed in `f64`, a typed gradient read field by field, and a `pool` around every step.

// The class scores of a batch of six sentences.
func scores(
    table: &Tensor<f32, [8, 6]>,
    head: &Tensor<f32, [7, 2]>,
    words: &Tensor<i32, [6, 4]>,
    extra: &Tensor<f32, [6, 1]>
) -> Tensor<f32, [6, 2]> {
    val vectors = table.gather(words)
    val active = (&vectors > 0.0).select(&vectors, 0.0)
    val pooled = active.max(axis: 1)
    Tensor::concat([&pooled, extra], axis: 1) @ head
}

@grad(wrt: [table, head])
func loss(
    table: &Tensor<f32, [8, 6]>,
    head: &Tensor<f32, [7, 2]>,
    words: &Tensor<i32, [6, 4]>,
    extra: &Tensor<f32, [6, 1]>,
    truth: &Tensor<f32, [6, 2]>,
    rng: Rng
) -> f32 {
    // Dropout on the table: a dropped number teaches nothing this step.
    mut draws = rng
    val draw = Tensor::<f32, [8, 6]>::random_uniform(&mut draws, low: 0.0, high: 1.0)
    val thinned = (draw < 0.9).select(table, 0.0)
    val out = scores(&thinned, head, words, extra)
    val top = out.max(axis: 1, keep: true)
    val shifted = &out - &top
    val norm = shifted.exp().sum(axis: 1, keep: true).log()
    val likelihood = ((&shifted - &norm) * truth).cast::<f64>()
    (0.0f64 - likelihood.sum()) as f32 / 6.0
}

func main() -> i32 {
    mut rng = Rng::seed(11)
    mut table = Tensor::<f32, [8, 6]>::random_uniform(&mut rng, low: -0.5, high: 0.5)
    mut head = Tensor::<f32, [7, 2]>::random_uniform(&mut rng, low: -0.5, high: 0.5)
    val words: Tensor<i32, [6, 4]> = [
        [1, 3, 4, 5], [6, 1, 0, 7], [3, 5, 1, 0],
        [2, 3, 4, 5], [6, 0, 2, 7], [4, 5, 0, 2]
    ]
    val extra: Tensor<f32, [6, 1]> = [[1.0], [1.0], [1.0], [1.0], [1.0], [1.0]]
    val truth: Tensor<f32, [6, 2]> = [
        [1.0, 0.0], [1.0, 0.0], [1.0, 0.0],
        [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]
    ]

    for step in 0..300 {
        pool {
            val (l, g) = grad(loss(&table, &head, &words, &extra, &truth, rng.split()))
            table -= &g.table * 0.5
            head -= &g.head * 0.5
            if step % 100 == 0 { println("step {step}: loss {l:.3}") }
        }
    }

    val picked = scores(&table, &head, &words, &extra).argmax(axis: 1)
    mut right = 0
    for i in 0..6 {
        if truth[i, picked[i]] == 1.0 { right += 1 }
    }
    println("{right} of 6 sentences right")
    if right == 6 { 0 } else { 1 }
}
