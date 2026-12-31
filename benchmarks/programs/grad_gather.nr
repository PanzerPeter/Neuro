// Gradient of an embedding lookup: a million elements gathered by row, a ReLU written as a
// mask and a select, and the largest element of each row, all sent back into the table.

const VOCAB: i32 = 10000

@grad
func loss(table: &Tensor<f32, [10000, 64]>, ids: &Tensor<i32, [16384]>) -> f32 {
    val rows = table.gather(ids)
    val kept = (&rows > 0.5).select(&rows, 0.0)
    kept.max(axis: 1).sum() + (&kept * &kept).mean()
}

func main() -> i32 {
    mut table: Tensor<f32, [10000, 64]> = Tensor::zeros()
    for i in 0..VOCAB {
        for j in 0..64 {
            table[i, j] = ((i * 7 + j * 13) % 64) as f32 * 0.125 - 4.0
        }
    }
    mut ids: Tensor<i32, [16384]> = Tensor::zeros()
    for i in 0..16384 {
        ids[i] = i * 7919 % VOCAB
    }
    mut total = 0.0f32
    for round in 0..100 {
        val (l, g) = grad(loss(&table, &ids))
        total = l + g.max() + g[7919, 5]
        table -= g * 0.001
    }
    println("{total / 1000.0:.1}")
    0
}
