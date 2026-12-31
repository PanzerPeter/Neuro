// Gradients through the operations that pick elements out of a tensor. An element that was
// picked gets the whole of what its copy earned, one that was not gets zero, and one picked
// twice gets both amounts.

// The largest element. Of equal ones the first gets the gradient.
@grad
func peak(x: &Tensor<f32, [4]>) -> f32 {
    x.max() * 2.0
}

// A ReLU written as a mask and a select.
@grad
func rectified(x: &Tensor<f32, [4]>) -> f32 {
    (x > 1.0).select(x, 0.0).sum()
}

// Rows looked up by index. Row 2 is read twice.
@grad
func looked_up(table: &Tensor<f32, [3, 2]>, ids: &Tensor<i32, [3]>) -> f32 {
    val rows = table.gather(ids)
    (&rows * &rows).sum()
}

// The mean of the two smallest squared errors, so that an outlier teaches nothing.
@grad
func trimmed(guess: &Tensor<f32, [4]>, target: &Tensor<f32, [4]>) -> f32 {
    val gaps = guess - target
    (&gaps * &gaps).sort()[0..2].mean()
}

// Two parts joined and summed in `f64`. The gradient comes back in `f32`.
@grad
func joined(a: &Tensor<f32, [2]>, b: &Tensor<f32, [3]>) -> f32 {
    val all = Tensor::concat([a, b], axis: 0).cast::<f64>()
    (&all * &all).sum() as f32
}

// A row chosen at run time, differentiated twice.
@grad(order: 2)
func one_row(table: &Tensor<f32, [2, 2]>, at: i32) -> f32 {
    val row = table[at, ..]
    (&row * &row * &row).sum()
}

func main() -> i32 {
    val x: Tensor<f32, [4]> = [1.0, 3.0, 3.0, 0.5]
    val (l, g) = grad(peak(&x))
    println("peak {l}: {g[0]} {g[1]} {g[2]} {g[3]}")
    val (l, g) = grad(rectified(&x))
    println("rectified {l}: {g[0]} {g[1]} {g[2]} {g[3]}")

    val table: Tensor<f32, [3, 2]> = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    val ids: Tensor<i32, [3]> = [2, 0, 2]
    val (l, g) = grad(looked_up(&table, &ids))
    println("looked_up {l}: {g[0, 0]} {g[0, 1]} | {g[1, 0]} {g[1, 1]} | {g[2, 0]} {g[2, 1]}")

    val target: Tensor<f32, [4]> = [1.0, 2.0, -90.0, 1.0]
    val (l, g) = grad(trimmed(&x, &target))
    println("trimmed {l}: {g.guess[0]} {g.guess[1]} {g.guess[2]} {g.guess[3]}")

    val a: Tensor<f32, [2]> = [1.0, 2.0]
    val b: Tensor<f32, [3]> = [3.0, 4.0, 5.0]
    val (l, g) = grad(joined(&a, &b))
    println("joined {l}: {g.a[0]} {g.a[1]} | {g.b[0]} {g.b[1]} {g.b[2]}")

    val small: Tensor<f32, [2, 2]> = [[1.0, 2.0], [3.0, 4.0]]
    val (l, g, h) = grad(one_row(&small, 1))
    println("one_row {l}: {g[0, 0]} {g[0, 1]} | {g[1, 0]} {g[1, 1]}, curvature {h[1, 0, 1, 0]} {h[0, 0, 0, 0]}")
    l as i32
}
