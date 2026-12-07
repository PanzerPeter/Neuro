// Matrix multiplication: the `@` operator. `@` contracts an axis, unlike the element-wise
// `*`: element `[i, j]` of `a @ b` is the dot product of row `i` of `a` and column `j` of
// `b`. Every linear layer is written with it. The shape rule is `[M, K] @ [K, N] -> [M,
// N]`, and a shape mismatch is a compile error. Axes in front of the last two are batch
// axes: each batch element is multiplied on its own, and the batch axes broadcast like an
// element-wise operator's shapes. `@` shares the precedence of `*`, `/` and `%`, so
// `a @ b * c` groups left to right. It binds tighter than `+` and looser than `as`. Like
// every tensor operator it accepts owned or borrowed operands: `&w @ &x` reads a weight
// without moving it. Each step of a float product is one fused multiply-add, so the
// result has the same bits on every CPU and GPU.

// One projection, written once for every width in the program. `M`, `K` and `N` are
// compile-time values inferred from the operands' own shapes, and the repeated `K` is
// what makes a mismatched pair a compile error at the call site.

func project<M, N, K>(w: &Tensor<f32, [M, K]>, x: &Tensor<f32, [K, N]>) -> Tensor<f32, [M, N]> {
    return w @ x
}

func main() -> i32 {
    val a: Tensor<i32, [2, 3]> = [
        [1, 2, 3],
        [4, 5, 6]
    ]
    val b: Tensor<i32, [3, 2]> = [
        [7, 8],
        [9, 10],
        [11, 12]
    ]

    // [2, 3] @ [3, 2] contracts the 3 away and leaves a [2, 2]. Row 0 of `a` against
    // column 0 of `b` is 1*7 + 2*9 + 3*11 = 58.
    val c = &a @ &b
    println("[2, 3] @ [3, 2] = [[{c[0, 0]}, {c[0, 1]}], [{c[1, 0]}, {c[1, 1]}]]")

    // The identity leaves every element alone, which is the cheapest whole matrix to
    // check: a single wrong accumulator anywhere would change one of these.
    val weights: Tensor<f32, [2, 2]> = [
        [0.5, 1.5],
        [2.5, 3.5]
    ]
    val identity = Tensor::<f32, [2, 2]>::identity()
    val same = &weights @ &identity
    assert(same[0, 1] == weights[0, 1])
    assert(same[1, 0] == weights[1, 0])
    println("w @ I           leaves every element alone")

    // A borrowed operand is read, not consumed, so one weight matrix feeds two batches.
    val batch: Tensor<f32, [2, 3]> = [
        [1.0, 0.0, 2.0],
        [0.0, 1.0, 0.0]
    ]
    val first = project(&weights, &batch)
    val second = project(&weights, &batch)
    assert(first[1, 2] == second[1, 2])
    println("project<M, N, K> [2, 2] @ [2, 3] -> [2, 3], corner {first[1, 2]}")

    // `@` before `*`: left to right, the product is formed first, then scaled element-wise.
    val doubled: Tensor<f32, [2, 3]> = [
        [2.0, 2.0, 2.0],
        [2.0, 2.0, 2.0]
    ]
    val scaled = &weights @ &batch * &doubled
    assert(scaled[0, 0] == first[0, 0] * 2.0)
    println("w @ x * 2       binds as (w @ x) * 2, giving {scaled[0, 0]}")

    // `*` before `@`: the same row, so the weight is halved first and then contracted.
    val halved = &weights * 0.5 @ &batch
    assert(halved[0, 0] == first[0, 0] * 0.5)
    println("w * 0.5 @ x     binds as (w * 0.5) @ x, giving {halved[0, 0]}")

    // Batch axes: two [2, 3] @ [3, 2] products at once. The rank-2 `b` repeats across the
    // batch, so batch 0 is `a @ b` again and batch 1 multiplies the second matrix by it.
    val pair: Tensor<i32, [2, 2, 3]> = [
        [[1, 2, 3], [4, 5, 6]],
        [[1, 0, 0], [0, 1, 0]]
    ]
    val products = &pair @ &b
    println("[2, 2, 3] @ [3, 2] -> [2, 2, 2], batch 1 row 1 = [{products[1, 1, 0]}, {products[1, 1, 1]}]")

    // Each step of a float contraction is one fused multiply-add, rounded once.
    // `(1 + e) * (1 - e)` is `1 - e * e`, which rounds to 1.0 in `f32`, so a separate multiply
    // and add would leave 0.0 here. The fused step keeps `-e * e`, on every CPU and GPU alike.
    val e = 0.0001220703125f32
    val row: Tensor<f32, [1, 2]> = [[1.0, 1.0001220703125]]
    val column: Tensor<f32, [2, 1]> = [[-1.0], [0.9998779296875]]
    val residual = &row @ &column
    assert(residual[0, 0] == 0.0f32 - e * e)
    println("[1, 1 + e] @ [-1, 1 - e] keeps -e * e = {residual[0, 0]}")

    // Written over a shape parameter, one function serves every batch rank, none included.
    val single = batched(&a, &b)
    val stacked = batched(&pair, &pair_b())
    println("batched<S, ..> sums {single.sum()} at rank 2 and {stacked.sum()} at rank 3")

    return c[1, 1] - 150
}

func batched<S, M, K, N>(x: &Tensor<i32, [..S, M, K]>, y: &Tensor<i32, [..S, K, N]>) -> Tensor<i32, [..S, M, N]> {
    x @ y
}

func pair_b() -> Tensor<i32, [2, 3, 2]> {
    [[[1, 0], [0, 1], [1, 1]], [[2, 3], [4, 5], [6, 7]]]
}
