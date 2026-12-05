// `f8e4m3` and `f8e5m2`, the two FP8 storage formats. `f8e4m3` has more precision and tops
// out at 448; `f8e5m2` has more range, up to 57344, and an infinity. FP8 stores values and
// moves them: a scalar binds, copies, compares with `==` / `!=` and converts with `as`; a
// tensor indexes, reshapes, crosses devices, `.cast`s, and contracts through `@` or
// `einsum` into an `f32` result. Anything else is refused with a hint to widen first.
//
// Converting into FP8 rounds once to the nearest value, ties to even. Past the range,
// `f8e4m3` saturates at 448 and `f8e5m2` overflows to infinity. A literal takes its FP8
// type from context, and one that rounds past the largest finite value is a compile error.

func main() -> i32 {
    val weight: f8e4m3 = 0.3
    val copy = weight
    val wide = 1000.0 as f8e4m3
    val huge = 70000.0 as f8e5m2
    val tie = 1.0625 as f8e4m3
    println("0.3 in f8e4m3            = {weight as f32}")
    println("copy == weight           = {copy == weight}")
    println("1000 as f8e4m3           = {wide as f32}")
    println("70000 as f8e5m2          = {huge as f32}")
    println("1.0625 (a tie) as f8e4m3 = {tie as f32}")

    // Weights in the precise format, activations in the wide one. The product's sums are
    // kept in f32, so 600 ones add up to 600 even though f8e4m3 stops at 448.
    val w: Tensor<f8e4m3, [2, 3]> = [[0.5, -1.25, 2.0], [3.0, 0.75, -0.125]]
    val x: Tensor<f8e5m2, [3, 2]> = [[1.0, 2.0], [0.5, -4.0], [8.0, 0.25]]
    val y = &w @ &x
    println("w @ x                    = [[{y[0, 0]}, {y[0, 1]}], [{y[1, 0]}, {y[1, 1]}]]")
    val long = Tensor::<f8e4m3, [1, 600]>::ones() @ Tensor::<f8e5m2, [600, 1]>::ones()
    println("600 ones summed          = {long[0, 0]}")

    // `.cast` converts a whole tensor with the same rounding as `as`.
    val acts: Tensor<f32, [4]> = [0.1, 300.0, 1000.0, -0.002]
    val stored = acts.cast::<f8e4m3>()
    val back = stored.cast::<f32>()
    println("cast to f8e4m3 and back  = [{back[0]}, {back[1]}, {back[2]}, {back[3]}]")

    if copy == weight && y[0, 0] == 15.875 && long[0, 0] == 600.0 && back[2] == 448.0 {
        return 8
    }
    return 1
}
