// The fixed cost every GPU row pays before its work: process start, the CUDA driver and
// context, and one tiny `@gpu` call with its transfers. The harness subtracts this time
// from each Neuro GPU row, so those rows show the work alone.
// Needs an NVIDIA GPU; the harness skips the row without one.

@gpu
func touch(x: &Tensor<f32, [1, 1]>) -> Tensor<f32, [1, 1]> {
    x + x
}

func main() -> i32 {
    val x: Tensor<f32, [1, 1]> = [[1.0]]
    val y = touch(&x.clone().to(Device::GPU(0))).to(Device::CPU)
    println("ready {y[0, 0]:.0}")
    return 0
}
