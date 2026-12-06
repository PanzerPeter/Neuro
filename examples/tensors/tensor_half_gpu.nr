// Half-precision and FP8 tensors on a GPU. Every tensor operation over `f16`, `bf16` or FP8
// has a device form, with the host's bits: a conversion rounds the same way, and `f16` and
// `bf16` arithmetic rounds once per operation on either side. A product `@` accumulates in
// `f32` and rounds once at the end. On a chip with tensor cores it runs on them: build with
// `--gpu-arch sm_80` (or newer) for `f16` and `bf16`, `--gpu-arch sm_89` for FP8. The tensor
// cores add the products of a step in their own order, so a product of fractions may differ
// from the host's in its last bits; the integer-valued operands below give the same answer
// either way. Without a usable NVIDIA GPU the program stops before `main` with a `panic:` line.

// A layer kept in `bf16`: half the bytes of `f32` weights, the range of `f32`.
@gpu
func layer(x: &Tensor<bf16, [8, 16]>, w: &Tensor<bf16, [16, 4]>, bias: &Tensor<bf16, [4]>) -> Tensor<bf16, [8, 4]> {
    x @ w + bias
}

func main() -> i32 {
    mut x32: Tensor<f32, [8, 16]> = Tensor::zeros()
    mut w32: Tensor<f32, [16, 4]> = Tensor::zeros()
    for i in 0..128 {
        x32[i / 16, i % 16] = ((i * 5) % 7) as f32 - 3.0
    }
    for i in 0..64 {
        w32[i / 4, i % 4] = ((i * 3) % 5) as f32 - 2.0
    }
    val bias: Tensor<bf16, [4]> = [0.5, -0.5, 1.0, 0.0]
    val x = x32.clone().cast::<bf16>()
    val w = w32.clone().cast::<bf16>()
    val on_gpu = layer(&x, &w, &bias)
    val on_host = &x @ &w + &bias
    println("layer row 0: {on_gpu[0, 0]} {on_gpu[0, 1]} {on_gpu[0, 2]} {on_gpu[0, 3]}")
    println("host agrees: {(on_gpu.cast::<f32>() - on_host.cast::<f32>()).abs().max() == 0.0}")

    // Tensors moved to the GPU stay there: each operation on them runs on the device.
    val h = x32.clone().cast::<f16>().to(Device::GPU(0))
    val scaled = (&h * &h).sum(axis: 1).to(Device::CPU)
    println("f16 row sums of squares: {scaled[0]} {scaled[7]}")

    // FP8 weights times FP8 activations, either format on either side: an `f32` result.
    val a = x32.cast::<f8e4m3>().to(Device::GPU(0))
    val b = w32.cast::<f8e5m2>().to(Device::GPU(0))
    val p = (&a @ &b).to(Device::CPU)
    println("fp8 product: {p[0, 0]} {p[7, 3]}")
    return p[0, 0] as i32
}
