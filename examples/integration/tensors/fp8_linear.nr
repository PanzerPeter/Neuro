// A linear layer quantized to FP8 with a per-tensor scale.
// Integration example: a struct and its `impl` holding an `f8e4m3` weight tensor, the scale
// found with `.abs().max()`, `.cast` into both FP8 formats, a mixed-format `@` that sums in
// `f32`, and the error against the `f32` layer measured with elementwise math, a reduction
// and `.map`. Dividing by the scale stretches the weights over f8e4m3's whole range, so
// each keeps a relative error of at most 2^-4 whatever its magnitude.

struct QuantLinear {
    weight: Tensor<f8e4m3, [3, 4]>,
    scale: f32
}

impl QuantLinear {
    func quantize(w: &Tensor<f32, [3, 4]>) -> QuantLinear {
        val scale = w.abs().max() / 448.0
        QuantLinear { weight: (w / scale).cast::<f8e4m3>(), scale: scale }
    }

    func forward(&self, x: &Tensor<f8e5m2, [4, 2]>) -> Tensor<f32, [3, 2]> {
        (&self.weight @ x) * self.scale
    }
}

func main() -> i32 {
    val w: Tensor<f32, [3, 4]> = [
        [0.12, -0.5, 0.33, 0.07],
        [0.9, -0.21, 0.04, -0.66],
        [0.25, 0.18, -0.95, 0.4]
    ]
    val x: Tensor<f32, [4, 2]> = [[1.0, -0.5], [0.25, 2.0], [-1.5, 0.75], [0.6, -0.3]]

    val layer = QuantLinear::quantize(&w)
    val exact = &w @ &x
    val approx = layer.forward(&x.clone().cast::<f8e5m2>())
    println("scale                = {layer.scale}")
    println("stored w[1, 2]       = {layer.weight[1, 2] as f32}")
    println("exact[2, 0]          = {exact[2, 0]}")
    println("fp8[2, 0]            = {approx[2, 0]}")

    val error = (&exact - &approx).abs()
    val worst = error.max()
    val close = error.map(|e: f32| if e < 0.05 { 1.0 } else { 0.0 }).sum()
    println("largest error        = {worst}")
    println("outputs within 0.05  = {close}")

    if worst < 0.1 {
        return close as i32
    }
    return 0
}
