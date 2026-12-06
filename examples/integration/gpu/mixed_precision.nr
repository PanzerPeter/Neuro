// A classifier whose weights live on the GPU in `bf16`, scored batch by batch. Integration
// example: half-precision device tensors, `@` (on tensor cores where `--gpu-arch` names a chip
// that has them), `.argmax` along an axis, a `pool` per batch, `for` over a tensor's rows,
// `match` on the predicted class, a `Vec` of `Copy` structs, and an FP8 copy of the weights
// whose `f32` scores must pick the same classes. The operands are whole numbers, so the
// tensor cores and the host give one answer. Without a usable NVIDIA GPU the program stops
// before `main` with a `panic:` line.

@gpu
func scores(x: &Tensor<bf16, [6, 8]>, w: &Tensor<bf16, [8, 3]>) -> Tensor<bf16, [6, 3]> {
    x @ w
}

@derive(Copy, Clone)
struct Tally {
    batch: i32,
    small: i32,
    medium: i32,
    large: i32,
    fp8_agrees: bool
}

func main() -> i32 {
    mut w32: Tensor<f32, [8, 3]> = Tensor::zeros()
    for i in 0..24 {
        w32[i / 3, i % 3] = ((i * 7) % 5) as f32 - 2.0
    }
    val w = w32.clone().cast::<bf16>().to(Device::GPU(0))
    val w8 = w32.cast::<f8e4m3>().to(Device::GPU(0))

    mut tallies: Vec<Tally> = Vec::new()
    mut batch = 0
    while batch < 3 {
        mut tally = Tally { batch: batch, small: 0, medium: 0, large: 0, fp8_agrees: true }
        pool {
            mut x32: Tensor<f32, [6, 8]> = Tensor::zeros()
            for i in 0..48 {
                x32[i / 8, i % 8] = ((i * (batch + 3)) % 7) as f32 - 3.0
            }
            val classes = scores(&x32.clone().cast::<bf16>(), &w).cast::<f32>().argmax(axis: 1)
            val fp8 = (x32.cast::<f8e4m3>().to(Device::GPU(0)) @ &w8).to(Device::CPU)
            val fp8_classes = fp8.argmax(axis: 1)
            mut row = 0
            for class in classes {
                match class {
                    0 => { tally.small += 1 }
                    1 => { tally.medium += 1 }
                    _ => { tally.large += 1 }
                }
                if fp8_classes[row] != class { tally.fp8_agrees = false }
                row += 1
            }
        }
        tallies.push(tally)
        batch += 1
    }
    mut agreeing = 0
    for i in 0..tallies.len() as i32 {
        val t = tallies[i]
        println("batch {t.batch}: small {t.small}, medium {t.medium}, large {t.large}, fp8 agrees: {t.fp8_agrees}")
        if t.fp8_agrees { agreeing += 1 }
    }
    return agreeing
}
