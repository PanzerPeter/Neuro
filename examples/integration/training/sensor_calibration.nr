// A sensor calibrated against a reference. The response curve is a struct whose coefficients
// are fitted by a `@grad(wrt: [...])` method, the readings arrive in batches of different
// lengths, and the worst error of a batch is scored by a smooth maximum written as a fold.
//
// Features meeting here: a `@grad` method on one field, `.map` closures reading that field,
// `.reduce` inside a helper function called from it, and tensors of run-time length.

struct Sensor {
    export curve: Tensor<f32, [3]>,
    sharpness: f32
}

// log(sum(exp(k e))) / k: close to the largest element, and smooth.
func soft_max(errors: &Tensor<f32, [?]>, k: f32) -> f32 {
    val total = errors.reduce(0.0f32, |acc, e| acc + (e * k).exp())
    total.log() / k
}

impl Sensor {
    func read(&self, raw: f32) -> f32 {
        self.curve[0] + raw * (self.curve[1] + raw * self.curve[2])
    }

    @grad(wrt: [self.curve])
    func loss(&mut self, raw: &Tensor<f32, [?]>) -> Tensor<f32, []> {
        // The reference instrument reads 2x + 1.
        val errors = raw.map(|x| {
            val seen = self.curve[0] + x * (self.curve[1] + x * self.curve[2])
            val gap = seen - (2.0 * x + 1.0)
            gap * gap
        })
        Tensor::scalar(errors.mean() + 0.1 * soft_max(&errors, self.sharpness))
    }
}

func main() -> i32 {
    mut sensor = Sensor { curve: [0.0, 1.0, 0.5], sharpness: 4.0 }
    val five: Tensor<f32, [5]> = [0.0, 0.25, 0.5, 0.75, 1.0]
    val three: Tensor<f32, [3]> = [0.1, 0.4, 0.9]
    val morning: Tensor<f32, [?]> = five
    val evening: Tensor<f32, [?]> = three

    val before = (sensor.read(0.5) - 2.0).abs()
    for epoch in 0..400 {
        val batch = if epoch % 2 == 0 { &morning } else { &evening }
        val l = sensor.loss(batch)
        l.backward()
        sensor.curve -= sensor.curve.grad() * 0.2
        if epoch % 100 == 0 { println("epoch {epoch}: loss {l.item():.4}") }
    }
    val after = (sensor.read(0.5) - 2.0).abs()
    println("error at 0.5: {before:.3} before, {after:.3} after")
    if after < 0.05 { 0 } else { 1 }
}
