// Two optimizers that work on a whole gradient at once.
// Integration example: `grad(model.loss(..))` returning the struct `Model::loss::Grad`, passed
// through a trait as a value, a generic training loop bounded by that trait, a closure as the
// loss's activation, and a `Vec` that keeps the last step's gradient.
// The first batch holds an outlier whose gradient is far larger than the rest. Clipping scales
// both parts of a gradient by one factor, so it needs the norm over all of them.

export struct Model {
    export w: Tensor<f32, [2, 1]>,
    export b: Tensor<f32, [1]>
}

impl Model {
    @grad(wrt: [self.w, self.b])
    func loss(&self, x: &Tensor<f32, [4, 2]>, y: &Tensor<f32, [4, 1]>, bend: (f32) -> f32) -> f32 {
        val error = (x @ &self.w + &self.b).map(bend) - y
        (&error * &error).mean()
    }
}

func norm(g: &Model::loss::Grad) -> f32 {
    ((&g.w * &g.w).sum() + (&g.b * &g.b).sum()).sqrt()
}

trait Optimizer {
    func step(&mut self, model: &mut Model, g: Model::loss::Grad)
}

// Gradient descent whose step is never longer than `limit * rate`.
struct Clipped {
    rate: f32,
    limit: f32
}

impl Optimizer for Clipped {
    func step(&mut self, model: &mut Model, g: Model::loss::Grad) {
        val size = norm(&g)
        val scale = if size > self.limit { self.rate * self.limit / size } else { self.rate }
        model.w -= &g.w * scale
        model.b -= &g.b * scale
    }
}

// Descent along the sum of this gradient and a fading memory of the earlier ones.
struct Momentum {
    rate: f32,
    keep: f32,
    // Empty before the first step, then the last step's sum.
    last: Vec<Model::loss::Grad>
}

impl Optimizer for Momentum {
    func step(&mut self, model: &mut Model, g: Model::loss::Grad) {
        mut g = g
        if val Some(last) = self.last.pop() {
            g.w += &last.w * self.keep
            g.b += &last.b * self.keep
        }
        model.w -= &g.w * self.rate
        model.b -= &g.b * self.rate
        self.last.push(g)
    }
}

func train<O: Optimizer>(name: &string, optimizer: &mut O, steps: i32) -> f32 {
    val x: Tensor<f32, [4, 2]> = [[1.0, 2.0], [2.0, 0.0], [0.0, 1.0], [3.0, 1.0]]
    val y: Tensor<f32, [4, 1]> = [[6.0], [3.0], [3.0], [6.0]]
    val outlier: Tensor<f32, [4, 1]> = [[6.0], [3.0], [3.0], [600.0]]
    mut model = Model { w: [[0.0], [0.0]], b: [0.0] }
    val leak = 0.1f32
    mut losses: Vec<f32> = Vec::new()
    mut largest = 0.0f32
    for i in 0..steps {
        val target = if i == 0 { &outlier } else { &y }
        val (loss, g) = grad(model.loss(&x, target, |v: f32| -> f32 { if v > 0.0 { v } else { v * leak } }))
        val size = norm(&g)
        if size > largest { largest = size }
        optimizer.step(&mut model, g)
        losses.push(loss)
    }
    println("{name}: largest gradient {largest:.1}, loss {losses[1]:.3} after one step, {losses[losses.len() - 1]:.4} at the end")
    losses[losses.len() - 1]
}

func main() -> i32 {
    mut clipped = Clipped { rate: 0.05, limit: 5.0 }
    mut momentum = Momentum { rate: 0.02, keep: 0.8, last: Vec::new() }
    val first = train("clipped", &mut clipped, 400)
    val second = train("momentum", &mut momentum, 400)
    mut fitted = 0
    if first < 0.001 { fitted += 1 }
    if second < 0.001 { fitted += 2 }
    return fitted
}
