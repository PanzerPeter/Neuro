// Gradients through methods and struct values. A `@grad` method may call other methods, an
// associated function, and helpers that build and return structs; each is differentiated
// through like a plain function. Tensor fields are read through borrows, and the `wrt:`
// fields reached inside a called method still receive their gradients.

export struct Linear {
    export w: Tensor<f32, [2, 1]>,
    export b: Tensor<f32, [1]>
}

// A batch the loss builds for itself: the inputs and the targets, side by side.
struct Batch {
    x: Tensor<f32, [4, 2]>,
    y: Tensor<f32, [4, 1]>
}

impl Batch {
    // Samples of y = 2 a - b + 1.
    func samples() -> Batch {
        Batch {
            x: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            y: [[1.0], [3.0], [0.0], [2.0]]
        }
    }
}

impl Linear {
    func forward(&self, x: &Tensor<f32, [4, 2]>) -> Tensor<f32, [4, 1]> {
        x @ &self.w + &self.b
    }

    func mean_square(error: &Tensor<f32, [4, 1]>) -> f32 {
        (error * error).mean()
    }
}

export struct Model {
    export layer: Linear,
    steps: i32
}

impl Model {
    @grad(wrt: [self.layer.w, self.layer.b])
    func loss(&mut self) -> Tensor<f32, []> {
        val batch = Batch::samples()
        val error = self.layer.forward(&batch.x) - &batch.y
        Tensor::scalar(Linear::mean_square(&error))
    }
}

func main() -> i32 {
    mut model = Model { layer: Linear { w: [[0.0], [0.0]], b: [0.0] }, steps: 0 }
    mut loss = model.loss().item()
    while loss > 0.0001 {
        val l = model.loss()
        l.backward()
        model.layer.w -= model.layer.w.grad() * 0.5
        model.layer.b -= model.layer.b.grad() * 0.5
        loss = l.item()
        model.steps = model.steps + 1
    }
    val w = &model.layer.w
    println("{model.steps} steps: w = [{w[0, 0]:.2}, {w[1, 0]:.2}], b = {model.layer.b[0]:.2}")
    return model.steps % 256
}
