// Module `train`: the loop that joins the model, the optimizer and a batch. The shapes
// in `Batch` and in `Linear::loss` are the same, checked when this file is compiled.

import data::{Batch}
import model::{Linear}
import optim::{Sgd}

export func fit(model: &mut Linear, opt: &Sgd, batch: &Batch, steps: i32) -> f32 {
    val x = batch.x.clone()
    val y = batch.y.clone()
    mut last = 0.0f32
    mut step = 0
    while step < steps {
        // The gradient is a value of this step, and `apply` takes it.
        val (loss, g) = grad(model.loss(&x, &y))
        opt.apply(model, g, step)
        last = loss.item()
        step += 1
    }
    last
}
