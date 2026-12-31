// Module `optim`: a directory module whose child `schedule` it re-exports, so a caller
// reaches `optim::decay` without knowing the child exists.

export import ./schedule::{decay}

import model::{Linear}

// `rate` is private. Another module cannot write `Sgd { rate: 5.0 }`, so the only way to
// hold an `Sgd` is `Sgd::new`, which refuses a rate that would make training diverge.
export struct Sgd {
    rate: f32
}

impl Sgd {
    func new(rate: f32) -> Option<Sgd> {
        if rate > 0.0f32 && rate < 1.0f32 {
            return Some(Sgd { rate: rate })
        }
        None
    }

    // Move each parameter against its gradient, at the rate the schedule gives for this
    // step.
    func apply(&self, model: &mut Linear, g: Linear::loss::Grad, step: i32) {
        val rate = decay(self.rate, step)
        model.w -= rate * g.w
        model.b -= rate * g.b
    }
}
