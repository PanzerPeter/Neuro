// Fits the heater settings of a rod to a target temperature profile. The simulation updates
// the rod in place, cell by cell, and its gradient runs back through every store: element
// writes at run-time positions, a `&mut` struct updated by a method, a `match` on the boundary,
// and `@checkpoint`, which keeps the memory of 60 steps at a few states.

enum Edge { Held(f64), Free }

struct Rod { cells: Tensor<f64, [6]>, energy: f64 }

impl Rod {
    func heat(&mut self, at: i32, power: f64) {
        self.cells[at] += power
        self.energy += power * power
    }

    // One step of the heat equation. Each cell needs the old value of its left neighbour,
    // which the step has just overwritten.
    func diffuse(&mut self, rate: f64, edge: &Edge) {
        mut left = match edge {
            Edge::Held(t) => t,
            Edge::Free => self.cells[0]
        }
        for i in 0..6 {
            val here = self.cells[i]
            val right = if i < 5 { self.cells[i + 1] } else { here }
            self.cells[i] = here + rate * (left - 2.0 * here + right)
            left = here
        }
    }
}

@checkpoint
func simulate(heaters: &Tensor<f64, [2]>, edge: &Edge) -> (Tensor<f64, [6]>, f64) {
    mut rod = Rod { cells: Tensor::zeros(), energy: 0.0 }
    for step in 0..60 {
        rod.heat(1, heaters[0])
        rod.heat(4, heaters[1])
        rod.diffuse(0.2, edge)
    }
    (rod.cells.clone(), rod.energy)
}

@grad(wrt: [heaters])
func misfit(heaters: &Tensor<f64, [2]>, target: &Tensor<f64, [6]>, edge: &Edge) -> f64 {
    val (cells, energy) = simulate(heaters, edge)
    (cells - target).pow(2.0).mean() + energy * 0.0001
}

func main() -> i32 {
    val edge = Edge::Held(0.0)
    val wanted: Tensor<f64, [2]> = [0.5, 0.25]
    val (target, spent) = simulate(&wanted, &edge)
    mut heaters: Tensor<f64, [2]> = Tensor::zeros()
    val before = misfit(&heaters, &target, &edge)
    for round in 0..200 {
        val (loss, g) = grad(misfit(&heaters, &target, &edge))
        heaters -= &g * 0.005
    }
    val after = misfit(&heaters, &target, &edge)
    println("misfit {before:.3} -> {after:.4}")
    println("heaters {heaters[0]:.2} {heaters[1]:.2}")
    return (heaters[0] * 100.0 + 0.5) as i32
}
