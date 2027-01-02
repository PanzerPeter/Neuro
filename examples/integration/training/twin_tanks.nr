// Fits the pump of a two-tank system to a day of measured levels. Every hour the pump fills the tank
// its schedule names, which a function returns as a `&mut`, a valve drains one of them, and a log
// kept in a struct writes the levels into a tensor. The gradient runs back through whichever tank
// each borrow was of, and `@checkpoint` keeps the memory of the simulation small.

struct Tank { level: f64, leak: f64 }

enum Valve { First(f64), Second(f64), Shut }

struct Log { levels: &mut Tensor<f64, [24, 2]>, hour: i32 }

impl Log {
    func note(&mut self, first: &Tank, second: &Tank) {
        self.levels[self.hour, 0] = first.level
        self.levels[self.hour, 1] = second.level
        self.hour += 1
    }
}

impl Tank {
    func settle(&mut self) { self.level *= 1.0 - self.leak }
}

func fed(a: &mut Tank, b: &mut Tank, hour: i32) -> &mut Tank {
    if hour % 5 < 2 { a } else { b }
}

// `setup` is the rate of the pump and ten times the leak of both tanks.
@checkpoint
func simulate(setup: &Tensor<f64, [2]>, valves: &[Valve]) -> Tensor<f64, [24, 2]> {
    mut first = Tank { level: 1.0, leak: setup[1] * 0.1 }
    mut second = Tank { level: 2.0, leak: setup[1] * 0.1 }
    mut levels: Tensor<f64, [24, 2]> = Tensor::zeros()
    if true {
        mut log = Log { levels: &mut levels, hour: 0 }
        for hour in 0..24 {
            if true {
                val filled = fed(&mut first, &mut second, hour)
                filled.level += setup[0]
                filled.settle()
            }
            match &valves[hour % 3] {
                Valve::First(open) => { first.level *= 1.0 - open }
                Valve::Second(open) => { second.level *= 1.0 - open }
                Valve::Shut => {}
            }
            log.note(&first, &second)
        }
    }
    levels
}

@grad(wrt: [setup])
func misfit(setup: &Tensor<f64, [2]>, measured: &Tensor<f64, [24, 2]>, valves: &[Valve]) -> f64 {
    (simulate(setup, valves) - measured).pow(2.0).mean()
}

func main() -> i32 {
    val valves = [Valve::First(0.3), Valve::Shut, Valve::Second(0.2)]
    val real: Tensor<f64, [2]> = [0.5, 1.0]
    val measured = simulate(&real, &valves)
    mut setup: Tensor<f64, [2]> = [0.45, 0.6]
    val before = misfit(&setup, &measured, &valves)
    for round in 0..3000 {
        val (loss, g) = grad(misfit(&setup, &measured, &valves))
        setup -= &g * 0.1
    }
    val after = misfit(&setup, &measured, &valves)
    println("misfit {before:.4} -> {after:.4}")
    println("pump {setup[0]:.3}, leak {setup[1] * 0.1:.3}")
    return (setup[0] * 100.0 + 0.5) as i32
}
