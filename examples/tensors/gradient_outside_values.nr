// A `@grad` body that chooses between values it was given: which readings to use, which
// penalty to apply, and which part of a list is left. Only what the path chose is read.

enum Penalty { Ridge(f64), Toward(Tensor<f64, [2]>), Off }

struct Station { name: string, trust: f64, readings: Vec<f64> }

// The most trusted station's readings, against a line with slope `w[0]` and offset `w[1]`.
@grad(wrt: [w])
func misfit(w: &Tensor<f64, [2]>, stations: &[Station]) -> f64 {
    mut best = &stations[0]
    for station in stations { if station.trust > best.trust { best = station } }
    mut total = 0.0
    for (hour, reading) in best.readings.iter().enumerate() {
        val error = w[0] * hour as f64 + w[1] - *reading
        total += error * error
    }
    total
}

// One step under the penalty it was given, and two under what the body puts in its place.
@grad(wrt: [w])
func schedule(w: &Tensor<f64, [2]>, first: Penalty) -> f64 {
    mut penalty = first
    mut total = 0.0
    for step in 0..3 {
        total += match penalty {
            Penalty::Ridge(k) => (w * w).sum() * k,
            Penalty::Toward(goal) => (w - goal).sum(),
            Penalty::Off => 0.0
        }
        penalty = if step == 0 { Penalty::Ridge(w[0]) } else { Penalty::Off }
    }
    total
}

// Horner's rule over the coefficients from `from` on, which the body computes, last one first.
@grad(wrt: [w])
func tail_polynomial(w: &Tensor<f64, [2]>, from: u64, x: f64) -> f64 {
    val coefficients = [w[0], w[1], w[0] * w[1], w[1] * w[1]]
    mut left = coefficients.slice(from..4)
    mut value = 0.0
    while left.len() > 0 {
        value = value * x + left[left.len() - 1]
        left = left.slice(0..left.len() - 1)
    }
    value
}

func readings(first: f64, step: f64) -> Vec<f64> {
    mut values: Vec<f64> = Vec::new()
    for i in 0..3 { values.push(first + step * i as f64) }
    values
}

func main() -> i32 {
    val w: Tensor<f64, [2]> = [2.0, 1.0]
    val stations = [
        Station { name: "harbour", trust: 0.5, readings: readings(0.0, 1.0) },
        Station { name: "ridge", trust: 0.9, readings: readings(0.0, 2.0) }
    ]
    val (error, by_error) = grad(misfit(&w, &stations))
    println("misfit {error}: {by_error[0]} {by_error[1]}")

    val goal: Tensor<f64, [2]> = [1.0, 1.0]
    val (cost, by_cost) = grad(schedule(&w, Penalty::Toward(goal)))
    println("schedule {cost}: {by_cost[0]} {by_cost[1]}")

    val (value, by_value) = grad(tail_polynomial(&w, 1, 3.0))
    println("polynomial {value}: {by_value[0]} {by_value[1]}")
    return (error + cost + value) as i32
}
