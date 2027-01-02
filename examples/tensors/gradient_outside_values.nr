// A `@grad` body that chooses between values it was given: which readings to use, which
// penalty to apply, which part of a list is left, and which tensor to compare with. Only what
// the path chose is read, and nothing is copied to choose it.

enum Penalty { Ridge(f64), Toward(Tensor<f64, [2]>), Off }

struct Shape { scale: f64, outline: Tensor<f64, [2]> }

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

// The shape with the scale closest to `size`. The derivative does not go through it, and calls it
// once per use: the borrow it returns is kept for the reverse pass.
@no_grad
func closest(shapes: &Vec<Shape>, size: f64) -> &Shape {
    mut at = 0u64
    for i in 0..shapes.len() {
        if (shapes[i].scale - size).abs() < (shapes[at].scale - size).abs() { at = i }
    }
    &shapes[at]
}

// How far `w` is from the shape of each size, and then from the first or the last one.
@grad(wrt: [w])
func distance(w: &Tensor<f64, [2]>, shapes: &Vec<Shape>, sizes: i32) -> f64 {
    mut total = 0.0
    for size in 0..sizes {
        val shape = closest(shapes, size as f64)
        val gap = w - &shape.outline
        total += (&gap * &gap).sum() * shape.scale
    }
    val last = if sizes > 2 { &shapes[shapes.len() - 1].outline } else { &shapes[0].outline }
    val gap = w - last
    total + (&gap * &gap).sum()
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

    mut shapes: Vec<Shape> = Vec::new()
    shapes.push(Shape { scale: 1.0, outline: [1.0, 1.0] })
    shapes.push(Shape { scale: 3.0, outline: [0.0, 2.0] })
    val (far, by_far) = grad(distance(&w, &shapes, 4))
    println("distance {far}: {by_far[0]} {by_far[1]}")
    return (error + cost + value + far) as i32
}
