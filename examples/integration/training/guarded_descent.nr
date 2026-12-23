// A line fitted to data with holes and outliers, by a loss that leaves early.
// Integration example: `match`, `continue`, `break` and an early `return` inside a `@grad`
// method, a `HashMap` walked by the loss, a struct carried through the loop, `??`, a
// `@no_grad` lookup, `wrt:` fields, and `.backward()` in a `pool` on every step. The
// compiler writes the derivative of the path each call took, so a sample the loss skips
// pulls on nothing.

enum Reading { Value(f32), Missing, Stop }

export struct Line {
    export slope: Tensor<f32, [1]>,
    export offset: Tensor<f32, [1]>
}

// What the loop has gathered so far.
struct Tally {
    total: f32,
    used: i32
}

// How much a sample counts: positions the table does not list count once.
@no_grad
func weight(table: &HashMap<i32, f32>, at: i32) -> f32 {
    match table.get(at) {
        Option::Some(k) => *k,
        Option::None => 1.0
    }
}

func residual(predicted: f32, reading: &Reading) -> Option<f32> {
    match reading {
        Reading::Value(y) => {
            val error = predicted - y
            // An outlier says nothing about the line.
            if error * error > 400.0 { return Option::None }
            Option::Some(error)
        }
        _ => Option::None
    }
}

impl Line {
    @grad(wrt: [self.slope, self.offset])
    func loss(&mut self, readings: &[Reading], table: &HashMap<i32, f32>) -> Tensor<f32, []> {
        mut tally = Tally { total: 0.0, used: 0 }
        for (i, reading) in readings.enumerate() {
            match reading {
                Reading::Missing => { continue },
                Reading::Stop => { break },
                Reading::Value(_) => {}
            }
            val at = i as i32
            val predicted = self.slope[0] * (at as f32) + self.offset[0]
            val Option::Some(error) = residual(predicted, reading) else { continue }
            tally.total += error * error * weight(table, at)
            tally.used += 1
        }
        if tally.used == 0 { return Tensor::scalar(0.0) }
        // The table's entries double as a pull toward small weights.
        for (_, k) in table { tally.total += *k * 0.0001 * self.slope[0] * self.slope[0] }
        Tensor::scalar(tally.total / (tally.used as f32))
    }
}

func main() -> i32 {
    // y = 2 x + 1, with a hole, an outlier, and a tail behind the stop mark.
    val readings = [
        Reading::Value(1.0), Reading::Value(3.0), Reading::Missing, Reading::Value(7.0),
        Reading::Value(900.0), Reading::Value(11.0), Reading::Stop, Reading::Value(-50.0)
    ]
    mut table: HashMap<i32, f32> = HashMap::new()
    table.insert(3, 0.5)

    mut line = Line { slope: [0.0], offset: [0.0] }
    mut steps = 0
    loop {
        mut last = 0.0f32
        pool {
            val l = line.loss(&readings, &table)
            l.backward()
            line.slope -= line.slope.grad() * 0.05
            line.offset -= line.offset.grad() * 0.05
            last = l.item()
        }
        steps += 1
        if last < 0.001 || steps == 1000 { break }
    }
    println("{steps} steps: y = {line.slope[0]:.2} x + {line.offset[0]:.2}")

    val empty = line.loss(&[Reading::Missing, Reading::Stop], &table)
    println("no samples: {empty.item()}")
    return steps % 256
}
