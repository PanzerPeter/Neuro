// Fitting a cubic in two stages. Each call of the loss gets both data sets and a schedule, and
// picks inside the derivative: the easy samples first, then all of them; the regularizer the
// caller passed, then the one the stage puts in its place. The coefficients are an array the
// forward pass walks from its end.

enum Regularizer { Anchor(Tensor<f64, [4]>), Decay(f64), Free }

struct Samples { label: string, at: Vec<f64>, target: Vec<f64> }

impl Samples {
    func of(label: string, from: f64, count: i32, step: f64) -> Samples {
        mut at: Vec<f64> = Vec::new()
        mut target: Vec<f64> = Vec::new()
        for i in 0..count {
            val x = from + step * i as f64
            at.push(x)
            target.push(1.0 - 2.0 * x + 0.5 * x * x * x)
        }
        Samples { label: label, at: at, target: target }
    }
}

// The polynomial with the coefficients `terms`, highest first.
func horner(terms: &[f64], x: f64) -> f64 {
    match terms {
        [] => 0.0,
        [only] => only,
        _ => horner(terms.slice(0..terms.len() - 1), x) * x + terms[terms.len() - 1]
    }
}

@grad(wrt: [w])
func loss(
    w: &Tensor<f64, [4]>,
    easy: &Samples,
    full: &Samples,
    given: &Regularizer,
    stage: i32
) -> f64 {
    val samples = if stage == 0 { easy } else { full }
    val decay = Regularizer::Decay(0.0)
    val regularizer = if stage == 0 { given } else { &decay }

    // Lowest power first, as `w` holds them, and read backwards by Horner's rule.
    val terms = [w[0], w[1], w[2], w[3]]
    mut total = 0.0
    for (i, x) in samples.at.iter().enumerate() {
        mut value = 0.0
        for term in terms.iter().rev() { value = value * *x + *term }
        val error = value - samples.target[i]
        total += error * error
    }
    total = total / samples.at.len() as f64
    match regularizer {
        Regularizer::Decay(rate) => total + (w * w).sum() * rate,
        _ => total
    }
}

// How far the weights are from where the schedule wants them, whatever it holds.
@grad(wrt: [w])
func pull(w: &Tensor<f64, [4]>, regularizer: Regularizer) -> f64 {
    match regularizer {
        Regularizer::Anchor(goal) => { val gap = w - goal
            (&gap * &gap).sum() },
        Regularizer::Decay(rate) => (w * w).sum() * rate,
        Regularizer::Free => 0.0
    }
}

func main() -> i32 {
    val easy = Samples::of("easy", -0.5, 5, 0.25)
    val full = Samples::of("full", -1.5, 13, 0.25)
    val given = Regularizer::Decay(0.001)
    mut w: Tensor<f64, [4]> = Tensor::zeros()
    for stage in 0..2 {
        mut last = 0.0
        for step in 0..3000 {
            val (l, g) = grad(loss(&w, &easy, &full, &given, stage))
            w -= 0.05 * g
            last = l
        }
        println("stage {stage}: {if last < 0.05 { "fitted" } else { "missed" }}")
    }
    val wanted = [1.0, -2.0, 0.0, 0.5]
    for (i, goal) in wanted.iter().enumerate() { println("w{i} {(w[i] - *goal).abs() < 0.001}") }

    val (gap, g) = grad(pull(&w, Regularizer::Anchor([1.0, -2.0, 0.0, 0.5])))
    println("anchored {gap < 0.001} {g[0].abs() < 0.001}")
    val value = horner(&[0.5, 0.0, -2.0, 1.0], 2.0)
    println("horner {value}")
    return full.at.len() as i32
}
