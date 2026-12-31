// Two forecasters behind one trait, trained side by side by the same schedule.
//
// Combines `@grad` on a trait's method and on a method of a generic `impl`, `@no_grad`
// methods that take an enum and a `Vec` by value inside the loss, a newtype read as a
// constant, and a `HashMap` of results.

newtype Rate = f32

enum Penalty { Free, Ridge(f32), Spread(Vec<f32>) }

trait Forecast {
    func loss(&self, y: &Tensor<f32, [6]>, penalty: Penalty) -> f32
    func name(&self) -> string
}

struct Judge { floor: f32 }

impl Judge {
    // How much weight the penalty carries, chosen by data the derivative never enters.
    @no_grad
    func strength(&self, penalty: Penalty) -> f32 {
        match penalty {
            Penalty::Free => 0.0,
            Penalty::Ridge(k) => if k > self.floor { k } else { self.floor },
            Penalty::Spread(parts) => Judge::mean(parts)
        }
    }

    @no_grad
    func mean(parts: Vec<f32>) -> f32 {
        mut sum = 0.0f32
        for part in &parts { sum += *part }
        sum / parts.len() as f32
    }
}

// y[t] = a + b t
struct Trend { export p: Tensor<f32, [2]>, judge: Judge }

impl Forecast for Trend {
    @grad(wrt: [self.p])
    func loss(&self, y: &Tensor<f32, [6]>, penalty: Penalty) -> f32 {
        mut sum = 0.0f32
        for t in 0..6 {
            val miss = self.p[0] + self.p[1] * (t as f32 * 0.2) - y[t]
            sum += miss * miss
        }
        sum / 6.0 + self.judge.strength(penalty) * (&self.p * &self.p).sum()
    }

    func name(&self) -> string { "trend" }
}

// One level per season, over a season of any length.
struct Seasonal<N> { export level: Tensor<f32, [N]>, judge: Judge }

impl<N> Seasonal<N> {
    @grad(wrt: [self.level])
    func fit_loss<T>(&self, y: &Tensor<f32, [T]>, penalty: Penalty, rate: &Rate) -> f32 {
        mut sum = 0.0f32
        for t in 0..T {
            val miss = self.level[t % N] - y[t]
            sum += miss * miss
        }
        sum * rate.0 + self.judge.strength(penalty) * (&self.level * &self.level).sum()
    }
}

// The schedule: a strong pull to zero first, a mild one, then none.
func penalty(stage: i32) -> Penalty {
    match stage {
        0 => Penalty::Ridge(0.0),
        1 => {
            mut parts: Vec<f32> = Vec::new()
            for i in 1..4 { parts.push(i as f32 * 0.01) }
            Penalty::Spread(parts)
        }
        _ => Penalty::Free
    }
}

func main() -> i32 {
    val y: Tensor<f32, [6]> = [1.0, 3.0, 2.0, 4.0, 3.0, 5.0]
    mut trend = Trend { p: Tensor::<f32, [2]>::zeros(), judge: Judge { floor: 0.5 } }
    mut season = Seasonal { level: Tensor::<f32, [2]>::zeros(), judge: Judge { floor: 0.5 } }
    val rate = Rate(1.0 / 6.0)
    mut last: HashMap<string, f32> = HashMap::new()

    val steps = [40, 80, 400]
    for stage in 0..3 {
        for _ in 0..steps[stage] {
            val (a, da) = grad(trend.loss(&y, penalty(stage)))
            trend.p -= &da * 0.3
            val (b, db) = grad(season.fit_loss(&y, penalty(stage), &rate))
            season.level -= &db * 0.3
            last.insert(trend.name(), a)
            last.insert("season", b)
        }
        val a = last.get("trend") ?? 0.0
        val b = last.get("season") ?? 0.0
        println("stage {stage}: trend {a:.3}, season {b:.3}")
    }
    println("trend: {trend.p[0]:.2} + {trend.p[1] * 0.2:.2} t")
    println("season: {season.level[0]:.2} {season.level[1]:.2}")
    return (trend.p[1] * 10.0) as i32
}
