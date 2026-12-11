// A ledger of measured quantities. `Qty<U, V>` pairs a unit tag with a value, and impls
// cover chosen instances only: `Qty<Metres, f64>` and `Qty<Seconds, f64>` each convert in
// their own way, and every `Qty<U, i64>` counts as whole units. The quantities pass through
// a bounded generic, a closure and a `Vec`, and an enum picks which total to report.

struct Metres {}
struct Seconds {}

struct Qty<U, V> {
    unit: U,
    value: V
}

trait Report {
    func report(&self) -> string
    func scaled(&self) -> i64
}

impl Report for Qty<Metres, f64> {
    func report(&self) -> string { "{self.value} m" }
    func scaled(&self) -> i64 { (self.value * 100.0) as i64 }
}

impl Report for Qty<Seconds, f64> {
    func report(&self) -> string { "{self.value} s" }
    func scaled(&self) -> i64 { (self.value * 1000.0) as i64 }
}

// Every whole-unit quantity, whatever its unit.
impl<U> Qty<U, i64> {
    func whole(&self) -> i64 { self.value }
}

func describe<Q: Report>(label: string, q: &Q) -> i64 {
    println("{label}: {q.report()} -> {q.scaled()}")
    q.scaled()
}

enum Pick {
    Length,
    Time,
    Count
}

func main() -> i32 {
    val run = Qty { unit: Metres {}, value: 4.25 }
    val lap = Qty { unit: Seconds {}, value: 1.5 }
    val steps = Qty { unit: Metres {}, value: 12i64 }

    val cm = describe("run", &run)
    val ms = describe("lap", &lap)

    mut counts: Vec<i64> = Vec::new()
    for i in 1..4 {
        counts.push(Qty { unit: Seconds {}, value: i as i64 * 10 }.whole())
    }
    val add_steps = |total: i64| total + steps.whole()
    mut sum = 0i64
    for c in counts {
        sum = sum + c
    }
    val counted = add_steps(sum)

    for pick in [Pick::Length, Pick::Time, Pick::Count] {
        val total = match pick {
            Pick::Length => cm,
            Pick::Time => ms,
            Pick::Count => counted
        }
        println("total {total}")
    }
    (cm + ms + counted) as i32 % 256
}
