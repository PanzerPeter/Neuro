// Integration example: bounds and trait objects with collections, closures and enums.
// Sensors sit behind `&dyn Probe<Reading = i32>` (a trait object binding its associated
// type) and are handed to a function taking the supertrait object `&dyn Device`. Readings
// are summed by one generic over `T: Add<Output = T>`, run for `i32` and for a user
// `Pair` type. Borrows of `Tag` records are counted in a `HashMap<&Tag, i32>`, because a
// `&Tag` is `PartialEq` and `Hashable` when `Tag` is, and a closure and an enum `match`
// classify the totals.

trait Device {
    func id(&self) -> string
}

trait Probe: Device {
    type Reading

    func read(&self) -> Self::Reading
}

struct Thermo {
    name: string,
    base: i32,
}

struct Hygro {
    percent: i32,
}

impl Device for Thermo {
    func id(&self) -> string {
        self.name.clone()
    }
}

impl Probe for Thermo {
    type Reading = i32

    func read(&self) -> i32 {
        self.base + 2
    }
}

impl Device for Hygro {
    func id(&self) -> string {
        "hygro"
    }
}

impl Probe for Hygro {
    type Reading = i32

    func read(&self) -> i32 {
        self.percent
    }
}

@derive(Copy, Clone, Debug, PartialEq)
struct Pair {
    lo: i32,
    hi: i32,
}

impl Add for Pair {
    type Output = Pair

    func add(self, rhs: Pair) -> Pair {
        Pair { lo: self.lo + rhs.lo, hi: self.hi + rhs.hi }
    }
}

@derive(Debug, PartialEq, Hashable)
struct Tag {
    zone: string,
}

enum Level {
    Low,
    High(i32),
}

func sum_all<T: Add<Output = T> + Copy>(values: Vec<T>, zero: T) -> T {
    mut total = zero
    for v in values {
        total = total + v
    }
    total
}

// Takes the supertrait object: every `&dyn Probe<...>` coerces to it.
func label(device: &dyn Device) -> string {
    "[{device.id()}]"
}

func count<T: PartialEq + Hashable + Copy>(keys: Vec<T>) -> i32 {
    mut seen: HashMap<T, i32> = HashMap::new()
    for k in keys {
        val n = seen.get(k) ?? 0
        seen.insert(k, n + 1)
    }
    seen.len() as i32
}

func main() -> i32 {
    val kitchen = Thermo { name: "kitchen", base: 19 }
    val hall = Thermo { name: "hall", base: 16 }
    val air = Hygro { percent: 40 }

    mut probes: Vec<&dyn Probe<Reading = i32>> = Vec::new()
    probes.push(&kitchen)
    probes.push(&hall)
    probes.push(&air)

    mut readings: Vec<i32> = Vec::new()
    mut ranges: Vec<Pair> = Vec::new()
    for p in probes {
        val r = p.read()
        println("{label(p)} {r}")
        readings.push(r)
        ranges.push(Pair { lo: r - 1, hi: r + 1 })
    }

    val total = sum_all(readings, 0)
    val span = sum_all(ranges, Pair { lo: 0, hi: 0 })
    println("total {total} span {span:?}")

    val classify = |t: i32| if t > 50 { Level::High(t - 50) } else { Level::Low }
    val over = match classify(total) {
        Level::High(by) => by,
        Level::Low => 0,
    }

    val north = Tag { zone: "north" }
    val north_again = Tag { zone: "north" }
    val south = Tag { zone: "south" }
    mut tags: Vec<&Tag> = Vec::new()
    tags.push(&north)
    tags.push(&south)
    tags.push(&north_again)
    val zones = count(tags)
    println("zones {zones} same {&north == &north_again}")

    over + zones * 100
}
