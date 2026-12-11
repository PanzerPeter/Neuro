// Factories that hide what they build. Integration example: a trait method returning
// `impl Trait`, each implementor choosing its own shape, a generic `impl` whose method
// returns an iterator adapter per instance, a method with its own type parameter, calls
// through a bound that see only the promised trait, closures, and a `Vec` of results.
// Every `impl Trait` here is static dispatch: the caller gets the concrete type, with no
// method table or allocation behind it.

trait Shape {
    func area(&self) -> i32
}

struct Square {
    side: i32,
}

struct Rect {
    width: i32,
    height: i32,
}

impl Shape for Square {
    func area(&self) -> i32 { self.side * self.side }
}

impl Shape for Rect {
    func area(&self) -> i32 { self.width * self.height }
}

// Each factory decides what `build` returns; the trait only promises a `Shape`.
trait Factory {
    func size(&self) -> i32
    func build(&self) -> impl Shape

    // A default body returning `impl Trait` is copied into each impl, where it is typed.
    func doubled(&self) -> impl Shape { Square { side: self.size() * 2 } }
}

struct SquareShop {
    side: i32,
}

struct RectShop {
    width: i32,
}

impl Factory for SquareShop {
    func size(&self) -> i32 { self.side }
    func build(&self) -> impl Shape { Square { side: self.side } }
}

impl Factory for RectShop {
    func size(&self) -> i32 { self.width }
    func build(&self) -> impl Shape { Rect { width: self.width, height: 3 } }
}

// Through the bound, `build()` is some `Shape`: `area` is all the body may call on it.
func output<F: Factory>(f: &F) -> i32 {
    f.build().area() + f.doubled().area()
}

// A batch of sizes for any element type. The adapter each instance returns borrows
// nothing from `self`, so it outlives the batch it came from.
struct Batch<T> {
    tag: T,
    count: i32,
}

impl<T> Batch<T> {
    func sizes(&self) -> impl Iterator<Item = i32> {
        (1..=self.count).map(|i| i * 2)
    }

    // A method's own type parameter: the factory it is given decides the result.
    func first<F: Factory>(&self, f: F) -> impl Shape { f.build() }
}

func main() -> i32 {
    val squares = SquareShop { side: 3 }
    val rects = RectShop { width: 4 }

    // 9 + 36 and 12 + 64.
    val from_squares = output(&squares)
    val from_rects = output(&rects)
    println("output(SquareShop)  = {from_squares}")
    println("output(RectShop)    = {from_rects}")

    // Sizes 2, 4, 6 each make a square shop; the closure sums their areas.
    val batch = Batch { tag: "shops", count: 3 }
    mut areas: Vec<i32> = Vec::new()
    for size in batch.sizes() {
        areas.push(SquareShop { side: size }.build().area())
    }
    val area_of = |i: i64| areas[i]
    val batch_total = area_of(0) + area_of(1) + area_of(2)
    println("batch of {batch.tag}      = {batch_total}")

    // The same batch template at another element type; `first` returns a `Rect` here.
    val counted = Batch { tag: 7, count: 1 }
    val head = counted.first(RectShop { width: 5 }).area()
    println("first(RectShop)     = {head}")

    // 45 + 76 + (4 + 16 + 36) + 15 = 192.
    val total = from_squares + from_rects + batch_total + head
    println("total               = {total}")
    total
}
