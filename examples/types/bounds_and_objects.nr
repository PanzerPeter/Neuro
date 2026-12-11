// Bounds that reach operators and borrows, and trait objects that name their parts.
//
// An operator trait in a bound gives a generic body the operator: `T: Add<Output = T>`
// lets `a + b` add two `T`s, whether `T` is `i32`, `f64` or a struct with its own `impl
// Add`. A shared reference meets every derivable bound its referent meets, so `&Point`
// passes for `T: Debug + PartialEq` and compares the points, not the addresses. A
// `&dyn Sub` passes where a `&dyn Super` is expected, and `dyn Trait<Assoc = T>` names a
// trait object whose trait has an associated type.

@derive(Copy, Clone, Debug, PartialEq)
struct Point {
    x: f64,
    y: f64,
}

impl Add for Point {
    type Output = Point

    func add(self, rhs: Point) -> Point {
        Point { x: self.x + rhs.x, y: self.y + rhs.y }
    }
}

impl Neg for Point {
    type Output = Point

    func neg(self) -> Point {
        Point { x: -self.x, y: -self.y }
    }
}

// One generic sum serves every type with an `Add` whose result is the same type.
func total<T: Add<Output = T> + Copy>(items: [T; 3], zero: T) -> T {
    mut sum = zero
    for item in items {
        sum = sum + item
    }
    sum
}

func flip<T: Neg<Output = T>>(value: T) -> T {
    -value
}

// `T` may be a borrow: `&Point` is `Debug` and `PartialEq` because `Point` is.
func report<T: Debug + PartialEq>(a: T, b: T) -> string {
    if a == b { "{a:?} twice" } else { "{a:?} and {b:?}" }
}

trait Shape {
    func area(&self) -> f64
}

trait Named: Shape {
    func name(&self) -> string
}

struct Square {
    side: f64,
}

impl Shape for Square {
    func area(&self) -> f64 {
        self.side * self.side
    }
}

impl Named for Square {
    func name(&self) -> string {
        "square"
    }
}

// Takes the supertrait object; a `&dyn Named` coerces to it.
func area_of(shape: &dyn Shape) -> f64 {
    shape.area()
}

trait Reading {
    type Unit

    func value(&self) -> Self::Unit
}

struct Thermometer {
    celsius: i32,
}

impl Reading for Thermometer {
    type Unit = i32

    func value(&self) -> i32 {
        self.celsius
    }
}

// The binding says what `value()` returns through the object.
func warmest(readings: [&dyn Reading<Unit = i32>; 2]) -> i32 {
    mut best = readings[0].value()
    for reading in readings {
        if reading.value() > best {
            best = reading.value()
        }
    }
    best
}

func main() -> i32 {
    val p = Point { x: 1.0, y: 2.0 }
    val q = Point { x: 0.5, y: -1.0 }
    println("{total([p, q, p], Point { x: 0.0, y: 0.0 }):?}")
    println("{total([1, 2, 3], 0)} {total([0.25, 0.5, 1.0], 0.0)} {flip(7)} {flip(q):?}")

    val r = Point { x: 1.0, y: 2.0 }
    println(report(&p, &r))
    println(report(&p, &q))

    val square = Square { side: 3.0 }
    val named: &dyn Named = &square
    println("{named.name()} has area {area_of(named)}")

    val inside = Thermometer { celsius: 21 }
    val outside = Thermometer { celsius: 14 }
    val first: &dyn Reading<Unit = i32> = &outside
    val second: &dyn Reading<Unit = i32> = &inside
    warmest([first, second]) + total([1, 2, 3], 0)
}
