// Impl coverage: an `impl` for a generic type may name one instance (`Pair<i32, f64>`), a
// subset of its instances (`Pair<T, T>`), or the type's parameters under other names and in
// another order. Each instance gets the methods of the impls its type arguments match.

trait Describe {
    func describe(&self) -> string
}

struct Pair<A, B> {
    first: A,
    second: B
}

// One instance: only `Pair<i32, f64>` describes itself.
impl Describe for Pair<i32, f64> {
    func describe(&self) -> string { "count {self.first} at {self.second}" }
}

// A subset: both halves have one type, so they can be compared.
impl<T: Copy + Comparable> Pair<T, T> {
    func larger(&self) -> T {
        if self.first > self.second { self.first } else { self.second }
    }
}

// Renamed and reordered parameters: `L` and `R` stand for the declaration's `A` and `B`.
impl<R, L> Pair<L, R> {
    func swap(self) -> Pair<R, L> { Pair { first: self.second, second: self.first } }
}

func main() -> i32 {
    val reading = Pair { first: 3, second: 1.5 }
    println(reading.describe())

    val scores = Pair { first: 12, second: 40 }
    println("larger score: {scores.larger()}")

    val turned = Pair { first: 2.5, second: 8 }.swap()
    println(turned.describe())
    turned.first + scores.larger()
}
