// Static and dynamic dispatch: the two ways to satisfy a trait bound. `impl Trait` is
// shorthand for an anonymous type parameter, so the compiler emits one copy per concrete
// type, with no indirection. `dyn Trait` is a single runtime type that can hold any
// implementor. The reference carries a value pointer and a method-table pointer, and each
// call costs one indirection. `dyn Trait` appears only behind a reference, and only for an
// object-safe trait: every method takes `&self` or `&mut self`.

trait Speaker {
    func volume(&self) -> i32

    // A default method: an implementor inherits this unless it defines its own.
    func legs(&self) -> i32 { 4 }
}

@derive(Copy)
struct Dog {
    size: i32,
}

@derive(Copy)
struct Bird {
    size: i32,
}

impl Speaker for Dog {
    func volume(&self) -> i32 { self.size * 3 }
}

impl Speaker for Bird {
    func volume(&self) -> i32 { self.size * 2 }
    func legs(&self) -> i32 { 2 }
}

// Static dispatch. Monomorphized: the compiler generates a separate copy of this
// body for Dog and for Bird, each calling its method directly.
func loud_static(s: &impl Speaker) -> i32 {
    s.volume()
}

// Dynamic dispatch. ONE copy of this body serves both types; `volume` and `legs`
// are looked up in the receiver's method table at runtime. Note that Dog reaches
// the inherited default `legs`, while Bird reaches its own override.
func loud_dyn(s: &dyn Speaker) -> i32 {
    s.volume() + s.legs()
}

// `impl Trait` in return position is static dispatch too. The caller gets the one
// concrete type the body produces, here an adapter chain over a range, without the
// signature having to spell it.
func even_sizes(n: i32) -> impl Iterator<Item = i32> {
    (1..n).filter(|size| size % 2 == 0)
}

// A trait's method may return `impl Trait` too. Each implementor's body picks its own type,
// and a generic caller sees only that the result is a `Speaker`. Such a trait has no method
// table, since the implementors' results differ in size, so it is used through bounds only.
trait Breeder {
    func young(&self) -> impl Speaker
}

impl Breeder for Dog {
    func young(&self) -> impl Speaker { Dog { size: self.size - 3 } }
}

impl Breeder for Bird {
    func young(&self) -> impl Speaker { Bird { size: 1 } }
}

func young_volume<B: Breeder>(b: &B) -> i32 {
    b.young().volume()
}

func main() -> i32 {
    val d = Dog { size: 5 }    // volume 15, legs 4 (inherited default)
    val b = Bird { size: 4 }   // volume  8, legs 2 (overridden)

    val stat = loud_static(&d) // 15
    println("loud_static(&Dog)  static  -> {stat}")

    // The same function, two different concrete types behind one interface.
    val a = loud_dyn(&d)       // 15 + 4 = 19
    val c = loud_dyn(&b)       //  8 + 2 = 10
    println("loud_dyn(&Dog)     dynamic -> {a}   (volume 15 + inherited legs 4)")
    println("loud_dyn(&Bird)    dynamic -> {c}   (volume 8 + overridden legs 2)")

    // Sizes 2, 4 and 6, each a Dog called through static dispatch.
    mut herd = 0
    for size in even_sizes(7) {
        herd += loud_static(&Dog { size: size })
    }
    println("even_sizes(7) herd static  -> {herd}   (volumes 6 + 12 + 18)")

    // A Dog of size 2 (volume 6) and a Bird of size 1 (volume 2).
    val young = young_volume(&d) + young_volume(&b)
    println("young_volume over both     -> {young}    (volumes 6 + 2)")

    val total = stat + a + c + herd + young
    println("total                      -> {total}")
    total                      // 15 + 19 + 10 + 36 + 8 = 88
}
