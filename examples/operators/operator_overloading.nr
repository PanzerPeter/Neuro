// Operator overloading through operator traits. Operators on a user type are sugar for
// trait method calls. A `Copy` struct implementing `Add`, `Sub`, `Neg` and `PartialEq` gets
// `+`, `-`, unary `-`, `==` and `!=` (the trait's provided `ne` negates `eq`), each
// monomorphized to a plain call. `Mul` is implemented twice, once per right operand
// type, and `*` picks the impl whose `Rhs` the right operand is; the method call
// `b.mul(3)` picks by its argument the same way. Each operator's
// result is printed as a vector, so the dispatch shows component by component.

@derive(Copy, Clone)
struct Vec2 {
    x: i32,
    y: i32
}

impl Add for Vec2 {
    type Output = Vec2
    func add(self, rhs: Vec2) -> Vec2 {
        Vec2 { x: self.x + rhs.x, y: self.y + rhs.y }
    }
}

impl Sub for Vec2 {
    type Output = Vec2
    func sub(self, rhs: Vec2) -> Vec2 {
        Vec2 { x: self.x - rhs.x, y: self.y - rhs.y }
    }
}

// Component-wise product with another vector...
impl Mul for Vec2 {
    type Output = Vec2
    func mul(self, rhs: Vec2) -> Vec2 {
        Vec2 { x: self.x * rhs.x, y: self.y * rhs.y }
    }
}

// ...and scaling by a number: a second impl of the same trait, with `Rhs = i32`.
impl Mul<i32> for Vec2 {
    type Output = Vec2
    func mul(self, rhs: i32) -> Vec2 {
        Vec2 { x: self.x * rhs, y: self.y * rhs }
    }
}

impl Neg for Vec2 {
    type Output = Vec2
    func neg(self) -> Vec2 {
        Vec2 { x: -self.x, y: -self.y }
    }
}

impl PartialEq for Vec2 {
    func eq(&self, rhs: &Vec2) -> bool {
        self.x == rhs.x && self.y == rhs.y
    }
}

func main() -> i32 {
    val a = Vec2 { x: 5, y: 9 }
    val b = Vec2 { x: 2, y: 3 }
    println("a        = ({a.x}, {a.y})")
    println("b        = ({b.x}, {b.y})")

    val sum  = a + b     // (7, 12)
    val diff = a - b     // (3, 6)
    val neg  = -b        // (-2, -3)
    println("a + b    = ({sum.x}, {sum.y})")
    println("a - b    = ({diff.x}, {diff.y})")
    println("-b       = ({neg.x}, {neg.y})")

    val prod  = a * b    // (10, 27)
    val twice = b * 2    // (4, 6)
    println("a * b    = ({prod.x}, {prod.y})")
    println("b * 2    = ({twice.x}, {twice.y})")
    val scaled = b.mul(3)   // (6, 9)
    val again  = a.mul(b)   // (10, 27)
    println("b.mul(3) = ({scaled.x}, {scaled.y})")
    println("a.mul(b) = ({again.x}, {again.y})")

    val equal = a == b
    val differ = a != b
    println("a == b   = {equal}")
    println("a != b   = {differ}")

    mut total = sum.x + sum.y + diff.x + diff.y + neg.x + neg.y   // 7+12+3+6-2-3 = 23
    total += prod.x + prod.y - twice.x - twice.y                   // +37-10 -> 50
    if a == b {
        total += 100
    }
    if a != b {
        total += 1   // -> 51
    }
    println("total    = {total}")
    total
}
