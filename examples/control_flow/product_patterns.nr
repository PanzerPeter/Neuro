// Patterns that look inside tuples, structs and strings. A tuple or struct pattern tests each
// position it names and binds the rest; `..` skips the fields left unnamed. A string literal
// pattern compares bytes. `()` is the unit value, so `Ok(())` matches a `Result<(), E>` that
// succeeded. A destructuring `val` takes `field: pattern` to bind a field under another name.

struct Point { x: i32, y: i32 }

struct Segment { from: Point, to: Point }

// Struct patterns: test a field, bind the others, skip the rest with `..`.
func quadrant(p: Point) -> string {
    match p {
        Point { x: 0, y: 0 } => "origin",
        Point { x: 0, .. } | Point { y: 0, .. } => "axis",
        Point { x, y } if x > 0 && y > 0 => "first",
        _ => "elsewhere"
    }
}

// A tuple pattern is a product: the checker reads both positions, so this needs no `_` arm.
func gate(signal: (bool, bool)) -> i32 {
    match signal {
        (true, true) => 3,
        (true, false) => 2,
        (false, on) => if on { 1 } else { 0 }
    }
}

// A `string` has too many values to list, so its match ends in a binding or `_`.
func opcode(word: &string) -> i32 {
    match word {
        "add" => 1,
        "sub" => 2,
        "" => 0,
        _ => -1
    }
}

func save(ok: bool) -> Result<(), i32> {
    if ok { Ok(()) } else { Err(42) }
}

func main() -> i32 {
    val q1 = quadrant(Point { x: 0, y: 0 })
    val q2 = quadrant(Point { x: 0, y: 7 })
    val q3 = quadrant(Point { x: 2, y: 3 })
    val q4 = quadrant(Point { x: -2, y: 3 })
    println("{q1} {q2} {q3} {q4}")

    val g = gate((true, false)) * 100 + gate((false, true)) * 10 + gate((false, false))
    println("gate: {g}")

    val add = "add"
    val sub = "s" + "ub"
    val nop = "mul"
    val ops = opcode(&add) * 100 + opcode(&sub) * 10 + opcode(&nop)
    println("ops: {ops}")

    val code = match save(false) {
        Ok(()) => 0,
        Err(e) => e
    }
    if val Ok(()) = save(true) {
        println("saved")
    }

    // `field: pattern` renames a field or reaches inside it.
    val seg = Segment { from: Point { x: 1, y: 2 }, to: Point { x: 4, y: 6 } }
    val Segment { from: Point { x: x0, y: y0 }, to: end } = seg
    val Point { x: x1, y: y1 } = end
    val dx = x1 - x0
    val dy = y1 - y0
    println("span: {dx} x {dy}")

    code
}
