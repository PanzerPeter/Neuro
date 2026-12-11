// Neuro Example: Named arguments on methods. Two types declare `area` with their
// parameters in different orders, and each call binds its labels by its receiver's type.
// A receiver built by a call runs first, then the arguments in the order they are written.

struct Rect {
    w: i32,
    h: i32
}

struct Tile {
    side: i32
}

impl Rect {
    func area(&self, scale: i32, pad: i32) -> i32 {
        return (self.w + pad) * (self.h + pad) * scale
    }
}

impl Tile {
    func area(&self, pad: i32, scale: i32) -> i32 {
        return (self.side + pad) * (self.side + pad) * scale
    }
}

func note(label: string, value: i32) -> i32 {
    println("evaluated {label}")
    return value
}

func make_tile(side: i32) -> Tile {
    println("evaluated receiver")
    return Tile { side: side }
}

func main() -> i32 {
    // (2 + 1) * (3 + 1) * 2 = 24 both ways: the labels pick the parameters.
    val rect = Rect { w: 2, h: 3 }
    val by_name = rect.area(pad: 1, scale: 2)
    val by_position = rect.area(2, 1)
    println("rect.area(pad: 1, scale: 2) = {by_name}")
    println("rect.area(2, 1)             = {by_position}")
    if by_name != by_position {
        return 1
    }

    // `Tile` lists `pad` first, so the same labels bind the other way round. The
    // receiver runs, then `scale`, then `pad`, as written: (3 + 1) * (3 + 1) * 2 = 32.
    val tile = make_tile(3).area(scale: note("scale", 2), pad: note("pad", 1))
    println("make_tile(3).area(scale: 2, pad: 1) = {tile}")
    return by_name + tile
}
