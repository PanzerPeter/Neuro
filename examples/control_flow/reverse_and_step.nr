// `.rev()` and `.step(n)` beyond ranges.
//
// `.iter().rev()` walks an array, slice or `Vec` by borrow from its last element, and
// `.rev()` written on an array or `Vec` head walks it by value the same way. `.step(n)`
// takes every iterator: the first element, then every `n`th after it. Both are values that
// bind, chain and pass to a generic consumer like any other adapter.

// Any stream of borrowed `i32`s, read as the digits of one number.
func digits<I: Iterator<Item = &i32>>(values: I) -> i32 {
    mut number = 0
    for value in values {
        number = number * 10 + *value
    }
    number
}

func main() -> i32 {
    val samples = [3, 1, 4, 1, 5, 9]
    println("newest first  {digits(samples.iter().rev())}")
    println("every second  {digits(samples.iter().step(2))}")
    println("both          {digits(samples.iter().rev().step(2))}")

    // A by-value head moves each element out from the end. `names` is consumed.
    mut names: Vec<string> = Vec::new()
    names.push("ada")
    names.push("grace")
    names.push("linus")
    mut order = ""
    for (position, name) in names.rev().enumerate() {
        order += "{position}:{name} "
    }
    println("stack order   {order}")

    // `.rev()` on a partly walked iterator walks what is left, from the other end.
    mut walk = samples.iter()
    walk.next()
    walk.next()
    println("rest reversed {digits(walk.rev())}")

    // Any iterator steps, adapter chains included.
    mut squares = ""
    for square in (1..=9).map(|n| n * n).step(4) {
        squares += "{square} "
    }
    println("squares       {squares}")

    mut total = 0
    for sample in samples.rev() {
        total = total * 2 + sample
    }
    total % 256
}
