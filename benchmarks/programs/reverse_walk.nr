// Reverse-iteration throughput: fill a Vec, then sweep it repeatedly from the last
// element with `v.iter().rev()`. Each element is weighted by how many came before it
// in the walk, so the result depends on the order, and the XOR against the outer
// counter stops the repeat loop from being folded.

func work(n: i32) -> i64 {
    mut v: Vec<i64> = Vec::new()
    for i in 0..n {
        v.push((i as i64) % 97)
    }
    mut acc: i64 = 0
    for r in 0i64..7000i64 {
        mut k: i64 = 0
        for x in v.iter().rev() {
            acc += (*x ^ r) * k
            k += 1
        }
    }
    return acc
}

func main() -> i32 {
    println("acc = {work(50000)}")
    return 0
}
