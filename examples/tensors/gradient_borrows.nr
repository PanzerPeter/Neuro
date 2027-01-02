// Gradients through a `&mut` that is decided while the code runs: chosen by a branch, returned by
// a function, or kept in a struct. A write goes to the value the borrow points at, and so does
// its gradient.

// Each amount goes to one of two sides, and the product of the totals is the result. An amount's
// gradient is the total of the other side.
@grad(wrt: [amounts])
func balance(amounts: &Tensor<f64, [4]>, left: &[bool]) -> f64 {
    mut lefts = 0.0
    mut rights = 0.0
    for (i, amount) in amounts.enumerate() {
        val side = if left[i] { &mut lefts } else { &mut rights }
        *side += amount
    }
    lefts * rights
}

func larger(a: &mut f64, b: &mut f64) -> &mut f64 {
    if *a > *b { a } else { b }
}

// The larger of two loads is cut by `share`, three times over.
@grad
func evened(a: f64, b: f64, share: f64) -> f64 {
    mut first = a
    mut second = b
    for round in 0..3 {
        val load = larger(&mut first, &mut second)
        *load *= share
    }
    first + second
}

// Writes one element after another into a tensor it borrows.
struct Pen { page: &mut Tensor<f64, [4]>, next: i32 }

impl Pen {
    func write(&mut self, value: f64) {
        self.page[self.next] = value
        self.next += 1
    }
}

@grad
func powers(x: f64) -> f64 {
    mut page: Tensor<f64, [4]> = Tensor::zeros()
    if true {
        mut pen = Pen { page: &mut page, next: 0 }
        mut power = 1.0
        for i in 0..4 {
            power *= x
            pen.write(power)
        }
    }
    page.sum()
}

func main() -> i32 {
    val amounts: Tensor<f64, [4]> = [1.0, 2.0, 3.0, 5.0]
    val (product, g) = grad(balance(&amounts, &[true, false, false, true]))
    println("balance {product}: {g[0]} {g[1]} {g[2]} {g[3]}")

    val (left, by) = grad(evened(8.0, 6.0, 0.5))
    println("evened {left}: a {by.a}, b {by.b}, share {by.share}")

    val (sum, slope) = grad(powers(2.0))
    println("powers {sum}: {slope}")
    return (product + left + sum) as i32
}
