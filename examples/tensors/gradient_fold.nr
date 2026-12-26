// Gradients through `.reduce`, and through a `.map` whose function reads the weights being
// fitted. Both run over a tensor whose length is known only at run time. The reverse pass is
// a loop over the elements, so the length changes the running time and not the program.

// A polynomial with learned coefficients. The closure reads `c` for every element, and each
// read adds its partial to one sum per coefficient.
func curve(c: &Tensor<f32, [3]>, xs: &Tensor<f32, [?]>) -> Tensor<f32, [?]> {
    xs.map(|x| c[0] + x * (c[1] + x * c[2]))
}

// The value of a stream of payments today: every step discounts what has been added so far.
@grad(wrt: [c, decay])
func shortfall(
    c: &mut Tensor<f32, [3]>,
    decay: &mut Tensor<f32, [1]>,
    xs: &Tensor<f32, [?]>
) -> Tensor<f32, []> {
    val payments = curve(c, xs)
    val value = payments.reduce(0.0f32, |acc, p| acc * decay[0] + p)
    val error = value - 12.0
    Tensor::scalar(error * error)
}

func main() -> i32 {
    mut c: Tensor<f32, [3]> = [1.0, 0.5, 0.25]
    mut decay: Tensor<f32, [1]> = [0.5]
    val ages: Tensor<f32, [4]> = [0.0, 1.0, 2.0, 1.0]
    val xs: Tensor<f32, [?]> = ages

    val first = shortfall(&mut c, &mut decay, &xs)
    first.backward()
    println("shortfall {first.item():.3}")
    println("d/dc = ({c.grad()[0]:.3}, {c.grad()[1]:.3}, {c.grad()[2]:.3})")
    println("d/ddecay = {decay.grad()[0]:.3}")

    mut steps = 0
    mut last = first.item()
    while last > 0.0001 && steps < 100 {
        val l = shortfall(&mut c, &mut decay, &xs)
        l.backward()
        c -= c.grad() * 0.005
        decay -= decay.grad() * 0.001
        last = l.item()
        steps += 1
    }
    println("{steps} steps, decay {decay[0]:.3}")
    return steps
}
