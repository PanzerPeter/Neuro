// Gradients through code that changes its values in place: a `&mut` argument, a walk over
// `&mut` elements, and elements stored one at a time. A store forgets what the element held,
// so the gradient of the value it replaced ends there.

// A cumulative sum, each element made from the one before it.
@grad
func running_total(x: &Tensor<f64, [4]>) -> f64 {
    mut total: Tensor<f64, [4]> = Tensor::zeros()
    total[0] = x[0]
    for i in 1..4 { total[i] = total[i - 1] + x[i] }
    (&total * &total).sum()
}

func damp(speed: &mut f64, drag: f64) {
    *speed *= 1.0 - drag
}

// How far a pushed cart rolls, its speed damped by a helper after every push.
@grad(wrt: [pushes, drag])
func distance(pushes: &Tensor<f64, [3]>, drag: f64) -> f64 {
    mut speed = 0.0
    mut position = 0.0
    for push in pushes {
        speed += push
        damp(&mut speed, drag)
        position += speed
    }
    position
}

// Every weight squared where it stands, then one of them overwritten.
@grad(wrt: [w])
func pinned(w: &Tensor<f64, [3]>, at: i32) -> f64 {
    mut weights = [w[0], w[1], w[2]]
    for weight in &mut weights { *weight = *weight * *weight }
    weights[at] = 1.0
    weights[0] + weights[1] + weights[2]
}

func main() -> i32 {
    val x: Tensor<f64, [4]> = [1.0, 2.0, 0.0, -1.0]
    val (total, by_x) = grad(running_total(&x))
    println("totals {total}: {by_x[0]} {by_x[1]} {by_x[2]} {by_x[3]}")

    val pushes: Tensor<f64, [3]> = [4.0, 0.0, 2.0]
    val (rolled, g) = grad(distance(&pushes, 0.5))
    println("rolled {rolled}: {g.pushes[0]} {g.pushes[1]} {g.pushes[2]}, drag {g.drag}")

    val w: Tensor<f64, [3]> = [3.0, 5.0, 2.0]
    val (kept, by_w) = grad(pinned(&w, 1))
    println("pinned {kept}: {by_w[0]} {by_w[1]} {by_w[2]}")
    return (total + rolled + kept) as i32
}
