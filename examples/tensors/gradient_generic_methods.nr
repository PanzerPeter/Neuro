// `@grad` on every kind of method. One generic layer trains at two sizes, each with a
// derivative compiled for its own shapes; a trait's method is differentiated where the
// receiver's type is known; an associated function is differentiated like a plain function,
// here twice, for Newton's method. `@no_grad` methods are constants to the derivative.

export struct Linear<I, O> {
    export w: Tensor<f32, [I, O]>,
    export b: Tensor<f32, [O]>
}

impl<I, O> Linear<I, O> {
    func zeros() -> Linear<I, O> {
        Linear { w: Tensor::<f32, [I, O]>::zeros(), b: Tensor::<f32, [O]>::zeros() }
    }

    @grad(wrt: [self.w, self.b])
    func loss<B>(&self, x: &Tensor<f32, [B, I]>, y: &Tensor<f32, [B, O]>) -> f32 {
        val error = x @ &self.w + &self.b - y
        (&error * &error).mean() * self.focus(y)
    }

    // Read by the loss, held fixed by its derivative.
    @no_grad
    func focus<B>(&self, y: &Tensor<f32, [B, O]>) -> f32 {
        if y.abs().max() > 10.0 { 0.01 } else { 1.0 }
    }

    // The gradient's type lists the layer's parameters, then the method's.
    func step<B>(&mut self, g: &Linear::loss::Grad<I, O, B>) {
        self.w -= &g.w * 0.4
        self.b -= &g.b * 0.4
    }
}

func fit<I, O, B>(x: &Tensor<f32, [B, I]>, y: &Tensor<f32, [B, O]>) -> i32 {
    mut layer = Linear::zeros::<I, O>()
    mut steps = 0
    loop {
        val (l, g) = grad(layer.loss(x, y))
        if l < 0.0001 { break }
        layer.step(&g)
        steps += 1
    }
    println("{steps} steps: w[0, 0] = {layer.w[0, 0]:.2}, b[0] = {layer.b[0]:.2}")
    steps
}

trait Energy {
    func energy(&self, x: f32) -> f32
}

struct Spring { stiffness: f32 }
struct Pendulum { weight: f32 }

impl Energy for Spring {
    @grad
    func energy(&self, x: f32) -> f32 { 0.5 * self.stiffness * x * x }
}

impl Energy for Pendulum {
    @grad
    func energy(&self, x: f32) -> f32 { self.weight * (1.0 - x.cos()) }
}

struct Curve { }

impl Curve {
    // Lowest at the square root of `a`.
    @grad(wrt: [x], order: 2)
    func bowl(x: f32, a: f32) -> f32 { x * x * x / 3.0 - a * x }
}

func main() -> i32 {
    val pair: Tensor<f32, [3, 1]> = [[0.0], [1.0], [2.0]]
    val line: Tensor<f32, [3, 1]> = [[1.0], [3.0], [5.0]]
    val a = fit(&pair, &line)
    val corners: Tensor<f32, [4, 2]> = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    val planes: Tensor<f32, [4, 2]> = [[0.5, 0.0], [1.5, 1.0], [0.0, 1.0], [1.0, 2.0]]
    val b = fit(&corners, &planes)

    val (_, pull) = grad(Spring { stiffness: 4.0 }.energy(0.5))
    val (_, swing) = grad(Pendulum { weight: 2.0 }.energy(0.5))
    println("slopes {pull:.3} {swing:.3}")

    mut x = 1.0f32
    for _ in 0..5 {
        val (_, slope, bend) = grad(Curve::bowl(x, 2.0))
        x -= slope / bend
    }
    println("sqrt(2) = {x:.5}")
    return (a + b) % 256
}
