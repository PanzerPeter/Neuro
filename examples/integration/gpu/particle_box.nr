// Particles bouncing in a box, stepped on the GPU and checked against the same code on the
// host. Integration example: a `@kernel` body calling device functions and methods, a struct
// and an enum in its locals, struct and tuple patterns in its `match`es, `val ... else` in a
// device function, a kernel passing its `KernelOut` to another kernel, a device `.map` through
// a named function, a rank-0 `@gpu` body, `impl Add` used as an operator on a struct, `.step(n)`
// over a range, and an enum whose `Drop` reports each finished run. Without a usable NVIDIA GPU
// the program stops before `main` with a `panic:` line.

struct Body { x: f32, v: f32 }

impl Body {
    func at(x: f32, v: f32) -> Body { Body { x: x, v: v } }
    func step(&mut self, dt: f32) {
        self.x += self.v * dt
        val (x, v) = bounce(self.x, self.v)
        self.x = x
        self.v = v
    }
}

// A wall reflects the particle and turns its velocity round; inside the box nothing changes.
func bounce(x: f32, v: f32) -> (f32, f32) {
    match (x < 0.0, x > 10.0) {
        (true, _) => (-x, -v),
        (_, true) => (20.0 - x, -v),
        _ => (x, v)
    }
}

enum Zone { Low(f32), High(f32) }

func zone(b: Body) -> Zone {
    match b {
        Body { x: at, v } if v == 0.0 => Zone::Low(at),
        Body { x: at, .. } => if at < 5.0 { Zone::Low(at) } else { Zone::High(at) }
    }
}

func positive(x: f32) -> Option<f32> { if x > 0.0 { Some(x) } else { None } }

// The distance from the low wall, or zero for a particle resting on it.
func clearance(x: f32) -> f32 {
    val Some(d) = positive(x) else { return 0.0 }
    d
}

func run(x: f32, v: f32, steps: i32) -> f32 {
    mut b = Body::at(x, v)
    for _ in 0..steps { b.step(0.5) }
    match zone(b) {
        Zone::Low(at) => clearance(at),
        Zone::High(at) => at + 100.0
    }
}

@kernel(threads: [4])
func step_all(x: Tensor<f32, [12]>, v: Tensor<f32, [12]>, out: KernelOut<Tensor<f32, [12]>>) {
    val i = thread_id.x
    if i < 12 {
        unsafe { out[i] = run(x[i], v[i], 9) }
    }
}

@kernel(threads: [4])
func simulate(x: Tensor<f32, [12]>, v: Tensor<f32, [12]>, out: KernelOut<Tensor<f32, [12]>>) {
    step_all(x, v, out)
}

@gpu
func mean(total: Tensor<f32, []>, count: Tensor<f32, []>) -> Tensor<f32, []> {
    total / count
}

@derive(Copy, Clone)
struct Tally { low: i32, high: i32 }

impl Add for Tally {
    type Output = Tally
    func add(self, other: Tally) -> Tally {
        Tally { low: self.low + other.low, high: self.high + other.high }
    }
}

enum Run { Checked(i32) }

impl Drop for Run {
    func drop(&mut self) {
        match self {
            Run::Checked(n) => println("run checked {n} particles")
        }
    }
}

func untag(x: f32) -> f32 { if x >= 100.0 { x - 100.0 } else { x } }

func main() -> i32 {
    mut x: Tensor<f32, [12]> = Tensor::zeros()
    mut v: Tensor<f32, [12]> = Tensor::zeros()
    for i in (0..12).step(1) {
        x[i] = (i as f32) * 0.8
        v[i] = (i as f32) - 5.5
    }
    v[3] = 0.0
    mut out: Tensor<f32, [12]> = Tensor::zeros()
    simulate(x, v, &mut out)

    val report = Run::Checked(12)
    mut tally = Tally { low: 0, high: 0 }
    for i in 0..12 {
        if out[i] != run(x[i], v[i], 9) { return 1 }
        tally = tally + if out[i] >= 100.0 { Tally { low: 0, high: 1 } } else { Tally { low: 1, high: 0 } }
    }
    println("low {tally.low}, high {tally.high}")

    val positions = out.to(Device::GPU(0)).map(untag).to(Device::CPU)
    for i in (0..12).step(4) { print("{positions[i]} ") }
    println("")
    val centre = mean(Tensor::scalar(positions.sum()), Tensor::scalar(12.0))
    println("mean position {centre.item()}")
    tally.high
}
