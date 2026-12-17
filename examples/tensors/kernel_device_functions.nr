// Device functions: ordinary code running in a GPU thread. A `@kernel` body calls functions,
// methods and closures, and keeps structs, tuples, arrays and enums in locals, as host code
// does. Each call is compiled into the calling thread's code, so it costs no call and no stack
// frame; a function that calls itself is refused, since a GPU thread's stack is too small for
// recursion. A kernel may hand its `KernelOut` output to another `@kernel` function, which
// runs in the same threads. A `.map` on a device tensor runs a function passed by name, or a
// closure capturing a struct, on the GPU too. A `@gpu` function may compute with rank-0
// tensors and regroup a tensor's shape with `.reshape`. Needs a GPU and a Linux `neuroc`.

struct Particle { x: f32, v: f32 }

impl Particle {
    func at(x: f32) -> Particle { Particle { x: x, v: 1.0 } }
    func step(&mut self, dt: f32) { self.x += self.v * dt }
}

enum Wall { Left, Right, Inside(f32) }

func wall(x: f32) -> Wall {
    if x < 0.0 { Wall::Left } else if x > 10.0 { Wall::Right } else { Wall::Inside(x) }
}

func clamp_to_box(x: f32) -> f32 {
    match wall(x) {
        Wall::Left => 0.0,
        Wall::Right => 10.0,
        Wall::Inside(at) => at
    }
}

// Each thread moves one particle three steps, then keeps it inside the box [0, 10].
@kernel(threads: [4])
func advance(start: Tensor<f32, [8]>, out: KernelOut<Tensor<f32, [8]>>) {
    val i = thread_id.x
    if i < 8 {
        mut p = Particle::at(start[i])
        val steps = [0.5f32, 1.0, 1.5]
        for dt in steps { p.step(dt) }
        unsafe { out[i] = clamp_to_box(p.x) }
    }
}

// A kernel that passes its output on: `advance` runs in this kernel's threads.
@kernel(threads: [4])
func simulate(start: Tensor<f32, [8]>, out: KernelOut<Tensor<f32, [8]>>) {
    advance(start, out)
}

// Rank-0 tensors and a reshape that regroups elements, both computed on the GPU.
@gpu
func centre(total: Tensor<f32, []>, count: Tensor<f32, []>) -> Tensor<f32, []> {
    total / count
}

@gpu
func as_pairs(xs: Tensor<f32, [8]>) -> Tensor<f32, [4, 2]> {
    xs.reshape([4, 2])
}

func halve(x: f32) -> f32 { x / 2.0 }

func main() -> i32 {
    val start: Tensor<f32, [8]> = [-4.0, -1.0, 0.0, 2.0, 4.0, 6.5, 8.0, 9.5]
    mut moved: Tensor<f32, [8]> = Tensor::zeros()
    simulate(start, &mut moved)
    println("moved: {moved[0]} {moved[1]} {moved[3]} {moved[5]} {moved[7]}")

    val on_gpu = moved.clone().to(Device::GPU(0))
    val halves = on_gpu.map(halve).to(Device::CPU)
    val shift = Particle { x: 1.0, v: 0.25 }
    val shifted = on_gpu.map(|x: f32| x * shift.v + shift.x).to(Device::CPU)
    println("halves: {halves[3]}, shifted: {shifted[3]}")

    val mid = centre(Tensor::scalar(moved.sum()), Tensor::scalar(8.0))
    val pairs = as_pairs(moved)
    println("centre: {mid.item()}, pair 2: {pairs[2, 0]} {pairs[2, 1]}")
    0
}
