// A recurrent cell trained to hold the first input of a sequence. Integration example: a
// `@grad` method with `wrt:` fields, a cell method returning a tuple of tensors, a branch
// and an early exit inside the time loop, a closure over the cell's gain, a stride taken
// from a parameter, a `Vec` of sequences, and `.backward()` in a `pool` on every step. The
// derivative keeps one record per time step and reads them back last one first.

struct Sequence {
    inputs: Tensor<f32, [6, 2]>,
    target: f32
}

export struct Cell {
    export keep: Tensor<f32, [2, 2]>,
    export take: Tensor<f32, [2, 2]>,
    gain: f32
}

// The next state, and the same state scaled for reading out.
func advance(
    h: &Tensor<f32, [2]>,
    x: &Tensor<f32, [2]>,
    keep: &Tensor<f32, [2, 2]>,
    take: &Tensor<f32, [2, 2]>
) -> (Tensor<f32, [2]>, f32) {
    val mixed = einsum("ij,j->i", keep, h) + einsum("ij,j->i", take, x)
    val next = mixed.tanh()
    val out = next.sum()
    (next, out)
}

impl Cell {
    @grad(wrt: [self.keep, self.take])
    func loss(&mut self, data: &Vec<Sequence>, stride: i32, length: i32) -> Tensor<f32, []> {
        val gain = self.gain
        val read = |out: f32| -> f32 { out * gain }
        mut total = 0.0f32
        for sequence in data {
            mut h: Tensor<f32, [2]> = Tensor::zeros()
            mut last = 0.0f32
            for t in (0..6).step(stride) {
                if t >= length { break }
                val x = sequence.inputs[t as u64, ..]
                val (next, out) = advance(&h, &x, &self.keep, &self.take)
                h = next
                last = read(out)
            }
            val error = last - sequence.target
            total = total + error * error
        }
        Tensor::scalar(total)
    }
}

func sequence(first: f32) -> Sequence {
    mut inputs: Tensor<f32, [6, 2]> = Tensor::zeros()
    inputs[0, 0] = first
    // Noise on the second channel, which the cell has to learn to ignore.
    for t in 0..6 { inputs[t as u64, 1] = if t % 4 == 0 { 0.5 } else { -0.5 } }
    Sequence { inputs: inputs, target: first }
}

func main() -> i32 {
    mut data: Vec<Sequence> = Vec::new()
    for first in [0.8f32, -0.6, 0.3, -0.2] { data.push(sequence(first)) }

    mut cell = Cell {
        keep: [[0.5, 0.1], [-0.1, 0.5]],
        take: [[0.4, 0.2], [0.1, 0.3]],
        gain: 1.5
    }
    mut steps = 0
    mut last = 0.0f32
    loop {
        pool {
            val l = cell.loss(&data, 2, 6)
            l.backward()
            cell.keep -= cell.keep.grad() * 0.05
            cell.take -= cell.take.grad() * 0.05
            last = l.item()
        }
        steps += 1
        if last < 0.01 || steps == 250 { break }
    }
    println("{steps} steps to a loss under 0.01: {last < 0.01}")
    println("noise weight under 0.1: {(cell.take[0, 1] + cell.take[1, 1]).abs() < 0.1}")
    return steps
}
