// Host elementwise math: 40 rounds of the exact GELU (through `.erf()`), `.tanh()` and
// `.exp()` over a [1048576] f32 tensor, one element moved between rounds so no round can be
// hoisted. Each function is within one ulp in every implementation, but not the same bits,
// so the checksum adds a sample of each round and prints three decimals.

func main() -> i32 {
    mut x = Tensor::<f32, [1048576]>::zeros()
    for i in 0..1048576 {
        x[i] = (i % 8192) as f32 * 0.001f32 - 4.0f32
    }
    mut checksum: f64 = 0.0
    for r in 0..40 {
        x[r] = x[r] + 0.25f32
        val gelu = &x * ((&x * 0.70710677f32).erf() + 1.0f32) * 0.5f32
        val squashed = x.tanh()
        val grown = (&x * 0.5f32).exp()
        val at = (r * 7919) % 1048576
        checksum += gelu[at] as f64 + squashed[at + 1] as f64 + grown[at + 2] as f64
    }
    println("checksum = {checksum:.3}")
    return 0
}
