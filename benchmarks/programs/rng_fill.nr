// Random fills: 4 rounds of a [16777216] f32 standard normal fill and a uniform [0, 1) fill of
// the same size, drawn from one seeded generator. Each implementation draws different numbers,
// so the checksum is the sample moments rounded to the nearest hundredth: the normal's
// variance and the uniform's mean, times 100, which any correct generator meets at this size.

func main() -> i32 {
    mut rng = Rng::seed(42)
    mut variance: f64 = 0.0
    mut mean: f64 = 0.0
    for r in 0..4 {
        val z = Tensor::<f32, [16777216]>::random_normal(&mut rng, mean: 0.0f32, std: 1.0f32)
        val u = Tensor::<f32, [16777216]>::random_uniform(&mut rng, low: 0.0f32, high: 1.0f32)
        variance += (&z * &z).sum() as f64 / 16777216.0
        mean += u.sum() as f64 / 16777216.0
    }
    println("variance x100 = {variance * 25.0:.0}, mean x100 = {mean * 25.0:.0}")
    return 0
}
