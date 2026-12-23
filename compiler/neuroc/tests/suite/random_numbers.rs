// `Rng`: the seeded counter-based generator, its draws, `.split()`, `.state()` and
// `Rng::from_state`, `.permutation(n)`, and the tensor fills `Tensor::random_normal` and
// `Tensor::random_uniform`.
//
// Expected values come from an independent Philox 4x32-10 written in Python against the
// Random123 known-answer vectors. A uniform draw is compared as its 53-bit grid integer,
// `u * 2^53`, which is exact, so no float formatting stands between the two.
use crate::compile_harness::{CompileTest, exit_code, rejected, stdout_of};

/// `u * 2^53` for a uniform `f64` draw, as the integer it is.
const GRID: &str = r#"
func grid(u: f64) -> u64 {
    (u * 9007199254740992.0) as u64
}
"#;

fn lines(name: &str, body: &str) -> Vec<String> {
    stdout_of(name, &format!("{GRID}{body}"))
        .lines()
        .map(str::to_string)
        .collect()
}

/// The first draw of seed 0 is the Random123 known answer for a zero key and counter
/// (`0x6627e8d5`, `0xe169c58d`), and every draw moves the position one on.
#[test]
fn a_draw_reads_the_philox_block_at_the_position() {
    let out = lines(
        "rng_kat.nr",
        r#"
func main() -> i32 {
    mut rng = Rng::seed(0)
    println("{grid(rng.uniform())}")
    val (key, stream, position) = rng.state()
    println("{key} {stream} {position}")
    mut wide = Rng::from_state((9223372036854775813, 1099511627779, 8589934593))
    println("{grid(wide.uniform())}")
    return 0
}
"#,
    );
    assert_eq!(out, ["7931020870206717", "0 0 1", "8539561067154832"]);
}

/// A split takes the stream the parent's next draw names and starts at position zero; the
/// parent moves past that draw. `from_state` resumes exactly where `state()` stood, and a
/// clone draws what the original draws.
#[test]
fn split_state_and_clone_hand_out_the_streams_the_spec_names() {
    let out = lines(
        "rng_split.nr",
        r#"
func main() -> i32 {
    mut rng = Rng::seed(42)
    mut child = rng.split()
    val (key, stream, position) = child.state()
    println("{key} {stream} {position}")
    println("{grid(child.uniform())}")
    println("{rng.state().2}")
    mut resumed = Rng::from_state((42, 7, 1000))
    println("{grid(resumed.uniform())}")
    mut twin = resumed.clone()
    println("{grid(twin.uniform()) == grid(resumed.uniform())}")
    return 0
}
"#,
    );
    assert_eq!(
        out,
        [
            "42 8643895580192075859 0",
            "7821355867718792",
            "1",
            "5285666383075020",
            "true"
        ]
    );
}

/// Element `i` of a fill is the draw at position `start + i`: an `f64` uniform fill over
/// `[0, 1)` holds exactly what `.uniform()` draws, and the position moves past every
/// element, dynamic extents included.
#[test]
fn a_fill_gives_element_i_the_draw_at_start_plus_i() {
    let out = lines(
        "rng_fill_positions.nr",
        r#"
func main() -> i32 {
    mut rng = Rng::seed(17)
    mut scalar = rng.clone()
    val t = Tensor::<f64, [2, 3]>::random_uniform(&mut rng, low: 0.0, high: 1.0)
    mut same = true
    for i in 0..2 {
        for j in 0..3 {
            same = same && grid(t[i, j]) == grid(scalar.uniform())
        }
    }
    println("{same} {rng.state().2}")
    val n: u64 = 5
    val d = Tensor::<f32, [?]>::random_normal(&mut rng, mean: 0.0f32, std: 1.0f32, dims: [n])
    println("{rng.state().2}")
    return 0
}
"#,
    );
    assert_eq!(out, ["true 6", "11"]);
}

/// A normal fill is the Box-Muller cosine branch of each block, scaled and shifted; a uniform
/// fill of `[low, high)` is `low + (high - low) * u`. Half-precision fills draw in `f32` and
/// round once.
#[test]
fn normal_and_uniform_fills_compute_their_distribution() {
    let out = lines(
        "rng_fill_values.nr",
        r#"
func near(a: f64, b: f64) -> bool {
    val d = a - b
    d < 0.000001 && d > -0.000001
}

func main() -> i32 {
    mut rng = Rng::seed(9)
    val n = Tensor::<f32, [4]>::random_normal(&mut rng, mean: 0.0f32, std: 1.0f32)
    println("{near(n[0] as f64, -0.573056949173702)} {near(n[1] as f64, -1.299384517542119)} {near(n[2] as f64, -1.7037492083499521)} {near(n[3] as f64, 0.046064362708189525)}")
    val w = Tensor::<f64, [2]>::random_normal(&mut rng, mean: 1.0, std: 2.0)
    println("{near(w[0], 1.0 + 2.0 * -0.4918623874620415)} {near(w[1], 1.0 + 2.0 * -0.5342789452871181)}")
    val h = Tensor::<bf16, [64]>::random_uniform(&mut rng, low: -2.0, high: 2.0)
    mut inside = true
    for i in 0..64 {
        val x = h[i] as f32
        inside = inside && x >= -2.0f32 && x <= 2.0f32
    }
    println("{inside}")
    return 0
}
"#,
    );
    assert_eq!(out, ["true true true true", "true true", "true"]);
}

/// Over a million draws the sample moments sit where the distributions put them.
#[test]
fn large_fills_have_the_moments_of_their_distribution() {
    let out = lines(
        "rng_moments.nr",
        r#"
func main() -> i32 {
    mut rng = Rng::seed(2026)
    val z = Tensor::<f32, [1048576]>::random_normal(&mut rng, mean: 3.0f32, std: 2.0f32)
    val u = Tensor::<f64, [1048576]>::random_uniform(&mut rng, low: 10.0, high: 20.0)
    val mean = z.sum() as f64 / 1048576.0
    val centred = &z - mean as f32
    val variance = (&centred * &centred).sum() as f64 / 1048576.0
    val umean = u.sum() / 1048576.0
    println("{mean > 2.99 && mean < 3.01} {variance > 3.98 && variance < 4.02} {umean > 14.99 && umean < 15.01}")
    return 0
}
"#,
    );
    assert_eq!(out, ["true true true"]);
}

/// `.permutation(n)` is Fisher-Yates from the top over `0..n`, one draw per swap, returned as
/// `i32` indices.
#[test]
fn a_permutation_shuffles_zero_to_n() {
    let out = lines(
        "rng_permutation.nr",
        r#"
func main() -> i32 {
    mut rng = Rng::seed(5)
    val order = rng.permutation(10)
    for i in 0..10 {
        print("{order[i]} ")
    }
    println("{rng.state().2}")
    val big = rng.permutation(100000)
    mut seen = Tensor::<i32, [100000]>::zeros()
    for i in 0..100000 {
        seen[big[i]] += 1
    }
    println("{seen.min()} {seen.max()}")
    val none: Tensor<i32, [?N]> = rng.permutation(0)
    println("{N}")
    return 0
}
"#,
    );
    assert_eq!(out, ["6 0 3 1 4 7 8 2 5 9 9", "1 1", "0"]);
}

#[test]
fn a_permutation_longer_than_i32_can_index_panics() {
    let test = CompileTest::new();
    let path = test.write_source(
        "rng_permutation_long.nr",
        r#"
func main() -> i32 {
    mut rng = Rng::seed(5)
    val order = rng.permutation(3000000000)
    return 0
}
"#,
    );
    let binary = test.compile(&path).expect("compiles");
    let output = std::process::Command::new(&binary).output().expect("runs");
    assert_ne!(exit_code(output.status), Some(0));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("at most 2^31 - 1"),
        "{output:?}"
    );
}

/// One draw, written five ways: a tail expression, a `val` bound then returned, an `if` arm,
/// a closure, and a call argument through a generator borrowed `&mut`. Each starts from the
/// same seed, so all five agree with the known answer.
#[test]
fn equivalent_forms_draw_the_same_value() {
    let out = lines(
        "rng_forms.nr",
        r#"
func tail(seed: u64) -> f64 {
    mut rng = Rng::seed(seed)
    rng.uniform()
}

func bound(seed: u64) -> f64 {
    mut rng = Rng::seed(seed)
    val u = rng.uniform()
    return u
}

func arm(seed: u64, pick: bool) -> f64 {
    mut rng = Rng::seed(seed)
    if pick { rng.uniform() } else { 0.0 }
}

func through(rng: &mut Rng) -> f64 {
    val t = Tensor::<f64, [1]>::random_uniform(rng, low: 0.0, high: 1.0)
    t[0]
}

func main() -> i32 {
    val draw = |seed: u64| -> f64 {
        mut rng = Rng::seed(seed)
        rng.uniform()
    }
    mut rng = Rng::seed(0)
    println("{grid(tail(0))} {grid(bound(0))} {grid(arm(0, true))} {grid(draw(0))} {grid(through(&mut rng))}")
    return 0
}
"#,
    );
    assert_eq!(
        out,
        ["7931020870206717 7931020870206717 7931020870206717 7931020870206717 7931020870206717"]
    );
}

/// A fill advances its generator, so it takes `&mut Rng`; the hidden generator the old
/// two-argument form drew from is gone, and an integer tensor has no fill.
#[test]
fn a_fill_without_a_mutable_generator_is_refused() {
    let missing = rejected(
        "rng_missing.nr",
        r#"
func main() -> i32 {
    val w = Tensor::<f32, [2]>::random_normal(mean: 0.0f32, std: 1.0f32)
    return 0
}
"#,
    );
    assert!(missing.contains("argument"), "{missing}");
    let shared = rejected(
        "rng_shared.nr",
        r#"
func main() -> i32 {
    val rng = Rng::seed(1)
    val w = Tensor::<f32, [2]>::random_uniform(&rng, low: 0.0f32, high: 1.0f32)
    return 0
}
"#,
    );
    assert!(shared.contains("&mut Rng"), "{shared}");
    let integer = rejected(
        "rng_integer.nr",
        r#"
func main() -> i32 {
    mut rng = Rng::seed(1)
    val w = Tensor::<i32, [2]>::random_uniform(&mut rng, low: 0, high: 9)
    return 0
}
"#,
    );
    assert!(integer.contains("random fill"), "{integer}");
}
