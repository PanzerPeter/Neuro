// The 5D combination sweep: each row is a small program that meets the sub-phase's features
// (elementwise math, gathers, joins and splits, casts and positions, masks, tensor `for` heads,
// borrowed shape casts, dynamic reads) with each other and with older ones, in the positions a
// feature's own suite does not reach: a trait impl, a bound, an imported module, a definition
// after its use, a `break` value, a held borrow, a `pool`. Every row's exit code was worked by
// hand before it first ran, and its comment names the equivalent forms it computes. Each row
// is compiled at `-O 0` and `-O 2`, both binaries must agree, and on Linux the `-O 0` one runs
// again under AddressSanitizer. The device rows also accept the diagnostic of a machine with no
// usable GPU, and run on Linux only.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::TempDir;

use crate::compile_harness::{libasan_path, neuroc_path};

const NO_GPU: &str = " needs an NVIDIA GPU, and none is usable: ";

/// One program: its files, the first being the root, and its hand-computed exit code.
struct Row {
    name: &'static str,
    files: &'static [(&'static str, &'static str)],
    exit: i32,
    device: bool,
}

fn build(dir: &Path, row: &Row, optimization: &str) -> PathBuf {
    for (path, source) in row.files {
        fs::write(dir.join(path), source).expect("write source");
    }
    let exe = dir.join(format!("{}_o{optimization}", row.name));
    let output = Command::new(neuroc_path())
        .arg("compile")
        .arg(dir.join(row.files[0].0))
        .args(["-O", optimization, "-o"])
        .arg(&exe)
        .output()
        .expect("run neuroc");
    assert!(
        output.status.success(),
        "{} at -O{optimization}: {}",
        row.name,
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

/// Runs in the row's own directory, where a row that writes a file puts it.
fn execute(dir: &Path, exe: &Path, preload: Option<&Path>) -> Output {
    let mut command = Command::new(exe);
    command.current_dir(dir);
    if let Some(asan) = preload {
        command
            .env("LD_PRELOAD", asan)
            .env("ASAN_OPTIONS", "detect_leaks=1");
    }
    command.output().expect("run the program")
}

fn without_gpu(output: &Output) -> bool {
    String::from_utf8_lossy(&output.stderr).contains(NO_GPU)
}

fn check(row: &Row) {
    // Device programs compile and launch on Linux only.
    if row.device && !cfg!(target_os = "linux") {
        return;
    }
    let dir = TempDir::new().expect("temp dir");
    let o0 = execute(dir.path(), &build(dir.path(), row, "0"), None);
    let o2 = execute(dir.path(), &build(dir.path(), row, "2"), None);
    if row.device && without_gpu(&o0) && without_gpu(&o2) {
        return;
    }
    let stderr = String::from_utf8_lossy(&o0.stderr);
    assert_eq!(o0.status.code(), Some(row.exit), "{}: {stderr}", row.name);
    assert_eq!(
        o2.status.code(),
        o0.status.code(),
        "{}: -O2 disagrees",
        row.name
    );
    assert_eq!(o2.stdout, o0.stdout, "{}: -O2 prints otherwise", row.name);
    // A device run's driver keeps allocations of its own past exit, which the leak check
    // would report as the program's.
    let Some(asan) = libasan_path().filter(|_| !row.device) else {
        return;
    };
    let checked = execute(
        dir.path(),
        &dir.path().join(format!("{}_o0", row.name)),
        Some(&asan),
    );
    let stderr = String::from_utf8_lossy(&checked.stderr);
    if !stderr.contains("LeakSanitizer has encountered a fatal error") {
        assert!(!stderr.contains("ERROR: "), "{}: {stderr}", row.name);
    }
}

#[test]
fn clamp_through_trait_bound_closure_and_break() {
    check(&Row {
        name: "clamp_through_trait_bound_closure_and_break",
        files: &[(
            "p01.nr",
            r##"// F1 clamp/cos x C13 trait impl + bound, C12 held borrow field, C7 closure, C6 break value
// oracle: clamp([-3,0.5,1.5,4], -1, 2) = [-1,0.5,1.5,2] sum 3.0; cos([0,0]).sum() = 2.0
// five clamp forms = 15, + cos 2 = 17 per round; 10 rounds -> 170
trait Squash { func squash(&self) -> f32 }

struct Layer { w: Tensor<f32, [4]>, z: Tensor<f32, [2]> }

impl Squash for Layer {
    func squash(&self) -> f32 { self.w.clamp(-1.0f32, 2.0f32).sum() }
}

func through<T: Squash>(t: &T) -> f32 { t.squash() }

func main() -> i32 {
    mut total = 0.0f32
    for i in 0..10 {
        val layer = Layer { w: [-3.0, 0.5, 1.5, 4.0], z: [0.0, 0.0] }
        val a = layer.squash()
        val b = through(&layer)
        val f = |l: &Layer| l.w.clamp(-1.0f32, 2.0f32).sum()
        val c = f(&layer)
        val r = &layer
        val d = r.w.clamp(-1.0f32, 2.0f32).sum()
        val e = loop { break r.w.clamp(-1.0f32, 2.0f32).sum() }
        total += a + b + c + d + e + r.z.cos().sum()
    }
    println("{total}")
    total as i32
}
"##,
        )],
        exit: 170,
        device: false,
    });
}

#[test]
fn gather_imported_generic_and_late_definition() {
    check(&Row {
        name: "gather_imported_generic_and_late_definition",
        files: &[
            (
                "p02.nr",
                r##"// F2 gather x C11 imported generic, C10 defined after use, C5 match arm, with concat and argmax
// oracle per round: 25 (gather sum) + 0 + 3 (argmax sums) + 46 (concat sum) + 33 (later) = 107
import lookup::{embed}

func main() -> i32 {
    mut total: i64 = 0
    for i in 0..10 {
        val t: Tensor<f32, [3, 2]> = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        val ids: Tensor<i32, [3]> = [2, 0, 2]
        val e = embed(&t, &ids)
        val a0 = (&e).argmax(axis: 0).sum()
        val a1 = (&e).argmax(axis: 1).sum()
        val joined = Tensor::concat([&e, &t], axis: 0)
        total += (e.sum() + joined.sum()) as i64 + (a0 + a1) as i64 + later(&t, true) as i64
    }
    (total / 10) as i32
}

func later(t: &Tensor<f32, [3, 2]>, wide: bool) -> f32 {
    val cols: Tensor<i32, [3]> = [1, 1, 0]
    match wide {
        true => t.gather(&cols, axis: 1).sum(),
        false => 0.0,
    }
}
"##,
            ),
            (
                "lookup.nr",
                r##"export func embed<V, D, N>(t: &Tensor<f32, [V, D]>, ids: &Tensor<i32, [N]>) -> Tensor<f32, [N, D]> {
    t.gather(ids)
}
"##,
            ),
        ],
        exit: 107,
        device: false,
    });
}

#[test]
fn masked_sum_four_ways_in_a_generic_struct() {
    check(&Row {
        name: "masked_sum_four_ways_in_a_generic_struct",
        files: &[(
            "p03.nr",
            r##"// F5 masks/select x F4 cast/keep x C9 generic struct method, C13, for-head over tensor
// oracle: x = [-2, 1, 3, -0.5, 4]; positive sum 8 written four ways = 32; count 3; argmax-keep hits 1
// per round 36
struct Holder<N> { x: Tensor<f32, [N]> }

impl<N> Holder<N> {
    func pos(&self) -> f32 { (&self.x > 0.0).select(&self.x, 0.0).sum() }
}

func main() -> i32 {
    mut total: u64 = 0
    for i in 0..10 {
        val x: Tensor<f32, [5]> = [-2.0, 1.0, 3.0, -0.5, 4.0]
        val m = &x > 0.0
        val a = (&m).select(&x, 0.0).sum()
        val b = ((&m).cast::<i32>().cast::<f32>() * &x).sum()
        mut c = 0.0f32
        for v in &x { if v > 0.0 { c += v } }
        val h = Holder { x: x }
        val d = h.pos()
        val top = (&h.x - (&h.x).max(axis: 0, keep: true)) == 0.0
        total += (a + b + c + d) as u64 + m.count() + top.count()
    }
    (total / 10) as i32
}
"##,
        )],
        exit: 36,
        device: false,
    });
}

#[test]
fn split_stack_concat_through_returns_and_fields() {
    check(&Row {
        name: "split_stack_concat_through_returns_and_fields",
        files: &[(
            "p04.nr",
            r##"// F3 split_at/stack/concat x C3 return, C8 tuple element of temporary, struct field store
// oracle per round: 6 + 30 + 72 + 56 + 6 + 30 = 200
struct Pair { a: Tensor<i32, [2, 1]>, b: Tensor<i32, [2, 3]> }

func halves(x: &Tensor<i32, [2, 4]>) -> (Tensor<i32, [2, 1]>, Tensor<i32, [2, 3]>) {
    return x.split_at(axis: 1, at: 1)
}

func main() -> i32 {
    mut total: i32 = 0
    for i in 0..10 {
        val x: Tensor<i32, [2, 4]> = [[1, 2, 3, 4], [5, 6, 7, 8]]
        val (lo, hi) = (&x).split_at(axis: 1, at: 1)
        total += lo.sum() + hi.sum()
        total += Tensor::stack([&x, &x], axis: 0).sum()
        mut p = Pair { a: lo, b: hi }
        p.a += 10
        total += Tensor::concat([&p.a, &p.b], axis: 1).sum()
        total += halves(&x).0.sum() + halves(&x).1.sum()
    }
    total / 10
}
"##,
        )],
        exit: 200,
        device: false,
    });
}

#[test]
fn tensor_heads_with_same_name_shadows() {
    check(&Row {
        name: "tensor_heads_with_same_name_shadows",
        files: &[(
            "p05.nr",
            r##"// F6 tensor for heads x F1 clamp x C6 break value, same-name shadows (val row = row, val m = &m)
// oracle: clamp(0,10) row sums 1, 7, 6 = 14, written five ways -> 70 per round
func main() -> i32 {
    mut total = 0.0f32
    for k in 0..10 {
        val m: Tensor<f32, [3, 2]> = [[1.0, -2.0], [3.0, 4.0], [-5.0, 6.0]]
        mut a = 0.0f32
        for row in &m {
            val row = row.clamp(0.0f32, 10.0f32)
            a += row.sum()
        }
        val b = (&m).clamp(0.0f32, 10.0f32).sum()
        mut i: u64 = 0
        mut acc = 0.0f32
        val c = loop {
            if i == 3 { break acc }
            acc += m[i, ..].clamp(0.0f32, 10.0f32).sum()
            i += 1
        }
        mut d = 0.0f32
        {
            val m = &m
            for row in m { d += row.clamp(0.0f32, 10.0f32).sum() }
        }
        mut e = 0.0f32
        for row in m { e += row.clamp(0.0f32, 10.0f32).sum() }
        total += a + b + c + d + e
    }
    (total / 10.0f32) as i32
}
"##,
        )],
        exit: 70,
        device: false,
    });
}

#[test]
fn positions_casts_and_kept_axes_over_generics() {
    check(&Row {
        name: "positions_casts_and_kept_axes_over_generics",
        files: &[(
            "p06.nr",
            r##"// F4 argmax/cast/keep x C9 generic over element type and extents
// oracle per round: 3 + 3 + (-15) + 150 + 300 = 441; exit 441 - 400 = 41
func best<T: Numeric, N, C>(t: &Tensor<T, [N, C]>) -> Tensor<i32, [N]> { t.argmax(axis: 1) }

func centered<N, C>(x: &Tensor<f32, [N, C]>) -> Tensor<f32, [N, C]> {
    x - x.max(axis: -1, keep: true)
}

func widened<T: Numeric, N>(t: &Tensor<T, [N]>) -> f32 { t.cast::<f32>().sum() }

func main() -> i32 {
    mut total = 0.0f32
    for k in 0..10 {
        val xf: Tensor<f32, [2, 3]> = [[1.0, 5.0, 3.0], [7.0, 2.0, 9.0]]
        val xi: Tensor<i32, [2, 3]> = [[1, 5, 3], [7, 2, 9]]
        val small: Tensor<i8, [3]> = [100, 100, -50]
        val bytes: Tensor<u8, [2]> = [200, 100]
        total += best(&xf).sum() as f32 + best(&xi).sum() as f32
        total += centered(&xf).sum() + widened(&small) + widened(&bytes)
    }
    (total / 10.0f32) as i32 - 400
}
"##,
        )],
        exit: 41,
        device: false,
    });
}

#[test]
fn mask_compound_assignment_through_borrowed_fields() {
    check(&Row {
        name: "mask_compound_assignment_through_borrowed_fields",
        files: &[(
            "p07.nr",
            r##"// F5 mask compound assignment x C12 through &mut struct field, Vec element at a run-time index
// oracle per round: count 2 + masked sum 7 + count 3 = 12
struct Filter { mask: Tensor<bool, [4]>, data: Tensor<f32, [4]> }

func tighten(f: &mut Filter, lo: f32) { f.mask &= &f.data > lo }

func main() -> i32 {
    mut total: u64 = 0
    for k in 0..10 {
        val data: Tensor<f32, [4]> = [1.0, 2.0, 3.0, 4.0]
        mut f = Filter { mask: &data > 0.0, data: data }
        tighten(&mut f, 1.5)
        tighten(&mut f, 2.5)
        total += f.mask.count()
        total += (&f.mask).select(&f.data, 0.0).sum() as u64
        mut v: Vec<Filter> = Vec::new()
        v.push(f)
        val extra: Tensor<f32, [4]> = [9.0, 0.0, 0.0, 0.0]
        val j = k as u64 % 1
        v[j].mask |= extra > 5.0
        total += v[j].mask.count()
    }
    (total / 10) as i32
}
"##,
        )],
        exit: 12,
        device: false,
    });
}

#[test]
fn borrowed_shape_casts_feed_gather_in_closures() {
    check(&Row {
        name: "borrowed_shape_casts_feed_gather_in_closures",
        files: &[(
            "p08.nr",
            r##"// F7 borrowed shape casts x F2 gather x C7 closure capturing by reference, |> pipeline
// oracle per round: 14 + 21 + 14 + 7 + 21 = 77
func total(t: Tensor<f32, [3, 2]>) -> f32 { t.sum() }

func main() -> i32 {
    mut acc = 0.0f32
    for k in 0..10 {
        val w: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        val ids: Tensor<i32, [2]> = [2, 0]
        val proj = |at: &Tensor<i32, [2]>| (&w).t().gather(at).sum()
        acc += proj(&ids)
        acc += (&w).t() |> total
        acc += (&w).reshape([3, 2]).gather(&ids).sum()
        val flat_ids: Tensor<i32, [2]> = [5, 0]
        acc += (&w).flatten().gather(&flat_ids).sum()
        acc += w.sum()
    }
    (acc / 10.0f32) as i32
}
"##,
        )],
        exit: 77,
        device: false,
    });
}

#[test]
fn dynamic_read_meets_every_new_operation() {
    check(&Row {
        name: "dynamic_read_meets_every_new_operation",
        files: &[(
            "p09.nr",
            r##"// F8 file.tensor ?B x F2 gather, F4 argmax, F3 concat/split_at, F1 clamp, F5 mask on a dynamic axis
// oracle per round: 78 + 9 + 39 + 156 + 6 + 72 + 50 + 6 = 416; exit 416 - 400 = 16
func round(path: &string) -> f32 {
    val file = std::safetensors::open(path) ?? panic("cannot open")
    val w: Tensor<f32, [?B, 3]> = file.tensor("w") ?? panic("no w")
    val ids: Tensor<i32, [2]> = [3, 0]
    val (lo, hi) = (&w).split_at(axis: 0, at: 1)
    w.sum() + (&w).argmax(axis: 0).sum() as f32 + (&w).gather(&ids).sum()
        + Tensor::concat([&w, &w], axis: 0).sum() + lo.sum() + hi.sum()
        + (&w).clamp(0.0f32, 5.0f32).sum() + (&w > 6.0).count() as f32
}

func main() -> i32 {
    val w: Tensor<f32, [4, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]
    mut out = std::safetensors::Writer::new()
    out.add("w", &w)
    out.save("p09.safetensors") ?? panic("cannot save")
    mut total = 0.0f32
    for k in 0..10 { total += round("p09.safetensors") }
    (total / 10.0f32) as i32 - 400
}
"##,
        )],
        exit: 16,
        device: false,
    });
}

#[test]
fn math_beside_program_functions_named_like_libm() {
    check(&Row {
        name: "math_beside_program_functions_named_like_libm",
        files: &[(
            "p10.nr",
            r##"// lead: program names that the C library owns (erff, sinf, cosf, erf, sin, cos) x F1 math
// oracle: every builtin math call gives erf(0)=0, sin(0)=0, cos(0)=1 -> 1 + 1 (f64 cos) + 1 (tensor cos); explicit calls 42 * 2
// expected 3 + 84 = 87
func erff(x: f32) -> f32 { 42.0 }
func sinf(x: f32) -> f32 { 42.0 }
func cosf(x: f32) -> f32 { 42.0 }
func erf(x: f64) -> f64 { 42.0 }
func sin(x: f64) -> f64 { 42.0 }
func cos(x: f64) -> f64 { 42.0 }

func main() -> i32 {
    val t: Tensor<f32, [2]> = [0.0, 0.0]
    val a = t[0]
    val d = a as f64
    val s = a.erf() + a.sin() + a.cos() + (d.erf() + d.sin() + d.cos()) as f32 + (&t).erf().sum() + (&t).sin().sum() + t.cos().sum() / 2.0f32
    val own = erff(a) + erf(d) as f32
    (s + own) as i32
}
"##,
        )],
        exit: 87,
        device: false,
    });
}

#[test]
fn device_operations_match_the_host() {
    check(&Row {
        name: "device_operations_match_the_host",
        files: &[(
            "p11.nr",
            r##"// F1/F2/F3/F4/F5 on device tensors, host oracle: gather+clamp 6, mask count 4, argmax 3, concat 14, erf 0
// expected 27, and the same computed on the host
func work(g: &Tensor<f32, [3, 2]>, ids: &Tensor<i32, [2]>) -> f32 {
    val r = g.gather(ids).clamp(0.0f32, 5.0f32).sum()
    val m = (g > 0.0).count() as f32
    val am = g.argmax(axis: 0).to(Device::CPU).sum() as f32
    val c = Tensor::concat([g, g], axis: 0).sum()
    val e = (g * 0.0f32).erf().sum()
    r + m + am + c + e
}

func main() -> i32 {
    mut total = 0.0f32
    for k in 0..5 {
        val h: Tensor<f32, [3, 2]> = [[1.0, -2.0], [3.0, 4.0], [-5.0, 6.0]]
        val ids: Tensor<i32, [2]> = [2, 0]
        val host = work(&h, &ids)
        val g = h.to(Device::GPU(0))
        val gi = ids.to(Device::GPU(0))
        val dev = work(&g, &gi)
        if host != dev { return 1 }
        total += dev
    }
    (total / 5.0f32) as i32
}
"##,
        )],
        exit: 27,
        device: true,
    });
}

#[test]
fn gpu_body_matches_the_host_body() {
    check(&Row {
        name: "gpu_body_matches_the_host_body",
        files: &[(
            "p12.nr",
            r##"// F1 clamp x F4 keep-max x F5 select in a @gpu body vs the same host body
// oracle: sum -4.5 on both, exit 9
@gpu
func on_device(x: &Tensor<f32, [2, 3]>) -> Tensor<f32, [2, 3]> {
    val c = x.clamp(-1.0f32, 1.0f32)
    val centered = &c - (&c).max(axis: -1, keep: true)
    (&centered < -0.5).select(&centered, 0.0)
}

func on_host(x: &Tensor<f32, [2, 3]>) -> Tensor<f32, [2, 3]> {
    val c = x.clamp(-1.0f32, 1.0f32)
    val centered = &c - (&c).max(axis: -1, keep: true)
    (&centered < -0.5).select(&centered, 0.0)
}

func main() -> i32 {
    mut total = 0.0f32
    for k in 0..5 {
        val x: Tensor<f32, [2, 3]> = [[-3.0, 0.25, 2.0], [0.5, -0.75, 4.0]]
        val d = on_device(&x).sum()
        val h = on_host(&x).sum()
        if d != h { return 1 }
        total += d
    }
    (total / 5.0f32 * -2.0f32) as i32
}
"##,
        )],
        exit: 9,
        device: true,
    });
}

#[test]
fn clamp_gradient_three_ways_and_on_its_bounds() {
    check(&Row {
        name: "clamp_gradient_three_ways_and_on_its_bounds",
        files: &[(
            "p13.nr",
            r##"// F1 clamp derivative written three equivalent ways, plus x exactly on a bound (inside, so 1)
// oracle: w = [-1, 1, 3] -> grad [0, 1, 0], sum 1 each way = 3; w = [0, 2] on the bounds -> [1, 1] = 2; exit 5
@grad
func plain(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    Tensor::scalar(w.clamp(0.0f32, 2.0f32).sum())
}

@grad
func twice(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    Tensor::scalar(w.clamp(-10.0f32, 2.0f32).clamp(0.0f32, 10.0f32).sum())
}

@grad
func scaled(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    val c = w.clamp(0.0f32, 2.0f32) * 2.0f32
    Tensor::scalar(c.sum() * 0.5f32)
}

@grad
func edge(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    Tensor::scalar(w.clamp(0.0f32, 2.0f32).sum())
}

func main() -> i32 {
    mut a: Tensor<f32, [3]> = [-1.0, 1.0, 3.0]
    val la = plain(&mut a)
    la.backward()
    mut b: Tensor<f32, [3]> = [-1.0, 1.0, 3.0]
    val lb = twice(&mut b)
    lb.backward()
    mut c: Tensor<f32, [3]> = [-1.0, 1.0, 3.0]
    val lc = scaled(&mut c)
    lc.backward()
    mut e: Tensor<f32, [2]> = [0.0, 2.0]
    val le = edge(&mut e)
    le.backward()
    println("{a.grad()[0]} {a.grad()[1]} {a.grad()[2]} {b.grad()[1]} {c.grad()[1]} {e.grad()[0]} {e.grad()[1]}")
    (a.grad().sum() + b.grad().sum() + c.grad().sum() + e.grad().sum()) as i32
}
"##,
        )],
        exit: 5,
        device: false,
    });
}

#[test]
fn cast_agrees_with_as_per_element() {
    check(&Row {
        name: "cast_agrees_with_as_per_element",
        files: &[(
            "p14.nr",
            r##"// F4 .cast against scalar `as` element by element (wrap, saturate, NaN), tensor vs scalar forms
// oracle: i8 sum 242, u8-then-i32 sum 498, saturating float casts equal to `as`; exit 0 when all agree
func main() -> i32 {
    val x: Tensor<i32, [4]> = [200, -129, 127, 300]
    val narrow = (&x).cast::<i8>().cast::<i32>().sum()
    mut by_as = 0
    for v in &x { by_as += (*v as i8) as i32 }
    if narrow != 242 || by_as != 242 { return 1 }
    val bytes = (&x).cast::<u8>().cast::<i32>().sum()
    mut bytes_as = 0
    for v in &x { bytes_as += (*v as u8) as i32 }
    if bytes != 498 || bytes_as != 498 { return 2 }
    val zero = 0.0f32
    val f: Tensor<f32, [4]> = [1.0e10, -1.0e10, zero / zero, -2.7]
    val c = (&f).cast::<i32>()
    mut i: u64 = 0
    for v in &f {
        if c[i] != (*v as i32) { return 3 }
        i += 1
    }
    if c[0] != 2147483647 || c[1] != -2147483648 || c[2] != 0 || c[3] != -2 { return 4 }
    0
}
"##,
        )],
        exit: 0,
        device: false,
    });
}

#[test]
fn fresh_results_in_read_only_positions() {
    check(&Row {
        name: "fresh_results_in_read_only_positions",
        files: &[(
            "p15.nr",
            r##"// lead: fresh owners in read-only positions ([i] constant and run-time, .N, format hole) x F1-F4
// oracle per round: 6 + 1 + 4 + 3 + 1 = 15, and "21.0" printed ten times
func main() -> i32 {
    mut total = 0
    for k in 0..10 {
        val t: Tensor<i32, [3, 2]> = [[1, 2], [3, 4], [5, 6]]
        val ids: Tensor<i32, [2]> = [2, 0]
        val r: u64 = 3
        val i: u64 = 2
        total += (&t).gather(&ids)[0, 1]
        total += Tensor::concat([&t, &t], axis: 0)[r, 0]
        total += (&t).cast::<f32>().clamp(2.0f32, 4.0f32)[i, 1] as i32
        total += (&t).split_at(axis: 0, at: 1).1[0, 0]
        total += (&t).argmax(axis: 1)[1]
        println("{(&t).cast::<f32>().sum()}")
    }
    total / 10
}
"##,
        )],
        exit: 15,
        device: false,
    });
}

#[test]
fn imported_trait_impl_splits_and_stacks() {
    check(&Row {
        name: "imported_trait_impl_splits_and_stacks",
        files: &[
            (
                "p16.nr",
                r##"// F3 split_at/stack x C11 imported struct + trait impl, C10 caller defined after use, C13 through a bound
// oracle: 4 + 60 + 20 = 84 per call, three call forms -> 252; exit 252 - 168 = 84
import layers::{Dense, Score}

func main() -> i32 {
    mut total = 0.0f32
    for k in 0..10 {
        val d = Dense { w: [[1.0, 2.0], [3.0, 4.0]] }
        total += d.score() + later(&d) + bounded(&d)
    }
    (total / 10.0f32) as i32 - 168
}

func later(d: &Dense) -> f32 { d.score() }

func bounded<T: Score>(t: &T) -> f32 { t.score() }
"##,
            ),
            (
                "layers.nr",
                r##"export trait Score { func score(&self) -> f32 }

export struct Dense { export w: Tensor<f32, [2, 2]> }

impl Score for Dense {
    func score(&self) -> f32 {
        val (lo, hi) = (&self.w).split_at(axis: 1, at: 1)
        lo.sum() + hi.sum() * 10.0f32 + Tensor::stack([&self.w, &self.w], axis: 2).sum()
    }
}
"##,
            ),
        ],
        exit: 84,
        device: false,
    });
}

#[test]
fn relu_three_ways_nan_and_crossed_bounds() {
    check(&Row {
        name: "relu_three_ways_nan_and_crossed_bounds",
        files: &[(
            "p17.nr",
            r##"// F5 select x F6 &mut tensor for head x F1 clamp (relu three ways), NaN and lo > hi rules
// oracle: relu sum 5 three ways = 15, NaN count 1, clamp(3, 1) of 2 = 1; exit 17
func main() -> i32 {
    mut total = 0.0f32
    for k in 0..10 {
        val zero = 0.0f32
        val inf = 1.0f32 / zero
        mut g: Tensor<f32, [2, 2]> = [[1.0, -2.0], [-3.0, 4.0]]
        val whole = (&g > 0.0).select(&g, 0.0).sum()
        val clamped = (&g).clamp(0.0f32, inf).sum()
        for row in &mut g {
            val kept = (row > 0.0).select(row, 0.0)
            *row = kept
        }
        val nan: Tensor<f32, [2]> = [zero / zero, 1.0]
        val swapped: Tensor<f32, [1]> = [2.0]
        total += whole + clamped + g.sum() + nan.clamp(0.0f32, 2.0f32).is_nan().count() as f32
            + swapped.clamp(3.0f32, 1.0f32)[0]
    }
    (total / 10.0f32) as i32
}
"##,
        )],
        exit: 17,
        device: false,
    });
}

#[test]
fn joins_and_splits_over_extent_parameters() {
    check(&Row {
        name: "joins_and_splits_over_extent_parameters",
        files: &[(
            "p18.nr",
            r##"// F3 concat/split_at x extent parameters [N + M], at: N, F4 argmax and keep over the instance
// oracle: 21 + (-15) + 4 + (-21) = -11; exit 11
func join<N, M>(a: &Tensor<f32, [N, 2]>, b: &Tensor<f32, [M, 2]>) -> Tensor<f32, [N + M, 2]> {
    Tensor::concat([a, b], axis: 0)
}

func back<N, M>(j: Tensor<f32, [N + M, 2]>, n: &Tensor<f32, [N, 2]>) -> f32 {
    val (x, y) = j.split_at(axis: 0, at: N)
    x.sum() - y.sum()
}

func main() -> i32 {
    mut total = 0.0f32
    for k in 0..10 {
        val a: Tensor<f32, [1, 2]> = [[1.0, 2.0]]
        val b: Tensor<f32, [2, 2]> = [[3.0, 4.0], [5.0, 6.0]]
        val j = join(&a, &b)
        val s = (&j).sum()
        val am = (&j).argmax(axis: 0).sum() as f32
        val centered = (&j - (&j).sum(axis: 1, keep: true)).sum()
        total += s + am + centered + back::<1, 2>(j, &a)
    }
    -(total / 10.0f32) as i32
}
"##,
        )],
        exit: 11,
        device: false,
    });
}

#[test]
fn new_operations_inside_a_pool() {
    check(&Row {
        name: "new_operations_inside_a_pool",
        files: &[(
            "p19.nr",
            r##"// F1-F5 results allocated inside a pool block, scalars carried out
// oracle per round: gather 17 + concat 20 + clamp 8.5 + count 2 + argmax 2 + lo 3 = 52.5, hi 7
func main() -> i32 {
    mut total = 0.0f32
    for k in 0..10 {
        pool scratch {
            val t: Tensor<f32, [2, 2]> = [[1.0, 2.0], [3.0, 4.0]]
            val ids: Tensor<i32, [3]> = [1, 0, 1]
            val g = (&t).gather(&ids)
            val c = Tensor::concat([&t, &t], axis: 1)
            val m = &t > 2.5
            val (lo, hi) = (&t).split_at(axis: 0, at: 1)
            if k == 0 { println("{g.sum()} {c.sum()} {(&t).clamp(1.5f32, 2.5f32).sum()} {m.count()} {(&t).argmax(axis: 1).sum()} {lo.sum()} {hi.sum()}") }
            total += g.sum() + c.sum() + (&t).clamp(1.5f32, 2.5f32).sum() + m.count() as f32
                + (&t).argmax(axis: 1).sum() as f32 + lo.sum()
        }
    }
    (total / 10.0f32) as i32
}
"##,
        )],
        exit: 52,
        device: false,
    });
}

#[test]
fn half_precision_tensors_through_the_new_operations() {
    check(&Row {
        name: "half_precision_tensors_through_the_new_operations",
        files: &[(
            "p20.nr",
            r##"// F1/F4/F5 on f16 and bf16 tensors (5B half precision), tensor clamp vs scalar clamp per element
// oracle: clamp sum 4 + erf 0 + cast sum 3 + count 2 + argmax 3 + bf16 clamp 4 + scalar clamp 4 = 20
func main() -> i32 {
    val x: Tensor<f16, [4]> = [-2.0, 0.5, 1.5, 3.0]
    val lo: f16 = 0.0
    val hi: f16 = 2.0
    val a = (&x).clamp(lo, hi).cast::<f32>().sum()
    val e = ((&x) * lo).erf().cast::<f32>().sum()
    val c = (&x).cast::<f32>().sum()
    val n = (&x > 1.0).count() as f32
    val am = (&x).argmax(axis: 0).sum() as f32
    val lob: bf16 = 0.0
    val hib: bf16 = 2.0
    val b = (&x).cast::<bf16>().clamp(lob, hib).cast::<f32>().sum()
    mut s = 0.0f32
    for v in &x { s += (*v).clamp(lo, hi) as f32 }
    println("{a} {e} {c} {n} {am} {b} {s}")
    (a + e + c + n + am + b + s) as i32
}
"##,
        )],
        exit: 20,
        device: false,
    });
}

#[test]
fn escaping_closures_own_their_tensors() {
    check(&Row {
        name: "escaping_closures_own_their_tensors",
        files: &[(
            "p21.nr",
            r##"// F2/F3/F1 inside escaping move closures that own a tensor, stored in a Vec and called later
// oracle: table [[1,2],[3,4],[5,6]]: lookup(2) row sum 11, lookup(0) 3; joined clamp(0,4) of concat: [1,2,3,4,4,4]*2 = 36
// per round 11 + 3 + 36 = 50
func make_lookup(table: Tensor<f32, [3, 2]>) -> (i32) -> f32 {
    move |row| {
        val ids: Tensor<i32, [1]> = [row]
        table.gather(&ids).sum()
    }
}

func make_joined(table: Tensor<f32, [3, 2]>) -> () -> f32 {
    move || Tensor::concat([&table, &table], axis: 0).clamp(0.0f32, 4.0f32).sum()
}

func main() -> i32 {
    mut total = 0.0f32
    for k in 0..10 {
        val t: Tensor<f32, [3, 2]> = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        val copy = t.clone()
        val f = make_lookup(copy)
        val g = make_joined(t)
        total += f(2) + f(0) + g()
    }
    (total / 10.0f32) as i32
}
"##,
        )],
        exit: 50,
        device: false,
    });
}

#[test]
fn option_payload_tensors() {
    check(&Row {
        name: "option_payload_tensors",
        files: &[(
            "p22.nr",
            r##"// F1/F3 x Option payload tensors: ??, if val, match arm, .map closure
// oracle per round: 3 + 6 - 1 + 2.5 = 10.5; exit 21
func maybe(ok: bool) -> Option<Tensor<f32, [2]>> {
    if ok { Some([1.0, 2.0]) } else { None }
}

func main() -> i32 {
    mut total = 0.0f32
    for k in 0..10 {
        val a = maybe(true) ?? Tensor::zeros()
        total += a.sum()
        if val Some(t) = maybe(true) { total += Tensor::concat([&t, &t], axis: 0).sum() }
        total += match maybe(false) {
            Some(t) => t.sum(),
            None => -1.0,
        }
        total += maybe(true).map(|t| t.clamp(0.0f32, 1.5f32).sum()) ?? 0.0
    }
    (total / 10.0f32 * 2.0f32) as i32
}
"##,
        )],
        exit: 21,
        device: false,
    });
}

#[test]
fn generic_cast_target_and_gather_element() {
    check(&Row {
        name: "generic_cast_target_and_gather_element",
        files: &[(
            "p23.nr",
            r##"// F4 cast to a generic target U, F2 gather over a generic element type
// oracle: 6 + (127 - 1) + 60 = 192
func conv<T: Numeric, U: Numeric, N>(t: &Tensor<T, [N]>) -> Tensor<U, [N]> { t.cast::<U>() }

func pick<T: Numeric, V, N>(t: &Tensor<T, [V]>, ids: &Tensor<i32, [N]>) -> Tensor<T, [N]> { t.gather(ids) }

func main() -> i32 {
    mut total: i64 = 0
    for k in 0..10 {
        val a: Tensor<i32, [3]> = [1, 2, 3]
        val b: Tensor<f32, [2]> = [300.0, -1.5]
        val c: Tensor<i64, [3]> = [10, 20, 30]
        val ids: Tensor<i32, [2]> = [2, 2]
        total += conv::<i32, f32, 3>(&a).sum() as i64
        total += conv::<f32, i8, 2>(&b).sum() as i64
        total += pick(&c, &ids).sum()
    }
    (total / 10) as i32
}
"##,
        )],
        exit: 192,
        device: false,
    });
}

#[test]
fn enumerate_gather_and_matmul_agree() {
    check(&Row {
        name: "enumerate_gather_and_matmul_agree",
        files: &[(
            "p24.nr",
            r##"// F6 enumerate over a generic tensor head vs F2 gather per row vs keepless sum + @ (three ways)
// oracle: weighted row sums 0*3 + 1*7 + 2*11 = 29 each -> 87
func walked<N, D>(m: &Tensor<f32, [N, D]>) -> f32 {
    mut s = 0.0f32
    for (i, row) in m.enumerate() { s += row.sum() * (i as f32) }
    s
}

func gathered<N, D>(m: &Tensor<f32, [N, D]>) -> f32 {
    mut s = 0.0f32
    for i in 0..N {
        val ids: Tensor<i32, [1]> = [i as i32]
        s += m.gather(&ids).sum() * (i as f32)
    }
    s
}

func main() -> i32 {
    mut total = 0.0f32
    for k in 0..10 {
        val m: Tensor<f32, [3, 2]> = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        val w: Tensor<f32, [3]> = [0.0, 1.0, 2.0]
        val dot = ((&m).sum(axis: 1).reshape([1, 3]) @ w.reshape([3, 1])).sum()
        total += walked(&m) + gathered(&m) + dot
    }
    (total / 10.0f32) as i32
}
"##,
        )],
        exit: 87,
        device: false,
    });
}

#[test]
fn stores_of_new_results_into_nested_places() {
    check(&Row {
        name: "stores_of_new_results_into_nested_places",
        files: &[(
            "p25.nr",
            r##"// lead: stores off the static place path x F1/F2 results: nested field, Vec element field at a run-time index
// oracle per round: gather [5, 5] = 10; clamp [1, 2] + 1 each = 5; exit 15
struct Inner { t: Tensor<f32, [2]> }
struct Outer { inner: Inner, list: Vec<Inner> }

func main() -> i32 {
    mut total = 0.0f32
    for k in 0..10 {
        val src: Tensor<f32, [2]> = [1.0, 5.0]
        val ids: Tensor<i32, [2]> = [1, 1]
        mut o = Outer { inner: Inner { t: Tensor::zeros() }, list: Vec::new() }
        o.list.push(Inner { t: Tensor::ones() })
        val j = (k % 1) as u64
        o.inner.t = (&src).gather(&ids)
        o.list[j].t = (&src).clamp(0.0f32, 2.0f32)
        o.list[j].t += 1.0f32
        total += o.inner.t.sum() + o.list[j].t.sum()
    }
    (total / 10.0f32) as i32
}
"##,
        )],
        exit: 15,
        device: false,
    });
}
