// The 5D combination sweep: each row is a small program that meets the sub-phase's features
// (elementwise math and the host math library, fused contractions, the reduction lane order, FP8
// and half-precision products, gathers, joins and splits, casts and positions, masks, tensor `for`
// heads, borrowed shape casts, dynamic reads) with each other and with older ones, in the
// positions a feature's own suite does not reach: a trait impl, a bound, an imported module, a
// definition after its use, a `break` value, a held borrow, a `pool`. Every row's exit code was
// worked by hand before it first ran, and its comment names the equivalent forms it computes. Each
// row is compiled at `-O 0` and `-O 2`, both binaries must agree, and on Linux the `-O 0` one runs
// again under AddressSanitizer. The device rows also accept the diagnostic of a machine with no
// usable GPU, and run on Linux only.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::TempDir;

use crate::compile_harness::{exit_code, libasan_path, neuroc_path};

const NO_GPU: &str = " needs an NVIDIA GPU, and none is usable: ";

/// One program: its files, the first being the root, and its hand-computed exit code.
pub(crate) struct Row {
    pub(crate) name: &'static str,
    pub(crate) files: &'static [(&'static str, &'static str)],
    pub(crate) exit: i32,
    pub(crate) device: bool,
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

pub(crate) fn check(row: &Row) {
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
    assert_eq!(
        exit_code(o0.status),
        Some(row.exit),
        "{}: {stderr}",
        row.name
    );
    assert_eq!(
        exit_code(o2.status),
        exit_code(o0.status),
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

#[test]
fn host_math_constant_and_cast_forms() {
    check(&Row {
        name: "host_math_constant_and_cast_forms",
        files: &[(
            "host_math_constant_and_cast_forms.nr",
            r##"// oracle: every form computes the library's bits, so all 6 comparisons hold -> 6
func lit_exp() -> Tensor<f32, [2]> {
    val t: Tensor<f32, [2]> = [0.500326693f32, 0.500326693f32]
    t.exp()
}

func main() -> i32 {
    val x: f32 = 0.500326693
    val s = x.exp()
    val t = lit_exp()
    val d: f64 = 2.5
    val ds = d.sin()
    val td: Tensor<f64, [1]> = [2.5]
    val tds = td.sin()
    val l: f64 = 3.0
    val tl: Tensor<f64, [1]> = [3.0]
    val c: Tensor<f32, [1]> = [0.785398304f32]
    val cc = c.cos()
    val y: f32 = 0.785398304
    mut n = 0
    if t[0] == s { n += 1 }
    if t[1] == s { n += 1 }
    if tds[0] == ds { n += 1 }
    if tl.log()[0] == l.log() { n += 1 }
    if cc[0] == y.cos() { n += 1 }
    if (s - 1.64925992f32).abs() < 1e-7f32 { n += 1 }
    println("{s} {t[0]} {ds} {tds[0]} {cc[0]} {y.cos()}")
    n
}
"##,
        )],
        exit: 6,
        device: false,
    });
}

#[test]
fn host_math_folded_generic_dynamic_and_derived() {
    check(&Row {
        name: "host_math_folded_generic_dynamic_and_derived",
        files: &[(
            "host_math_folded_generic_dynamic_and_derived.nr",
            r##"// oracle: a fill folded at compile time, a generic Float body, a ?B dynamic tensor, a .map closure
// and a @grad derivative of exp (d/dx e^x = e^x) all equal the scalar bits -> 5
func gen<T: Float>(v: T) -> T { v.exp() }

@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    Tensor::scalar(w.exp().sum())
}

func dyn_exp(t: &Tensor<f32, [?B]>) -> f32 { t.exp()[0] }

func main() -> i32 {
    val x: f32 = 0.500326693
    val s = x.exp()
    val folded = (Tensor::<f32, [2]>::zeros() + 0.500326693f32).exp()
    mut n = 0
    if folded[1] == s { n += 1 }
    if gen(x) == s { n += 1 }
    val h: Tensor<f32, [3]> = [0.500326693f32, 1.0f32, 2.0f32]
    if dyn_exp(&h) == s { n += 1 }
    if h.map(|v: f32| v.exp())[0] == s { n += 1 }
    mut w: Tensor<f32, [2]> = [0.500326693f32, 0.0f32]
    val l = loss(&mut w)
    l.backward()
    if w.grad()[0] == s { n += 1 }
    println("{s} {folded[1]} {w.grad()[0]}")
    n
}
"##,
        )],
        exit: 5,
        device: false,
    });
}

#[test]
fn contraction_and_fold_bits_at_the_default_target() {
    check(&Row {
        name: "contraction_and_fold_bits_at_the_default_target",
        files: &[(
            "contraction_and_fold_bits_at_the_default_target.nr",
            r##"// oracle: @ and einsum agree bit for bit (the same fused steps); the printed sums, row folds
// and math bits are the same at every --target-cpu (checked by hand across generic, native, haswell) -> 1
func main() -> i32 {
    mut a = Tensor::<f32, [37, 53]>::zeros()
    mut b = Tensor::<f32, [53, 29]>::zeros()
    for i in 0..37 { for j in 0..53 { a[i, j] = ((i * 53 + j) % 17) as f32 * 0.1001f32 + 1.0e-3f32 } }
    for i in 0..53 { for j in 0..29 { b[i, j] = ((i * 29 + j) % 13) as f32 * 0.0137f32 - 0.05f32 } }
    val c = &a @ &b
    val e = einsum("ij,jk->ik", &a, &b)
    mut d = Tensor::<f64, [5000]>::zeros()
    for i in 0..5000 { d[i] = (i as f64) * 1.0e-3 + 1.0e8 * ((i % 7) as f64) }
    val g = (&a * 0.7071f32).erf().sum()
    val p = a.pow(1.37f32).sum()
    val sn = (&d * 1.0e-5).sin().sum()
    println("{c[3, 7]} {c[36, 28]} {c.sum()} {e[3, 7]} {d.sum()} {d.mean()} {g} {p} {sn} {a.max()}")
    if c[3, 7] == e[3, 7] { 1 } else { 0 }
}
"##,
        )],
        exit: 1,
        device: false,
    });
}

#[test]
fn device_contractions_and_folds_match_the_host() {
    check(&Row {
        name: "device_contractions_and_folds_match_the_host",
        files: &[(
            "device_contractions_and_folds_match_the_host.nr",
            r##"// GPU @, einsum, sum (5000 elements, lane order), max, mean, keep: row sums equal the host bits -> 6
func main() -> i32 {
    mut a = Tensor::<f32, [37, 53]>::zeros()
    mut b = Tensor::<f32, [53, 29]>::zeros()
    for i in 0..37 { for j in 0..53 { a[i, j] = ((i * 53 + j) % 17) as f32 * 0.1001f32 + 1.0e-3f32 } }
    for i in 0..53 { for j in 0..29 { b[i, j] = ((i * 29 + j) % 13) as f32 * 0.0137f32 - 0.05f32 } }
    mut d = Tensor::<f32, [5000]>::zeros()
    for i in 0..5000 { d[i] = (i as f32) * 1.0e-3f32 + 1.0e4f32 * ((i % 7) as f32) }
    val c = &a @ &b
    val ga = a.to(Device::GPU(0))
    val gb = b.to(Device::GPU(0))
    val gc = (&ga @ &gb).to(Device::CPU)
    val ge = einsum("ij,jk->ik", &ga, &gb).to(Device::CPU)
    val hs = d.sum()
    val hm = d.mean()
    val hmax = d.max()
    val gd = d.to(Device::GPU(0))
    val gs = gd.sum()
    val gm = gd.mean()
    val rows = c.sum(axis: 1, keep: true)
    val grows = (&ga @ &gb).sum(axis: 1, keep: true).to(Device::CPU)
    mut n = 0
    if gc[3, 7] == c[3, 7] && gc[36, 28] == c[36, 28] { n += 1 }
    if ge[3, 7] == c[3, 7] { n += 1 }
    if gs == hs { n += 1 }
    if gm == hm { n += 1 }
    if grows[5, 0] == rows[5, 0] { n += 1 }
    if gd.max() == hmax { n += 1 }
    println("{gs} {hs} {gm} {hm} {grows[5, 0]} {rows[5, 0]}")
    n
}
"##,
        )],
        exit: 6,
        device: true,
    });
}

#[test]
fn one_run_folds_alike_in_every_view() {
    check(&Row {
        name: "one_run_folds_alike_in_every_view",
        files: &[(
            "one_run_folds_alike_in_every_view.nr",
            r##"// oracle: the same run of elements folds to the same bits whatever the shape or view -> 7
func rowsum<N, M>(t: &Tensor<f32, [N, M]>) -> Tensor<f32, [N]> { t.sum(axis: 1) }

func main() -> i32 {
    mut a = Tensor::<f32, [50, 4099]>::zeros()
    for i in 0..50 { for j in 0..4099 { a[i, j] = ((i * 4099 + j) % 1013) as f32 * 0.37f32 + 1.0e5f32 * ((j % 3) as f32) } }
    val t = (&a).t()
    val via_t = t.sum(axis: 0)
    val direct = a.sum(axis: 1)
    val gen = rowsum(&a)
    val flat = (&a).flatten()
    mut n = 0
    if via_t[7] == direct[7] && via_t[49] == direct[49] { n += 1 }
    if gen[7] == direct[7] { n += 1 }
    if flat.sum() == a.sum() { n += 1 }
    if (&a).reshape([4099, 50]).sum() == a.sum() { n += 1 }
    val kept = a.sum(axis: 1, keep: true)
    if kept[7, 0] == direct[7] { n += 1 }
    if a.mean() == a.sum() / (50.0f32 * 4099.0f32) { n += 1 }
    val tm = t.max(axis: 0)
    if tm[3] == a.max(axis: 1)[3] { n += 1 }
    println("{via_t[7]} {direct[7]} {flat.sum()} {a.sum()} {a.mean()}")
    n
}
"##,
        )],
        exit: 7,
        device: false,
    });
}

#[test]
fn device_long_and_transposed_folds_match_the_host() {
    check(&Row {
        name: "device_long_and_transposed_folds_match_the_host",
        files: &[(
            "device_long_and_transposed_folds_match_the_host.nr",
            r##"// oracle: GPU folds runs past 4096 and along a transposed view to the host's bits -> 5
func main() -> i32 {
    mut a = Tensor::<f32, [50, 4099]>::zeros()
    for i in 0..50 { for j in 0..4099 { a[i, j] = ((i * 4099 + j) % 1013) as f32 * 0.37f32 + 1.0e5f32 * ((j % 3) as f32) } }
    val hs = a.sum()
    val hr = a.sum(axis: 1)
    val hc = a.sum(axis: 0)
    val hmax = a.max(axis: 1)
    val g = a.to(Device::GPU(0))
    val gs = g.sum()
    val gr = g.sum(axis: 1).to(Device::CPU)
    val gt = (&g).t().sum(axis: 0).to(Device::CPU)
    val gc = g.sum(axis: 0).to(Device::CPU)
    val gm = g.max(axis: 1).to(Device::CPU)
    mut n = 0
    if gs == hs { n += 1 }
    if gr[7] == hr[7] && gr[49] == hr[49] { n += 1 }
    if gt[7] == hr[7] { n += 1 }
    if gc[4000] == hc[4000] { n += 1 }
    if gm[3] == hmax[3] { n += 1 }
    println("{gs} {hs} {gr[7]} {hr[7]} {gt[7]} {gc[4000]} {hc[4000]}")
    n
}
"##,
        )],
        exit: 5,
        device: true,
    });
}

#[test]
fn half_precision_math_rounds_once() {
    check(&Row {
        name: "half_precision_math_rounds_once",
        files: &[(
            "half_precision_math_rounds_once.nr",
            r##"// oracle: half-precision math computes in f32 and rounds once to the half type, so the direct
// form equals the cast-compute-cast form, on bf16 and f16, for exp, tanh, erf, pow -> 8
func main() -> i32 {
    mut h = Tensor::<f16, [64]>::zeros()
    mut b = Tensor::<bf16, [64]>::zeros()
    for i in 0..64 { h[i] = ((i as f32) * 0.173f32 - 5.0f32) as f16 }
    for i in 0..64 { b[i] = ((i as f32) * 0.173f32 - 5.0f32) as bf16 }
    val hw = (&h).cast::<f32>()
    val bw = (&b).cast::<f32>()
    mut n = 0
    if h.exp().cast::<f32>().sum() == hw.exp().cast::<f16>().cast::<f32>().sum() { n += 1 }
    if h.tanh().cast::<f32>().sum() == hw.tanh().cast::<f16>().cast::<f32>().sum() { n += 1 }
    if h.erf().cast::<f32>().sum() == hw.erf().cast::<f16>().cast::<f32>().sum() { n += 1 }
    if h.abs().pow(1.5f16).cast::<f32>().sum() == hw.abs().pow(1.5f32).cast::<f16>().cast::<f32>().sum() { n += 1 }
    if b.exp().cast::<f32>().sum() == bw.exp().cast::<bf16>().cast::<f32>().sum() { n += 1 }
    if b.sin().cast::<f32>().sum() == bw.sin().cast::<bf16>().cast::<f32>().sum() { n += 1 }
    if b.cos().cast::<f32>().sum() == bw.cos().cast::<bf16>().cast::<f32>().sum() { n += 1 }
    if b.abs().log().cast::<f32>().sum() == bw.abs().log().cast::<bf16>().cast::<f32>().sum() { n += 1 }
    println("{h.exp().cast::<f32>().sum()} {b.sin().cast::<f32>().sum()}")
    n
}
"##,
        )],
        exit: 8,
        device: false,
    });
}

#[test]
fn fresh_math_results_in_read_only_positions() {
    check(&Row {
        name: "fresh_math_results_in_read_only_positions",
        files: &[(
            "fresh_math_results_in_read_only_positions.nr",
            r##"// oracle: fresh math results in read-only positions (format hole, run-time index, .N, method
// receiver, comparison operand) are released: per round exp(0)*2=2 sum, sin(0)=0, tanh index 0,
// tuple .0 sum 2, select count 2 -> 2+0+0+2+2 = 6 per round, 10 rounds -> 60
func main() -> i32 {
    mut total = 0.0f32
    for r in 0..10 {
        val x: Tensor<f32, [2]> = [0.0, 0.0]
        val i = r % 2
        println("{x.exp().sum()}")
        total += x.exp().sum()
        total += x.sin()[i]
        total += (&x).tanh()[i]
        total += (x.exp(), 3).0.sum()
        total += (x.cos() > 0.5f32).count() as f32
    }
    total as i32
}
"##,
        )],
        exit: 60,
        device: false,
    });
}

#[test]
fn shadows_over_clamp_split_and_concat() {
    check(&Row {
        name: "shadows_over_clamp_split_and_concat",
        files: &[(
            "shadows_over_clamp_split_and_concat.nr",
            r##"// oracle: shadows over the new tensor ops keep each binding's own value and free each once.
// x = [1,2,3,4]; x = x.clamp(2,3) -> [2,2,3,3] sum 10; split_at(1) -> a [2], b [2,3,3];
// a shadowed by a.cast<i32> -> 2; for x in x (rows of [2,2] after reshape) sums 10;
// concat of b with itself sum 16 -> 10 + 2 + 10 + 16 = 38 per round, 5 rounds -> 190
func main() -> i32 {
    mut total = 0
    for r in 0..5 {
        val x: Tensor<f32, [4]> = [1.0, 2.0, 3.0, 4.0]
        val x = x.clamp(2.0f32, 3.0f32)
        total += x.sum() as i32
        val (a, b) = (&x).split_at(axis: 0, at: 1)
        val a = a.cast::<i32>()
        total += a.sum()
        val m = x.reshape([2, 2])
        mut s = 0.0f32
        for m in m { s += m.sum() }
        total += s as i32
        val b = Tensor::concat([&b, &b], axis: 0)
        total += b.sum() as i32
    }
    total
}
"##,
        )],
        exit: 190,
        device: false,
    });
}

#[test]
fn math_results_stored_below_runtime_places() {
    check(&Row {
        name: "math_results_stored_below_runtime_places",
        files: &[(
            "math_results_stored_below_runtime_places.nr",
            r##"// oracle: stores of fresh math results into a Vec slot's field, an array element below a
// run-time index and a nested field displace the old tensor once and keep the new one.
// each slot ends as exp(0) = [1,1] (sum 2) or a tanh/erf of 0 = 0; checked sums:
// v[i].t = exp -> 2, arr[k] = erf -> 0, h.inner.t = cos(0) -> 2 ; per round 4, 8 rounds -> 32
struct Slot { t: Tensor<f32, [2]> }
struct Holder { inner: Slot }

func main() -> i32 {
    mut v: Vec<Slot> = Vec::new()
    v.push(Slot { t: [5.0, 5.0] })
    v.push(Slot { t: [6.0, 6.0] })
    mut arr = [Slot { t: [1.0, 1.0] }, Slot { t: [2.0, 2.0] }]
    mut h = Holder { inner: Slot { t: [3.0, 3.0] } }
    val z: Tensor<f32, [2]> = [0.0, 0.0]
    mut total = 0.0f32
    for r in 0..8 {
        val i = r % 2
        v[i].t = z.exp()
        arr[i].t = z.erf()
        h.inner.t = z.cos()
        total += v[i].t.sum() + arr[i].t.sum() + h.inner.t.sum()
    }
    total as i32
}
"##,
        )],
        exit: 32,
        device: false,
    });
}

#[test]
fn activation_through_every_call_form() {
    check(&Row {
        name: "activation_through_every_call_form",
        files: &[(
            "activation_through_every_call_form.nr",
            r##"// oracle: one activation through a free function, an associated function, a trait method via
// dyn, a generic bound and a stored closure all give exp([0,0]) sum 2 -> 5 forms * 2 = 10 per
// round, 6 rounds -> 60
trait Act { func act(&self, t: &Tensor<f32, [2]>) -> Tensor<f32, [2]> }
struct E {}
impl Act for E { func act(&self, t: &Tensor<f32, [2]>) -> Tensor<f32, [2]> { t.exp() } }
impl E { func apply(t: &Tensor<f32, [2]>) -> Tensor<f32, [2]> { t.exp() } }

func free(t: &Tensor<f32, [2]>) -> Tensor<f32, [2]> { t.exp() }
func bounded<A: Act>(a: &A, t: &Tensor<f32, [2]>) -> f32 { a.act(t).sum() }

struct Box2 { f: (&Tensor<f32, [2]>) -> Tensor<f32, [2]> }

func main() -> i32 {
    val e = E {}
    val d: &dyn Act = &e
    val b = Box2 { f: |t: &Tensor<f32, [2]>| t.exp() }
    mut total = 0.0f32
    for r in 0..6 {
        val z: Tensor<f32, [2]> = [0.0, 0.0]
        total += free(&z).sum() + E::apply(&z).sum() + d.act(&z).sum() + bounded(&e, &z)
        total += (b.f)(&z).sum()
    }
    total as i32
}
"##,
        )],
        exit: 60,
        device: false,
    });
}

#[test]
fn imported_generic_math_at_three_widths() {
    check(&Row {
        name: "imported_generic_math_at_three_widths",
        files: &[
            (
                "main.nr",
                r##"// oracle: an imported generic Float body, defined after its first use, instantiated at f32,
// f64 and f16 agrees with the direct call bit for bit -> 6
import act::{soft}

func main() -> i32 {
    val a: Tensor<f32, [3]> = [0.500326693f32, -1.25f32, 3.0f32]
    val b: Tensor<f64, [3]> = [2.5, -1.25, 3.0]
    val c: Tensor<f16, [3]> = [0.5f16, -1.25f16, 3.0f16]
    mut n = 0
    if soft(&a) == a.tanh().pow(2.0f32).sum() + a.erf().sum() { n += 1 }
    if soft(&b) == b.tanh().pow(2.0).sum() + b.erf().sum() { n += 1 }
    if soft(&c) == c.tanh().pow(2.0f16).sum() + c.erf().sum() { n += 1 }
    if late(&a) == a.sin().sum() { n += 1 }
    if late(&b) == b.sin().sum() { n += 1 }
    if late(&c) == c.sin().sum() { n += 1 }
    println("{soft(&a)} {soft(&b)} {late(&b)}")
    n
}

func late<T: Float>(t: &Tensor<T, [3]>) -> T { t.sin().sum() }
"##,
            ),
            (
                "act.nr",
                r##"export func soft<T: Float>(t: &Tensor<T, [3]>) -> T { t.tanh().pow(T::from_f64(2.0)).sum() + t.erf().sum() }
"##,
            ),
        ],
        exit: 6,
        device: false,
    });
}

#[test]
fn narrow_products_equal_their_widened_form() {
    check(&Row {
        name: "narrow_products_equal_their_widened_form",
        files: &[(
            "narrow_products_equal_their_widened_form.nr",
            r##"// oracle: FP8 and f16 products are exact in f32, so an FP8/half @ equals the widened f32 @, the
// same through einsum, a generic function and a batched @ over a leading axis -> 5
func mm<T: Numeric>(a: &Tensor<T, [7, 33]>, b: &Tensor<T, [33, 5]>) -> Tensor<f32, [7, 5]> { (a @ b).cast::<f32>() }

func main() -> i32 {
    mut a = Tensor::<f32, [7, 33]>::zeros()
    mut b = Tensor::<f32, [33, 5]>::zeros()
    for i in 0..7 { for j in 0..33 { a[i, j] = ((i * 33 + j) % 11) as f32 * 0.375f32 - 1.5f32 } }
    for i in 0..33 { for j in 0..5 { b[i, j] = ((i * 5 + j) % 9) as f32 * 0.21f32 - 0.8f32 } }
    val a8 = (&a).cast::<f8e4m3>()
    val b8 = (&b).cast::<f8e5m2>()
    val ref = (&a8).cast::<f32>() @ (&b8).cast::<f32>()
    val got = &a8 @ &b8
    val ein = einsum("ij,jk->ik", &a8, &b8)
    val ah = (&a).cast::<f16>()
    val bh = (&b).cast::<f16>()
    val href = (&ah).cast::<f32>() @ (&bh).cast::<f32>()
    mut n = 0
    if got[3, 4] == ref[3, 4] && got[6, 0] == ref[6, 0] { n += 1 }
    if ein[3, 4] == ref[3, 4] { n += 1 }
    if (&ah @ &bh).cast::<f32>()[2, 2] == (href[2, 2] as f16) as f32 { n += 1 }
    if mm(&ah, &bh)[5, 1] == (href[5, 1] as f16) as f32 { n += 1 }
    val stacked = Tensor::stack([&a, &a], axis: 0)
    val batched = &stacked @ &b
    if batched[1, 3, 4] == (&a @ &b)[3, 4] { n += 1 }
    println("{got[3, 4]} {ref[3, 4]} {ein[3, 4]}")
    n
}
"##,
        )],
        exit: 5,
        device: false,
    });
}

#[test]
fn runtime_length_runs_fold_like_static_ones() {
    check(&Row {
        name: "runtime_length_runs_fold_like_static_ones",
        files: &[(
            "runtime_length_runs_fold_like_static_ones.nr",
            r##"// oracle: a run of run-time length folds like the same static run: sum, mean, max, a row sum
// past 4096 and a @ over a ?B axis -> 5
func dsum(t: &Tensor<f32, [?B]>) -> f32 { t.sum() }
func dmean(t: &Tensor<f32, [?B]>) -> f32 { t.mean() }
func drows(t: &Tensor<f32, [?R, ?C]>) -> f32 { t.sum(axis: 1)[1] }
func dmm(a: &Tensor<f32, [2, ?K]>, b: &Tensor<f32, [?K, 3]>) -> f32 { (a @ b)[1, 2] }

func main() -> i32 {
    mut d = Tensor::<f32, [5003]>::zeros()
    for i in 0..5003 { d[i] = (i as f32) * 1.0e-3f32 + 1.0e4f32 * ((i % 7) as f32) }
    mut m = Tensor::<f32, [2, 5003]>::zeros()
    for i in 0..2 { for j in 0..5003 { m[i, j] = d[j] * (i + 1) as f32 } }
    mut w = Tensor::<f32, [5003, 3]>::zeros()
    for i in 0..5003 { for j in 0..3 { w[i, j] = ((i + j) % 5) as f32 * 0.31f32 } }
    mut n = 0
    if dsum(&d) == d.sum() { n += 1 }
    if dmean(&d) == d.mean() { n += 1 }
    if drows(&m) == m.sum(axis: 1)[1] { n += 1 }
    if dmm(&m, &w) == (&m @ &w)[1, 2] { n += 1 }
    val back = d.clone().as_shape::<[?B]>()
    if val Some(b) = back { if b.max() == d.max() { n += 1 } }
    println("{dsum(&d)} {d.sum()} {dmm(&m, &w)}")
    n
}
"##,
        )],
        exit: 5,
        device: false,
    });
}

#[test]
fn literal_receivers_compute_library_bits() {
    check(&Row {
        name: "literal_receivers_compute_library_bits",
        files: &[(
            "literal_receivers_compute_library_bits.nr",
            r##"// oracle: a literal receiver computes the library's bits, as a bound one does -> 3
func main() -> i32 {
    val d: f64 = 2.5
    val x: f32 = 0.500326693
    mut n = 0
    if 2.5.sin() == d.sin() { n += 1 }
    if 0.500326693f32.exp() == x.exp() { n += 1 }
    val m = match n { 2 => 3.0.log(), _ => 0.0 }
    val l: f64 = 3.0
    if m == l.log() { n += 1 }
    println("{2.5.sin()} {d.sin()} {0.500326693f32.exp()} {x.exp()} {m}")
    n
}
"##,
        )],
        exit: 3,
        device: false,
    });
}

#[test]
fn max_and_min_skip_nan_in_every_lane() {
    check(&Row {
        name: "max_and_min_skip_nan_in_every_lane",
        files: &[(
            "max_and_min_skip_nan_in_every_lane.nr",
            r##"// oracle: max/min skip a NaN wherever it sits (lane 0, lane 31, a later lane block, past 4096),
// over the whole tensor and along an axis; argmax names the largest non-NaN.
// Column 0 of the [50, 100] view holds no -50 (only i = 0, which is NaN), so its min is -49. 9 checks -> 9
func main() -> i32 {
    val nan = 0.0f32 / 0.0f32
    mut v = Tensor::<f32, [5000]>::zeros()
    for i in 0..5000 { v[i] = ((i * 37) % 101) as f32 - 50.0f32 }
    v[0] = nan
    v[31] = nan
    v[32] = nan
    v[4095] = nan
    v[4096] = nan
    v[4999] = nan
    mut n = 0
    if v.max() == 50.0f32 { n += 1 }
    if v.min() == -50.0f32 { n += 1 }
    val m = (&v).reshape([50, 100])
    val rm = m.max(axis: 1)
    if rm[0] == 50.0f32 { n += 1 }
    if m.min(axis: 0)[0] == -49.0f32 { n += 1 }
    mut all = Tensor::<f32, [40]>::zeros()
    for i in 0..40 { all[i] = nan }
    if all.max().is_nan() { n += 1 }
    all[33] = -7.0f32
    if all.max() == -7.0f32 { n += 1 }
    if all.min() == -7.0f32 { n += 1 }
    if all.argmax(axis: 0).item() == 33 { n += 1 }
    val g = v.clone().to(Device::GPU(0))
    if g.max() == 50.0f32 { n += 1 }
    println("{v.max()} {v.min()} {rm[0]} {all.max()} {all.argmax(axis: 0).item()} {g.max()}")
    n
}
"##,
        )],
        exit: 9,
        device: true,
    });
}

#[test]
fn integer_mean_in_a_generic_struct() {
    check(&Row {
        name: "integer_mean_in_a_generic_struct",
        files: &[(
            "integer_mean_in_a_generic_struct.nr",
            r##"// oracle: integer mean is sum / count truncated toward zero, inside a generic struct method,
// a match arm and a break value: [-7, 2, -3] sum -8, mean -2 (not -3); i64 [5, 6] -> 5.
// f32 [1,2] mean 1.5. checks 4 -> 4
struct Stats<T: Numeric, N> { v: Tensor<T, [N]> }
impl<T: Numeric, N> Stats<T, N> {
    func avg(&self) -> T { self.v.mean() }
    func total(&self) -> T { self.v.sum() }
}

func main() -> i32 {
    val a = Stats { v: Tensor::<i32, [3]>::zeros() + 0 }
    val sv: Tensor<i32, [3]> = [-7, 2, -3]
    val s = Stats { v: sv }
    val lv: Tensor<i64, [2]> = [5, 6]
    val l = Stats { v: lv }
    val fv: Tensor<f32, [2]> = [1.0, 2.0]
    val f = Stats { v: fv }
    mut n = 0
    if s.avg() == -2 && s.avg() == s.total() / 3 { n += 1 }
    val m = match n { 1 => l.avg(), _ => 0 }
    if m == 5 { n += 1 }
    val b = loop { break f.avg() }
    if b == 1.5f32 { n += 1 }
    if a.avg() == 0 { n += 1 }
    n
}
"##,
        )],
        exit: 4,
        device: false,
    });
}
