// Device code: a `@kernel` body or a device traversal runs the language's per-element
// constructs (function calls, aggregates, `match`, `val ... else`, halves), a kernel passes its
// `KernelOut` to another kernel, and a `@gpu` body computes rank-0 tensors and regrouping
// reshapes on the GPU.
//
// Only a Linux neuroc compiles device code, and only a machine with an NVIDIA GPU runs it, so
// a run test returns early where no GPU is usable.

#[cfg(target_os = "linux")]
use crate::compile_harness::CompileTest;
#[cfg(target_os = "linux")]
use crate::kernel_attribute::run_at;

/// Declarations the equivalent-forms body calls, on the device and on the host alike.
#[cfg(target_os = "linux")]
const ITEMS: &str = r#"
struct Acc { k: i64 }
impl Acc {
    func new(n: i32) -> Acc { Acc { k: n as i64 } }
    func eval(&self) -> i64 { poly(self.k) }
    func bump(&mut self) { self.k += 1 }
}
enum Shape { Line(i64), Pair(i64, i64), Empty }
func poly(x: i64) -> i64 { x * x * 3 - x * 7 + 11 }
func id<T>(v: T) -> T { v }
func split(n: i32) -> Shape {
    if n < 0 { Shape::Empty } else if n % 2 == 0 { Shape::Line(n as i64) } else { Shape::Pair(n as i64, 1) }
}
func first(n: i32) -> Option<i64> { if n > 2 { Some(n as i64) } else { None } }
func doubled_first(n: i32) -> i64 {
    val Some(q) = first(n) else { return -3 }
    q * 2
}
"#;

/// One computation of `acc` from `n` in five equivalent forms (a free function, a method, a
/// closure calling the function, a generic, a tuple `match`), which must agree, then more
/// constructs folded in: a mutated struct local, an enum `match`, an array walked plain and
/// enumerated, a tuple, an `f16`, `checked_mul` and a function with `val ... else`.
#[cfg(target_os = "linux")]
const BODY: &str = r#"val x = n as i64
val a1 = poly(x)
val a2 = Acc::new(n).eval()
val f = |v: i64| poly(v)
val a3 = f(x)
val a4 = id(poly(id(x)))
val a5 = match (x, poly(x)) { (_, p) => p }
mut acc: i64 = a1
if a2 != a1 || a3 != a1 || a4 != a1 || a5 != a1 { acc = 1000000000000 }
mut m = Acc::new(n)
m.bump()
acc += m.k
acc += match split(n) { Shape::Line(v) => v * 100, Shape::Pair(a, b) => a * 10 + b, Shape::Empty => -5 }
val arr = [x, x + 1, x + 2]
for (j, v) in arr.enumerate() { acc += v * (j as i64) }
for v in arr { acc -= v }
val t: (i64, f32) = (x, 0.5)
acc += (t.1 * 4.0) as i64 + t.0
val h: f16 = 1.5
acc += ((h * h) as f32 * 4.0) as i64
acc += match n.checked_mul(1000000000) { Some(v) => v as i64, None => 7 }
acc += doubled_first(n)
"#;

/// The kernel computing `BODY` per element beside the host function computing it per value,
/// the program failing at the first element where they differ.
#[cfg(target_os = "linux")]
fn kernel_against_host() -> String {
    let indent = |by: &str| {
        BODY.lines()
            .map(|line| format!("{by}{line}\n"))
            .collect::<String>()
    };
    format!(
        "{ITEMS}@kernel(threads: [8])\nfunc k(a: Tensor<i32, [24]>, out: KernelOut<Tensor<i64, [24]>>) {{\n    val i = thread_id.x\n    if i < 24 {{\n        val n = a[i]\n{}        unsafe {{ out[i] = acc }}\n    }}\n}}\nfunc host(n: i32) -> i64 {{\n{}    acc\n}}\nfunc main() -> i32 {{\n    mut a: Tensor<i32, [24]> = Tensor::zeros()\n    for j in 0..24 {{ a[j] = j as i32 - 4 }}\n    mut r: Tensor<i64, [24]> = Tensor::zeros()\n    k(a, &mut r)\n    for j in 0..24 {{\n        if r[j] != host(j as i32 - 4) {{ return 1 }}\n        if r[j] >= 900000000000 {{ return 2 }}\n    }}\n    println(\"ok\")\n    0\n}}\n",
        indent("        "),
        indent("    "),
    )
}

/// Runs `source` on both tiers and expects exit 0 with `stdout`.
#[cfg(target_os = "linux")]
fn assert_runs(name: &str, source: &str, stdout: &str) {
    let test = CompileTest::new();
    for level in ["0", "2"] {
        let Some(output) = run_at(&test, name, source, level) else {
            return;
        };
        assert_eq!(
            (
                output.status.code(),
                String::from_utf8_lossy(&output.stdout).as_ref()
            ),
            (Some(0), stdout),
            "-O{level}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn a_kernel_body_runs_device_functions_and_aggregates_as_the_host_does() {
    assert_runs("device_forms.nr", &kernel_against_host(), "ok\n");
}

/// A `partition` slice is walked, narrowed with `.slice`, bound to a local and passed to
/// device functions; a grid position is a value anywhere one goes.
#[cfg(target_os = "linux")]
#[test]
fn a_kernel_body_passes_slices_and_grid_positions_as_values() {
    let source = r#"
func total(s: &[f32]) -> f32 {
    mut t = 0.0f32
    for x in s { t += *x }
    t
}
func double(s: &mut [f32]) {
    for i in 0u64..s.len() { s[i] = s[i] * 2.0 }
}
func first_two(s: &[f32]) -> f32 { s[0] + s[1] }
@kernel(threads: [2])
func k(a: Tensor<f32, [8]>, grid: KernelOut<Tensor<f32, [2]>>, out: KernelOut<Tensor<f32, [8]>>) {
    out.partition(|base, slice| {
        for i in 0u64..slice.len() { slice[i] = a.flat(base + i) }
        val two = first_two(slice.slice(1..3))
        double(slice)
        val v = slice
        v[3] = total(v) + two
    })
}
@kernel(threads: [4])
func g(out: KernelOut<Tensor<u64, [8]>>) {
    mut t = thread_id
    val c = if t.x % 2 == 0 { thread_id } else { block_id }
    val p = (thread_id, block_id)
    t = block_id
    val i = p.0.x
    if i < 8 {
        unsafe { out[i] = c.x * 10 + t.x + p.1.x * 100 }
    }
}
func main() -> i32 {
    val a: Tensor<f32, [8]> = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    mut grid: Tensor<f32, [2]> = Tensor::zeros()
    mut o: Tensor<f32, [8]> = Tensor::zeros()
    k(a, &mut grid, &mut o)
    for i in 0..8 { print("{o[i]} ") }
    println("")
    mut q: Tensor<u64, [8]> = Tensor::zeros()
    g(&mut q)
    for i in 0..8 { print("{q[i]} ") }
    println("")
    0
}
"#;
    // The grid tensor has two elements, so each thread partitions half of `out`: doubled,
    // then its last element the doubled half's sum plus the undoubled second and third. Even
    // threads read their own position, odd ones their block's.
    assert_runs(
        "device_slices.nr",
        source,
        "2.0 4.0 6.0 25.0 10.0 12.0 14.0 65.0 \n0 0 20 0 141 111 161 111 \n",
    );
}

/// A kernel calls a device function recursively: refused at the call, by `check` too.
#[cfg(target_os = "linux")]
#[test]
fn a_recursive_device_function_is_refused_where_it_recurses() {
    let text = "func down(x: i32) -> i32 {\n    if x > 0 { down(x - 1) } else { 0 }\n}\n@kernel(threads: [4])\nfunc k(out: KernelOut<Tensor<i32, [4]>>) {\n    val i = thread_id.x\n    unsafe { out[i] = down(i as i32) }\n}\nfunc main() -> i32 { return 0 }\n";
    let error = CompileTest::new()
        .check("recursive.nr", text)
        .expect_err("a GPU thread cannot recurse");
    assert!(
        error.contains("`@kernel` function 'k' cannot lower a recursive call")
            && error.contains("recursive.nr:2:16"),
        "{error}"
    );
}

/// Tensor arithmetic in a kernel body would run whole in every thread: refused at the
/// operation, naming why.
#[cfg(target_os = "linux")]
#[test]
fn a_whole_tensor_operation_in_a_kernel_is_refused_where_it_is() {
    let text = "@kernel(threads: [4])\nfunc k(a: Tensor<f32, [4]>, out: KernelOut<Tensor<f32, [4]>>) {\n    val c = &a + &a\n    val i = thread_id.x\n    if i < 4 { unsafe { out[i] = a[i] } }\n}\nfunc main() -> i32 { return 0 }\n";
    let error = CompileTest::new()
        .check("whole.nr", text)
        .expect_err("every thread would run the whole sum");
    assert!(
        error.contains("cannot lower a whole-tensor operation (every thread would run all of it)")
            && error.contains("whole.nr:3:13"),
        "{error}"
    );
}

/// A kernel hands its `KernelOut` to another kernel, which runs in the caller's threads.
#[cfg(target_os = "linux")]
#[test]
fn a_kernel_passes_its_output_to_a_kernel_callee() {
    let source = r#"
@kernel(threads: [4])
func fill(a: Tensor<f32, [8]>, out: KernelOut<Tensor<f32, [8]>>) {
    val i = thread_id.x
    if i < 8 {
        unsafe { out[i] = a[i] * 10.0 }
    }
}
@kernel(threads: [4])
func outer(a: Tensor<f32, [8]>, out: KernelOut<Tensor<f32, [8]>>) {
    fill(a, out)
}
func main() -> i32 {
    val a: Tensor<f32, [8]> = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    mut o: Tensor<f32, [8]> = Tensor::zeros()
    outer(a, &mut o)
    println("{o[0]} {o[7]}")
    0
}
"#;
    assert_runs("kernel_out_callee.nr", source, "10.0 80.0\n");
}

/// A traversal on a device tensor runs a function passed by name, a closure calling one, and
/// closures capturing a struct, a tuple and a device tensor on the GPU, with no warning.
#[cfg(target_os = "linux")]
#[test]
fn a_device_traversal_runs_functions_and_captures_on_the_gpu() {
    let source = r#"
struct P { a: f32, b: f32 }
func dbl(x: f32) -> f32 { x * 2.0 }
func add(x: f32, y: f32) -> f32 { x + y }
func main() -> i32 {
    val h: Tensor<f32, [4]> = [1.0, 2.0, 3.0, 4.0]
    val g = h.to(Device::GPU(0))
    val r1 = g.map(dbl).to(Device::CPU)
    val r2 = g.map(|x: f32| dbl(x) + 1.0).to(Device::CPU)
    val p = P { a: 3.0, b: 0.5 }
    val r3 = g.map(|x: f32| x * p.a + p.b).to(Device::CPU)
    val t: (f32, f32) = (2.0, 10.0)
    val r4 = g.map(|x: f32| x * t.0 + t.1).to(Device::CPU)
    val w: Tensor<f32, [4]> = [10.0, 20.0, 30.0, 40.0]
    val wg = w.to(Device::GPU(0))
    val r5 = g.map(|x: f32| x + wg[1]).to(Device::CPU)
    val s = g.reduce(0.0, add)
    val r6 = g.zip(&g, add).to(Device::CPU)
    println("{r1[3]} {r2[3]} {r3[3]} {r4[3]} {r5[3]} {s} {r6[3]}")
    0
}
"#;
    let test = CompileTest::new();
    let path = test.write_source("traversals.nr", source);
    let built = std::process::Command::new(env!("CARGO_BIN_EXE_neuroc"))
        .args(["compile", "-o"])
        .arg(path.with_extension(""))
        .arg(&path)
        .output()
        .expect("neuroc runs");
    assert!(built.status.success(), "{built:?}");
    let warned = String::from_utf8_lossy(&built.stderr);
    assert!(
        !warned.contains("warning"),
        "every traversal has a GPU form: {warned}"
    );
    assert_runs("traversals.nr", source, "8.0 9.0 12.5 18.0 24.0 10.0 8.0\n");
}

/// BUG-173: a function passed through a local is a value only the run time knows, so its
/// traversal copies the device operand to the host, runs there with a compile warning, and
/// hands its result back on the operand's GPU.
#[cfg(target_os = "linux")]
#[test]
fn regression_bug_173_a_traversal_through_a_local_runs_on_the_host() {
    let source = r#"
func main() -> i32 {
    val h: Tensor<f32, [4]> = [1.0, 2.0, 3.0, 4.0]
    val g = h.to(Device::GPU(0))
    val f = |x: f32| x * 2.0
    val add = |a: f32, b: f32| a + b
    val r = g.map(f)
    val again = r.map(f)
    val z = g.zip(&again, add)
    val s = g.reduce(1.0, add)
    val back = z.to(Device::CPU)
    println("{back[3]} {s}")
    0
}
"#;
    let test = CompileTest::new();
    let path = test.write_source("through_local.nr", source);
    let built = std::process::Command::new(env!("CARGO_BIN_EXE_neuroc"))
        .args(["compile", "-o"])
        .arg(path.with_extension(""))
        .arg(&path)
        .output()
        .expect("neuroc runs");
    assert!(built.status.success(), "{built:?}");
    let warned = String::from_utf8_lossy(&built.stderr);
    assert!(
        warned.contains("warning: this traversal's function has no GPU form")
            && warned.contains("through_local.nr:7:13"),
        "{warned}"
    );
    assert_runs("through_local.nr", source, "20.0 11.0\n");
}

/// A closure handed to a traversal with a device form is released after the call: the
/// program shows no leak under AddressSanitizer.
#[cfg(target_os = "linux")]
#[test]
fn regression_a_traversal_closure_is_released_after_the_call() {
    let Some(asan) = crate::compile_harness::libasan_path() else {
        return;
    };
    let source = r#"
func main() -> i32 {
    val h: Tensor<f32, [4]> = [1.0, 2.0, 3.0, 4.0]
    val k = 3.0f32
    val r = h.map(|x: f32| x + k)
    val g = r.to(Device::GPU(0))
    println("{g.to(Device::CPU)[3]}")
    0
}
"#;
    let test = CompileTest::new();
    let path = test.write_source("closure_release.nr", source);
    let exe = test.compile(&path).expect("compiles");
    let suppressions = test.write_source("lsan.supp", "leak:libcuda.so\n");
    let output = std::process::Command::new(&exe)
        .env("LD_PRELOAD", asan)
        .env("ASAN_OPTIONS", "detect_leaks=1:protect_shadow_gap=0")
        .env(
            "LSAN_OPTIONS",
            format!("suppressions={}", suppressions.display()),
        )
        .output()
        .expect("the program starts");
    let stderr = String::from_utf8_lossy(&output.stderr);
    if stderr.contains("none is usable") || stderr.contains("LeakSanitizer has encountered") {
        return;
    }
    assert_eq!(String::from_utf8_lossy(&output.stdout), "7.0\n", "{stderr}");
    assert!(!stderr.contains("ERROR: "), "{stderr}");
}

/// A `@gpu` body with rank-0 tensors runs their operations in one GPU thread, and one that
/// regroups a reshape reads each element at its row-major position.
#[cfg(target_os = "linux")]
#[test]
fn a_gpu_body_computes_rank_zero_tensors_and_regrouping_reshapes() {
    let source = r#"
@gpu
func scale(a: Tensor<f32, []>, b: Tensor<f32, []>) -> Tensor<f32, []> {
    a * b + 1.0
}
@gpu
func times(a: Tensor<f32, []>, v: Tensor<f32, [4]>) -> Tensor<f32, [4]> {
    v * a
}
@gpu
func total(v: Tensor<f32, [4]>) -> Tensor<f32, []> {
    v.sum(0)
}
@gpu
func regroup(a: Tensor<f32, [2, 3]>) -> Tensor<f32, [3, 2]> {
    (a * 2.0).reshape([3, 2])
}
@gpu
func flat(a: Tensor<f32, [2, 3]>) -> Tensor<f32, [6]> {
    a.flatten() + 1.0
}
@gpu
func mid(a: Tensor<f32, [2, 3, 4]>) -> Tensor<f32, [4, 6]> {
    a.reshape([4, 6]) * 3.0
}
func main() -> i32 {
    val s = scale(Tensor::scalar(3.0), Tensor::scalar(2.0))
    val v: Tensor<f32, [4]> = [1.0, 2.0, 3.0, 4.0]
    val t = times(Tensor::scalar(0.5), v.clone())
    println("{s.item()} {t[3]} {total(v).item()}")
    val a: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    val r = regroup(a.clone())
    val f = flat(a)
    println("{r[0, 1]} {r[1, 0]} {r[2, 1]} {f[0]} {f[5]}")
    mut c: Tensor<f32, [2, 3, 4]> = Tensor::zeros()
    for i in 0..2 { for j in 0..3 { for k in 0..4 { c[i, j, k] = (i * 12 + j * 4 + k) as f32 } } }
    val m = mid(c)
    println("{m[1, 5]} {m[3, 5]} {m[2, 1]}")
    0
}
"#;
    assert_runs(
        "rank_zero_and_regroup.nr",
        source,
        "7.0 2.0 10.0\n4.0 6.0 12.0 2.0 7.0\n33.0 69.0 39.0\n",
    );
}

/// The shape of what the device code lowers to: an inlined device function leaves no call
/// and no local-memory frame in the kernel, and a rank-0 `@gpu` body is a kernel launch.
#[cfg(target_os = "linux")]
#[test]
fn device_functions_inline_into_the_kernel_without_a_frame() {
    let source = r#"
func relu(x: f32) -> f32 { if x > 0.0 { x } else { 0.0 } }
func shifted(x: f32, by: f32) -> f32 { relu(x - by) }
@kernel(threads: [64])
func k(a: Tensor<f32, [64]>, out: KernelOut<Tensor<f32, [64]>>) {
    val i = thread_id.x
    if i < 64 {
        unsafe { out[i] = shifted(a[i], 3.0) }
    }
}
@gpu
func scale(a: Tensor<f32, []>, b: Tensor<f32, []>) -> Tensor<f32, []> {
    a * b
}
func main() -> i32 { 0 }
"#;
    let test = CompileTest::new();
    let path = test.write_source("inlined.nr", source);
    let ir_path = path.with_extension("ll");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_neuroc"))
        .args(["compile", "-O", "2", "--emit", "llvm-ir", "-o"])
        .arg(&ir_path)
        .arg(&path)
        .output()
        .expect("neuroc should start");
    assert!(output.status.success(), "{output:?}");
    let ir = std::fs::read_to_string(&ir_path).expect("the IR is written");
    assert!(
        ir.contains(".entry __neuro_gpu_scale_kernel"),
        "the rank-0 body launches"
    );
    assert!(
        !ir.contains("__local_depot"),
        "a device function took a frame"
    );
    assert!(!ir.contains("call.uni"), "a device function stayed a call");
}
