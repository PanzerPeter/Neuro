// Every contraction step is one fused multiply-add, rounded once.
//
// The operands are chosen so the fused and the unfused step disagree: with `e = 2^-13`,
// `(1 + e) * (1 - e)` is `1 - 2^-26`, which rounds to `1.0` in `f32`. After a first step of
// `1 * -1`, the fused step leaves `-2^-26` (`-e * e`, exact) where a separate multiply and
// add leave `0.0`. The `f64` case is the same with `e = 2^-27`.

use crate::compile_harness::{CompileTest, exit_code, run};

/// The host contraction in several equivalent forms, its derivative, and the operator form,
/// which rounds the product and the sum separately.
const FUSED: &str = r#"
func tail(a: &Tensor<f32, [1, 2]>, b: &Tensor<f32, [2, 1]>) -> Tensor<f32, [1, 1]> {
    a @ b
}

func bound(a: &Tensor<f32, [1, 2]>, b: &Tensor<f32, [2, 1]>) -> Tensor<f32, [1, 1]> {
    val p = a @ b
    return p
}

func generic<T: Float>(u: &Tensor<T, [2]>, v: &Tensor<T, [2]>) -> T {
    einsum("i,i->", u, v)
}

func arm(a: &Tensor<f32, [1, 2]>, b: &Tensor<f32, [2, 1]>, flag: bool) -> f32 {
    if flag {
        val p = a @ b
        p[0, 0]
    } else {
        0.0f32
    }
}

@grad(wrt: [x])
func loss(x: &mut Tensor<f32, [1, 2]>, w: &Tensor<f32, [2, 2]>, v: &Tensor<f32, [2, 1]>) -> Tensor<f32, []> {
    Tensor::scalar(((x @ w) @ v).sum())
}

func main() -> i32 {
    val e = 0.0001220703125f32
    val want = 0.0f32 - e * e
    val a: Tensor<f32, [1, 2]> = [[1.0, 1.0001220703125]]
    val b: Tensor<f32, [2, 1]> = [[-1.0], [0.9998779296875]]
    val u: Tensor<f32, [2]> = [1.0, 1.0001220703125]
    val v: Tensor<f32, [2]> = [-1.0, 0.9998779296875]
    val ones: Tensor<f32, [2]> = [1.0, 1.0]

    if tail(&a, &b)[0, 0] != want { return 1 }
    if bound(&a, &b)[0, 0] != want { return 2 }
    if generic(&u, &v) != want { return 3 }
    if arm(&a, &b, true) != want { return 4 }
    val dot: f32 = einsum("i,i->", &u, &v)
    if dot != want { return 5 }
    val three: f32 = einsum("i,i,i->", &ones, &u, &v)
    if three != want { return 6 }
    val batched = einsum("bij,bjk->bik", a.clone().reshape([1, 1, 2]), b.clone().reshape([1, 2, 1]))
    if batched[0, 0, 0] != want { return 7 }

    // `a * b + c` written with operators rounds twice.
    val x = 1.0001220703125f32
    val y = 0.9998779296875f32
    if x * y - 1.0f32 != 0.0f32 { return 8 }

    // The derivative's contraction `g @ w^T` fuses too: `g` is `[-1, 1 - e]`.
    mut p: Tensor<f32, [1, 2]> = [[0.5, 0.5]]
    val w: Tensor<f32, [2, 2]> = [[1.0, 1.0001220703125], [0.0, 0.0]]
    val l = loss(&mut p, &w, &b)
    l.backward()
    if p.grad()[0, 0] != want { return 9 }

    val f = 0.000000007450580596923828125
    val c: Tensor<f64, [1, 2]> = [[1.0, 1.000000007450580596923828125]]
    val d: Tensor<f64, [2, 1]> = [[-1.0], [0.999999992549419403076171875]]
    if (&c @ &d)[0, 0] != 0.0 - f * f { return 10 }
    if generic(&c.clone().reshape([2]), &d.clone().reshape([2])) != 0.0 - f * f { return 11 }

    // Integer contractions keep their checked multiply and add.
    val i: Tensor<i32, [1, 2]> = [[3, 4]]
    val j: Tensor<i32, [2, 1]> = [[5], [6]]
    if (&i @ &j)[0, 0] != 39 { return 12 }
    return 0
}
"#;

#[test]
fn contractions_fuse_their_multiply_add_in_every_form() {
    assert_eq!(run("contraction_fma.nr", FUSED), 0);
}

/// BUG-189: baseline x86-64 has no FMA instruction. Each `f32` step is then an exact inline
/// form rather than a call to `fmaf` per lane, and it still rounds once: the same program
/// gives the fused bits, and its IR keeps no `f32` multiply-add for LLVM to turn into a call.
#[test]
fn a_target_without_fma_still_fuses_without_a_library_call() {
    let test = CompileTest::new();
    let path = test.write_source("generic_fma.nr", FUSED);
    let exe = path.with_extension("bin");
    let ir_path = path.with_extension("ll");
    for (emit, out) in [("exe", &exe), ("llvm-ir", &ir_path)] {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_neuroc"))
            .args([
                "compile",
                "-O",
                "3",
                "--target-cpu",
                "generic",
                "--emit",
                emit,
                "-o",
            ])
            .arg(out)
            .arg(&path)
            .output()
            .expect("neuroc should start");
        assert!(output.status.success(), "{output:?}");
    }
    assert_eq!(test.run_executable(&exe), Ok(0));
    let ir = std::fs::read_to_string(&ir_path).expect("the IR is written");
    let fused_f32 = ir.lines().any(|line| {
        line.contains("@llvm.fma.f32") || (line.contains("@llvm.fma.v") && line.contains("f32("))
    });
    if cfg!(target_arch = "x86_64") {
        assert!(!fused_f32, "an f32 step is left to the library:\n{ir}");
    }
}

/// A `@gpu` contraction fuses as the host does, so the two agree bit for bit.
#[cfg(target_os = "linux")]
#[test]
fn a_gpu_contraction_fuses_as_the_host_does() {
    let source = r#"
@gpu
func product(a: &Tensor<f32, [1, 2]>, b: &Tensor<f32, [2, 1]>) -> Tensor<f32, [1, 1]> {
    a @ b
}

@gpu
func contract(a: &Tensor<f64, [1, 2]>, b: &Tensor<f64, [2, 1]>) -> Tensor<f64, [1, 1]> {
    einsum("ij,jk->ik", a, b)
}

func main() -> i32 {
    val e = 0.0001220703125f32
    val a: Tensor<f32, [1, 2]> = [[1.0, 1.0001220703125]]
    val b: Tensor<f32, [2, 1]> = [[-1.0], [0.9998779296875]]
    if product(&a, &b)[0, 0] != 0.0f32 - e * e { return 1 }
    val f = 0.000000007450580596923828125
    val c: Tensor<f64, [1, 2]> = [[1.0, 1.000000007450580596923828125]]
    val d: Tensor<f64, [2, 1]> = [[-1.0], [0.999999992549419403076171875]]
    if contract(&c, &d)[0, 0] != 0.0 - f * f { return 2 }
    return 0
}
"#;
    let test = CompileTest::new();
    let exe = test
        .compile(&test.write_source("gpu_fma.nr", source))
        .expect("a GPU contraction compiles");
    let output = std::process::Command::new(&exe)
        .output()
        .expect("the program should start");
    let stderr = String::from_utf8_lossy(&output.stderr);
    if stderr.contains("none is usable") {
        return;
    }
    assert_eq!(exit_code(output.status), Some(0), "stderr: {stderr}");
}

/// BUG-188: a `@gpu` product's register block reads the left operand down a column. That
/// strided read must unroll into one scalar load per row; left as a loop it fills a vector
/// through a dynamic index, which lives in local memory and made the kernel seven times
/// slower. No GPU is needed: the PTX is in the emitted IR, and a kernel that keeps its
/// block in registers has no local depot.
#[cfg(target_os = "linux")]
#[test]
fn a_gpu_product_keeps_its_register_block_out_of_local_memory() {
    let source = r#"
@gpu
func product(a: &Tensor<f32, [4096, 4096]>, b: &Tensor<f32, [4096, 4096]>) -> Tensor<f32, [4096, 4096]> {
    a @ b
}

func main() -> i32 {
    return 0
}
"#;
    let test = CompileTest::new();
    let path = test.write_source("gpu_product_local.nr", source);
    let ir_path = path.with_extension("ll");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_neuroc"))
        .args(["compile", "-O", "3", "--emit", "llvm-ir", "-o"])
        .arg(&ir_path)
        .arg(&path)
        .output()
        .expect("neuroc should start");
    assert!(output.status.success(), "{output:?}");
    let ir = std::fs::read_to_string(&ir_path).expect("the IR is written");
    assert!(
        ir.contains("fma.rn.f32"),
        "the product kernel carries its fused steps"
    );
    assert!(
        !ir.contains("__local_depot"),
        "the register block spilled to local memory"
    );
}
