// `--target-cpu`: the CPU host code is compiled for. x86-64 builds default to `x86-64-v3`, a
// wider or narrower target computes the same bits, an unknown name is refused, and a binary
// built for features its CPU lacks refuses to start.

use std::process::{Command, Output};

use crate::compile_harness::{CompileTest, neuroc_path};

/// One `f32` product written four ways: as a tail expression, through `einsum` bound and
/// returned, as either arm of an `if`, transposed twice, and read through a borrowing call.
/// Every extent leaves a partial register block on every target. The expected lines were
/// computed by hand, each element summed left to right with every product and sum rounded
/// to `f32`.
const PRODUCT: &str = r#"
func operands() -> (Tensor<f32, [37, 19]>, Tensor<f32, [19, 45]>) {
    mut a: Tensor<f32, [37, 19]> = Tensor::zeros()
    mut i = 0
    while i < 37 * 19 {
        a[i / 19, i % 19] = ((i * 7) % 13) as f32 * 0.37 - 2.1
        i += 1
    }
    mut b: Tensor<f32, [19, 45]> = Tensor::zeros()
    i = 0
    while i < 19 * 45 {
        b[i / 45, i % 45] = ((i * 5) % 11) as f32 * 0.61 - 3.3
        i += 1
    }
    (a, b)
}

func tail(a: &Tensor<f32, [37, 19]>, b: &Tensor<f32, [19, 45]>) -> Tensor<f32, [37, 45]> {
    a @ b
}

func bound(a: &Tensor<f32, [37, 19]>, b: &Tensor<f32, [19, 45]>) -> Tensor<f32, [37, 45]> {
    val c = einsum("ij,jk->ik", a, b)
    return c
}

func arm(a: &Tensor<f32, [37, 19]>, b: &Tensor<f32, [19, 45]>, flip: bool) -> Tensor<f32, [37, 45]> {
    if flip { (b.t() @ a.t()).t() } else { a @ b }
}

func checksum(c: &Tensor<f32, [37, 45]>) -> f32 {
    c.sum()
}

func main() -> i32 {
    val (a, b) = operands()
    println("{checksum(&tail(&a, &b))}")
    println("{checksum(&bound(&a, &b))}")
    println("{checksum(&arm(&a, &b, false))}")
    println("{checksum(&arm(&a, &b, true))}")
    val c = tail(&a, &b)
    println("{c[36, 44]} {c[0, 0]} {c[17, 31]}")
    return 0
}
"#;

const PRODUCT_STDOUT: &str = "-953.6424560546875
-953.6424560546875
-953.6424560546875
-953.6424560546875
11.50600147247314 -38.25900268554688 -39.80320358276367
";

fn build(test: &CompileTest, name: &str, cpu: &str) -> Output {
    let path = test.write_source(&format!("{name}.nr"), PRODUCT);
    let exe = path.with_file_name(format!("{name}_{cpu}"));
    let compiled = Command::new(neuroc_path())
        .args(["compile", "-O2", "--target-cpu", cpu, "-o"])
        .arg(&exe)
        .arg(&path)
        .output()
        .expect("neuroc runs");
    assert!(compiled.status.success(), "{cpu}: {compiled:?}");
    Command::new(&exe).output().expect("the binary runs")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n")
}

#[test]
fn every_target_computes_the_same_product() {
    let test = CompileTest::new();
    let cpus: &[&str] = if cfg!(target_arch = "x86_64") {
        &["generic", "x86-64-v2", "x86-64-v3", "native"]
    } else {
        &["generic", "native"]
    };
    for cpu in cpus {
        let output = build(&test, "product", cpu);
        assert_eq!(output.status.code(), Some(0), "{cpu}: {output:?}");
        assert_eq!(stdout(&output), PRODUCT_STDOUT, "{cpu}");
    }
    // The default build, at -O0 and with no flag, agrees too.
    let path = test.write_source("default.nr", PRODUCT);
    let output = Command::new(neuroc_path())
        .args(["run"])
        .arg(&path)
        .output()
        .expect("neuroc runs");
    assert_eq!(stdout(&output), PRODUCT_STDOUT, "{output:?}");
}

#[test]
fn an_unknown_cpu_is_refused_by_name() {
    let test = CompileTest::new();
    let path = test.write_source("unknown.nr", "func main() -> i32 { 0 }\n");
    for cpu in ["pentium9", "i686", "sm_80"] {
        let output = Command::new(neuroc_path())
            .args(["compile", "--target-cpu", cpu])
            .arg(&path)
            .output()
            .expect("neuroc runs");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{cpu}: {stderr}");
        assert!(
            stderr.contains(&format!("invalid value '{cpu}' for '--target-cpu <CPU>'"))
                && stderr.contains("`generic`"),
            "{cpu}: {stderr}"
        );
    }
}

/// A binary built for AVX-512 runs where the CPU has it, and elsewhere stops before `main`
/// saying why, instead of dying on an illegal instruction.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_binary_checks_its_cpu_at_start() {
    let test = CompileTest::new();
    let output = build(&test, "wide", "x86-64-v4");
    let avx512 = std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512cd")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512vl");
    if avx512 {
        assert_eq!(output.status.code(), Some(0), "{output:?}");
        assert_eq!(stdout(&output), PRODUCT_STDOUT);
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success() && output.stdout.is_empty(),
            "{output:?}"
        );
        assert!(
            stderr.starts_with(
                "panic: this program was built for the `x86-64-v4` CPU, and this CPU lacks a feature it uses"
            ),
            "{stderr}"
        );
    }
}
