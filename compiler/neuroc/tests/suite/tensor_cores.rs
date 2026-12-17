// Half-precision and FP8 tensors on an NVIDIA GPU: every operation over them has a device form
// on every chip, and `@` runs on the tensor cores (`mma.sync`) where the chip named by
// `--gpu-arch` has them, `f16` / `bf16` from sm_80 and FP8 from sm_89, accumulating in `f32`.
//
// Kernels compile on any Linux machine, so the tests that look for `mma.sync` in the binary run
// in CI. Running needs a GPU at or above the chip compiled for; a machine without one stops at
// the runtime's own diagnostic, and those tests return there.

// Helpers serve tests gated to Linux or Unix, so other targets see them unused.
#![cfg_attr(not(target_os = "linux"), allow(dead_code, unused_imports))]

use std::{
    path::PathBuf,
    process::{Command, Output},
};

use crate::compile_harness::{CompileTest, neuroc_path};

const NO_GPU: &str = " needs an NVIDIA GPU, and none is usable: ";

/// The driver refuses PTX built for a newer chip than the one it runs on.
const CHIP_TOO_OLD: &str = "cuModuleLoadData failed";

fn compile_for(test: &CompileTest, name: &str, source: &str, chip: &str) -> PathBuf {
    let path = test.write_source(&format!("{chip}_{name}"), source);
    let exe = path.with_extension("");
    let output = Command::new(neuroc_path())
        .args(["compile", "--gpu-arch", chip, "-o"])
        .arg(&exe)
        .arg(&path)
        .output()
        .expect("neuroc runs");
    assert!(output.status.success(), "{chip}: {output:?}");
    exe
}

fn mma_instructions(exe: &PathBuf, shape: &str) -> usize {
    let bytes = std::fs::read(exe).expect("the binary reads");
    let needle = format!("mma.sync.aligned.{shape}");
    bytes
        .windows(needle.len())
        .filter(|window| *window == needle.as_bytes())
        .count()
}

/// Whether the run stopped before `main` because no GPU, or none new enough, is usable.
fn unrunnable(output: &Output) -> bool {
    let stderr = String::from_utf8_lossy(&output.stderr);
    (stderr.starts_with("panic: `") && stderr.contains(NO_GPU)) || stderr.contains(CHIP_TOO_OLD)
}

fn assert_ran(output: &Output, stdout: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "stderr: {stderr}");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n"),
        stdout
    );
}

/// Products of integer-valued operands, whose sums are exact in any order, so the tensor
/// cores' answer is the host's bit for bit: a batched `bf16` product against a shared right
/// operand, one whose batch axes each stretch, an FP8 product of the two formats, and an `f16`
/// one over a run-time row count that is empty, one row and past a tile. Every extent leaves a
/// partial tile.
const PRODUCTS: &str = r#"
@gpu
func batched(a: &Tensor<bf16, [3, 33, 70]>, b: &Tensor<bf16, [70, 17]>) -> Tensor<bf16, [3, 33, 17]> {
    a @ b
}

@gpu
func stretched(a: &Tensor<bf16, [2, 1, 9, 20]>, b: &Tensor<bf16, [1, 4, 20, 5]>) -> Tensor<bf16, [2, 4, 9, 5]> {
    a @ b
}

func project(x: &Tensor<f16, [?B, 37]>, w: &Tensor<f16, [37, 130]>) -> Tensor<f16, [?B, 130]> {
    x @ w
}

func rows(n: u64) -> Tensor<f16, [?, 37]> {
    mut x = Tensor::<f32, [?, 37]>::zeros(dims: [n])
    mut i: u64 = 0
    while i < n * 37 {
        x[i / 37, i % 37] = ((i * 7) % 5) as f32 - 2.0f32
        i += 1
    }
    x.cast::<f16>()
}

func main() -> i32 {
    mut a: Tensor<f32, [3, 33, 70]> = Tensor::zeros()
    mut i = 0
    while i < 3 * 33 * 70 {
        a[i / 2310, (i / 70) % 33, i % 70] = ((i * 7) % 13) as f32 - 6.0f32
        i += 1
    }
    mut b: Tensor<f32, [70, 17]> = Tensor::zeros()
    i = 0
    while i < 70 * 17 {
        b[i / 17, i % 17] = ((i * 5) % 11) as f32 - 5.0f32
        i += 1
    }
    val ab = a.cast::<bf16>()
    val bb = b.cast::<bf16>()
    val host = (&ab @ &bb).cast::<f32>()
    val device = batched(&ab, &bb).cast::<f32>()
    mut wrong = 0
    i = 0
    while i < 3 * 33 * 17 {
        if host[i / 561, (i / 17) % 33, i % 17] != device[i / 561, (i / 17) % 33, i % 17] { wrong += 1 }
        i += 1
    }

    mut c: Tensor<f32, [2, 1, 9, 20]> = Tensor::zeros()
    i = 0
    while i < 360 {
        c[i / 180, 0, (i / 20) % 9, i % 20] = ((i * 3) % 7) as f32 - 3.0f32
        i += 1
    }
    mut d: Tensor<f32, [1, 4, 20, 5]> = Tensor::zeros()
    i = 0
    while i < 400 {
        d[0, i / 100, (i / 5) % 20, i % 5] = ((i * 11) % 9) as f32 - 4.0f32
        i += 1
    }
    val cb = c.cast::<bf16>()
    val db = d.cast::<bf16>()
    val h2 = (&cb @ &db).cast::<f32>()
    val d2 = stretched(&cb, &db).cast::<f32>()
    i = 0
    while i < 360 {
        if h2[i / 180, (i / 45) % 4, (i / 5) % 9, i % 5] != d2[i / 180, (i / 45) % 4, (i / 5) % 9, i % 5] { wrong += 1 }
        i += 1
    }

    mut e: Tensor<f32, [40, 100]> = Tensor::zeros()
    i = 0
    while i < 4000 {
        e[i / 100, i % 100] = (((i * 13) % 17) as f32 - 8.0f32) * 0.25f32
        i += 1
    }
    mut f: Tensor<f32, [100, 30]> = Tensor::zeros()
    i = 0
    while i < 3000 {
        f[i / 30, i % 30] = (((i * 7) % 9) as f32 - 4.0f32) * 0.5f32
        i += 1
    }
    val e8 = e.cast::<f8e4m3>()
    val f8 = f.cast::<f8e5m2>()
    val h3 = &e8 @ &f8
    val d3 = (e8.to(Device::GPU(0)) @ f8.to(Device::GPU(0))).to(Device::CPU)
    i = 0
    while i < 1200 {
        if h3[i / 30, i % 30] != d3[i / 30, i % 30] { wrong += 1 }
        i += 1
    }

    mut w32: Tensor<f32, [37, 130]> = Tensor::zeros()
    i = 0
    while i < 37 * 130 {
        w32[i / 130, i % 130] = ((i * 3) % 11) as f32 - 5.0f32
        i += 1
    }
    val w = w32.cast::<f16>()
    val gw = w.clone().to(Device::GPU(0))
    for n in [0u64, 1u64, 65u64] {
        val x: Tensor<f16, [?B, 37]> = rows(n)
        val on_host = project(&x, &w).cast::<f32>()
        val on_device = project(&x.to(Device::GPU(0)), &gw).to(Device::CPU).cast::<f32>()
        mut j: u64 = 0
        while j < n * 130 {
            if on_host[j / 130, j % 130] != on_device[j / 130, j % 130] { wrong += 1 }
            j += 1
        }
    }
    println("{device[1, 2, 3]} {d2[1, 3, 8, 4]} {d3[5, 7]} {wrong}")
    return 0
}
"#;

const PRODUCTS_OUT: &str = "-99.0 -6.0 -1.5 0\n";

#[cfg(target_os = "linux")]
#[test]
fn half_and_fp8_products_take_the_tensor_cores_the_chip_has() {
    let test = CompileTest::new();
    // Below sm_80 every product is the `f32` loop; sm_80 multiplies halves on the tensor
    // cores and FP8 in that loop; sm_89 multiplies both there.
    for (chip, half, fp8) in [
        ("sm_60", false, false),
        ("sm_80", true, false),
        ("sm_89", true, true),
    ] {
        let exe = compile_for(&test, "products.nr", PRODUCTS, chip);
        assert_eq!(mma_instructions(&exe, "m16n8k16") > 0, half, "{chip}");
        assert_eq!(mma_instructions(&exe, "m16n8k32") > 0, fp8, "{chip}");
        let output = Command::new(&exe).output().expect("the program starts");
        if unrunnable(&output) {
            continue;
        }
        assert_ran(&output, PRODUCTS_OUT);
    }
}

/// One `f16` product, written seven ways (an `if` arm on device operands, since a `@gpu` body
/// is straight-line), on the host, on the `f32` loop (sm_60) and on the
/// tensor cores (sm_80). `a` is all ones and `b[k, j]` is `j % 8`, so `c[i, j] = 40 * (j % 8)`
/// and the 70 x 90 result sums to 70 * 40 * 309 = 865200; every term is exact in `f16`.
const FORMS: &str = r#"
@gpu
func tail(a: &Tensor<f16, [70, 40]>, b: &Tensor<f16, [40, 90]>) -> Tensor<f16, [70, 90]> {
    a @ b
}

@gpu
func bound(a: &Tensor<f16, [70, 40]>, b: &Tensor<f16, [40, 90]>) -> Tensor<f16, [70, 90]> {
    val p = a @ b
    p
}

@gpu
func fused(a: &Tensor<f16, [70, 40]>, b: &Tensor<f16, [40, 90]>, z: &Tensor<f16, [70, 90]>) -> Tensor<f16, [70, 90]> {
    a @ b + z
}

func generic<M, K, N>(a: &Tensor<f16, [M, K]>, b: &Tensor<f16, [K, N]>) -> Tensor<f16, [M, N]> {
    a @ b
}

func sums_once() -> bool {
    true
}

func total(t: Tensor<f16, [70, 90]>) -> f32 {
    t.to(Device::CPU).cast::<f32>().sum()
}

func main() -> i32 {
    val a: Tensor<f16, [70, 40]> = Tensor::ones()
    mut b32: Tensor<f32, [40, 90]> = Tensor::zeros()
    mut i = 0
    while i < 3600 {
        b32[i / 90, i % 90] = ((i % 90) % 8) as f32
        i += 1
    }
    val b = b32.cast::<f16>()
    val z: Tensor<f16, [70, 90]> = Tensor::zeros()
    val ga = a.clone().to(Device::GPU(0))
    val gb = b.clone().to(Device::GPU(0))
    val sums = [
        total(&a @ &b),
        total(tail(&a, &b)),
        total(bound(&a, &b)),
        total(if sums_once() { &ga @ &gb } else { (&ga @ &gb) + (&ga @ &gb) }),
        total(fused(&a, &b, &z)),
        total(generic(&ga, &gb)),
        total(&ga @ &gb),
    ]
    mut wrong = 0
    for s in sums {
        if s != 865200.0f32 { wrong += 1 }
    }
    println("{sums[0]} {wrong}")
    return wrong
}
"#;

#[cfg(target_os = "linux")]
#[test]
fn a_half_product_agrees_across_equivalent_forms_on_every_path() {
    let test = CompileTest::new();
    for chip in ["sm_60", "sm_80"] {
        let exe = compile_for(&test, "forms.nr", FORMS, chip);
        let output = Command::new(&exe).output().expect("the program starts");
        if unrunnable(&output) {
            continue;
        }
        assert_ran(&output, "865200.0 0\n");
    }
}

/// LIM-198: a half-precision tensor computes on the device on the default chip, with the host's
/// bits. Conversions from `f32` sweep both formats' ties, subnormals, overflow, infinities and
/// NaN; `bf16` arithmetic, which sm_60 has no instructions for, is emulated with the same
/// rounding.
#[cfg(target_os = "linux")]
#[test]
fn half_tensors_compute_on_the_device_with_the_host_bits() {
    let source = r#"
func differ(a: &Tensor<f32, [1024]>, b: &Tensor<f32, [1024]>) -> i32 {
    mut wrong = 0
    mut i = 0
    while i < 1024 {
        if !(a[i].is_nan() && b[i].is_nan()) && a[i] != b[i] { wrong += 1 }
        i += 1
    }
    wrong
}

func main() -> i32 {
    mut v: Tensor<f32, [1024]> = Tensor::zeros()
    mut w: Tensor<f32, [1024]> = Tensor::zeros()
    mut i = 0
    mut scale = 1.0f32 / 1099511627776.0f32 / 1099511627776.0f32 / 1099511627776.0f32 / 1048576.0f32
    while i < 1000 {
        val tie = match i % 4 { 0 => 0.0f32, 1 => 1.0f32 / 512.0f32, 2 => 1.0f32 / 4096.0f32, _ => 3.0f32 / 2048.0f32 }
        mut x = scale * (1.0f32 + ((i % 40) as f32) / 256.0f32 + tie)
        if i % 3 == 1 { x = -x }
        v[i] = x
        w[i] = scale * 0.75f32 + ((i % 7) as f32) - 3.5f32
        if i % 40 == 39 { scale = scale * 4.0f32 }
        i += 1
    }
    val zero = 0.0f32
    v[1000] = zero / zero
    v[1001] = 1.0f32 / zero
    v[1002] = -1.0f32 / zero
    v[1003] = -zero
    v[1004] = 65504.0f32
    v[1005] = 65520.0f32
    v[1006] = 3.3895314e38f32
    v[1007] = 3.4e38f32
    v[1008] = 1.0f32 / 16777216.0f32
    v[1009] = 1.0f32 / 33554432.0f32
    val hb = v.clone().cast::<bf16>().cast::<f32>()
    val db = v.clone().to(Device::GPU(0)).cast::<bf16>().cast::<f32>().to(Device::CPU)
    val hh = v.clone().cast::<f16>().cast::<f32>()
    val dh = v.clone().to(Device::GPU(0)).cast::<f16>().cast::<f32>().to(Device::CPU)
    val b = v.cast::<bf16>()
    val c = w.cast::<bf16>()
    val host = ((&b * &c) + (&b / &c) - &c).cast::<f32>()
    val gb = b.to(Device::GPU(0))
    val gc = c.to(Device::GPU(0))
    val device = ((&gb * &gc) + (&gb / &gc) - &gc).cast::<f32>().to(Device::CPU)
    println("{differ(&hb, &db)} {differ(&hh, &dh)} {differ(&host, &device)}")
    return 0
}
"#;
    let test = CompileTest::new();
    let exe = compile_for(&test, "half_device.nr", source, "sm_60");
    let output = Command::new(&exe).output().expect("the program starts");
    if unrunnable(&output) {
        return;
    }
    assert_ran(&output, "0 0 0\n");
}
