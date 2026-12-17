// End-to-end tests for the FP8 storage formats `f8e4m3` and `f8e5m2`.
//
// FP8 is a storage format: a value binds, copies, compares with `==` / `!=` and converts
// with `as`, and a tensor of it moves, reshapes, indexes, crosses devices and contracts
// through `@` / `einsum` into an `f32` tensor. Every other operation is refused with a
// hint naming the conversion. A conversion into FP8 rounds once, to nearest with ties to
// even; `f8e4m3` saturates at 448 and `f8e5m2` overflows to infinity.

// Helpers serve tests gated to Linux or Unix, so other targets see them unused.
#![cfg_attr(not(target_os = "linux"), allow(dead_code, unused_imports))]

use std::process::{Command, Output};

use crate::compile_harness::{CompileTest, assert_check_error, stdout_of};

#[test]
fn scalars_bind_copy_compare_and_convert() {
    let source = r#"
func main() -> i32 {
    val a: f8e4m3 = 1.5
    val b: f8e4m3 = -0.3
    val c = a
    val e: f8e5m2 = 3.0
    println("{a as f32} {b as f32} {c as f32} {e as f64}")
    println("{(17 as f8e4m3) as i32} {(-7 as f8e5m2) as i64} {(200 as f8e4m3) as u8}")
    println("{a == c} {a != b} {0.0 as f8e4m3 == -0.0 as f8e4m3}")
    val nan = 0.0 / 0.0
    val n8 = nan as f8e4m3
    val n5 = nan as f8e5m2
    println("{n8 == n8} {n5 != n5} {(n8 as f32).is_nan()} {(n5 as f8e4m3 as f64).is_nan()}")
    return 0
}
"#;
    assert_eq!(
        stdout_of("fp8_scalars.nr", source),
        "1.5 -0.3125 1.5 3.0\n16 -7 192\ntrue true true\nfalse false true true\n"
    );
}

/// Each value sits on or next to a rounding boundary, so every one has a single right
/// answer: ties go to the even neighbour (464 to 448, so it is still a valid `f8e4m3`
/// literal), subnormals round like normals, `f8e4m3` saturates and `f8e5m2` overflows. `1.0625000000009095` is just above the tie between
/// 1.0 and 1.125: rounded through `f32` first it would land on the tie and go to 1.0.
#[test]
fn conversion_rounds_once_to_nearest_even() {
    let source = r#"
func main() -> i32 {
    val tie_low: f8e4m3 = 1.0625
    val tie_high: f8e4m3 = 1.1875
    val tie_top: f8e4m3 = 464.0
    val above = 1.0625000000009095
    val inf = 1.0 / 0.0
    println("{tie_low as f32} {tie_high as f32} {tie_top as f32} {(above as f8e4m3) as f32} {(above as f32 as f8e4m3) as f32}")
    println("{(0.0029296875 as f8e4m3) as f32} {(0.0009765625 as f8e4m3) as f32} {(inf as f8e4m3) as f32} {(-inf as f8e4m3) as f32} {(464.0 as f8e4m3) as f32}")
    println("{(60000.0 as f8e5m2) as f32} {(61440.0 as f8e5m2) as f32} {(-inf as f8e5m2) as f64} {(0.0000152587890625 as f8e5m2) as f32}")
    println("{((300.0 as f8e4m3) as f8e5m2) as f32} {(57344.0 as f8e5m2) as f8e4m3 as f32}")
    val wide: Tensor<f64, [2]> = [1.0625000000009095, 1000.0]
    val narrow = wide.cast::<f8e4m3>()
    println("{narrow[0] as f32} {narrow[1] as f32}")
    return 0
}
"#;
    assert_eq!(
        stdout_of("fp8_rounding.nr", source),
        "1.0 1.25 448.0 1.125 1.0\n\
         0.00390625 0.0 448.0 -448.0 448.0\n\
         57344.0 inf -inf 1.5258789e-05\n\
         256.0 448.0\n\
         1.125 448.0\n"
    );
}

/// The tensor `.cast` (MLIR) and the scalar `as` (LLVM) are two implementations of one
/// conversion. Both directions are compared over every exponent from far below the
/// subnormals to far past the largest finite value, 64 mantissa steps each, both signs,
/// plus the infinities and the zeros: a mismatch count of zero.
#[test]
fn tensor_cast_agrees_with_scalar_as_everywhere() {
    let source = r#"
func main() -> i32 {
    mut v: Tensor<f32, [4868]> = Tensor::zeros()
    mut n = 0
    mut scale = 1.0f32 / 1048576.0f32
    mut e = 0
    while e < 38 {
        mut k = 0
        while k < 64 {
            val x = scale * (1.0f32 + (k as f32) / 64.0f32)
            v[n] = x
            v[n + 1] = -x
            n += 2
            k += 1
        }
        scale = scale * 2.0f32
        e += 1
    }
    v[4864] = 1.0f32 / 0.0f32
    v[4865] = -1.0f32 / 0.0f32
    v[4866] = 0.0f32
    v[4867] = -0.0f32
    val a = v.clone().cast::<f8e4m3>()
    val b = v.clone().cast::<f8e5m2>()
    val a32 = a.clone().cast::<f32>()
    val b32 = b.clone().cast::<f32>()
    mut wrong = 0
    mut i = 0
    while i < 4868 {
        if (a[i] as f32) != (v[i] as f8e4m3) as f32 { wrong += 1 }
        if (b[i] as f32) != (v[i] as f8e5m2) as f32 { wrong += 1 }
        if a32[i] != a[i] as f32 { wrong += 1 }
        if b32[i] != b[i] as f32 { wrong += 1 }
        i += 1
    }
    return wrong
}
"#;
    assert_eq!(
        CompileTest::new()
            .compile_and_run("fp8_sweep.nr", source)
            .expect("the sweep compiles and runs"),
        0
    );
}

/// `@` on two FP8 operands of different formats, written eight ways, against the hand
/// result [[2.5, 4.25], [-2.5, -7.25]] (sum -3.0). The 1x600 product shows the sum is
/// kept in `f32`: 600 is past what `f8e4m3` holds.
#[test]
fn mixed_format_matmul_accumulates_in_f32_in_every_form() {
    let source = r#"
func tail(a: &Tensor<f8e4m3, [2, 2]>, b: &Tensor<f8e5m2, [2, 2]>) -> Tensor<f32, [2, 2]> {
    a @ b
}

func bound(a: &Tensor<f8e4m3, [2, 2]>, b: &Tensor<f8e5m2, [2, 2]>) -> Tensor<f32, [2, 2]> {
    val p = a @ b
    return p
}

func arm(a: &Tensor<f8e4m3, [2, 2]>, b: &Tensor<f8e5m2, [2, 2]>, flip: bool) -> Tensor<f32, [2, 2]> {
    if flip {
        Tensor::zeros()
    } else {
        match 1 {
            1 => a @ b,
            _ => Tensor::zeros(),
        }
    }
}

func total(p: Tensor<f32, [2, 2]>) -> f32 {
    p[0, 0] + p[0, 1] + p[1, 0] + p[1, 1]
}

func apply(f: (&Tensor<f8e4m3, [2, 2]>, &Tensor<f8e5m2, [2, 2]>) -> Tensor<f32, [2, 2]>, a: &Tensor<f8e4m3, [2, 2]>, b: &Tensor<f8e5m2, [2, 2]>) -> f32 {
    total(f(a, b))
}

func shaped<M, K, N>(a: &Tensor<f8e4m3, [M, K]>, b: &Tensor<f8e5m2, [K, N]>) -> Tensor<f32, [M, N]> {
    a @ b
}

func main() -> i32 {
    val t: Tensor<f8e4m3, [2, 2]> = [[1.0, 2.0], [3.0, -4.0]]
    val u: Tensor<f8e5m2, [2, 2]> = [[0.5, 0.25], [1.0, 2.0]]
    val by_closure = |a: &Tensor<f8e4m3, [2, 2]>, b: &Tensor<f8e5m2, [2, 2]>| a @ b
    val sums = [
        total(tail(&t, &u)),
        total(bound(&t, &u)),
        total(arm(&t, &u, false)),
        total(&t @ &u),
        apply(by_closure, &t, &u),
        total(shaped(&t, &u)),
        total(einsum("ij,jk->ik", &t, &u)),
        total(t.clone().cast::<f32>() @ u.clone().cast::<f32>()),
    ]
    mut wrong = 0
    for s in sums {
        if s != -3.0 { wrong += 1 }
    }
    val p = tail(&t, &u)
    val long = Tensor::<f8e4m3, [1, 600]>::ones() @ Tensor::<f8e5m2, [600, 1]>::ones()
    println("{p[0, 0]} {p[0, 1]} {p[1, 0]} {p[1, 1]} {long[0, 0]}")
    return wrong
}
"#;
    let test = CompileTest::new();
    let exe = test
        .compile(&test.write_source("fp8_matmul.nr", source))
        .expect("the program compiles");
    let output = Command::new(exe).output().expect("the program starts");
    assert_eq!(output.status.code(), Some(0));
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n"),
        "2.5 4.25 -2.5 -7.25 600.0\n"
    );
}

/// What an FP8 tensor takes besides arithmetic: fill constructors, a literal, a flat
/// read, a reshape, `.detach()`, `.item()` and the `.cast` both ways.
#[test]
fn tensors_fill_reshape_index_and_cast() {
    let source = r#"
func main() -> i32 {
    val z = Tensor::<f8e4m3, [3]>::zeros()
    val t: Tensor<f8e4m3, [2, 2]> = [[1.0, 2.0], [3.0, -4.0]]
    val s = t.clone().reshape([4])
    val d = t.detach()
    val one: Tensor<f8e5m2, []> = Tensor::scalar(6.0)
    println("{z[2] as f32} {d.flat(3) as f32} {s[2] as f32} {d[0, 1] as f32} {one.item() as f32}")
    val z32: Tensor<f32, [3]> = [0.1, 300.0, 1000.0]
    val q = z32.cast::<f8e4m3>().cast::<f32>()
    println("{q[0]} {q[1]} {q[2]}")
    return 0
}
"#;
    assert_eq!(
        stdout_of("fp8_tensors.nr", source),
        "0.0 -4.0 3.0 2.0 6.0\n0.1015625 288.0 448.0\n"
    );
}

const NO_GPU: &str = " needs an NVIDIA GPU, and none is usable: ";

fn without_gpu(output: &Output) -> bool {
    String::from_utf8_lossy(&output.stderr).starts_with("panic: `")
        && String::from_utf8_lossy(&output.stderr).contains(NO_GPU)
}

/// An FP8 tensor crosses to the GPU and back as its bytes, contracts there in `f32`, and
/// converts there with the host's rounding: the device sweep finds no mismatch. A
/// machine without an NVIDIA GPU stops at the transfer's own diagnostic.
#[cfg(target_os = "linux")]
#[test]
fn device_tensors_move_contract_and_convert() {
    let source = r#"
@gpu
func narrow(a: &Tensor<f32, [2]>) -> Tensor<f8e5m2, [2]> {
    a.cast::<f8e5m2>()
}

func main() -> i32 {
    val t: Tensor<f8e4m3, [2, 2]> = [[1.0, 2.0], [3.0, -4.0]]
    val u: Tensor<f8e5m2, [2, 2]> = [[0.5, 0.25], [1.0, 2.0]]
    val dt = t.to(Device::GPU(0))
    val du = u.to(Device::GPU(0))
    val p = (&dt @ &du).to(Device::CPU)
    val back = du.to(Device::CPU)
    println("{p[0, 0]} {p[0, 1]} {p[1, 0]} {p[1, 1]} {back[0, 1] as f32}")
    val z: Tensor<f32, [2]> = [0.3, 70000.0]
    val n = narrow(&z)
    println("{n[0] as f32} {n[1] as f32}")

    mut v: Tensor<f32, [512]> = Tensor::zeros()
    mut i = 0
    mut scale = 1.0f32 / 1048576.0f32
    while i < 512 {
        v[i] = scale * (1.0f32 + ((i % 16) as f32) / 16.0f32)
        if i % 16 == 15 { scale = scale * 2.0f32 }
        i += 1
    }
    val host = v.clone().cast::<f8e4m3>()
    val device = v.clone().to(Device::GPU(0)).cast::<f8e4m3>().cast::<f32>().to(Device::CPU)
    mut wrong = 0
    i = 0
    while i < 512 {
        if device[i] != host[i] as f32 { wrong += 1 }
        i += 1
    }
    return wrong
}
"#;
    let test = CompileTest::new();
    let exe = test
        .compile(&test.write_source("fp8_device.nr", source))
        .expect("the program compiles");
    let output = Command::new(exe).output().expect("the program starts");
    if without_gpu(&output) {
        return;
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "stderr: {stderr}");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n"),
        "2.5 4.25 -2.5 -7.25 0.25\n0.3125 inf\n"
    );
}

const SCALAR_HINT: &str = "an FP8 storage format: convert it with `as f32` first";
const TENSOR_HINT: &str = "an FP8 storage format: convert it with `.cast::<f32>()` first";

#[test]
fn scalar_operations_are_refused_with_the_conversion_named() {
    for (body, op) in [
        ("val b = a + a", "`+` is not defined on `f8e4m3`"),
        ("val b = a < a", "`<` is not defined on `f8e4m3`"),
        ("val b = -a", "`-` is not defined on `f8e4m3`"),
        ("val b = 3.0 * a", "`*` is not defined on `f8e4m3`"),
        ("mut b = a\n    b += a", "`+` is not defined on `f8e4m3`"),
        ("val b = a.abs()", "`.abs()` is not defined on `f8e4m3`"),
        (
            "val b = a.to_checked::<i32>()",
            "`.to_checked()` is not defined on `f8e4m3`",
        ),
        (
            "println(\"{a}\")",
            "interpolation is not defined on `f8e4m3`",
        ),
    ] {
        let source = format!(
            "func main() -> i32 {{\n    val a: f8e4m3 = 1.5\n    {body}\n    return 0\n}}\n"
        );
        assert_check_error("fp8_scalar_refused.nr", &source, op);
        assert_check_error("fp8_scalar_refused.nr", &source, SCALAR_HINT);
    }
}

#[test]
fn tensor_operations_are_refused_with_the_conversion_named() {
    for (body, op) in [
        (
            "val b = &t + &t",
            "`+` is not defined on `Tensor<f8e4m3, [2]>`",
        ),
        ("val b = -t", "`-` is not defined on `Tensor<f8e4m3, [2]>`"),
        (
            "val b = &t == &t",
            "`==` is not defined on `Tensor<f8e4m3, [2]>`",
        ),
        ("t += 1.0", "`+=` is not defined on `Tensor<f8e4m3, [2]>`"),
        (
            "val b = t.sum()",
            "`.sum()` is not defined on `Tensor<f8e4m3, [2]>`",
        ),
        (
            "val b = t.exp()",
            "`.exp()` is not defined on `Tensor<f8e4m3, [2]>`",
        ),
    ] {
        let source = format!(
            "func main() -> i32 {{\n    mut t: Tensor<f8e4m3, [2]> = [1.0, 2.0]\n    {body}\n    return 0\n}}\n"
        );
        assert_check_error("fp8_tensor_refused.nr", &source, op);
        assert_check_error("fp8_tensor_refused.nr", &source, TENSOR_HINT);
    }
}

/// A literal that rounds past the largest finite value is an error, not a silent 448 or
/// infinity; and FP8 contracts only with FP8.
#[test]
fn out_of_range_literals_and_mixed_contractions_are_refused() {
    let rounds_past = "its value rounds past the largest finite one";
    assert_check_error(
        "fp8_e4m3_literal.nr",
        "func main() -> i32 {\n    val a: f8e4m3 = 464.5\n    return 0\n}\n",
        rounds_past,
    );
    assert_check_error(
        "fp8_e5m2_literal.nr",
        "func main() -> i32 {\n    val a: Tensor<f8e5m2, [1]> = [70000.0]\n    return 0\n}\n",
        rounds_past,
    );
    let operands = "    val m: Tensor<f32, [2, 2]> = Tensor::ones()\n    val n = Tensor::<f8e4m3, [2, 2]>::ones()\n";
    assert_check_error(
        "fp8_mixed_matmul.nr",
        &format!("func main() -> i32 {{\n{operands}    val o = &m @ &n\n    return 0\n}}\n"),
        "expected &Tensor<f32, [2, 2]>, found &Tensor<f8e4m3, [2, 2]>",
    );
    assert_check_error(
        "fp8_mixed_einsum.nr",
        &format!(
            "func main() -> i32 {{\n{operands}    val o = einsum(\"ij,jk->ik\", &m, &n)\n    return 0\n}}\n"
        ),
        "or every one is FP8",
    );
}
