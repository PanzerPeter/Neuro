// Element casts `.cast::<U>()`, reductions that keep their axis (`keep: true`), and the
// positions `.argmax(axis:)` / `.argmin(axis:)`, end to end on the host. The `@gpu` forms are
// in `gpu_attribute.rs` and the device-tensor forms in `device_operations.rs`.

use crate::compile_harness::{CompileTest, assert_check_error, exit_code, run, stdout_of};

/// Every element converts as the scalar `as` converts it: saturating at each end, NaN to 0,
/// signed and unsigned of one width sharing their bits. The program counts disagreements.
#[test]
fn cast_converts_each_element_as_as_does() {
    let source = r#"
func main() -> i32 {
    val nan = 0.0f64 / 0.0f64
    val inf = 1.0f64 / 0.0f64
    val v: Tensor<f64, [10]> = [nan, inf, -inf, -0.5, 3.99, 2147483648.0, -2147483649.0,
        18446744073709551616.0, 9223372036854775807.0, -9223372036854775808.0]
    val a = (&v).cast::<i32>()
    val b = (&v).cast::<u32>()
    val c = (&v).cast::<i64>()
    val d = (&v).cast::<u64>()
    val e = (&v).cast::<u8>()
    val f = (&v).cast::<i16>()
    val g = (&v).cast::<f32>()
    mut wrong = 0
    for i in 0..10u64 {
        val s = v[i]
        if a[i] != s as i32 { wrong += 1 }
        if b[i] != s as u32 { wrong += 1 }
        if c[i] != s as i64 { wrong += 1 }
        if d[i] != s as u64 { wrong += 1 }
        if e[i] != s as u8 { wrong += 1 }
        if f[i] != s as i16 { wrong += 1 }
        if i > 0 && g[i] != s as f32 { wrong += 1 }
    }
    val w: Tensor<i64, [4]> = [-1, 300, -9223372036854775808, 9223372036854775807]
    val wu8 = (&w).cast::<u8>()
    val wu64 = (&w).cast::<u64>()
    val wf = (&w).cast::<f32>()
    val wi16 = (&w).cast::<i16>()
    for i in 0..4u64 {
        val s = w[i]
        if wu8[i] != s as u8 { wrong += 1 }
        if wu64[i] != s as u64 { wrong += 1 }
        if wf[i] != s as f32 { wrong += 1 }
        if wi16[i] != s as i16 { wrong += 1 }
    }
    val u: Tensor<u32, [2]> = [4294967295, 7]
    val ui = (&u).cast::<i64>()
    val uf = (&u).cast::<f64>()
    val us = (&u).cast::<i32>()
    if ui[0] != 4294967295 || uf[0] != 4294967295.0 || us[0] != -1 { wrong += 1 }
    wrong
}
"#;
    assert_eq!(run("cast_as.nr", source), 0);
}

/// Halves convert through `f32` (so `f16` and `bf16` reach each other), a mask converts to
/// integers, and a cast consumes an owned receiver while it reads a borrowed one.
#[test]
fn cast_reaches_halves_and_masks_and_takes_its_receiver_as_an_operator_does() {
    let source = r#"
func main() -> i32 {
    val x: Tensor<f32, [4]> = [1.5, -2.75, 400.0, 0.0 / 0.0]
    val h = (&x).cast::<bf16>().cast::<f16>()
    val back = (&h).cast::<f32>()
    val whole = h.cast::<i32>()
    println("{back[0]} {back[1]} {back[2]} {whole[1]} {whole[3]}")
    val mask = &x > 0.0
    val ones = mask.cast::<u8>()
    val total = (&ones).cast::<i64>().sum()
    println("{ones[0]} {ones[1]} {ones[2]} {total}")
    val d = x.cast::<f64>()
    println("{d[1]}")
    0
}
"#;
    assert_eq!(
        stdout_of("cast_halves.nr", source),
        "1.5 -2.75 400.0 -2 0\n1 0 1 2\n-2.75\n"
    );
}

/// `keep: true` leaves the reduced axis at extent 1 under its own name, so the result
/// broadcasts back against the input, on static and dynamic axes alike.
#[test]
fn a_kept_axis_broadcasts_back_against_the_input() {
    let source = r#"
func centre(x: &Tensor<f32, [?B, 3]>) -> Tensor<f32, [?B, 3]> {
    x - x.max(axis: -1, keep: true)
}

func shares(x: &Tensor<f32, [rows: 2, cols: 3]>) -> Tensor<f32, [rows: 2, cols: 3]> {
    val totals: Tensor<f32, [rows: 2, cols: 1]> = x.sum(axis: cols, keep: true)
    x / totals
}

func main() -> i32 {
    val g: Tensor<f32, [2, 3]> = [[1.0, 9.0, 3.0], [7.0, 2.0, 7.0]]
    val s = (&g).sum(axis: 0, keep: true)
    val m = (&g).mean(axis: 1, keep: false)
    val lo = (&g).min(axis: 0, keep: true)
    println("{s[0, 0]} {s[0, 1]} {s[0, 2]} {m[0]} {lo[0, 1]}")
    mut d = Tensor::<f32, [?, 3]>::zeros(dims: [2])
    d[0, 1] = 4.0
    d[1, 2] = -1.0
    val c = centre(&d)
    println("{c[0, 0]} {c[0, 1]} {c[1, 2]} {c[1, 0]}")
    val named: Tensor<f32, [rows: 2, cols: 3]> = [[1.0, 1.0, 2.0], [0.0, 3.0, 1.0]]
    val p = shares(&named)
    println("{p[0, 2]} {p[1, 1]}")
    0
}
"#;
    assert_eq!(
        stdout_of("keep_axis.nr", source),
        "8.0 11.0 10.0 4.3333335 2.0\n-4.0 0.0 -1.0 0.0\n0.5 0.75\n"
    );
}

/// The position of the first extreme along the axis: ties go to the lowest index, a NaN
/// never wins over a number, and a run of NaN answers 0, as `.max()` / `.min()` choose.
#[test]
fn argmax_and_argmin_pick_the_first_extreme() {
    let source = r#"
func predict(x: &Tensor<f32, [?B, 3]>) -> Tensor<i32, [?B]> {
    x.argmax(axis: 1)
}

func main() -> i32 {
    val nan = 0.0f32 / 0.0f32
    val v: Tensor<f32, [5]> = [nan, 2.0, nan, 2.0, -1.0]
    val all: Tensor<f32, [2]> = [nan, nan]
    println("{(&v).argmax(axis: 0).item()} {(&v).argmin(axis: 0).item()} {(&all).argmax(axis: 0).item()}")
    val g: Tensor<f32, [2, 3]> = [[1.0, 9.0, 3.0], [7.0, 2.0, 7.0]]
    val rows = (&g).argmax(axis: -1)
    val cols = (&g).argmin(axis: 0)
    println("{rows[0]} {rows[1]} {cols[0]} {cols[1]} {cols[2]}")
    val u: Tensor<u8, [2, 3]> = [[3, 200, 200], [0, 0, 1]]
    val hi = (&u).argmax(axis: 1)
    val low = (&u).argmin(axis: 1)
    println("{hi[0]} {hi[1]} {low[0]} {low[1]}")
    val i: Tensor<i64, [3]> = [-5, -9223372036854775808, 9223372036854775807]
    println("{(&i).argmax(axis: 0).item()} {(&i).argmin(axis: 0).item()}")
    mut d = Tensor::<f32, [?, 3]>::zeros(dims: [3])
    for k in 0..3u64 {
        d[k, (k * 2) % 3] = (k + 1) as f32
    }
    val p = predict(&d)
    println("{p[0]} {p[1]} {p[2]}")
    0
}
"#;
    assert_eq!(
        stdout_of("positions.nr", source),
        "1 4 0\n1 0 0 1 0\n1 2 0 0\n2 1\n0 2 1\n"
    );
}

/// Accuracy (`argmax` against labels, the mask cast and summed) and a kept-axis centring,
/// each computed five ways: as a tail expression, bound and returned, in an `if` arm,
/// through a generic function and through a closure, and passed as a call argument. Worked
/// by hand: rows argmax to `[1, 0, 2, 2]`, three of four match the labels, and the first
/// row centred on its maximum is `[-8, 0, -6]`.
#[test]
fn positions_casts_and_kept_axes_agree_across_equivalent_forms() {
    let source = r#"
func hits_tail(x: &Tensor<f32, [4, 3]>, y: &Tensor<i32, [4]>) -> i64 {
    (x.argmax(axis: 1) == y).cast::<i64>().sum()
}

func hits_bound(x: &Tensor<f32, [4, 3]>, y: &Tensor<i32, [4]>) -> i64 {
    val predicted = x.argmax(axis: 1)
    val matched = predicted == y
    val counted = matched.cast::<i64>()
    val total = counted.sum()
    return total
}

func hits_arm(x: &Tensor<f32, [4, 3]>, y: &Tensor<i32, [4]>, flip: bool) -> i64 {
    if flip {
        0 - (x.argmin(axis: 1) == y).cast::<i64>().sum()
    } else {
        (x.argmax(axis: 1) == y).cast::<i64>().sum()
    }
}

func hits_generic<T: Numeric, N>(x: &Tensor<T, [N, 3]>, y: &Tensor<i32, [N]>) -> i64 {
    (x.argmax(axis: 1) == y).cast::<i64>().sum()
}

func take(hits: i64) -> i64 {
    hits
}

func centred_tail(x: &Tensor<f32, [4, 3]>) -> f32 {
    (x - x.max(axis: 1, keep: true))[0, 2]
}

func centred_generic<T: Numeric, N>(x: &Tensor<T, [N, 3]>) -> Tensor<T, [N, 3]> {
    x - x.max(axis: 1, keep: true)
}

func main() -> i32 {
    val x: Tensor<f32, [4, 3]> = [[1.0, 9.0, 3.0], [7.0, 2.0, 7.0], [0.0, 0.0, 5.0], [1.0, 2.0, 3.0]]
    val y: Tensor<i32, [4]> = [1, 0, 2, 0]
    val by_closure = |a: &Tensor<f32, [4, 3]>, b: &Tensor<i32, [4]>| (a.argmax(axis: 1) == b).cast::<i64>().sum()
    println("{hits_tail(&x, &y)} {hits_bound(&x, &y)} {hits_arm(&x, &y, false)} {hits_generic(&x, &y)} {by_closure(&x, &y)} {take((x.argmax(axis: 1) == &y).cast::<i64>().sum())}")
    val ints = (&x).cast::<i32>()
    println("{hits_generic(&ints, &y)} {hits_arm(&x, &y, true)}")
    val bound = &x - (&x).max(axis: 1, keep: true)
    val generic = centred_generic(&x)
    val narrowed = centred_generic(&ints)
    println("{centred_tail(&x)} {bound[0, 0]} {generic[0, 2]} {narrowed[0, 0]}")
    0
}
"#;
    assert_eq!(
        stdout_of("forms.nr", source),
        "3 3 3 3 3 3\n3 -1\n-6.0 -8.0 -6.0 -8\n"
    );
}

/// Casts, kept reductions and positions in a loop allocate and release their buffers, and a
/// cast that consumes its receiver releases it once.
#[test]
fn casts_and_positions_in_a_loop_release_every_buffer() {
    let source = r#"
func main() -> i32 {
    mut total: i64 = 0
    for k in 0..50 {
        val x = Tensor::<f32, [8, 5]>::ones() * (k as f32)
        val p = (&x).argmax(axis: 1).cast::<i64>().sum()
        val c = x.cast::<f64>()
        val kept = (&c).sum(axis: 0, keep: true)
        total += p + kept[0, 0] as i64
    }
    if total == 9800 { 0 } else { 1 }
}
"#;
    assert_eq!(
        CompileTest::new().run_leak_checked("casts_loop.nr", source),
        0
    );
}

#[test]
fn a_position_needs_its_axis() {
    assert_check_error(
        "argmax_whole.nr",
        "func main() -> i32 {\n    val x = Tensor::<f32, [2, 3]>::zeros()\n    val a = (&x).argmax()\n    0\n}\n",
        "`.argmax()` gives a position along one axis, so it needs that axis",
    );
}

#[test]
fn keep_is_a_literal_and_comes_with_an_axis() {
    assert_check_error(
        "keep_value.nr",
        "func main() -> i32 {\n    val x = Tensor::<f32, [2, 3]>::zeros()\n    val k = true\n    val a = (&x).sum(axis: 0, keep: k)\n    0\n}\n",
        "the `keep:` argument of `.sum()` has to be the literal `true` or `false`",
    );
    assert_check_error(
        "keep_alone.nr",
        "func main() -> i32 {\n    val x = Tensor::<f32, [2, 3]>::zeros()\n    val a = (&x).sum(keep: true)\n    0\n}\n",
        "the 'axis' argument of 'sum' must be named",
    );
}

#[test]
fn a_cast_follows_the_conversions_as_has() {
    let program = |line: &str| {
        format!(
            "func main() -> i32 {{\n    val x = Tensor::<f32, [2]>::zeros()\n    val m = &x > 0.0\n    {line}\n    0\n}}\n"
        )
    };
    assert_check_error(
        "cast_mask_float.nr",
        &program("val a = m.cast::<f32>()"),
        "`as` has no conversion from `bool` to `f32`",
    );
    assert_check_error(
        "cast_to_bool.nr",
        &program("val a = x.cast::<bool>()"),
        "`as` has no conversion from `f32` to `bool`",
    );
    assert_check_error(
        "cast_moves.nr",
        &program("val a = x.cast::<i32>()\n    val b = x.sum()"),
        "use of moved value 'x'",
    );
}

#[test]
fn a_position_past_what_i32_reaches_is_refused() {
    assert_check_error(
        "argmax_long.nr",
        "func f(x: &Tensor<f32, [3000000000]>) -> Tensor<i32, []> {\n    x.argmax(axis: 0)\n}\n\nfunc main() -> i32 {\n    0\n}\n",
        "answers with `i32` positions, which reach 2147483647",
    );
}

#[test]
fn a_position_over_an_empty_dynamic_axis_panics() {
    let source = r#"
func main() -> i32 {
    val n: u64 = 0
    val e = Tensor::<f32, [2, ?]>::zeros(dims: [n])
    val a = (&e).argmin(axis: 1)
    0
}
"#;
    let test = CompileTest::new();
    let exe = test
        .compile(&test.write_source("argmin_empty.nr", source))
        .expect("compiles");
    let output = std::process::Command::new(exe).output().expect("runs");
    assert_ne!(exit_code(output.status), Some(0));
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("panic: `.argmin()` reduces over no elements"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
