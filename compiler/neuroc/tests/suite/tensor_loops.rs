// Tensors as `for` heads along their leading axis: a rank-1 head steps through elements
// and any other through rows, by value, through `&` and through `&mut`. A borrowed step
// lives for one iteration, and a `&mut` step reaches the tensor on every way out of it.

use super::compile_harness::{CompileTest, assert_check_error, stdout_of, stdout_text};

#[test]
fn every_receiver_mode_walks_the_leading_axis() {
    let out = stdout_of(
        "tensor_loop_modes.nr",
        r#"
func main() -> i32 {
    val v: Tensor<f64, [4]> = [1.0, 2.0, 3.0, 4.0]
    mut s = 0.0
    for x in &v {
        s += *x
    }
    mut w: Tensor<i32, [3]> = [1, 2, 3]
    for x in &mut w {
        *x = *x * 10
    }
    println("{s} {w[0]} {w[1]} {w[2]}")

    val m: Tensor<i32, [3, 2]> = [[1, 2], [3, 4], [5, 6]]
    mut weighted = 0
    for (i, row) in (&m).enumerate() {
        weighted += row.sum() * (i as i32 + 1)
    }
    mut g: Tensor<i32, [2, 3]> = [[1, 2, 3], [4, 5, 6]]
    for row in &mut g {
        row[0] += 100
    }
    for row in &mut g {
        *row = row + row
    }
    println("{weighted} {g[0, 0]} {g[0, 1]} {g[1, 0]} {g[1, 2]}")

    mut cube: Tensor<i32, [2, 2, 2]> = [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]
    for plane in &mut cube {
        for row in plane {
            for x in row {
                *x += 1
            }
        }
    }
    mut digits = 0
    for plane in cube {
        for row in plane {
            for x in row {
                digits = digits * 2 + x
            }
        }
    }
    println("{digits}")
    0
}
"#,
    );
    assert_eq!(out, "10.0 10 20 30\n50 202 4 208 12\n757\n");
}

#[test]
fn dynamic_axes_generics_and_adapters() {
    let out = stdout_of(
        "tensor_loop_dynamic.nr",
        r#"
func scale<R, C>(m: &mut Tensor<f32, [R, C]>, k: f32) {
    for row in m {
        for x in row {
            *x = *x * k
        }
    }
}

func biggest<T: Numeric>(v: &Tensor<T, [?N]>, floor: T) -> T {
    mut best = floor
    for x in v {
        if *x > best {
            best = *x
        }
    }
    best
}

func trace<T: Numeric, R, C>(m: Tensor<T, [R, C]>, zero: T) -> T {
    mut acc = zero
    for (i, row) in m.enumerate() {
        acc = acc + row[i]
    }
    acc
}

func offset_rows(m: &mut Tensor<i32, [3, ?]>) {
    for (i, row) in m.enumerate() {
        *row = row.map(|x: i32| -> i32 { x + 1000 })
        row[0] += i as i32
    }
}

func main() -> i32 {
    mut f: Tensor<f32, [2, 2]> = [[1.0, 2.0], [3.0, 4.0]]
    scale(&mut f, 2.0)
    val v: Tensor<i64, [3]> = [4, 9, 2]
    val square: Tensor<i32, [2, 2]> = [[1, 2], [3, 4]]
    println("{f[0, 0]} {f[1, 1]} {biggest(&v, 0)} {trace(square, 0)}")

    mut c: Tensor<i32, [3, 2]> = [[1, 2], [3, 4], [5, 6]]
    offset_rows(&mut c)
    println("{c[0, 0]} {c[0, 1]} {c[1, 0]} {c[2, 0]} {c[2, 1]}")

    mut empty: Tensor<i32, [?, 2]> = Tensor::<i32, [0, 2]>::zeros()
    for row in &mut empty {
        row[0] = 1
    }

    val a: Tensor<i32, [3]> = [1, 2, 3]
    val b: Tensor<i32, [3]> = [10, 20, 30]
    mut total = 0
    for x in &a + &b {
        total += x
    }
    for row in Tensor::<i32, [3, 4]>::ones() {
        total += row.sum()
    }
    for k in (&a).map(|x: &i32| -> i32 { *x * 2 }) {
        total += k
    }
    for k in (&a).filter(|x: &i32| -> bool { *x > 1 }) {
        total += *k
    }
    println("{total}")
    0
}
"#,
    );
    assert_eq!(out, "2.0 8.0 9 5\n1001 1002 1004 1007 1006\n95\n");
}

#[test]
fn a_mutable_step_reaches_the_tensor_on_every_way_out() {
    let out = stdout_of(
        "tensor_loop_exits.nr",
        r#"
func rows(m: &mut Tensor<i32, [4, 2]>, stop: i32) -> i32 {
    for (i, row) in m.enumerate() {
        row[0] += 1
        if i == 0 {
            continue
        }
        if i as i32 == stop {
            return stop
        }
        row[1] += 1
        if i == 2 {
            break
        }
    }
    -1
}

func elements(v: &mut Tensor<i32, [4]>) {
    'outer: for (i, x) in v.enumerate() {
        *x += 10
        if i == 0 {
            continue
        }
        for j in 0..3 {
            if j == 1 && i == 2 {
                *x += 100
                break 'outer
            }
        }
        *x += 1
    }
}

func checked(i: i32) -> Result<i32, i32> {
    if i > 1 {
        Result::Err(i)
    } else {
        Result::Ok(i)
    }
}

func question(m: &mut Tensor<i32, [3, 2]>) -> Result<i32, i32> {
    for (i, row) in m.enumerate() {
        *row = row + row
        val _seen = checked(i as i32)?
        row[1] += 1
    }
    Result::Ok(0)
}

func main() -> i32 {
    mut m: Tensor<i32, [4, 2]> = Tensor::<i32, [4, 2]>::zeros()
    val broke = rows(&mut m, 9)
    println("{broke} {m[0, 0]}{m[0, 1]} {m[1, 0]}{m[1, 1]} {m[2, 0]}{m[2, 1]} {m[3, 0]}{m[3, 1]}")
    val returned = rows(&mut m, 1)
    println("{returned} {m[0, 0]}{m[0, 1]} {m[1, 0]}{m[1, 1]} {m[2, 0]}{m[2, 1]}")

    mut v: Tensor<i32, [4]> = [0, 0, 0, 0]
    elements(&mut v)
    println("{v[0]} {v[1]} {v[2]} {v[3]}")

    mut h: Tensor<i32, [3, 2]> = [[1, 1], [2, 2], [3, 3]]
    match question(&mut h) {
        Result::Ok(_) => println("ok"),
        Result::Err(code) => println("{code}: {h[0, 0]}{h[0, 1]} {h[1, 0]}{h[1, 1]} {h[2, 0]}{h[2, 1]}"),
    }
    0
}
"#,
    );
    assert_eq!(
        out,
        "-1 10 11 11 00\n1 20 21 11\n10 11 110 0\n2: 23 45 66\n"
    );
}

/// `weighted` is 1 * (1 + 2 + 3) + 2 * (4 + 5 + 6) = 36 however it is written.
#[test]
fn the_same_walk_agrees_across_equivalent_forms() {
    let out = stdout_of(
        "tensor_loop_forms.nr",
        r#"
func tail(m: &Tensor<i32, [2, 3]>) -> i32 {
    mut s = 0
    for (i, row) in m.enumerate() {
        for x in row {
            s += *x * (i as i32 + 1)
        }
    }
    s
}

func bound(m: &Tensor<i32, [2, 3]>) -> i32 {
    val out = {
        mut s = 0
        for (i, row) in m.enumerate() {
            s += row.sum() * (i as i32 + 1)
        }
        s
    }
    out
}

func armed(m: &Tensor<i32, [2, 3]>, pick: Option<bool>) -> i32 {
    match pick {
        Option::Some(owned) => {
            mut s = 0
            if owned {
                for (i, row) in m.clone().enumerate() {
                    for x in row {
                        s += x * (i as i32 + 1)
                    }
                }
            } else {
                for (i, row) in m.enumerate() {
                    for x in row.clone() {
                        s += x * (i as i32 + 1)
                    }
                }
            }
            s
        }
        Option::None => 0,
    }
}

func generic<T: Numeric, R, C>(m: &Tensor<T, [R, C]>, zero: T) -> T {
    mut s = zero
    for (i, row) in m.enumerate() {
        for x in row {
            for _repeat in 0..(i + 1) {
                s = s + *x
            }
        }
    }
    s
}

func written(source: Tensor<i32, [2, 3]>) -> i32 {
    mut m = source
    for (i, row) in (&mut m).enumerate() {
        for x in row {
            *x *= i as i32 + 1
        }
    }
    m.sum()
}

func twice(a: i32, b: i32) -> i32 { a + b }

func main() -> i32 {
    val m: Tensor<i32, [2, 3]> = [[1, 2, 3], [4, 5, 6]]
    val closure = || -> i32 { tail(&m) }
    println("{tail(&m)} {bound(&m)} {armed(&m, Option::Some(true))} {armed(&m, Option::Some(false))}")
    println("{generic(&m, 0)} {closure()} {twice(tail(&m), bound(&m))} {written(m.clone())}")
    0
}
"#,
    );
    assert_eq!(out, "36 36 36 36\n36 36 72 36\n");
}

#[test]
fn allocating_loops_neither_leak_nor_free_twice() {
    let exit = CompileTest::new().run_leak_checked(
        "tensor_loop_memory.nr",
        r#"
struct Net { w: Tensor<i32, [2, 2]> }

func make(k: i32) -> Tensor<i32, [3, 2]> {
    [[k, k + 1], [k + 2, k + 3], [k + 4, k + 5]]
}

func early(m: Tensor<i32, [3, 2]>) -> i32 {
    for row in m {
        if row[0] > 1 {
            return row[1]
        }
    }
    -1
}

func main() -> i32 {
    mut total = 0
    for k in 0..40 {
        mut kept: Vec<Tensor<i32, [2]>> = Vec::new()
        for row in make(k) {
            kept.push(row)
        }
        total += kept[2][1] - k

        val net = Net { w: [[1, 1], [1, 1]] }
        for row in net.w {
            total += row[0]
        }

        mut w = Tensor::<i32, [2, 2]>::zeros()
        for row in &mut w {
            *row = row + Tensor::<i32, [2]>::ones()
            *row = row + row
            if k % 2 == 0 {
                continue
            }
            pool {
                *row = row + row
            }
        }
        pool {
            for row in &mut w {
                val doubled = row + row
                row[0] = doubled[0]
            }
            for row in make(k) {
                total += row[0] - k
            }
        }
        total += w[0, 0] - w[0, 1] - w[1, 1]
        for row in make(k) {
            if row[0] > k {
                break
            }
        }
        total += early(make(0))
    }
    total % 251
}
"#,
    );
    // Per `k`: 5 + 2 + 6 + (w[0, 0] - w[0, 1] - w[1, 1]) + 3. The three `w` terms are
    // 4 - 2 - 2 = 0 for an even `k` and 8 - 4 - 4 = 0 for an odd one.
    assert_eq!(exit, (40 * 16) % 251);
}

#[test]
fn replacing_a_row_with_another_shape_panics() {
    let test = CompileTest::new();
    let exe = test
        .compile(&test.write_source(
            "tensor_loop_shape.nr",
            r#"
func replace(row: &mut Tensor<i32, [?]>) {
    *row = Tensor::<i32, [5]>::ones()
}

func main() -> i32 {
    mut m: Tensor<i32, [?, ?]> = Tensor::<i32, [2, 3]>::zeros()
    for row in &mut m {
        replace(row)
    }
    0
}
"#,
        ))
        .expect("the extents are only known at run time");
    let output = std::process::Command::new(exe).output().expect("run");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("a tensor row was replaced by one of a different shape"),
        "{stderr}"
    );
    assert!(!output.status.success());
}

#[test]
fn a_borrowed_step_may_not_leave_its_iteration() {
    let escapes = [
        (
            "assigned",
            "val first: Tensor<i32, [2]> = [0, 0]\n    mut keep = &first\n    for row in &m {\n        keep = row\n    }",
        ),
        (
            "pushed",
            "mut held: Vec<&Tensor<i32, [2]>> = Vec::new()\n    for row in &m {\n        held.push(row)\n    }",
        ),
        (
            "element",
            "val v: Tensor<i32, [2]> = [1, 2]\n    val first = 0\n    mut keep = &first\n    for x in &v {\n        keep = x\n    }",
        ),
        (
            "filtered",
            "val first: Tensor<i32, [2]> = [0, 0]\n    mut keep = &first\n    for row in (&m).filter(|r: &Tensor<i32, [2]>| -> bool { r[0] > 1 }) {\n        keep = row\n    }",
        ),
    ];
    for (name, body) in escapes {
        assert_check_error(
            &format!("tensor_loop_escape_{name}.nr"),
            &format!(
                "func main() -> i32 {{\n    val m: Tensor<i32, [2, 2]> = [[1, 2], [3, 4]]\n    {body}\n    0\n}}\n"
            ),
            "(one loop step)' does not live long enough",
        );
    }
    assert_check_error(
        "tensor_loop_escape_returned.nr",
        r#"
func pick(m: &Tensor<i32, [2, 2]>) -> &Tensor<i32, [2]> {
    for row in m {
        return row
    }
    panic("empty")
}
func main() -> i32 { 0 }
"#,
        "(one loop step)",
    );
}

#[test]
fn the_head_is_frozen_or_consumed() {
    let refused = [
        (
            "stored",
            "mut m: Tensor<i32, [2]> = [1, 2]\n    for x in &mut m {\n        m[0] = *x\n    }",
            "while it is borrowed",
        ),
        (
            "replaced",
            "mut m: Tensor<i32, [2]> = [1, 2]\n    for x in &m {\n        m = [*x, 0]\n    }",
            "while it is borrowed",
        ),
        (
            "consumed",
            "val m: Tensor<i32, [2]> = [1, 2]\n    for x in m {\n        println(\"{x}\")\n    }\n    println(\"{m[0]}\")",
            "use of moved value 'm'",
        ),
        (
            "immutable",
            "val m: Tensor<i32, [2]> = [1, 2]\n    for x in &mut m {\n        *x = 0\n    }",
            "requires a `mut` binding",
        ),
        (
            "scalar",
            "val m: Tensor<i32, []> = Tensor::scalar(3)\n    for x in &m {\n        println(\"x\")\n    }",
            "a rank-0 tensor has none",
        ),
    ];
    for (name, body, expected) in refused {
        assert_check_error(
            &format!("tensor_loop_head_{name}.nr"),
            &format!("func main() -> i32 {{\n    {body}\n    0\n}}\n"),
            expected,
        );
    }
    assert_check_error(
        "tensor_loop_head_splice.nr",
        r#"
func f<S>(t: &Tensor<i32, [..S]>) {
    for x in t {
        println("x")
    }
}
func main() -> i32 { 0 }
"#,
        "leaves open",
    );
}

/// A `&mut` binding passed bare as a head is reborrowed for the loop. Pushing into the
/// walked `Vec` through it used to compile and read freed memory.
#[test]
fn a_mutable_reference_head_is_frozen_for_the_loop() {
    let refused = [
        (
            "vec",
            "func f(v: &mut Vec<i32>) {\n    for x in v {\n        v.push(*x)\n    }\n}",
        ),
        (
            "local",
            "func f() {\n    mut v: Vec<i32> = Vec::new()\n    val r = &mut v\n    for x in r {\n        r.push(*x)\n    }\n}",
        ),
        (
            "tensor",
            "func f(t: &mut Tensor<i32, [2, 2]>) {\n    for row in t {\n        *t = Tensor::<i32, [2, 2]>::ones()\n        row[0] = 1\n    }\n}",
        ),
        (
            "element",
            "func f(t: &mut Tensor<i32, [2]>) {\n    for x in t {\n        *x += t[0]\n    }\n}",
        ),
        (
            "keys",
            "func f(m: &mut HashMap<i32, i32>) {\n    for k in m.keys() {\n        m.insert(*k + 1, 0)\n    }\n}",
        ),
    ];
    for (name, function) in refused {
        let (accepted, printed) = super::compile_harness::check_source(&format!(
            "{function}\nfunc main() -> i32 {{ 0 }}\n"
        ));
        assert!(!accepted, "{name} should be rejected: {printed}");
        assert!(printed.contains("borrowed"), "{name}: {printed}");
    }
    let (accepted, printed) = super::compile_harness::check_source(
        "func f(m: &mut HashMap<i32, i32>) -> u64 {\n    mut n: u64 = 0\n    for _k in m.keys() {\n        n += m.len()\n    }\n    n\n}\nfunc main() -> i32 { 0 }\n",
    );
    assert!(accepted, "a key view leaves the map readable: {printed}");
}

/// The gradient of a row goes back to its place in the matrix.
#[test]
fn a_differentiated_body_walks_the_rows() {
    let printed = stdout_of(
        "tensor_loop_grad.nr",
        r#"
@grad
func f(w: &mut Tensor<f32, [2, 2]>) -> Tensor<f32, []> {
    mut s: f32 = 0.0
    for (i, row) in w.enumerate() {
        s = s + row.sum() * (i as f32 + 1.0)
    }
    Tensor::scalar(s)
}
func main() -> i32 {
    mut w: Tensor<f32, [2, 2]> = [[1.0, 2.0], [3.0, 4.0]]
    val l = f(&mut w)
    l.backward()
    val g = w.grad()
    println("{l.item()}: {g[0, 0]} {g[0, 1]} {g[1, 0]} {g[1, 1]}")
    return 0
}
"#,
    );
    assert_eq!(printed, "17.0: 1.0 1.0 2.0 2.0\n");
}

/// Device rows against `fake_libcuda.c`, a driver backed by host memory: a view into a
/// device buffer, element copies both ways, and a replacement from either side.
#[cfg(target_os = "linux")]
#[test]
fn a_device_tensor_is_walked_where_it_lives() {
    let test = CompileTest::new();
    let path = test.write_source(
        "tensor_loop_device.nr",
        r#"
func main() -> i32 {
    mut g = Tensor::<i32, [2, 3]>::ones().to(Device::GPU(1))
    mut seen = 0
    for row in &g {
        for x in row {
            seen += *x
        }
    }
    for row in &mut g {
        for x in row {
            *x += 1
        }
    }
    for (i, row) in (&mut g).enumerate() {
        if i == 0 {
            *row = Tensor::<i32, [3]>::ones().to(Device::GPU(1))
        } else {
            *row = Tensor::<i32, [3]>::ones()
        }
        row[2] = 9
    }
    for row in &mut g {
        pool {
            val local = row.clone()
            row[1] = local[2] + 1
        }
    }
    mut copies = 0
    for row in g.clone() {
        for x in row {
            copies += x
        }
    }
    val back = g.to(Device::CPU)
    println("{seen} {copies} {back[0, 0]} {back[0, 1]} {back[1, 2]}")
    0
}
"#,
    );
    let dir = path.parent().expect("a source file has a directory");
    super::multi_gpu::build_fake_driver(dir);
    let exe = test.compile(&path).expect("compiles");
    let output = super::multi_gpu::run_on_fake(&exe, 2);
    let stderr = super::multi_gpu::assert_no_violation(&output);
    assert_eq!(stdout_text(&output), "6 40 1 10 9\n", "{stderr}");
}
