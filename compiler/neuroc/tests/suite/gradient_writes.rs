//! `&mut` borrows and element stores in a `@grad` body end to end.
//!
//! Each program differentiates one function written several ways and prints every gradient, so
//! a form that drops a write differs from its neighbours. The numbers are worked out by hand;
//! `tools/grad_differential.py` checks a sample against finite differences.
use crate::compile_harness::{CompileTest, stdout_of, stdout_text};
use std::process::Command;

/// A program of `functions` whose `main` prints the value, gradient and Hessian trace of each
/// of `losses` at `w = [2, 3, 5]`.
fn program(functions: &str, losses: &[&str]) -> String {
    let mut source = format!("{functions}\nfunc main() -> i32 {{\n");
    source.push_str("    val w: Tensor<f64, [3]> = [2.0, 3.0, 5.0]\n");
    for (at, loss) in losses.iter().enumerate() {
        source.push_str(&format!(
            "    val (l{at}, g{at}, h{at}) = grad({loss}(&w, 1))
    println(\"{{l{at}}}: {{g{at}[0]}} {{g{at}[1]}} {{g{at}[2]}}, {{h{at}[0, 0] + h{at}[1, 1] + h{at}[2, 2]}}\")\n"
        ));
    }
    source.push_str("    return 0\n}\n");
    source
}

/// Every loss prints the same line, and no buffer is lost or freed twice on the way.
pub(crate) fn agree(name: &str, functions: &str, losses: &[&str], line: &str) {
    let source = program(functions, losses);
    let expected = format!("{line}\n").repeat(losses.len());
    assert_eq!(stdout_of(name, &source), expected);
    if cfg!(target_os = "linux") {
        CompileTest::new().run_leak_checked(&format!("asan_{name}"), &source);
    }
}

/// `w0 w1 w2` = 30, multiplied up through a `&mut` argument.
#[test]
fn a_mutable_argument_is_written_back() {
    agree(
        "arguments.nr",
        r#"
func times(t: &mut f64, k: f64) { *t = *t * k }

func times_twice(t: &mut f64, a: f64, b: f64) -> f64 {
    times(t, a)
    times(t, b)
    1.0
}

struct Cell { held: f64, other: f64 }

impl Cell {
    func give(&self, to: &mut f64) { *to = *to * self.held }
    func fold(cell: &mut Cell) { cell.held = cell.held * cell.other }
}

func scale(t: &mut Tensor<f64, [3]>, i: i32, k: f64) { t[i] = t[i] * k }

@grad(order: 2, wrt: [w])
func number(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    mut t = w[0]
    times(&mut t, w[1])
    times(&mut t, w[2])
    t
}

@grad(order: 2, wrt: [w])
func nested(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    mut t = w[0]
    val one = times_twice(&mut t, w[1], w[2])
    t * one
}

@grad(order: 2, wrt: [w])
func method(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    val cell = Cell { held: w[1], other: w[2] }
    mut t = w[0]
    cell.give(&mut t)
    t * cell.other
}

@grad(order: 2, wrt: [w])
func associated(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    mut cell = Cell { held: w[0], other: w[1] }
    Cell::fold(&mut cell)
    times(&mut cell.held, w[2])
    cell.held
}

@grad(order: 2, wrt: [w])
func element(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    mut xs = [1.0, w[0], 1.0]
    for i in 1..3 { times(&mut xs[n], w[i]) }
    xs[1]
}

@grad(order: 2, wrt: [w])
func tensor(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    mut m: Tensor<f64, [3]> = Tensor::ones()
    for i in 0..3 { scale(&mut m, n, w[i]) }
    m.sum() - 2.0
}

@grad(order: 2, wrt: [w])
func binding(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    mut xs = [w[0], 1.0]
    if n > 0 {
        val x = &mut xs[0]
        *x *= w[1]
        times(x, w[2])
    }
    xs[0]
}
"#,
        &[
            "number",
            "nested",
            "method",
            "associated",
            "element",
            "tensor",
            "binding",
        ],
        "30.0: 15.0 10.0 6.0, 0.0",
    );
}

/// `(w0 w1 w2)^2` = 900: every element squared in place.
#[test]
fn a_walk_over_mutable_elements_writes_them() {
    agree(
        "walks.nr",
        r#"
@no_grad
func ones() -> Vec<f64> {
    mut v: Vec<f64> = Vec::new()
    for i in 0..3 { v.push(1.0) }
    v
}

@grad(order: 2, wrt: [w])
func array(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    mut xs = [w[0], w[1], w[2]]
    for x in &mut xs { *x = *x * *x }
    xs[0] * xs[1] * xs[2]
}

@grad(order: 2, wrt: [w])
func vector(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    mut v = ones()
    for (i, x) in (&mut v).enumerate() { *x = w[i] * w[i] }
    v[0] * v[1] * v[2]
}

@grad(order: 2, wrt: [w])
func tensor(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    mut m = w * 1.0
    for x in &mut m { *x = *x * *x }
    m[0] * m[1] * m[2]
}

@grad(order: 2, wrt: [w])
func leaving(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    mut xs = [w[0], w[1], w[2], w[2]]
    for (i, x) in (&mut xs).enumerate() {
        if i == 2 { continue }
        *x = *x * *x
        if i == 1 { break }
    }
    xs[0] * xs[1] * xs[2] * xs[3]
}

@grad(order: 2, wrt: [w])
func rows(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    mut rows = [[w[0], w[1]], [w[2], 1.0]]
    for row in &mut rows { for x in row { *x *= *x } }
    rows[0][0] * rows[0][1] * rows[1][0]
}

@grad(order: 2, wrt: [w])
func resumed(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    val ks = [0, 1, 2]
    mut it = ks.iter()
    mut t = 1.0
    for k in &mut it {
        t = t * w[*k] * w[*k]
        if *k == n { break }
    }
    for k in &mut it { t = t * w[*k] * w[*k] }
    t
}
"#,
        &["array", "vector", "tensor", "leaving", "rows", "resumed"],
        "900.0: 900.0 600.0 360.0, 722.0",
    );
}

/// `w0 + w0 w1 + w0 w1 w2` = 38: each element made from the one before it.
#[test]
fn an_element_stored_at_a_run_time_position_is_differentiated() {
    agree(
        "stores.nr",
        r#"
@no_grad
func ones() -> Vec<f64> {
    mut v: Vec<f64> = Vec::new()
    for i in 0..3 { v.push(1.0) }
    v
}

struct Cell { held: f64 }

@grad(order: 2, wrt: [w])
func array(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    mut xs = [w[0], 0.0, 0.0]
    for i in 1..3 { xs[i] = xs[i - 1] * w[i] }
    xs[0] + xs[1] + xs[2]
}

@grad(order: 2, wrt: [w])
func structs(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    mut xs = [Cell { held: w[0] }, Cell { held: 0.0 }, Cell { held: 0.0 }]
    for i in 1..3 { xs[i] = Cell { held: xs[i - 1].held * w[i] } }
    xs[0].held + xs[1].held + xs[2].held
}

@grad(order: 2, wrt: [w])
func vector(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    mut v = ones()
    v[0] = w[0]
    for i in 1..3 { v[i] = v[i - 1] * w[i] }
    mut t = 0.0
    for x in &v { t += *x }
    t
}

@grad(order: 2, wrt: [w])
func tensor(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    mut m: Tensor<f64, [3]> = Tensor::zeros()
    m[0] = w[0]
    for i in 1..3 { m[i] = m[i - 1] * w[i] }
    m.sum()
}

@grad(order: 2, wrt: [w])
func matrix(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    mut m: Tensor<f64, [3, 2]> = Tensor::ones()
    for i in 0..3 {
        m[i, n] *= w[i]
        if i > 0 { m[i, n] *= m[i - 1, 1] }
    }
    m[0, 1] + m[1, 1] + m[2, 1]
}

@grad(order: 2, wrt: [w])
func read_before(w: &Tensor<f64, [3]>, n: i32) -> f64 {
    mut m = w * 1.0
    val product = (&m * w).sum()
    m[n] = m[0] * m[n]
    m[2] = m[1] * m[2]
    m.sum() + product - (w * w).sum()
}
"#,
        &[
            "array",
            "structs",
            "vector",
            "tensor",
            "matrix",
            "read_before",
        ],
        "38.0: 19.0 12.0 6.0, 0.0",
    );
}

/// A store copies nothing the reverse pass does not read: filling a tensor of `n` elements one
/// by one takes time in proportion to `n`. Copying per store, this would touch 80 GB.
#[test]
fn a_store_in_a_loop_writes_in_place() {
    let source = r#"
@grad
func loss(w: &Tensor<f32, [100000]>) -> f32 {
    mut m: Tensor<f32, [100000]> = Tensor::zeros()
    m[0] = w[0]
    for i in 1..100000 { m[i] = m[i - 1] * 0.5 + w[i] }
    m[99999]
}

func main() -> i32 {
    val w = Tensor::<f32, [100000]>::ones()
    val (l, g) = grad(loss(&w))
    println("{l} {g[99999]} {g[99998]}")
    return 0
}
"#;
    assert_eq!(stdout_of("in_place.nr", source), "2.0 1.0 0.5\n");
}

#[test]
fn a_store_past_the_end_stops_the_program() {
    for (name, body) in [
        (
            "array.nr",
            "mut xs = [w[0], w[1]]\n    xs[n] = w[2]\n    xs[0]",
        ),
        (
            "tensor.nr",
            "mut m = w * 1.0\n    m[n + 2] = w[2]\n    m[0]",
        ),
        (
            "borrow.nr",
            "mut xs = [w[0], w[1]]\n    if true { val x = &mut xs[n + 1]\n    *x = 1.0 }\n    xs[0]",
        ),
    ] {
        let source = format!(
            r#"
@grad(wrt: [w])
func loss(w: &Tensor<f32, [3]>, n: i32) -> f32 {{
    {body}
}}

func main() -> i32 {{
    val w: Tensor<f32, [3]> = [1.0, 2.0, 3.0]
    val (l, g) = grad(loss(&w, 2))
    return 0
}}
"#
        );
        let test = CompileTest::new();
        let path = test.write_source(name, &source);
        let exe = test.compile(&path).expect("compile failed");
        let output = Command::new(exe).output().expect("run executable");
        assert!(!output.status.success(), "{name}: {}", stdout_text(&output));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("index out of bounds"), "{name}: {stderr}");
        assert!(stderr.contains(&format!("{name}:5:")), "{name}: {stderr}");
    }
}

#[test]
fn a_write_the_tape_cannot_follow_is_refused_by_name() {
    for (name, body, construct) in [
        (
            "map.nr",
            "for (k, v) in &mut m { *v = a }",
            "the `&mut` of a map",
        ),
        (
            "deeper.nr",
            "if true { mut r = &mut t\n    for i in 0..n { r = &mut r.kids[0] }\n    r.at = a }",
            "a borrow a loop moves deeper",
        ),
        (
            "passed.nr",
            "if true { val c = Cell { at: &mut a }\n    b = peek(&c) }",
            "or a `&mut`",
        ),
        (
            "flags.nr",
            "flags[0] = false",
            "a `Vec` whose elements are not numbers",
        ),
    ] {
        let source = format!(
            r#"
@no_grad
func table() -> HashMap<i32, f32> {{ HashMap::new() }}

@no_grad
func marks() -> Vec<bool> {{ Vec::new() }}

struct Node {{ at: f32, kids: Vec<Node> }}

@no_grad
func tree() -> Node {{ Node {{ at: 1.0, kids: Vec::new() }} }}

struct Cell {{ at: &mut f32 }}

@no_grad
func peek(c: &Cell) -> f32 {{ *c.at }}

@grad(wrt: [w])
func loss(w: &Tensor<f32, [3]>, n: i32) -> f32 {{
    mut a = w[0]
    mut b = w[1]
    mut xs = [w[0], w[1]]
    mut m = table()
    mut flags = marks()
    mut t = tree()
    {body}
    a + b + xs[0]
}}

func main() -> i32 {{
    val w: Tensor<f32, [3]> = [1.0, 2.0, 3.0]
    val (l, g) = grad(loss(&w, 2))
    return 0
}}
"#
        );
        let test = CompileTest::new();
        let path = test.write_source(name, &source);
        let error = test.compile(&path).expect_err("it must be refused");
        assert!(error.contains(construct), "{name}: {error}");
    }
}
