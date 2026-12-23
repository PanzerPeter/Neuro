// Joining and splitting tensors: `Tensor::concat`, `Tensor::stack` and `.split_at`, end to
// end on the host. The device-tensor forms are in `device_operations.rs` and the `@gpu` form in
// `gpu_attribute.rs`.

use crate::compile_harness::{
    CompileTest, assert_check_error, compile_rejected, exit_code, stdout_of, stdout_text,
};

/// Prints a rank-1 `f32` tensor's elements on one line.
const DUMP: &str = r#"
func dump<N>(t: Tensor<f32, [N]>) {
    for v in &t { print("{v} ") }
    println("")
}
"#;

/// A concat lays its parts end to end along an existing axis, a stack along a new one at any
/// position, and a split hands back the two halves. Parts are read, so `a` stays usable after
/// every join, and a temporary part is released after it is read.
#[test]
fn joins_and_splits_lay_out_the_elements_in_order() {
    let source = format!(
        "{DUMP}{}",
        r#"
func main() -> i32 {
    val a: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    val b: Tensor<f32, [1, 3]> = [[7.0, 8.0, 9.0]]
    val c = Tensor::concat([&a, &b], axis: 0)
    dump((&c).flatten())
    dump(Tensor::concat([&a, &a], axis: -1).flatten())
    dump(Tensor::stack([&a, &a * 10.0, &a], axis: 1).flatten())
    dump(Tensor::stack([(&a).reshape([6]) + 0.5, a.reshape([6])], axis: -1).flatten())
    val (lo, hi) = c.split_at(at: 1, axis: 1)
    dump(lo.flatten())
    dump(hi.flatten())
    val m: Tensor<bool, [3]> = [true, false, true]
    val masks = Tensor::stack([&m, ~(&m)], axis: 0)
    val i: Tensor<i32, [2]> = [3, 4]
    val (none, all) = Tensor::concat([&i, &i], axis: 0).split_at(axis: 0, at: 0)
    println("{masks.count()} {masks[1, 1]} {all.sum()} {all[2]}")
    0
}
"#
    );
    assert_eq!(
        stdout_of("joins.nr", &source),
        "1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0 \n\
         1.0 2.0 3.0 1.0 2.0 3.0 4.0 5.0 6.0 4.0 5.0 6.0 \n\
         1.0 2.0 3.0 10.0 20.0 30.0 1.0 2.0 3.0 4.0 5.0 6.0 40.0 50.0 60.0 4.0 5.0 6.0 \n\
         1.5 1.0 2.5 2.0 3.5 3.0 4.5 4.0 5.5 5.0 6.5 6.0 \n\
         1.0 4.0 7.0 \n\
         2.0 3.0 5.0 6.0 8.0 9.0 \n\
         3 true 14 3\n"
    );
}

/// A concat over extent parameters is `[N + M, D]`, a split's second half `[N - 2]`, and a
/// dynamic part makes the joined axis dynamic, sized at run time from the parts.
#[test]
fn joins_and_splits_reach_extent_parameters_and_dynamic_axes() {
    let source = format!(
        "{DUMP}{}",
        r#"
func join<N, M, D>(a: &Tensor<f32, [N, D]>, b: &Tensor<f32, [M, D]>) -> Tensor<f32, [N + M, D]> {
    Tensor::concat([a, b], axis: 0)
}

func halves<N>(t: Tensor<f32, [N]>) -> (Tensor<f32, [2]>, Tensor<f32, [N - 2]>) {
    t.split_at(axis: 0, at: 2)
}

func dynamic(a: &Tensor<f32, [?B, 2]>, b: &Tensor<f32, [?C, 2]>) -> f32 {
    val c = Tensor::concat([a, b], axis: 0)
    val (head, rest) = c.split_at(axis: 0, at: 1)
    println("{head.sum()} {rest.sum()} {Tensor::stack([a, a], axis: 0).sum()}")
    rest.sum()
}

func main() -> i32 {
    val a: Tensor<f32, [2, 2]> = [[1.0, 2.0], [3.0, 4.0]]
    val b: Tensor<f32, [1, 2]> = [[5.0, 6.0]]
    dump(join(&a, &b).flatten())
    val (h, t) = halves(join(&a, &b).flatten())
    dump(h)
    dump(t)
    println("{dynamic(&a, &b)}")
    val n: u64 = 3
    val d: Tensor<f32, [?, 1]> = Tensor::zeros(dims: [n])
    val g = Tensor::concat([(&d).cast::<f32>() + 1.0, d], axis: 0)
    val (front, back) = g.split_at(axis: 0, at: 4)
    println("{front.sum()} {back.sum()}")
    0
}
"#
    );
    assert_eq!(
        stdout_of("join_generic.nr", &source),
        "1.0 2.0 3.0 4.0 5.0 6.0 \n1.0 2.0 \n3.0 4.0 5.0 6.0 \n3.0 18.0 20.0\n18.0\n3.0 0.0\n"
    );
}

/// The second half of a concat split back at the first part's width, written six ways: as a
/// tail expression, bound and returned, in a `match` arm, through a generic splitting at an
/// extent parameter, through a closure, and as a call argument. Worked by hand: `[[1, 2], [3,
/// 4]]` beside `[[5], [6]]` splits back into `[[5], [6]]`, whose sum is 11.
#[test]
fn a_split_concat_agrees_across_equivalent_forms() {
    let source = r#"
func tail(x: &Tensor<f32, [2, 2]>, y: &Tensor<f32, [2, 1]>) -> f32 {
    Tensor::concat([x, y], axis: 1).split_at(axis: 1, at: 2).1.sum()
}

func bound(x: &Tensor<f32, [2, 2]>, y: &Tensor<f32, [2, 1]>) -> f32 {
    val joined = Tensor::concat([x, y], axis: 1)
    val (left, right) = joined.split_at(axis: 1, at: 2)
    val total = right.sum()
    return total
}

func arm(x: &Tensor<f32, [2, 2]>, y: &Tensor<f32, [2, 1]>, first: bool) -> f32 {
    match first {
        true => Tensor::concat([x, y], axis: 1).split_at(axis: 1, at: 2).0.sum(),
        false => {
            val (left, right) = Tensor::concat([x, y], axis: 1).split_at(axis: 1, at: 2)
            right.sum()
        }
    }
}

func generic<N, M, D>(x: &Tensor<f32, [D, N]>, y: &Tensor<f32, [D, M]>) -> f32 {
    val (left, right) = Tensor::concat([x, y], axis: 1).split_at(axis: 1, at: N)
    right.sum()
}

func take(value: f32) -> f32 {
    value
}

func main() -> i32 {
    val x: Tensor<f32, [2, 2]> = [[1.0, 2.0], [3.0, 4.0]]
    val y: Tensor<f32, [2, 1]> = [[5.0], [6.0]]
    val closure = |a: &Tensor<f32, [2, 2]>, b: &Tensor<f32, [2, 1]>| {
        val (left, right) = Tensor::concat([a, b], axis: 1).split_at(axis: 1, at: 2)
        right.sum()
    }
    val argument = take(Tensor::concat([&x, &y], axis: 1).split_at(axis: 1, at: 2).1.sum())
    println("{tail(&x, &y)} {bound(&x, &y)} {arm(&x, &y, false)} {generic(&x, &y)} {closure(&x, &y)} {argument} {arm(&x, &y, true)}")
    0
}
"#;
    assert_eq!(
        stdout_of("join_forms.nr", source),
        "11.0 11.0 11.0 11.0 11.0 11.0 10.0\n"
    );
}

/// Joins and splits in a loop release every buffer: the parts they read, the halves, and an
/// owned receiver the split consumes. A dynamic part of extent 0 is joined and split too.
#[test]
fn joins_and_splits_in_a_loop_release_every_buffer() {
    let source = r#"
func round(k: u64) -> f32 {
    val a: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    val d: Tensor<f32, [?, 3]> = Tensor::zeros(dims: [k])
    val c = Tensor::concat([&a, &d, &a * 2.0], axis: 0)
    val s = Tensor::stack([&a, &a], axis: 0)
    val (lo, hi) = c.split_at(axis: 0, at: 1)
    val (x, y) = s.split_at(axis: 2, at: 2)
    val (p, q) = (&d).split_at(axis: 0, at: 0)
    val empty = ((&p).cast::<f32>() < 1.0).count() + ((&q).cast::<f32>() < 1.0).count()
    lo.sum() + hi.sum() + x.sum() + y.sum() + empty as f32 + Tensor::concat([a], axis: 1).sum()
}

func main() -> i32 {
    mut total: f32 = 0.0
    for k in 0..200u64 {
        total += round(k % 4)
    }
    if total == 26100.0 { 0 } else { 1 }
}
"#;
    assert_eq!(
        CompileTest::new().run_leak_checked("join_loop.nr", source),
        0
    );
}

/// `at` past a dynamic axis's end panics before either half is read.
#[test]
fn a_split_past_a_dynamic_axis_panics() {
    let source = r#"
func main() -> i32 {
    val n: u64 = 3
    val d: Tensor<f32, [?]> = Tensor::zeros(dims: [n])
    val (x, y) = d.split_at(axis: 0, at: 4)
    println("{x.sum()}")
    0
}
"#;
    let test = CompileTest::new();
    let exe = test
        .compile(&test.write_source("split_dynamic.nr", source))
        .expect("compiles");
    let output = std::process::Command::new(exe).output().expect("runs");
    assert_ne!(exit_code(output.status), Some(0));
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("panic: tensor index out of bounds"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(stdout_text(&output).is_empty());
}

fn with_tensors(line: &str) -> String {
    format!(
        "func main() -> i32 {{\n    val a: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]\n    val i: Tensor<i32, [3]> = [1, 2, 3]\n    {line}\n    0\n}}\n"
    )
}

#[test]
fn a_join_takes_an_array_literal_of_agreeing_tensors() {
    let cases = [
        (
            "val p = Tensor::concat(a, axis: 0)",
            "`Tensor::concat` takes its parts as an array literal of tensors",
        ),
        (
            "val p = Tensor::concat([], axis: 0)",
            "`Tensor::concat` joins at least one tensor",
        ),
        (
            "val p = Tensor::concat([&a, &i], axis: 0)",
            "joins tensors of one element type; this part's is `i32` and the first part's `f32`",
        ),
        (
            "val p = Tensor::stack([&a, &i], axis: 0)",
            "joins tensors of one element type",
        ),
        (
            "val p = Tensor::concat([&a, (&a).flatten()], axis: 0)",
            "joins tensors of one rank; this part has rank 1 and the first part rank 2",
        ),
        (
            "val p = Tensor::stack([&a, (&a).t()], axis: 0)",
            "`Tensor::stack` joins tensors of one shape; axis 0 is `3` in this part and `2` in the first",
        ),
        (
            "val p = Tensor::concat([&a, (&a).t()], axis: 0)",
            "joins tensors whose axes agree except the joined one; axis 1 is `2` in this part and `3` in the first",
        ),
        (
            "val p = Tensor::concat([&a, 1.0], axis: 0)",
            "joins tensors, and this part is `f64`",
        ),
        (
            "val p = Tensor::concat([&a, &a], axis: 2)",
            "axis 2 is out of range for a rank-2 tensor",
        ),
        (
            "val k = 0\n    val p = Tensor::concat([&a, &a], axis: k)",
            "this tensor has no dimension named 'k'",
        ),
        (
            "val p = Tensor::stack([&a], axis: rows)",
            "`Tensor::stack` takes `axis:` as a position in its result",
        ),
        (
            "val p = Tensor::<f32, [4, 3]>::concat([&a, &a], axis: 0)",
            "is written without a turbofish",
        ),
        ("val p = Tensor::concat([&a, &a])", "expected 2, found 1"),
    ];
    for (index, (line, expected)) in cases.into_iter().enumerate() {
        assert_check_error(
            &format!("join_error_{index}.nr"),
            &with_tensors(line),
            expected,
        );
    }
}

#[test]
fn a_join_refuses_axes_that_could_disagree() {
    assert_check_error(
        "join_anonymous.nr",
        "func main() -> i32 {\n    val n: u64 = 2\n    val d: Tensor<f32, [?, 3]> = Tensor::zeros(dims: [n])\n    val e: Tensor<f32, [?, 3]> = Tensor::zeros(dims: [n])\n    val f = Tensor::concat([&d, &e], axis: 1)\n    0\n}\n",
        "a `?` axis agrees with nothing, so write `?B` in both or narrow with `.as_shape`",
    );
    assert_check_error(
        "join_names.nr",
        "func main() -> i32 {\n    val n: Tensor<f32, [rows: 2, cols: 3]> = Tensor::zeros()\n    val m: Tensor<f32, [cols: 2, rows: 3]> = Tensor::zeros()\n    val g = Tensor::concat([&n, &m], axis: 0)\n    0\n}\n",
        "joins tensors whose axes carry the same names; axis 0 is `cols: 2` in this part and `rows: 2` in the first",
    );
}

#[test]
fn a_join_keeps_the_names_its_parts_agree_on() {
    assert_check_error(
        "join_named.nr",
        "func main() -> i32 {\n    val n: Tensor<f32, [rows: 2, cols: 3]> = Tensor::zeros()\n    val h = Tensor::concat([&n, &n], axis: rows)\n    val x: Tensor<f32, [4]> = h\n    0\n}\n",
        "found Tensor<f32, [rows: 4, cols: 3]>",
    );
}

#[test]
fn a_split_takes_a_constant_within_its_axis() {
    let cases = [
        (
            "val p = (&a).split_at(axis: 0, at: 3)",
            "`.split_at(at: 3)` splits past the end of the axis, whose extent is 2",
        ),
        (
            "val k = 1\n    val p = (&a).split_at(axis: 0, at: k)",
            "the `at:` argument of `.split_at` has to be a constant",
        ),
        (
            "val p = (&a).split_at(axis: 0, at: -1)",
            "`.split_at(at: -1)` splits past the end of the axis",
        ),
        (
            "val p = a.split_at(axis: 1, at: 1)\n    val q = a.sum()",
            "use of moved value 'a'",
        ),
    ];
    for (index, (line, expected)) in cases.into_iter().enumerate() {
        assert_check_error(
            &format!("split_error_{index}.nr"),
            &with_tensors(line),
            expected,
        );
    }
}

/// `at` past an extent parameter is reported at the call that chose the extent.
#[test]
fn a_split_past_an_instance_extent_is_refused_at_the_instance() {
    let text = compile_rejected(
        "split_instance.nr",
        "func halves<N>(t: Tensor<f32, [N]>) -> (Tensor<f32, [2]>, Tensor<f32, [N - 2]>) {\n    t.split_at(axis: 0, at: 2)\n}\n\nfunc main() -> i32 {\n    val (a, b) = halves(Tensor::<f32, [1]>::zeros())\n    0\n}\n",
    );
    assert!(
        text.contains("the extent `N - 2` has no value at this instance"),
        "{text}"
    );
}

/// A borrowed receiver is read and stays usable; an owned one is consumed.
#[test]
fn a_split_reads_a_borrowed_receiver() {
    let source = r#"
func main() -> i32 {
    val a: Tensor<i32, [2, 3]> = [[1, 2, 3], [4, 5, 6]]
    val (l, r) = (&a).split_at(axis: 1, at: 2)
    println("{l.sum()} {r.sum()} {a.sum()}")
    0
}
"#;
    assert_eq!(stdout_of("split_borrowed.nr", source), "12 9 21\n");
}
