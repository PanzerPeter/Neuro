// Indexing a tensor by a tensor of indices, `.gather(ids, axis:)`, end to end on the host. The
// device-tensor form is in `device_operations.rs` and the `@gpu` form in `gpu_attribute.rs`.

use crate::compile_harness::{
    CompileTest, assert_check_error, compile_rejected, compile_tagged, exit_code, stdout_of,
    stdout_text,
};

/// Prints a rank-1 tensor's elements on one line.
const DUMP: &str = r#"
func dump<T: Numeric, N>(t: Tensor<T, [N]>) {
    for v in &t { print("{v} ") }
    println("")
}
"#;

/// A gather replaces the gathered axis with the whole shape of the indices: rows by default,
/// any other axis by number, from the end or by name. Indices may repeat and come in any order,
/// the receiver and the indices are read and stay usable, and a mask gathers like any tensor.
#[test]
fn a_gather_picks_along_any_axis() {
    let source = format!(
        "{DUMP}{}",
        r#"
func main() -> i32 {
    val t: Tensor<i32, [rows: 3, cols: 4]> = [[0, 1, 2, 3], [10, 11, 12, 13], [20, 21, 22, 23]]
    val ids: Tensor<i32, [batch: 2, seq: 2]> = [[2, 0], [2, 2]]
    val rows = t.gather(&ids)
    dump((&rows).flatten())
    println("{rows.sum(axis: cols)[1, 0]} {rows.sum(axis: batch)[1, 3]}")
    val cols: Tensor<i32, [3]> = [3, 3, 1]
    dump((&t).gather(&cols, axis: 1).flatten())
    dump(t.gather(&cols, axis: -1).flatten())
    dump(t.gather(&cols, axis: cols).flatten())
    val one = cols.min(axis: 0)
    dump(t.gather(one))
    val m: Tensor<bool, [3]> = [true, false, false]
    val picked = m.gather(&cols - 1)
    println("{picked.count()} {picked[1]} {t.sum()} {ids.sum()}")
    0
}
"#
    );
    assert_eq!(
        stdout_of("gather.nr", &source),
        "20 21 22 23 0 1 2 3 20 21 22 23 20 21 22 23 \n\
         86 26\n\
         3 3 1 13 13 11 23 23 21 \n\
         3 3 1 13 13 11 23 23 21 \n\
         3 3 1 13 13 11 23 23 21 \n\
         10 11 12 13 \n\
         1 false 138 6\n",
    );
}

/// A row lookup written seven ways: as a tail expression, bound and returned, in two `match` arms,
/// through a generic over the table's extents, through a closure, and as a call argument.
/// Worked by hand: rows 2, 0 and 2 of `[[1, 2], [3, 4], [5, 6]]` sum to 11 + 3 + 11 = 25.
#[test]
fn a_gather_agrees_across_equivalent_forms() {
    let source = r#"
func tail(t: &Tensor<f32, [3, 2]>, ids: &Tensor<i32, [3]>) -> f32 {
    t.gather(ids).sum()
}

func bound(t: &Tensor<f32, [3, 2]>, ids: &Tensor<i32, [3]>) -> f32 {
    val rows = t.gather(ids)
    val total = rows.sum()
    return total
}

func arm(t: &Tensor<f32, [3, 2]>, ids: &Tensor<i32, [3]>, inline: bool) -> f32 {
    match inline {
        true => t.gather(ids, axis: -2).sum(),
        false => {
            val rows = t.gather(ids, axis: 0)
            rows.sum()
        }
    }
}

func generic<V, D, N>(t: &Tensor<f32, [V, D]>, ids: &Tensor<i32, [N]>) -> Tensor<f32, [N, D]> {
    t.gather(ids)
}

func take(value: f32) -> f32 {
    value
}

func main() -> i32 {
    val t: Tensor<f32, [3, 2]> = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    val ids: Tensor<i32, [3]> = [2, 0, 2]
    val closure = |table: &Tensor<f32, [3, 2]>, at: &Tensor<i32, [3]>| table.gather(at).sum()
    val argument = take(t.gather(&ids).sum())
    println("{tail(&t, &ids)} {bound(&t, &ids)} {arm(&t, &ids, false)} {generic(&t, &ids).sum()} {closure(&t, &ids)} {argument} {arm(&t, &ids, true)}")
    0
}
"#;
    assert_eq!(
        stdout_of("gather_forms.nr", source),
        "25.0 25.0 25.0 25.0 25.0 25.0 25.0\n"
    );
}

/// The inserted axes take the indices' extents, dynamic names included, and an extent
/// parameter sizes the gathered axis at its instance.
#[test]
fn a_gather_reaches_dynamic_axes_and_extent_parameters() {
    let source = r#"
func lookup(table: &Tensor<f32, [?, 3]>, ids: &Tensor<i32, [?B]>) -> Tensor<f32, [?B, 3]> {
    table.gather(ids)
}

func columns<V, D>(t: &Tensor<f32, [V, D]>, ids: &Tensor<i32, [2]>) -> Tensor<f32, [V, 2]> {
    t.gather(ids, axis: 1)
}

func main() -> i32 {
    val n: u64 = 5
    val table: Tensor<f32, [?, 3]> = Tensor::ones(dims: [n])
    val ids: Tensor<i32, [?]> = Tensor::zeros(dims: [7])
    val rows = lookup(&table, &(&ids + 4))
    val t: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    val pair: Tensor<i32, [2]> = [2, 2]
    println("{rows.sum()} {rows.sum(axis: 1).sum()} {columns(&t, &pair).sum()}")
    0
}
"#;
    assert_eq!(stdout_of("gather_dynamic.nr", source), "21.0 21.0 18.0\n");
}

/// Gathers in a loop release every buffer: a temporary receiver, temporary indices, and an
/// empty index tensor that reads nothing.
#[test]
fn gathers_in_a_loop_release_every_buffer() {
    let source = r#"
func round(k: u64) -> f32 {
    val t: Tensor<f32, [3, 2]> = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    val ids: Tensor<i32, [?]> = Tensor::zeros(dims: [k + 1])
    val rows = (&t * 2.0).gather(&ids + 1)
    val (none, all) = (&ids).split_at(axis: 0, at: 0)
    val cols = t.gather(all, axis: 1)
    val empty = t.gather(none, axis: 1)
    rows.sum() + cols.sum() + (empty > 0.0).count() as f32
}

func main() -> i32 {
    mut total: f32 = 0.0
    for k in 0..200u64 {
        total += round(k % 4)
    }
    if total == 11500.0 { 0 } else { 1 }
}
"#;
    assert_eq!(
        CompileTest::new().run_leak_checked("gather_loop.nr", source),
        0
    );
}

/// An index past the axis, or a negative one, panics at the call on the debug and the release
/// tier alike, before anything is printed.
#[test]
fn an_index_outside_its_axis_panics_on_every_tier() {
    for (tag, index) in [("past", "3"), ("negative", "-1")] {
        let source = format!(
            r#"
func main() -> i32 {{
    val t: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    val ids: Tensor<i32, [2]> = [0, {index}]
    val picked = t.gather(&ids, axis: 1)
    println("{{picked.sum()}}")
    0
}}
"#
        );
        for optimization in ["0", "2"] {
            let exe = compile_tagged(
                &source,
                &format!("gather_{tag}_{optimization}"),
                optimization,
            );
            let output = std::process::Command::new(exe).output().expect("runs");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_ne!(exit_code(output.status), Some(0));
            assert!(
                stderr.contains("panic: tensor index out of bounds at") && stderr.contains(":5:18"),
                "{stderr}"
            );
            assert!(stdout_text(&output).is_empty());
        }
    }
}

fn with_tensors(line: &str) -> String {
    format!(
        "func main() -> i32 {{\n    val t: Tensor<f32, [rows: 2, cols: 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]\n    val i: Tensor<i32, [cols: 2]> = [1, 0]\n    val k = 1\n    {line}\n    0\n}}\n"
    )
}

/// The indices are a tensor of `i32`, the axis a constant the receiver has, and the result
/// names each axis once.
#[test]
fn a_gather_takes_i32_indices_along_an_axis_it_has() {
    for (line, expected) in [
        (
            "val r = t.gather(i.cast::<i64>(), axis: 1)",
            "`.gather` takes `i32` indices, and this tensor holds `i64`; convert it with `.cast::<i32>()`",
        ),
        (
            "val r = t.gather(1, axis: 1)",
            "`.gather` takes a `Tensor<i32, ...>` of indices",
        ),
        (
            "val r = t.gather(&i, axis: 2)",
            "axis 2 is out of range for a rank-2 tensor",
        ),
        (
            "val r = t.gather(&i, axis: depth)",
            "this tensor has no dimension named 'depth'",
        ),
        (
            "val r = t.gather(&i, axis: k + 1)",
            "the `axis:` argument of `.gather` has to be a constant",
        ),
        (
            "val r = t.gather(&i)",
            "both name an axis `cols`; a shape names each axis once",
        ),
        ("val r = t.gather()", "incorrect number of arguments"),
        (
            "val r = t.gather(axis: 1)",
            "'gather' takes 2 argument(s), but 1 given",
        ),
    ] {
        assert_check_error("gather_errors.nr", &with_tensors(line), expected);
    }
}

/// A shape parameter leaves the rank open, and an axis longer than an `i32` reaches is refused
/// where its extent is known: at the call for a literal, at the instance for a parameter.
#[test]
fn a_gather_refuses_open_ranks_and_unreachable_axes() {
    assert_check_error(
        "gather_splice.nr",
        "func f<S, N>(t: &Tensor<f32, [..S, N]>, ids: &Tensor<i32, [2]>) -> f32 {\n    t.gather(ids, axis: -1).sum()\n}\nfunc main() -> i32 { 0 }\n",
        "`.gather` needs the rank of `Tensor<f32, [..S, N]>`",
    );
    assert_check_error(
        "gather_long.nr",
        "func f(t: &Tensor<u8, [3000000000]>, ids: &Tensor<i32, [2]>) -> Tensor<u8, [2]> {\n    t.gather(ids)\n}\nfunc main() -> i32 { 0 }\n",
        "`.gather` takes `i32` indices, which reach 2147483647, and the axis it indexes holds 3000000000 elements",
    );
    let text = compile_rejected(
        "gather_long_instance.nr",
        "func f<N>(t: &Tensor<u8, [N]>, ids: &Tensor<i32, [2]>) -> Tensor<u8, [2]> {\n    t.gather(ids)\n}\nfunc g(t: &Tensor<u8, [3000000000]>, ids: &Tensor<i32, [2]>) -> u8 {\n    f(t, ids)[0]\n}\nfunc main() -> i32 { 0 }\n",
    );
    assert!(
        text.contains("the axis it indexes is longer than 2147483647 elements at this instance"),
        "{text}"
    );
}
