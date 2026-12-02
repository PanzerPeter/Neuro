// Tensor masks: element-wise comparisons answering `Tensor<bool, S>`, the mask operators `&`,
// `|`, `^`, `~` and their compound forms, `.select`, `.any()` / `.all()` / `.count()`,
// `.is_nan()` on a float tensor, and the triangle constructors, end to end on the host.
// The device forms are in `device_operations.rs` and `gpu_attribute.rs`.
//
// Each program prints the mask elements it builds rather than only a count, since a mask
// shifted by one position can still hold the right number of `true`s.

use crate::compile_harness::{assert_check_error, stdout_of};

#[test]
fn comparisons_broadcast_into_masks() {
    let source = r#"
func show(m: &Tensor<bool, [2, 3]>) {
    println("{m[0, 0]} {m[0, 1]} {m[0, 2]} {m[1, 0]} {m[1, 1]} {m[1, 2]}")
}

func main() -> i32 {
    val a: Tensor<f32, [2, 3]> = [[1.0, -2.0, 3.0], [0.0, 5.0, -6.0]]
    val row: Tensor<f32, [3]> = [1.0, 0.0, 4.0]
    show(&(&a > &row))
    show(&(&a == &row))
    show(&(0.0 <= &a))
    show(&(&a != 3.0))
    val i: Tensor<i32, [2, 3]> = [[1, 2, 3], [4, 5, 6]]
    show(&(&i >= 3))
    val m = &a < 0.0
    show(&(&m == (&i > 4)))
    0
}
"#;
    assert_eq!(
        stdout_of("mask_compare.nr", source),
        "false false false false true false\n\
         true false false false false false\n\
         true false true true true false\n\
         true true false true true true\n\
         false false true true true true\n\
         true false true true false true\n"
    );
}

#[test]
fn mask_operators_and_their_compound_forms_combine_element_wise() {
    let source = r#"
func show(m: &Tensor<bool, [4]>) {
    println("{m[0]} {m[1]} {m[2]} {m[3]}")
}

func main() -> i32 {
    val p: Tensor<bool, [4]> = [true, true, false, false]
    val q: Tensor<bool, [4]> = [true, false, true, false]
    show(&(&p & &q))
    show(&(&p | &q))
    show(&(&p ^ &q))
    show(&(~p.clone()))
    show(&(&p & true))
    mut w = p.clone()
    w ^= &q
    show(&w)
    w |= false
    w &= &p
    show(&w)
    0
}
"#;
    assert_eq!(
        stdout_of("mask_logic.nr", source),
        "true false false false\n\
         true true true false\n\
         false true true false\n\
         false false true true\n\
         true true false false\n\
         false true true false\n\
         false true false false\n"
    );
}

#[test]
fn select_reductions_nan_masks_and_triangles() {
    let source = r#"
func main() -> i32 {
    val a: Tensor<f64, [4]> = [1.0, -2.0, 3.0, -4.0]
    val keep = &a > 0.0
    val kept = (&keep).select(&a, 0.0)
    val flipped = (&keep).select(-1.0, &a)
    println("{kept[0]} {kept[1]} {kept[2]} {kept[3]} {flipped[0]} {flipped[3]}")
    println("{keep.any()} {keep.all()} {keep.count()} {(&a == &a).all()} {(&a > 9.0).any()}")
    val inf = 1.0 / 0.0
    val n: Tensor<f64, [3]> = [inf - inf, 1.0, inf]
    val nan = n.is_nan()
    println("{nan[0]} {nan[1]} {nan[2]} {nan.count()}")
    val lower = Tensor::<bool, [3, 3]>::lower_triangle()
    val upper = Tensor::<bool, [3, 3]>::upper_triangle()
    println("{lower[0, 0]} {lower[0, 1]} {lower[2, 0]} {upper[0, 2]} {upper[2, 0]} {lower.count()} {(&lower & &upper).count()}")
    val ones = Tensor::<f32, [3, 3]>::ones()
    println("{lower.select(ones, 0.0f32).sum()}")
    0
}
"#;
    assert_eq!(
        stdout_of("mask_select.nr", source),
        "1.0 0.0 3.0 0.0 -1.0 -4.0\n\
         true false 2 true false\n\
         true false false 1\n\
         true false true true false 6 3\n\
         6.0\n"
    );
}

/// No element answers `.any()` false and `.all()` true, as the empty `||` and `&&` folds do.
#[test]
fn an_empty_mask_reduces_to_the_folds_identities() {
    let source = r#"
func main() -> i32 {
    val e = Tensor::<f32, [?]>::zeros(dims: [0])
    val m = &e > 0.0
    println("{m.any()} {m.all()} {m.count()}")
    val d = Tensor::<f32, [?]>::ones(dims: [5])
    val k = &d >= 1.0
    println("{k.any()} {k.all()} {k.count()}")
    0
}
"#;
    assert_eq!(
        stdout_of("mask_empty.nr", source),
        "false true 0\ntrue true 5\n"
    );
}

/// The positive part of a vector and how many elements it keeps, computed seven ways.
/// By hand: `[1.5, -2.0, 0.0, 4.0, -0.5]` keeps 1.5 and 4.0, so 5.5 from 2 elements.
#[test]
fn a_masked_sum_agrees_across_equivalent_forms() {
    let source = r#"
func tail(x: &Tensor<f32, [5]>) -> f32 {
    (x > 0.0f32).select(x, 0.0f32).sum()
}

func bound(x: &Tensor<f32, [5]>) -> f32 {
    val keep = x > 0.0f32
    val kept = keep.select(x, 0.0f32)
    return kept.sum()
}

func arm(x: &Tensor<f32, [5]>) -> f32 {
    val keep = x > 0.0f32
    match keep.count() {
        0 => 0.0f32,
        _ => keep.select(x, 0.0f32).sum()
    }
}

func relu<T: Float, S>(x: &Tensor<T, S>) -> Tensor<T, S> {
    (x > T::zero()).select(x, T::zero())
}

func total(t: Tensor<f32, [5]>) -> f32 {
    t.sum()
}

func main() -> i32 {
    val x: Tensor<f32, [5]> = [1.5, -2.0, 0.0, 4.0, -0.5]
    val through_closure = |t: &Tensor<f32, [5]>| -> f32 { (~(t <= 0.0f32)).select(t, 0.0f32).sum() }
    val inverted = (&x <= 0.0f32).select(0.0f32, &x).sum()
    println("{tail(&x)} {bound(&x)} {arm(&x)} {relu(&x).sum()}")
    println("{through_closure(&x)} {inverted} {total((&x > 0.0f32).select(&x, 0.0f32))}")
    val counts = (&x > 0.0f32).count() + (~(&x <= 0.0f32)).count() + (0.0f32 < &x).count()
    println("{counts}")
    0
}
"#;
    assert_eq!(
        stdout_of("mask_forms.nr", source),
        "5.5 5.5 5.5 5.5\n5.5 5.5 5.5\n6\n"
    );
}

#[test]
fn a_mask_is_no_condition_and_the_hint_names_its_reductions() {
    let prelude = "func main() -> i32 {\n    val a: Tensor<f32, [3]> = [1.0, 2.0, 3.0]\n    val b: Tensor<f32, [3]> = [1.0, 0.0, 3.0]\n    val m = &a > &b\n";
    for (body, expected) in [
        (
            "if &a == &b { return 1 }",
            "a condition must be a `bool`, found the mask Tensor<bool, [3]>: a tensor comparison answers one `bool` per element, so reduce it with `.all()` or `.any()`",
        ),
        (
            "while &a > &b { }",
            "a condition must be a `bool`, found the mask",
        ),
        (
            "val n = !m",
            "cannot apply operator ! to type Tensor<bool, [3]>",
        ),
        (
            "val o = &m < &m",
            "`<` is not defined on a tensor of bool: an ordering compares numbers",
        ),
        ("val x = &a & &b", "`&` is not defined on a tensor of f32"),
        (
            "val s = (&m).select(&a, 1)",
            "type mismatch: expected &Tensor<f32, [3]>, found i32",
        ),
        (
            "val t = Tensor::<f32, [3, 3]>::lower_triangle()",
            "a triangle is a mask, so its element type is `bool`",
        ),
        (
            "val t = Tensor::<bool, [3, 2]>::upper_triangle()",
            "a triangle mask is square and rank 2",
        ),
        ("val c = (&a).count()", "has no method 'count'"),
    ] {
        let source = format!("{prelude}    {body}\n    0\n}}\n");
        assert_check_error("mask_errors.nr", &source, expected);
    }
}
