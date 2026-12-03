use super::semantic_errors;
use crate::errors::TypeError;

/// A whole-tensor reduction has the element type, and an axis reduction the receiver's
/// other axes in order. Both are asserted through annotations that only accept the type
/// the specification gives them.
#[test]
fn reductions_produce_their_specified_types() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val m: Tensor<i32, [2, 3]> = Tensor::<i32, [2, 3]>::ones()
    val total: i32 = m.sum()
    val peak: i32 = m.max()
    val low: i32 = m.min()
    val rows: Tensor<i32, [2]> = m.sum(1)
    val cols: Tensor<i32, [3]> = m.min(0)

    val f: Tensor<f64, [2, 2]> = Tensor::<f64, [2, 2]>::ones()
    val avg: f64 = f.mean()
    val col_means: Tensor<f64, [2]> = f.mean(0)
    return 0
}
"#,
    );
    assert!(errors.is_empty(), "reductions should check; got {errors:?}");
}

/// Reducing a rank-1 tensor along its only axis leaves the rank-0 tensor, which is the
/// same shape `Tensor::scalar` builds.
#[test]
fn an_axis_reduction_of_a_vector_is_rank_zero() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val v: Tensor<i32, [4]> = Tensor::<i32, [4]>::ones()
    val s: Tensor<i32, []> = v.sum(0)
    return 0
}
"#,
    );
    assert!(
        errors.is_empty(),
        "rank-0 result should check; got {errors:?}"
    );
}

/// A dimension name selects an axis, and a negative index counts from the end. The
/// surviving axes keep their names, which is what makes the annotation here accept.
#[test]
fn an_axis_may_be_named_or_counted_from_the_end() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val v: Tensor<i32, [height: 2, width: 3]> = Tensor::<i32, [2, 3]>::ones()
    val over_rows: Tensor<i32, [width: 3]> = v.sum(height)
    val over_last: Tensor<i32, [height: 2]> = v.max(-1)
    return 0
}
"#,
    );
    assert!(errors.is_empty(), "axis forms should check; got {errors:?}");
}

/// A reduction reads its receiver, so a borrow is a legal receiver and the tensor is
/// still usable afterwards.
#[test]
fn a_reduction_neither_moves_nor_needs_ownership() {
    let errors = semantic_errors(
        r#"
func total(t: &Tensor<i32, [3]>) -> i32 {
    t.sum()
}

func main() -> i32 {
    val v: Tensor<i32, [3]> = Tensor::<i32, [3]>::ones()
    val once: i32 = v.sum()
    val twice: i32 = total(&v)
    val thrice: i32 = v.max()
    return 0
}
"#,
    );
    assert!(
        errors.is_empty(),
        "a reduction should not consume its receiver; got {errors:?}"
    );
}

#[test]
fn a_bool_tensor_has_nothing_to_reduce() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val b: Tensor<bool, [2]> = [true, false]
    val x: bool = b.max()
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorReduceElementType { .. })),
        "a bool element should be rejected; got {errors:?}"
    );
}

#[test]
fn a_reduction_over_no_elements_is_rejected() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val v: Tensor<i32, [0]> = []
    val x: i32 = v.max()
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorReduceEmpty { .. })),
        "an empty reduction should be rejected; got {errors:?}"
    );
}

#[test]
fn an_axis_outside_the_rank_is_rejected() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val m: Tensor<i32, [2, 2]> = Tensor::<i32, [2, 2]>::ones()
    val x: Tensor<i32, [2]> = m.sum(4)
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorAxisOutOfRange { .. })),
        "an out-of-range axis should be rejected; got {errors:?}"
    );
}

/// Whether an extent parameter's run is empty is asked at each instance, so the template
/// reduces; an axis reduction keeps the other extents symbolic.
#[test]
fn a_shape_parameter_reduces_and_defers_the_run_length() {
    let errors = semantic_errors(
        r#"
func total<N>(t: Tensor<i32, [N]>) -> i32 {
    t.sum()
}

func rows<N, K>(t: &Tensor<i32, [N, K]>) -> Tensor<i32, [N]> {
    t.sum(axis: -1)
}

func main() -> i32 {
    return 0
}
"#,
    );
    assert!(errors.is_empty(), "expected no errors; got {errors:?}");
}

#[test]
fn a_dynamic_axis_reduces_at_run_time() {
    let errors = semantic_errors(
        r#"
func total(t: Tensor<f32, [?, 4]>) -> f32 {
    t.sum()
}

func main() -> i32 {
    return 0
}
"#,
    );
    assert!(
        errors.is_empty(),
        "a reduction over a dynamic axis is a run-time loop; got {errors:?}"
    );
}

/// `.item()` reads a rank-0 tensor's element as the bare element type, through a borrow
/// too, and reads rather than consumes: the receiver is still usable afterwards.
#[test]
fn item_reads_a_rank_zero_element_without_moving() {
    let errors = semantic_errors(
        r#"
func peek(t: &Tensor<f64, []>) -> f64 {
    t.item()
}

func main() -> i32 {
    val v: Tensor<i32, [4]> = Tensor::<i32, [4]>::ones()
    val s: Tensor<i32, []> = v.sum(0)
    val first: i32 = s.item()
    val again: i32 = s.item()
    val f: Tensor<f64, []> = Tensor::scalar(2.5)
    val x: f64 = peek(&f)
    return first + again
}
"#,
    );
    assert!(errors.is_empty(), "`.item()` should check; got {errors:?}");
}

#[test]
fn item_on_a_tensor_with_an_axis_is_rejected() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val v: Tensor<i32, [4]> = Tensor::<i32, [4]>::ones()
    return v.item()
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorItemRank { rank: 1, .. })),
        "a rank-1 receiver should be rejected; got {errors:?}"
    );
}

#[test]
fn item_takes_no_arguments() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val s: Tensor<i32, []> = Tensor::scalar(3)
    return s.item(0)
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::ArgumentCountMismatch { .. })),
        "an argument should be rejected; got {errors:?}"
    );
}

/// `keep` leaves the reduced axis at extent 1 under its own name; `.argmax` / `.argmin`
/// drop it and answer with `i32` positions. The arguments are positional here, as the
/// argument-binding pass hands them over.
#[test]
fn a_kept_axis_and_a_position_have_their_specified_types() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val v: Tensor<f32, [rows: 2, cols: 3]> = Tensor::<f32, [2, 3]>::ones()
    val kept: Tensor<f32, [rows: 2, cols: 1]> = v.max(cols, true)
    val dropped: Tensor<f32, [cols: 3]> = v.sum(0, false)
    val best: Tensor<i32, [rows: 2]> = v.argmax(-1)
    val worst: Tensor<i32, [cols: 3]> = v.argmin(rows)
    return 0
}
"#,
    );
    assert!(errors.is_empty(), "kept axes and positions; got {errors:?}");
}

/// A position has no whole-tensor form, takes no `keep`, and reads numbers only.
#[test]
fn a_position_needs_one_axis_of_numbers() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val v = Tensor::<f32, [2, 3]>::ones()
    val m = (&v) > 0.0
    val a = v.argmax()
    val b = v.argmin(0, true)
    val c = m.argmax(0)
    return 0
}
"#,
    );
    assert!(
        matches!(
            errors.as_slice(),
            [
                TypeError::TensorArgReduceNeedsAxis { .. },
                TypeError::ArgumentCountMismatch {
                    expected: 1,
                    found: 2,
                    ..
                },
                TypeError::TensorReduceElementType { .. },
            ]
        ),
        "got {errors:?}"
    );
}

/// `.cast::<U>()` keeps the shape and changes the element type where `as` would; a type
/// parameter bounded by `Numeric` converts to and from every number.
#[test]
fn a_cast_keeps_the_shape_and_follows_as() {
    let errors = semantic_errors(
        r#"
func widen<T: Numeric, N>(x: &Tensor<T, [N]>) -> Tensor<f64, [N]> {
    x.cast::<f64>()
}

func main() -> i32 {
    val v = Tensor::<f32, [2, 3]>::ones()
    val m = (&v) > 0.0
    val i: Tensor<i8, [2, 3]> = (&v).cast::<i8>()
    val h: Tensor<bf16, [2, 3]> = (&v).cast::<bf16>()
    val n: Tensor<u64, [2, 3]> = m.cast::<u64>()
    val bad = (&v).cast::<bool>()
    return 0
}
"#,
    );
    assert!(
        matches!(errors.as_slice(), [TypeError::TensorCastUnsupported { .. }]),
        "got {errors:?}"
    );
}
