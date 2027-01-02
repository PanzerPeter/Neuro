// Shape parameters, dimension names and dynamic axes.

use crate::errors::TypeError;
use crate::type_checkers::tests::semantic_errors;

#[test]
fn a_shape_parameter_is_inferred_from_the_argument() {
    let errors = semantic_errors(
        r#"
func first<M, K>(t: &Tensor<i32, [M, K]>) -> i32 {
    return t[0, 0]
}

func main() -> i32 {
    val wide: Tensor<i32, [2, 3]> = [[1, 2, 3], [4, 5, 6]]
    val tall: Tensor<i32, [3, 2]> = [[1, 2], [3, 4], [5, 6]]
    return first(&wide) + first(&tall)
}
"#,
    );
    assert!(errors.is_empty(), "shape generics; got {errors:?}");
}

#[test]
fn a_repeated_shape_parameter_must_agree() {
    let errors = semantic_errors(
        r#"
func pair<M, N, K>(a: &Tensor<i32, [M, K]>, b: &Tensor<i32, [K, N]>) -> i32 {
    return a[0, 0] + b[0, 0]
}

func main() -> i32 {
    val x: Tensor<i32, [2, 3]> = [[1, 2, 3], [4, 5, 6]]
    val y: Tensor<i32, [5, 6]> = Tensor::<i32, [5, 6]>::zeros()
    return pair(&x, &y)
}
"#,
    );
    assert!(
        errors.iter().any(|e| matches!(
            e,
            TypeError::TensorShapeParamConflict { name, expected, found, .. }
                if name == "K" && *expected == 3 && *found == 5
        )),
        "expected a conflict naming K; got {errors:?}"
    );
}

#[test]
fn a_shape_parameters_extent_reaches_the_return_type() {
    let errors = semantic_errors(
        r#"
func row<M, K>(t: &Tensor<i32, [M, K]>) -> Tensor<i32, [K]> {
    return t[0, ..]
}

func main() -> i32 {
    val grid: Tensor<i32, [2, 3]> = [[1, 2, 3], [4, 5, 6]]
    val first: Tensor<i32, [3]> = row(&grid)
    return first[2]
}
"#,
    );
    assert!(errors.is_empty(), "sliced shape parameter; got {errors:?}");
}

#[test]
fn a_value_predicate_over_a_shape_parameter_is_enforced() {
    let errors = semantic_errors(
        r#"
func wide<N>(t: &Tensor<i32, [N]>) -> i32 where N > 2 {
    return t[0]
}

func main() -> i32 {
    val pair: Tensor<i32, [2]> = [1, 2]
    return wide(&pair)
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::ConstPredicateViolated { .. })),
        "expected the predicate to be violated; got {errors:?}"
    );
}

#[test]
fn an_undeclared_tensor_dimension_is_named() {
    let errors = semantic_errors(
        r#"
func read(t: &Tensor<i32, [Q]>) -> i32 {
    return t[0]
}

func main() -> i32 {
    return 0
}
"#,
    );
    assert!(
        errors.iter().any(|e| matches!(
            e,
            TypeError::UnknownTensorDimension { name, .. } if name == "Q"
        )),
        "expected the dimension to be named; got {errors:?}"
    );
}

/// A literal is written once and every instantiation reuses it, so there is no length
/// the extent could be checked against.
#[test]
fn a_literal_against_a_symbolic_extent_is_rejected() {
    let errors = semantic_errors(
        r#"
func build<N>() -> Tensor<i32, [N]> {
    val t: Tensor<i32, [N]> = [1, 2, 3]
    return t
}

func main() -> i32 {
    return 0
}
"#,
    );
    assert!(
        errors.iter().any(|e| matches!(
            e,
            TypeError::TensorLiteralSymbolicExtent { name, .. } if name == "N"
        )),
        "expected the symbolic extent to be reported; got {errors:?}"
    );
}

#[test]
fn a_named_shape_type_checks_and_matches_an_unnamed_one() {
    let errors = semantic_errors(
        r#"
func rows(image: Tensor<f32, [channels: 3, height: 4, width: 4]>) -> i32 {
    return 3
}

func main() -> i32 {
    val plain: Tensor<f32, [3, 4, 4]> = Tensor::<f32, [3, 4, 4]>::zeros()
    val named: Tensor<f32, [channels: 3, height: 4, width: 4]> = plain
    return rows(named)
}
"#,
    );
    assert!(
        errors.is_empty(),
        "a named shape is interchangeable with the unnamed one; got {errors:?}"
    );
}

#[test]
fn a_transposed_argument_is_rejected_by_its_axis_names() {
    let errors = semantic_errors(
        r#"
func normalize(x: Tensor<f32, [height: 4, width: 4]>) { }

func main() -> i32 {
    val t: Tensor<f32, [width: 4, height: 4]> = Tensor::<f32, [4, 4]>::zeros()
    normalize(t)
    return 0
}
"#,
    );
    assert!(
        errors.iter().any(|e| matches!(
            e,
            TypeError::TensorAxisNameMismatch { axis, expected, found, .. }
                if *axis == 0 && expected == "height" && found == "width"
        )),
        "a transposed tensor whose extents agree; got {errors:?}"
    );
}

#[test]
fn a_transposed_argument_is_rejected_along_shape_parameters() {
    let errors = semantic_errors(
        r#"
func project<H, W>(x: Tensor<f32, [height: H, width: W]>) { }

func main() -> i32 {
    val t: Tensor<f32, [width: 4, height: 4]> = Tensor::<f32, [4, 4]>::zeros()
    project(t)
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorAxisNameMismatch { .. })),
        "symbolic extents bind but the names still disagree; got {errors:?}"
    );
}

#[test]
fn a_transposed_annotation_is_rejected_at_the_binding() {
    let errors = semantic_errors(
        r#"
func make() -> Tensor<f32, [height: 4, width: 4]> {
    return Tensor::<f32, [4, 4]>::zeros()
}

func main() -> i32 {
    val t: Tensor<f32, [width: 4, height: 4]> = make()
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorAxisNameMismatch { .. })),
        "the annotation transposes the initializer's axes; got {errors:?}"
    );
}

#[test]
fn a_repeated_dimension_name_is_rejected() {
    let errors = semantic_errors(
        r#"
func square(x: Tensor<f32, [side: 4, side: 4]>) { }

func main() -> i32 {
    return 0
}
"#,
    );
    assert!(
        errors.iter().any(|e| matches!(
            e,
            TypeError::DuplicateTensorAxisName { name, .. } if name == "side"
        )),
        "two axes cannot share one name; got {errors:?}"
    );
}

#[test]
fn a_dimension_name_does_not_declare_a_shape_parameter() {
    let errors = semantic_errors(
        r#"
func widths<W>(x: Tensor<f32, [batch: 2, width: W]>) -> i32 {
    return 2
}

func main() -> i32 {
    val t: Tensor<f32, [batch: 2, width: 3]> = Tensor::<f32, [2, 3]>::zeros()
    return widths(t)
}
"#,
    );
    assert!(
        errors.is_empty(),
        "`W` is the shape parameter, `width` is only the axis name; got {errors:?}"
    );
}

#[test]
fn a_sliced_axis_keeps_its_dimension_name() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val image: Tensor<f32, [height: 2, width: 3]> = [
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0]
    ]
    val row: Tensor<f32, [width: 3]> = image[0, ..]
    return 0
}
"#,
    );
    assert!(
        errors.is_empty(),
        "the surviving axis keeps the name it had; got {errors:?}"
    );
}

#[test]
fn a_sliced_axis_does_not_answer_to_another_name() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val image: Tensor<f32, [height: 2, width: 3]> = [
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0]
    ]
    val row: Tensor<f32, [height: 3]> = image[0, ..]
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorAxisNameMismatch { .. })),
        "the axis that survived is `width`; got {errors:?}"
    );
}

#[test]
fn an_identity_matrix_may_name_its_two_axes_differently() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val eye: Tensor<f32, [row: 4, col: 4]> = Tensor::<f32, [row: 4, col: 4]>::identity()
    return 0
}
"#,
    );
    assert!(
        errors.is_empty(),
        "squareness is a property of the extents; got {errors:?}"
    );
}

#[test]
fn a_dynamic_axis_accepts_any_extent_at_that_position() {
    let errors = semantic_errors(
        r#"
func rows(batch: &Tensor<f32, [?, 4]>) -> i32 {
    return 4
}

func main() -> i32 {
    val small: Tensor<f32, [2, 4]> = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    val big = Tensor::<f32, [7, 4]>::zeros()
    return rows(&small) + rows(&big)
}
"#,
    );
    assert!(
        errors.is_empty(),
        "two extents at one `?` axis; got {errors:?}"
    );
}

#[test]
fn a_static_axis_beside_a_dynamic_one_is_still_checked() {
    let errors = semantic_errors(
        r#"
func rows(batch: &Tensor<f32, [?, 4]>) -> i32 {
    return 4
}

func main() -> i32 {
    val wrong = Tensor::<f32, [2, 8]>::zeros()
    return rows(&wrong)
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::Mismatch { .. })),
        "the second axis is 4, not 8; got {errors:?}"
    );
}

#[test]
fn a_dynamic_shape_does_not_satisfy_a_static_annotation() {
    let errors = semantic_errors(
        r#"
func widen(t: Tensor<f32, [2, 4]>) -> Tensor<f32, [?, 4]> {
    return t
}

func main() -> i32 {
    val narrowed: Tensor<f32, [2, 4]> = widen(Tensor::<f32, [2, 4]>::zeros())
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::Mismatch { .. })),
        "widening is sound, narrowing is not; got {errors:?}"
    );
}

/// A literal is sized by its own elements, so it never has a dynamic shape; a constructor
/// takes the run-time extent of each open axis from `dims:`, so a bare call is refused.
#[test]
fn a_literal_has_no_dynamic_shape_and_a_constructor_needs_its_dims() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val zeroed = Tensor::<f32, [?, 4]>::zeros()
    val written: Tensor<f32, [?, 2]> = [[1.0, 2.0]]
    return 0
}
"#,
    );
    assert!(
        matches!(
            errors.as_slice(),
            [
                TypeError::TensorDimsCount {
                    expected: 1,
                    found: 0,
                    ..
                },
                TypeError::TensorDynamicExtent { .. },
            ]
        ),
        "a constructor without `dims:`, and a literal, each refused; got {errors:?}"
    );
}

/// Every single-operand operation reads a dynamic axis at run time, names included.
#[test]
fn every_single_operand_operation_reads_a_dynamic_axis() {
    let errors = semantic_errors(
        r#"
func flexible(x: Tensor<f32, [?, 4]>) -> i32 {
    val copied = x.clone()
    val element = x[0, 1]
    val transposed = x.t()
    return 0
}

func main() -> i32 {
    return 0
}
"#,
    );
    assert!(errors.is_empty(), "got {errors:?}");
}

#[test]
fn a_dynamic_axis_binds_no_shape_parameter() {
    let errors = semantic_errors(
        r#"
func widen(t: Tensor<f32, [2, 4]>) -> Tensor<f32, [?, 4]> {
    return t
}

func rows<N>(t: &Tensor<f32, [N, 4]>) -> i32 {
    return 4
}

func main() -> i32 {
    val dynamic = widen(Tensor::<f32, [2, 4]>::zeros())
    return rows(&dynamic)
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::Mismatch { .. })),
        "`N` has no value to take from a `?` axis; got {errors:?}"
    );
}

/// An anonymous `?` joins no axis, not even another `?`: the two are unrelated run-time
/// values, so the naming rule refuses the pair and names the narrowing.
#[test]
fn an_anonymous_dynamic_axis_joins_no_other_axis() {
    let errors = semantic_errors(
        r#"
func widen(t: Tensor<i32, [4]>) -> Tensor<i32, [?]> {
    return t
}

func main() -> i32 {
    val a = widen(Tensor::<i32, [4]>::ones())
    val b = widen(Tensor::<i32, [4]>::ones())
    val sum = &a + &b
    return 0
}
"#,
    );
    assert!(
        matches!(
            errors.as_slice(),
            [TypeError::TensorDynamicAxisMismatch { .. }]
        ),
        "two anonymous `?` axes do not join; got {errors:?}"
    );
}
