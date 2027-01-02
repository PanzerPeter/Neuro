mod operators;
mod shapes;

use super::semantic_errors;
use crate::errors::TypeError;

#[test]
fn static_tensor_annotations_type_check() {
    let errors = semantic_errors(
        r#"
type Weights = Tensor<f32, [784, 128]>

struct Layer {
    bias: Tensor<f32, [128]>
}

func forward(w: Weights, x: Tensor<f32, [128]>, loss: Tensor<f32, []>) { }

func main() -> i32 {
    return 0
}
"#,
    );
    assert!(
        errors.is_empty(),
        "valid tensor annotations; got {errors:?}"
    );
}

#[test]
fn a_borrowed_tensor_is_accepted_and_shares_the_shape() {
    let errors = semantic_errors(
        r#"
func read(w: &Tensor<f32, [2, 2]>) { }

func caller(w: &Tensor<f32, [2, 2]>) {
    read(w)
    read(w)
}

func main() -> i32 {
    return 0
}
"#,
    );
    assert!(errors.is_empty(), "borrowed tensors; got {errors:?}");
}

#[test]
fn a_shape_mismatch_is_a_type_error() {
    let errors = semantic_errors(
        r#"
func takes_square(t: Tensor<f32, [3, 3]>) { }

func pass_through(t: Tensor<f32, [2, 2]>) {
    takes_square(t)
}

func main() -> i32 {
    return 0
}
"#,
    );
    assert!(
        errors.iter().any(|e| matches!(
            e,
            TypeError::Mismatch { expected, found, .. }
                if expected.to_string() == "Tensor<f32, [3, 3]>"
                    && found.to_string() == "Tensor<f32, [2, 2]>"
        )),
        "expected a shape mismatch; got {errors:?}"
    );
}

#[test]
fn an_element_type_mismatch_is_a_type_error() {
    let errors = semantic_errors(
        r#"
func takes_f32(t: Tensor<f32, [2, 2]>) { }

func pass_through(t: Tensor<f64, [2, 2]>) {
    takes_f32(t)
}

func main() -> i32 {
    return 0
}
"#,
    );
    assert!(
        errors.iter().any(|e| matches!(
            e,
            TypeError::Mismatch { expected, found, .. }
                if expected.to_string() == "Tensor<f32, [2, 2]>"
                    && found.to_string() == "Tensor<f64, [2, 2]>"
        )),
        "expected an element mismatch; got {errors:?}"
    );
}

#[test]
fn a_tensor_is_not_copy_so_passing_it_twice_moves_it() {
    let errors = semantic_errors(
        r#"
func consume(t: Tensor<f32, [2, 2]>) { }

func twice(t: Tensor<f32, [2, 2]>) {
    consume(t)
    consume(t)
}

func main() -> i32 {
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::UseOfMovedValue { .. })),
        "expected a use-after-move; got {errors:?}"
    );
}

#[test]
fn a_non_scalar_tensor_element_is_rejected() {
    let errors = semantic_errors(
        r#"
func bad(t: Tensor<string, [2]>) { }

func main() -> i32 {
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::NonScalarTensorElement { .. })),
        "expected a non-scalar element error; got {errors:?}"
    );
}

/// A shape-less `Tensor<f32>` names a real type written wrong, so the diagnostic points
/// at the missing shape rather than reporting the name as not generic.
#[test]
fn a_tensor_without_a_shape_asks_for_one() {
    let errors = semantic_errors(
        r#"
func bad(t: Tensor<f32>) { }

func main() -> i32 {
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorShapeRequired { .. })),
        "expected a missing-shape error; got {errors:?}"
    );
}

/// `Tensor` is a prelude name, not a keyword: a module declaring its own generic
/// `Tensor` keeps it.
#[test]
fn a_locally_declared_tensor_type_shadows_the_prelude_name() {
    let errors = semantic_errors(
        r#"
struct Tensor<T> {
    value: T
}

func main() -> i32 {
    val t: Tensor<i32> = Tensor { value: 1 }
    return t.value
}
"#,
    );
    assert!(errors.is_empty(), "shadowed tensor name; got {errors:?}");
}

#[test]
fn a_nested_array_literal_coerces_under_a_tensor_annotation() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val v: Tensor<f32, [3]> = [1.0, 2.0, 3.0]
    val m: Tensor<f32, [2, 3]> = [
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0]
    ]
    return 0
}
"#,
    );
    assert!(errors.is_empty(), "tensor literals; got {errors:?}");
}

/// The annotation types each leaf, so an `f32` tensor's `1.0` is an `f32` literal
/// rather than an `f64` one being narrowed, the same rule `val x: f32 = 0.01` follows.
/// A half-precision element still needs its suffix, exactly as a half-precision scalar
/// binding does: the tensor path does not widen literal inference.
#[test]
fn a_tensor_literal_element_is_typed_by_the_annotation() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val v: Tensor<f32, [2]> = [1.0, 2.0]
    val w: Tensor<i64, [2]> = [1, 2]
    val h: Tensor<f16, [2]> = [1.0f16, 2.0f16]
    return 0
}
"#,
    );
    assert!(errors.is_empty(), "annotation-typed leaves; got {errors:?}");
}

/// A value that already has a type is not converted for the annotation's benefit.
#[test]
fn a_typed_element_of_the_wrong_type_is_rejected() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val d: f64 = 1.0
    val v: Tensor<f32, [2]> = [d, 2.0]
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::Mismatch { .. })),
        "expected a mismatch; got {errors:?}"
    );
}

#[test]
fn a_ragged_tensor_literal_is_rejected() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val m: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0]]
    return 0
}
"#,
    );
    assert!(
        errors.iter().any(|e| matches!(
            e,
            TypeError::TensorExtentMismatch {
                expected: 3,
                found: 2,
                ..
            }
        )),
        "expected an extent mismatch; got {errors:?}"
    );
}

#[test]
fn a_literal_shallower_than_the_shape_is_a_rank_error() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val m: Tensor<f32, [2, 2]> = [1.0, 2.0]
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorRankMismatch { .. })),
        "expected a rank mismatch; got {errors:?}"
    );
}

#[test]
fn a_rank_zero_tensor_has_no_literal_form() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val s: Tensor<f32, []> = [1.0]
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorScalarNeedsConstructor { .. })),
        "expected the scalar-constructor hint; got {errors:?}"
    );
}

/// Without an annotation the literal is a plain array, which is what keeps
/// `[1.0, 2.0, 3.0]` an `[f64; 3]`.
#[test]
fn an_unannotated_array_literal_is_not_a_tensor() {
    let errors = semantic_errors(
        r#"
func takes_array(a: [f64; 3]) { }

func main() -> i32 {
    val a = [1.0, 2.0, 3.0]
    takes_array(a)
    return 0
}
"#,
    );
    assert!(errors.is_empty(), "plain array; got {errors:?}");
}

#[test]
fn every_construction_helper_type_checks() {
    let errors = semantic_errors(
        r#"
struct Rng { key: u64, stream: u64, position: u64 }

func main() -> i32 {
    mut rng = Rng { key: 1, stream: 0, position: 0 }
    val z = Tensor::<f32, [3, 3]>::zeros()
    val o = Tensor::<f32, [3, 3]>::ones()
    val e = Tensor::<f32, [4, 4]>::identity()
    val r = Tensor::<f32, [8, 4]>::random_normal(&mut rng, 0.0f32, 0.02f32)
    val u = Tensor::<bf16, [8, 4]>::random_uniform(&mut rng, -1.0, 1.0)
    val s: Tensor<f32, []> = Tensor::scalar(42.0)
    val v = Tensor::<f32, [3]>::from([1.0, 2.0, 3.0])
    return 0
}
"#,
    );
    assert!(errors.is_empty(), "construction helpers; got {errors:?}");
}

#[test]
fn a_constructor_with_no_type_to_build_is_reported() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val z = Tensor::zeros()
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorTypeNotInferable { .. })),
        "expected the inference hint; got {errors:?}"
    );
}

#[test]
fn regression_scalar_inference_hint_suggests_a_rank_zero_turbofish() {
    // The hint suggested `Tensor::<f32, [3, 3]>::scalar(...)`, which `scalar` refuses.
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val s = Tensor::scalar(2.0f32)
    val z = Tensor::zeros()
    return 0
}
"#,
    );
    let shapes: Vec<&str> = errors
        .iter()
        .filter_map(|e| match e {
            TypeError::TensorTypeNotInferable { shape, .. } => Some(*shape),
            _ => None,
        })
        .collect();
    assert_eq!(shapes, vec!["[]", "[3, 3]"], "got {errors:?}");
    let suggested = semantic_errors(
        r#"
func main() -> i32 {
    val s = Tensor::<f32, []>::scalar(2.0f32)
    return 0
}
"#,
    );
    assert!(
        suggested.is_empty(),
        "the suggestion must compile; got {suggested:?}"
    );
}

#[test]
fn an_unknown_constructor_lists_the_ones_that_exist() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val z = Tensor::<f32, [2, 2]>::eye()
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::UnknownTensorConstructor { .. })),
        "expected an unknown-constructor error; got {errors:?}"
    );
}

#[test]
fn identity_requires_a_square_rank_two_shape() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val e = Tensor::<f32, [2, 3]>::identity()
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorConstructorNotApplicable { .. })),
        "expected an inapplicable-constructor error; got {errors:?}"
    );
}

#[test]
fn a_random_fill_draws_only_floats() {
    let errors = semantic_errors(
        r#"
struct Rng { key: u64, stream: u64, position: u64 }

func main() -> i32 {
    mut rng = Rng { key: 1, stream: 0, position: 0 }
    val r = Tensor::<i32, [2, 2]>::random_normal(&mut rng, 0, 1)
    val u = Tensor::<u8, [2, 2]>::random_uniform(&mut rng, 0, 1)
    return 0
}
"#,
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| matches!(e, TypeError::TensorConstructorNotApplicable { .. }))
            .count(),
        2,
        "expected two inapplicable-constructor errors; got {errors:?}"
    );
}

/// A fill advances its generator, so it takes the generator `&mut`: a value, a shared
/// borrow and a missing generator are refused.
#[test]
fn a_random_fill_takes_its_generator_by_mutable_borrow() {
    let errors = semantic_errors(
        r#"
struct Rng { key: u64, stream: u64, position: u64 }

func main() -> i32 {
    mut rng = Rng { key: 1, stream: 0, position: 0 }
    val a = Tensor::<f32, [2]>::random_normal(&rng, 0.0f32, 1.0f32)
    val b = Tensor::<f32, [2]>::random_uniform(rng, 0.0f32, 1.0f32)
    return 0
}
"#,
    );
    assert_eq!(
        errors
            .iter()
            .filter(|e| matches!(e, TypeError::Mismatch { .. }))
            .count(),
        2,
        "expected two mismatches; got {errors:?}"
    );
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val c = Tensor::<f32, [2]>::random_normal(0.0f32, 1.0f32)
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::ArgumentCountMismatch { .. })),
        "the generator is required; got {errors:?}"
    );
}

/// The prelude's shadowing promise: a program that declares its own `Tensor` keeps the name,
/// so the builtin constructors stand aside for it.
#[test]
fn a_declared_tensor_type_shadows_the_builtin_constructors() {
    let errors = semantic_errors(
        r#"
struct Tensor {
    v: i32
}

impl Tensor {
    func make() -> Tensor {
        return Tensor { v: 7 }
    }
}

func main() -> i32 {
    val t = Tensor::make()
    return t.v
}
"#,
    );
    assert!(errors.is_empty(), "shadowed Tensor; got {errors:?}");
}

/// The `Device` enum these ownership tests need. The unit-test harness type-checks bare
/// source without the prelude, so the program that would get it implicitly has to declare
/// it, which is also what a `@no_prelude` module does.
const DEVICE_DECL: &str = r#"
enum Device {
    CPU,
    GPU(i32)
}
"#;

fn errors_with_device(body: &str) -> Vec<TypeError> {
    semantic_errors(&format!("{DEVICE_DECL}{body}"))
}

#[test]
fn clone_does_not_move_the_tensor() {
    let errors = errors_with_device(
        r#"
func take(t: Tensor<f32, [2, 2]>) -> i32 { return 1 }

func main() -> i32 {
    val a = Tensor::<f32, [2, 2]>::identity()
    val b = a.clone()
    return take(a) + take(b)
}
"#,
    );
    assert!(errors.is_empty(), "clone must not move; got {errors:?}");
}

/// Cloning through a borrow is the copy path for a tensor someone else owns, so it has to
/// hand back an owned `Tensor<T, S>` rather than the borrow it was called on.
#[test]
fn clone_through_a_borrow_yields_an_owned_tensor() {
    let errors = errors_with_device(
        r#"
func take(t: Tensor<f32, [2, 2]>) -> i32 { return 1 }

func copy_of(t: &Tensor<f32, [2, 2]>) -> i32 {
    return take(t.clone())
}

func main() -> i32 {
    return 0
}
"#,
    );
    assert!(errors.is_empty(), "borrowed clone; got {errors:?}");
}

#[test]
fn a_device_transfer_moves_the_receiver() {
    let errors = errors_with_device(
        r#"
func take(t: Tensor<f32, [2, 2]>) -> i32 { return 1 }

func main() -> i32 {
    val a = Tensor::<f32, [2, 2]>::identity()
    val moved = a.to(Device::CPU)
    return take(a)
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::UseOfMovedValue { .. })),
        "`.to` consumes the tensor; got {errors:?}"
    );
}

/// A borrow cannot be consumed, so `.to` is not offered on one; the alternative would be
/// moving a tensor out from under whoever owns it.
#[test]
fn a_device_transfer_is_rejected_on_a_borrow() {
    let errors = errors_with_device(
        r#"
func send(t: &Tensor<f32, [2, 2]>) -> i32 {
    val moved = t.to(Device::CPU)
    return 0
}

func main() -> i32 {
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::MethodNotFound { .. })),
        "`.to` needs a value receiver; got {errors:?}"
    );
}

#[test]
fn a_device_transfer_requires_a_device_argument() {
    let errors = errors_with_device(
        r#"
func main() -> i32 {
    val a = Tensor::<f32, [2, 2]>::identity()
    val moved = a.to(7)
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::Mismatch { .. })),
        "`.to` takes a Device; got {errors:?}"
    );
}

/// An axis given a position is dropped and an axis given a range survives, so
/// naming every axis with a position is what reads one element.
#[test]
fn indexing_every_axis_reads_an_element_and_a_range_keeps_its_axis() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val m: Tensor<i32, [3, 4]> = [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 10, 11]
    ]
    val element: i32 = m[1, 2]
    val row: Tensor<i32, [4]> = m[0, ..]
    val column: Tensor<i32, [3]> = m[.., 1]
    val block: Tensor<i32, [2, 2]> = m[1..3, 2..4]
    val inclusive: Tensor<i32, [2, 3]> = m[0..=1, 0..=2]
    return element
}
"#,
    );
    assert!(
        errors.is_empty(),
        "every index form should check: {errors:?}"
    );
}

#[test]
fn an_index_must_name_every_axis() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val m: Tensor<i32, [2, 3]> = [[1, 2, 3], [4, 5, 6]]
    val bad = m[0]
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorIndexRankMismatch { .. })),
        "a rank-2 tensor takes two arguments; got {errors:?}"
    );
}

#[test]
fn a_constant_position_outside_its_axis_is_rejected() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val m: Tensor<i32, [2, 3]> = [[1, 2, 3], [4, 5, 6]]
    val bad = m[2, 0]
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorIndexOutOfBounds { .. })),
        "axis 0 has extent 2; got {errors:?}"
    );
}

#[test]
fn a_slice_past_the_extent_is_rejected() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val m: Tensor<i32, [2, 3]> = [[1, 2, 3], [4, 5, 6]]
    val bad = m[0..1, 1..9]
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorSliceOutOfRange { .. })),
        "axis 1 has extent 3; got {errors:?}"
    );
}

/// A slice's extents are part of the result's type, so a bound that is only known at
/// run time has no type to produce, unlike a position, which may be any integer.
#[test]
fn a_runtime_slice_bound_is_rejected_while_a_runtime_position_is_not() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val m: Tensor<i32, [2, 3]> = [[1, 2, 3], [4, 5, 6]]
    mut k = 1
    val fine = m[k, k]
    val bad = m[0..1, 0..k]
    return fine
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorSliceBoundNotConstant { .. })),
        "a run-time slice bound has no static extent; got {errors:?}"
    );
    assert_eq!(
        errors.len(),
        1,
        "the run-time position is legal; got {errors:?}"
    );
}

/// Indexing reads through a borrow without consuming the tensor, which is what lets a
/// borrowed weight be inspected inside a loop.
#[test]
fn a_borrowed_tensor_is_indexed_and_not_moved() {
    let errors = semantic_errors(
        r#"
func first(t: &Tensor<i32, [2, 2]>) -> i32 {
    return t[0, 0]
}

func main() -> i32 {
    val m: Tensor<i32, [2, 2]> = [[1, 2], [3, 4]]
    val a = first(&m)
    val b = first(&m)
    return a + b
}
"#,
    );
    assert!(errors.is_empty(), "indexing reads a tensor: {errors:?}");
}

/// A range index is a tensor form: an array takes one integer and offers `.slice`.
#[test]
fn a_range_index_over_an_array_is_rejected() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val xs = [1, 2, 3]
    val bad = xs[0..2]
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorIndexOnNonTensor { .. })),
        "an array is not sliced by an index; got {errors:?}"
    );
}

// `@`: matrix multiplication.

/// Folding a bound past `i128` used to panic the checker on overflow; a bound that does
/// not fold is refused like a run-time one.
#[test]
fn an_overflowing_constant_slice_bound_is_refused_without_a_panic() {
    for bound in [
        "(18446744073709551615 * 18446744073709551615 * 18446744073709551615)..2",
        // Folds to exactly `i128::MAX`, so only the inclusive end's `+ 1` overflows.
        "0..=(9223372036854775808 * 18446744073709551615 + 9223372036854775807)",
    ] {
        let errors = semantic_errors(&format!(
            "func main() -> i32 {{
    val m: Tensor<i32, [4]> = [1, 2, 3, 4]
    val s = m[{bound}]
    return 0
}}"
        ));
        assert!(!errors.is_empty(), "{bound}: expected a refusal");
    }
}

/// BUG-147: a static shape's element count was an unchecked product, so `[2^32, 2^32]`
/// wrapped to an empty tensor (and panicked a debug build), and a single enormous extent
/// reached code generation, which built one constant per element until memory ran out.
#[test]
fn regression_bug_147_a_static_shape_past_the_element_cap_is_rejected() {
    let errors = semantic_errors(
        r#"
func ok(t: &Tensor<f32, [65536, 65535]>) -> i32 { 0 }
func wraps(t: &Tensor<f32, [4294967296, 4294967296]>) -> i32 { 0 }
func main() -> i32 {
    val t = Tensor::<f32, [4611686018427387888]>::zeros()
    0
}
"#,
    );
    assert!(
        matches!(
            errors.as_slice(),
            [
                TypeError::TensorTooLarge { .. },
                TypeError::TensorTooLarge { .. }
            ]
        ),
        "only the two shapes past u32::MAX elements must be rejected; got {errors:?}"
    );
}
