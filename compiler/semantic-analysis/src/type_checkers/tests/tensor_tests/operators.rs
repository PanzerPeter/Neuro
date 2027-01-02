// Operators over tensors: compound assignment, broadcasting and the matrix product.

use crate::errors::TypeError;
use crate::type_checkers::tests::semantic_errors;

#[test]
fn a_compound_assignment_accepts_an_owned_and_a_borrowed_operand() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    mut w: Tensor<f32, [2, 2]> = [[1.0, 2.0], [3.0, 4.0]]
    val g: Tensor<f32, [2, 2]> = [[0.5, 0.5], [0.5, 0.5]]
    w -= &g
    w += Tensor::<f32, [2, 2]>::ones()
    w *= &g
    w /= &g
    w %= &g
    return 0
}
"#,
    );
    assert!(
        errors.is_empty(),
        "every arithmetic compound assignment applies to a tensor; got {errors:?}"
    );
}

#[test]
fn a_borrowed_operand_survives_the_compound_assignment() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    mut w: Tensor<f32, [2]> = [1.0, 2.0]
    val g: Tensor<f32, [2]> = [0.5, 0.5]
    w += &g
    w += &g
    return 0
}
"#,
    );
    assert!(
        errors.is_empty(),
        "a borrowed operand is read, not consumed; got {errors:?}"
    );
}

#[test]
fn an_owned_operand_is_consumed_by_the_compound_assignment() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    mut w: Tensor<f32, [2]> = [1.0, 2.0]
    val g: Tensor<f32, [2]> = [0.5, 0.5]
    w += g
    w += g
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::UseOfMovedValue { .. })),
        "an owned operand moves into the update; got {errors:?}"
    );
}

#[test]
fn a_compound_assignment_rejects_an_operand_that_does_not_broadcast() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    mut w: Tensor<f32, [2, 2]> = [[1.0, 2.0], [3.0, 4.0]]
    val g: Tensor<f32, [3, 3]> = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ]
    w += &g
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorBroadcastMismatch { .. })),
        "a [3, 3] neither matches a [2, 2] nor stretches to it; got {errors:?}"
    );
}

#[test]
fn a_compound_assignment_requires_a_mut_target() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val w: Tensor<f32, [2]> = [1.0, 2.0]
    val g: Tensor<f32, [2]> = [0.5, 0.5]
    w += &g
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::AssignToImmutable { .. })),
        "an in-place update needs an exclusive borrow; got {errors:?}"
    );
}

#[test]
fn a_compound_assignment_rejects_an_element_type_without_arithmetic() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    mut w: Tensor<bool, [2]> = [true, false]
    val g: Tensor<bool, [2]> = [false, false]
    w += &g
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorElementNotArithmetic { .. })),
        "a bool element has no arithmetic; got {errors:?}"
    );
}

#[test]
fn a_compound_assignment_cannot_take_its_own_target_as_the_operand() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    mut w: Tensor<f32, [2]> = [1.0, 2.0]
    w += w
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::UseOfMovedValue { .. })),
        "the operand moved the target it updates; got {errors:?}"
    );
}

#[test]
fn a_by_value_operator_yields_a_tensor_of_the_joined_shape() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val a: Tensor<i32, [2, 3]> = [[1, 2, 3], [4, 5, 6]]
    val b: Tensor<i32, [2, 3]> = [[1, 1, 1], [1, 1, 1]]
    val sum: Tensor<i32, [2, 3]> = a + b
    return sum[0, 0]
}
"#,
    );
    assert!(errors.is_empty(), "equal shapes add; got {errors:?}");
}

#[test]
fn every_arithmetic_operator_is_defined_on_tensors() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val a: Tensor<i32, [2]> = [6, 8]
    val b: Tensor<i32, [2]> = [2, 2]
    val sum = &a + &b
    val diff = &a - &b
    val prod = &a * &b
    val quot = &a / &b
    val rem = &a % &b
    return sum[0] + diff[0] + prod[0] + quot[0] + rem[0]
}
"#,
    );
    assert!(errors.is_empty(), "the arithmetic family; got {errors:?}");
}

/// The borrowed form is what keeps a weight inside a training loop: the operator reads
/// its operands rather than consuming them, so both bindings survive the expression.
#[test]
fn borrowed_operands_are_read_rather_than_moved() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val a: Tensor<i32, [2]> = [1, 2]
    val b: Tensor<i32, [2]> = [3, 4]
    val first = &a + &b
    val second = &a * &b
    return first[0] + second[0]
}
"#,
    );
    assert!(errors.is_empty(), "borrowed operands; got {errors:?}");
}

#[test]
fn an_owned_operand_moves_into_the_result() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val a: Tensor<i32, [2]> = [1, 2]
    val b: Tensor<i32, [2]> = [3, 4]
    val sum = a + b
    return a[0]
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::UseOfMovedValue { .. })),
        "a by-value operand is consumed; got {errors:?}"
    );
}

#[test]
fn a_size_one_axis_and_a_lower_rank_operand_broadcast() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val m: Tensor<i32, [2, 3]> = [[1, 2, 3], [4, 5, 6]]
    val row: Tensor<i32, [3]> = [10, 20, 30]
    val col: Tensor<i32, [2, 1]> = [[100], [200]]
    val wide: Tensor<i32, [2, 3]> = &m + &row
    val tall: Tensor<i32, [2, 3]> = &m + &col
    return wide[0, 0] + tall[0, 0]
}
"#,
    );
    assert!(errors.is_empty(), "broadcast shapes; got {errors:?}");
}

#[test]
fn an_extent_neither_equal_nor_one_is_rejected() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val a: Tensor<i32, [2]> = [1, 2]
    val b: Tensor<i32, [3]> = [1, 2, 3]
    val sum = &a + &b
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorBroadcastMismatch { .. })),
        "a [2] neither matches a [3] nor stretches to it; got {errors:?}"
    );
}

/// The scalar may sit on either side, so `lr * grad` reads as it does on paper. An
/// unsuffixed literal takes the element's type rather than the language default, which
/// is what makes both spellings work without a suffix.
#[test]
fn a_scalar_broadcasts_from_either_side() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val matrix: Tensor<f32, [2, 2]> = [[1.0, 2.0], [3.0, 4.0]]
    val scaled: Tensor<f32, [2, 2]> = &matrix * 2.0
    val shrunk: Tensor<f32, [2, 2]> = 0.5 * matrix
    return 0
}
"#,
    );
    assert!(errors.is_empty(), "scalar broadcast; got {errors:?}");
}

#[test]
fn a_scalar_of_the_wrong_type_is_rejected() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val matrix: Tensor<f32, [2, 2]> = [[1.0, 2.0], [3.0, 4.0]]
    val bad = &matrix * 2.0f64
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::Mismatch { .. })),
        "a scalar is broadcast, not converted; got {errors:?}"
    );
}

#[test]
fn a_comparison_answers_a_mask_and_an_ordering_of_masks_is_refused() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val a: Tensor<i32, [2]> = [1, 2]
    val b: Tensor<i32, [2]> = [3, 4]
    val worse: Tensor<bool, [2]> = &a < &b
    val nonsense = &worse < &worse
    return 0
}
"#,
    );
    assert!(
        matches!(errors.as_slice(), [TypeError::TensorMaskOperand { op, .. }] if op == "<"),
        "a comparison answers a mask, which has no order; got {errors:?}"
    );
}

/// A half-precision tensor has elementwise arithmetic, matmul, a half scalar broadcast,
/// compound assignment and reductions, although its scalar has none: the scalar
/// restriction stops at tensor ops. All of them were refused.
#[test]
fn test_bug_073_a_half_precision_tensor_has_arithmetic_and_reductions() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val a: Tensor<f16, [2]> = [1.0f16, 2.0f16]
    mut w: Tensor<bf16, [2, 2]> = [[1.0bf16, 2.0bf16], [3.0bf16, 4.0bf16]]
    val sum = &a + &a
    val scaled = &a * 2.0f16
    val product = &w @ &w
    w += &product
    val total: f16 = sum.sum()
    val mean: bf16 = w.mean()
    val rows = w.max(axis: 1)
    return 0
}
"#,
    );
    assert!(errors.is_empty(), "{errors:?}");
}

/// A half-precision scalar has the operators `f32` has, and a bare literal beside one
/// takes its type.
#[test]
fn a_half_precision_scalar_has_arithmetic() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val a = 1.0f16
    val b: bf16 = 0.5
    val c = -a + a * 2.0 - 0.5 * a
    val d = b / b % 3.0
    val e: bool = c < a && d >= b
    return 0
}
"#,
    );
    assert!(errors.is_empty(), "{errors:?}");
}

/// No implicit widening: an `f16` and an `f32` do not combine.
#[test]
fn a_half_precision_scalar_does_not_mix_with_f32() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val a = 1.0f16
    val b = a + 1.0f32
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::Mismatch { .. })),
        "{errors:?}"
    );
}

/// Compound assignment takes the by-value operator's broadcast rules.
#[test]
fn a_compound_assignment_broadcasts_a_scalar_and_a_lower_rank_operand() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    mut w: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    val row: Tensor<f32, [3]> = [1.0, 1.0, 1.0]
    w *= 2.0
    w += &row
    return 0
}
"#,
    );
    assert!(errors.is_empty(), "compound broadcast; got {errors:?}");
}

/// A tensor has no bitwise operators, so the bitwise compound forms are rejected
/// rather than handed to a lowering that has no element operation for them.
#[test]
fn a_bitwise_compound_assignment_on_a_tensor_is_rejected() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    mut w: Tensor<i32, [3]> = [1, 2, 3]
    w &= 1
    w <<= 2
    return 0
}
"#,
    );
    let ops: Vec<_> = errors
        .iter()
        .filter_map(|e| match e {
            TypeError::InvalidBinaryOperator { op, .. } => Some(op.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(ops, ["&=", "<<="], "got {errors:?}");
}

/// The in-place update writes back into the target's own buffer, so an operand may be
/// stretched up to the target's shape but never past it.
#[test]
fn a_compound_assignment_rejects_an_operand_wider_than_its_target() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    mut row: Tensor<i32, [3]> = [1, 2, 3]
    val grid: Tensor<i32, [2, 3]> = [[1, 1, 1], [2, 2, 2]]
    row += &grid
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorBroadcastMismatch { .. })),
        "the result has nowhere to go; got {errors:?}"
    );
}

#[test]
fn a_matrix_product_contracts_the_inner_axis() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val a: Tensor<i32, [2, 3]> = [[1, 2, 3], [4, 5, 6]]
    val b: Tensor<i32, [3, 2]> = [[1, 2], [3, 4], [5, 6]]
    val c: Tensor<i32, [2, 2]> = &a @ &b
    return c[0, 0]
}
"#,
    );
    assert!(
        errors.is_empty(),
        "`[2, 3] @ [3, 2]` is `[2, 2]`; got {errors:?}"
    );
}

/// The shape parameters make `K` a compile-time check written once, not per call site.
#[test]
fn a_matrix_product_checks_a_shape_parameter_at_the_declaration() {
    let errors = semantic_errors(
        r#"
func product<M, N, K>(a: Tensor<f32, [M, K]>, b: Tensor<f32, [K, N]>) -> Tensor<f32, [M, N]> {
    return a @ b
}

func main() -> i32 {
    return 0
}
"#,
    );
    assert!(
        errors.is_empty(),
        "a repeated `K` contracts; got {errors:?}"
    );
}

#[test]
fn a_matrix_product_rejects_a_disagreeing_inner_axis() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val a: Tensor<i32, [2, 3]> = [[1, 2, 3], [4, 5, 6]]
    val b: Tensor<i32, [2, 3]> = [[1, 2, 3], [4, 5, 6]]
    val c = a @ b
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorMatMulMismatch { .. })),
        "3 does not meet 2; got {errors:?}"
    );
}

/// `@` does not broadcast and has no vector form: a rank-1 operand has no inner axis.
#[test]
fn a_matrix_product_rejects_an_operand_that_is_not_rank_two() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val a: Tensor<i32, [3]> = [1, 2, 3]
    val b: Tensor<i32, [3]> = [1, 2, 3]
    val c = a @ b
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorMatMulMismatch { .. })),
        "a rank-1 operand has no inner axis; got {errors:?}"
    );
}

/// A scalar stretches across an element-wise operator; it has nothing to contract.
#[test]
fn a_matrix_product_rejects_a_scalar_operand() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val a: Tensor<i32, [2, 2]> = [[1, 2], [3, 4]]
    val c = a @ 2
    return 0
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, TypeError::TensorMatMulMismatch { .. })),
        "a scalar has no inner axis; got {errors:?}"
    );
}

/// A dynamic row count is free in a product, and a dynamic contracted axis joins only
/// the same name on the other operand.
#[test]
fn a_matrix_product_contracts_a_dynamic_axis_only_with_its_own_name() {
    let errors = semantic_errors(
        r#"
func widen(t: Tensor<i32, [2, 2]>) -> Tensor<i32, [?, 2]> {
    return t
}

func main() -> i32 {
    val a = widen(Tensor::<i32, [2, 2]>::ones())
    val b: Tensor<i32, [2, 2]> = [[1, 0], [0, 1]]
    val c = a @ b
    return 0
}
"#,
    );
    assert!(errors.is_empty(), "a dynamic row count; got {errors:?}");
}

/// `impl MatMul for T` is the user-type half of the operator-to-trait mapping. The
/// receiver is `Copy` because every operator trait's is, which is the R1 value-model
/// limitation rather than anything to do with `@`.
#[test]
fn a_user_type_dispatches_the_operator_to_its_matmul_impl() {
    let errors = semantic_errors(
        r#"
@derive(Copy, Clone)
struct Rotation {
    turns: i32
}

impl MatMul for Rotation {
    type Output = Rotation

    func matmul(self, rhs: Rotation) -> Rotation {
        return Rotation { turns: self.turns + rhs.turns }
    }
}

func main() -> i32 {
    val a = Rotation { turns: 1 }
    val b = Rotation { turns: 2 }
    val c = a @ b
    return c.turns
}
"#,
    );
    assert!(
        errors.is_empty(),
        "`@` dispatches to `MatMul`; got {errors:?}"
    );
}

/// A by-value tensor operator consumes both operands, so naming one binding on both
/// sides moves it twice. Both operands are type-checked before either move is
/// recorded, so the right one used to be read while the binding still looked owned:
/// the program compiled and handed codegen two owners of one buffer.
#[test]
fn the_same_binding_on_both_sides_of_a_by_value_operator_is_a_move_twice() {
    for op in ["+", "-", "*", "@"] {
        let errors = semantic_errors(&format!(
            r#"
func main() -> i32 {{
    val a: Tensor<i32, [2, 2]> = [[1, 2], [3, 4]]
    val c = a {op} a
    return c[0, 0]
}}
"#
        ));
        assert!(
            errors
                .iter()
                .any(|e| matches!(e, TypeError::UseOfMovedValue { .. })),
            "expected a use-after-move for `a {op} a`; got {errors:?}"
        );
    }
}

/// The borrowed form is the one that is meant to work: it owns nothing to move, so
/// the same binding may appear on both sides.
#[test]
fn the_same_binding_on_both_sides_of_a_borrowed_operator_is_accepted() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val a: Tensor<i32, [2, 2]> = [[1, 2], [3, 4]]
    val c = &a + &a
    return c[0, 0]
}
"#,
    );
    assert!(errors.is_empty(), "expected no errors; got {errors:?}");
}

/// A move that predates the expression is reported where the operand is read. The
/// check above must not report it a second time.
#[test]
fn an_operand_moved_before_the_operator_is_reported_once() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val a: Tensor<i32, [2]> = [1, 2]
    val b: Tensor<i32, [2]> = [3, 4]
    val c = a + b
    val d = a + b
    return c[0] + d[0]
}
"#,
    );
    let moves = errors
        .iter()
        .filter(|e| matches!(e, TypeError::UseOfMovedValue { .. }))
        .count();
    assert_eq!(moves, 2, "expected one per moved operand; got {errors:?}");
}

/// The by-value operators and the in-place update share one diagnostic; each names its own
/// operator, where the message used to call `a + b` a compound assignment `+=`.
#[test]
fn test_bug_074_the_element_diagnostic_names_the_operator_written() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val a: Tensor<bool, [2]> = [true, false]
    mut w: Tensor<bool, [2]> = [true, true]
    val c = &a + &a
    w += &a
    return 0
}
"#,
    );
    let ops: Vec<&str> = errors
        .iter()
        .filter_map(|e| match e {
            TypeError::TensorElementNotArithmetic { op, .. } => Some(op.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(ops, ["+", "+="], "got {errors:?}");
}
