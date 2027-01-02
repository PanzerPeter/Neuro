use crate::{
    bridge::tests::{assert_launches_on_gpu, assert_lowered, mlir_of},
    lower::lower_program,
};

use neuro_hir::{
    AxisNames, HirExpr, HirExprKind, HirFunction, HirItem, HirParam, HirProgram, HirStmt, HirType,
    static_shape,
};
use shared_types::Span;

use ast_types::BinaryOp;

fn span() -> Span {
    Span::new(0, 1)
}

fn tensor(element: HirType, extents: &[usize]) -> HirType {
    HirType::Tensor {
        element: Box::new(element),
        shape: static_shape(extents),
        names: AxisNames::default(),
    }
}

fn variable(name: &str, ty: HirType) -> HirExpr {
    HirExpr::new(HirExprKind::Variable(name.to_string()), ty, span())
}

fn binary(op: BinaryOp, left: HirExpr, right: HirExpr, ty: HirType) -> HirExpr {
    HirExpr::new(
        HirExprKind::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
        },
        ty,
        span(),
    )
}

/// `func f(a: T, b: T) -> T { <body> }` over one tensor type.
fn program_over(ty: HirType, body: Vec<HirStmt>) -> HirProgram {
    HirProgram {
        items: vec![HirItem::Function(HirFunction {
            result_extents: Vec::new(),
            name: "f".to_string(),
            params: vec![
                HirParam {
                    name: "a".to_string(),
                    ty: ty.clone(),
                    span: span(),
                },
                HirParam {
                    name: "b".to_string(),
                    ty: ty.clone(),
                    span: span(),
                },
            ],
            return_type: ty,
            body,
            target: neuro_hir::HirTarget::FollowsOperands,
            span: span(),
        })],
    }
}

/// `return a OP b` for a tensor of `element` shaped `extents`.
fn returns_binary(op: BinaryOp, element: HirType, extents: &[usize]) -> HirProgram {
    let ty = tensor(element, extents);
    let sum = binary(
        op,
        variable("a", ty.clone()),
        variable("b", ty.clone()),
        ty.clone(),
    );

    program_over(
        ty,
        vec![HirStmt::Return {
            value: Some(sum),
            span: span(),
        }],
    )
}

/// `func f(a: A, b: B) -> R { return a + b }`, the shape every broadcast case
/// takes: two operand types that differ from each other and from the result.
fn returns_sum_over(left: HirType, right: HirType, result: HirType) -> HirProgram {
    let sum = binary(
        BinaryOp::Add,
        variable("a", left.clone()),
        variable("b", right.clone()),
        result.clone(),
    );

    HirProgram {
        items: vec![HirItem::Function(HirFunction {
            result_extents: Vec::new(),
            name: "f".to_string(),
            params: vec![
                HirParam {
                    name: "a".to_string(),
                    ty: left,
                    span: span(),
                },
                HirParam {
                    name: "b".to_string(),
                    ty: right,
                    span: span(),
                },
            ],
            return_type: result,
            body: vec![HirStmt::Return {
                value: Some(sum),
                span: span(),
            }],
            target: neuro_hir::HirTarget::FollowsOperands,
            span: span(),
        })],
    }
}

/// A tensor with one `?` axis and one static one, the shape a batch of rows
/// arriving from outside the program takes.
fn dynamic_rows(columns: usize) -> HirType {
    HirType::Tensor {
        element: Box::new(HirType::F32),
        shape: vec![None, Some(columns)],
        names: AxisNames::default(),
    }
}

#[test]
fn lowers_tensor_addition_to_a_linalg_generic() {
    let ir = returns_binary(BinaryOp::Add, HirType::F32, &[2, 3]);
    let ir = lower_program(&ir).expect("tensor addition should lower");

    assert!(
        ir.contains("linalg.generic"),
        "expected a linalg.generic op:\n{ir}"
    );
    assert!(
        ir.contains("tensor.empty"),
        "expected the destination tensor:\n{ir}"
    );
    assert!(
        ir.contains("arith.addf"),
        "expected the element-wise body op:\n{ir}"
    );
    assert!(
        ir.contains("linalg.yield"),
        "expected the body terminator:\n{ir}"
    );
    assert!(
        ir.contains("tensor<2x3xf32>"),
        "expected the mapped tensor type:\n{ir}"
    );
}

#[test]
fn lowers_every_arithmetic_operator() {
    for (op, expected) in [
        (BinaryOp::Add, "arith.addf"),
        (BinaryOp::Subtract, "arith.subf"),
        (BinaryOp::Multiply, "arith.mulf"),
        (BinaryOp::Divide, "arith.divf"),
    ] {
        let ir = lower_program(&returns_binary(op, HirType::F64, &[4]))
            .expect("each operator should lower");
        assert!(ir.contains(expected), "expected {expected}:\n{ir}");
    }
}

#[test]
fn integer_division_follows_the_element_signedness() {
    let signed = lower_program(&returns_binary(BinaryOp::Divide, HirType::I32, &[8]))
        .expect("a signed tensor should lower");
    assert!(signed.contains("arith.divsi"), "expected divsi:\n{signed}");

    let unsigned = lower_program(&returns_binary(BinaryOp::Divide, HirType::U32, &[8]))
        .expect("an unsigned tensor should lower");
    assert!(
        unsigned.contains("arith.divui"),
        "expected divui:\n{unsigned}"
    );
}

#[test]
fn lowers_a_chain_through_a_local_binding() {
    let ty = tensor(HirType::F32, &[2, 2]);
    let sum = binary(
        BinaryOp::Add,
        variable("a", ty.clone()),
        variable("b", ty.clone()),
        ty.clone(),
    );
    let scaled = binary(
        BinaryOp::Multiply,
        variable("sum", ty.clone()),
        variable("b", ty.clone()),
        ty.clone(),
    );

    let program = program_over(
        ty.clone(),
        vec![
            HirStmt::VarDecl {
                name: "sum".to_string(),
                ty,
                init: Some(sum),
                mutable: false,
                span: span(),
            },
            HirStmt::Return {
                value: Some(scaled),
                span: span(),
            },
        ],
    );

    let ir = lower_program(&program).expect("a two-step body should lower");
    assert_eq!(
        ir.matches("linalg.generic").count(),
        2,
        "expected one generic per operator:\n{ir}"
    );
}

#[test]
fn rank_zero_tensors_lower_without_an_iterator() {
    let ir = lower_program(&returns_binary(BinaryOp::Add, HirType::F32, &[]))
        .expect("a rank-0 tensor should lower");

    assert!(ir.contains("tensor<f32>"), "expected a rank-0 type:\n{ir}");
    assert!(
        ir.contains("iterator_types = []"),
        "expected no iterators:\n{ir}"
    );
}

#[test]
fn a_size_one_axis_is_stretched_across_the_result() {
    let result = tensor(HirType::F32, &[2, 3]);
    let row = tensor(HirType::F32, &[1, 3]);

    let ir = lower_program(&returns_sum_over(result.clone(), row, result))
        .expect("a size-1 axis should broadcast");
    assert!(
        ir.contains("affine_map<(d0, d1) -> (0, d1)>"),
        "expected the stretched axis to read index 0:\n{ir}"
    );
    assert!(
        ir.contains("affine_map<(d0, d1) -> (d0, d1)>"),
        "expected the other operand to keep its identity map:\n{ir}"
    );
}

#[test]
fn a_lower_rank_operand_aligns_at_the_trailing_axis() {
    let result = tensor(HirType::F32, &[2, 3]);
    let row = tensor(HirType::F32, &[3]);

    let ir = lower_program(&returns_sum_over(result.clone(), row, result))
        .expect("a lower-rank operand should broadcast");
    assert!(
        ir.contains("affine_map<(d0, d1) -> (d1)>"),
        "expected the operand to supply the innermost axis only:\n{ir}"
    );
}

#[test]
fn a_scalar_operand_broadcasts_with_an_empty_map() {
    let result = tensor(HirType::F32, &[2, 3]);

    let ir = lower_program(&returns_sum_over(result.clone(), HirType::F32, result))
        .expect("a scalar operand should broadcast");
    assert!(
        ir.contains("affine_map<(d0, d1) -> ()>"),
        "expected the scalar to be read at every point:\n{ir}"
    );
    assert!(
        ir.contains("arith.addf"),
        "expected the element-wise body op:\n{ir}"
    );
}

#[test]
fn a_dynamic_extent_sizes_its_destination_from_an_operand() {
    let ty = dynamic_rows(4);

    let ir = lower_program(&returns_sum_over(ty.clone(), ty.clone(), ty))
        .expect("a `?` axis should lower");
    assert!(
        ir.contains("tensor.dim"),
        "expected the extent read off an operand:\n{ir}"
    );
    assert!(
        ir.contains("tensor.empty("),
        "expected the destination to take a size operand:\n{ir}"
    );
    assert!(
        ir.contains("linalg.generic"),
        "expected the body to lower:\n{ir}"
    );
}

#[test]
fn an_extent_unprovable_against_a_dynamic_axis_stays_a_declaration() {
    // A `?` operand extent may or may not be 1 at run time. Stretching it on
    // the chance that it is would silently read the wrong element.
    let program = returns_sum_over(
        dynamic_rows(4),
        tensor(HirType::F32, &[4]),
        tensor(HirType::F32, &[2, 4]),
    );

    let ir = lower_program(&program).expect("the function should still declare");
    assert!(
        !ir.contains("linalg.generic"),
        "expected no body for an unprovable extent:\n{ir}"
    );
    assert!(
        ir.contains("private"),
        "expected the external declaration:\n{ir}"
    );
}

#[test]
fn a_stretched_extent_other_than_one_stays_a_declaration() {
    let program = returns_sum_over(
        tensor(HirType::F32, &[2, 3]),
        tensor(HirType::F32, &[2]),
        tensor(HirType::F32, &[2, 3]),
    );

    let ir = lower_program(&program).expect("the function should still declare");
    assert!(
        !ir.contains("linalg.generic"),
        "expected no body for an incompatible extent:\n{ir}"
    );
}

#[test]
fn an_operand_outranking_the_result_stays_a_declaration() {
    let program = returns_sum_over(
        tensor(HirType::F32, &[3]),
        tensor(HirType::F32, &[2, 3]),
        tensor(HirType::F32, &[3]),
    );

    let ir = lower_program(&program).expect("the function should still declare");
    assert!(
        !ir.contains("linalg.generic"),
        "expected no body for an over-ranked operand:\n{ir}"
    );
}

#[test]
fn a_differing_element_type_stays_a_declaration() {
    // There is no implicit conversion in the language, so a mixed-element
    // operation is a frontend error rather than something to lower.
    let program = returns_sum_over(
        tensor(HirType::F32, &[4]),
        tensor(HirType::F64, &[4]),
        tensor(HirType::F32, &[4]),
    );

    let ir = lower_program(&program).expect("the function should still declare");
    assert!(
        !ir.contains("linalg.generic"),
        "expected no body for mixed element types:\n{ir}"
    );
}

/// `func f(a: Tensor<T, [M, K]>, b: Tensor<T, [K, N]>) -> Tensor<T, [M, N]> { return a @ b }`
fn returns_product(element: HirType, m: usize, k: usize, n: usize) -> HirProgram {
    returns_batched_product(element, (&[m, k], &[k, n]), &[m, n])
}

fn returns_batched_product(
    element: HirType,
    (left, right): (&[usize], &[usize]),
    result: &[usize],
) -> HirProgram {
    let left = tensor(element.clone(), left);
    let right = tensor(element.clone(), right);
    let result = tensor(element, result);
    let product = binary(
        BinaryOp::MatMul,
        variable("a", left.clone()),
        variable("b", right.clone()),
        result.clone(),
    );

    HirProgram {
        items: vec![HirItem::Function(HirFunction {
            result_extents: Vec::new(),
            name: "f".to_string(),
            params: vec![
                HirParam {
                    name: "a".to_string(),
                    ty: left,
                    span: span(),
                },
                HirParam {
                    name: "b".to_string(),
                    ty: right,
                    span: span(),
                },
            ],
            return_type: result,
            body: vec![HirStmt::Return {
                value: Some(product),
                span: span(),
            }],
            target: neuro_hir::HirTarget::FollowsOperands,
            span: span(),
        })],
    }
}

#[test]
fn lowers_a_matrix_product_to_a_contracting_linalg_generic() {
    let ir = lower_program(&returns_product(HirType::F32, 2, 3, 4))
        .expect("a matrix product should lower");

    assert!(
        ir.contains("affine_map<(d0, d1, d2) -> (d0, d2)>"),
        "expected the left operand to read a row:\n{ir}"
    );
    assert!(
        ir.contains("affine_map<(d0, d1, d2) -> (d2, d1)>"),
        "expected the right operand to read a column:\n{ir}"
    );
    assert!(
        ir.contains("affine_map<(d0, d1, d2) -> (d0, d1)>"),
        "expected the accumulator to walk the result:\n{ir}"
    );
    assert!(
        ir.contains(r#""parallel", "parallel", "reduction""#),
        "expected the contracted axis to reduce, and only it:\n{ir}"
    );
    assert!(
        ir.contains("math.fma"),
        "expected a fused multiply-add body:\n{ir}"
    );
    assert!(
        ir.contains("tensor<2x4xf32>"),
        "expected the contracted result type:\n{ir}"
    );
}

/// The batch axes lead the index space; a stretched one reads index 0 and a missing one
/// is not read at all.
#[test]
fn a_batched_product_walks_its_batch_axes() {
    let program = returns_batched_product(HirType::F32, (&[2, 1, 3, 4], &[4, 5]), &[2, 1, 3, 5]);
    let ir = lower_program(&program).expect("a batched product should lower");
    let stretched = returns_batched_product(HirType::F32, (&[1, 3, 4], &[2, 4, 5]), &[2, 3, 5]);
    let stretched = lower_program(&stretched).expect("a stretched batch should lower");

    assert!(
        ir.contains("affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d4)>")
            && ir.contains("affine_map<(d0, d1, d2, d3, d4) -> (d4, d3)>"),
        "expected batch axes in front of the matrix maps:\n{ir}"
    );
    assert!(
        stretched.contains("affine_map<(d0, d1, d2, d3) -> (0, d1, d3)>")
            && stretched.contains("affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>"),
        "expected the stretched batch axis to read index 0:\n{stretched}"
    );
    assert!(
        stretched.contains(r#""parallel", "parallel", "parallel", "reduction""#),
        "expected one reduction, after the batch and matrix axes:\n{stretched}"
    );
}

/// A reduction READS its destination at every point, so an uninitialized
/// `tensor.empty` would start each sum from whatever was already there.
#[test]
fn a_matrix_product_zeroes_its_destination_first() {
    let ir = lower_program(&returns_product(HirType::F32, 2, 2, 2))
        .expect("a matrix product should lower");

    let fill = ir
        .find("arith.constant")
        .expect("expected the element's zero");
    let product = ir.find(r#""reduction""#).expect("expected the contraction");
    assert!(fill < product, "the fill must precede the product:\n{ir}");
    assert!(
        ir.contains("0.000000e+00"),
        "expected a zero of the element type:\n{ir}"
    );
}

#[test]
fn an_integer_matrix_product_checks_its_multiply_and_its_add() {
    let ir = lower_program(&returns_product(HirType::I32, 2, 2, 2))
        .expect("a matrix product should lower");

    assert!(
        ir.contains("llvm.intr.smul.with.overflow") && ir.contains("llvm.intr.sadd.with.overflow"),
        "expected the checked multiply-accumulate:\n{ir}"
    );
    assert!(
        ir.contains("memref<1xi64>"),
        "a checked body takes its status word:\n{ir}"
    );
}

#[test]
fn an_unsigned_element_takes_the_unsigned_checks() {
    let ir = lower_program(&returns_binary(BinaryOp::Subtract, HirType::U8, &[4]))
        .expect("an unsigned subtraction should lower");
    assert!(ir.contains("llvm.intr.usub.with.overflow"), "{ir}");

    let ir = lower_program(&returns_binary(BinaryOp::Divide, HirType::U16, &[4]))
        .expect("an unsigned division should lower");
    assert!(
        ir.contains("arith.divui") && !ir.contains("arith.divsi"),
        "{ir}"
    );
}

#[test]
fn a_float_body_takes_no_status_word() {
    let ir = lower_program(&returns_binary(BinaryOp::Divide, HirType::F32, &[4]))
        .expect("a float division should lower");
    assert!(
        !ir.contains("memref<1xi64>") && !ir.contains("scf.if"),
        "{ir}"
    );
}

/// `@` over a dynamic row axis: the destination takes the run-time row count from the left
/// operand, and the contraction is the static one.
#[test]
fn a_dynamic_row_axis_sizes_a_matrix_product() {
    let left = dynamic_rows(3);
    let right = tensor(HirType::F32, &[3, 4]);
    let result = HirType::Tensor {
        element: Box::new(HirType::F32),
        shape: vec![None, Some(4)],
        names: AxisNames(vec![None, None]),
    };
    let program = binary_over(BinaryOp::MatMul, left, right, result);
    let ir = mlir_of(&program);

    assert!(
        ir.contains("tensor.dim"),
        "the rows come from the left operand:\n{ir}"
    );
    assert!(ir.contains(r#""reduction""#), "{ir}");
    assert_lowered(&program);
    assert_launches_on_gpu(&program);
}

/// A dynamic contracted axis has no size of its own in the destination, which `linalg` takes
/// from the operands, and the schedule keeps the naive nest rather than tiling it.
#[test]
fn a_dynamic_contracted_axis_is_the_operands_trip_count() {
    let left = HirType::Tensor {
        element: Box::new(HirType::F32),
        shape: vec![Some(2), None],
        names: AxisNames::default(),
    };
    let right = dynamic_rows(4);
    let result = tensor(HirType::F32, &[2, 4]);
    let program = binary_over(BinaryOp::MatMul, left, right, result);

    let ir = mlir_of(&program);
    assert!(ir.contains(r#""reduction""#), "{ir}");
    assert!(
        !ir.contains("neuro.tiles"),
        "a dynamic contraction is not tiled:\n{ir}"
    );
    assert_lowered(&program);
    assert_launches_on_gpu(&program);
}

/// A dynamic batch axis leads the index space and is walked by both operands, as a static
/// one is, so the contraction runs over every batch element.
#[test]
fn a_dynamic_batch_axis_leads_the_index_space() {
    let left = HirType::Tensor {
        element: Box::new(HirType::F32),
        shape: vec![None, Some(2), Some(3)],
        names: AxisNames::default(),
    };
    let right = HirType::Tensor {
        element: Box::new(HirType::F32),
        shape: vec![None, Some(3), Some(4)],
        names: AxisNames::default(),
    };
    let result = HirType::Tensor {
        element: Box::new(HirType::F32),
        shape: vec![None, Some(2), Some(4)],
        names: AxisNames::default(),
    };
    let program = binary_over(BinaryOp::MatMul, left, right, result);

    let ir = mlir_of(&program);
    assert!(
        ir.contains("affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>")
            && ir.contains("affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>"),
        "{ir}"
    );
    assert_lowered(&program);
    assert_launches_on_gpu(&program);
}

/// An element-wise operation over a dynamic axis sizes its destination from the operand that
/// walks it, and a lower-rank operand still aligns at the trailing axis.
#[test]
fn a_dynamic_broadcast_extends_rank_without_stretching_the_dynamic_axis() {
    let matrix = dynamic_rows(3);
    let row = tensor(HirType::F32, &[3]);
    let program = returns_sum_over(matrix.clone(), row, matrix);

    let ir = mlir_of(&program);
    assert!(
        ir.contains("affine_map<(d0, d1) -> (d1)>") && ir.contains("tensor.dim"),
        "{ir}"
    );
    assert_lowered(&program);
    assert_launches_on_gpu(&program);
}

#[test]
fn a_dynamic_scalar_broadcast_lowers() {
    let vector = HirType::Tensor {
        element: Box::new(HirType::F32),
        shape: vec![None],
        names: AxisNames::default(),
    };
    let program = returns_sum_over(vector.clone(), HirType::F32, vector);

    let ir = mlir_of(&program);
    assert!(ir.contains("affine_map<(d0) -> ()>"), "{ir}");
    assert_lowered(&program);
    assert_launches_on_gpu(&program);
}

/// An integer division over a dynamic axis reports its element's position, which is a
/// run-time row-major index: the extents it multiplies by are read off the operands.
#[test]
fn a_dynamic_integer_division_takes_its_position_from_the_run_time_extents() {
    let ty = HirType::Tensor {
        element: Box::new(HirType::I32),
        shape: vec![None, Some(3)],
        names: AxisNames::default(),
    };
    let program = returns_binary_over(BinaryOp::Divide, ty);

    let ir = mlir_of(&program);
    assert!(
        ir.contains("memref<1xi64>") && ir.contains("linalg.index") && ir.contains("tensor.dim"),
        "a checked division reads its run-time position:\n{ir}"
    );
    assert_lowered(&program);
    assert_launches_on_gpu(&program);
}

/// `returns_binary` over a tensor of `ty`, which may be dynamic.
fn returns_binary_over(op: BinaryOp, ty: HirType) -> HirProgram {
    let sum = binary(
        op,
        variable("a", ty.clone()),
        variable("b", ty.clone()),
        ty.clone(),
    );
    program_over(
        ty,
        vec![HirStmt::Return {
            value: Some(sum),
            span: span(),
        }],
    )
}

/// `func f(a: L, b: R) -> T { return a @ b }` over possibly dynamic operands.
fn binary_over(op: BinaryOp, left: HirType, right: HirType, result: HirType) -> HirProgram {
    let product = binary(
        op,
        variable("a", left.clone()),
        variable("b", right.clone()),
        result.clone(),
    );
    HirProgram {
        items: vec![HirItem::Function(HirFunction {
            result_extents: Vec::new(),
            name: "f".to_string(),
            params: vec![
                HirParam {
                    name: "a".to_string(),
                    ty: left,
                    span: span(),
                },
                HirParam {
                    name: "b".to_string(),
                    ty: right,
                    span: span(),
                },
            ],
            return_type: result,
            body: vec![HirStmt::Return {
                value: Some(product),
                span: span(),
            }],
            target: neuro_hir::HirTarget::FollowsOperands,
            span: span(),
        })],
    }
}

#[test]
fn a_scalar_body_stays_a_declaration() {
    // Scalar arithmetic stays on the LLVM backend.
    let program = HirProgram {
        items: vec![HirItem::Function(HirFunction {
            result_extents: Vec::new(),
            name: "add".to_string(),
            params: vec![
                HirParam {
                    name: "a".to_string(),
                    ty: HirType::I32,
                    span: span(),
                },
                HirParam {
                    name: "b".to_string(),
                    ty: HirType::I32,
                    span: span(),
                },
            ],
            return_type: HirType::I32,
            body: vec![HirStmt::Return {
                value: Some(binary(
                    BinaryOp::Add,
                    variable("a", HirType::I32),
                    variable("b", HirType::I32),
                    HirType::I32,
                )),
                span: span(),
            }],
            target: neuro_hir::HirTarget::FollowsOperands,
            span: span(),
        })],
    };

    let ir = lower_program(&program).expect("a scalar function should still declare");
    assert!(
        !ir.contains("linalg.generic"),
        "expected scalar arithmetic to stay on inkwell:\n{ir}"
    );
}
