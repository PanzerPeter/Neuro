use crate::{
    GpuTarget,
    bridge::tests::{assert_launches_on_gpu, assert_lowered, mlir_of, operand, tensor_of},
    lower_for_gpu, lower_for_link,
};

use neuro_hir::{
    HirExpr, HirExprKind, HirFunction, HirItem, HirParam, HirProgram, HirReduceOp, HirStmt,
    HirTarget, HirType,
};
use shared_types::Span;

/// A program with a transfer, so lowering outlines its operations. The harness binds
/// no named arguments, so an axis is positional.
fn program(body: &str) -> HirProgram {
    let source = format!(
        "enum Device {{\n    CPU,\n    GPU(i32)\n}}\n\nfunc main() -> i32 {{\n    val m: Tensor<f32, [37, 19]> = Tensor::ones()\n    val g = m.clone().to(Device::GPU(0))\n{body}\n    return 0\n}}\n"
    );
    let ast = syntax_parsing::parse(&source).expect("the program parses");
    hir_lowering::lower_program(&ast).expect("the program lowers to HIR")
}

fn nvidia() -> GpuTarget {
    GpuTarget::Nvidia {
        chip: "sm_80".to_string(),
    }
}

fn outlined(program: &HirProgram) -> usize {
    program
        .items
        .iter()
        .filter(
            |item| matches!(item, HirItem::Function(f) if f.target == HirTarget::FollowsOperands),
        )
        .count()
}

#[test]
fn every_reduction_becomes_a_kernel_per_step() {
    for (body, launches) in [
        ("    val r = g.sum(1)", 2),
        ("    val r = g.mean(0)", 3),
        ("    val r = g.max()", 2),
        ("    val r = g.min(1)", 2),
    ] {
        let program = program(body);
        let bodies = lower_for_gpu(&program, &nvidia(), crate::Overflow::Checked)
            .expect("a reduction lowers");
        assert_eq!(bodies.functions.len(), 1, "`{body}`");
        let ir = &bodies.llvm_ir;
        assert_eq!(
            ir.matches("call void @mgpuLaunchKernel").count(),
            launches,
            "`{body}`: a seed, a fold, and a mean's division:\n{ir}"
        );
    }
}

#[test]
fn a_run_longer_than_the_lanes_folds_its_lanes_first() {
    // One more kernel than a short run: the lane partials, then the seed and the fold
    // over the lane axis (and a mean's division).
    for (shape, body, launches) in [
        ("[5000]", "    val r = g.sum()", 3),
        ("[3, 9000]", "    val r = g.mean(1)", 4),
        ("[9000, 3]", "    val r = g.max(0)", 3),
        ("[4096, 2]", "    val r = g.sum(0)", 2),
    ] {
        let source = format!(
            "enum Device {{\n    CPU,\n    GPU(i32)\n}}\n\nfunc main() -> i32 {{\n    val m: Tensor<f32, {shape}> = Tensor::ones()\n    val g = m.clone().to(Device::GPU(0))\n{body}\n    return 0\n}}\n"
        );
        let ast = syntax_parsing::parse(&source).expect("the program parses");
        let program = hir_lowering::lower_program(&ast).expect("the program lowers to HIR");
        let ir = lower_for_gpu(&program, &nvidia(), crate::Overflow::Checked)
            .expect("a reduction lowers")
            .llvm_ir;
        assert_eq!(
            ir.matches("call void @mgpuLaunchKernel").count(),
            launches,
            "`{body}` over {shape}:\n{ir}"
        );
    }
}

#[test]
fn a_max_keeps_the_host_comparator() {
    let ir = lower_for_gpu(
        &program("    val r = g.max()"),
        &nvidia(),
        crate::Overflow::Checked,
    )
    .expect("a reduction lowers")
    .llvm_ir;
    assert!(
        ir.contains("setp.gt.f32") || ir.contains("setp.gtu.f32"),
        "{ir}"
    );
    assert!(
        ir.contains("setp.nan.f32"),
        "a NaN accumulator gives way:\n{ir}"
    );
}

#[test]
fn a_reduction_to_rank_zero_has_a_device_and_a_host_body() {
    // A rank-1 axis reduction has a rank-0 result, whose last fold runs in one GPU thread.
    let program = program("    val v: Tensor<f32, [4]> = Tensor::ones()\n    val s = v.sum(0)");
    assert_eq!(outlined(&program), 1);
    let bodies =
        lower_for_gpu(&program, &nvidia(), crate::Overflow::Checked).expect("nothing to refuse");
    assert_eq!(bodies.functions.len(), 1);
    let host = lower_for_link(
        &program,
        crate::Overflow::Checked,
        crate::guards::BASELINE_VECTOR_BYTES,
    )
    .expect("the host lowers");
    assert_eq!(host.functions.len(), 1);
}

#[test]
fn an_integer_sum_folds_in_order_with_its_overflow_check() {
    let integer = program(
        "    val i: Tensor<i32, [100, 50]> = Tensor::ones()\n    val gi = i.to(Device::GPU(0))\n    val s = gi.sum()",
    );
    assert_eq!(outlined(&integer), 1);
    let bodies = lower_for_gpu(&integer, &nvidia(), crate::Overflow::Checked)
        .expect("an integer sum lowers");
    assert_eq!(bodies.functions.len(), 1);
    let [(_, checks)] = bodies.guards.as_slice() else {
        panic!("expected one checked symbol, got {:?}", bodies.guards);
    };
    assert_eq!(checks.len(), 1, "one add, checked for overflow");
    // 5000 elements, past `REDUCE_LANES`, fold in one thread rather than in lanes, the
    // host's order: a seed and a fold, where a float sum takes a lane pass between them.
    let launches = |ir: &str| ir.matches("call void @mgpuLaunchKernel").count();
    let float = lower_for_gpu(
        &program(
            "    val f: Tensor<f32, [100, 50]> = Tensor::ones()\n    val gf = f.to(Device::GPU(0))\n    val s = gf.sum()",
        ),
        &nvidia(),
        crate::Overflow::Checked,
    )
    .expect("a float sum lowers");
    assert_eq!(launches(&bodies.llvm_ir), 2, "{}", bodies.llvm_ir);
    assert_eq!(launches(&float.llvm_ir), 3, "{}", float.llvm_ir);
}

#[test]
fn a_host_fold_walks_its_source_in_row_major_order() {
    // A float run on the host splits into (row, lane) and keeps the source's axis order, so
    // the loops read it row by row and the inner one adds into adjacent lanes. A GPU folds
    // one thread per lane and a tree per result element, all of it parallel.
    let program = program("    val r = g.sum(0)\n    val q = g.sum(1)");
    let fold = |side| {
        let context = crate::context::new_context();
        let (module, _) = crate::lower::build_linkable_module(
            &context,
            &program,
            (crate::Overflow::Checked, side),
            &|function| function.target == HirTarget::FollowsOperands,
        )
        .expect("the body builds");
        module.as_operation().to_string()
    };
    let host = fold(crate::guards::Side::Host(
        crate::guards::BASELINE_VECTOR_BYTES,
    ));
    // [37, 19] along axis 0: one whole row of lanes and a ragged tail of five.
    assert!(
        host.contains("tensor<1x32x19xf32>")
            && host.contains(r#"["reduction", "parallel", "parallel"]"#),
        "{host}"
    );
    // Along axis 1 the run of 19 is shorter than one row of lanes.
    assert!(host.contains("tensor<37x32xf32>"), "{host}");
    let device = fold(crate::guards::Side::Device(
        crate::tensor_mma::MatrixUnits::None,
    ));
    assert!(
        !device.contains("reduction") && device.contains("tensor<19x32xf32>"),
        "{device}"
    );
}

#[test]
fn a_long_host_run_folds_row_by_row_over_every_lane() {
    // The host's lanes: a generic over every lane per row inside an `scf.for` over the
    // rows, the partials in the source's own layout, and a whole-tensor source flattened
    // first. The device keeps one thread per lane, its rows a loop inside the thread.
    let module = |shape: &str, body: &str, side| {
        let source = format!(
            "enum Device {{\n    CPU,\n    GPU(i32)\n}}\n\nfunc main() -> i32 {{\n    val m: Tensor<f32, {shape}> = Tensor::ones()\n    val g = m.clone().to(Device::GPU(0))\n{body}\n    return 0\n}}\n"
        );
        let ast = syntax_parsing::parse(&source).expect("the program parses");
        let program = hir_lowering::lower_program(&ast).expect("the program lowers to HIR");
        let context = crate::context::new_context();
        let (module, _) = crate::lower::build_linkable_module(
            &context,
            &program,
            (crate::Overflow::Checked, side),
            &|function| function.target == HirTarget::FollowsOperands,
        )
        .expect("the body builds");
        module.as_operation().to_string()
    };
    let host = crate::guards::Side::Host(crate::guards::BASELINE_VECTOR_BYTES);
    for (shape, body, partials) in [
        ("[3, 70000]", "    val r = g.sum(1)", "tensor<3x4096xf32>"),
        ("[20000, 3]", "    val r = g.max(0)", "tensor<4096x3xf32>"),
        ("[5, 4000]", "    val r = g.mean()", "tensor<4096xf32>"),
    ] {
        let ir = module(shape, body, host);
        assert!(
            ir.contains(&format!(") -> ({partials}) {{")),
            "{shape}: the row loop carries the partials:\n{ir}"
        );
        assert!(
            !ir.contains(") -> (f32) {"),
            "{shape}: no lane loops down its rows alone:\n{ir}"
        );
    }
    assert!(module("[5, 4000]", "    val r = g.sum()", host).contains("tensor.collapse_shape"));
    // A last-axis run of a few rows folds lane by lane on the host as well.
    let short = module("[3, 20000]", "    val r = g.sum(1)", host);
    assert!(short.contains(") -> (f32) {"), "{short}");
    let device = module(
        "[3, 20000]",
        "    val r = g.sum(1)",
        crate::guards::Side::Device(crate::tensor_mma::MatrixUnits::None),
    );
    assert!(
        device.contains(") -> (f32) {") && !device.contains("tensor.collapse_shape"),
        "{device}"
    );
}

#[test]
fn the_cpu_path_computes_every_reduction() {
    let program = program("    val r = g.sum(1)\n    val t = g.mean()\n    val m = g.max(0)");
    let bodies = lower_for_link(
        &program,
        crate::Overflow::Checked,
        crate::guards::BASELINE_VECTOR_BYTES,
    )
    .expect("the CPU path lowers");
    assert_eq!(bodies.functions.len(), outlined(&program));
}

/// `func f(a: T) -> R { return a.OP(axis) }`, outlined the way lowering writes it: a
/// whole-tensor reduction is boxed in a one-element tensor, an axis reduction is bare.
fn reduction_over(
    element: HirType,
    shape: Vec<Option<usize>>,
    op: HirReduceOp,
    axis: Option<usize>,
) -> HirProgram {
    let span = Span::new(0, 1);
    let source = tensor_of(element.clone(), shape.clone());
    let reduce = |ty: HirType| {
        HirExpr::new(
            HirExprKind::TensorReduce {
                receiver: Box::new(operand("a", &source)),
                op,
                axis,
            },
            ty,
            span,
        )
    };
    let (result, body) = match axis {
        None => {
            let boxed = tensor_of(element.clone(), vec![Some(1)]);
            let literal = HirExpr::new(
                HirExprKind::TensorLiteral {
                    elements: vec![reduce(element)],
                },
                boxed.clone(),
                span,
            );
            (boxed, literal)
        }
        Some(axis) => {
            let kept: Vec<Option<usize>> = shape
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != axis)
                .map(|(_, extent)| *extent)
                .collect();
            let result = tensor_of(element, kept);
            (result.clone(), reduce(result))
        }
    };
    HirProgram {
        items: vec![HirItem::Function(HirFunction {
            result_extents: Vec::new(),
            name: "f".to_string(),
            params: vec![HirParam {
                name: "a".to_string(),
                ty: source,
                span,
            }],
            return_type: result,
            body: vec![HirStmt::Return {
                value: Some(body),
                span,
            }],
            target: HirTarget::FollowsOperands,
            span,
        })],
    }
}

/// A float sum over a dynamic run may be longer than `REDUCE_LANES`, so it folds in lanes
/// whatever its run-time length: the lane loop is an `scf.for`, and the answer is the
/// language's lane order.
#[test]
fn a_dynamic_float_sum_folds_in_lanes() {
    let program = reduction_over(HirType::F32, vec![None, Some(3)], HirReduceOp::Sum, None);
    let mlir = mlir_of(&program);
    assert!(mlir.contains("scf.for"), "the lanes are a loop:\n{mlir}");
    assert_lowered(&program);
    assert_launches_on_gpu(&program);
}

/// `.mean(axis: 0)` over a dynamic axis divides by that axis's run-time count.
#[test]
fn a_dynamic_mean_divides_by_the_run_time_count() {
    let program = reduction_over(
        HirType::F32,
        vec![None, Some(3)],
        HirReduceOp::Mean,
        Some(0),
    );
    let mlir = mlir_of(&program);
    assert!(
        mlir.contains("arith.sitofp") && mlir.contains("tensor.dim"),
        "the divisor is the run-time count:\n{mlir}"
    );
    assert_lowered(&program);
    assert_launches_on_gpu(&program);
}

/// An integer sum folds in order and never in lanes, so a dynamic one is one sequential fold.
#[test]
fn a_dynamic_integer_sum_folds_in_order() {
    let program = reduction_over(HirType::I32, vec![None], HirReduceOp::Sum, None);
    let mlir = mlir_of(&program);
    assert!(
        !mlir.contains("scf.for"),
        "no lanes for an integer run:\n{mlir}"
    );
    assert!(
        mlir.contains("memref<1xi64>"),
        "the overflow check:\n{mlir}"
    );
    assert_lowered(&program);
    assert_launches_on_gpu(&program);
}

/// A max over a dynamic kept axis keeps that axis dynamic in the result.
#[test]
fn a_dynamic_kept_axis_stays_dynamic_in_an_axis_reduction() {
    let program = reduction_over(HirType::F32, vec![None, Some(3)], HirReduceOp::Max, Some(1));
    let mlir = mlir_of(&program);
    assert!(mlir.contains("tensor<?xf32>"), "{mlir}");
    assert_lowered(&program);
    assert_launches_on_gpu(&program);
}
