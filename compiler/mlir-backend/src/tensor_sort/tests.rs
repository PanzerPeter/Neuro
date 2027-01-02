use crate::{
    GpuTarget,
    bridge::tests::{
        assert_launches_on_gpu, assert_lowered, mlir_of, operand, outlined, tensor_of,
    },
    context::new_context,
    guards::Side,
    lower::build_linkable_module,
    lower_for_gpu, lower_for_link,
};

use neuro_hir::{HirExpr, HirExprKind, HirProgram, HirSortKind, HirType};
use shared_types::Span;

/// A program with a transfer, so lowering outlines its operations. The harness binds
/// no named arguments, so `k` and the axis are positional.
fn program(declaration: &str, body: &str) -> HirProgram {
    let source = format!(
        "enum Device {{\n    CPU,\n    GPU(i32)\n}}\n\nfunc main() -> i32 {{\n    {declaration}\n    val g = m.clone().to(Device::GPU(0))\n{body}\n    return 0\n}}\n"
    );
    let ast = syntax_parsing::parse(&source).expect("the program parses");
    hir_lowering::lower_program(&ast).expect("the program lowers to HIR")
}

fn floats(body: &str) -> HirProgram {
    program("val m: Tensor<f64, [37, 19]> = Tensor::ones()", body)
}

fn nvidia() -> GpuTarget {
    GpuTarget::Nvidia {
        chip: "sm_80".to_string(),
    }
}

/// The host module's text before any pass runs.
fn host_module(program: &HirProgram) -> String {
    let context = new_context();
    let (module, _) = build_linkable_module(
        &context,
        program,
        (
            crate::Overflow::Checked,
            Side::Host(crate::guards::BASELINE_VECTOR_BYTES),
        ),
        &|_| true,
    )
    .expect("the host module builds");
    module.as_operation().to_string()
}

#[test]
fn a_device_sort_launches_a_merge_pass_per_doubling_then_a_gather_per_output() {
    // 19 long: widths 1, 2, 4, 8, 16. 37 long: one more, 32.
    for (body, launches) in [
        ("    val s = g.sort()", 5 + 1),
        ("    val s = g.argsort(0)", 6 + 1),
        ("    val (v, i) = g.topk(3)", 5 + 2),
    ] {
        let bodies = lower_for_gpu(&floats(body), &nvidia(), crate::Overflow::Checked)
            .expect("a selection lowers");
        assert_eq!(bodies.functions.len(), 1, "`{body}`");
        let ir = &bodies.llvm_ir;
        assert_eq!(
            ir.matches("call void @mgpuLaunchKernel").count(),
            launches,
            "`{body}`:\n{ir}"
        );
    }
}

#[test]
fn a_device_integer_sort_merges_however_long_its_runs() {
    let program = program(
        "val m: Tensor<i32, [3, 300]> = Tensor::ones()",
        "    val s = g.sort()",
    );
    let bodies = lower_for_gpu(&program, &nvidia(), crate::Overflow::Checked).expect("lowers");
    // 300 long: widths 1 to 256, nine passes.
    assert_eq!(
        bodies
            .llvm_ir
            .matches("call void @mgpuLaunchKernel")
            .count(),
        9 + 1
    );
}

#[test]
fn a_long_host_integer_run_sorts_by_radix_and_a_short_one_by_merging() {
    let long = host_module(&program(
        "val m: Tensor<i16, [3, 300]> = Tensor::ones()",
        "    val s = g.sort()",
    ));
    // Two byte passes over each of the three runs, and no merge pass.
    assert!(long.contains("memref<256xindex>"), "{long}");
    assert_eq!(long.matches("linalg.generic").count(), 1, "{long}");

    let short = host_module(&program(
        "val m: Tensor<i16, [300, 3]> = Tensor::ones()",
        "    val s = g.sort()",
    ));
    // A sequential merge in loops, and the gather.
    assert!(!short.contains("memref<256xindex>"), "{short}");
    assert_eq!(short.matches("linalg.generic").count(), 1, "{short}");

    let float = host_module(&program(
        "val m: Tensor<f32, [300]> = Tensor::ones()",
        "    val s = g.sort()",
    ));
    assert!(!float.contains("memref<256xindex>"), "{float}");
}

/// A host integer run of dynamic length chooses between radix and merge at run time.
#[test]
fn a_dynamic_host_integer_run_chooses_radix_or_merge_at_run_time() {
    let program = selection(HirType::I32, vec![None], HirSortKind::Values, 0);
    let mlir = mlir_of(&program);
    assert!(
        mlir.contains("memref<256xindex>") && mlir.contains("scf.if"),
        "{mlir}"
    );
    assert_lowered(&program);
}

#[test]
fn topk_writes_its_two_results_through_two_out_params() {
    let bodies = lower_for_gpu(
        &floats("    val (v, i) = g.topk(3)"),
        &nvidia(),
        crate::Overflow::Checked,
    )
    .expect("lowers");
    let (_, symbol) = &bodies.functions[0];
    let ir = &bodies.llvm_ir;
    let start = ir
        .find(&format!("define void @{symbol}("))
        .unwrap_or_else(|| panic!("`{symbol}` is defined:\n{ir}"));
    let signature = &ir[start..start + ir[start..].find('{').unwrap_or(0)];
    // Three rank-2 descriptors of seven words each: the receiver, the values, the
    // indices.
    assert_eq!(signature.matches("ptr").count(), 6, "{signature}");
    assert_eq!(signature.matches("i64").count(), 15, "{signature}");
}

#[test]
fn the_cpu_path_computes_every_selection() {
    let program = floats("    val s = g.sort()\n    val (v, i) = g.topk(3)");
    let bodies = lower_for_link(
        &program,
        crate::Overflow::Checked,
        crate::guards::BASELINE_VECTOR_BYTES,
    )
    .expect("the CPU path lowers");
    assert_eq!(bodies.functions.len(), 2, "{:?}", bodies.functions);
}

#[test]
fn a_long_host_integer_sort_links() {
    let program = program(
        "val m: Tensor<u64, [2, 3, 400]> = Tensor::ones()",
        "    val s = g.argsort(2)\n    val (v, i) = g.topk(5)\n    val d = g.sort(1)",
    );
    let bodies = lower_for_link(
        &program,
        crate::Overflow::Checked,
        crate::guards::BASELINE_VECTOR_BYTES,
    )
    .expect("the CPU path lowers");
    assert_eq!(bodies.functions.len(), 3, "{:?}", bodies.functions);
}

/// `func f(a: T) -> R { return a.sort(...) }` over a tensor of `element` and `shape`.
fn selection(
    element: HirType,
    shape: Vec<Option<usize>>,
    kind: HirSortKind,
    axis: usize,
) -> HirProgram {
    let span = Span::new(0, 1);
    let source = tensor_of(element.clone(), shape.clone());
    let result = match kind {
        HirSortKind::Indices => tensor_of(HirType::I32, shape),
        _ => tensor_of(element, shape),
    };
    let sort = HirExpr::new(
        HirExprKind::TensorSort {
            receiver: Box::new(operand("a", &source)),
            kind,
            axis,
            descending: false,
        },
        result.clone(),
        span,
    );
    outlined(&[("a", source)], sort, result)
}

/// A sort over a dynamic run counts its merge passes at run time: `ceil(log2(n))` of them,
/// as the bit length of `n - 1`, in an `scf.for` whose width is `2^pass`.
#[test]
fn a_dynamic_sort_counts_its_passes_at_run_time() {
    let program = selection(HirType::F32, vec![None], HirSortKind::Values, 0);
    let mlir = mlir_of(&program);
    assert!(
        mlir.contains("math.ctlz") && mlir.contains("scf.for"),
        "{mlir}"
    );
    // No buffer or tensor is carried through a loop: bufferization would copy the swapped
    // buffers on every iteration, and on a device those copies run on the host. The search's
    // indices may still be carried.
    assert!(
        !mlir.contains("-> (memref") && !mlir.contains("-> (tensor"),
        "{mlir}"
    );
    assert_lowered(&program);
    assert_launches_on_gpu(&program);
}

/// A run of static length keeps the static passes even when another axis is dynamic.
#[test]
fn a_dynamic_axis_beside_a_static_run_keeps_static_passes() {
    let program = selection(HirType::F32, vec![None, Some(4)], HirSortKind::Indices, 1);
    let mlir = mlir_of(&program);
    assert!(!mlir.contains("math.ctlz"), "{mlir}");
    assert!(mlir.contains("tensor<?x4xi32>"), "{mlir}");
    assert_lowered(&program);
    assert_launches_on_gpu(&program);
}

/// `.topk` over a dynamic axis gathers its static `k`, which the result takes.
#[test]
fn a_dynamic_topk_gathers_its_k_positions() {
    let span = Span::new(0, 1);
    let source = tensor_of(HirType::F32, vec![None]);
    let values = tensor_of(HirType::F32, vec![Some(2)]);
    let indices = tensor_of(HirType::I32, vec![Some(2)]);
    let pair = HirType::Tuple(vec![values, indices]);
    let top = HirExpr::new(
        HirExprKind::TensorSort {
            receiver: Box::new(operand("a", &source)),
            kind: HirSortKind::TopK(2),
            axis: 0,
            descending: true,
        },
        pair.clone(),
        span,
    );
    let program = outlined(&[("a", source)], top, pair);
    let mlir = mlir_of(&program);
    assert!(mlir.contains("tensor<2xi32>"), "{mlir}");
    assert_lowered(&program);
    assert_launches_on_gpu(&program);
}
