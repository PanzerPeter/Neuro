use super::*;

use crate::bridge::tests::{program_with_tensor_operator, tensor};
use crate::lower_for_link;
use ast_types::BinaryOp;
use neuro_hir::{HirExpr, HirExprKind, HirStmt, HirTarget, static_shape};

fn nvidia() -> GpuTarget {
    GpuTarget::Nvidia {
        chip: "sm_80".to_string(),
    }
}

/// Every function in `program` marked `@gpu`.
fn on_gpu(mut program: HirProgram) -> HirProgram {
    for item in &mut program.items {
        if let HirItem::Function(function) = item {
            function.target = HirTarget::Gpu;
        }
    }
    program
}

fn element_wise(shape: &[usize]) -> HirProgram {
    let ty = tensor(static_shape(shape));
    on_gpu(program_with_tensor_operator(
        BinaryOp::Add,
        ty.clone(),
        ty.clone(),
        ty,
    ))
}

fn host_matmul() -> HirProgram {
    let mut program = program_with_tensor_operator(
        BinaryOp::MatMul,
        tensor(static_shape(&[2, 3])),
        tensor(static_shape(&[3, 4])),
        tensor(static_shape(&[2, 4])),
    );
    for item in &mut program.items {
        if let HirItem::Function(function) = item {
            function.target = HirTarget::Host;
        }
    }
    program
}

fn matmul() -> HirProgram {
    on_gpu(host_matmul())
}

/// The host side is the launch and nothing of the computation: the arithmetic
/// lives only in the embedded device object.
fn assert_is_a_launcher(ir: &str) {
    assert!(
        ir.contains("define void @__neuro_gpu_f("),
        "expected the host symbol to be defined:\n{ir}"
    );
    assert!(
        ir.contains("@mgpuLaunchKernel") && ir.contains("@llvm.global_ctors"),
        "expected a kernel launch and a constructor loading the module:\n{ir}"
    );
    assert!(
        !ir.contains("gpu.launch") && !ir.contains("gpu.module") && !ir.contains("linalg."),
        "expected nothing above the llvm dialect to survive:\n{ir}"
    );
}

#[test]
fn an_element_wise_body_becomes_a_ptx_kernel() {
    let bodies = lower_for_gpu(&element_wise(&[2, 3]), &nvidia(), crate::Overflow::Checked)
        .expect("an element-wise body should lower to a kernel");

    let ir = &bodies.llvm_ir;
    assert_is_a_launcher(ir);
    assert!(
        ir.contains("@mgpuModuleLoadJIT"),
        "PTX is JIT loaded:\n{ir}"
    );
    assert!(ir.contains(".target sm_80"), "{ir}");
    assert!(
        ir.contains("add.rn.f32"),
        "expected the kernel's fadd:\n{ir}"
    );
    assert!(
        !ir.contains("fadd float"),
        "the host should not compute the body:\n{ir}"
    );
}

#[test]
fn kernels_run_many_threads_a_block() {
    // Without tiling every block runs one thread, and the kernel says so.
    let ir = lower_for_gpu(
        &element_wise(&[64, 64]),
        &nvidia(),
        crate::Overflow::Checked,
    )
    .expect("the body should lower")
    .llvm_ir;

    assert!(ir.contains("%tid.x"), "expected per-thread indexing:\n{ir}");
    assert!(!ir.contains(".maxntid 1, 1, 1"), "{ir}");
}

#[test]
fn each_rank_gets_the_tiling_that_fits_it() {
    let of = |shape: &[usize]| {
        let program = element_wise(shape);
        let HirItem::Function(function) = &program.items[0] else {
            unreachable!("the fixture is one function");
        };
        tiling(function)
    };
    assert_eq!(of(&[1 << 24]), VECTOR);
    assert_eq!(of(&[64, 64]), MATRIX);
    assert_eq!(of(&[8, 64, 64]), VOLUME);
    assert_eq!(of(&[2, 3, 4, 5]), OUTERMOST);
    // Rows past what grid y holds in blocks of 8 go to grid x instead.
    assert_eq!(of(&[2_000_000, 4]), OUTERMOST);
    assert_eq!(of(&[70_000, 4, 4]), OUTERMOST);
}

#[test]
fn a_warp_walks_the_innermost_axis_and_a_wide_tensor_launches() {
    // With the outermost axis on x, 2,000,000 columns in blocks of 16 asked grid y
    // for 125,000 blocks, past its limit, and the launch failed.
    let ir = lower_for_gpu(
        &element_wise(&[4, 2_000_000]),
        &nvidia(),
        crate::Overflow::Checked,
    )
    .expect("a wide body should lower")
    .llvm_ir;

    // Grid (62500, 1, 1), blocks of (32, 8, 1).
    assert!(
        ir.contains("i64 62500, i64 1, i64 1, i64 32, i64 8, i64 1"),
        "{ir}"
    );
}

#[test]
fn functions_of_different_ranks_lower_together() {
    let mut program = element_wise(&[2, 3]);
    let HirItem::Function(mut vector) = element_wise(&[5]).items.remove(0) else {
        unreachable!("the fixture is one function");
    };
    vector.name = "g".to_string();
    program.items.push(HirItem::Function(vector));

    let bodies = lower_for_gpu(&program, &nvidia(), crate::Overflow::Checked)
        .expect("both bodies should lower");
    assert_eq!(bodies.functions.len(), 2, "{:?}", bodies.functions);
    assert!(
        bodies.llvm_ir.contains("define void @__neuro_gpu_f(")
            && bodies.llvm_ir.contains("define void @__neuro_gpu_g("),
        "{}",
        bodies.llvm_ir
    );
}

#[test]
fn a_matrix_product_becomes_a_fill_and_a_contraction_kernel() {
    let ir = lower_for_gpu(&matmul(), &nvidia(), crate::Overflow::Checked)
        .expect("a matrix product should lower to kernels")
        .llvm_ir;

    assert_eq!(ir.matches("call void @mgpuLaunchKernel").count(), 2, "{ir}");
    assert!(
        ir.contains("fma.rn.f32") || ir.contains("mul.rn.f32"),
        "{ir}"
    );
}

#[test]
fn a_rank_three_body_lowers() {
    // Tiling names two axes; a third must still map to the grid or a loop.
    let bodies = lower_for_gpu(
        &element_wise(&[2, 3, 4]),
        &nvidia(),
        crate::Overflow::Checked,
    )
    .expect("a rank-3 body should lower");
    assert_is_a_launcher(&bodies.llvm_ir);
}

#[test]
fn the_symbols_match_the_cpu_path() {
    let gpu = lower_for_gpu(&matmul(), &nvidia(), crate::Overflow::Checked)
        .expect("the GPU path should lower");
    let mut fallback = matmul();
    if let HirItem::Function(function) = &mut fallback.items[0] {
        function.target = HirTarget::GpuOrHost;
    }
    let cpu = lower_for_link(
        &fallback,
        crate::Overflow::Checked,
        crate::guards::BASELINE_VECTOR_BYTES,
    )
    .expect("the CPU path should lower");

    assert_eq!(gpu.functions, [("f".into(), "__neuro_gpu_f".into())]);
    assert_eq!(cpu.functions, [("f".into(), "__neuro_mlir_f".into())]);
    let signature = |ir: &str, symbol: &str| {
        ir.lines()
            .find(|line| line.starts_with(&format!("define void @{symbol}(")))
            // The host body also promises its buffers do not alias.
            .map(|line| line.replacen(symbol, "f", 1).replace(" noalias", ""))
    };
    assert_eq!(
        signature(&gpu.llvm_ir, "__neuro_gpu_f"),
        signature(&cpu.llvm_ir, "__neuro_mlir_f")
    );
}

#[test]
fn an_amd_target_lowers_through_rocdl() {
    // Assembly rather than a code object: linking one needs ROCm installed.
    let target = GpuTarget::Amd {
        chip: "gfx90a".to_string(),
    };
    let ir = lower_with_format(
        &element_wise(&[2, 3]),
        &target,
        crate::Overflow::Checked,
        "isa",
    )
    .expect("an AMD target should lower")
    .llvm_ir;

    assert_is_a_launcher(&ir);
    assert!(ir.contains("amdgcn-amd-amdhsa-unknown-gfx90a"), "{ir}");
    assert!(
        ir.contains("v_add_f32"),
        "expected the kernel's fadd:\n{ir}"
    );
}

#[test]
fn tensor_cores_follow_the_chip_generation() {
    let nvidia = |chip: &str| GpuTarget::Nvidia {
        chip: chip.to_string(),
    };
    assert_eq!(nvidia("sm_75").matrix_units(), MatrixUnits::None);
    assert_eq!(nvidia("sm_80").matrix_units(), MatrixUnits::Half);
    assert_eq!(nvidia("sm_86").matrix_units(), MatrixUnits::Half);
    assert_eq!(nvidia("sm_89").matrix_units(), MatrixUnits::HalfAndFp8);
    assert_eq!(nvidia("sm_120a").matrix_units(), MatrixUnits::HalfAndFp8);
    let amd = GpuTarget::Amd {
        chip: "gfx942".to_string(),
    };
    assert_eq!(amd.matrix_units(), MatrixUnits::None);
    assert_eq!(nvidia("sm_90a").target_features(true), " features=+ptx84");
    assert_eq!(nvidia("sm_90a").target_features(false), "");
    assert_eq!(nvidia("sm_100").target_features(true), "");
}

#[test]
fn a_chip_name_cannot_reach_the_pipeline_text() {
    let target = GpuTarget::Nvidia {
        chip: "sm_80},func.func(canonicalize".to_string(),
    };
    let error = lower_for_gpu(&element_wise(&[2]), &target, crate::Overflow::Checked)
        .expect_err("should refuse");
    assert!(matches!(error, MlirError::InvalidGpuChip(_)), "{error}");

    let empty = GpuTarget::Amd {
        chip: String::new(),
    };
    assert!(matches!(
        lower_for_gpu(&element_wise(&[2]), &empty, crate::Overflow::Checked),
        Err(MlirError::InvalidGpuChip(_))
    ));
}

#[test]
fn a_chip_llvm_does_not_know_is_refused_before_it_can_crash_isel() {
    // An unknown AMD processor reaches instruction selection and aborts the compiler.
    for target in [
        GpuTarget::Amd {
            chip: "gfx9999".to_string(),
        },
        GpuTarget::Nvidia {
            chip: "sm_9999".to_string(),
        },
        // A real chip under the other vendor's dialect.
        GpuTarget::Amd {
            chip: "sm_80".to_string(),
        },
    ] {
        assert!(
            matches!(
                lower_with_format(
                    &element_wise(&[2]),
                    &target,
                    crate::Overflow::Checked,
                    "isa"
                ),
                Err(MlirError::InvalidGpuChip(_))
            ),
            "{target:?}"
        );
    }
}

/// `program`'s one function with its result multiplied by `b`, of type `ty`.
fn times_b(mut program: HirProgram, ty: HirType) -> HirProgram {
    let HirItem::Function(function) = &mut program.items[0] else {
        unreachable!("the fixture is one function");
    };
    let Some(HirStmt::Return {
        value: Some(result),
        ..
    }) = function.body.pop()
    else {
        unreachable!("the fixture returns its operation");
    };
    let product = HirExpr::new(
        HirExprKind::Binary {
            op: BinaryOp::Multiply,
            left: Box::new(result),
            right: Box::new(HirExpr::new(
                HirExprKind::Variable("b".to_string()),
                ty.clone(),
                Span::new(0, 0),
            )),
        },
        ty,
        Span::new(0, 0),
    );
    function.body.push(HirStmt::Expr(product));
    program
}

#[test]
fn element_wise_operations_fuse_into_one_kernel() {
    // `(a + b) * b`: the sum is computed where it is used and never stored.
    let ty = tensor(static_shape(&[37, 45]));
    let ir = lower_for_gpu(
        &times_b(element_wise(&[37, 45]), ty),
        &nvidia(),
        crate::Overflow::Checked,
    )
    .expect("a two-operation body should lower")
    .llvm_ir;

    assert_eq!(ir.matches("call void @mgpuLaunchKernel").count(), 1, "{ir}");
    assert!(!ir.contains("@_mlir_memref_to_llvm_alloc("), "{ir}");
}

#[test]
fn a_buffer_between_two_kernels_comes_from_the_callers_allocator() {
    // `(a @ b) * b`: a contraction does not fuse into its consumer, so the product
    // lives only between the launches.
    let ty = tensor(static_shape(&[37, 37]));
    let program = times_b(
        on_gpu(program_with_tensor_operator(
            BinaryOp::MatMul,
            ty.clone(),
            ty.clone(),
            ty.clone(),
        )),
        ty,
    );

    let ir = lower_for_gpu(&program, &nvidia(), crate::Overflow::Checked)
        .expect("a two-operation body should lower")
        .llvm_ir;

    // The fill, the contraction and the product.
    assert_eq!(ir.matches("call void @mgpuLaunchKernel").count(), 3, "{ir}");
    assert!(
        ir.contains("call ptr @_mlir_memref_to_llvm_alloc(")
            && ir.contains("call void @_mlir_memref_to_llvm_free("),
        "expected the intermediate to go through the caller's allocator:\n{ir}"
    );
    assert!(
        !ir.contains("@malloc") && !ir.contains("@free("),
        "a host allocation would hand a kernel host memory:\n{ir}"
    );

    // Every launch queues on one stream and the host waits once, after the last:
    // a wait per launch stalls the host between kernels that need nothing from it.
    assert_eq!(ir.matches("call ptr @mgpuStreamCreate(").count(), 1, "{ir}");
    assert_eq!(
        ir.matches("call void @mgpuStreamSynchronize(").count(),
        1,
        "{ir}"
    );
    let last_launch = ir.rfind("call void @mgpuLaunchKernel").unwrap_or_default();
    let wait = ir
        .find("call void @mgpuStreamSynchronize(")
        .unwrap_or_default();
    let release = ir
        .find("call void @_mlir_memref_to_llvm_free(")
        .unwrap_or_default();
    assert!(
        last_launch < wait && wait < release,
        "the intermediate is released only once the kernel reading it is done:\n{ir}"
    );
}

#[test]
fn a_rank_zero_body_launches_one_thread() {
    // No parallel axis of its own: the operation runs in a loop of one iteration, so the
    // launcher computes nothing against the device buffers itself.
    let bodies = lower_for_gpu(&element_wise(&[]), &nvidia(), crate::Overflow::Checked)
        .expect("a rank-0 `@gpu` body lowers");
    assert_is_a_launcher(&bodies.llvm_ir);
}

#[test]
fn an_integer_body_becomes_a_kernel_with_its_checks() {
    let ty = HirType::Tensor {
        element: Box::new(HirType::I32),
        shape: static_shape(&[2]),
        names: neuro_hir::AxisNames::default(),
    };
    let program = on_gpu(program_with_tensor_operator(
        BinaryOp::Divide,
        ty.clone(),
        ty.clone(),
        ty,
    ));
    let bodies = lower_for_gpu(&program, &nvidia(), crate::Overflow::Checked)
        .expect("an integer `@gpu` body lowers");
    assert_is_a_launcher(&bodies.llvm_ir);
    assert_eq!(bodies.guards.len(), 1, "{:?}", bodies.guards);
    // The status word is one more descriptor before the result's.
    assert!(
        bodies.llvm_ir.contains(
            "define void @__neuro_gpu_f(ptr %0, ptr %1, i64 %2, i64 %3, i64 %4, ptr %5, ptr %6, i64 %7, i64 %8, i64 %9, ptr %10, ptr %11, i64 %12, i64 %13, i64 %14, ptr %15,"
        ),
        "{}",
        bodies.llvm_ir
    );
}

#[test]
fn each_path_lowers_only_its_own_functions() {
    let mut program = element_wise(&[2, 3]);
    let HirItem::Function(gpu) = &program.items[0] else {
        unreachable!("the fixture is one function");
    };
    let mut host = gpu.clone();
    host.name = "g".to_string();
    host.target = HirTarget::Host;
    // A host function is the LLVM backend's, its tensor operations outlined; a fallback's
    // host copy is the CPU path's.
    let mut either = gpu.clone();
    either.name = "h".to_string();
    either.target = HirTarget::GpuOrHost;
    program.items.push(HirItem::Function(host));
    program.items.push(HirItem::Function(either));

    let gpu = lower_for_gpu(&program, &nvidia(), crate::Overflow::Checked)
        .expect("the GPU path should lower");
    let cpu = lower_for_link(
        &program,
        crate::Overflow::Checked,
        crate::guards::BASELINE_VECTOR_BYTES,
    )
    .expect("the CPU path should lower");
    assert_eq!(
        gpu.functions,
        [
            ("f".into(), "__neuro_gpu_f".into()),
            ("h".into(), "__neuro_gpu_h".into())
        ]
    );
    assert_eq!(cpu.functions, [("h".into(), "__neuro_mlir_h".into())]);
}

#[test]
fn a_program_with_no_gpu_function_lowers_to_nothing() {
    let bodies = lower_for_gpu(&host_matmul(), &nvidia(), crate::Overflow::Checked)
        .expect("nothing to refuse");
    assert!(bodies.functions.is_empty() && bodies.llvm_ir.is_empty());
}
