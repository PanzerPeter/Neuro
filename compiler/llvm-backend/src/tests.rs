// Unit tests for the llvm-backend entry point: they drive `compile` over real
// source through parse -> lower, and assert on the emitted module rather than on
// internals. Integration-level behaviour lives in the neuroc suite.

mod ownership;
mod pools;
mod tensors;

use super::*;
use crate::type_mapping::TypeMapper;

/// Parse and lower `source` to typed HIR for the backend smoke tests. Mirrors the
/// `parse → lower → compile` pipeline `neuroc` runs (lowering assumes well-typedness).
fn lower(source: &str) -> neuro_hir::HirProgram {
    let ast = syntax_parsing::parse(source).expect("parsing failed");
    hir_lowering::lower_program(&ast).expect("HIR lowering failed")
}

/// The host bodies `mlir-backend` computes for `hir`'s tensor operations, as `neuroc` hands
/// them over.
fn host_bodies(
    hir: &neuro_hir::HirProgram,
    optimization: OptimizationLevelSetting,
) -> Vec<ExternalBodies> {
    let overflow = match optimization {
        OptimizationLevelSetting::O0 => mlir_backend::Overflow::Checked,
        _ => mlir_backend::Overflow::Wrapping,
    };
    let bodies = mlir_backend::lower_for_link(hir, overflow, TargetCpu::default().vector_bytes())
        .expect("MLIR lowering failed");
    let guards = bodies
        .guards
        .into_iter()
        .map(|(symbol, checks)| {
            let checks = checks
                .into_iter()
                .map(|guard| BodyGuard {
                    kind: match guard.kind {
                        mlir_backend::GuardKind::Overflow => BodyGuardKind::Overflow,
                        mlir_backend::GuardKind::DivisionByZero => BodyGuardKind::DivisionByZero,
                        mlir_backend::GuardKind::RemainderByZero => BodyGuardKind::RemainderByZero,
                        mlir_backend::GuardKind::ShiftOverflow => BodyGuardKind::ShiftOverflow,
                        mlir_backend::GuardKind::RangeStep => BodyGuardKind::RangeStep,
                        mlir_backend::GuardKind::IndexOutOfBounds => {
                            BodyGuardKind::IndexOutOfBounds
                        }
                    },
                    offset: guard.offset,
                })
                .collect();
            (symbol, checks)
        })
        .collect();
    vec![ExternalBodies {
        llvm_ir: bodies.llvm_ir,
        functions: bodies.functions,
        memory: BodyMemory::Host,
        guards,
    }]
}

/// A program of one file, `text`, named `path` in its panic locations.
pub(crate) fn source_map(path: &str, text: &str) -> shared_types::SourceMap {
    let mut sources = shared_types::SourceMap::default();
    sources.add(path.to_string(), text.to_string());
    sources
}

/// Compile `source` to LLVM IR text, for the tests that assert on module structure
/// rather than on the opaque object code `compile` returns.
fn module_ir(source: &str, optimization: OptimizationLevelSetting) -> String {
    let hir = lower(source);
    let external = host_bodies(&hir, optimization);
    let context = LLVMContext::create();
    let codegen_ctx = build_module(
        &context,
        &hir,
        optimization,
        &source_map("outlining.nr", source),
        &external,
        (GpuVendor::Nvidia, &TargetCpu::default()),
        None,
    )
    .expect("module generation failed");
    codegen_ctx.module.print_to_string().to_string()
}

/// `source` lowered, compiled, and run through the optimization pipeline for
/// `optimization`: the IR instruction selection actually receives, rather than the
/// unoptimized IR `module_ir` returns.
fn optimized_ir(source: &str, optimization: OptimizationLevelSetting) -> String {
    optimized_ir_exporting(source, optimization, Exports::All)
}

/// [`optimized_ir`] for an object exporting `exports`.
fn optimized_ir_exporting(
    source: &str,
    optimization: OptimizationLevelSetting,
    exports: Exports,
) -> String {
    let hir = lower(source);
    let external = host_bodies(&hir, optimization);
    let context = LLVMContext::create();
    let codegen_ctx = build_module(
        &context,
        &hir,
        optimization,
        &source_map("optimized.nr", source),
        &external,
        (GpuVendor::Nvidia, &TargetCpu::default()),
        None,
    )
    .expect("module generation failed");
    let (machine, triple) = host_target_machine(optimization, &TargetCpu::default())
        .expect("host target machine unavailable");
    optimize_module(&codegen_ctx, &machine, &triple, optimization, exports)
        .expect("optimization pipeline failed");
    codegen_ctx.module.print_to_string().to_string()
}

/// The body of the function named `name` in `ir`, excluding every other definition.
fn function_body<'a>(ir: &'a str, name: &str) -> &'a str {
    let header = format!("@{}(", name);
    let start = ir
        .lines()
        .scan(0, |offset, line| {
            let at = *offset;
            *offset += line.len() + 1;
            Some((at, line))
        })
        .find(|(_, line)| line.starts_with("define") && line.contains(&header))
        .map(|(at, line)| at + line.find(&header).unwrap_or(0))
        .unwrap_or_else(|| panic!("no definition of @{} in the module", name));
    let rest = &ir[start..];
    match rest.find("\n}\n") {
        Some(end) => &rest[..end],
        None => rest,
    }
}

#[test]
fn panic_diagnostics_are_outlined_out_of_the_hot_function() {
    let source = r#"
        func main() -> i32 {
            val arr: [i32; 3] = [1, 2, 3]
            assert(arr.len() == 3)
            return 0
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let main_body = function_body(&ir, "main");

    assert!(
        !main_body.contains("@abort") && !main_body.contains("@write"),
        "the diagnostic machinery must not remain inline in @main:\n{}",
        main_body
    );
    assert!(
        main_body.contains("call void @neuro.cold.panic.0()"),
        "the failure block must call the outlined thunk:\n{}",
        main_body
    );
    assert!(
        ir.contains("define private void @neuro.cold.panic.0()"),
        "the outlined thunk must be a module-private definition:\n{}",
        ir
    );
}

#[test]
fn outlined_thunks_are_cold_noreturn_and_pinned() {
    let source = r#"
        func main() -> i32 {
            panic("stop")
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);

    // `noinline` is the attribute that actually holds the outlining in place; without
    // it the inliner folds a single-call-site function back into its caller.
    for attribute in ["cold", "noreturn", "noinline", "minsize"] {
        assert!(
            ir.contains(attribute),
            "outlined thunks must carry `{}`:\n{}",
            attribute,
            ir
        );
    }
    assert!(
        ir.contains("declare void @abort() #"),
        "abort must carry an attribute group (cold, noreturn):\n{}",
        ir
    );
}

#[test]
fn a_runtime_panic_message_is_passed_to_the_thunk() {
    // The message is a runtime `string`, so only the constant fragments are baked
    // into the thunk; the fat pointer travels as two arguments.
    let source = r#"
        func main() -> i32 {
            panic("stop")
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);

    assert!(
        ir.contains("define private void @neuro.cold.panic.0(ptr %0, i64 %1)"),
        "the message thunk must take the fat pointer's (ptr, len) pair:\n{}",
        ir
    );
}

#[test]
fn identically_worded_failures_share_one_thunk() {
    // Monomorphization copies a generic body once per type argument, so both copies
    // render the same diagnostic text from the same span.
    let source = r#"
        func checked<T>(value: T) -> T {
            assert(true)
            value
        }

        func main() -> i32 {
            val a = checked(1)
            val b = checked(2.5)
            return a
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let thunks = ir.matches("define private void @neuro.cold.panic.").count();

    assert_eq!(thunks, 1, "the two instances must share one thunk:\n{}", ir);
}

#[test]
fn guard_and_overflow_branches_are_weighted() {
    // At -O0 arithmetic panics on overflow, so this program carries two runtime
    // guards: a bounds check and an overflow check. Both report through the panic
    // machinery, so both have the one guard shape and weight the same edge cold.
    let source = r#"
        func main() -> i32 {
            val arr: [i32; 3] = [1, 2, 3]
            mut i: i32 = 0
            val total = arr[i] + 1
            return total
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);

    assert!(
        ir.contains(r#"!{!"branch_weights", i32 2000, i32 1}"#),
        "a guard's failure edge must be the unlikely one:\n{}",
        ir
    );
    assert!(
        ir.contains("panic: integer overflow at"),
        "an overflow must report a located diagnostic, not a bare trap:\n{}",
        ir
    );
    assert!(
        !ir.contains("@llvm.trap"),
        "nothing may still abort through a silent trap:\n{}",
        ir
    );
}

#[test]
fn optimization_levels_run_an_ir_pipeline() {
    // Codegen gives every local an `alloca`. Only an IR pass promotes those to SSA
    // values: the `TargetMachine`'s optimization level runs none, so a surviving
    // `alloca` in this loop means no pipeline ran.
    let source = r#"
        func total(n: i32) -> i32 {
            mut sum: i32 = 0
            mut i: i32 = 0
            while i < n {
                sum += i
                i += 1
            }
            return sum
        }

        func main() -> i32 {
            return total(10)
        }
    "#;

    for level in [
        OptimizationLevelSetting::O1,
        OptimizationLevelSetting::O2,
        OptimizationLevelSetting::O3,
    ] {
        let ir = optimized_ir(source, level);
        let body = function_body(&ir, "neuro.fn.total");
        assert!(
            !body.contains("alloca"),
            "{:?} left a stack slot unpromoted, so no IR pipeline ran:\n{}",
            level,
            body
        );
    }

    // -O0 deliberately runs no pipeline: its trapping arithmetic and bounds guards
    // must stay exactly where codegen emitted them.
    let unoptimized = optimized_ir(source, OptimizationLevelSetting::O0);
    assert!(
        function_body(&unoptimized, "neuro.fn.total").contains("alloca"),
        "-O0 must hand the IR to instruction selection untouched:\n{}",
        unoptimized
    );
}

/// An inclusive range ending at its type's maximum has no successor: stepping past
/// `255u8` wraps to `0`, which `i <= 255` admits again, so the loop never left. A loop
/// that terminates folds to its trip count at `-O2`; one that does not keeps its back edge.
#[test]
fn an_inclusive_range_ending_at_the_type_maximum_terminates() {
    let source = r#"
        func count() -> u32 {
            mut n: u32 = 0
            for i in 250u8..=255u8 { n = n + 1 }
            for i in (2147483645..=2147483647).rev() { n = n + 1 }
            n
        }

        func main() -> i32 {
            count() as i32
        }
    "#;

    let ir = optimized_ir(source, OptimizationLevelSetting::O2);
    let body = function_body(&ir, "neuro.fn.count");
    assert!(
        body.contains("ret i32 9"),
        "both loops must stop after their last value:\n{}",
        body
    );
}

/// A local or a parameter shadows a module constant of the same name, as it does in the
/// checker: resolving the constant first read `1000` where the program names its local.
#[test]
fn a_local_shadows_a_module_constant() {
    let source = r#"
        const x: i32 = 1000

        func param(x: i32) -> i32 {
            x
        }

        func main() -> i32 {
            val x = 100
            x + param(7)
        }
    "#;

    let ir = optimized_ir(source, OptimizationLevelSetting::O2);
    let body = function_body(&ir, "main");
    assert!(
        body.contains("ret i32 107"),
        "the local and the parameter must win over the constant:\n{}",
        body
    );
}

/// A constant declared in a function body is that body's alone: it once stayed in the
/// module-wide table, so a closure later reading a same-named `f64` capture got the
/// `i32` constant and codegen panicked asking it for a float. Inside a body, a nested
/// block's constant shadows an outer local only until the block closes.
#[test]
fn a_body_constant_is_scoped_to_its_block() {
    let source = r#"
        func a() -> i32 {
            const K: i32 = 3
            K
        }

        func nested() -> i32 {
            val K = 7
            mut r = 0
            {
                const K: i32 = 3
                r = K
            }
            r * 10 + K
        }

        func main() -> i32 {
            val K = 2.5
            val f = |t: f64| -> f64 { t + K }
            (f(1.0) as i32) + a() + nested()
        }
    "#;

    let ir = optimized_ir(source, OptimizationLevelSetting::O2);
    let body = function_body(&ir, "main");
    assert!(
        body.contains("ret i32 43"),
        "each constant must resolve only inside its own block:\n{}",
        body
    );
}

/// A constant `<<` folds when its amount is inside the operand's width, and is refused
/// like an overflowing `+` when it is not: the debug tier would panic and the release
/// tier mask, so it has no one value. The fold used to mask by `i128`'s 128 bits instead,
/// so `1 << 40` folded to `0` while the same shift at run time was undefined.
#[test]
fn a_constant_shift_is_bounded_by_its_operand_width() {
    let fold = |source: &str| {
        let hir = lower(source);
        let context = LLVMContext::create();
        build_module(
            &context,
            &hir,
            OptimizationLevelSetting::O0,
            &source_map("const_shift.nr", source),
            &[],
            (GpuVendor::Nvidia, &TargetCpu::default()),
            None,
        )
        .map(|ctx| ctx.module.print_to_string().to_string())
    };

    let ir = fold("const K: i32 = 1 << 31\nconst M: u8 = 255u8 << 7\nfunc main() -> i32 { K }")
        .expect("in-range constant shifts fold");
    assert!(
        ir.contains("@K = internal constant i32 -2147483648"),
        "{ir}"
    );
    assert!(ir.contains("@M = internal constant i8 -128"), "{ir}");

    for amount in ["32", "40", "130"] {
        let source = format!("const K: i32 = 1 << {amount}\nfunc main() -> i32 {{ K }}");
        assert!(
            matches!(
                fold(&source),
                Err(CodegenError::ConstOverflow { op: "<<", .. })
            ),
            "`1 << {amount}` on i32 must be refused"
        );
    }
}

#[test]
fn the_optimized_module_carries_its_target() {
    // Without a data layout the optimizer cannot reason about the size, alignment,
    // or pointer width of what it transforms.
    let ir = optimized_ir(
        "func main() -> i32 { return 0 }",
        OptimizationLevelSetting::O2,
    );

    assert!(
        ir.contains("target datalayout") && ir.contains("target triple"),
        "the module must name the target it was compiled for:\n{}",
        ir
    );
}

#[test]
fn test_type_mapper_primitives() {
    let context = LLVMContext::create();
    let mapper = TypeMapper::new(&context);

    assert!(mapper.map_type(&Type::I32).is_ok());
    assert!(mapper.map_type(&Type::I64).is_ok());
    assert!(mapper.map_type(&Type::F32).is_ok());
    assert!(mapper.map_type(&Type::F64).is_ok());
    assert!(mapper.map_type(&Type::Bool).is_ok());
    assert!(mapper.map_type(&Type::Void).is_err());
}

#[test]
fn test_type_predicates() {
    assert!(Type::F32.is_float());
    assert!(Type::F64.is_float());
    assert!(!Type::I32.is_float());

    // Test unsigned integer predicate
    assert!(Type::U32.is_unsigned_int());
    assert!(!Type::I32.is_unsigned_int());
}

#[test]
fn test_compile_simple_function() {
    let source = r#"
        func add(a: i32, b: i32) -> i32 {
            return a + b
        }
    "#;

    let hir = lower(source);
    let result = compile(
        &hir,
        OptimizationLevelSetting::O0,
        &source_map("test.nr", source),
        &[],
        GpuVendor::Nvidia,
        &TargetCpu::default(),
    );

    assert!(result.is_ok(), "compilation failed: {:?}", result.err());
    let object_code = result.unwrap();
    assert!(!object_code.is_empty(), "object code should not be empty");
}

#[test]
fn test_compile_milestone_program() {
    let source = r#"
        func add(a: i32, b: i32) -> i32 {
            return a + b
        }

        func main() -> i32 {
            val result = add(5, 3)
            return result
        }
    "#;

    let hir = lower(source);
    let result = compile(
        &hir,
        OptimizationLevelSetting::O2,
        &source_map("test.nr", source),
        &[],
        GpuVendor::Nvidia,
        &TargetCpu::default(),
    );

    assert!(result.is_ok(), "compilation failed: {:?}", result.err());
    let object_code = result.unwrap();
    assert!(!object_code.is_empty(), "object code should not be empty");
}

#[test]
fn test_overflow_checks_emit_valid_ir_at_o0() {
    // -O0 routes integer +/-/* through the with-overflow intrinsics and a
    // trap block; module verification must accept the resulting IR.
    let source = r#"
        func main() -> i32 {
            mut x: i32 = 2147483647
            val y: i32 = 1
            val z: i32 = x + y
            return z
        }
    "#;

    let hir = lower(source);
    let result = compile(
        &hir,
        OptimizationLevelSetting::O0,
        &source_map("test.nr", source),
        &[],
        GpuVendor::Nvidia,
        &TargetCpu::default(),
    );

    assert!(result.is_ok(), "compilation failed: {:?}", result.err());
    assert!(
        !result.unwrap().is_empty(),
        "object code should not be empty"
    );
}

#[test]
fn test_overflow_wraps_emit_valid_ir_at_o2() {
    // -O2 emits plain wrapping arithmetic (no intrinsic, no trap block).
    let source = r#"
        func main() -> i32 {
            mut x: u8 = 200u8
            val y: u8 = 100u8
            val z: u8 = x + y
            return z as i32
        }
    "#;

    let hir = lower(source);
    let result = compile(
        &hir,
        OptimizationLevelSetting::O2,
        &source_map("test.nr", source),
        &[],
        GpuVendor::Nvidia,
        &TargetCpu::default(),
    );

    assert!(result.is_ok(), "compilation failed: {:?}", result.err());
    assert!(
        !result.unwrap().is_empty(),
        "object code should not be empty"
    );
}

#[test]
fn standard_output_is_buffered_rather_than_written_per_call() {
    let source = r#"
        func main() -> i32 {
            println("one")
            return 0
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let main_body = function_body(&ir, "main");

    assert!(
        !main_body.contains("@write("),
        "a print must reach the buffer, not the syscall:\n{}",
        main_body
    );
    assert_eq!(
        main_body.matches("call void @neuro.print.emit(").count(),
        2,
        "println emits its text and its newline into the same buffer:\n{}",
        main_body
    );
    assert!(
        ir.contains("@neuro.print.buffer = private global"),
        "the buffer must be a module-private reservation:\n{}",
        ir
    );
}

#[test]
fn a_module_that_never_prints_reserves_no_output_buffer() {
    // The drain is inserted after every body is generated precisely so that a
    // program with no print keeps its exit paths, and its .bss, untouched.
    let source = r#"
        func main() -> i32 {
            val n: i32 = 41
            return n + 1
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);

    assert!(
        !ir.contains("neuro.print"),
        "the standard-output runtime must not be emitted at all:\n{}",
        ir
    );
}

#[test]
fn every_exit_path_drains_the_output_buffer() {
    // `main` returning and `abort` are the only two ways this language stops
    // running, and `abort` runs no exit hook. Both a panicking `assert` and an
    // overflowing `+` reach the second.
    let source = r#"
        func main() -> i32 {
            mut n: i32 = 2147483647
            println("working")
            assert(n > 0)
            n = n + 1
            return 0
        }
    "#;

    let ir = module_ir(source, OptimizationLevelSetting::O0);

    assert!(
        function_body(&ir, "main").contains("call void @neuro.print.flush()"),
        "main must drain before it returns:\n{}",
        function_body(&ir, "main")
    );
    // The drain comes before the diagnostic's first `write`, not merely before the
    // `abort`: on a shared pipe the diagnostic would otherwise precede the output.
    let panic_path = ir
        .split("call void @abort()")
        .next()
        .and_then(|head| head.rsplit("define private").next())
        .unwrap_or_default();
    let flush = panic_path.find("call void @neuro.print.flush()");
    let write = panic_path.find("@write(");
    assert!(
        matches!((flush, write), (Some(f), Some(w)) if f < w),
        "the panic runtime must drain the buffer before writing its diagnostic:\n{}",
        ir
    );
}

#[test]
fn test_optimization_level_parsing() {
    assert_eq!(
        OptimizationLevelSetting::from_u8(0).unwrap(),
        OptimizationLevelSetting::O0
    );
    assert_eq!(
        OptimizationLevelSetting::from_u8(1).unwrap(),
        OptimizationLevelSetting::O1
    );
    assert_eq!(
        OptimizationLevelSetting::from_u8(2).unwrap(),
        OptimizationLevelSetting::O2
    );
    assert_eq!(
        OptimizationLevelSetting::from_u8(3).unwrap(),
        OptimizationLevelSetting::O3
    );
    assert!(OptimizationLevelSetting::from_u8(4).is_err());
}

/// Whether a long array holds a `string` is a question about its element type. It was
/// answered by listing every element first, so a `[i32; 4294967295]` parameter made the
/// backend ask for 256 GiB and abort.
#[test]
fn regression_a_long_array_binding_is_planned_without_listing_its_elements() {
    let source = r#"
        func f(a: [i32; 4294967295]) -> i32 {
            return 0
        }
        func main() -> i32 {
            return 0
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    assert!(
        ir.contains("[4294967295 x i32]"),
        "the parameter keeps its full length:\n{}",
        function_body(&ir, "neuro.fn.f")
    );
}

/// A closure's environment is a heap block counted per copy: built with a count of one,
/// retained by a copy out of a binding, given back by each binding at its scope's end, and
/// freed by the closure's own release once the count reaches zero. A closure that
/// captures nothing has a null environment and allocates nothing.
#[test]
fn a_closure_environment_is_counted_on_the_heap() {
    let source = r#"
        func make_adder(n: i32) -> (i32) -> i32 { |x| x + n }
        func main() -> i32 {
            val add = make_adder(2)
            val copy = add
            val plain = |x: i32| -> i32 { x + 1 }
            return copy(1) + plain(1)
        }
    "#;
    let ir = module_ir(source, OptimizationLevelSetting::O0);
    let maker = function_body(&ir, "neuro.fn.make_adder");
    assert!(
        maker.contains("call ptr @__neuro_alloc")
            && maker.contains("store i64 1, ptr %closure.count"),
        "the environment is allocated with a count of one:\n{maker}"
    );
    let main = function_body(&ir, "main");
    assert_eq!(
        main.matches("call void @__neuro_fn_retain(").count(),
        1,
        "the copy out of `add` retains:\n{main}"
    );
    assert_eq!(
        main.matches("call void @__neuro_fn_release(").count(),
        3,
        "each of the three bindings gives its count back:\n{main}"
    );
    assert!(
        main.contains("{ ptr @neuro.fn.__closure_1, ptr null }"),
        "a closure with no captures has a null environment:\n{main}"
    );
    let release = function_body(&ir, "__closure_0.env.drop");
    assert!(
        release.contains("call void @free"),
        "the closure's release frees the environment:\n{release}"
    );
}

/// A test build's C `main` dispatches on `argv[1]` and its returns drain standard output,
/// while the program's own `main` keeps its body, and its callers, under another symbol.
#[test]
fn test_entry_replaces_main_and_keeps_the_program_main_callable() {
    let source = "func main() -> i32 {\n    println(\"program\")\n    3\n}\nfunc check_main() {\n    assert(main() == 3)\n}\nfunc prints() {\n    println(\"x\")\n}\n";
    let hir = lower(source);
    let context = LLVMContext::create();
    let tests = ["check_main".to_string(), "prints".to_string()];
    let ir = build_module(
        &context,
        &hir,
        OptimizationLevelSetting::O0,
        &source_map("tests.nr", source),
        &[],
        (GpuVendor::Nvidia, &TargetCpu::default()),
        Some(&tests),
    )
    .expect("a test build should verify")
    .module
    .print_to_string()
    .to_string();
    assert!(ir.contains("define i32 @main(i32 "), "{ir}");
    assert!(ir.contains("define i32 @neuro.program_main()"), "{ir}");
    let check_main = function_body(&ir, "neuro.fn.check_main");
    assert!(
        check_main.contains("call i32 @neuro.program_main()"),
        "{check_main}"
    );
    let entry = function_body(&ir, "main");
    assert!(entry.contains("call i32 @atoi("), "{entry}");
    assert!(
        entry.contains("call void @neuro.fn.check_main()"),
        "{entry}"
    );
    assert!(entry.contains("call void @neuro.fn.prints()"), "{entry}");
    // The entry's own exits drain what a test printed; the renamed body no longer does.
    assert_eq!(
        entry.matches("ret i32").count(),
        entry.matches("call void @neuro.print.flush()").count(),
        "{entry}"
    );
}

/// An executable's object exports `main` alone, so a function nothing calls is dropped and one
/// called once is inlined away; a library's keeps both, callable from outside.
#[test]
fn an_executable_exports_main_alone_and_a_library_everything() {
    const SOURCE: &str = "func unused(x: i32) -> i32 { x * 3 }\n\
                          func helper(x: i32) -> i32 { x + 1 }\n\
                          func main() -> i32 { helper(41) }";
    let library = optimized_ir_exporting(SOURCE, OptimizationLevelSetting::O2, Exports::All);
    assert!(
        library.contains("define i32 @neuro.fn.unused("),
        "{library}"
    );
    assert!(
        library.contains("define i32 @neuro.fn.helper("),
        "{library}"
    );
    let executable = optimized_ir_exporting(SOURCE, OptimizationLevelSetting::O2, Exports::Main);
    assert!(!executable.contains("@neuro.fn.unused("), "{executable}");
    assert!(!executable.contains("@neuro.fn.helper("), "{executable}");
    assert!(
        executable.contains("define noundef i32 @main()"),
        "{executable}"
    );
}

/// A `Vec` of numbers and a tensor's elements carry alias classes; a `Vec` whose element is
/// a collection header of its own must not be tagged as a number, or a store to the outer
/// slot would not be seen by a read of the inner header.
#[test]
fn element_accesses_are_tagged_only_where_the_slot_holds_numbers() {
    let ir = module_ir(
        "func numbers(v: &mut Vec<f64>, i: i64) { v[i] = v[i] + 1.0 }\n\
         func nested(w: &mut Vec<Vec<f64>>, i: i64) { w[i] = Vec::new() }\n\
         func cells(t: &mut Tensor<f32, [4]>, i: i64) { t[i] = 2.0f32 }",
        OptimizationLevelSetting::O0,
    );
    let numbers = function_body(&ir, "neuro.fn.numbers");
    let stores: Vec<_> = numbers
        .lines()
        .filter(|l| l.contains("store double"))
        .collect();
    assert!(
        !stores.is_empty() && stores.iter().all(|l| l.contains("!tbaa")),
        "{numbers}"
    );
    assert!(
        numbers
            .lines()
            .any(|l| l.contains("%vec.len = load") && l.contains("!tbaa")),
        "{numbers}"
    );
    let nested = function_body(&ir, "neuro.fn.nested");
    let slot = nested
        .lines()
        .find(|l| l.contains("store { ptr, i64, i64, i64 }") && l.contains("%vec.slot"))
        .unwrap_or_else(|| panic!("no slot write in:\n{nested}"));
    assert!(!slot.contains("!tbaa"), "{slot}");
    let cells = function_body(&ir, "neuro.fn.cells");
    assert!(
        cells
            .lines()
            .any(|l| l.contains("store float") && l.contains("!tbaa")),
        "{cells}"
    );
    // The device side of the same store. Untagged, it would seem to change the tensor's
    // header, and a host loop would load that again for every element.
    #[cfg(not(target_os = "windows"))]
    assert!(
        cells
            .lines()
            .any(|l| l.contains("@__neuro_device_copy(") && l.contains("!tbaa")),
        "{cells}"
    );
}
