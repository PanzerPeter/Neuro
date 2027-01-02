// Feature slice for LLVM IR generation and optimization.
// Public API: the `compile()`, `compile_executable()` and `compile_to_ir()` entry points, the
// `ExternalBodies` they may link in, and the `GpuVendor` whose runtime they link.

mod codegen;
mod errors;
mod softfloat;
mod target_cpu;
mod type_mapping;
mod types;

pub use errors::{CodegenError, CodegenResult};
pub use target_cpu::TargetCpu;

use inkwell::OptimizationLevel as LlvmOptimizationLevel;
use inkwell::context::Context as LLVMContext;
use neuro_hir::{HirConst, HirItem, HirProgram, HirSelfParam, HirTarget};
use shared_types::SourceMap;
use std::collections::HashMap;
use types::Type;

use codegen::CodegenContext;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimizationLevelSetting {
    O0,
    O1,
    O2,
    O3,
}

impl OptimizationLevelSetting {
    pub fn from_u8(level: u8) -> CodegenResult<Self> {
        match level {
            0 => Ok(Self::O0),
            1 => Ok(Self::O1),
            2 => Ok(Self::O2),
            3 => Ok(Self::O3),
            other => Err(CodegenError::InvalidOptimizationLevel(other)),
        }
    }

    fn to_llvm(self) -> LlvmOptimizationLevel {
        match self {
            Self::O0 => LlvmOptimizationLevel::None,
            Self::O1 => LlvmOptimizationLevel::Less,
            Self::O2 => LlvmOptimizationLevel::Default,
            Self::O3 => LlvmOptimizationLevel::Aggressive,
        }
    }
}

/// Function bodies computed outside this backend, linked into its module as LLVM IR.
///
/// Each named function keeps its Neuro ABI: this backend defines it as a call to its
/// symbol, which takes every tensor as an exploded row-major `memref` descriptor
/// (allocated pointer, aligned pointer, offset, one size and one stride per axis) and
/// every scalar as itself, and writes its tensor result into one more descriptor
/// appended after them. Only a function whose parameters are scalars, tensors or
/// `&Tensor`s and whose result is a tensor, a tuple of tensors or nothing may be named. A
/// result's dynamic axes are sized from the function's `result_extents`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExternalBodies {
    /// A textual LLVM module defining every symbol in `functions`.
    pub llvm_ir: String,
    /// `(function, symbol)`: a HIR function, and the symbol in `llvm_ir` computing its body.
    pub functions: Vec<(String, String)>,
    /// Where every buffer a symbol reads or writes must live.
    pub memory: BodyMemory,
    /// `(symbol, checks)` for each symbol whose arithmetic is checked. Such a symbol takes
    /// one more descriptor after its parameters, before its results: a one-element `i64`
    /// buffer this backend fills with all ones, which a failed check lowers to a key whose
    /// low 12 bits are its position in `checks`, counted from 1. This backend panics for
    /// the check left there once the call returns.
    pub guards: Vec<(String, Vec<BodyGuard>)>,
}

/// One check inside an external body: what failing it means, and the byte offset of the
/// operation in the source, where the panic it raises points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BodyGuard {
    pub kind: BodyGuardKind,
    pub offset: usize,
}

/// The panic a failed [`BodyGuard`] raises: the one this backend's own integer arithmetic
/// raises for the same failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodyGuardKind {
    Overflow,
    DivisionByZero,
    RemainderByZero,
    ShiftOverflow,
    RangeStep,
    /// A `.gather` index outside its axis, on every tier.
    IndexOutOfBounds,
}

/// Where an external body's buffers live, which decides what its wrapper passes it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BodyMemory {
    /// Host memory: the wrapper passes each tensor's own buffer.
    #[default]
    Host,
    /// Device memory, for bodies that launch GPU kernels through MLIR's GPU runtime ABI
    /// (`mgpu*`). The wrapper copies each tensor operand to the device and the result
    /// back, and the buffers a body allocates itself come from the runtime's device arena
    /// (`_mlir_memref_to_llvm_alloc` / `_mlir_memref_to_llvm_free`). This backend links
    /// its own runtime for that ABI, over the [`GpuVendor`]'s library, which it opens at
    /// run time: the program needs `dlopen` from the platform C library, and a GPU only
    /// once it runs. A tensor already moved to a GPU with `.to(Device::GPU(n))` is passed
    /// without a copy, and a call given one runs on that GPU and leaves its result there.
    Device,
}

/// The GPU a program's device bodies and device tensors are built for, which picks the
/// runtime linked for them and the device type a device tensor reports over DLPack.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GpuVendor {
    /// The CUDA driver (`libcuda.so.1`); device tensors are `kDLCUDA`.
    #[default]
    Nvidia,
    /// HIP (`libamdhip64.so`); device tensors are `kDLROCM`.
    Amd,
}

/// Compile a typed HIR program to linkable LLVM object code.
///
/// The backend's entry point. It consumes the HIR produced by `hir-lowering`
/// and emits LLVM IR, then object code; every HIR node carries its resolved
/// type, so the backend reads types directly rather than re-deriving them.
///
/// # Arguments
///
/// * `optimization` - Optimization level (also selects overflow trapping at -O0)
/// * `sources` - Every file of the program, used only to render `file:line:col` in
///   panic-family runtime diagnostics
/// * `external` - Bodies another backend computed, linked in place of this one's; each
///   set names where its buffers live, and a function may appear in at most one
/// * `gpu` - The GPU `external`'s device bodies were built for, and device tensors live on
/// * `cpu` - The CPU host code is compiled for; a binary built past the baseline checks at
///   start that it runs on a CPU with the features it uses
///
/// # Examples
///
/// ```
/// use syntax_parsing::parse;
/// use hir_lowering::lower_program;
/// use llvm_backend::{compile, GpuVendor, OptimizationLevelSetting, TargetCpu};
/// use shared_types::SourceMap;
///
/// let source = "func add(a: i32, b: i32) -> i32 { return a + b }";
/// let mut sources = SourceMap::default();
/// let base = sources.add("example.nr".to_string(), source.to_string());
/// let ast = syntax_parsing::parse_at(source, base).unwrap();
/// let hir = lower_program(&ast).unwrap();
/// let cpu = TargetCpu::default();
/// let object_code =
///     compile(&hir, OptimizationLevelSetting::O2, &sources, &[], GpuVendor::Nvidia, &cpu)
///         .unwrap();
/// ```
pub fn compile(
    program: &HirProgram,
    optimization: OptimizationLevelSetting,
    sources: &SourceMap,
    external: &[ExternalBodies],
    gpu: GpuVendor,
    cpu: &TargetCpu,
) -> CodegenResult<Vec<u8>> {
    let context = LLVMContext::create();
    let codegen_ctx = build_module(
        &context,
        program,
        optimization,
        sources,
        external,
        (gpu, cpu),
        None,
    )?;
    export_root_functions(&codegen_ctx, program)?;
    emit_object_code(&codegen_ctx, optimization, cpu, Exports::All)
}

/// Compile a typed HIR program to object code that is linked straight into an executable.
///
/// The same pipeline as [`compile`], for an object nothing but the C runtime calls into:
/// every symbol except `main` is local to it, so the optimizer sees every call a function
/// will ever receive. It inlines a function called once into its caller, drops the
/// standard-library functions the program never reaches, and picks its own calling
/// convention and argument passing for the rest. The program computes the same values;
/// [`compile`] stays the entry for an object that may be a library.
pub fn compile_executable(
    program: &HirProgram,
    optimization: OptimizationLevelSetting,
    sources: &SourceMap,
    external: &[ExternalBodies],
    gpu: GpuVendor,
    cpu: &TargetCpu,
) -> CodegenResult<Vec<u8>> {
    let context = LLVMContext::create();
    let codegen_ctx = build_module(
        &context,
        program,
        optimization,
        sources,
        external,
        (gpu, cpu),
        None,
    )?;
    emit_object_code(&codegen_ctx, optimization, cpu, Exports::Main)
}

/// Compile a typed HIR program to object code whose entry point runs one test.
///
/// The same pipeline as [`compile`], with the C `main` replaced: the executable runs
/// `tests[i]` for the index `i` given as its first argument and exits 0 once it returns,
/// so a test that panics fails alone in its own process. An index naming no test exits 2.
/// The program's own `main`, if it has one, is kept under another symbol, so a test may
/// call it. Each name in `tests` must be a function of `program` taking nothing and
/// returning unit.
pub fn compile_tests(
    program: &HirProgram,
    optimization: OptimizationLevelSetting,
    sources: &SourceMap,
    external: &[ExternalBodies],
    gpu: GpuVendor,
    cpu: &TargetCpu,
    tests: &[String],
) -> CodegenResult<Vec<u8>> {
    let context = LLVMContext::create();
    let codegen_ctx = build_module(
        &context,
        program,
        optimization,
        sources,
        external,
        (gpu, cpu),
        Some(tests),
    )?;
    emit_object_code(&codegen_ctx, optimization, cpu, Exports::Main)
}

/// Compile a typed HIR program to textual LLVM IR.
///
/// The same pipeline as [`compile`], stopped one step earlier: the module is built,
/// verified and run through `optimization`'s pass pipeline, then printed instead of
/// handed to instruction selection. What reaches this is `neuroc compile --emit llvm-ir`,
/// whose output is the input an out-of-process IR consumer reads.
pub fn compile_to_ir(
    program: &HirProgram,
    optimization: OptimizationLevelSetting,
    sources: &SourceMap,
    external: &[ExternalBodies],
    gpu: GpuVendor,
    cpu: &TargetCpu,
) -> CodegenResult<String> {
    let context = LLVMContext::create();
    let codegen_ctx = build_module(
        &context,
        program,
        optimization,
        sources,
        external,
        (gpu, cpu),
        None,
    )?;
    export_root_functions(&codegen_ctx, program)?;
    // The target machine is built for its data layout and triple as much as for the
    // passes: IR without them is re-interpreted against the consumer's defaults.
    let (target_machine, target_triple) = host_target_machine(optimization, cpu)?;
    optimize_module(
        &codegen_ctx,
        &target_machine,
        &target_triple,
        optimization,
        Exports::All,
    )?;
    Ok(codegen_ctx.module.print_to_string().to_string())
}

/// Generate and verify the LLVM module for `program`.
///
/// Split from `compile` so the emitted IR can be inspected directly; object emission
/// erases the structure the codegen tests assert on (cold thunks, branch weights).
fn build_module<'ctx>(
    context: &'ctx LLVMContext,
    program: &HirProgram,
    optimization: OptimizationLevelSetting,
    sources: &SourceMap,
    external: &[ExternalBodies],
    (gpu, cpu): (GpuVendor, &TargetCpu),
    tests: Option<&[String]>,
) -> CodegenResult<CodegenContext<'ctx>> {
    let items: &[HirItem] = &program.items;
    let external_symbol = |name: &str, memory: BodyMemory| {
        external
            .iter()
            .filter(|bodies| bodies.memory == memory)
            .find_map(|bodies| {
                bodies
                    .functions
                    .iter()
                    .find(|(function, _)| function == name)
                    .map(|(_, symbol)| symbol.as_str())
            })
    };
    let device_bodies = external
        .iter()
        .any(|bodies| bodies.memory == BodyMemory::Device && !bodies.functions.is_empty());

    // Collect struct definitions first so struct field/parameter types resolve below.
    let mut struct_defs: HashMap<String, Vec<(String, Type)>> = HashMap::new();
    let mut struct_written_names: HashMap<String, String> = HashMap::new();
    let mut field_newtypes: HashMap<String, Vec<Option<String>>> = HashMap::new();
    for item in items {
        if let HirItem::Struct(def) = item {
            let mut fields = Vec::new();
            for field in &def.fields {
                fields.push((field.name.clone(), Type::from_hir(&field.ty)));
            }
            struct_defs.insert(def.name.clone(), fields);
            struct_written_names.insert(def.name.clone(), def.written_name.clone());
            // `Type::from_hir` erases a newtype, which a derive still has to call its
            // own impls through.
            let newtypes = def
                .fields
                .iter()
                .map(|field| match &field.ty {
                    neuro_hir::HirType::Newtype { name, .. } => Some(name.clone()),
                    _ => None,
                })
                .collect();
            field_newtypes.insert(def.name.clone(), newtypes);
        }
    }

    // Collect each enum's variant payload types: the tagged-union layout is derived
    // from them, so every value of the enum maps to one aggregate.
    let mut enum_payloads: HashMap<String, Vec<Vec<Type>>> = HashMap::new();
    // Variant names in declaration (discriminant) order, so a compiler-generated
    // construction (the `Option<T>` a collection reader returns) can look a tag up
    // by name instead of assuming the prelude's declaration order.
    let mut enum_variants: HashMap<String, Vec<String>> = HashMap::new();
    for item in items {
        if let HirItem::Enum(def) = item {
            enum_payloads.insert(
                def.name.clone(),
                def.variants
                    .iter()
                    .map(|v| v.fields.iter().map(|f| Type::from_hir(&f.ty)).collect())
                    .collect(),
            );
            enum_variants.insert(
                def.name.clone(),
                def.variants.iter().map(|v| v.name.clone()).collect(),
            );
        }
    }

    // Signatures come from the HIR, which semantic analysis has already checked.
    let mut func_types = HashMap::new();
    for item in items {
        match item {
            HirItem::Function(func_def) => {
                let param_types = func_def
                    .params
                    .iter()
                    .map(|p| Type::from_hir(&p.ty))
                    .collect();
                func_types.insert(
                    func_def.name.clone(),
                    Type::Function {
                        params: param_types,
                        ret: Box::new(Type::from_hir(&func_def.return_type)),
                    },
                );
            }

            HirItem::Impl(impl_def) => {
                let struct_name = &impl_def.type_name;
                for method in &impl_def.methods {
                    // An owned `self` is passed by value exactly like `&self`; only
                    // `&mut self` differs, and that difference is in the LLVM signature
                    // rather than here.
                    let mangled = format!("{}__{}", struct_name, method.name);
                    let mut param_types: Vec<Type> = Vec::new();

                    if method.self_param.is_some() {
                        param_types.push(Type::from_hir(&impl_def.self_type));
                    }

                    for param in &method.params {
                        param_types.push(Type::from_hir(&param.ty));
                    }

                    func_types.insert(
                        mangled,
                        Type::Function {
                            params: param_types,
                            ret: Box::new(Type::from_hir(&method.return_type)),
                        },
                    );
                }
            }

            HirItem::Struct(_)
            | HirItem::Const(_)
            | HirItem::Enum(_)
            | HirItem::Trait(_)
            | HirItem::Closure(_) => {}
        }
    }

    // Collect each declared trait's method order. The position of a method in
    // this list is its vtable slot, so every implementor lays out its table identically
    // and a virtual call can index a fixed offset.
    let mut trait_methods: HashMap<String, Vec<String>> = HashMap::new();
    let mut trait_supertraits: HashMap<String, Vec<String>> = HashMap::new();
    for item in items {
        if let HirItem::Trait(def) = item {
            trait_methods.insert(def.name.clone(), def.methods.clone());
            trait_supertraits.insert(def.name.clone(), def.supertraits.clone());
        }
    }

    // Collect the structs implementing `Drop` so codegen can insert their
    // scope-exit destructor calls, and the structs implementing `PoolAware` so a
    // `pool` body registers them with the arena instead. Semantic analysis has already
    // validated both shapes.
    let mut drop_types: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut pool_aware_types: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut partial_eq_impls: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut hashable_impls: std::collections::HashSet<String> = std::collections::HashSet::new();
    // Alongside them, the methods that consume their receiver, so a call site clears the
    // receiver's drop flag and hands ownership to the callee.
    let mut consuming_self_methods: std::collections::HashSet<String> =
        std::collections::HashSet::new();
    for item in items {
        if let HirItem::Impl(impl_def) = item {
            match impl_def.trait_name.as_deref() {
                Some("Drop") => {
                    drop_types.insert(impl_def.type_name.clone());
                }
                Some("PoolAware") => {
                    pool_aware_types.insert(impl_def.type_name.clone());
                }
                Some("PartialEq") => {
                    partial_eq_impls.insert(impl_def.type_name.clone());
                }
                Some("Hashable") => {
                    hashable_impls.insert(impl_def.type_name.clone());
                }
                _ => {}
            }
            for method in &impl_def.methods {
                if matches!(method.self_param, Some(HirSelfParam::Owned)) {
                    consuming_self_methods
                        .insert(format!("{}__{}", impl_def.type_name, method.name));
                }
            }
        }
    }

    let mut codegen_ctx = CodegenContext::new(context, "neuro_module");
    codegen_ctx.gpu_vendor = gpu;
    codegen_ctx.set_struct_defs(struct_defs);
    codegen_ctx.set_struct_written_names(struct_written_names);
    codegen_ctx.set_enum_payloads(enum_payloads);
    codegen_ctx.set_enum_variants(enum_variants);
    codegen_ctx.set_drop_types(drop_types);
    codegen_ctx.set_pool_aware_types(pool_aware_types);
    codegen_ctx.partial_eq_impls = partial_eq_impls;
    codegen_ctx.hashable_impls = hashable_impls;
    codegen_ctx.field_newtypes = field_newtypes;
    codegen_ctx.set_consuming_self_methods(consuming_self_methods);
    codegen_ctx.set_trait_methods(trait_methods);
    codegen_ctx.trait_supertraits = trait_supertraits;

    // Supply source so panic-family builtins can render `file:line:col` in their
    // runtime diagnostics.
    codegen_ctx.sources = sources.clone();

    // Debug builds (-O0) trap on integer overflow; release builds wrap.
    codegen_ctx.set_overflow_checks(optimization == OptimizationLevelSetting::O0);
    codegen_ctx.external_guards = external
        .iter()
        .flat_map(|bodies| bodies.guards.iter().cloned())
        .collect();

    if device_bodies {
        codegen_ctx.set_body_memory(BodyMemory::Device);
        codegen_ctx.define_gpu_panic()?;
        // A bare `@gpu` or a `@kernel` function has no host body, so one is enough to make
        // a missing GPU fatal at startup.
        let every_function_falls_back = !items
            .iter()
            .any(|item| matches!(item, HirItem::Function(f) if f.target.requires_gpu()));
        codegen_ctx.define_gpu_fallback_flag(every_function_falls_back);
        let targets = || {
            items.iter().filter_map(|item| match item {
                HirItem::Function(f) => Some(f.target),
                _ => None,
            })
        };
        let kernels_only = targets().any(|t| matches!(t, HirTarget::Kernel { .. }))
            && !targets().any(|t| matches!(t, HirTarget::Gpu | HirTarget::GpuOrHost));
        codegen_ctx.define_gpu_launcher(if kernels_only {
            codegen::device_memory::KERNEL_LAUNCH
        } else {
            codegen::device_memory::GPU_LAUNCH
        });
    }

    // An outlined operation with a host body and none for a device runs on the host at
    // every call, so each call computes it in place rather than calling a function: the
    // result is then allocated where the caller allocates, the arena of a `pool` body
    // included, which an allocation inside a callee never is.
    for item in items {
        if let HirItem::Function(func_def) = item
            && func_def.target.outlined()
            && external_symbol(&func_def.name, BodyMemory::Device).is_none()
            && let Some(symbol) = external_symbol(&func_def.name, BodyMemory::Host)
        {
            codegen_ctx.expanded_calls.insert(
                func_def.name.clone(),
                (func_def.clone(), symbol.to_string()),
            );
        }
        // One with a device body as well keeps its function, which the device branch of
        // each call still calls, but its host branch is expanded in the same way.
        if let HirItem::Function(func_def) = item
            && func_def.target == HirTarget::FollowsOperands
            && external_symbol(&func_def.name, BodyMemory::Device).is_some()
            && let Some(symbol) = external_symbol(&func_def.name, BodyMemory::Host)
        {
            codegen_ctx.residency_calls.insert(
                func_def.name.clone(),
                (func_def.clone(), symbol.to_string()),
            );
        }
    }

    // Globals go out before any function body can reference them. A constant may read
    // one declared after it, so each round folds every constant whose operands are
    // already folded, until a round makes no progress. The checker refuses a cycle, so
    // what is left then carries its own error.
    let mut pending: Vec<&HirConst> = items
        .iter()
        .filter_map(|item| match item {
            HirItem::Const(def) => Some(def),
            _ => None,
        })
        .collect();
    while !pending.is_empty() {
        let before = pending.len();
        pending.retain(|def| codegen_ctx.codegen_global_const(def).is_err());
        if pending.len() == before {
            codegen_ctx.codegen_global_const(pending[0])?;
        }
    }

    // Pre-declare every function/method signature before generating any body, so a
    // call resolves regardless of definition order. Monomorphized generic instances
    // may be called by (or call) items appearing before them, so lazy
    // per-item declaration is not sufficient.
    for item in items {
        match item {
            HirItem::Function(func_def) => {
                codegen_ctx.declare_function(func_def, &func_types)?;
            }
            HirItem::Impl(impl_def) => {
                codegen_ctx.declare_impl(impl_def, &func_types)?;
            }
            HirItem::Closure(closure) => {
                codegen_ctx.declare_closure(closure)?;
            }
            HirItem::Const(_) | HirItem::Struct(_) | HirItem::Enum(_) | HirItem::Trait(_) => {}
        }
    }

    // Emit each `(trait, type)` method table once every method signature is declared but
    // before any body is generated, so a trait object built anywhere in the module finds
    // its vtable already present regardless of item order.
    codegen_ctx.emit_vtables(items)?;

    for item in items {
        match item {
            HirItem::Function(func_def)
                if codegen_ctx.expanded_calls.contains_key(&func_def.name) => {}
            HirItem::Function(func_def) => {
                let host = external_symbol(&func_def.name, BodyMemory::Host);
                match (
                    external_symbol(&func_def.name, BodyMemory::Device),
                    func_def.target,
                ) {
                    (Some(device), HirTarget::GpuOrHost) => {
                        codegen_ctx.codegen_gpu_fallback(func_def, device, host, &func_types)?
                    }
                    (Some(device), HirTarget::FollowsOperands) => {
                        codegen_ctx.codegen_follows_operands(func_def, device, host, &func_types)?
                    }
                    (Some(device), _) => {
                        codegen_ctx.codegen_external_body(func_def, device, BodyMemory::Device)?
                    }
                    (None, _) => match host {
                        Some(symbol) => {
                            codegen_ctx.codegen_external_body(func_def, symbol, BodyMemory::Host)?
                        }
                        None => codegen_ctx.codegen_function(func_def, &func_types)?,
                    },
                }
            }
            HirItem::Impl(impl_def) => {
                codegen_ctx.codegen_impl(impl_def, &func_types)?;
            }
            HirItem::Closure(closure) => {
                codegen_ctx.codegen_closure(closure)?;
            }
            HirItem::Const(_) | HirItem::Struct(_) | HirItem::Enum(_) | HirItem::Trait(_) => {}
        }
    }

    codegen_ctx.define_derivative_homes()?;

    if let Some(tests) = tests {
        codegen_ctx.define_test_entry(tests)?;
    }

    codegen_ctx.close_dead_blocks()?;

    // The library's bodies are all emitted; the ones nothing calls go before anything asks
    // whether the program reads its command line or calls the OS runtime.
    codegen_ctx.prune_unused_library_functions();
    codegen_ctx.store_program_arguments()?;
    codegen_ctx.finish_stdin_sync()?;

    codegen_ctx.define_out_of_memory(external)?;

    // Drain buffered standard output on every path out of the process. Runs here because
    // only a finished module knows whether it prints at all, and because the exit paths
    // it edits (`main`'s returns, `abort`, `llvm.trap`) are all emitted by now.
    codegen_ctx.finalize_stdout_buffer()?;

    // Linked after every body so each wrapper's declaration of its symbol is already
    // there for the definition to resolve.
    for bodies in external
        .iter()
        .filter(|bodies| !bodies.functions.is_empty())
    {
        codegen::external_bodies::link_external_bodies(
            codegen_ctx.context,
            &codegen_ctx.module,
            bodies,
            cpu,
        )?;
    }
    codegen_ctx.check_body_allocations()?;
    target_cpu::link_cpu_check(codegen_ctx.context, &codegen_ctx.module, cpu)?;
    // A device body brings the runtime, and so does a tensor transfer in a program with none.
    if codegen_ctx.requires_gpu_runtime() {
        codegen::external_bodies::link_gpu_runtime(
            codegen_ctx.context,
            &codegen_ctx.module,
            codegen_ctx.gpu_vendor,
        )?;
    }

    if codegen_ctx.requires_os_runtime() {
        codegen::os_runtime::link_os_runtime(codegen_ctx.context, &codegen_ctx.module)?;
    }

    if codegen_ctx.requires_text_parser() {
        codegen::external_bodies::link_text_parser(codegen_ctx.context, &codegen_ctx.module)?;
    }

    if codegen_ctx
        .module
        .get_function(codegen::external_bodies::TEXT_FORMAT_ENTRY_POINT)
        .is_some()
    {
        codegen::external_bodies::link_text_format(codegen_ctx.context, &codegen_ctx.module)?;
    }

    codegen::host_math::link_host_math(codegen_ctx.context, &codegen_ctx.module)?;
    codegen::host_math::expand_fused_multiply_add(codegen_ctx.context, &codegen_ctx.module, cpu)?;

    // Link self-contained soft-float conversion builtins when the module uses
    // f16/bf16, so the emitted object resolves the half-precision libcalls
    // itself instead of depending on a platform runtime (libgcc/compiler-rt),
    // which is absent under the Windows linkers. See `softfloat`.
    if softfloat::module_uses_half_precision(&codegen_ctx.module) {
        softfloat::link_builtins(codegen_ctx.context, &codegen_ctx.module)
            .map_err(CodegenError::LlvmError)?;
    }

    if let Err(err) = codegen_ctx.module.verify() {
        return Err(CodegenError::LlvmError(format!(
            "module verification failed: {}",
            err
        )));
    }

    Ok(codegen_ctx)
}

impl OptimizationLevelSetting {
    /// The name of the LLVM middle-end pass pipeline to run before instruction
    /// selection, or `None` at -O0 where the IR is handed to the backend as emitted.
    ///
    /// `TargetMachine`'s own optimization level only tunes instruction selection and
    /// register allocation: it runs no IR passes at all. Without this pipeline every
    /// local stays in the `alloca` codegen gave it (no mem2reg/SROA), no call is
    /// inlined, and nothing is hoisted out of a loop, so -O1..-O3 emit essentially
    /// the same code as -O0.
    fn pass_pipeline(self) -> Option<&'static str> {
        match self {
            // -O0 also selects checked arithmetic; leaving the IR untouched keeps
            // every overflow check and bounds guard exactly where codegen put it.
            Self::O0 => None,
            Self::O1 => Some("default<O1>"),
            Self::O2 => Some("default<O2>"),
            Self::O3 => Some("default<O3>"),
        }
    }
}

/// Build the target machine for the host's architecture and `cpu`, at `optimization`'s
/// backend level.
///
/// Split out of `emit_object_code` so `optimize_module` can be driven directly by the
/// tests that assert on the IR the pipeline produces.
pub(crate) fn host_target_machine(
    optimization: OptimizationLevelSetting,
    cpu: &TargetCpu,
) -> CodegenResult<(
    inkwell::targets::TargetMachine,
    inkwell::targets::TargetTriple,
)> {
    let target_triple = inkwell::targets::TargetMachine::get_default_triple();
    inkwell::targets::Target::initialize_native(&inkwell::targets::InitializationConfig::default())
        .map_err(CodegenError::InitializationFailed)?;

    let target = inkwell::targets::Target::from_triple(&target_triple)
        .map_err(|e| CodegenError::InitializationFailed(format!("failed to get target: {}", e)))?;

    let target_machine = target
        .create_target_machine(
            &target_triple,
            cpu.name(),
            cpu.features(),
            optimization.to_llvm(),
            // PIC relocation model is required so the emitted object can be linked into
            // a PIE executable (the default on modern Linux distributions). RelocMode::Default
            // maps to Static on some targets, which emits R_X86_64_32 relocations that ld
            // rejects with -pie.
            inkwell::targets::RelocMode::PIC,
            inkwell::targets::CodeModel::Default,
        )
        .ok_or_else(|| {
            CodegenError::InitializationFailed("failed to create target machine".to_string())
        })?;

    Ok((target_machine, target_triple))
}

/// Which of an object's symbols code outside it may reach.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Exports {
    /// Every function and global the program defines: the object may be a library.
    All,
    /// The C `main` alone: the object is linked straight into an executable.
    Main,
}

/// C symbols a bare-name export must not take: what the backend calls, and what LLVM's
/// library calls lower to. A `float` form of a math function (`expf`) is matched by its
/// `f`-less name.
const C_LIBRARY_SYMBOLS: &[&str] = &[
    "abort",
    "atoi",
    "calloc",
    "exit",
    "free",
    "malloc",
    "memcmp",
    "memcpy",
    "memmove",
    "memset",
    "bcmp",
    "realloc",
    "snprintf",
    "write",
    "acos",
    "acosh",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "cbrt",
    "ceil",
    "copysign",
    "cos",
    "cosh",
    "erf",
    "exp",
    "exp10",
    "exp2",
    "expm1",
    "fabs",
    "floor",
    "fma",
    "fmax",
    "fmin",
    "fmod",
    "frexp",
    "hypot",
    "ldexp",
    "lgamma",
    "llrint",
    "llround",
    "log",
    "log10",
    "log1p",
    "log2",
    "lrint",
    "lround",
    "modf",
    "nearbyint",
    "pow",
    "remainder",
    "rint",
    "round",
    "roundeven",
    "sin",
    "sincos",
    "sinh",
    "sqrt",
    "tan",
    "tanh",
    "tgamma",
    "trunc",
];

/// Give each root-module function of a library build its source name as a symbol: an
/// external function under that name forwarding to the body, which codegen emits under
/// `program_symbol`. The tools and C code that load a `--emit obj` function by name keep
/// working. A name the module already uses, or a C library symbol, is refused rather than
/// exported, since the export would bind every call to that symbol, the backend's and
/// LLVM's library calls included.
fn export_root_functions(
    codegen_ctx: &CodegenContext<'_>,
    program: &HirProgram,
) -> CodegenResult<()> {
    let builder = codegen_ctx.context.create_builder();
    for item in &program.items {
        let HirItem::Function(function) = item else {
            continue;
        };
        let name = function.name.as_str();
        // `main` is emitted under its own name, a module item (`geo::make`) is not the root
        // module's, and a tensor operation outlined by lowering is no function the source
        // declared. A root generic's instance (`id$g_i32`, a `$` no source name holds) is
        // exported too: the differential harnesses load instances by name.
        let declared = name.split('$').next().unwrap_or(name);
        if name == "main"
            || function.target.outlined()
            || !declared.chars().all(|c| c.is_alphanumeric() || c == '_')
        {
            continue;
        }
        let Some(&body) = codegen_ctx.functions.get(name) else {
            continue;
        };
        let module = &codegen_ctx.module;
        if module.get_function(name).is_some()
            || module.get_global(name).is_some()
            || C_LIBRARY_SYMBOLS.contains(&name)
            || name
                .strip_suffix('f')
                .is_some_and(|double| C_LIBRARY_SYMBOLS.contains(&double))
        {
            return Err(CodegenError::ExportClash(name.to_string()));
        }
        let export = module.add_function(name, body.get_type(), None);
        builder.position_at_end(codegen_ctx.context.append_basic_block(export, "entry"));
        let args: Vec<inkwell::values::BasicMetadataValueEnum<'_>> =
            export.get_param_iter().map(Into::into).collect();
        let call = builder.build_call(body, &args, "")?;
        call.set_tail_call(true);
        match call.try_as_basic_value().basic() {
            Some(value) => builder.build_return(Some(&value))?,
            None => builder.build_return(None)?,
        };
    }
    Ok(())
}

/// Give every function and global `module` defines internal linkage, except `main`.
///
/// Declarations keep their linkage, since the linker resolves them, and so does anything
/// not plainly external: the soft-float builtins are `weak_odr` because instruction
/// selection calls them after the pipeline has run, and must find them still there.
fn internalize_all_but_main(module: &inkwell::module::Module<'_>) {
    use inkwell::module::Linkage;

    for function in module.get_functions() {
        if function.count_basic_blocks() > 0
            && function.get_linkage() == Linkage::External
            && function.get_name().to_bytes() != b"main"
        {
            function.set_linkage(Linkage::Internal);
        }
    }
    for global in module.get_globals() {
        if global.get_initializer().is_some() && global.get_linkage() == Linkage::External {
            global.set_linkage(Linkage::Internal);
        }
    }
}

/// Stamp `codegen_ctx`'s module with its target and run the IR pass pipeline over it.
fn optimize_module(
    codegen_ctx: &CodegenContext<'_>,
    target_machine: &inkwell::targets::TargetMachine,
    target_triple: &inkwell::targets::TargetTriple,
    optimization: OptimizationLevelSetting,
    exports: Exports,
) -> CodegenResult<()> {
    // Stamp the module with the target it is being compiled for. Without a data layout
    // the optimizer falls back to defaults and cannot reason about the size, alignment,
    // or pointer width of the types it is transforming, which degrades SROA, GVN, and
    // the vectorizer, and would be outright wrong for any target whose layout differs
    // from the default guess.
    codegen_ctx
        .module
        .set_data_layout(&target_machine.get_target_data().get_data_layout());
    codegen_ctx.module.set_triple(target_triple);

    // Run the IR pass pipeline before instruction selection. `create_target_machine`'s
    // optimization level governs only the backend (ISel, scheduling, regalloc); the
    // middle-end passes that promote allocas to SSA values, inline, and hoist
    // loop-invariant work have to be requested separately.
    if let Some(pipeline) = optimization.pass_pipeline() {
        // Only where a pipeline runs: at -O0 nothing would act on the narrower linkage.
        if exports == Exports::Main {
            internalize_all_but_main(&codegen_ctx.module);
        }
        codegen_ctx
            .module
            .run_passes(
                pipeline,
                target_machine,
                inkwell::passes::PassBuilderOptions::create(),
            )
            .map_err(|e| {
                CodegenError::LlvmError(format!(
                    "optimization pipeline `{}` failed: {}",
                    pipeline, e
                ))
            })?;
    }

    Ok(())
}

/// Emit linkable object code for an already-verified module.
fn emit_object_code(
    codegen_ctx: &CodegenContext<'_>,
    optimization: OptimizationLevelSetting,
    cpu: &TargetCpu,
    exports: Exports,
) -> CodegenResult<Vec<u8>> {
    let (target_machine, target_triple) = host_target_machine(optimization, cpu)?;
    optimize_module(
        codegen_ctx,
        &target_machine,
        &target_triple,
        optimization,
        exports,
    )?;

    let object_code = target_machine
        .write_to_memory_buffer(&codegen_ctx.module, inkwell::targets::FileType::Object)
        .map_err(|e| CodegenError::LlvmError(format!("failed to generate object code: {}", e)))?;

    Ok(object_code.as_slice().to_vec())
}

#[cfg(test)]
mod tests;
