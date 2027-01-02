use crate::{
    bridge::{BUFFERIZE, LinkableBodies, fuse, llvm_descent, translate_llvm_dialects},
    context::new_context,
    errors::MlirError,
    guards::{Overflow, Side},
    kernel::kernel_launchers,
    lower::build_linkable_module,
    schedule,
    tensor_arithmetic::read_type,
    tensor_mma::{self, MatrixUnits},
};

use std::{ffi::CString, path::Path, sync::Once};

use melior::{
    Context,
    dialect::arith,
    ir::{
        Block, BlockLike, Identifier, Module, OperationRef, Region, RegionLike, Type, ValueLike,
        attribute::{DenseI32ArrayAttribute, IntegerAttribute},
        operation::{OperationBuilder, OperationLike, WalkOrder, WalkResult},
        r#type::{MemRefType, ShapedTypeLike},
    },
    pass::PassManager,
    utility::parse_pass_pipeline,
};
use neuro_hir::{HirFunction, HirItem, HirProgram, HirTarget, HirType};
use shared_types::Span;

/// The GPU a set of kernels is compiled for, and the chip that fixes its ISA.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuTarget {
    /// NVIDIA through `nvvm`. `chip` is an `sm_NN` compute capability; the kernels ship
    /// as PTX, which the CUDA driver compiles for any GPU at or above it.
    Nvidia { chip: String },
    /// AMD through `rocdl`. `chip` is a `gfxNNN` architecture; the kernels ship as a
    /// code object for exactly that chip.
    Amd { chip: String },
}

/// The chips LLVM 23 has a processor model for (`llc -march=nvptx64 -mcpu=help`, and
/// `-march=amdgcn`, less the `gfxN-generic` families). LLVM only warns about any other name,
/// then crashes selecting AMD instructions without one, so a chip must be on its list.
const NVIDIA_CHIPS: &[&str] = &[
    "sm_20", "sm_21", "sm_30", "sm_32", "sm_35", "sm_37", "sm_50", "sm_52", "sm_53", "sm_60",
    "sm_61", "sm_62", "sm_70", "sm_72", "sm_75", "sm_80", "sm_86", "sm_87", "sm_88", "sm_89",
    "sm_90", "sm_90a", "sm_100", "sm_100a", "sm_100f", "sm_101", "sm_101a", "sm_101f", "sm_103",
    "sm_103a", "sm_103f", "sm_110", "sm_110a", "sm_110f", "sm_120", "sm_120a", "sm_120f", "sm_121",
    "sm_121a", "sm_121f",
];
const AMD_CHIPS: &[&str] = &[
    "gfx600", "gfx601", "gfx602", "gfx700", "gfx701", "gfx702", "gfx703", "gfx704", "gfx705",
    "gfx801", "gfx802", "gfx803", "gfx805", "gfx810", "gfx900", "gfx902", "gfx904", "gfx906",
    "gfx908", "gfx909", "gfx90a", "gfx90c", "gfx942", "gfx950", "gfx1010", "gfx1011", "gfx1012",
    "gfx1013", "gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036",
    "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153",
    "gfx1154", "gfx1170", "gfx1171", "gfx1172", "gfx1200", "gfx1201", "gfx1250", "gfx1251",
    "gfx1310",
];

impl GpuTarget {
    fn chip(&self) -> &str {
        match self {
            GpuTarget::Nvidia { chip } | GpuTarget::Amd { chip } => chip,
        }
    }

    fn known_chips(&self) -> &'static [&'static str] {
        match self {
            GpuTarget::Nvidia { .. } => NVIDIA_CHIPS,
            GpuTarget::Amd { .. } => AMD_CHIPS,
        }
    }

    fn attach_target_pass(&self) -> &'static str {
        match self {
            GpuTarget::Nvidia { .. } => "nvvm-attach-target",
            GpuTarget::Amd { .. } => "rocdl-attach-target",
        }
    }

    fn kernel_conversion_pass(&self) -> &'static str {
        match self {
            GpuTarget::Nvidia { .. } => "convert-gpu-to-nvvm",
            GpuTarget::Amd { .. } => "convert-gpu-to-rocdl",
        }
    }

    /// The `mma.sync` element types the chip computes: `f16` and `bf16` from sm_80, FP8 from
    /// sm_89. An AMD chip's matrix instructions are not used.
    pub(crate) fn matrix_units(&self) -> MatrixUnits {
        let GpuTarget::Nvidia { chip } = self else {
            return MatrixUnits::None;
        };
        match nvidia_generation(chip) {
            Some(80..=88) => MatrixUnits::Half,
            Some(89..) => MatrixUnits::HalfAndFp8,
            _ => MatrixUnits::None,
        }
    }

    /// The `nvvm-attach-target` options past the chip. FP8 `mma.sync` needs PTX 8.4, newer than
    /// LLVM's default for sm_89 and sm_90 (instruction selection aborts without it); a chip from
    /// sm_100 defaults past it.
    fn target_features(&self, fp8: bool) -> &'static str {
        match self {
            GpuTarget::Nvidia { chip }
                if fp8 && nvidia_generation(chip).is_some_and(|sm| sm < 100) =>
            {
                " features=+ptx84"
            }
            _ => "",
        }
    }

    /// What `gpu-module-to-binary` embeds. PTX for NVIDIA, because the driver JIT
    /// loads it and so a compile needs no CUDA toolkit. A code object for AMD,
    /// because HIP loads no assembly; linking one runs ROCm's `ld.lld`.
    fn object_format(&self) -> &'static str {
        match self {
            GpuTarget::Nvidia { .. } => "isa",
            GpuTarget::Amd { .. } => "bin",
        }
    }
}

/// The number of an `sm_NN` chip, its `a` or `f` suffix dropped.
fn nvidia_generation(chip: &str) -> Option<u32> {
    chip.strip_prefix("sm_")?
        .trim_end_matches(['a', 'f'])
        .parse()
        .ok()
}

/// How a function's parallel loops become blocks of threads: the tile sizes, read by
/// loop axis from the outermost, and the `gpu-map-parallel-loops` policy that lays the
/// tiled axes onto x, y and z.
///
/// One list fits one rank only, so each function gets the one its widest tensor needs,
/// and functions that need different ones lower as separate modules. A rank-N tiling
/// handed a loop of lower rank (a reduction's result) still launches, with fewer threads
/// a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Tiling {
    tiles: &'static str,
    policy: &'static str,
}

/// The innermost axis on thread x, 256 threads a block, so a warp's 32 threads read 128
/// contiguous bytes of a row-major `f32` buffer.
const VECTOR: Tiling = Tiling {
    tiles: "256",
    policy: "innermost-first",
};
const MATRIX: Tiling = Tiling {
    tiles: "8,32",
    policy: "innermost-first",
};
const VOLUME: Tiling = Tiling {
    tiles: "1,8,32",
    policy: "innermost-first",
};
/// The outermost axis on x, where the grid has no practical limit: what is left when an
/// outer axis is too long for grid y or z, and for rank 4 and up, whose innermost axis
/// no policy maps.
const OUTERMOST: Tiling = Tiling {
    tiles: "16,16",
    policy: "outermost-first",
};

/// Blocks a launch may have along grid y or z, on NVIDIA and AMD alike.
const MAX_GRID_YZ: usize = 65_535;

/// The tiling for `function`'s loops, from the longest extent each axis has over its
/// tensors, counted from the innermost: broadcasting aligns there, so no operation's
/// loop reaches further.
fn tiling(function: &HirFunction) -> Tiling {
    let mut extents: Vec<usize> = Vec::new();
    for shape in signature_shapes(function) {
        for (axis, extent) in shape.iter().rev().enumerate() {
            // A dynamic axis may be as long as the grid can hold, so it is never assumed to
            // fit the tiles that need a bounded grid y or z.
            let extent = extent.unwrap_or(usize::MAX);
            match extents.get_mut(axis) {
                Some(longest) => *longest = (*longest).max(extent),
                None => extents.push(extent),
            }
        }
    }
    let fits = |axis: usize, tile: usize| extents[axis].div_ceil(tile) <= MAX_GRID_YZ;
    match extents.len() {
        0 | 1 => VECTOR,
        2 if fits(1, 8) => MATRIX,
        3 if fits(1, 8) && fits(2, 1) => VOLUME,
        _ => OUTERMOST,
    }
}

/// The shapes of `function`'s tensor parameters and results.
fn signature_shapes(function: &HirFunction) -> Vec<&[Option<usize>]> {
    let results = match &function.return_type {
        HirType::Tuple(parts) => parts.iter().collect(),
        result => vec![result],
    };
    function
        .params
        .iter()
        .map(|param| read_type(&param.ty))
        .chain(results)
        .filter_map(|ty| match ty {
            HirType::Tensor { shape, .. } => Some(shape.as_slice()),
            _ => None,
        })
        .collect()
}

/// A buffer a launcher needs between two kernels is allocated through
/// `_mlir_memref_to_llvm_alloc` / `_mlir_memref_to_llvm_free` instead of libc, so
/// the caller can hand out device memory: only kernels ever touch it.
const DEVICE_MEMREF_TO_LLVM: &str = "finalize-memref-to-llvm{use-generic-functions=true}";

/// Lower every `@gpu` function, a `fallback: true` one included, into GPU kernels for
/// `target`, with host functions that launch them, or refuse the program if any of them
/// cannot become one.
///
/// A body qualifies exactly when [`lower_for_link`](crate::lower_for_link) would link
/// it were it not `@gpu` and has no rank-0 tensor in it: an operation with no
/// parallel axis has no loop to map, so the launcher would run it on the host
/// against buffers that live on the device. Each symbol's signature is
/// `lower_for_link`'s: the host side takes the same exploded descriptors and
/// out-param, so the LLVM backend's wrapper serves either.
///
/// A symbol's body launches one kernel per `linalg` operation through MLIR's GPU
/// runtime ABI (`mgpuModuleLoad` / `mgpuModuleLoadJIT`, `mgpuLaunchKernel`, the
/// `mgpuStream*` family), which the returned IR declares and nothing here defines.
/// Every pointer in its descriptors must address device memory, and a buffer it
/// needs between two kernels comes from `_mlir_memref_to_llvm_alloc(i64) -> ptr`
/// and goes back through `_mlir_memref_to_llvm_free(ptr)`, both declared and left
/// for the caller to define as device allocations. The kernels are embedded in the
/// IR as device objects and loaded by a global constructor.
///
/// # Errors
///
/// [`MlirError::InvalidGpuChip`] for a chip LLVM has no processor model for, which
/// also keeps anything but a plain name out of the pass pipeline text it is spliced into.
/// [`MlirError::GpuBodiesNotLowered`] naming every `@gpu` function whose body does not
/// qualify. [`MlirError::DeviceLibrariesUnwritten`] when the embedded device math libraries
/// cannot be written to a temporary directory. [`MlirError::GpuSerializationFailed`] when a
/// device object cannot be produced, which for an AMD target means ROCm is not installed.
/// Otherwise as [`translate_to_llvm_ir`](crate::translate_to_llvm_ir).
pub fn lower_for_gpu(
    program: &HirProgram,
    target: &GpuTarget,
    overflow: Overflow,
) -> Result<LinkableBodies, MlirError> {
    lower_with_format(program, target, overflow, target.object_format())
}

/// [`lower_for_gpu`] with the device object format chosen by the caller, so a test
/// can stop an AMD target at assembly on a machine without ROCm.
pub(crate) fn lower_with_format(
    program: &HirProgram,
    target: &GpuTarget,
    overflow: Overflow,
    format: &str,
) -> Result<LinkableBodies, MlirError> {
    let chip = target.chip();
    if !target.known_chips().contains(&chip) {
        return Err(MlirError::InvalidGpuChip(chip.to_string()));
    }

    let context = new_context();
    let (_, (mut functions, mut guards)) = build_linkable_module(
        &context,
        program,
        (overflow, Side::Device(target.matrix_units())),
        &runs_on_gpu,
    )?;
    let refused = refused_bodies(program, &functions);
    if !refused.is_empty() {
        return Err(MlirError::GpuBodiesNotLowered(refused));
    }
    let kernels =
        kernel_launchers(program, target, overflow).map_err(MlirError::KernelBodiesNotLowered)?;
    let toolkit = device_toolkit(target)?;
    let binary = binary_pass(format, toolkit.path())?;

    let mut tilings = Vec::new();
    for function in program.items.iter().filter_map(|item| match item {
        HirItem::Function(function) if functions.iter().any(|(name, _)| *name == function.name) => {
            Some(function)
        }
        _ => None,
    }) {
        let tiling = tiling(function);
        if !tilings.contains(&tiling) {
            tilings.push(tiling);
        }
    }
    let mut lowered = Vec::with_capacity(tilings.len() + 1);
    for tiling in tilings {
        let (mut module, _) = build_linkable_module(
            &context,
            program,
            (overflow, Side::Device(target.matrix_units())),
            &|function| runs_on_gpu(function) && self::tiling(function) == tiling,
        )?;
        schedule::apply(&context, &module, Side::Device(target.matrix_units()))?;
        fuse(&context, &mut module)?;
        run_pipeline(
            &context,
            &mut module,
            &format!("builtin.module({BUFFERIZE})"),
        )
        .map_err(|_| MlirError::PassPipelineFailed)?;
        one_thread_scalars(&context, &module)?;
        let fp8 = tensor_mma::define(&context, &module)?;
        lower_module(
            &context,
            &mut module,
            &gpu_lowering_pipeline(target, tiling, fp8),
            &binary,
        )?;
        lowered.push(module);
    }
    // Kernels take a pipeline of their own: their buffers are the caller's from the start,
    // so there is nothing to bufferize, and the deallocation pass that follows
    // bufferization refuses the loops a kernel body branches through.
    if !kernels.functions.is_empty() {
        let mut kernel_module =
            Module::parse(&context, &kernels.text).ok_or(MlirError::ModuleVerificationFailed)?;
        if !kernel_module.as_operation().verify() {
            return Err(MlirError::ModuleVerificationFailed);
        }
        lower_module(
            &context,
            &mut kernel_module,
            &kernel_lowering_pipeline(target),
            &binary,
        )?;
        lowered.push(kernel_module);
        functions.extend(kernels.functions);
        guards.extend(kernels.guards);
    }
    if lowered.is_empty() {
        return Ok(LinkableBodies {
            llvm_ir: String::new(),
            functions,
            guards,
        });
    }

    Ok(LinkableBodies {
        llvm_ir: translate_llvm_dialects(&lowered)?,
        functions,
        guards,
    })
}

/// The vendor device math libraries `gpu-module-to-binary` links into a kernel module that
/// calls one: NVIDIA's libdevice, which the CUDA EULA lists as redistributable, and ROCm's
/// ocml and ockl (NCSA). They are embedded so that every machine links the same bits, with or
/// without a toolkit installed.
const LIBDEVICE: &[u8] = include_bytes!("../device-libs/libdevice.10.bc");
const OCML: &[u8] = include_bytes!("../device-libs/ocml.bc");
const OCKL: &[u8] = include_bytes!("../device-libs/ockl.bc");

/// A temporary directory laid out as the toolkit `gpu-module-to-binary` searches, holding the
/// embedded libraries `target` links. Passed as the pass's `toolkit`, it stands in for the CUDA
/// or ROCm installation MLIR would otherwise find through the environment, so a toolkit there,
/// or a broken one, changes nothing. An AMD code object is still linked by ROCm's `ld.lld`, so
/// the directory's `llvm` points at ROCm's own where ROCm is installed.
fn device_toolkit(target: &GpuTarget) -> Result<tempfile::TempDir, MlirError> {
    let unwritten = |error: std::io::Error| MlirError::DeviceLibrariesUnwritten(error.to_string());
    let dir = tempfile::Builder::new()
        .prefix("neuroc-device-")
        .tempdir()
        .map_err(unwritten)?;
    let (folder, files): (&str, &[(&str, &[u8])]) = match target {
        GpuTarget::Nvidia { .. } => ("nvvm/libdevice", &[("libdevice.10.bc", LIBDEVICE)]),
        GpuTarget::Amd { .. } => ("amdgcn/bitcode", &[("ocml.bc", OCML), ("ockl.bc", OCKL)]),
    };
    let folder = dir.path().join(folder);
    std::fs::create_dir_all(&folder).map_err(unwritten)?;
    for (name, bytes) in files {
        std::fs::write(folder.join(name), bytes).map_err(unwritten)?;
    }
    #[cfg(unix)]
    if let GpuTarget::Amd { .. } = target {
        let rocm = ["ROCM_PATH", "ROCM_ROOT", "ROCM_HOME"]
            .into_iter()
            .find_map(std::env::var_os)
            .map_or_else(|| "/opt/rocm".into(), std::path::PathBuf::from)
            .join("llvm");
        if rocm.is_dir() {
            std::os::unix::fs::symlink(rocm, dir.path().join("llvm")).map_err(unwritten)?;
        }
    }
    if let GpuTarget::Nvidia { .. } = target {
        precise_sqrt();
    }
    Ok(dir)
}

/// The `gpu-module-to-binary` pass embedding `format` device objects, linked against the
/// libraries in `toolkit`. The path is quoted into the pipeline text, so one holding a quote
/// is refused rather than spliced.
fn binary_pass(format: &str, toolkit: &Path) -> Result<String, MlirError> {
    let path = toolkit
        .to_str()
        .filter(|path| !path.contains('"'))
        .ok_or_else(|| {
            MlirError::DeviceLibrariesUnwritten(format!(
                "the temporary directory `{}` cannot be named in a pass pipeline",
                toolkit.display()
            ))
        })?;
    Ok(format!(
        "builtin.module(gpu-module-to-binary{{format={format} toolkit=\"{path}\"}})"
    ))
}

/// libdevice's `__nv_sqrtf` is correctly rounded only where `__nvvm_reflect("__CUDA_PREC_SQRT")`
/// answers 1, and LLVM's NVVMReflect answers 0 unless told otherwise, which picks
/// `sqrt.approx.f32`. The setting is an LLVM command-line option, process-wide, so it is made
/// once.
fn precise_sqrt() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let argv: Vec<CString> = ["neuroc", "-nvvm-reflect-add=__CUDA_PREC_SQRT=1"]
            .into_iter()
            .filter_map(|arg| CString::new(arg).ok())
            .collect();
        let pointers: Vec<_> = argv.iter().map(|arg| arg.as_ptr()).collect();
        // SAFETY: `pointers` holds NUL-terminated strings that `argv` keeps alive for the
        // call, and the overview is a NUL-terminated literal. LLVM copies what it keeps. The
        // option is registered by the NVPTX target, which every build of this crate links.
        unsafe {
            inkwell::llvm_sys::support::LLVMParseCommandLineOptions(
                pointers.len() as i32,
                pointers.as_ptr(),
                c"".as_ptr(),
            );
        }
    });
}

/// Run `pipeline` over `module`, then embed its kernels through `binary`, a
/// [`binary_pass`].
fn lower_module(
    context: &Context,
    module: &mut Module<'_>,
    pipeline: &str,
    binary: &str,
) -> Result<(), MlirError> {
    run_pipeline(context, module, pipeline).map_err(|_| MlirError::PassPipelineFailed)?;
    run_pipeline(context, module, binary).map_err(|_| MlirError::GpuSerializationFailed)
}

/// Whether `function` is a `@gpu` one whose whole-tensor body the `linalg` path maps
/// onto a grid. A `@kernel` body is the per-thread code itself, lowered apart.
fn is_gpu_body(function: &HirFunction) -> bool {
    matches!(function.target, HirTarget::Gpu | HirTarget::GpuOrHost)
}

/// A `FollowsOperands` function joins the `@gpu` ones, but leniently: one the `linalg`
/// path cannot take keeps its host body alone, which is no error.
fn runs_on_gpu(function: &HirFunction) -> bool {
    is_gpu_body(function) || function.target == HirTarget::FollowsOperands
}

/// Every `@gpu` function missing from `lowered`, with where it is declared.
fn refused_bodies(program: &HirProgram, lowered: &[(String, String)]) -> Vec<(String, Span)> {
    program
        .items
        .iter()
        .filter_map(|item| match item {
            HirItem::Function(function) if is_gpu_body(function) => Some(function),
            _ => None,
        })
        .filter(|function| !lowered.iter().any(|(name, _)| *name == function.name))
        .map(|function| (function.name.clone(), function.span))
        .collect()
}

/// Put each `linalg` operation writing a rank-0 buffer in a loop of one iteration. Such an
/// operation has no parallel axis, so the GPU mapping would leave it in the launcher, where
/// the host would compute it against device buffers. The loop maps to a single thread, which
/// computes it in the host's order. Runs on the bufferized module.
fn one_thread_scalars(context: &Context, module: &Module<'_>) -> Result<(), MlirError> {
    let mut found = Vec::new();
    module.as_operation().walk(WalkOrder::PreOrder, |op| {
        if writes_scalar(op) {
            found.push(op.to_raw());
        }
        WalkResult::Advance
    });
    let index = Type::index(context);
    for raw in found {
        // SAFETY: `raw` is a live operation of `module`, which the caller holds.
        let op = unsafe { OperationRef::from_raw(raw) };
        let location = op.location();
        let block = op.block().ok_or(MlirError::ModuleVerificationFailed)?;
        let constant = |value| {
            arith::constant(
                context,
                IntegerAttribute::new(index, value).into(),
                location,
            )
        };
        let zero = block
            .insert_operation_before(op, constant(0))
            .result(0)?
            .into();
        let one = block
            .insert_operation_before(op, constant(1))
            .result(0)?
            .into();
        let body = Block::new(&[(index, location)]);
        let end = body
            .append_operation(OperationBuilder::new("scf.reduce", location).build()?)
            .to_raw();
        let region = Region::new();
        region.append_block(body);
        let parallel = OperationBuilder::new("scf.parallel", location)
            .add_operands(&[zero, one, one])
            .add_attributes(&[(
                Identifier::new(context, "operandSegmentSizes"),
                DenseI32ArrayAttribute::new(context, &[1, 1, 1, 0]).into(),
            )])
            .add_regions([region])
            .build()?;
        block.insert_operation_before(op, parallel);
        // SAFETY: both are live; `raw` leaves its block for the loop's, ahead of its end.
        unsafe { mlir_sys::mlirOperationMoveBefore(raw, end) };
    }
    Ok(())
}

/// Whether `op` is a `linalg` operation outside any parallel loop whose output is a rank-0
/// buffer.
fn writes_scalar(op: OperationRef<'_, '_>) -> bool {
    let named = |op: OperationRef<'_, '_>, prefix: &str| {
        op.name()
            .as_string_ref()
            .as_str()
            .is_ok_and(|name| name.starts_with(prefix))
    };
    if !named(op, "linalg.") || op.operand_count() == 0 {
        return false;
    }
    let scalar = op
        .operand(op.operand_count() - 1)
        .ok()
        .and_then(|output| MemRefType::try_from(output.r#type()).ok())
        .is_some_and(|output| output.rank() == 0);
    let mut parent = op.parent_operation();
    while let Some(outer) = parent {
        if named(outer, "scf.parallel") || named(outer, "scf.forall") || named(outer, "linalg.") {
            return false;
        }
        parent = outer.parent_operation();
    }
    scalar
}

/// The CPU pipeline past bufferization, with its middle swapped: instead of sequential
/// loops, each `linalg` op becomes `scf.parallel` loops, tiled by `tiling` so the outer loop maps
/// to blocks and the inner one to threads, then a `gpu.launch` outlined into a kernel
/// of its own `gpu.module`. The kernels convert to the vendor dialect inside their
/// modules; `gpu-to-llvm` turns each launch into runtime calls on the host side.
///
/// `gpu-async-region` chains a body's launches on one stream with a single wait at
/// its end. Without it every launch creates a stream, waits for its kernel and
/// destroys the stream, so the host stalls between two kernels that need nothing
/// from it.
///
/// A scheduled contraction (`schedule`) arrives as an `scf.forall` over each thread's
/// register block, which becomes one more parallel loop to map, its vector transfers
/// unrolled first, down to scalars (`target-rank=0`): a strided column read left as a vector
/// loop fills its vector through a dynamic index, which spills to local memory. Inside each kernel module its tiles' subviews become index arithmetic
/// and its vectors convert before the vendor conversion, which handles neither.
///
/// Bufferization runs before this, on its own, so that the tensor-core kernel functions a
/// body calls (`tensor_mma`) get their bodies in between, and `fp8` (one of them multiplies
/// FP8) picks the PTX version their `mma.sync` needs.
///
/// `lower-affine` is there for the index arithmetic `convert-parallel-loops-to-gpu`
/// writes as `affine.apply`, which the CPU path never produces. Serializing the
/// kernels is a separate run so a missing toolkit is told apart from a lowering
/// bug.
fn gpu_lowering_pipeline(target: &GpuTarget, tiling: Tiling, fp8: bool) -> String {
    format!(
        "builtin.module(func.func(scf-forall-to-parallel,convert-linalg-to-parallel-loops,\
         convert-vector-to-scf{{full-unroll=true target-rank=0}},\
         scf-parallel-loop-tiling{{parallel-loop-tile-sizes={tiles} no-min-max-bounds=true}},\
         gpu-map-parallel-loops{{mapping-policy={policy}}},convert-parallel-loops-to-gpu),\
         gpu-kernel-outlining,func.func(gpu-async-region),\
         {attach}{{chip={chip}{features}}},\
         gpu.module(expand-strided-metadata,lower-affine,convert-vector-to-llvm,{convert}),\
         lower-affine,{descent},gpu-to-llvm,reconcile-unrealized-casts)",
        tiles = tiling.tiles,
        policy = tiling.policy,
        attach = target.attach_target_pass(),
        chip = target.chip(),
        features = target.target_features(fp8),
        convert = target.kernel_conversion_pass(),
        descent = llvm_descent(DEVICE_MEMREF_TO_LLVM),
    )
}

/// A `@kernel` launcher's descent: the `gpu.launch` outlined into a kernel of its own
/// module, converted for the vendor, and the host side turned into runtime calls, as in
/// [`gpu_lowering_pipeline`] after its `linalg` mapping.
fn kernel_lowering_pipeline(target: &GpuTarget) -> String {
    format!(
        "builtin.module(gpu-kernel-outlining,func.func(gpu-async-region),\
         {attach}{{chip={chip}}},\
         gpu.module({convert}),\
         lower-affine,{descent},gpu-to-llvm,reconcile-unrealized-casts)",
        attach = target.attach_target_pass(),
        chip = target.chip(),
        convert = target.kernel_conversion_pass(),
        descent = llvm_descent(DEVICE_MEMREF_TO_LLVM),
    )
}

fn run_pipeline(
    context: &Context,
    module: &mut Module<'_>,
    pipeline: &str,
) -> Result<(), melior::Error> {
    let manager = PassManager::new(context);
    parse_pass_pipeline(manager.as_operation_pass_manager(), pipeline)?;
    manager.run(module)
}

#[cfg(test)]
mod tests;
