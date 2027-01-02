use std::collections::HashMap;

use inkwell::context::Context;
use inkwell::memory_buffer::MemoryBuffer;
use inkwell::module::{Linkage, Module};
use inkwell::types::{BasicMetadataTypeEnum, BasicTypeEnum};
use inkwell::values::{
    BasicMetadataValueEnum, BasicValueEnum, FunctionValue, IntValue, PointerValue,
};
use inkwell::{AddressSpace, IntPredicate};
use neuro_hir::{HirFunction, HirTarget};

use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;
use crate::{BodyMemory, ExternalBodies};

use super::context::CodegenContext;
use super::device_memory::{
    DEVICE_ALLOC_FN, DEVICE_CHECK_FN, DEVICE_CLONE_FN, DEVICE_COPY_FN, DEVICE_JOIN_FN,
    DEVICE_MARK_FN, DEVICE_MOVE_FN, DEVICE_RELEASE_FN, DEVICE_RESTORE_FN, DEVICE_SWITCH_FN,
    DEVICE_TENSOR_ALLOC_FN, DEVICE_TENSOR_FREE_FN, DEVICE_UPLOAD_FN, GPU_FALLBACK_GLOBAL,
    GPU_LAUNCHER_GLOBAL, GPU_PANIC_FN,
};
use super::extents::ExtentOperand;

/// The GPU runtime a device body calls, in its CUDA or its HIP form. Only the vendor's
/// form is linked in. Both are generated from `gpu_runtime.c`.
const CUDA_RUNTIME_IR: &str = include_str!("gpu_runtime.ll");
const HIP_RUNTIME_IR: &str = include_str!("gpu_runtime_hip.ll");

/// The bits of a checked body's status word that number the check it failed, for a body
/// with `checks` checks: just enough that the all-ones word it starts from numbers none. The
/// bits above them order failures for the body; see [`crate::ExternalBodies::guards`]. The
/// MLIR backend sizes the key the same way.
fn status_check_mask(checks: usize) -> u64 {
    (1 << (usize::BITS - (checks + 1).leading_zeros())) - 1
}

/// The runtime's answer to which body a `@gpu(fallback: true)` function runs: nonzero
/// when it found a usable GPU.
const GPU_USABLE_FN: &str = "__neuro_gpu_usable";

/// A fallback function's two bodies are named after it with these. A `.` cannot appear in
/// a Neuro identifier, so neither can collide with a function the program declares.
const GPU_BODY_SUFFIX: &str = ".gpu";
const HOST_BODY_SUFFIX: &str = ".host";

/// The text parser behind `string.parse::<T>()`, generated from `text_parse.c`.
const TEXT_PARSER_IR: &str = include_str!("text_parse.ll");

/// What the text parser defines, made internal once linked.
pub(crate) const TEXT_PARSER_ENTRY_POINTS: [&str; 3] = [
    "__neuro_parse_int",
    "__neuro_parse_float",
    "__neuro_parse_bool",
];

/// The float renderer behind an interpolated float hole, generated from `text_format.c`.
const TEXT_FORMAT_IR: &str = include_str!("text_format.ll");

/// What the float renderer defines, made internal once linked.
pub(crate) const TEXT_FORMAT_ENTRY_POINT: &str = "__neuro_format_f64";

/// What the runtime defines for the launchers, the staging and device tensors, made
/// internal once linked.
const GPU_RUNTIME_ENTRY_POINTS: [&str; 26] = [
    "mgpuModuleLoad",
    "mgpuModuleLoadJIT",
    "mgpuModuleUnload",
    "mgpuModuleGetFunction",
    "mgpuLaunchKernel",
    "mgpuStreamCreate",
    "mgpuStreamSynchronize",
    "mgpuStreamDestroy",
    "mgpuMemAlloc",
    "mgpuMemFree",
    "mgpuMemcpy",
    DEVICE_ALLOC_FN,
    DEVICE_RELEASE_FN,
    DEVICE_MARK_FN,
    DEVICE_RESTORE_FN,
    DEVICE_SWITCH_FN,
    DEVICE_JOIN_FN,
    DEVICE_TENSOR_ALLOC_FN,
    DEVICE_UPLOAD_FN,
    DEVICE_COPY_FN,
    DEVICE_CLONE_FN,
    DEVICE_MOVE_FN,
    DEVICE_TENSOR_FREE_FN,
    DEVICE_CHECK_FN,
    GPU_USABLE_FN,
    GPU_PANIC_FN,
];

impl<'ctx> CodegenContext<'ctx> {
    /// Define `func_def` as a call to `symbol`, a body lowered outside this backend.
    ///
    /// `symbol` takes MLIR's calling convention: each tensor as an exploded row-major
    /// `memref` descriptor, each scalar as itself, and the result as one more descriptor
    /// after them (one per tensor of a tuple result), naming a buffer this side allocates.
    /// The function keeps Neuro's own ABI around it, so no caller can tell which backend
    /// computed the body.
    ///
    /// Ownership is the ordinary function's: a by-value tensor parameter was moved in,
    /// so it is released once the body has read it, and a `&Tensor` one is only read.
    ///
    /// When `memory` is a device's, every buffer `symbol` sees is device memory. A host
    /// tensor operand is copied there and a device one passed as it is. With every operand
    /// on the host, the call runs on GPU 0 and the result is written to a device buffer and
    /// copied back into the host tensor returned, so such a caller still passes and
    /// receives host tensors; with any operand on a device, the call runs on that device
    /// and the result is a device tensor there. Operands on two devices abort. Every staged
    /// copy is released before the function returns. A host body refuses a device tensor
    /// at run time.
    pub(crate) fn codegen_external_body(
        &mut self,
        func_def: &HirFunction,
        symbol: &str,
        memory: BodyMemory,
    ) -> CodegenResult<()> {
        let function = *self
            .functions
            .get(&func_def.name)
            .ok_or_else(|| CodegenError::UndefinedFunction(func_def.name.clone()))?;
        let entry = self.context.append_basic_block(function, "entry");
        self.builder.position_at_end(entry);
        self.current_function = Some(function);
        let params = (0..func_def.params.len())
            .map(|index| {
                function.get_nth_param(index as u32).ok_or_else(|| {
                    CodegenError::InternalError(format!("missing parameter {index}"))
                })
            })
            .collect::<CodegenResult<Vec<_>>>()?;
        match self.emit_external_call(func_def, symbol, memory, &params)? {
            Some(value) => self.builder.build_return(Some(&value))?,
            None => self.builder.build_return(None)?,
        };
        Ok(())
    }

    /// The call [`Self::codegen_external_body`] makes, emitted where the builder stands over
    /// `values`, the arguments of `func_def`'s parameters, and the value it returns. A call
    /// to a host body is expanded at its call site this way, so its result is allocated
    /// where the caller allocates, the arena of a `pool` body included.
    pub(crate) fn emit_external_call(
        &mut self,
        func_def: &HirFunction,
        symbol: &str,
        memory: BodyMemory,
        values: &[BasicValueEnum<'ctx>],
    ) -> CodegenResult<Option<BasicValueEnum<'ctx>>> {
        let ptr_type = self.context.ptr_type(AddressSpace::default());
        let mut arg_types: Vec<BasicMetadataTypeEnum<'ctx>> = Vec::new();
        let mut args: Vec<BasicMetadataValueEnum<'ctx>> = Vec::new();
        let mut consumed = Vec::new();

        // Every tensor handle is read before any is staged, because where the call runs,
        // and so where its first staged copy goes, depends on all of them.
        let mut operands = Vec::new();
        for (param, value) in func_def.params.iter().zip(values.iter().copied()) {
            let ty = Type::from_hir(&param.ty);
            let handle = match &ty {
                Type::Tensor { .. } => {
                    consumed.push(value.into_pointer_value());
                    Some(value.into_pointer_value())
                }
                // A `&Tensor` is the address of a cell holding the handle.
                Type::Reference { inner, .. } if matches!(**inner, Type::Tensor { .. }) => Some(
                    self.builder
                        .build_load(ptr_type, value.into_pointer_value(), "external.borrow")?
                        .into_pointer_value(),
                ),
                _ => None,
            };
            operands.push((value, ty, handle));
        }
        // Every operand's run-time value for the extents the results are sized from: a tensor
        // reads its own extents from its handle, an integer is its own extent.
        let extent_operands: Vec<ExtentOperand<'ctx>> = operands
            .iter()
            .map(|(value, ty, handle)| match (handle, value) {
                (Some(handle), _) => ExtentOperand::Tensor {
                    handle: *handle,
                    shape: tensor_shape_of(ty.referent()),
                },
                (None, BasicValueEnum::IntValue(value)) if ty.is_int_like() => {
                    ExtentOperand::Integer {
                        value: *value,
                        signed: !ty.is_unsigned_like(),
                    }
                }
                _ => ExtentOperand::Other,
            })
            .collect();

        let mut staging = match memory {
            BodyMemory::Host => None,
            BodyMemory::Device => {
                let handles: Vec<_> = operands.iter().filter_map(|(_, _, h)| *h).collect();
                Some(self.open_device_staging(&handles)?)
            }
        };

        // A tensor operation with no device form runs its host body on a GPU operand too,
        // through a host copy, and its result follows the operands back. No tensor reaches a
        // GPU on Windows, and no GPU runtime is linked there for the copy to call.
        let fetching = !cfg!(target_os = "windows")
            && memory == BodyMemory::Host
            && func_def.target == HirTarget::FollowsOperands
            && self.expanded_calls.contains_key(&func_def.name);
        let mut fetched = Vec::new();
        // What the kernels write back: a `&mut` tensor operand, and the result.
        let mut written_back = Vec::new();
        for (value, ty, handle) in operands {
            let Some(handle) = handle else {
                arg_types.push(value.get_type().into());
                args.push(value.into());
                continue;
            };
            let tensor_ty = ty.referent();
            let data = match staging.as_mut() {
                Some(staging) if matches!(ty, Type::Reference { mutable: true, .. }) => {
                    let output = self.stage_output(staging, tensor_ty, handle)?;
                    let written = output.written;
                    written_back.push(output);
                    written
                }
                Some(staging) => self.stage_operand(staging, tensor_ty, handle)?,
                None if fetching => {
                    let written = matches!(ty, Type::Reference { mutable: true, .. });
                    let (data, operand) = self.fetch_to_host(handle, tensor_ty, written)?;
                    fetched.push(operand);
                    data
                }
                None => self.load_host_data(handle, func_def.span.start)?,
            };
            // The descriptor's extents and strides are the handle's own, which describe a
            // dynamic operand's run-time shape and a static one's constants alike.
            let (extents, strides) = self.handle_axes(handle, &tensor_shape_of(tensor_ty))?;
            self.push_memref_descriptor(&extents, &strides, data, &mut arg_types, &mut args)?;
        }

        // A checked body reports a failed check through a status word, which it takes
        // between its parameters and its results.
        let guards = self
            .external_guards
            .get(symbol)
            .cloned()
            .unwrap_or_default();
        let status = match guards.is_empty() {
            true => None,
            false => {
                let status_ty = status_type();
                let i64_type = self.context.i64_type();
                // All ones, above every key, which a failed check lowers. The slot sits
                // in the entry block: an expanded call is emitted where it is written,
                // and a slot allocated inside a loop body grows the frame per iteration.
                let slot = self.entry_alloca(i64_type, "external.status")?;
                self.builder.build_store(slot, i64_type.const_all_ones())?;
                let data = match staging.as_mut() {
                    Some(staging) => {
                        let staged = self.stage_status(staging, slot, &status_ty)?;
                        let written = staged.written;
                        written_back.push(staged);
                        written
                    }
                    None => slot,
                };
                let extents = self.axis_extents(&tensor_shape_of(&status_ty), &[])?;
                let strides = self.row_major_values(&extents)?;
                self.push_memref_descriptor(&extents, &strides, data, &mut arg_types, &mut args)?;
                Some(slot)
            }
        };

        // A `@kernel` returns nothing: it computes into its `&mut` tensors. A tuple
        // (`.topk`'s values and indices) is one out-param per tensor, in order.
        let result_ty = Type::from_hir(&func_def.return_type);
        let parts = match &result_ty {
            Type::Void => Vec::new(),
            Type::Tuple(parts) => parts.clone(),
            single => vec![single.clone()],
        };
        let mut results = Vec::with_capacity(parts.len());
        let mut next_extent = 0;
        for part in &parts {
            let shape = tensor_shape_of(part);
            let open = shape.iter().filter(|extent| extent.is_none()).count();
            let dims = func_def
                .result_extents
                .get(next_extent..next_extent + open)
                .ok_or_else(|| {
                    CodegenError::InternalError(format!(
                        "`{}` sizes its result from fewer extents than its dynamic axes need",
                        func_def.name
                    ))
                })?
                .iter()
                .map(|extent| self.eval_extent(extent, &extent_operands))
                .collect::<CodegenResult<Vec<_>>>()?;
            next_extent += open;
            let extents = self.axis_extents(&shape, &dims)?;
            let strides = self.row_major_values(&extents)?;
            let bytes = self.element_run(part, &dims, func_def.span.start)?.bytes;
            let (handle, written) = match staging.as_mut() {
                Some(staging) => {
                    let staged = self.stage_result(staging, part, &dims, bytes)?;
                    let (handle, written) = (staged.handle, staged.written);
                    written_back.push(staged);
                    (handle, written)
                }
                None => {
                    let result = self.alloc_dlpack_tensor(part, "external.result", &dims, bytes)?;
                    (result, self.load_dlpack_data(result)?)
                }
            };
            self.push_memref_descriptor(&extents, &strides, written, &mut arg_types, &mut args)?;
            results.push(handle);
        }

        let callee = self.module.get_function(symbol).unwrap_or_else(|| {
            self.module.add_function(
                symbol,
                self.context.void_type().fn_type(&arg_types, false),
                None,
            )
        });
        self.builder.build_call(callee, &args, "")?;

        if let Some(staging) = staging {
            self.close_device_staging(staging, &written_back)?;
        }
        if !fetched.is_empty() {
            let tensors: Vec<_> = results
                .iter()
                .zip(&parts)
                .filter(|(_, part)| matches!(part, Type::Tensor { .. }))
                .map(|(handle, part)| (*handle, part.clone()))
                .collect();
            self.settle_fetched(&fetched, &tensors)?;
        }
        if let Some(slot) = status {
            let i64_type = self.context.i64_type();
            let key = self
                .builder
                .build_load(i64_type, slot, "external.status")?
                .into_int_value();
            let failed = self.builder.build_and(
                key,
                i64_type.const_int(status_check_mask(guards.len()), false),
                "external.failed",
            )?;
            for (index, guard) in guards.iter().enumerate() {
                let number = i64_type.const_int(index as u64 + 1, false);
                let ok = self.builder.build_int_compare(
                    IntPredicate::NE,
                    failed,
                    number,
                    "external.passed",
                )?;
                self.codegen_body_guard(ok, guard.kind, guard.offset)?;
            }
        }
        for handle in consumed {
            self.build_dlpack_release(handle)?;
        }
        match (&result_ty, results.as_slice()) {
            (Type::Void, _) => Ok(None),
            (Type::Tuple(_), handles) => {
                let BasicTypeEnum::StructType(tuple) = self.get_any_llvm_type(&result_ty)? else {
                    return Err(CodegenError::InternalError(
                        "a tuple result does not lower to a struct".to_string(),
                    ));
                };
                let mut packed = tuple.get_undef();
                for (index, handle) in handles.iter().enumerate() {
                    packed = self
                        .builder
                        .build_insert_value(packed, *handle, index as u32, "external.pair")?
                        .into_struct_value();
                }
                Ok(Some(packed.into()))
            }
            (_, [handle]) => Ok(Some((*handle).into())),
            _ => Err(CodegenError::InternalError(
                "a tensor result staged no buffer".to_string(),
            )),
        }
    }

    /// Define `func_def`, a `@gpu(fallback: true)` function whose kernels `symbol`
    /// launches, as a choice between two bodies: the staged device one where the runtime
    /// found a usable GPU, and the host one where it did not: `host`, a body lowered
    /// outside this backend, or else this backend's own. The runtime probes once, when the
    /// first module loads before `main`, so every call in a run takes the same branch.
    pub(crate) fn codegen_gpu_fallback(
        &mut self,
        func_def: &HirFunction,
        symbol: &str,
        host: Option<&str>,
        func_types: &HashMap<String, Type>,
    ) -> CodegenResult<()> {
        self.codegen_body_choice(func_def, (symbol, host), func_types, |this, _| {
            let i32_type = this.context.i32_type();
            let probe = this.extern_fn(GPU_USABLE_FN, i32_type.fn_type(&[], false));
            let usable = this
                .builder
                .build_call(probe, &[], "gpu.usable")?
                .try_as_basic_value()
                .basic()
                .ok_or_else(|| {
                    CodegenError::InternalError(format!("{GPU_USABLE_FN} returned void"))
                })?
                .into_int_value();
            Ok(this.builder.build_int_compare(
                IntPredicate::NE,
                usable,
                i32_type.const_zero(),
                "gpu.chosen",
            )?)
        })
    }

    /// Define `func_def`, a function outlined from one tensor operation whose kernels
    /// `symbol` launches, as a choice made per call: the staged device body when any tensor
    /// operand lives on a GPU, and the host body (`host`, as for
    /// [`Self::codegen_gpu_fallback`]) when every one is a host tensor.
    pub(crate) fn codegen_follows_operands(
        &mut self,
        func_def: &HirFunction,
        symbol: &str,
        host: Option<&str>,
        func_types: &HashMap<String, Type>,
    ) -> CodegenResult<()> {
        self.codegen_body_choice(func_def, (symbol, host), func_types, |this, function| {
            let values: Vec<_> = function.get_param_iter().collect();
            this.any_operand_on_device(func_def, &values)
        })
    }

    /// Whether any tensor among `values`, the arguments of `func_def`'s parameters, lives
    /// on a device, which is where a `FollowsOperands` call then runs.
    pub(crate) fn any_operand_on_device(
        &mut self,
        func_def: &HirFunction,
        values: &[BasicValueEnum<'ctx>],
    ) -> CodegenResult<IntValue<'ctx>> {
        let ptr_type = self.context.ptr_type(AddressSpace::default());
        let mut resident = self.context.bool_type().const_zero();
        for (param, value) in func_def.params.iter().zip(values) {
            let handle = match Type::from_hir(&param.ty) {
                Type::Tensor { .. } => value.into_pointer_value(),
                Type::Reference { inner, .. } if matches!(*inner, Type::Tensor { .. }) => self
                    .builder
                    .build_load(ptr_type, value.into_pointer_value(), "operand.handle")?
                    .into_pointer_value(),
                _ => continue,
            };
            let on_host = self.dlpack_on_host(handle)?;
            let here = self.builder.build_not(on_host, "operand.resident")?;
            resident = self.builder.build_or(resident, here, "device.chosen")?;
        }
        Ok(resident)
    }

    /// Define `func_def` as a branch between two bodies of its own: the staged device one
    /// launching `device`'s kernels where `choose` answers true, and the host one elsewhere,
    /// `host`'s if there is one. `choose` is emitted at the entry of the function being
    /// defined.
    fn codegen_body_choice(
        &mut self,
        func_def: &HirFunction,
        (device, host): (&str, Option<&str>),
        func_types: &HashMap<String, Type>,
        choose: impl FnOnce(&mut Self, FunctionValue<'ctx>) -> CodegenResult<IntValue<'ctx>>,
    ) -> CodegenResult<()> {
        let function = *self
            .functions
            .get(&func_def.name)
            .ok_or_else(|| CodegenError::UndefinedFunction(func_def.name.clone()))?;
        let signature = func_types
            .get(&func_def.name)
            .cloned()
            .ok_or_else(|| CodegenError::UndefinedFunction(func_def.name.clone()))?;

        let gpu = self.declare_body_copy(func_def, function, GPU_BODY_SUFFIX);
        self.codegen_external_body(&gpu, device, BodyMemory::Device)?;
        let host_copy = self.declare_body_copy(func_def, function, HOST_BODY_SUFFIX);
        match host {
            Some(symbol) => self.codegen_external_body(&host_copy, symbol, BodyMemory::Host)?,
            None => self.codegen_function(
                &host_copy,
                &HashMap::from([(host_copy.name.clone(), signature)]),
            )?,
        }

        let entry = self.context.append_basic_block(function, "entry");
        let on_gpu = self.context.append_basic_block(function, "on_gpu");
        let on_host = self.context.append_basic_block(function, "on_host");
        self.builder.position_at_end(entry);
        self.current_function = Some(function);
        let chosen = choose(self, function)?;
        self.builder
            .build_conditional_branch(chosen, on_gpu, on_host)?;

        let args: Vec<BasicMetadataValueEnum<'ctx>> =
            function.get_param_iter().map(Into::into).collect();
        for (block, body) in [(on_gpu, &gpu.name), (on_host, &host_copy.name)] {
            self.builder.position_at_end(block);
            let callee = *self
                .functions
                .get(body)
                .ok_or_else(|| CodegenError::UndefinedFunction(body.clone()))?;
            let result = self.builder.build_call(callee, &args, "")?;
            match result.try_as_basic_value().basic() {
                Some(value) => self.builder.build_return(Some(&value))?,
                None => self.builder.build_return(None)?,
            };
        }
        Ok(())
    }

    /// `func_def` renamed with `suffix`, declared internal with `function`'s signature.
    fn declare_body_copy(
        &mut self,
        func_def: &HirFunction,
        function: FunctionValue<'ctx>,
        suffix: &str,
    ) -> HirFunction {
        let copy = HirFunction {
            name: format!("{}{suffix}", func_def.name),
            ..func_def.clone()
        };
        let declared =
            self.module
                .add_function(&copy.name, function.get_type(), Some(Linkage::Internal));
        self.functions.insert(copy.name.clone(), declared);
        copy
    }

    /// Append the `memref` descriptor for a tensor buffer at `data`: the buffer as both the
    /// allocated and the aligned pointer (the callee frees neither), a zero offset, then the
    /// extents and the row-major element strides, all `i64`s that are constants for a static
    /// tensor.
    fn push_memref_descriptor(
        &self,
        extents: &[IntValue<'ctx>],
        strides: &[IntValue<'ctx>],
        data: PointerValue<'ctx>,
        arg_types: &mut Vec<BasicMetadataTypeEnum<'ctx>>,
        args: &mut Vec<BasicMetadataValueEnum<'ctx>>,
    ) -> CodegenResult<()> {
        let i64_type = self.context.i64_type();
        for pointer in [data, data] {
            arg_types.push(pointer.get_type().into());
            args.push(pointer.into());
        }
        let integers = std::iter::once(i64_type.const_zero())
            .chain(extents.iter().copied())
            .chain(strides.iter().copied());
        for integer in integers {
            arg_types.push(i64_type.into());
            args.push(integer.into());
        }
        Ok(())
    }
}

/// The shape of a tensor type, or no axes for anything else. A call only asks this of a
/// parameter or result it has already typed as a tensor.
fn tensor_shape_of(ty: &Type) -> Vec<Option<usize>> {
    match ty {
        Type::Tensor { shape, .. } => shape.clone(),
        _ => Vec::new(),
    }
}

/// The status word a checked body reports through, as the one-element tensor its descriptor
/// describes.
fn status_type() -> Type {
    Type::Tensor {
        element: Box::new(Type::I64),
        shape: vec![Some(1)],
    }
}

/// Parse the bodies' IR and link it into `module`, then make each symbol internal:
/// they exist only to be called by the functions
/// [`CodegenContext::codegen_external_body`] wraps around them, so the optimizer may
/// inline them and drop what remains.
pub(crate) fn link_external_bodies<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    bodies: &ExternalBodies,
    cpu: &crate::TargetCpu,
) -> CodegenResult<()> {
    let parsed = parse_ir(context, &bodies.llvm_ir, "external bodies")?;
    // A host body is the program's tensor arithmetic, so it is optimized whatever `-O` the
    // program is built at, the way a library it calls would be. It computes the same bits:
    // nothing here licenses reassociating float arithmetic, and its checks are code of its
    // own.
    if bodies.memory == BodyMemory::Host {
        // Its math calls the host library a scalar call does, inlined before the loops
        // around them are vectorized.
        super::host_math::route_library_calls(&parsed)?;
        super::host_math::link_host_math(context, &parsed)?;
        // Before the optimizer: a library call per step would keep the loops scalar.
        super::host_math::expand_fused_multiply_add(context, &parsed, cpu)?;
        let (machine, triple) =
            crate::host_target_machine(crate::OptimizationLevelSetting::O2, cpu)?;
        parsed.set_data_layout(&machine.get_target_data().get_data_layout());
        parsed.set_triple(&triple);
        parsed
            .run_passes(
                "default<O2>",
                &machine,
                inkwell::passes::PassBuilderOptions::create(),
            )
            .map_err(|e| {
                CodegenError::LlvmError(format!("failed to optimize external bodies: {e}"))
            })?;
        super::allocation::set_body_allocations_apart(&parsed);
    }
    module
        .link_in_module(parsed)
        .map_err(|e| CodegenError::LlvmError(format!("failed to link external bodies: {e}")))?;

    for (_, symbol) in &bodies.functions {
        let function = module.get_function(symbol).ok_or_else(|| {
            CodegenError::LlvmError(format!("external bodies do not define `{symbol}`"))
        })?;
        function.set_linkage(Linkage::Internal);
    }
    Ok(())
}

/// Link `vendor`'s GPU runtime into `module`, whose device bodies and staging call it,
/// and make its entry points internal: nothing outside the program calls them.
pub(crate) fn link_gpu_runtime<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    vendor: crate::GpuVendor,
) -> CodegenResult<()> {
    let runtime = match vendor {
        crate::GpuVendor::Nvidia => CUDA_RUNTIME_IR,
        crate::GpuVendor::Amd => HIP_RUNTIME_IR,
    };
    link_ir(context, module, runtime, "the GPU runtime")?;
    internalize(module, &GPU_RUNTIME_ENTRY_POINTS);
    for name in [GPU_FALLBACK_GLOBAL, GPU_LAUNCHER_GLOBAL] {
        if let Some(global) = module.get_global(name) {
            global.set_linkage(Linkage::Internal);
        }
    }
    Ok(())
}

/// Link the text parser into `module`, which calls it, and make its entry points internal:
/// nothing outside the program calls them.
pub(crate) fn link_text_parser<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
) -> CodegenResult<()> {
    link_ir(context, module, TEXT_PARSER_IR, "the text parser")?;
    internalize(module, &TEXT_PARSER_ENTRY_POINTS);
    Ok(())
}

/// Link the float renderer into `module`, which calls it, and make its entry point internal.
pub(crate) fn link_text_format<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
) -> CodegenResult<()> {
    link_ir(context, module, TEXT_FORMAT_IR, "the float renderer")?;
    internalize(module, &[TEXT_FORMAT_ENTRY_POINT]);
    Ok(())
}

pub(crate) fn link_ir<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    ir: &str,
    what: &str,
) -> CodegenResult<()> {
    module
        .link_in_module(parse_ir(context, ir, what)?)
        .map_err(|e| CodegenError::LlvmError(format!("failed to link {what}: {e}")))
}

fn parse_ir<'ctx>(context: &'ctx Context, ir: &str, what: &str) -> CodegenResult<Module<'ctx>> {
    // The IR parser reads a C string, so the text needs the terminator it lacks.
    let mut bytes = ir.as_bytes().to_vec();
    bytes.push(0);
    let buffer = MemoryBuffer::create_from_memory_range_copy(&bytes, what);
    context
        .create_module_from_ir(buffer)
        .map_err(|e| CodegenError::LlvmError(format!("failed to parse {what}: {e}")))
}

pub(crate) fn internalize(module: &Module<'_>, names: &[&str]) {
    for name in names {
        if let Some(function) = module.get_function(name) {
            function.set_linkage(Linkage::Internal);
        }
    }
}

#[cfg(test)]
mod tests;
