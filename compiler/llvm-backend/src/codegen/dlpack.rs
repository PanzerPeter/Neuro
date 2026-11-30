// The DLPack exchange structure a tensor value points at.
//
// A tensor value is not a buffer pointer with a conversion step waiting at the FFI
// boundary: it is a `DLManagedTensorVersioned*`, so the pointer a Neuro program moves
// around is the pointer NumPy, PyTorch, or JAX consumes. That also settles ownership
// once: the `deleter` field is the single release path, used by a tensor leaving scope
// and by a foreign consumer that took the handle, so there is no private free for a
// consumer to race with.

use inkwell::module::Linkage;
use inkwell::values::{BasicValueEnum, FunctionValue, IntValue, PointerValue};

use inkwell::AddressSpace;
use inkwell::types::BasicType;

use crate::codegen::alias::MemoryClass;
use crate::codegen::context::{ALIGNED_ALLOC_FN, CodegenContext};
use crate::errors::{CodegenError, CodegenResult};
use crate::types::{Type, is_dynamic, static_extents};

/// DLPack version this compiler produces. 1.1 is the versioned structure; the
/// unversioned `DLManagedTensor` it replaced is deprecated.
const DLPACK_VERSION_MAJOR: u64 = 1;
const DLPACK_VERSION_MINOR: u64 = 1;

/// `kDLCPU`, `kDLCUDA` and `kDLROCM`: a buffer in host memory, or in an NVIDIA or AMD
/// GPU's. A transfer flips this field and the buffer it describes rather than changing
/// the layout.
const DLPACK_DEVICE_CPU: u64 = 1;
const DLPACK_DEVICE_CUDA: u64 = 2;
const DLPACK_DEVICE_ROCM: u64 = 10;

/// What a host operation that reached a device tensor reports. The host cannot read
/// device memory, so the alternative is a segmentation fault.
const DEVICE_TENSOR_ON_HOST: &str = "this tensor lives on a GPU, where host code cannot read it: move it back with `.to(Device::CPU)` first";

/// The alignment the SIMD and device-transfer paths want, and what this backend
/// guarantees. It is deliberately NOT what the DLPack header asks for: that header
/// specifies a `data` pointer "always aligned to 256 bytes as in CUDA", reached via
/// `byte_offset`. No major implementation honours it (PyTorch, CuPy, TensorFlow and TVM
/// all pass unaligned pointers with `byte_offset = 0`), so 64 interoperates with every
/// consumer that exists while 256 would only satisfy a rule the ecosystem abandoned.
pub(crate) const DLPACK_DATA_ALIGN: u64 = 64;

/// `lanes` is 1 for every Neuro element type: a vector element would be a language
/// feature of its own rather than an encoding of one.
const DLPACK_LANES: u64 = 1;

/// The release function every tensor handle carries. One definition serves every tensor
/// type, because the structure holds everything the free needs; a device tensor carries
/// the second, which returns its buffer to the GPU runtime.
const DLPACK_DELETER_FN: &str = "__neuro_dlpack_deleter";
const DLPACK_DEVICE_DELETER_FN: &str = "__neuro_dlpack_device_deleter";
const DLPACK_VIEW_DELETER_FN: &str = "__neuro_dlpack_view_deleter";

/// Where a tensor's elements live, which decides its handle's `device` field and deleter.
#[derive(Clone, Copy)]
pub(crate) enum TensorHome<'ctx> {
    Host,
    /// Device memory on the GPU with this index.
    Gpu(IntValue<'ctx>),
}

/// How a deleter returns the element buffer: to the host allocator, or to the GPU
/// runtime, which also needs the device the buffer is on.
#[derive(Clone, Copy)]
enum DataRelease<'ctx> {
    Host(FunctionValue<'ctx>),
    Device(FunctionValue<'ctx>),
    /// A view: the buffer, the shape arrays and the handle's own storage all belong to
    /// someone else.
    Borrowed,
}

/// Field indices into `DLManagedTensorVersioned`, mirroring the C header's order.
const FIELD_VERSION: u32 = 0;
const FIELD_MANAGER_CTX: u32 = 1;
const FIELD_DELETER: u32 = 2;
const FIELD_FLAGS: u32 = 3;
const FIELD_DL_TENSOR: u32 = 4;

/// The control block's index in the storage block. The exchange structure is field 0, and
/// a struct's first field sits at offset 0, so the storage pointer needs no index at all.
const FIELD_CONTROL: u32 = 1;

/// Field indices into the control block.
const FIELD_DATA_BYTES: u32 = 0;
const FIELD_GRAD: u32 = 1;
const FIELD_HESSIAN: u32 = 2;
/// The per-value shape block of a dynamic tensor: `2 * rank` `i64`s, the extents then the
/// strides, which `shape` and `strides` point into. Null for a static tensor.
const FIELD_SHAPE_BLOCK: u32 = 3;

/// One of a tensor's derivative slots, each a `ptr` cell holding null or a handle it owns.
#[derive(Clone, Copy)]
pub(crate) enum DerivativeSlot {
    /// What `.grad()` reads.
    Gradient,
    /// What `.hessian()` reads, filled only under `@grad(order: 2)`.
    Hessian,
}

impl DerivativeSlot {
    fn field(self) -> u32 {
        match self {
            DerivativeSlot::Gradient => FIELD_GRAD,
            DerivativeSlot::Hessian => FIELD_HESSIAN,
        }
    }

    /// The name of the slot's address in the IR, `dlpack.grad.slot` or `dlpack.hessian.slot`.
    pub(crate) fn label(self) -> &'static str {
        match self {
            DerivativeSlot::Gradient => "dlpack.grad",
            DerivativeSlot::Hessian => "dlpack.hessian",
        }
    }
}

/// Field indices into the nested `DLTensor`.
const FIELD_DATA: u32 = 0;
const FIELD_DEVICE: u32 = 1;
const FIELD_NDIM: u32 = 2;
const FIELD_DTYPE: u32 = 3;
const FIELD_SHAPE: u32 = 4;
const FIELD_STRIDES: u32 = 5;
const FIELD_BYTE_OFFSET: u32 = 6;

/// The index half of the nested `DLDevice`, after its device type.
const FIELD_DEVICE_ID: u32 = 1;

impl<'ctx> CodegenContext<'ctx> {
    /// Allocate a tensor's DLPack handle and its element buffer, fill every field of the
    /// structure, and return the handle, the pointer that *is* the tensor value.
    ///
    /// `dims` carries one run-time extent per dynamic axis of `tensor_ty`, in axis order, and is
    /// empty for a static tensor. `bytes` is the element run's length from
    /// [`element_run`](CodegenContext::element_run).
    ///
    /// The handle and the control block `manager_ctx` addresses come from one `malloc`,
    /// since neither has an alignment requirement the other does not. The ELEMENT buffer
    /// stays a second allocation: fusing it needs the structure's size rounded up to
    /// [`DLPACK_DATA_ALIGN`] as an IR constant expression, and LLVM has been
    /// withdrawing constant-expression arithmetic. The element buffer's size is computable
    /// in Rust for a static tensor and at run time for a dynamic one; the structure's is not.
    pub(crate) fn alloc_dlpack_tensor(
        &mut self,
        tensor_ty: &Type,
        name: &str,
        dims: &[IntValue<'ctx>],
        bytes: IntValue<'ctx>,
    ) -> CodegenResult<PointerValue<'ctx>> {
        let handle = self.alloc_dlpack_storage(name)?;
        let data = self.alloc_host_buffer(bytes)?;
        self.init_dlpack_handle(handle, data, tensor_ty, TensorHome::Host, dims, bytes)?;
        Ok(handle)
    }

    /// [`alloc_dlpack_tensor`](CodegenContext::alloc_dlpack_tensor) for a tensor whose
    /// elements a GPU writes: the buffer is device memory on the runtime's current device,
    /// which must be GPU `index`, and the handle carries the device deleter.
    pub(crate) fn alloc_device_tensor(
        &mut self,
        tensor_ty: &Type,
        name: &str,
        index: IntValue<'ctx>,
        dims: &[IntValue<'ctx>],
        bytes: IntValue<'ctx>,
    ) -> CodegenResult<PointerValue<'ctx>> {
        let data = self.alloc_device_tensor_buffer(bytes)?;
        self.device_tensor_over(data, tensor_ty, name, index, dims, bytes)
    }

    /// A `tensor_ty` handle over `data`, a buffer on GPU `index` that the handle's device
    /// deleter will release. `dims` and `bytes` are as for
    /// [`alloc_dlpack_tensor`](CodegenContext::alloc_dlpack_tensor).
    pub(crate) fn device_tensor_over(
        &mut self,
        data: PointerValue<'ctx>,
        tensor_ty: &Type,
        name: &str,
        index: IntValue<'ctx>,
        dims: &[IntValue<'ctx>],
        bytes: IntValue<'ctx>,
    ) -> CodegenResult<PointerValue<'ctx>> {
        let handle = self.alloc_dlpack_storage(name)?;
        self.init_dlpack_handle(handle, data, tensor_ty, TensorHome::Gpu(index), dims, bytes)?;
        Ok(handle)
    }

    /// Emit `host` where `handle`'s buffer is host memory and `device` (given the GPU's
    /// index) where it is a GPU's, and join the value each produces, if they produce one.
    ///
    /// Nothing in a tensor's type says where it lives, so an operation with a form for
    /// each place asks at run time.
    pub(crate) fn split_on_home(
        &mut self,
        handle: PointerValue<'ctx>,
        host: impl FnOnce(&mut Self) -> CodegenResult<Option<BasicValueEnum<'ctx>>>,
        device: impl FnOnce(&mut Self, IntValue<'ctx>) -> CodegenResult<Option<BasicValueEnum<'ctx>>>,
    ) -> CodegenResult<Option<BasicValueEnum<'ctx>>> {
        // No tensor reaches a GPU on Windows, whose transfers are refused, and no GPU runtime
        // is linked there for a device form to call.
        if cfg!(target_os = "windows") {
            return host(self);
        }
        let function = self.current_function.ok_or_else(|| {
            CodegenError::InternalError("a tensor operation outside a function".to_string())
        })?;
        let on_host = self.dlpack_on_host(handle)?;
        let host_block = self.context.append_basic_block(function, "tensor.on_host");
        let device_block = self
            .context
            .append_basic_block(function, "tensor.on_device");
        let join = self.context.append_basic_block(function, "tensor.homed");
        self.builder
            .build_conditional_branch(on_host, host_block, device_block)?;

        self.builder.position_at_end(host_block);
        let host_value = host(self)?;
        let host_end = self.insertion_block()?;
        self.builder.build_unconditional_branch(join)?;

        self.builder.position_at_end(device_block);
        let index = self.dlpack_device_index(handle)?;
        let device_value = device(self, index)?;
        let device_end = self.insertion_block()?;
        self.builder.build_unconditional_branch(join)?;

        self.builder.position_at_end(join);
        let (Some(host_value), Some(device_value)) = (host_value, device_value) else {
            return Ok(None);
        };
        let phi = self
            .builder
            .build_phi(host_value.get_type(), "tensor.homed")?;
        phi.add_incoming(&[(&host_value, host_end), (&device_value, device_end)]);
        Ok(Some(phi.as_basic_value()))
    }

    fn insertion_block(&self) -> CodegenResult<inkwell::basic_block::BasicBlock<'ctx>> {
        self.builder
            .get_insert_block()
            .ok_or_else(|| CodegenError::InternalError("the builder is not positioned".into()))
    }

    /// The handle and its control block, uninitialized.
    fn alloc_dlpack_storage(&self, name: &str) -> CodegenResult<PointerValue<'ctx>> {
        let storage_size = self
            .type_mapper
            .dlpack_tensor_storage_type()
            .size_of()
            .ok_or_else(|| {
                CodegenError::InternalError("the DLPack storage block has no size".to_string())
            })?;
        // Field 0 of the storage block is the exchange structure, and a struct's first
        // field sits at offset 0, so this pointer is already the `DLManagedTensorVersioned*`
        // a foreign consumer takes: the control block trailing it is invisible to them.
        self.build_malloc(storage_size, name)
    }

    /// A host element buffer of `bytes` bytes, from the allocator the deleter's release
    /// pairs with.
    pub(crate) fn alloc_host_buffer(
        &mut self,
        bytes: IntValue<'ctx>,
    ) -> CodegenResult<PointerValue<'ctx>> {
        // `aligned_alloc` wants a size that is a multiple of the alignment; a tensor
        // buffer is rounded up rather than passed through, since a small tensor's
        // element run is routinely shorter than one alignment unit. `_aligned_malloc`
        // has no such requirement, and the rounding is harmless there. A constant run
        // folds to its padded constant, so a static tensor's call is unchanged.
        let i64_type = self.context.i64_type();
        let aligned_alloc = self.aligned_alloc_fn()?;
        let alignment = i64_type.const_int(DLPACK_DATA_ALIGN, false);
        let padding = i64_type.const_int(DLPACK_DATA_ALIGN - 1, false);
        let rounded = self.builder.build_int_add(bytes, padding, "tensor.pad")?;
        let size = self.builder.build_and(
            rounded,
            i64_type.const_int(!(DLPACK_DATA_ALIGN - 1), false),
            "tensor.padded",
        )?;
        // `aligned_alloc(alignment, size)` against `_aligned_malloc(size, alignment)`:
        // the two spellings take the same pair the other way round.
        let args = if cfg!(target_os = "windows") {
            [size.into(), alignment.into()]
        } else {
            [alignment.into(), size.into()]
        };
        Ok(self
            .builder
            .build_call(aligned_alloc, &args, "tensor.data")?
            .try_as_basic_value()
            .basic()
            .ok_or_else(|| {
                CodegenError::InternalError(format!("{ALIGNED_ALLOC_FN} returned void"))
            })?
            .into_pointer_value())
    }

    /// Write every field of a freshly allocated handle.
    fn init_dlpack_handle(
        &mut self,
        handle: PointerValue<'ctx>,
        data: PointerValue<'ctx>,
        tensor_ty: &Type,
        home: TensorHome<'ctx>,
        dims: &[IntValue<'ctx>],
        bytes: IntValue<'ctx>,
    ) -> CodegenResult<()> {
        let Type::Tensor { element, shape } = tensor_ty else {
            return Err(CodegenError::InternalError(
                "a DLPack handle is only built for a tensor type".to_string(),
            ));
        };
        let handle_ty = self.type_mapper.dlpack_managed_tensor_type();
        let i8_type = self.context.i8_type();
        let i16_type = self.context.i16_type();
        let i32_type = self.context.i32_type();
        let i64_type = self.context.i64_type();

        let version = self
            .context
            .struct_type(&[i32_type.into(), i32_type.into()], false)
            .const_named_struct(&[
                i32_type.const_int(DLPACK_VERSION_MAJOR, false).into(),
                i32_type.const_int(DLPACK_VERSION_MINOR, false).into(),
            ]);
        self.store_handle_field(handle_ty, handle, &[FIELD_VERSION], version.into())?;
        let control = self.init_dlpack_control_block(handle, bytes)?;
        self.store_handle_field(handle_ty, handle, &[FIELD_MANAGER_CTX], control.into())?;
        // The buffer is writable, so DLPACK_FLAG_BITMASK_READ_ONLY stays clear.
        self.store_handle_field(
            handle_ty,
            handle,
            &[FIELD_FLAGS],
            i64_type.const_zero().into(),
        )?;
        self.set_dlpack_home(handle, data, home)?;
        self.store_handle_field(
            handle_ty,
            handle,
            &[FIELD_DL_TENSOR, FIELD_NDIM],
            i32_type.const_int(shape.len() as u64, false).into(),
        )?;
        let dtype_value = self.type_mapper.dlpack_dtype(element)?;
        let dtype = self
            .context
            .struct_type(&[i8_type.into(), i8_type.into(), i16_type.into()], false)
            .const_named_struct(&[
                i8_type.const_int(u64::from(dtype_value.code), false).into(),
                i8_type.const_int(u64::from(dtype_value.bits), false).into(),
                i16_type.const_int(DLPACK_LANES, false).into(),
            ]);
        self.store_handle_field(
            handle_ty,
            handle,
            &[FIELD_DL_TENSOR, FIELD_DTYPE],
            dtype.into(),
        )?;

        if is_dynamic(shape) {
            self.init_dynamic_shape(handle, shape, dims)?;
        } else {
            let static_shape = static_extents(shape)?;
            let (shape_global, strides_global) =
                self.dlpack_shape_globals(element, &static_shape)?;
            self.store_handle_field(
                handle_ty,
                handle,
                &[FIELD_DL_TENSOR, FIELD_SHAPE],
                shape_global.into(),
            )?;
            self.store_handle_field(
                handle_ty,
                handle,
                &[FIELD_DL_TENSOR, FIELD_STRIDES],
                strides_global.into(),
            )?;
        }
        self.store_handle_field(
            handle_ty,
            handle,
            &[FIELD_DL_TENSOR, FIELD_BYTE_OFFSET],
            i64_type.const_zero().into(),
        )?;
        Ok(())
    }

    /// Give a dynamic tensor's handle its own shape block, filled with its run-time extents
    /// and row-major strides, and point `shape` and `strides` into it. The control block owns
    /// the block, so the deleter frees it.
    fn init_dynamic_shape(
        &mut self,
        handle: PointerValue<'ctx>,
        shape: &[Option<usize>],
        dims: &[IntValue<'ctx>],
    ) -> CodegenResult<()> {
        let extents = self.axis_extents(shape, dims)?;
        let block = self.alloc_shape_block(shape.len())?;
        self.write_shape_block(block, &extents)?;
        self.store_control_shape_block(handle, block)?;
        self.point_at_shape_block(handle, block, shape.len())
    }

    /// Point the handle's `shape` and `strides` at `block`, which holds the extents and then
    /// the strides of a `rank`-axis tensor.
    fn point_at_shape_block(
        &self,
        handle: PointerValue<'ctx>,
        block: PointerValue<'ctx>,
        rank: usize,
    ) -> CodegenResult<()> {
        let handle_ty = self.type_mapper.dlpack_managed_tensor_type();
        let strides = self.shape_block_slot(block, rank)?;
        self.store_handle_field(
            handle_ty,
            handle,
            &[FIELD_DL_TENSOR, FIELD_SHAPE],
            block.into(),
        )?;
        self.store_handle_field(
            handle_ty,
            handle,
            &[FIELD_DL_TENSOR, FIELD_STRIDES],
            strides.into(),
        )
    }

    /// The address of slot `index` of a shape block, whose slots are `i64`s.
    fn shape_block_slot(
        &self,
        block: PointerValue<'ctx>,
        index: usize,
    ) -> CodegenResult<PointerValue<'ctx>> {
        // SAFETY: every caller indexes below `2 * rank`, the length `alloc_shape_block` gives
        // the block.
        unsafe {
            self.builder.build_in_bounds_gep(
                self.context.i64_type(),
                block,
                &[self.context.i64_type().const_int(index as u64, false)],
                "dlpack.shape.slot",
            )
        }
        .map_err(CodegenError::from)
    }

    /// A shape block for a `rank`-axis tensor: `2 * rank` `i64`s, from the allocator the
    /// deleter's release pairs with, so an arena pool takes it like any other buffer.
    fn alloc_shape_block(&self, rank: usize) -> CodegenResult<PointerValue<'ctx>> {
        let size = self
            .context
            .i64_type()
            .const_int((2 * rank * std::mem::size_of::<i64>()) as u64, false);
        self.build_malloc(size, "dlpack.shape")
    }

    /// Fill a shape block with the extents of every axis, then the row-major strides, which
    /// count elements: each is the product of the extents below it.
    fn write_shape_block(
        &self,
        block: PointerValue<'ctx>,
        extents: &[IntValue<'ctx>],
    ) -> CodegenResult<()> {
        let strides = self.row_major_values(extents)?;
        for (index, value) in extents.iter().chain(strides.iter()).enumerate() {
            let slot = self.shape_block_slot(block, index)?;
            self.builder.build_store(slot, *value)?;
        }
        Ok(())
    }

    /// The control block's address in `handle`'s storage block.
    fn control_block(&self, handle: PointerValue<'ctx>) -> CodegenResult<PointerValue<'ctx>> {
        self.builder
            .build_struct_gep(
                self.type_mapper.dlpack_tensor_storage_type(),
                handle,
                FIELD_CONTROL,
                "dlpack.control",
            )
            .map_err(|_| {
                CodegenError::InternalError("the DLPack storage block has no control field".into())
            })
    }

    /// The shape block `handle`'s control block owns, null for a static tensor.
    fn control_shape_block(&self, handle: PointerValue<'ctx>) -> CodegenResult<PointerValue<'ctx>> {
        let control = self.control_block(handle)?;
        let field = self.builder.build_struct_gep(
            self.type_mapper.dlpack_control_block_type(),
            control,
            FIELD_SHAPE_BLOCK,
            "dlpack.shape.owned",
        )?;
        Ok(self
            .builder
            .build_load(
                self.context.ptr_type(AddressSpace::default()),
                field,
                "dlpack.shape.block",
            )?
            .into_pointer_value())
    }

    /// Record `block` as the shape block `handle`'s control block owns, or null to record none.
    fn store_control_shape_block(
        &self,
        handle: PointerValue<'ctx>,
        block: PointerValue<'ctx>,
    ) -> CodegenResult<()> {
        let control = self.control_block(handle)?;
        self.store_handle_field(
            self.type_mapper.dlpack_control_block_type(),
            control,
            &[FIELD_SHAPE_BLOCK],
            block.into(),
        )
    }

    /// Free a shape block through the release paired with the structure's allocation. A null
    /// block is a no-op there.
    fn release_shape_block(&self, block: PointerValue<'ctx>) -> CodegenResult<()> {
        let release = self.release_fn()?;
        self.builder.build_call(release, &[block.into()], "")?;
        Ok(())
    }

    /// Point `handle` at `data`, a buffer living at `home`: its `data` and `device` fields,
    /// and the deleter that releases a buffer there. A transfer calls this on a live
    /// handle, which is what keeps the tensor's address across `.to(...)`.
    pub(crate) fn set_dlpack_home(
        &mut self,
        handle: PointerValue<'ctx>,
        data: PointerValue<'ctx>,
        home: TensorHome<'ctx>,
    ) -> CodegenResult<()> {
        let handle_ty = self.type_mapper.dlpack_managed_tensor_type();
        let i32_type = self.context.i32_type();
        let (device_type, index, deleter) = match home {
            TensorHome::Host => (
                DLPACK_DEVICE_CPU,
                i32_type.const_zero(),
                self.get_or_define_dlpack_deleter()?,
            ),
            TensorHome::Gpu(index) => (
                match self.gpu_vendor {
                    crate::GpuVendor::Nvidia => DLPACK_DEVICE_CUDA,
                    crate::GpuVendor::Amd => DLPACK_DEVICE_ROCM,
                },
                index,
                self.get_or_define_dlpack_device_deleter()?,
            ),
        };
        let device_ty = self
            .context
            .struct_type(&[i32_type.into(), i32_type.into()], false);
        let device = self.builder.build_insert_value(
            device_ty.const_named_struct(&[
                i32_type.const_int(device_type, false).into(),
                i32_type.const_zero().into(),
            ]),
            index,
            1,
            "dlpack.device",
        )?;
        self.store_handle_field(
            handle_ty,
            handle,
            &[FIELD_DELETER],
            deleter.as_global_value().as_pointer_value().into(),
        )?;
        self.store_handle_field(
            handle_ty,
            handle,
            &[FIELD_DL_TENSOR, FIELD_DATA],
            data.into(),
        )?;
        self.store_handle_field(
            handle_ty,
            handle,
            &[FIELD_DL_TENSOR, FIELD_DEVICE],
            device.into_struct_value().into(),
        )
    }

    /// The `i32` index of the device `handle`'s buffer is on, 0 for host memory.
    pub(crate) fn dlpack_device_index(
        &self,
        handle: PointerValue<'ctx>,
    ) -> CodegenResult<IntValue<'ctx>> {
        let handle_ty = self.type_mapper.dlpack_managed_tensor_type();
        let index = self.handle_field_ptr(
            handle_ty,
            handle,
            &[FIELD_DL_TENSOR, FIELD_DEVICE, FIELD_DEVICE_ID],
        )?;
        let index =
            self.builder
                .build_load(self.context.i32_type(), index, "dlpack.device.index")?;
        Ok(self
            .tag_load(index, MemoryClass::TensorHeader)?
            .into_int_value())
    }

    /// An `i1` that is true when `handle`'s buffer is host memory.
    pub(crate) fn dlpack_on_host(
        &self,
        handle: PointerValue<'ctx>,
    ) -> CodegenResult<IntValue<'ctx>> {
        let handle_ty = self.type_mapper.dlpack_managed_tensor_type();
        let i32_type = self.context.i32_type();
        // The device type is the first `i32` of the `device` pair.
        let device_type =
            self.handle_field_ptr(handle_ty, handle, &[FIELD_DL_TENSOR, FIELD_DEVICE])?;
        let device_type = self
            .builder
            .build_load(i32_type, device_type, "dlpack.device.type")?;
        let device_type = self
            .tag_load(device_type, MemoryClass::TensorHeader)?
            .into_int_value();
        Ok(self.builder.build_int_compare(
            inkwell::IntPredicate::EQ,
            device_type,
            i32_type.const_int(DLPACK_DEVICE_CPU, false),
            "dlpack.on_host",
        )?)
    }

    /// [`load_dlpack_data`](CodegenContext::load_dlpack_data) for host code about to read
    /// or write the elements: a tensor living on a GPU aborts with a diagnostic located at
    /// `offset` instead of handing the host an address it cannot dereference.
    pub(crate) fn load_host_data(
        &mut self,
        handle: PointerValue<'ctx>,
        offset: usize,
    ) -> CodegenResult<PointerValue<'ctx>> {
        let on_host = self.dlpack_on_host(handle)?;
        self.codegen_guard_or_panic(on_host, DEVICE_TENSOR_ON_HOST, offset)?;
        self.load_dlpack_data(handle)
    }

    /// Fill the control block trailing `handle` and return its address, the value
    /// `manager_ctx` carries.
    ///
    /// The block is the compiler's own per-tensor state, reserved here so that the arena
    /// registration a `pool` block needs and the gradient slot `@grad` needs are added as
    /// fields rather than as a second layout. DLPack itself says nothing about the target:
    /// a consumer passes the pointer back to the deleter and never reads through it.
    fn init_dlpack_control_block(
        &self,
        handle: PointerValue<'ctx>,
        data_bytes: IntValue<'ctx>,
    ) -> CodegenResult<PointerValue<'ctx>> {
        let storage_ty = self.type_mapper.dlpack_tensor_storage_type();
        let control = self
            .builder
            .build_struct_gep(storage_ty, handle, FIELD_CONTROL, "dlpack.control")
            .map_err(|_| {
                CodegenError::InternalError(
                    "the DLPack storage block has no control field".to_string(),
                )
            })?;
        let control_ty = storage_ty
            .get_field_type_at_index(FIELD_CONTROL)
            .and_then(|field| field.try_into().ok())
            .ok_or_else(|| {
                CodegenError::InternalError("the DLPack control field is not a struct".to_string())
            })?;
        self.store_handle_field(control_ty, control, &[FIELD_DATA_BYTES], data_bytes.into())?;
        let null = self
            .context
            .ptr_type(inkwell::AddressSpace::default())
            .const_null();
        for field in [FIELD_GRAD, FIELD_HESSIAN, FIELD_SHAPE_BLOCK] {
            self.store_handle_field(control_ty, control, &[field], null.into())?;
        }
        Ok(control)
    }

    /// The address of `handle`'s derivative slot `slot`: a `ptr` cell holding null or the
    /// derivative handle the slot owns.
    ///
    /// Reached by the slot's fixed offset in the storage block rather than by loading
    /// `manager_ctx`, which is only this compiler's context on a handle it built. Every
    /// handle a program can hold today is one: nothing imports a foreign tensor yet.
    pub(crate) fn dlpack_derivative_slot(
        &self,
        handle: PointerValue<'ctx>,
        slot: DerivativeSlot,
    ) -> CodegenResult<PointerValue<'ctx>> {
        let storage_ty = self.type_mapper.dlpack_tensor_storage_type();
        let control_ty = self.type_mapper.dlpack_control_block_type();
        let control = self
            .builder
            .build_struct_gep(storage_ty, handle, FIELD_CONTROL, "dlpack.control")
            .map_err(|_| {
                CodegenError::InternalError(
                    "the DLPack storage block has no control field".to_string(),
                )
            })?;
        self.builder
            .build_struct_gep(
                control_ty,
                control,
                slot.field(),
                &format!("{}.slot", slot.label()),
            )
            .map_err(|_| {
                CodegenError::InternalError(format!(
                    "the DLPack control block has no {} slot",
                    slot.label()
                ))
            })
    }

    /// Release every derivative `handle`'s slots own and leave them null: the gradient and
    /// the Hessian belong to the value together, so whatever ends one ends both.
    pub(crate) fn release_derivatives(&self, handle: PointerValue<'ctx>) -> CodegenResult<()> {
        self.release_derivative_slot(handle, DerivativeSlot::Gradient)?;
        self.release_derivative_slot(handle, DerivativeSlot::Hessian)
    }

    /// Release whatever derivative `handle`'s slot `slot` owns, through the derivative's own
    /// deleter, and leave the slot null. A null slot is left alone, so this is safe on
    /// every handle this compiler built, filled or not.
    pub(crate) fn release_derivative_slot(
        &self,
        handle: PointerValue<'ctx>,
        slot: DerivativeSlot,
    ) -> CodegenResult<()> {
        // The builder's own function, not `current_function`: the deleter emits this into
        // its body while a user function is the one being generated.
        let function = self
            .builder
            .get_insert_block()
            .and_then(|block| block.get_parent())
            .ok_or_else(|| {
                CodegenError::InternalError("a derivative release outside a function".to_string())
            })?;
        let ptr_type = self.context.ptr_type(inkwell::AddressSpace::default());
        let label = slot.label();
        let cell = self.dlpack_derivative_slot(handle, slot)?;
        let held = self
            .builder
            .build_load(ptr_type, cell, label)?
            .into_pointer_value();
        let filled = self
            .builder
            .build_is_not_null(held, &format!("{label}.filled"))?;
        let release_bb = self
            .context
            .append_basic_block(function, &format!("{label}.release"));
        let done_bb = self
            .context
            .append_basic_block(function, &format!("{label}.released"));
        self.builder
            .build_conditional_branch(filled, release_bb, done_bb)?;
        self.builder.position_at_end(release_bb);
        self.build_dlpack_release(held)?;
        self.builder.build_store(cell, ptr_type.const_null())?;
        self.builder.build_unconditional_branch(done_bb)?;
        self.builder.position_at_end(done_bb);
        Ok(())
    }

    /// Re-describe an existing handle as a tensor of `tensor_ty`, leaving its `data`
    /// pointer and its deleter alone.
    ///
    /// This is the whole of an order-preserving reshape: the buffer already holds the
    /// result's elements in the result's order, so only the rank, extents, and strides a
    /// DLPack consumer reads have to change. Nothing is copied, which is why `.reshape` on a
    /// large tensor costs a few stores. A dynamic result gets a fresh shape block holding
    /// `dims`, the run-time extents its own dynamic axes take, and a dynamic receiver's old
    /// block is freed once nothing reads it. `dims` must already be evaluated against the
    /// receiver, since that read is what the free ends.
    pub(crate) fn build_dlpack_redescribe(
        &mut self,
        handle: PointerValue<'ctx>,
        receiver_ty: &Type,
        tensor_ty: &Type,
        dims: &[IntValue<'ctx>],
    ) -> CodegenResult<()> {
        let (
            Type::Tensor { element, shape },
            Type::Tensor {
                shape: receiver_shape,
                ..
            },
        ) = (tensor_ty, receiver_ty.referent())
        else {
            return Err(CodegenError::InternalError(
                "a DLPack handle is only re-described as a tensor type".to_string(),
            ));
        };
        let handle_ty = self.type_mapper.dlpack_managed_tensor_type();
        let i32_type = self.context.i32_type();
        let old_block = if is_dynamic(receiver_shape) {
            Some(self.control_shape_block(handle)?)
        } else {
            None
        };
        self.store_handle_field(
            handle_ty,
            handle,
            &[FIELD_DL_TENSOR, FIELD_NDIM],
            i32_type.const_int(shape.len() as u64, false).into(),
        )?;
        if is_dynamic(shape) {
            let extents = self.axis_extents(shape, dims)?;
            let block = self.alloc_shape_block(shape.len())?;
            self.write_shape_block(block, &extents)?;
            self.store_control_shape_block(handle, block)?;
            self.point_at_shape_block(handle, block, shape.len())?;
        } else {
            let (shape_global, strides_global) =
                self.dlpack_shape_globals(element, &static_extents(shape)?)?;
            if old_block.is_some() {
                let null = self.context.ptr_type(AddressSpace::default()).const_null();
                self.store_control_shape_block(handle, null)?;
            }
            self.store_handle_field(
                handle_ty,
                handle,
                &[FIELD_DL_TENSOR, FIELD_SHAPE],
                shape_global.into(),
            )?;
            self.store_handle_field(
                handle_ty,
                handle,
                &[FIELD_DL_TENSOR, FIELD_STRIDES],
                strides_global.into(),
            )?;
        }
        if let Some(old) = old_block {
            self.release_shape_block(old)?;
        }
        Ok(())
    }

    /// Store `value` into the handle field reached by walking `path` from the structure
    /// root: one index for a top-level field, two to reach into the nested `DLTensor`.
    fn store_handle_field(
        &self,
        handle_ty: inkwell::types::StructType<'ctx>,
        handle: PointerValue<'ctx>,
        path: &[u32],
        value: inkwell::values::BasicValueEnum<'ctx>,
    ) -> CodegenResult<()> {
        let ptr = self.handle_field_ptr(handle_ty, handle, path)?;
        self.builder.build_store(ptr, value)?;
        Ok(())
    }

    /// The address of the handle field `path` reaches, walked as
    /// [`store_handle_field`](CodegenContext::store_handle_field) walks it.
    pub(crate) fn handle_field_ptr(
        &self,
        handle_ty: inkwell::types::StructType<'ctx>,
        handle: PointerValue<'ctx>,
        path: &[u32],
    ) -> CodegenResult<PointerValue<'ctx>> {
        let mut current_ty = handle_ty;
        let mut ptr = handle;
        for (depth, index) in path.iter().enumerate() {
            ptr = self
                .builder
                .build_struct_gep(current_ty, ptr, *index, "dlpack.field")
                .map_err(|_| {
                    CodegenError::InternalError(format!(
                        "DLPack field {} is out of range for the structure",
                        index
                    ))
                })?;
            if depth + 1 < path.len() {
                current_ty = current_ty
                    .get_field_type_at_index(*index)
                    .and_then(|field| field.try_into().ok())
                    .ok_or_else(|| {
                        CodegenError::InternalError(
                            "a DLPack field path descends into a non-struct field".to_string(),
                        )
                    })?;
            }
        }
        Ok(ptr)
    }

    /// The `shape` and `strides` arrays for a statically shaped tensor, as private
    /// constants shared by every value of that tensor type.
    ///
    /// Strides are counted in elements, not bytes, which is what DLPack specifies. Rank 0
    /// has no axis to describe, so both fields are null, the spelling DLPack gives a
    /// scalar.
    fn dlpack_shape_globals(
        &self,
        element: &Type,
        shape: &[usize],
    ) -> CodegenResult<(PointerValue<'ctx>, PointerValue<'ctx>)> {
        let ptr_type = self.context.ptr_type(inkwell::AddressSpace::default());
        if shape.is_empty() {
            return Ok((ptr_type.const_null(), ptr_type.const_null()));
        }

        let mut strides = vec![1u64; shape.len()];
        for axis in (0..shape.len() - 1).rev() {
            strides[axis] = strides[axis + 1] * shape[axis + 1] as u64;
        }

        let suffix = format!(
            "{}_{}",
            element.mangle(),
            shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("x")
        );
        let shape_ptr = self.dlpack_i64_array_global(
            &format!("__neuro_dlpack_shape_{}", suffix),
            &shape.iter().map(|d| *d as u64).collect::<Vec<_>>(),
        );
        let strides_ptr =
            self.dlpack_i64_array_global(&format!("__neuro_dlpack_strides_{}", suffix), &strides);
        Ok((shape_ptr, strides_ptr))
    }

    /// A private constant `[N x i64]`, reused when one of that name already exists.
    fn dlpack_i64_array_global(&self, name: &str, values: &[u64]) -> PointerValue<'ctx> {
        if let Some(existing) = self.module.get_global(name) {
            return existing.as_pointer_value();
        }
        let i64_type = self.context.i64_type();
        let elements: Vec<_> = values
            .iter()
            .map(|value| i64_type.const_int(*value, false))
            .collect();
        let initializer = i64_type.const_array(&elements);
        let global = self.module.add_global(initializer.get_type(), None, name);
        global.set_linkage(Linkage::Private);
        global.set_constant(true);
        global.set_initializer(&initializer);
        global.as_pointer_value()
    }

    /// Define the shared `deleter`, or return the existing definition.
    ///
    /// It releases the gradient the slot owns, then the element buffer, then the shape block
    /// a dynamic tensor owns, then the structure, in that order, because reading a field out
    /// of the block it is about to free would be a use-after-free. The control block needs no
    /// release of its own: it is part of the structure's allocation, so the one `free(self)`
    /// takes both. A static tensor's shape block is null, which the release ignores.
    ///
    /// It reads the gradient slot at its fixed offset and never loads `manager_ctx`. That
    /// is sound because this function only ever runs on a handle whose `deleter` field
    /// names it, and only this compiler writes that name: a foreign handle carries its
    /// producer's deleter and context together.
    pub(crate) fn get_or_define_dlpack_deleter(&mut self) -> CodegenResult<FunctionValue<'ctx>> {
        if let Some(existing) = self.module.get_function(DLPACK_DELETER_FN) {
            return Ok(existing);
        }
        // The buffer goes back to the release paired with the over-aligned allocation and
        // the structure to plain `free`: the two blocks come from different allocators on
        // Windows, where crossing them corrupts the heap.
        let release_data = self.aligned_release_fn()?;
        self.define_dlpack_deleter(DLPACK_DELETER_FN, DataRelease::Host(release_data))
    }

    /// The deleter a device tensor carries: the host deleter, with the buffer returned to
    /// the GPU runtime instead of the host allocator.
    fn get_or_define_dlpack_device_deleter(&mut self) -> CodegenResult<FunctionValue<'ctx>> {
        if let Some(existing) = self.module.get_function(DLPACK_DEVICE_DELETER_FN) {
            return Ok(existing);
        }
        let release_data = self.device_tensor_free_fn()?;
        self.define_dlpack_deleter(DLPACK_DEVICE_DELETER_FN, DataRelease::Device(release_data))
    }

    /// Describe, in `storage` (a [`dlpack_tensor_storage_type`] slot the caller holds),
    /// row `position` of the tensor behind `parent`: `rank` axes starting `stride`
    /// elements per position into the same buffer. The row is row-major and contiguous,
    /// so its shape and strides are the parent's past the leading axis, and nothing is
    /// allocated or copied. The view lives as long as `storage` and `parent` do, and its
    /// deleter releases neither.
    ///
    /// [`dlpack_tensor_storage_type`]: crate::type_mapping::TypeMapper::dlpack_tensor_storage_type
    pub(crate) fn build_tensor_view(
        &mut self,
        storage: PointerValue<'ctx>,
        parent: PointerValue<'ctx>,
        element: inkwell::types::BasicTypeEnum<'ctx>,
        rank: usize,
        stride: IntValue<'ctx>,
        position: IntValue<'ctx>,
    ) -> CodegenResult<()> {
        let handle_ty = self.type_mapper.dlpack_managed_tensor_type();
        // Version, flags, device and dtype are the parent's.
        let described = self
            .builder
            .build_load(handle_ty, parent, "tensor.view.parent")?;
        self.builder.build_store(storage, described)?;

        let element_bytes = element
            .size_of()
            .ok_or_else(|| CodegenError::InternalError("a tensor element has no size".into()))?;
        let bytes = self
            .builder
            .build_int_mul(stride, element_bytes, "tensor.view.bytes")?;
        let control = self.init_dlpack_control_block(storage, bytes)?;
        self.store_handle_field(handle_ty, storage, &[FIELD_MANAGER_CTX], control.into())?;

        let deleter = match self.module.get_function(DLPACK_VIEW_DELETER_FN) {
            Some(existing) => existing,
            None => self.define_dlpack_deleter(DLPACK_VIEW_DELETER_FN, DataRelease::Borrowed)?,
        };
        self.store_handle_field(
            handle_ty,
            storage,
            &[FIELD_DELETER],
            deleter.as_global_value().as_pointer_value().into(),
        )?;

        let start = self
            .builder
            .build_int_mul(position, stride, "tensor.view.start")?;
        let data = self.load_dlpack_data(parent)?;
        // SAFETY: the loop holds `position` below the leading extent, so `start` stays
        // inside the parent's buffer. The address is computed, never dereferenced here,
        // which is what makes it valid for device memory too.
        let row = unsafe {
            self.builder
                .build_in_bounds_gep(element, data, &[start], "tensor.view.data")?
        };
        self.store_handle_field(
            handle_ty,
            storage,
            &[FIELD_DL_TENSOR, FIELD_DATA],
            row.into(),
        )?;
        self.store_handle_field(
            handle_ty,
            storage,
            &[FIELD_DL_TENSOR, FIELD_NDIM],
            self.context.i32_type().const_int(rank as u64, false).into(),
        )?;
        let ptr_type = self.context.ptr_type(AddressSpace::default());
        for field in [FIELD_SHAPE, FIELD_STRIDES] {
            let array_field =
                self.handle_field_ptr(handle_ty, parent, &[FIELD_DL_TENSOR, field])?;
            let array = self
                .builder
                .build_load(ptr_type, array_field, "tensor.view.array")?
                .into_pointer_value();
            // SAFETY: the parent has `rank + 1` axes, so each of its arrays holds one slot
            // past the first for every axis of the view.
            let inner = unsafe {
                self.builder.build_in_bounds_gep(
                    self.context.i64_type(),
                    array,
                    &[self.context.i64_type().const_int(1, false)],
                    "tensor.view.inner",
                )?
            };
            self.store_handle_field(handle_ty, storage, &[FIELD_DL_TENSOR, field], inner.into())?;
        }
        Ok(())
    }

    fn define_dlpack_deleter(
        &mut self,
        name: &str,
        release_data: DataRelease<'ctx>,
    ) -> CodegenResult<FunctionValue<'ctx>> {
        let ptr_type = self.context.ptr_type(inkwell::AddressSpace::default());
        let fn_type = self.context.void_type().fn_type(&[ptr_type.into()], false);
        let function = self
            .module
            .add_function(name, fn_type, Some(Linkage::Internal));
        let entry = self.context.append_basic_block(function, "entry");

        let saved_block = self.builder.get_insert_block();
        self.builder.position_at_end(entry);
        let handle = function
            .get_first_param()
            .ok_or_else(|| {
                CodegenError::InternalError("the DLPack deleter takes its handle".to_string())
            })?
            .into_pointer_value();
        // A derivative cannot outlive the parameter it belongs to: the slot owns it.
        self.release_derivatives(handle)?;
        if matches!(release_data, DataRelease::Borrowed) {
            self.builder.build_return(None)?;
            if let Some(block) = saved_block {
                self.builder.position_at_end(block);
            }
            return Ok(function);
        }
        let data = self.load_dlpack_data(handle)?;
        let free_fn = self.release_fn()?;
        match release_data {
            DataRelease::Host(release) => {
                self.builder.build_call(release, &[data.into()], "")?;
            }
            DataRelease::Device(release) => {
                let index = self.dlpack_device_index(handle)?;
                self.builder
                    .build_call(release, &[data.into(), index.into()], "")?;
            }
            DataRelease::Borrowed => {}
        }
        let shape_block = self.control_shape_block(handle)?;
        self.builder
            .build_call(free_fn, &[shape_block.into()], "")?;
        self.builder.build_call(free_fn, &[handle.into()], "")?;
        self.builder.build_return(None)?;
        if let Some(block) = saved_block {
            self.builder.position_at_end(block);
        }
        Ok(function)
    }

    /// Load a handle's `data` pointer, the address of the element buffer.
    pub(crate) fn load_dlpack_data(
        &self,
        handle: PointerValue<'ctx>,
    ) -> CodegenResult<PointerValue<'ctx>> {
        let handle_ty = self.type_mapper.dlpack_managed_tensor_type();
        let dl_tensor = self
            .builder
            .build_struct_gep(handle_ty, handle, FIELD_DL_TENSOR, "dlpack.tensor")
            .map_err(|_| {
                CodegenError::InternalError("the DLPack structure has no tensor field".to_string())
            })?;
        let dl_tensor_ty: inkwell::types::StructType<'ctx> = handle_ty
            .get_field_type_at_index(FIELD_DL_TENSOR)
            .and_then(|field| field.try_into().ok())
            .ok_or_else(|| {
                CodegenError::InternalError("the DLPack tensor field is not a struct".to_string())
            })?;
        let data_ptr = self
            .builder
            .build_struct_gep(dl_tensor_ty, dl_tensor, FIELD_DATA, "dlpack.data.addr")
            .map_err(|_| {
                CodegenError::InternalError("the DLPack tensor has no data field".to_string())
            })?;
        let ptr_type = self.context.ptr_type(inkwell::AddressSpace::default());
        let data = self.builder.build_load(ptr_type, data_ptr, "dlpack.data")?;
        Ok(self
            .tag_load(data, MemoryClass::TensorHeader)?
            .into_pointer_value())
    }

    /// Call a handle's own `deleter`, releasing its buffer and the structure.
    ///
    /// Dispatched through the field rather than called by name so that the release a
    /// tensor performs at scope exit is provably the release a foreign owner performs.
    pub(crate) fn build_dlpack_release(&self, handle: PointerValue<'ctx>) -> CodegenResult<()> {
        let handle_ty = self.type_mapper.dlpack_managed_tensor_type();
        let ptr_type = self.context.ptr_type(inkwell::AddressSpace::default());
        let deleter_addr = self
            .builder
            .build_struct_gep(handle_ty, handle, FIELD_DELETER, "dlpack.deleter.addr")
            .map_err(|_| {
                CodegenError::InternalError("the DLPack structure has no deleter".to_string())
            })?;
        let deleter = self
            .builder
            .build_load(ptr_type, deleter_addr, "dlpack.deleter")?
            .into_pointer_value();
        let fn_type = self.context.void_type().fn_type(&[ptr_type.into()], false);
        self.builder
            .build_indirect_call(fn_type, deleter, &[handle.into()], "")?;
        Ok(())
    }

    /// The byte length of `handle`'s element buffer, as an `i64` for `memcpy`: the constant
    /// for a static tensor, and for a dynamic one the length its control block recorded when
    /// the buffer was allocated.
    ///
    /// This is the unpadded run of elements: the padding `aligned_alloc` receives exists
    /// to satisfy the allocator, not to be copied.
    pub(crate) fn dlpack_copy_length(
        &self,
        handle: PointerValue<'ctx>,
        tensor_ty: &Type,
    ) -> CodegenResult<IntValue<'ctx>> {
        match tensor_ty {
            Type::Tensor { shape, .. } if is_dynamic(shape) => self.handle_data_bytes(handle),
            _ => Ok(self
                .context
                .i64_type()
                .const_int(self.type_mapper.tensor_buffer_bytes(tensor_ty)?, false)),
        }
    }

    /// The unpadded byte length a dynamic handle's control block recorded at allocation.
    fn handle_data_bytes(&self, handle: PointerValue<'ctx>) -> CodegenResult<IntValue<'ctx>> {
        let control = self.control_block(handle)?;
        let field = self.builder.build_struct_gep(
            self.type_mapper.dlpack_control_block_type(),
            control,
            FIELD_DATA_BYTES,
            "dlpack.data_bytes.addr",
        )?;
        Ok(self
            .builder
            .build_load(self.context.i64_type(), field, "dlpack.data_bytes")?
            .into_int_value())
    }

    /// The extent of axis `axis` of a tensor whose type is `shape`, read from `handle`'s
    /// `shape` array when the axis is dynamic and a constant otherwise.
    pub(crate) fn handle_extent(
        &self,
        handle: PointerValue<'ctx>,
        shape: &[Option<usize>],
        axis: usize,
    ) -> CodegenResult<IntValue<'ctx>> {
        match shape.get(axis) {
            Some(Some(extent)) => Ok(self.context.i64_type().const_int(*extent as u64, false)),
            Some(None) => self.handle_array_element(handle, FIELD_SHAPE, axis),
            None => Err(CodegenError::InternalError(format!(
                "axis {axis} is outside a rank-{} tensor",
                shape.len()
            ))),
        }
    }

    /// The extent of every axis of a tensor whose type is `shape` and the row-major stride of
    /// each, both as `i64`s. A static shape has no run-time part, so its values are constants
    /// and the handle is not read. Otherwise each extent and each stride is read from the
    /// handle's own `shape` and `strides` arrays, which describe a dynamic and a static
    /// handle alike.
    pub(crate) fn handle_axes(
        &self,
        handle: PointerValue<'ctx>,
        shape: &[Option<usize>],
    ) -> CodegenResult<(Vec<IntValue<'ctx>>, Vec<IntValue<'ctx>>)> {
        let i64_type = self.context.i64_type();
        if !is_dynamic(shape) {
            let extents = static_extents(shape)?;
            let strides = crate::codegen::expressions::row_major_strides(&extents);
            return Ok((
                extents
                    .iter()
                    .map(|d| i64_type.const_int(*d as u64, false))
                    .collect(),
                strides
                    .iter()
                    .map(|s| i64_type.const_int(*s as u64, false))
                    .collect(),
            ));
        }
        let extents = (0..shape.len())
            .map(|axis| self.handle_extent(handle, shape, axis))
            .collect::<CodegenResult<Vec<_>>>()?;
        let strides = (0..shape.len())
            .map(|axis| self.handle_array_element(handle, FIELD_STRIDES, axis))
            .collect::<CodegenResult<Vec<_>>>()?;
        Ok((extents, strides))
    }

    /// The run-time extents of a dynamic tensor's dynamic axes, read from `handle`, in axis
    /// order: what a copy of the tensor takes for its own dynamic axes.
    pub(crate) fn handle_dynamic_extents(
        &self,
        handle: PointerValue<'ctx>,
        shape: &[Option<usize>],
    ) -> CodegenResult<Vec<IntValue<'ctx>>> {
        shape
            .iter()
            .enumerate()
            .filter(|(_, extent)| extent.is_none())
            .map(|(axis, _)| self.handle_extent(handle, shape, axis))
            .collect()
    }

    /// Element `index` of the `i64` array `handle`'s `dl_tensor` field `field` points at: the
    /// `shape` or the `strides` array.
    fn handle_array_element(
        &self,
        handle: PointerValue<'ctx>,
        field: u32,
        index: usize,
    ) -> CodegenResult<IntValue<'ctx>> {
        let handle_ty = self.type_mapper.dlpack_managed_tensor_type();
        let i64_type = self.context.i64_type();
        let array_field = self.handle_field_ptr(handle_ty, handle, &[FIELD_DL_TENSOR, field])?;
        let array = self.builder.build_load(
            self.context.ptr_type(AddressSpace::default()),
            array_field,
            "dlpack.array",
        )?;
        let array = self
            .tag_load(array, MemoryClass::TensorHeader)?
            .into_pointer_value();
        // SAFETY: a caller indexes an array of a tensor of this rank, which the handle
        // describes with one slot per axis.
        let slot = unsafe {
            self.builder.build_in_bounds_gep(
                i64_type,
                array,
                &[i64_type.const_int(index as u64, false)],
                "dlpack.axis.slot",
            )
        }?;
        Ok(self
            .builder
            .build_load(i64_type, slot, "dlpack.axis")?
            .into_int_value())
    }
}
