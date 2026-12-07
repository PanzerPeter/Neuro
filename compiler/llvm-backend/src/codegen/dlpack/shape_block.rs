// The shape block a dynamically shaped tensor's handle points at: allocating, writing and
// releasing it, and its copy in the control block.

use super::{FIELD_CONTROL, FIELD_DL_TENSOR, FIELD_SHAPE, FIELD_SHAPE_BLOCK, FIELD_STRIDES};
use crate::codegen::context::CodegenContext;
use crate::errors::{CodegenError, CodegenResult};
use inkwell::AddressSpace;
use inkwell::values::{IntValue, PointerValue};

impl<'ctx> CodegenContext<'ctx> {
    /// Give a dynamic tensor's handle its own shape block, filled with its run-time extents
    /// and row-major strides, and point `shape` and `strides` into it. The control block owns
    /// the block, so the deleter frees it.
    pub(super) fn init_dynamic_shape(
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
    pub(super) fn point_at_shape_block(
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
    pub(super) fn shape_block_slot(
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
    pub(super) fn alloc_shape_block(&self, rank: usize) -> CodegenResult<PointerValue<'ctx>> {
        let size = self
            .context
            .i64_type()
            .const_int((2 * rank * std::mem::size_of::<i64>()) as u64, false);
        self.build_malloc(size, "dlpack.shape")
    }

    /// Fill a shape block with the extents of every axis, then the row-major strides, which
    /// count elements: each is the product of the extents below it.
    pub(super) fn write_shape_block(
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
    pub(super) fn control_block(
        &self,
        handle: PointerValue<'ctx>,
    ) -> CodegenResult<PointerValue<'ctx>> {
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
    pub(super) fn control_shape_block(
        &self,
        handle: PointerValue<'ctx>,
    ) -> CodegenResult<PointerValue<'ctx>> {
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
    pub(super) fn store_control_shape_block(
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
    pub(super) fn release_shape_block(&self, block: PointerValue<'ctx>) -> CodegenResult<()> {
        let release = self.release_fn()?;
        self.builder.build_call(release, &[block.into()], "")?;
        Ok(())
    }
}
