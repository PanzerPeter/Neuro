// Reading and writing a DLPack handle's fields: the field pointers, the data length, and
// the extents and axes a handle describes.

use super::{FIELD_DATA_BYTES, FIELD_DL_TENSOR, FIELD_SHAPE, FIELD_STRIDES};
use crate::codegen::alias::MemoryClass;
use crate::codegen::context::CodegenContext;
use crate::errors::{CodegenError, CodegenResult};
use crate::types::{Type, is_dynamic, static_extents};
use inkwell::AddressSpace;
use inkwell::values::{IntValue, PointerValue};

impl<'ctx> CodegenContext<'ctx> {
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
    pub(super) fn handle_data_bytes(
        &self,
        handle: PointerValue<'ctx>,
    ) -> CodegenResult<IntValue<'ctx>> {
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
    pub(super) fn handle_array_element(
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
