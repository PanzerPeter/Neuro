// The gradient and Hessian slots of a tensor's control block, and their release.

use super::{DerivativeSlot, FIELD_CONTROL};
use crate::codegen::context::CodegenContext;
use crate::errors::{CodegenError, CodegenResult};
use inkwell::values::PointerValue;

impl<'ctx> CodegenContext<'ctx> {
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
}
