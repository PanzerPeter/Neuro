//! Emitting the destruction itself: scope-exit drops under their flags, user
//! destructors, enum payload switches, and the heap and tensor releases.

use inkwell::basic_block::BasicBlock;
use inkwell::values::{BasicValueEnum, IntValue, PointerValue};

use crate::codegen::context::{CodegenContext, DropTarget};
use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;

impl<'ctx> CodegenContext<'ctx> {
    /// Release the buffer behind the `string` held in `storage_ptr`, when its owner bit
    /// says the value owns one.
    pub(super) fn emit_heap_string_free(
        &mut self,
        storage_ptr: PointerValue<'ctx>,
    ) -> CodegenResult<()> {
        let fat = self
            .builder
            .build_load(self.string_fat_ptr_type(), storage_ptr, "str.drop")?
            .into_struct_value();
        self.release_string_value(fat)
    }

    /// Release the tensor a binding in `storage_ptr` owns, through the DLPack `deleter`
    /// its own handle carries.
    ///
    /// The binding's storage holds the handle itself, so it is one load away. Dispatching
    /// through the field rather than calling `free` here is what makes the release a
    /// scope exit performs the same one a foreign owner of the handle performs. Emitted
    /// only for a binding registered as [`DropTarget::TensorBuffer`], whose flag a move
    /// at any of the move sites has already cleared.
    pub(super) fn emit_tensor_buffer_free(
        &mut self,
        storage_ptr: PointerValue<'ctx>,
    ) -> CodegenResult<()> {
        let handle = self
            .builder
            .build_load(
                self.context.ptr_type(inkwell::AddressSpace::default()),
                storage_ptr,
                "tensor.drop.handle",
            )?
            .into_pointer_value();
        self.build_dlpack_release(handle)
    }

    /// Release whatever the active variant of an enum value holds, by switching on its
    /// tag and destroying that variant's owning payload slots.
    ///
    /// A payload field was written into its slot through memory, bit-exactly, so the
    /// slot's address is the field's address and each destructor reads it in place. The
    /// builder is left on the join block, which is what lets the flag-guarded caller
    /// finish its own branch around this.
    pub(super) fn emit_enum_payload_drop(
        &mut self,
        storage_ptr: PointerValue<'ctx>,
        enum_name: &str,
    ) -> CodegenResult<()> {
        // The destructor reads the payload of whichever variant is active, so it runs first.
        if self.drop_types.contains(enum_name) {
            self.emit_user_drop_call(storage_ptr, enum_name)?;
        }
        let variants = self
            .type_mapper
            .enum_payload_types(enum_name)
            .cloned()
            .unwrap_or_default();
        let parent_fn = self.current_function.ok_or_else(|| {
            CodegenError::InternalError("enum payload drop emitted outside function".to_string())
        })?;

        let enum_llvm = self.type_mapper.enum_struct_type(enum_name)?;
        let payload_array_ty = enum_llvm
            .get_field_type_at_index(1)
            .ok_or_else(|| {
                CodegenError::InternalError(format!("enum '{}' has no payload field", enum_name))
            })?
            .into_array_type();
        let tag_ptr =
            self.builder
                .build_struct_gep(enum_llvm, storage_ptr, 0, "enum.drop.tag.ptr")?;
        let tag = self
            .builder
            .build_load(self.context.i32_type(), tag_ptr, "enum.drop.tag")?
            .into_int_value();
        let payload_ptr =
            self.builder
                .build_struct_gep(enum_llvm, storage_ptr, 1, "enum.drop.payload")?;

        let join_bb = self.context.append_basic_block(parent_fn, "enum.drop.cont");
        let owning: Vec<usize> = variants
            .iter()
            .enumerate()
            .filter(|(_, fields)| fields.iter().any(|field| self.holds_owner(field)))
            .map(|(tag_value, _)| tag_value)
            .collect();
        let cases: Vec<(IntValue<'ctx>, BasicBlock<'ctx>)> = owning
            .iter()
            .map(|tag_value| {
                (
                    self.context.i32_type().const_int(*tag_value as u64, false),
                    self.context
                        .append_basic_block(parent_fn, &format!("enum.drop.v{}", tag_value)),
                )
            })
            .collect();
        self.builder.build_switch(tag, join_bb, &cases)?;

        for (tag_value, (_, case_bb)) in owning.iter().zip(cases.iter()) {
            self.builder.position_at_end(*case_bb);
            for (slot, field_ty) in variants[*tag_value].iter().enumerate() {
                if !self.holds_owner(field_ty) {
                    continue;
                }
                let slot_ptr = self.aggregate_position_ptr(
                    payload_array_ty.into(),
                    payload_ptr,
                    slot as u32,
                    "enum.drop.slot",
                )?;
                self.emit_value_destructor(slot_ptr, field_ty)?;
            }
            self.builder.build_unconditional_branch(join_bb)?;
        }

        self.builder.position_at_end(join_bb);
        Ok(())
    }

    /// Destroy the value at `storage_ptr`, and everything it holds, unconditionally.
    ///
    /// The flagged path is the one bindings take; this is for a position no flag can
    /// guard, namely an enum payload slot, where the tag the caller switched on has
    /// already established that the value is live.
    pub(crate) fn emit_value_destructor(
        &mut self,
        storage_ptr: PointerValue<'ctx>,
        ty: &Type,
    ) -> CodegenResult<()> {
        match self.drop_target_of(ty) {
            Some(DropTarget::UserDrop(struct_name)) => {
                self.emit_user_drop_call(storage_ptr, &struct_name)?
            }
            Some(DropTarget::Collection(collection_ty)) => {
                self.emit_collection_free(storage_ptr, &collection_ty)?
            }
            Some(DropTarget::TensorBuffer) => self.emit_tensor_buffer_free(storage_ptr)?,
            Some(DropTarget::HeapString) => self.emit_heap_string_free(storage_ptr)?,
            Some(DropTarget::FunctionValue) => self.emit_function_release(storage_ptr)?,
            Some(DropTarget::EnumPayload(enum_name)) => {
                self.emit_enum_payload_drop(storage_ptr, &enum_name)?
            }
            _ => {}
        }

        let positions = self.held_positions(ty);
        if positions.is_empty() {
            return Ok(());
        }
        let holder_llvm = self.get_any_llvm_type(ty)?;
        for (index, (segment, position_ty)) in positions.into_iter().enumerate() {
            if !self.holds_owner(&position_ty) {
                continue;
            }
            let position_ptr = self.aggregate_position_ptr(
                holder_llvm,
                storage_ptr,
                index as u32,
                &format!("held.{}.ptr", segment),
            )?;
            self.emit_value_destructor(position_ptr, &position_ty)?;
        }
        Ok(())
    }

    /// Call a type's `impl Drop` destructor against the value at `storage_ptr`, which
    /// is the `&mut self` receiver this backend passes by address.
    pub(super) fn emit_user_drop_call(
        &mut self,
        storage_ptr: PointerValue<'ctx>,
        struct_name: &str,
    ) -> CodegenResult<()> {
        let mangled = format!("{}__drop", struct_name);
        let drop_fn = *self
            .functions
            .get(&mangled)
            .ok_or_else(|| CodegenError::UndefinedFunction(mangled.clone()))?;
        let receiver: BasicValueEnum<'ctx> = storage_ptr.into();
        self.builder
            .build_call(drop_fn, &[receiver.into()], "")
            .map_err(|e| CodegenError::LlvmError(format!("failed to build drop call: {}", e)))?;
        Ok(())
    }

    /// Emit the destructor calls for the innermost scope, in reverse declaration
    /// order, then leave the scope in place (the caller pops it). Used at the normal
    /// fall-through end of a lexical block.
    pub(crate) fn emit_top_scope_drops(&mut self) -> CodegenResult<()> {
        let depth = self.drop_scopes.len();
        if depth == 0 {
            return Ok(());
        }
        self.emit_drops_through(depth - 1)
    }

    /// Emit destructor calls for every open scope from the innermost down to and
    /// including `min_index`, in LIFO order, without popping any scope. Used at
    /// `return` (`min_index = 0`) and at `break`/`continue` (the loop's body scope).
    pub(crate) fn emit_drops_through(&mut self, min_index: usize) -> CodegenResult<()> {
        self.emit_drops_between(min_index, self.drop_scopes.len())
    }

    /// Leave every open scope from the innermost down to and including `min_index`, as a
    /// `return`, `break` or `continue` does: each scope's destructors, and after the body
    /// scope of a `pool` region the jump leaves, that region's release, innermost first.
    ///
    /// `release_arena` is false for a jump carrying a value the arena may hold. The
    /// checker lets only a number, `bool` or `char`, or no value, leave by `return`,
    /// `break` or `?`, so no checked program takes that path. Should one, the
    /// registrations are swept but the mark is left where it is, so the value stays
    /// readable and the arena keeps the bytes.
    pub(crate) fn emit_exit_through(
        &mut self,
        min_index: usize,
        release_arena: bool,
    ) -> CodegenResult<()> {
        let left: Vec<_> = self
            .pool_exits
            .iter()
            .rev()
            .filter(|exit| exit.scope >= min_index)
            .copied()
            .collect();
        let mut upper = self.drop_scopes.len();
        for exit in left {
            self.emit_drops_between(exit.scope, upper)?;
            if self.current_block_terminated() {
            } else if release_arena {
                self.emit_pool_exit(&exit)?;
            } else if let Some(registered) = exit.registered {
                self.emit_pool_sweep(registered)?;
            }
            upper = exit.scope;
        }
        self.emit_drops_between(min_index, upper)
    }

    /// Destructor calls for the scopes `lower..upper`, innermost first.
    fn emit_drops_between(&mut self, lower: usize, upper: usize) -> CodegenResult<()> {
        let upper = upper.min(self.drop_scopes.len());
        if lower >= upper {
            return Ok(());
        }
        // Innermost scope first, reverse declaration order within each scope, after what
        // the scope's current expression was still building.
        for index in (lower..upper).rev() {
            self.emit_in_flight_drops(index)?;
            // Snapshot the entries so the destructor calls below can borrow `self` mutably
            // without aliasing the scope stack.
            let mut pending: Vec<(PointerValue<'ctx>, PointerValue<'ctx>, DropTarget)> = Vec::new();
            for entry in self.drop_scopes[index].iter().rev() {
                // A pool-registered value outlives its own scope on purpose: its
                // release is the arena's LIFO sweep at the pool's closing brace, so every
                // such binding in the block is released in one ordered pass.
                if matches!(entry.target, DropTarget::PoolRegistered) {
                    continue;
                }
                pending.extend(Self::snapshot_entry(entry));
            }
            for (storage_ptr, flag_ptr, target) in pending {
                self.emit_one_drop(storage_ptr, flag_ptr, &target)?;
            }
        }
        Ok(())
    }

    /// Emit a single flag-guarded destructor:
    /// `if drop_flag { destroy(&storage); drop_flag = false }`.
    pub(crate) fn emit_one_drop(
        &mut self,
        storage_ptr: PointerValue<'ctx>,
        flag_ptr: PointerValue<'ctx>,
        target: &DropTarget,
    ) -> CodegenResult<()> {
        if self.current_block_terminated() {
            return Ok(());
        }
        // A holder that only holds has no release of its own; its held entries carry
        // the work and are emitted beside this call, not through it.
        if matches!(target, DropTarget::Aggregate) {
            return Ok(());
        }
        let parent_fn = self.current_function.ok_or_else(|| {
            CodegenError::InternalError("drop emitted outside function".to_string())
        })?;

        let bool_ty = self.context.bool_type();
        let flag = self
            .builder
            .build_load(bool_ty, flag_ptr, "drop.flag.load")?
            .into_int_value();

        let run_bb = self.context.append_basic_block(parent_fn, "drop.run");
        let cont_bb = self.context.append_basic_block(parent_fn, "drop.cont");
        self.builder
            .build_conditional_branch(flag, run_bb, cont_bb)?;

        self.builder.position_at_end(run_bb);
        match target {
            DropTarget::UserDrop(struct_name) => {
                let struct_name = struct_name.clone();
                self.emit_user_drop_call(storage_ptr, &struct_name)?
            }
            DropTarget::Collection(collection_ty) => {
                let collection_ty = collection_ty.clone();
                self.emit_collection_free(storage_ptr, &collection_ty)?
            }
            DropTarget::HeapString => self.emit_heap_string_free(storage_ptr)?,
            DropTarget::TensorBuffer => self.emit_tensor_buffer_free(storage_ptr)?,
            DropTarget::FunctionValue => self.emit_function_release(storage_ptr)?,
            DropTarget::EnumPayload(enum_name) => {
                let enum_name = enum_name.clone();
                self.emit_enum_payload_drop(storage_ptr, &enum_name)?
            }
            DropTarget::VecRemainder(element_ty) => {
                let element_ty = element_ty.clone();
                self.emit_vec_remainder_free(storage_ptr, &element_ty)?
            }
            DropTarget::MapRemainder(map_ty) => {
                let map_ty = map_ty.clone();
                self.emit_map_remainder_free(storage_ptr, &map_ty)?
            }
            DropTarget::Captured(ty) => {
                let ty = ty.clone();
                self.emit_captured_drop(storage_ptr, &ty)?
            }
            DropTarget::TensorElementWriteBack(element) => {
                let element = element.clone();
                self.emit_tensor_element_write_back(storage_ptr, &element)?
            }
            DropTarget::TensorRowWriteBack(row_ty, offset) => {
                let (row_ty, offset) = (row_ty.clone(), *offset);
                self.emit_tensor_row_write_back(storage_ptr, &row_ty, offset)?
            }
            DropTarget::Aggregate => {
                return Err(CodegenError::InternalError(
                    "a holder with no release of its own reached the destructor path".to_string(),
                ));
            }
            DropTarget::PoolRegistered => {
                return Err(CodegenError::InternalError(
                    "a pool-registered value reached the per-scope drop path".to_string(),
                ));
            }
        }
        // Clear the flag so a re-reachable drop site cannot run the destructor twice.
        self.builder.build_store(flag_ptr, bool_ty.const_zero())?;
        self.builder.build_unconditional_branch(cont_bb)?;

        self.builder.position_at_end(cont_bb);
        Ok(())
    }
}
