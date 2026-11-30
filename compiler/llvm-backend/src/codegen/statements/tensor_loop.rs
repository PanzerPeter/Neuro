//! `for` over a tensor, along its leading axis.
//!
//! A step of a rank-1 head is one element, and a step of any other is one row: a
//! contiguous run of the row-major buffer, described by a DLPack handle on the stack
//! (`build_tensor_view`). A borrowed head lends the element copy or that view for the
//! step, and `&mut` writes it back as the body scope is left. A by-value head owns what
//! it binds: the element, or a clone of the view.

use inkwell::IntPredicate;
use inkwell::types::{BasicType, StructType};
use inkwell::values::{IntValue, PointerValue};
use neuro_hir::{HirExpr, HirStmt};

use crate::codegen::context::{CodegenContext, DropTarget, LoopTargets};
use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;

/// What a `&mut` step reports when the row it lent was replaced by one of another shape.
const ROW_SHAPE_CHANGED: &str = "a tensor row was replaced by one of a different shape";

/// The drop entry that writes a `&mut` step back. No binding can spell it.
const WRITE_BACK: &str = "tensor step";

/// Field indices of an element step's slot: `{ handle, position, element }`.
const STEP_HANDLE: u32 = 0;
const STEP_POSITION: u32 = 1;
const STEP_ELEMENT: u32 = 2;

/// Field indices of a row step's slot: `{ cell, view }`, the cell a `&Tensor` addresses
/// and the handle it holds for the step.
const STEP_CELL: u32 = 0;
const STEP_VIEW: u32 = 1;

/// The parts of a tensor head every step reads.
struct TensorSteps<'ctx> {
    handle: PointerValue<'ctx>,
    element: Type,
    shape: Vec<Option<usize>>,
    /// The mode of a borrowed head, `None` for a by-value one.
    borrow: Option<bool>,
    /// Elements one step covers: the leading axis's stride.
    stride: IntValue<'ctx>,
    offset: usize,
}

impl<'ctx> CodegenContext<'ctx> {
    /// Lower `for x in t` over a tensor head, in any receiver mode.
    pub(crate) fn codegen_tensor_for_each(
        &mut self,
        label: Option<&str>,
        index: Option<&str>,
        iterator: &str,
        iterable: &HirExpr,
        body: &[HirStmt],
    ) -> CodegenResult<()> {
        let parent_fn = self
            .current_function
            .ok_or_else(|| CodegenError::InternalError("no current function".to_string()))?;
        let obj_ty = Type::from_hir(&iterable.ty);
        let Type::Tensor { element, shape } = obj_ty.referent().clone() else {
            return Err(CodegenError::InternalError(
                "a tensor loop does not carry a tensor head".to_string(),
            ));
        };
        let borrow = match &obj_ty {
            Type::Reference { mutable, .. } => Some(*mutable),
            _ => None,
        };
        let handle = self.tensor_receiver_handle(iterable, &obj_ty)?;
        let (extents, strides) = self.handle_axes(handle, &shape)?;
        let (Some(&extent), Some(&stride)) = (extents.first(), strides.first()) else {
            return Err(CodegenError::InternalError(
                "a tensor loop over a rank-0 head".to_string(),
            ));
        };
        let steps = TensorSteps {
            handle,
            element: *element,
            shape,
            borrow,
            stride,
            offset: iterable.span.start,
        };
        let item_ty = match steps.shape.len() {
            1 => steps.element.clone(),
            _ => Type::Tensor {
                element: Box::new(steps.element.clone()),
                shape: steps.shape[1..].to_vec(),
            },
        };
        let (binding_ty, binding_llvm) = self.loop_binding_type(&obj_ty, &item_ty)?;

        let i64_ty = self.context.i64_type();
        let idx_alloca = self.entry_alloca(i64_ty, "teach.i")?;
        self.builder.build_store(idx_alloca, i64_ty.const_zero())?;
        let binding = self.entry_alloca(binding_llvm, iterator)?;

        self.type_env.insert(iterator.to_string(), binding_ty);
        let iter_name = iterator.to_string();
        let previous_var = self.variables.insert(iter_name.clone(), binding);
        let previous_ty = self.variable_types.insert(iter_name.clone(), binding_llvm);
        let index_binding = self.bind_loop_index(index)?;

        let cond_bb = self.context.append_basic_block(parent_fn, "teach.cond");
        let body_bb = self.context.append_basic_block(parent_fn, "teach.body");
        let step_bb = self.context.append_basic_block(parent_fn, "teach.step");
        let exit_bb = self.context.append_basic_block(parent_fn, "teach.exit");

        if !self.current_block_terminated() {
            self.builder.build_unconditional_branch(cond_bb)?;
        }

        self.builder.position_at_end(cond_bb);
        let position = self
            .builder
            .build_load(i64_ty, idx_alloca, "teach.iv")?
            .into_int_value();
        let more =
            self.builder
                .build_int_compare(IntPredicate::ULT, position, extent, "teach.cmp")?;
        self.builder
            .build_conditional_branch(more, body_bb, exit_bb)?;

        self.builder.position_at_end(body_bb);
        let body_scope_index = self.drop_scopes.len();
        self.push_drop_scope();
        match steps.shape.len() {
            1 => self.bind_tensor_element(&steps, position, iterator, binding)?,
            _ => self.bind_tensor_row(&steps, position, &item_ty, iterator, binding)?,
        }
        self.store_loop_index(&index_binding, position)?;
        self.loop_targets.push(LoopTargets {
            label: label.map(str::to_string),
            continue_bb: step_bb,
            break_bb: exit_bb,
            break_slot: None,
            drop_scope_depth: body_scope_index,
        });
        for stmt in body {
            if self.current_block_terminated() {
                break;
            }
            self.codegen_stmt(stmt)?;
        }
        let _ = self.loop_targets.pop();
        if !self.current_block_terminated() {
            self.emit_top_scope_drops()?;
        }
        self.pop_drop_scope();

        if let Some(tail_bb) = self.builder.get_insert_block()
            && tail_bb.get_terminator().is_none()
        {
            self.builder.build_unconditional_branch(step_bb)?;
        }

        self.builder.position_at_end(step_bb);
        let current = self
            .builder
            .build_load(i64_ty, idx_alloca, "teach.iv")?
            .into_int_value();
        let next = self
            .builder
            .build_int_add(current, i64_ty.const_int(1, false), "teach.next")?;
        self.builder.build_store(idx_alloca, next)?;
        self.builder.build_unconditional_branch(cond_bb)?;

        self.builder.position_at_end(exit_bb);
        self.unbind_loop_index(index_binding);
        match previous_var {
            Some(previous) => self.variables.insert(iter_name.clone(), previous),
            None => self.variables.remove(&iter_name),
        };
        match previous_ty {
            Some(previous) => self.variable_types.insert(iter_name, previous),
            None => self.variable_types.remove(&iter_name),
        };
        Ok(())
    }

    /// Bind element `position` of a rank-1 head: the value itself, or the address of a
    /// copy the step holds, which a `&mut` head stores back.
    fn bind_tensor_element(
        &mut self,
        steps: &TensorSteps<'ctx>,
        position: IntValue<'ctx>,
        iterator: &str,
        binding: PointerValue<'ctx>,
    ) -> CodegenResult<()> {
        let elem_llvm = self.get_any_llvm_type(&steps.element)?;
        let value = self.read_tensor_element(steps.handle, elem_llvm, position)?;
        let Some(mutable) = steps.borrow else {
            self.builder.build_store(binding, value)?;
            return self.register_owned_binding(iterator, binding, &steps.element);
        };
        let slot_ty = self.element_step_type(elem_llvm);
        let slot = self.entry_alloca(slot_ty, "teach.elem")?;
        let handle_ptr = self.step_field(slot_ty, slot, STEP_HANDLE)?;
        self.builder.build_store(handle_ptr, steps.handle)?;
        let position_ptr = self.step_field(slot_ty, slot, STEP_POSITION)?;
        self.builder.build_store(position_ptr, position)?;
        let copy = self.step_field(slot_ty, slot, STEP_ELEMENT)?;
        self.builder.build_store(copy, value)?;
        self.builder.build_store(binding, copy)?;
        if mutable {
            let target = DropTarget::TensorElementWriteBack(steps.element.clone());
            self.register_local_drop(WRITE_BACK, slot, target)?;
        }
        Ok(())
    }

    /// Bind row `position` of a head of rank 2 or more: a clone of it for a by-value
    /// head, otherwise a `&Tensor` over the head's own buffer.
    fn bind_tensor_row(
        &mut self,
        steps: &TensorSteps<'ctx>,
        position: IntValue<'ctx>,
        row_ty: &Type,
        iterator: &str,
        binding: PointerValue<'ctx>,
    ) -> CodegenResult<()> {
        let slot_ty = self.row_step_type();
        let slot = self.entry_alloca(slot_ty, "teach.row")?;
        let view = self.step_field(slot_ty, slot, STEP_VIEW)?;
        let elem_llvm = self.get_any_llvm_type(&steps.element)?;
        self.build_tensor_view(
            view,
            steps.handle,
            elem_llvm,
            steps.shape.len() - 1,
            steps.stride,
            position,
        )?;
        let Some(mutable) = steps.borrow else {
            let row = self.clone_tensor_handle(view, row_ty)?;
            self.builder.build_store(binding, row)?;
            return self.register_owned_binding(iterator, binding, row_ty);
        };
        let cell = self.step_field(slot_ty, slot, STEP_CELL)?;
        self.builder.build_store(cell, view)?;
        self.builder.build_store(binding, cell)?;
        if mutable {
            let target = DropTarget::TensorRowWriteBack(row_ty.clone(), steps.offset);
            self.register_local_drop(WRITE_BACK, slot, target)?;
        }
        Ok(())
    }

    /// Store a `&mut` element step's copy back into the position it was read from.
    pub(crate) fn emit_tensor_element_write_back(
        &mut self,
        slot: PointerValue<'ctx>,
        element: &Type,
    ) -> CodegenResult<()> {
        let elem_llvm = self.get_any_llvm_type(element)?;
        let slot_ty = self.element_step_type(elem_llvm);
        let handle_ptr = self.step_field(slot_ty, slot, STEP_HANDLE)?;
        let handle = self
            .builder
            .build_load(self.ptr(), handle_ptr, "teach.handle")?
            .into_pointer_value();
        let position_ptr = self.step_field(slot_ty, slot, STEP_POSITION)?;
        let position = self
            .builder
            .build_load(self.context.i64_type(), position_ptr, "teach.position")?
            .into_int_value();
        let copy = self.step_field(slot_ty, slot, STEP_ELEMENT)?;
        let value = self.builder.build_load(elem_llvm, copy, "teach.value")?;
        self.write_tensor_element(handle, elem_llvm, position, value)
    }

    /// Settle a `&mut` row step. Writes through the lent view have already reached the
    /// head's buffer. A body that stored a whole tensor over the row left that tensor in
    /// the cell instead: its elements are copied into the row and it is released.
    pub(crate) fn emit_tensor_row_write_back(
        &mut self,
        slot: PointerValue<'ctx>,
        row_ty: &Type,
        offset: usize,
    ) -> CodegenResult<()> {
        let Type::Tensor { shape, .. } = row_ty else {
            return Err(CodegenError::InternalError(
                "a tensor row step does not carry a tensor type".to_string(),
            ));
        };
        let slot_ty = self.row_step_type();
        let cell = self.step_field(slot_ty, slot, STEP_CELL)?;
        let view = self.step_field(slot_ty, slot, STEP_VIEW)?;
        let held = self
            .builder
            .build_load(self.ptr(), cell, "teach.held")?
            .into_pointer_value();
        let parent_fn = self
            .current_function
            .ok_or_else(|| CodegenError::InternalError("no current function".to_string()))?;
        let replaced =
            self.builder
                .build_int_compare(IntPredicate::NE, held, view, "teach.replaced")?;
        let copy_bb = self.context.append_basic_block(parent_fn, "teach.replace");
        let done_bb = self.context.append_basic_block(parent_fn, "teach.settled");
        self.builder
            .build_conditional_branch(replaced, copy_bb, done_bb)?;

        self.builder.position_at_end(copy_bb);
        // A static axis is the same by type. A dynamic one is only known to match here.
        for (axis, _) in shape.iter().enumerate().filter(|(_, d)| d.is_none()) {
            let found = self.handle_extent(held, shape, axis)?;
            let expected = self.handle_extent(view, shape, axis)?;
            let same = self.builder.build_int_compare(
                IntPredicate::EQ,
                found,
                expected,
                "teach.extent",
            )?;
            self.codegen_guard_or_panic(same, ROW_SHAPE_CHANGED, offset)?;
        }
        let bytes = self.dlpack_copy_length(view, row_ty)?;
        let into = self.load_dlpack_data(view)?;
        self.split_on_home(
            view,
            |this| {
                let from = this.load_host_data(held, offset)?;
                this.build_memcpy_call(into, from, bytes)?;
                Ok(None)
            },
            |this, index| {
                let from = this.load_dlpack_data(held)?;
                this.device_copy(into, from, bytes, index)?;
                Ok(None)
            },
        )?;
        self.build_dlpack_release(held)?;
        self.builder.build_unconditional_branch(done_bb)?;
        self.builder.position_at_end(done_bb);
        Ok(())
    }

    fn element_step_type(&self, element: inkwell::types::BasicTypeEnum<'ctx>) -> StructType<'ctx> {
        self.context.struct_type(
            &[
                self.ptr().as_basic_type_enum(),
                self.context.i64_type().into(),
                element,
            ],
            false,
        )
    }

    fn row_step_type(&self) -> StructType<'ctx> {
        self.context.struct_type(
            &[
                self.ptr().as_basic_type_enum(),
                self.type_mapper.dlpack_tensor_storage_type().into(),
            ],
            false,
        )
    }

    fn step_field(
        &self,
        slot_ty: StructType<'ctx>,
        slot: PointerValue<'ctx>,
        field: u32,
    ) -> CodegenResult<PointerValue<'ctx>> {
        self.builder
            .build_struct_gep(slot_ty, slot, field, "teach.field")
            .map_err(CodegenError::from)
    }
}
