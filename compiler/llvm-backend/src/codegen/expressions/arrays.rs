// Codegen for fixed-size arrays `[T; N]`: literals, indexing, element
// assignment, and `for x in arr` iteration. Arrays lower to LLVM `[N x T]`
// aggregates stored in an alloca; indexing is a `getelementptr` + load/store with
// a bounds guard routed through the panic runtime.

use inkwell::IntPredicate;
use inkwell::types::{BasicType, BasicTypeEnum};
use inkwell::values::{BasicValueEnum, IntValue, PointerValue};
use neuro_hir::{HirExpr, HirExprKind, HirStmt};
use shared_types::Literal;

use crate::codegen::context::{CodegenContext, DropTarget, LoopTargets};
use crate::codegen::drops::{TakenPosition, reads_through_collection_slot};
use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;

impl<'ctx> CodegenContext<'ctx> {
    /// Lower an array literal `[e0, e1, ...]` to an `[N x T]` aggregate value.
    /// Each element is built at the array's element type recorded by the type pass;
    /// a surrounding `val a: [T; N] = ...` retargets the element width via
    /// `coerce_if_needed`, mirroring the scalar initializer path.
    pub(crate) fn codegen_array_literal(
        &mut self,
        elements: &[HirExpr],
        array_ty: &Type,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let (element_ty, size) = match array_ty {
            Type::Array { element, size } => ((**element).clone(), *size),
            _ => {
                return Err(CodegenError::InternalError(
                    "array literal type is not an array".to_string(),
                ));
            }
        };
        let elem_llvm = self.get_any_llvm_type(&element_ty)?;
        let arr_llvm = elem_llvm.array_type(size as u32);

        let mut agg = arr_llvm.get_undef();
        let mark = self.in_flight_mark();
        for (i, el) in elements.iter().enumerate() {
            // Same move as a tuple element: the array holder owns it from here.
            let val = self.codegen_moved_into_literal(el)?;
            let val = self.coerce_if_needed(val, elem_llvm, &element_ty)?;
            agg = self
                .builder
                .build_insert_value(agg, val, i as u32, "arr.elem")?
                .into_array_value();
            self.hold_in_flight(val, &element_ty);
        }
        self.settle_in_flight(mark);
        Ok(agg.into())
    }

    /// Lower an array rest remainder `..rest`: build a fresh `[T; N - start]`
    /// aggregate holding elements `start..N` of the source array. `rest_ty` is the
    /// already-sized remainder type carried by the HIR node. Emitted from the
    /// `val [a, b, ..rest] = arr` desugar; arity was validated upstream.
    pub(crate) fn codegen_array_rest(
        &mut self,
        array: &HirExpr,
        start: usize,
        rest_ty: &Type,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let rest_len = match rest_ty {
            Type::Array { size, .. } => *size,
            _ => {
                return Err(CodegenError::InternalError(
                    "array rest type is not an array".to_string(),
                ));
            }
        };
        let obj_ty = Type::from_hir(&array.ty);
        let (base_ptr, element_ty, size) = self.array_place_ptr(array, &obj_ty)?;
        let elem_llvm = self.get_any_llvm_type(&element_ty)?;
        let src_arr_llvm = elem_llvm.array_type(size as u32);
        let rest_arr_llvm = elem_llvm.array_type(rest_len as u32);
        let i64t = self.context.i64_type();

        let mut agg = rest_arr_llvm.get_undef();
        for offset in 0..rest_len {
            let src_index = (start + offset) as u64;
            // SAFETY: `rest_len` is `size - start`, so `src_index = start + offset` is
            // below `size` for every `offset` in the loop and the GEP stays inside the
            // source array.
            let elem_ptr = unsafe {
                self.builder.build_in_bounds_gep(
                    src_arr_llvm,
                    base_ptr,
                    &[i64t.const_zero(), i64t.const_int(src_index, false)],
                    "arr.rest.src",
                )?
            };
            let elem_val = self
                .builder
                .build_load(elem_llvm, elem_ptr, "arr.rest.elem")?;
            agg = self
                .builder
                .build_insert_value(agg, elem_val, offset as u32, "arr.rest.ins")?
                .into_array_value();
        }
        Ok(agg.into())
    }

    /// Lower an array index read `object[index]`: bounds-check (debug), then
    /// `getelementptr` + load of the element.
    pub(crate) fn codegen_index(
        &mut self,
        object: &HirExpr,
        index: &HirExpr,
        obj_ty: &Type,
        span: &shared_types::Span,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let (base_ptr, element_ty, size) = self.array_place_ptr(object, obj_ty)?;
        let elem_llvm = self.get_any_llvm_type(&element_ty)?;
        let elem_ptr = self.array_element_ptr(base_ptr, elem_llvm, size, index, span.start)?;
        let element = self
            .builder
            .build_load(elem_llvm, elem_ptr, "arr.idx")
            .map_err(|e| CodegenError::LlvmError(format!("failed to load array element: {}", e)))?;
        // An array built only to be read (`[a(), b()][i]`) owns what was moved into it, and
        // nothing else will release it. The element read leaves with its reader.
        if !matches!(obj_ty, Type::Reference { .. })
            && self.is_fresh_value(object)
            && self.holds_owner(&element_ty)
        {
            let array = self.builder.build_load(
                elem_llvm.array_type(size as u32),
                base_ptr,
                "arr.tmp.whole",
            )?;
            let taken =
                self.builder
                    .build_ptr_diff(elem_llvm, elem_ptr, base_ptr, "arr.tmp.taken")?;
            self.drop_temporary_except(object, array, Some(TakenPosition::Element(taken)))?;
        }
        Ok(element)
    }

    /// Lower an array element assignment `place[index] = value`: bounds-check
    /// (debug), then `getelementptr` + store.
    pub(crate) fn codegen_index_assignment(
        &mut self,
        object: &HirExpr,
        index: &HirExpr,
        value: &HirExpr,
    ) -> CodegenResult<()> {
        let obj_ty = Type::from_hir(&object.ty);
        let Type::Array { element, size } = obj_ty.referent().clone() else {
            return Err(CodegenError::InternalError(format!(
                "index assignment target is not an array: {:?}",
                obj_ty
            )));
        };
        let element_ty = (*element).clone();
        let elem_llvm = self.get_any_llvm_type(&element_ty)?;
        // The value is evaluated before the place. When the array is an element of a `Vec`,
        // the value may grow that `Vec` and free the buffer an earlier address points into.
        let val = self.codegen_expr(value)?;
        let val = self.coerce_if_needed(val, elem_llvm, &element_ty)?;
        let mark = self.in_flight_mark();
        // A place on the right still owns its value: it is marked as moved at the store.
        if self.is_fresh_value(value) || self.is_fresh_string(value) {
            self.hold_in_flight(val, &element_ty);
        }
        // Deliberately NOT `array_place_ptr`: its fallback materialises a temporary,
        // which is the right answer for a read and a lost write here.
        let base_ptr = if matches!(obj_ty, Type::Reference { .. }) {
            self.codegen_expr(object)?.into_pointer_value()
        } else {
            self.held_place_ptr(object)?.ok_or_else(|| {
                CodegenError::UnsupportedType(
                    "an array element assignment needs an array that has storage, not a temporary"
                        .to_string(),
                )
            })?
        };
        let elem_ptr =
            self.array_element_ptr(base_ptr, elem_llvm, size, index, index.span.start)?;
        self.settle_in_flight(mark);
        if reads_through_collection_slot(object) {
            return self.store_into_slot_position(elem_ptr, &element_ty, val, value);
        }
        // The element this store displaces loses its owner once the new value exists, as
        // a field's does.
        match &index.kind {
            HirExprKind::Literal(Literal::Integer(position, _)) if *position >= 0 => {
                self.displace_held_position(object, &position.to_string(), elem_ptr, elem_llvm)?
            }
            _ => self.displace_array_element(
                object,
                elem_llvm.array_type(size as u32),
                base_ptr,
                elem_ptr,
            )?,
        }
        if self.reached_through_borrow(object) {
            self.drop_displaced_through_borrow(elem_ptr, &element_ty)?;
        }
        self.builder.build_store(elem_ptr, val).map_err(|e| {
            CodegenError::LlvmError(format!("failed to store array element: {}", e))
        })?;
        self.mark_moved_for_drop(value)?;
        Ok(())
    }

    /// What a counted loop over `obj_ty` binds per element, and its storage: the
    /// element for a by-value head, the element's address for a borrowed one.
    /// Lowering types the binding by the same rule.
    pub(crate) fn loop_binding_type(
        &self,
        obj_ty: &Type,
        element_ty: &Type,
    ) -> CodegenResult<(Type, BasicTypeEnum<'ctx>)> {
        let binding_ty = match obj_ty {
            Type::Reference { mutable, .. } => Type::Reference {
                inner: Box::new(element_ty.clone()),
                mutable: *mutable,
            },
            _ => element_ty.clone(),
        };
        let llvm = self.get_any_llvm_type(&binding_ty)?;
        Ok((binding_ty, llvm))
    }

    /// Fill a counted loop's element binding from the element at `slot`, by the rule
    /// [`Self::loop_binding_type`] states. A borrow of the element that maps to a pointer
    /// takes the slot's address; a fat one (`&string`) is the element's own bits, held by
    /// value, and so is an element that is itself a reference under a by-value head.
    pub(crate) fn store_loop_element(
        &mut self,
        (binding_ty, element_ty): (&Type, &Type),
        binding: PointerValue<'ctx>,
        slot: PointerValue<'ctx>,
        elem_llvm: BasicTypeEnum<'ctx>,
    ) -> CodegenResult<()> {
        if binding_ty != element_ty && self.get_any_llvm_type(binding_ty)?.is_pointer_type() {
            self.builder.build_store(binding, slot)?;
            return Ok(());
        }
        let value = self.builder.build_load(elem_llvm, slot, "foreach.elem")?;
        self.builder.build_store(binding, value)?;
        Ok(())
    }

    /// Lower `for x in arr` / `for x in &arr`: a counted loop over the array
    /// storage, binding `iterator` to each element in turn, or to its address under a
    /// borrowed head. Mirrors `codegen_for_range` minus the user-visible bound
    /// expressions.
    ///
    /// `index` names the position binding of `arr.enumerate()`, which is the
    /// induction variable this loop already steps. A `reversed` head (`for x in arr.rev()`)
    /// reads element `size - 1 - i` at step `i`.
    pub(crate) fn codegen_for_each(
        &mut self,
        label: Option<&str>,
        index: Option<&str>,
        iterator: &str,
        iterable: &HirExpr,
        reversed: bool,
        body: &[HirStmt],
    ) -> CodegenResult<()> {
        let parent_fn = self
            .current_function
            .ok_or_else(|| CodegenError::InternalError("no current function".to_string()))?;

        let obj_ty = Type::from_hir(&iterable.ty);
        // `for x in arr` binds each element BY VALUE, so the loop takes over the array's
        // elements: each iteration's binding owns the one it holds and destroys it at the
        // iteration's end. Disowning the source first is what keeps the array from
        // destroying the same elements again at its own scope exit. `for x in &arr`
        // borrows instead and leaves ownership where it is.
        let consumes_elements = !matches!(obj_ty, Type::Reference { .. });
        // A tracked array keeps what the loop has not reached yet, so a `break` or `return`
        // leaves the array to release the rest: each pass takes one element's flags.
        let element_flags = match consumes_elements {
            true => self.element_owner_flags(iterable),
            false => Vec::new(),
        };
        if consumes_elements && element_flags.is_empty() {
            self.mark_moved_for_drop(iterable)?;
        }
        let (base_ptr, element_ty, size) = self.array_place_ptr(iterable, &obj_ty)?;
        let elem_llvm = self.get_any_llvm_type(&element_ty)?;
        let arr_llvm = elem_llvm.array_type(size as u32);
        let i64t = self.context.i64_type();
        let (binding_ty, binding_llvm) = self.loop_binding_type(&obj_ty, &element_ty)?;

        // Induction variable `i` and the element binding `x`, both stack slots.
        let idx_alloca = self.entry_alloca(i64t, "foreach.i")?;
        self.builder.build_store(idx_alloca, i64t.const_zero())?;
        let elem_alloca = self.entry_alloca(binding_llvm, iterator)?;

        // Record the element binding's resolved type so a place statement in the body
        // (e.g. indexing a struct/array element) can recover its nominal type.
        self.type_env
            .insert(iterator.to_string(), binding_ty.clone());
        let iter_name = iterator.to_string();
        let previous_var = self.variables.insert(iter_name.clone(), elem_alloca);
        let previous_var_type = self.variable_types.insert(iter_name.clone(), binding_llvm);
        let index_binding = self.bind_loop_index(index)?;

        let cond_bb = self.context.append_basic_block(parent_fn, "foreach.cond");
        let body_bb = self.context.append_basic_block(parent_fn, "foreach.body");
        let step_bb = self.context.append_basic_block(parent_fn, "foreach.step");
        let exit_bb = self.context.append_basic_block(parent_fn, "foreach.exit");

        if !self.current_block_terminated() {
            self.builder.build_unconditional_branch(cond_bb)?;
        }

        self.builder.position_at_end(cond_bb);
        let i_val = self
            .builder
            .build_load(i64t, idx_alloca, "foreach.iv")?
            .into_int_value();
        let size_c = i64t.const_int(size as u64, false);
        let cond =
            self.builder
                .build_int_compare(IntPredicate::ULT, i_val, size_c, "foreach.cmp")?;
        self.builder
            .build_conditional_branch(cond, body_bb, exit_bb)?;

        self.builder.position_at_end(body_bb);
        let at = match reversed {
            true => self.builder.build_int_sub(
                i64t.const_int((size as u64).wrapping_sub(1), false),
                i_val,
                "foreach.at",
            )?,
            false => i_val,
        };
        // SAFETY: this block is only reached when the loop condition proved
        // `i_val < size`, so `at` (`i_val`, or `size - 1 - i_val`) is inside the array.
        let elem_ptr = unsafe {
            self.builder.build_in_bounds_gep(
                arr_llvm,
                base_ptr,
                &[i64t.const_zero(), at],
                "foreach.elem.ptr",
            )?
        };
        self.store_loop_element((&binding_ty, &element_ty), elem_alloca, elem_ptr, elem_llvm)?;
        self.store_loop_index(&index_binding, i_val)?;

        let body_scope_index = self.drop_scopes.len();
        self.push_drop_scope();
        if consumes_elements {
            if matches!(element_ty, Type::String) && !element_flags.is_empty() {
                let _ =
                    self.register_local_drop(&iter_name, elem_alloca, DropTarget::HeapString)?;
            } else {
                self.register_owned_binding(&iter_name, elem_alloca, &element_ty)?;
            }
            self.take_element_flags(&element_flags, at, &iter_name)?;
        }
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
        let cur = self
            .builder
            .build_load(i64t, idx_alloca, "foreach.iv")?
            .into_int_value();
        let next = self
            .builder
            .build_int_add(cur, i64t.const_int(1, false), "foreach.next")?;
        self.builder.build_store(idx_alloca, next)?;
        self.builder.build_unconditional_branch(cond_bb)?;

        self.builder.position_at_end(exit_bb);
        self.unbind_loop_index(index_binding);

        // Restore any shadowed outer binding of the iterator name.
        match previous_var {
            Some(p) => {
                self.variables.insert(iter_name.clone(), p);
            }
            None => {
                self.variables.remove(&iter_name);
            }
        }
        match previous_var_type {
            Some(p) => {
                self.variable_types.insert(iter_name, p);
            }
            None => {
                self.variable_types.remove(&iter_name);
            }
        }

        Ok(())
    }

    /// Resolve the storage pointer to an array place plus its element type and length.
    ///
    /// An owned-array identifier uses its alloca directly; a borrow of an array
    /// (`&[T; N]`) evaluates the operand to the array's address; any other
    /// array-valued expression is materialised into a fresh temporary.
    pub(super) fn array_place_ptr(
        &mut self,
        object: &HirExpr,
        obj_ty: &Type,
    ) -> CodegenResult<(PointerValue<'ctx>, Type, usize)> {
        let (element_ty, size) = match obj_ty.referent() {
            Type::Array { element, size } => ((**element).clone(), *size),
            other => {
                return Err(CodegenError::InternalError(format!(
                    "array place expression is not an array: {:?}",
                    other
                )));
            }
        };

        // A borrow yields the array's address directly; an owned identifier uses its
        // alloca; any other owned array value is stored into a temporary first.
        if matches!(obj_ty, Type::Reference { .. }) {
            let ptr = self.codegen_expr(object)?.into_pointer_value();
            return Ok((ptr, element_ty, size));
        }

        if let Some(ptr) = self.held_place_ptr(object)? {
            return Ok((ptr, element_ty, size));
        }

        let val = self.codegen_expr(object)?;
        let tmp = self.entry_alloca(val.get_type(), "arr.tmp")?;
        self.builder.build_store(tmp, val)?;
        Ok((tmp, element_ty, size))
    }

    /// Compute the address of element `index` within an array at `base_ptr`, emitting
    /// a bounds guard (`index < size`, unsigned) that panics on violation;
    /// `offset` keys the panic diagnostic's source location.
    pub(crate) fn array_element_ptr(
        &mut self,
        base_ptr: PointerValue<'ctx>,
        elem_llvm: BasicTypeEnum<'ctx>,
        size: usize,
        index: &HirExpr,
        offset: usize,
    ) -> CodegenResult<PointerValue<'ctx>> {
        let i64t = self.context.i64_type();
        let idx_sem = Type::from_hir(&index.ty);
        let idx_val = self.codegen_expr(index)?.into_int_value();
        let idx64 = self.widen_index_to_i64(idx_val, &idx_sem)?;

        // Checked in every build, unlike integer overflow: wrapping gives an overflow a
        // defined result, and an index past the array has none. LLVM drops the guard
        // where it can prove the index in range. A negative signed index sign-extends to
        // a large unsigned value and so fails the `< size` test.
        let size_c = i64t.const_int(size as u64, false);
        let ok = self
            .builder
            .build_int_compare(IntPredicate::ULT, idx64, size_c, "arr.bounds")?;
        self.codegen_guard_or_panic(ok, "array index out of bounds", offset)?;

        let arr_llvm = elem_llvm.array_type(size as u32);
        // SAFETY: the guard above panics unless `idx64 < size`, so the GEP stays inside
        // the array.
        unsafe {
            self.builder
                .build_in_bounds_gep(
                    arr_llvm,
                    base_ptr,
                    &[i64t.const_zero(), idx64],
                    "arr.elem.ptr",
                )
                .map_err(CodegenError::from)
        }
    }

    /// Widen an integer index value to `i64` for GEP and the bounds compare, using
    /// zero-extension for unsigned index types and sign-extension for signed ones.
    pub(super) fn widen_index_to_i64(
        &self,
        idx: IntValue<'ctx>,
        idx_sem: &Type,
    ) -> CodegenResult<IntValue<'ctx>> {
        let i64t = self.context.i64_type();
        if idx.get_type().get_bit_width() >= 64 {
            return Ok(idx);
        }
        if idx_sem.is_unsigned_int() {
            self.builder
                .build_int_z_extend(idx, i64t, "idx.zext")
                .map_err(CodegenError::from)
        } else {
            self.builder
                .build_int_s_extend(idx, i64t, "idx.sext")
                .map_err(CodegenError::from)
        }
    }
}
