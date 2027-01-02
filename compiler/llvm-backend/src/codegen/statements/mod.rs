use loops::ForRangeHead;
use neuro_hir::{HirConst, HirExpr, HirExprKind, HirPlace, HirStmt, HirType};
use shared_types::Span;

use crate::errors::{CodegenError, CodegenResult};
use crate::types::{CollectionKind, Type};

use super::context::CodegenContext;

mod loops;
mod tensor_loop;

pub(crate) use loops::RANGE_STEP_NOT_POSITIVE;

impl<'ctx> CodegenContext<'ctx> {
    /// Generate code for a variable declaration statement.
    ///
    /// The HIR carries the binding's resolved type (`ty`), declared or inferred, so
    /// the alloca is created at that type and the initializer value is coerced to it
    /// (e.g. `val x: i64 = 42` emits an i64 alloca with the literal sign-extended).
    pub(crate) fn codegen_var_decl(
        &mut self,
        name: &str,
        ty: &HirType,
        init: Option<&HirExpr>,
    ) -> CodegenResult<()> {
        // A binding a store moves out of the block is built off the arena. A `PoolAware`
        // one stays registered with the block, which the checker holds to.
        let routed = self.pool_depth > 0
            && self.pool_routed.iter().any(|names| names.contains(name))
            && self.pool_registered_type(&Type::from_hir(ty)).is_none();
        let depth = match routed {
            true => std::mem::replace(&mut self.pool_depth, 0),
            false => self.pool_depth,
        };
        let init_val = init.map(|expr| self.codegen_expr(expr)).transpose();
        self.pool_depth = depth;
        let init_val = init_val?;

        if let Some(val) = init_val {
            let target_sem = Type::from_hir(ty);
            // `get_any_llvm_type` resolves struct types (which `map_type` rejects); the
            // coercion is a no-op for non-scalar/array values whose type already matches.
            let alloca_ty = self.get_any_llvm_type(&target_sem)?;
            let final_val = self.coerce_if_needed(val, alloca_ty, &target_sem)?;

            let pool_registered = self.pool_registered_type(&target_sem);
            // A binding the arena releases lives in its registration cell, one per
            // evaluation, so each iteration of a loop registers a value of its own.
            let (alloca, pool_flag) = match &pool_registered {
                Some(struct_name) => {
                    let (storage, flag) = self.pool_registration_slot(struct_name, alloca_ty)?;
                    (storage, Some(flag))
                }
                None => (self.entry_alloca(alloca_ty, name)?, None),
            };
            self.builder.build_store(alloca, final_val).map_err(|e| {
                CodegenError::LlvmError(format!("failed to store initial value: {}", e))
            })?;
            let moves_a_registration =
                init.is_some_and(|expr| self.moves_a_pool_registration(expr));

            // Binding a place into a new owner moves it (`val b = a`): clear the source's
            // drop flag so it is not also dropped. Then register the new binding.
            if let Some(expr) = init {
                self.mark_moved_for_drop(expr)?;
            }
            // Bound only now: until here the initializer's names still mean the bindings
            // it reads, so `val x = x` disowns the `x` it shadows rather than itself. The
            // nominal type recorded here lets later field and index assignments recover a
            // struct or array name. The shadowed entry goes into the enclosing scope's frame
            // so leaving the block restores it.
            let shadowed = self.bind_name(name, alloca, alloca_ty, target_sem.clone());
            if let Some(scope) = self.name_scopes.last_mut() {
                scope.push(shadowed);
            }
            // A binding the block declares dies with the arena, so a later store into it
            // may keep the bump path. Everything else a store can reach outlives the
            // block.
            self.note_pool_local(alloca);
            // A `PoolAware` binding inside a `pool` is released by the arena's sweep at
            // the block's brace instead of by its own scope, so it takes one path or the
            // other and never both.
            if let (Some(struct_name), Some(flag)) = (pool_registered, pool_flag) {
                self.bind_pool_registered(name, &struct_name, alloca, flag, !moves_a_registration)?;
            } else {
                self.register_owned_binding(name, alloca, &target_sem)?;
            }
        }

        Ok(())
    }

    /// Widen, truncate, or extend `val` to match `target_llvm` when the LLVM types
    /// differ (e.g. i32 literal into an i64 alloca).  A no-op when already equal.
    pub(crate) fn coerce_if_needed(
        &self,
        val: inkwell::values::BasicValueEnum<'ctx>,
        target_llvm: inkwell::types::BasicTypeEnum<'ctx>,
        target_sem: &crate::types::Type,
    ) -> CodegenResult<inkwell::values::BasicValueEnum<'ctx>> {
        use inkwell::types::BasicTypeEnum;
        use inkwell::values::BasicValueEnum;

        if val.get_type() == target_llvm {
            return Ok(val);
        }

        match (val, target_llvm) {
            (BasicValueEnum::IntValue(iv), BasicTypeEnum::IntType(it)) => {
                let from_w = iv.get_type().get_bit_width();
                let to_w = it.get_bit_width();
                if to_w > from_w {
                    if target_sem.is_unsigned_int() {
                        Ok(self.builder.build_int_z_extend(iv, it, "coerce")?.into())
                    } else {
                        Ok(self.builder.build_int_s_extend(iv, it, "coerce")?.into())
                    }
                } else {
                    Ok(self.builder.build_int_truncate(iv, it, "coerce")?.into())
                }
            }
            (BasicValueEnum::FloatValue(fv), BasicTypeEnum::FloatType(ft)) => {
                // Choose ext vs trunc by bit width so half-precision targets coerce
                // correctly; equal-width never reaches here (guarded above).
                if ft.get_bit_width() > fv.get_type().get_bit_width() {
                    Ok(self.builder.build_float_ext(fv, ft, "coerce")?.into())
                } else {
                    Ok(self.builder.build_float_trunc(fv, ft, "coerce")?.into())
                }
            }
            // Element-wise array coercion: rebuild an `[N x T]` aggregate at the
            // target element width so an untyped `[1, 2, 3]` literal (default i32) fits a
            // declared `[i64; N]`. Mirrors the scalar arms, applied per element.
            (BasicValueEnum::ArrayValue(av), BasicTypeEnum::ArrayType(at)) => {
                let crate::types::Type::Array { element, size } = target_sem else {
                    return Ok(av.into());
                };
                let elem_llvm = self.type_mapper.map_type(element)?;
                let mut agg = at.get_undef();
                for i in 0..*size as u32 {
                    let e = self.builder.build_extract_value(av, i, "arr.coerce.get")?;
                    let ce = self.coerce_if_needed(e, elem_llvm, element)?;
                    agg = self
                        .builder
                        .build_insert_value(agg, ce, i, "arr.coerce.set")?
                        .into_array_value();
                }
                Ok(agg.into())
            }
            _ => Ok(val),
        }
    }

    /// Generate code for an assignment statement.
    ///
    /// Order is load-bearing: the new value is evaluated first, because a reassignment
    /// may read the binding it overwrites; only then does the prior value lose its owner
    /// and get released.
    pub(crate) fn codegen_assignment(&mut self, name: &str, value: &HirExpr) -> CodegenResult<()> {
        let val = self.codegen_expr(value)?;

        // `p = p` changes no owner: the storage keeps the value it already held. Both
        // the release below and the move-marking would disown a value that is still
        // there, leaving the binding pointing at freed memory.
        let assigns_from_itself =
            matches!(&value.kind, HirExprKind::Variable(source) if source == name);
        let rearm = if assigns_from_itself {
            None
        } else {
            self.drop_reassigned_value(name)?
        };

        // The variable's alloca must already exist from its declaration.
        let var_ptr = *self
            .variables
            .get(name)
            .ok_or_else(|| CodegenError::UndefinedVariable(name.to_string()))?;

        self.builder.build_store(var_ptr, val).map_err(|e| {
            CodegenError::LlvmError(format!("failed to store value in assignment: {}", e))
        })?;

        // Assigning a place moves it into the target, so the source stops being an owner
        // and the target starts being one.
        if !assigns_from_itself {
            self.mark_moved_for_drop(value)?;
        }
        if let Some((flag_ptr, _)) = rearm {
            self.rearm_binding(flag_ptr, name)?;
        }

        Ok(())
    }

    /// Store `value` into the storage `place` names.
    ///
    /// One arm per place form rather than one address computation, because the
    /// indexable types do not share one: a `Vec` slot is behind a header, a slice slot
    /// behind a fat pointer, and a tensor slot behind a DLPack handle.
    pub(crate) fn codegen_place_store(
        &mut self,
        place: &HirPlace,
        value: &HirExpr,
        span: Span,
    ) -> CodegenResult<()> {
        match place {
            HirPlace::Var { name, .. } => self.codegen_assignment(name, value),
            HirPlace::Field { object, field, .. } => {
                self.codegen_field_assignment(object, field, value)
            }
            HirPlace::TupleIndex { object, index, ty } => {
                self.codegen_tuple_element_assignment(object, *index, ty, value)
            }
            HirPlace::Deref { pointer, .. } => self.codegen_deref_assignment(pointer, value),
            HirPlace::TensorIndex { object, axes, .. } => {
                self.codegen_tensor_index_assignment(object, axes, value, span.start)
            }
            HirPlace::Index { object, index, .. } => {
                let obj_ty = Type::from_hir(&object.ty);
                match obj_ty.referent() {
                    Type::Collection { .. } => {
                        self.codegen_vec_index_assignment(object, &obj_ty, index, value)
                    }
                    Type::Slice(_) => {
                        self.codegen_slice_index_assignment(object, &obj_ty, index, value)
                    }
                    _ => self.codegen_index_assignment(object, index, value),
                }
            }
        }
    }

    /// Generate code for `*pointer = value`, a store through a mutable reference.
    /// `pointer` evaluates to the referent's address; the value is stored there.
    pub(crate) fn codegen_deref_assignment(
        &mut self,
        pointer: &HirExpr,
        value: &HirExpr,
    ) -> CodegenResult<()> {
        let referent = Type::from_hir(&pointer.ty).referent().clone();
        // The value is evaluated before the place, as in every other place form.
        let val = self.codegen_expr(value)?;
        let mark = self.in_flight_mark();
        if self.is_fresh_value(value) || self.is_fresh_string(value) {
            self.hold_in_flight(val, &referent);
        }
        let ptr = self.codegen_expr(pointer)?.into_pointer_value();
        self.settle_in_flight(mark);
        self.drop_displaced_through_borrow(ptr, &referent)?;
        self.builder.build_store(ptr, val).map_err(|e| {
            CodegenError::LlvmError(format!("failed to store through reference: {}", e))
        })?;
        self.mark_moved_for_drop(value)?;
        Ok(())
    }

    /// Generate code for a return statement
    pub(crate) fn codegen_return(&mut self, value: Option<&HirExpr>) -> CodegenResult<()> {
        if let Some(expr) = value {
            let ret_val = self.codegen_expr(expr)?;
            // `return panic("x")`: evaluating the operand already terminated the block with
            // `unreachable`, so there is no value to return and no terminator slot left.
            if self.current_block_terminated() {
                return Ok(());
            }
            // Returning a place moves it out, so it must not be dropped; every other
            // live `Drop` binding in the function is destroyed before control leaves.
            self.mark_moved_for_drop(expr)?;
            self.emit_exit_through(0, holds_no_address(expr))?;
            self.builder
                .build_return(Some(&ret_val))
                .map_err(|e| CodegenError::LlvmError(format!("failed to build return: {}", e)))?;
        } else {
            self.emit_exit_through(0, true)?;
            self.builder.build_return(None).map_err(|e| {
                CodegenError::LlvmError(format!("failed to build void return: {}", e))
            })?;
        }
        Ok(())
    }

    /// Generate code for an if/else statement
    pub(crate) fn codegen_if(
        &mut self,
        condition: &HirExpr,
        then_block: &[HirStmt],
        else_if_blocks: &[(HirExpr, Vec<HirStmt>)],
        else_block: &Option<Vec<HirStmt>>,
    ) -> CodegenResult<()> {
        let cond_val = self.codegen_expr(condition)?;

        let parent_fn = self.current_function.ok_or_else(|| {
            CodegenError::InternalError("if statement outside function".to_string())
        })?;

        let then_bb = self.context.append_basic_block(parent_fn, "then");
        let else_bb = self.context.append_basic_block(parent_fn, "else");
        let merge_bb = self.context.append_basic_block(parent_fn, "ifcont");

        self.builder
            .build_conditional_branch(cond_val.into_int_value(), then_bb, else_bb)
            .map_err(|e| {
                CodegenError::LlvmError(format!("failed to build conditional branch: {}", e))
            })?;

        // Generate then block in its own drop scope so locals declared in the branch
        // are destroyed at the branch's end.
        self.builder.position_at_end(then_bb);
        self.push_drop_scope();
        for stmt in then_block {
            if self.current_block_terminated() {
                break;
            }
            self.codegen_stmt(stmt)?;
        }
        if !self.current_block_terminated() {
            self.emit_top_scope_drops()?;
        }
        self.pop_drop_scope();
        // Nested control flow can leave the builder in an inner merge block, not then_bb,
        // so test the block the builder occupies now.
        if let Some(current_bb) = self.builder.get_insert_block()
            && current_bb.get_terminator().is_none()
        {
            self.builder
                .build_unconditional_branch(merge_bb)
                .map_err(|e| CodegenError::LlvmError(format!("failed to build branch: {}", e)))?;
        }

        // Generate else-if and else blocks.
        // Each else-if arm is the condition of the next level: the remaining arms and
        // the final else become the recursive else_if/else_block so they remain mutually
        // exclusive with the current arm.
        self.builder.position_at_end(else_bb);
        if let Some(((elif_cond, elif_stmts), rest)) = else_if_blocks.split_first() {
            self.codegen_if(elif_cond, elif_stmts, rest, else_block)?;
        } else if let Some(else_stmts) = else_block {
            self.push_drop_scope();
            for stmt in else_stmts {
                if self.current_block_terminated() {
                    break;
                }
                self.codegen_stmt(stmt)?;
            }
            if !self.current_block_terminated() {
                self.emit_top_scope_drops()?;
            }
            self.pop_drop_scope();
        }
        // Test the current insert block here too, not the fixed else_bb.
        if let Some(current_bb) = self.builder.get_insert_block()
            && current_bb.get_terminator().is_none()
        {
            self.builder
                .build_unconditional_branch(merge_bb)
                .map_err(|e| CodegenError::LlvmError(format!("failed to build branch: {}", e)))?;
        }

        self.builder.position_at_end(merge_bb);

        Ok(())
    }

    /// Generate code for a statement
    pub(crate) fn codegen_stmt(&mut self, stmt: &HirStmt) -> CodegenResult<()> {
        // Statements following a divergent statement (a `panic`/`unreachable` builtin, or
        // a `return`/`break`/`continue`) are dead code: the current block already has a
        // terminator. Emitting into it would append instructions after a terminator and
        // fail LLVM verification, so skip them. LLVM drops the now-unreferenced code.
        if self.current_block_terminated() {
            return Ok(());
        }

        let mark = self.statement_temporaries.len();
        self.codegen_stmt_body(stmt)?;
        self.release_statement_temporaries(mark)
    }

    fn codegen_stmt_body(&mut self, stmt: &HirStmt) -> CodegenResult<()> {
        match stmt {
            HirStmt::VarDecl { name, ty, init, .. } => {
                self.codegen_var_decl(name, ty, init.as_ref())
            }
            HirStmt::Assign { place, value, span } => {
                self.store_outside_pool(place, |ctx| ctx.codegen_place_store(place, value, *span))
            }
            HirStmt::TensorCompoundAssign { .. } => Err(
                crate::codegen::expressions::computed_in_mlir("a tensor compound assignment"),
            ),
            HirStmt::Return { value, .. } => self.codegen_return(value.as_ref()),
            HirStmt::If {
                condition,
                then_block,
                else_if_blocks,
                else_block,
                ..
            } => self.codegen_if(condition, then_block, else_if_blocks, else_block),
            HirStmt::While {
                label,
                condition,
                body,
                ..
            } => self.codegen_while(label.as_deref(), condition, body),
            HirStmt::ForRange {
                label,
                index,
                iterator,
                start,
                end,
                inclusive,
                reversed,
                step,
                body,
                ..
            } => self.codegen_for_range(
                ForRangeHead {
                    label: label.as_deref(),
                    index: index.as_deref(),
                    iterator,
                    start,
                    end,
                    inclusive: *inclusive,
                    reversed: *reversed,
                    step: step.as_deref(),
                },
                body,
            ),
            HirStmt::ForEach {
                label,
                index,
                iterator,
                iterable,
                view,
                reversed,
                body,
                ..
            } => {
                let obj_ty = Type::from_hir(&iterable.ty);
                if matches!(
                    obj_ty.referent(),
                    Type::Collection {
                        kind: CollectionKind::HashMap | CollectionKind::BTreeMap,
                        ..
                    }
                ) {
                    return self.codegen_map_for_each(
                        label.as_deref(),
                        index.as_deref(),
                        iterator,
                        iterable,
                        *view,
                        body,
                    );
                }
                if matches!(obj_ty.referent(), Type::Collection { .. }) {
                    return self.codegen_vec_for_each(
                        label.as_deref(),
                        index.as_deref(),
                        iterator,
                        iterable,
                        *reversed,
                        body,
                    );
                }
                if matches!(obj_ty.referent(), Type::Tensor { .. }) {
                    return self.codegen_tensor_for_each(
                        label.as_deref(),
                        index.as_deref(),
                        iterator,
                        iterable,
                        body,
                    );
                }
                if matches!(obj_ty.referent(), Type::Slice(_)) {
                    return self.codegen_slice_for_each(
                        label.as_deref(),
                        index.as_deref(),
                        iterator,
                        iterable,
                        &obj_ty,
                        body,
                    );
                }
                self.codegen_for_each(
                    label.as_deref(),
                    index.as_deref(),
                    iterator,
                    iterable,
                    *reversed,
                    body,
                )
            }
            HirStmt::Break { label, value, .. } => {
                let target = self.lookup_loop_target(label.as_deref())?;
                let break_bb = target.break_bb;
                let break_slot = target.break_slot;
                let drop_depth = target.drop_scope_depth;

                // A value-carrying `break v` stores `v` into the loop's result
                // slot before exiting; semantic analysis guarantees the slot exists.
                if let Some(value_expr) = value {
                    let val = self.codegen_expr(value_expr)?;
                    if let Some(slot) = break_slot
                        && !self.current_block_terminated()
                    {
                        self.builder.build_store(slot, val)?;
                    }
                    // A broken-out place is moved out of the loop and must not be dropped.
                    self.mark_moved_for_drop(value_expr)?;
                }

                // Destroy every binding from here down to the loop's body scope before
                // leaving the loop.
                self.emit_exit_through(drop_depth, true)?;

                if let Some(current_bb) = self.builder.get_insert_block()
                    && current_bb.get_terminator().is_none()
                {
                    self.builder
                        .build_unconditional_branch(break_bb)
                        .map_err(|e| {
                            CodegenError::LlvmError(format!("failed to build break branch: {}", e))
                        })?;
                }

                Ok(())
            }
            HirStmt::Continue { label, .. } => {
                let target = self.lookup_loop_target(label.as_deref())?;
                let continue_bb = target.continue_bb;
                let drop_depth = target.drop_scope_depth;

                // Re-entering the loop ends this iteration's body scope, so its bindings
                // are destroyed before the back-edge.
                self.emit_exit_through(drop_depth, true)?;

                if let Some(current_bb) = self.builder.get_insert_block()
                    && current_bb.get_terminator().is_none()
                {
                    self.builder
                        .build_unconditional_branch(continue_bb)
                        .map_err(|e| {
                            CodegenError::LlvmError(format!(
                                "failed to build continue branch: {}",
                                e
                            ))
                        })?;
                }

                Ok(())
            }
            HirStmt::ValElse {
                scrutinee,
                test,
                bindings,
                else_binding,
                else_block,
                ..
            } => {
                self.codegen_val_else(scrutinee, test, bindings, else_binding.as_ref(), else_block)
            }

            HirStmt::Const {
                name, ty, value, ..
            } => {
                let declared_sem = Type::from_hir(ty);
                let val = self.codegen_const_expr_typed(value, &declared_sem)?;
                // Scoped like a binding: a body's constant must not outlive its block,
                // or it would answer for a same-named local of a later function.
                let shadowed = self.bind_const(name, val, declared_sem);
                if let Some(scope) = self.name_scopes.last_mut() {
                    scope.push(shadowed);
                }
                Ok(())
            }

            HirStmt::Expr(expr) => {
                // A call in statement position may return unit `()`; dispatch directly so
                // a void result is discarded rather than treated as a missing value.
                //
                // Nothing reads a statement's value, so a fresh owner it produced has no
                // consumer at all and is released here rather than at one.
                let value = if let HirExprKind::Call { callee, args } = &expr.kind {
                    self.codegen_call_dispatch(callee, args, &expr.span)?
                } else {
                    Some(self.codegen_expr(expr)?)
                };
                if let Some(value) = value {
                    self.drop_unbound_temporary(expr, value)?;
                    if !self.is_fresh_value(expr) {
                        self.release_string_temporary(expr, value)?;
                    }
                    self.drop_discarded_slot_value(expr, value)?;
                    // A tensor nothing binds is released here for the same reason.
                    if let (
                        HirType::Tensor { .. },
                        inkwell::values::BasicValueEnum::PointerValue(handle),
                    ) = (&expr.ty, value)
                    {
                        self.release_receiver_temporary(expr, handle)?;
                    }
                }
                Ok(())
            }
        }
    }

    /// Emit a module-level constant as an LLVM global constant and cache its value.
    pub(crate) fn codegen_global_const(&mut self, def: &HirConst) -> CodegenResult<()> {
        let declared_sem = Type::from_hir(&def.ty);
        let val = self.codegen_const_expr_typed(&def.value, &declared_sem)?;
        let llvm_ty = val.get_type();
        let global = self.module.add_global(llvm_ty, None, &def.name);
        global.set_initializer(&val);
        global.set_constant(true);
        global.set_linkage(inkwell::module::Linkage::Internal);

        // Cache the value directly so identifier resolution returns the constant without
        // emitting a load: consts are values, not memory locations.
        self.const_values.insert(def.name.clone(), val);
        Ok(())
    }
}

/// Whether the value `expr` builds holds no address, so no arena release can leave it
/// dangling: a scalar, or any variant construction whose payload fields are all scalars.
/// It applies to any returned variant, and outside a pool the answer changes nothing. Inside
/// one the checker lets a `return` carry only a scalar, so the variants that reach a pool
/// exit are `?` residuals (`None`, or an `Err` over a number).
fn holds_no_address(expr: &HirExpr) -> bool {
    match &expr.kind {
        HirExprKind::EnumConstruct { payload, .. } => {
            payload.iter().all(|field| outlives_arena(&field.ty))
        }
        _ => outlives_arena(&expr.ty),
    }
}

/// Whether a value of `ty` holds no address, so no arena release can leave it dangling.
fn outlives_arena(ty: &HirType) -> bool {
    matches!(
        ty,
        HirType::I8
            | HirType::I16
            | HirType::I32
            | HirType::I64
            | HirType::U8
            | HirType::U16
            | HirType::U32
            | HirType::U64
            | HirType::F16
            | HirType::BF16
            | HirType::F32
            | HirType::F64
            | HirType::Bool
            | HirType::Char
            | HirType::Void
    )
}
