// Codegen for expressions: Expression-position control flow (if-expressions, block expressions).

use inkwell::basic_block::BasicBlock;
use inkwell::values::*;
use neuro_hir::{HirExpr, HirStmt, HirType};
use std::collections::HashSet;

use crate::codegen::context::CodegenContext;
use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;

impl<'ctx> CodegenContext<'ctx> {
    /// Codegen a value-producing if-expression using an alloca result slot.
    ///
    /// `result_ty` is the if-expression's resolved type, `expr.ty` for a value
    /// position `if`, or the function return type when a tail `if` is the implicit
    /// return. `Void` selects the statement form (no result slot).
    pub(crate) fn codegen_if_expr(
        &mut self,
        condition: &HirExpr,
        then_block: &[HirStmt],
        else_if_blocks: &[(HirExpr, Vec<HirStmt>)],
        else_block: &Option<Vec<HirStmt>>,
        result_ty: &Type,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let result_ty = result_ty.clone();

        if matches!(result_ty, Type::Void) {
            self.codegen_if(condition, then_block, else_if_blocks, else_block)?;
            return Ok(self.context.i32_type().const_int(0, false).into());
        }

        let parent_fn = self.current_function.ok_or_else(|| {
            CodegenError::InternalError("if-expression outside function".to_string())
        })?;

        let llvm_result_ty = self.get_any_llvm_type(&result_ty)?;
        let result_alloca = self.entry_alloca(llvm_result_ty, "ifexpr.result")?;

        let cond_val = self.codegen_expr(condition)?.into_int_value();
        let then_bb = self.context.append_basic_block(parent_fn, "ifexpr.then");
        let else_bb = self.context.append_basic_block(parent_fn, "ifexpr.else");
        let merge_bb = self.context.append_basic_block(parent_fn, "ifexpr.merge");

        self.builder
            .build_conditional_branch(cond_val, then_bb, else_bb)?;

        self.builder.position_at_end(then_bb);
        self.codegen_arm_into_alloca(then_block, result_alloca)?;
        if !self.current_block_terminated() {
            self.builder.build_unconditional_branch(merge_bb)?;
        }

        self.builder.position_at_end(else_bb);
        self.codegen_if_expr_else_arm(else_if_blocks, else_block, result_alloca, merge_bb)?;

        self.builder.position_at_end(merge_bb);
        self.builder
            .build_load(llvm_result_ty, result_alloca, "ifexpr.val")
            .map_err(CodegenError::from)
    }

    /// Recursively emit the else/elif arm of an if-expression, storing the result into `alloca`.
    fn codegen_if_expr_else_arm(
        &mut self,
        else_if_blocks: &[(HirExpr, Vec<HirStmt>)],
        else_block: &Option<Vec<HirStmt>>,
        alloca: PointerValue<'ctx>,
        merge_bb: BasicBlock<'ctx>,
    ) -> CodegenResult<()> {
        if let Some(((elif_cond, elif_stmts), rest)) = else_if_blocks.split_first() {
            let parent_fn = self
                .current_function
                .ok_or_else(|| CodegenError::InternalError("elif outside function".to_string()))?;
            let elif_cond_val = self.codegen_expr(elif_cond)?.into_int_value();
            let elif_then_bb = self
                .context
                .append_basic_block(parent_fn, "ifexpr.elif.then");
            let elif_else_bb = self
                .context
                .append_basic_block(parent_fn, "ifexpr.elif.else");

            self.builder
                .build_conditional_branch(elif_cond_val, elif_then_bb, elif_else_bb)?;

            self.builder.position_at_end(elif_then_bb);
            self.codegen_arm_into_alloca(elif_stmts, alloca)?;
            if !self.current_block_terminated() {
                self.builder.build_unconditional_branch(merge_bb)?;
            }

            self.builder.position_at_end(elif_else_bb);
            self.codegen_if_expr_else_arm(rest, else_block, alloca, merge_bb)?;
        } else if let Some(else_stmts) = else_block {
            self.codegen_arm_into_alloca(else_stmts, alloca)?;
            if !self.current_block_terminated() {
                self.builder.build_unconditional_branch(merge_bb)?;
            }
        } else {
            self.builder.build_unconditional_branch(merge_bb)?;
        }
        Ok(())
    }

    /// Codegen all stmts in an arm; store the last `Stmt::Expr`'s value into `alloca`.
    ///
    /// The arm is its own drop scope: locals declared in it are destroyed before
    /// control reaches the merge block, while a yielded place escapes (its drop flag
    /// is cleared as a move).
    fn codegen_arm_into_alloca(
        &mut self,
        stmts: &[HirStmt],
        alloca: PointerValue<'ctx>,
    ) -> CodegenResult<()> {
        self.push_drop_scope();
        let Some((last, init)) = stmts.split_last() else {
            self.pop_drop_scope();
            return Ok(());
        };
        for stmt in init {
            if self.current_block_terminated() {
                break;
            }
            self.codegen_stmt(stmt)?;
        }
        if !self.current_block_terminated() {
            if let HirStmt::Expr(expr) = last {
                let val = self.codegen_expr(expr)?;
                // A diverging arm value (e.g. `else { panic("x") }`) terminates the block
                // with `unreachable`; there is no result to store and the caller skips merge.
                if !self.current_block_terminated() {
                    self.mark_moved_for_drop(expr)?;
                    self.builder.build_store(alloca, val)?;
                }
            } else {
                self.codegen_stmt(last)?;
            }
        }
        if !self.current_block_terminated() {
            self.emit_top_scope_drops()?;
        }
        self.pop_drop_scope();
        Ok(())
    }

    /// Emit a `pool { }` block: take the arena mark, emit the body with allocations
    /// routed to the bump path, sweep the `PoolAware` instances the body registered in
    /// reverse order, then restore the mark, which releases everything the body
    /// allocated at once.
    ///
    /// A body that cannot fall through (a panic) leaves the block terminated and needs
    /// no restore: the process is on its way out, and the arena dies with it.
    ///
    /// In a program that runs any body on a device, the current device's arena is marked
    /// and restored alongside the host one, after the sweep, once the LIFO walk is done.
    /// Between calls the current device is GPU 0; a call on another GPU restores that
    /// GPU's arena itself before it returns.
    pub(crate) fn codegen_pool_expr(
        &mut self,
        stmts: &[HirStmt],
        routed: &[String],
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let mark = self.emit_arena_mark()?;
        let device_mark = match self.body_memory {
            crate::BodyMemory::Host => None,
            crate::BodyMemory::Device => Some(self.mark_device_arena()?),
        };
        // Nothing can register unless the program implements the trait somewhere, and a
        // block with no registrations must keep costing exactly one store to leave.
        let registered = match self.pool_aware_types.is_empty() {
            true => None,
            false => Some(self.emit_pool_head()?),
        };
        let exit = crate::codegen::context::PoolExit {
            scope: self.drop_scopes.len(),
            function: self.emitting_function(),
            mark,
            device_mark,
            registered,
        };
        self.pool_depth += 1;
        self.pool_marks.push(mark);
        self.pool_locals.push(HashSet::new());
        self.pool_routed.push(routed.iter().cloned().collect());
        self.pool_exits.push(exit);
        // The pool's tail stays a yielded value: its arena is released below, and a value
        // the tail built there is reclaimed with it rather than by a drop. A `PoolAware`
        // one still joins the release list, as a temporary statement does.
        let mut result = self.codegen_block_expr(stmts, true);
        if let (Ok(value), Some(HirStmt::Expr(tail))) = (&result, stmts.last())
            && !self.current_block_terminated()
            && self.is_fresh_value(tail)
            && let Err(error) = self.register_pool_temporary(&Type::from_hir(&tail.ty), *value)
        {
            result = Err(error);
        }
        let _ = self.pool_exits.pop();
        let _ = self.pool_locals.pop();
        let _ = self.pool_routed.pop();
        let _ = self.pool_marks.pop();
        self.pool_depth -= 1;
        result?;
        if !self.current_block_terminated() {
            self.emit_pool_exit(&exit)?;
        }
        Ok(self.context.i32_type().const_int(0, false).into())
    }

    /// Leave a pool region: every `PoolAware` instance the block registered is released
    /// in reverse registration order, and only then does the mark restore reclaim the
    /// memory they were living in.
    pub(crate) fn emit_pool_exit(
        &mut self,
        exit: &crate::codegen::context::PoolExit<'ctx>,
    ) -> CodegenResult<()> {
        if let Some(registered) = exit.registered {
            self.emit_pool_sweep(registered)?;
        }
        self.emit_arena_release(exit.mark)?;
        if let Some(device_mark) = exit.device_mark {
            self.restore_device_arena(device_mark)?;
        }
        Ok(())
    }

    /// Codegen a block expression: run stmts, return the last `Stmt::Expr`'s value.
    ///
    /// `yields` is false for a `void` block: nothing reads its tail, so the tail is emitted
    /// as a statement and a value it computes is released like any other discarded one.
    pub(crate) fn codegen_block_expr(
        &mut self,
        stmts: &[HirStmt],
        yields: bool,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        self.push_drop_scope();
        let Some((last, init)) = stmts.split_last() else {
            self.pop_drop_scope();
            return Ok(self.context.i32_type().const_int(0, false).into());
        };
        for stmt in init {
            if self.current_block_terminated() {
                break;
            }
            self.codegen_stmt(stmt)?;
        }
        // A `void`-typed tail is not a value: a block ending in a call to a unit function
        // yields unit, and asking `codegen_expr` for its value would fail. It is emitted
        // as an ordinary statement instead, like any other non-expression tail.
        let value_tail = match last {
            HirStmt::Expr(expr) => yields && !matches!(expr.ty, HirType::Void),
            _ => false,
        };
        let result = if let (true, HirStmt::Expr(expr)) = (value_tail, last) {
            let val = self.codegen_expr(expr)?;
            // The yielded place escapes the block, so it is moved out, not dropped here.
            self.mark_moved_for_drop(expr)?;
            val
        } else {
            if !self.current_block_terminated() {
                self.codegen_stmt(last)?;
            }
            self.context.i32_type().const_int(0, false).into()
        };
        if !self.current_block_terminated() {
            self.emit_top_scope_drops()?;
        }
        self.pop_drop_scope();
        Ok(result)
    }
}
