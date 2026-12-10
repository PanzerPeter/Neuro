// Codegen for the `val PATTERN = value else |binding| { ... }` statement.
//
// The scrutinee is evaluated once into an alloca and tested; a hit falls through into
// the success block with the pattern's bindings materialized there, a miss enters the
// else block with its own binding in scope. The frontend has verified the else block
// diverges, so its tail is `unreachable` and the success block is the only path that
// reaches the statements after this one, which is exactly why those statements may
// use the bindings unconditionally.

use neuro_hir::{HirExpr, HirMatchBinding, HirMatchTest, HirStmt};

use crate::codegen::context::CodegenContext;
use crate::codegen::drops::{UNBOUND_TEMPORARY, is_fresh_value, is_pure_place};
use crate::codegen::expressions::matches::ArmOwnership;
use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;

/// The drop flags a statement cleared to take a place's value, each with what it held.
type Disowned<'ctx> = Vec<(
    inkwell::values::PointerValue<'ctx>,
    inkwell::values::IntValue<'ctx>,
)>;

impl<'ctx> CodegenContext<'ctx> {
    /// Lower a `val-else` statement, leaving the builder positioned in its success
    /// block with `bindings` live.
    pub(crate) fn codegen_val_else(
        &mut self,
        scrutinee: &HirExpr,
        test: &HirMatchTest,
        bindings: &[HirMatchBinding],
        else_binding: Option<&HirMatchBinding>,
        else_block: &[HirStmt],
    ) -> CodegenResult<()> {
        let parent_fn = self
            .current_function
            .ok_or_else(|| CodegenError::InternalError("val-else outside function".to_string()))?;

        let scrut_sem = Type::from_hir(&scrutinee.ty);
        let scrut_val = self.codegen_expr(scrutinee)?;
        let scrut_alloca = self.entry_alloca(scrut_val.get_type(), "valelse.scrut")?;
        self.builder.build_store(scrut_alloca, scrut_val)?;

        let else_bb = self.context.append_basic_block(parent_fn, "valelse.else");

        self.codegen_pattern_test(test, scrut_alloca, &scrut_sem, else_bb)?;
        let ok_bb = self.builder.get_insert_block().ok_or_else(|| {
            CodegenError::InternalError("val-else test left no block".to_string())
        })?;

        self.builder.position_at_end(else_bb);
        self.codegen_else_branch(
            else_binding,
            else_block,
            scrutinee,
            scrut_alloca,
            &scrut_sem,
        )?;

        self.builder.position_at_end(ok_bb);
        // Only a binding that owns something takes the value over, the checker's rule.
        let binds_owner = bindings
            .iter()
            .any(|binding| self.holds_owner(&Type::from_hir(&binding.ty)));
        let (ownership, disowned) = self.taken_ownership(scrutinee, &scrut_sem, binds_owner)?;
        // Deliberately not restored: these bindings belong to the enclosing block and
        // must stay visible to every statement after this one.
        let _ = self.bind_arm(bindings, scrut_alloca, &scrut_sem, ownership)?;
        // What the bindings leave of a value the statement took over is released here,
        // as a `match` arm releases it: a place it disowned, or a temporary.
        let owned = if !disowned.is_empty() {
            let mut all = self.context.bool_type().const_int(1, false);
            for (_, owned) in &disowned {
                all = self.builder.build_and(all, *owned, "valelse.owned.all")?;
            }
            Some(all)
        } else if !self.shares_on_copy(scrut_sem.referent())
            && is_fresh_value(scrutinee)
            && self.pool_depth == 0
        {
            Some(self.context.bool_type().const_int(1, false))
        } else {
            None
        };
        if let Some(owned) = owned {
            self.release_remainder(owned, scrut_alloca, &scrut_sem, test, bindings)?;
        }
        Ok(())
    }

    /// Emit the else branch in its own drop scope, with `else_binding` visible only
    /// inside it. The branch is known to diverge, so anything that still falls out of
    /// it is unreachable. A temporary scrutinee reaches this branch with no owner: its
    /// else binding takes the payload, and with none the scope destroys the whole value.
    fn codegen_else_branch(
        &mut self,
        else_binding: Option<&HirMatchBinding>,
        else_block: &[HirStmt],
        scrutinee: &HirExpr,
        scrut_alloca: inkwell::values::PointerValue<'ctx>,
        scrut_sem: &Type,
    ) -> CodegenResult<()> {
        let bound = match else_binding {
            Some(binding) => std::slice::from_ref(binding),
            None => &[],
        };
        let temporary = !is_pure_place(scrutinee);
        let (ownership, _) = self.taken_ownership(scrutinee, scrut_sem, else_binding.is_some())?;

        self.push_drop_scope();
        let saved = self.bind_arm(bound, scrut_alloca, scrut_sem, ownership)?;
        if temporary && else_binding.is_none() {
            self.register_owned_binding(UNBOUND_TEMPORARY, scrut_alloca, scrut_sem)?;
        }
        for stmt in else_block {
            if self.current_block_terminated() {
                break;
            }
            self.codegen_stmt(stmt)?;
        }
        self.pop_drop_scope();

        if !self.current_block_terminated() {
            self.builder.build_unreachable()?;
        }

        self.restore_bindings(saved);
        Ok(())
    }

    /// Who owns what the bindings on the current path take out of the scrutinee. A
    /// temporary has no other owner left. A place is moved by the statement, so when
    /// a binding owns something it gives up what it holds, as a `match` scrutinee does;
    /// otherwise its scope still releases the payload once the binding has moved it on.
    /// A value whose only owners are function values is copied, and the bindings take
    /// counts of their own. Also returns the drop flags it cleared, each with what it held.
    fn taken_ownership(
        &mut self,
        scrutinee: &HirExpr,
        scrut_sem: &Type,
        binds: bool,
    ) -> CodegenResult<(ArmOwnership, Disowned<'ctx>)> {
        if !is_pure_place(scrutinee) {
            return Ok((ArmOwnership::Arm { shares: false }, Vec::new()));
        }
        let disowned = if binds && !self.shares_on_copy(scrut_sem.referent()) {
            self.mark_held_moved_for_drop(scrutinee)?
        } else {
            Vec::new()
        };
        let shares = disowned.is_empty();
        Ok((ArmOwnership::Arm { shares }, disowned))
    }
}
