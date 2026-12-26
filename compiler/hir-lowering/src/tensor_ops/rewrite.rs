// Rewriting the function being outlined from: walking its statements, places and
// expressions so every tensor operation in them becomes a call.

use super::Outliner;
use neuro_hir::{HirExpr, HirExprKind, HirInterpPart, HirPlace, HirStmt, HirTensorAxis};

impl Outliner {
    pub(super) fn rewrite_stmts(&mut self, stmts: &mut [HirStmt]) {
        for stmt in stmts {
            self.rewrite_stmt(stmt);
        }
    }

    pub(super) fn rewrite_stmt(&mut self, stmt: &mut HirStmt) {
        match stmt {
            HirStmt::VarDecl { init, .. } => self.rewrite_optional(init.as_mut()),
            HirStmt::Assign { place, value, .. } => {
                self.rewrite(value);
                self.rewrite_place(place);
            }
            HirStmt::TensorCompoundAssign {
                place,
                op,
                value,
                ty,
                span,
            } => {
                self.rewrite(value);
                self.rewrite_place(place);
                if let Some(call) = self.outline_compound(place, *op, value, ty, *span) {
                    *stmt = HirStmt::Expr(call);
                }
            }
            HirStmt::Return { value, .. } | HirStmt::Break { value, .. } => {
                self.rewrite_optional(value.as_mut())
            }
            HirStmt::If {
                condition,
                then_block,
                else_if_blocks,
                else_block,
                ..
            } => self.rewrite_if(condition, then_block, else_if_blocks, else_block),
            HirStmt::While {
                condition, body, ..
            } => {
                self.rewrite(condition);
                self.rewrite_stmts(body);
            }
            HirStmt::ForRange {
                start,
                end,
                step,
                body,
                ..
            } => {
                self.rewrite(start);
                self.rewrite(end);
                if let Some(step) = step {
                    self.rewrite(step);
                }
                self.rewrite_stmts(body);
            }
            HirStmt::ForEach { iterable, body, .. } => {
                self.rewrite(iterable);
                self.rewrite_stmts(body);
            }
            HirStmt::ValElse {
                scrutinee,
                else_block,
                ..
            } => {
                self.rewrite(scrutinee);
                self.rewrite_stmts(else_block);
            }
            HirStmt::Const { value, .. } | HirStmt::Expr(value) => self.rewrite(value),
            HirStmt::Continue { .. } => {}
        }
    }

    pub(super) fn rewrite_place(&mut self, place: &mut HirPlace) {
        match place {
            HirPlace::Var { .. } => {}
            HirPlace::Field { object, .. } | HirPlace::TupleIndex { object, .. } => {
                self.rewrite(object)
            }
            HirPlace::Index { object, index, .. } => {
                self.rewrite(object);
                self.rewrite(index);
            }
            HirPlace::TensorIndex { object, axes, .. } => {
                self.rewrite(object);
                self.rewrite_axes(axes);
            }
            HirPlace::Deref { pointer, .. } => self.rewrite(pointer),
        }
    }

    pub(super) fn rewrite_axes(&mut self, axes: &mut [HirTensorAxis]) {
        for axis in axes {
            if let HirTensorAxis::Position(position) | HirTensorAxis::Flat(position) = axis {
                self.rewrite(position);
            }
        }
    }

    pub(super) fn rewrite_optional(&mut self, expr: Option<&mut HirExpr>) {
        if let Some(expr) = expr {
            self.rewrite(expr);
        }
    }

    pub(super) fn rewrite_if(
        &mut self,
        condition: &mut HirExpr,
        then_block: &mut [HirStmt],
        else_if_blocks: &mut [(HirExpr, Vec<HirStmt>)],
        else_block: &mut Option<Vec<HirStmt>>,
    ) {
        self.rewrite(condition);
        self.rewrite_stmts(then_block);
        for (condition, block) in else_if_blocks {
            self.rewrite(condition);
            self.rewrite_stmts(block);
        }
        if let Some(block) = else_block {
            self.rewrite_stmts(block);
        }
    }

    /// Outline `expr` if it is an operation a GPU can run, and otherwise every such
    /// operation under it.
    pub(super) fn rewrite(&mut self, expr: &mut HirExpr) {
        if self.outline_operation(expr) {
            return;
        }
        match &mut expr.kind {
            HirExprKind::Literal(_)
            | HirExprKind::Variable(_)
            | HirExprKind::Path { .. }
            | HirExprKind::GridPosition { .. }
            | HirExprKind::CollectionNew { capacity: None }
            | HirExprKind::Closure { .. } => {}
            HirExprKind::TensorSquare { dims, .. } => self.rewrite_all(dims),
            HirExprKind::TensorExtent { tensor, .. } => self.rewrite(tensor),
            HirExprKind::CollectionNew {
                capacity: Some(capacity),
            } => self.rewrite(capacity),
            HirExprKind::Binary { left, right, .. } => {
                self.rewrite(left);
                self.rewrite(right);
            }
            HirExprKind::Unary { operand, .. }
            | HirExprKind::Reference { operand, .. }
            | HirExprKind::Deref { operand }
            | HirExprKind::FieldAccess {
                object: operand, ..
            }
            | HirExprKind::TupleIndex {
                object: operand, ..
            }
            | HirExprKind::NewtypeAccess { object: operand }
            | HirExprKind::Cast { value: operand }
            | HirExprKind::DynCoerce { value: operand }
            | HirExprKind::SliceCoerce { value: operand }
            | HirExprKind::NewtypeConstruct { value: operand, .. }
            | HirExprKind::ArrayRest { array: operand, .. }
            | HirExprKind::TensorShapeCast {
                receiver: operand, ..
            }
            | HirExprKind::TensorDetach { receiver: operand }
            | HirExprKind::TensorReduce {
                receiver: operand, ..
            }
            | HirExprKind::TensorSort {
                receiver: operand, ..
            } => self.rewrite(operand),
            HirExprKind::Call { callee, args } => {
                self.rewrite(callee);
                self.rewrite_all(args);
            }
            HirExprKind::StructLiteral { fields, base, .. } => {
                for field in fields {
                    self.rewrite(&mut field.value);
                }
                self.rewrite_optional(base.as_deref_mut());
            }
            HirExprKind::If {
                condition,
                then_block,
                else_if_blocks,
                else_block,
            } => self.rewrite_if(condition, then_block, else_if_blocks, else_block),
            HirExprKind::Block { stmts }
            | HirExprKind::Unsafe { stmts }
            | HirExprKind::Pool { stmts, .. }
            | HirExprKind::Loop { body: stmts, .. }
            | HirExprKind::KernelPartition { body: stmts, .. } => self.rewrite_stmts(stmts),
            HirExprKind::Range { start, end, .. } => {
                self.rewrite(start);
                self.rewrite(end);
            }
            HirExprKind::ArrayLiteral { elements }
            | HirExprKind::TensorLiteral { elements }
            | HirExprKind::TupleLiteral { elements }
            | HirExprKind::EnumConstruct {
                payload: elements, ..
            }
            | HirExprKind::TensorEinsum {
                operands: elements, ..
            }
            | HirExprKind::TensorJoin {
                parts: elements, ..
            } => self.rewrite_all(elements),
            HirExprKind::TensorGather {
                object, indices, ..
            } => {
                self.rewrite(object);
                self.rewrite(indices);
            }
            HirExprKind::TensorRandom {
                rng,
                first,
                second,
                dims,
                ..
            } => {
                self.rewrite(rng);
                self.rewrite(first);
                self.rewrite(second);
                self.rewrite_all(dims);
            }
            HirExprKind::TensorFill { value, dims } => {
                self.rewrite(value);
                self.rewrite_all(dims);
            }
            HirExprKind::TensorSelect {
                mask,
                on_true,
                on_false,
            } => {
                self.rewrite(mask);
                self.rewrite(on_true);
                self.rewrite(on_false);
            }
            HirExprKind::Index { object, index } => {
                self.rewrite(object);
                self.rewrite(index);
            }
            HirExprKind::TensorIndex { object, axes } => {
                self.rewrite(object);
                self.rewrite_axes(axes);
            }
            HirExprKind::TensorApply {
                receiver,
                operand,
                callee,
                ..
            } => {
                self.rewrite(receiver);
                self.rewrite_optional(operand.as_deref_mut());
                self.rewrite(callee);
            }
            HirExprKind::Math { operand, args, .. } => {
                self.rewrite(operand);
                self.rewrite_all(args);
            }
            HirExprKind::Match { scrutinee, arms } => {
                self.rewrite(scrutinee);
                for arm in arms {
                    self.rewrite_optional(arm.guard.as_mut());
                    self.rewrite(&mut arm.body);
                }
            }
            HirExprKind::InterpString { parts } => {
                for part in parts {
                    if let HirInterpPart::Formatted { expr, .. } = part {
                        self.rewrite(expr);
                    }
                }
            }
        }
    }

    pub(super) fn rewrite_all(&mut self, exprs: &mut [HirExpr]) {
        for expr in exprs {
            self.rewrite(expr);
        }
    }
}
