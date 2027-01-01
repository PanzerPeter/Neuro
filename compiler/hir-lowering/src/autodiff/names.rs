//! Which bindings a statement list reads from outside itself, and renaming one.
//!
//! A derivative's reverse pass is emitted before its forward pass, and the names this finds
//! in it are what the forward pass has to keep: no adjoint rule states what it reads.

use std::collections::HashSet;

use neuro_hir::{
    HirExpr, HirExprKind, HirInterpPart, HirMatchArm, HirPlace, HirStmt, HirTensorAxis,
};

/// The names a statement list reads and does not bind.
#[derive(Default)]
pub(super) struct Reads {
    pub(super) names: HashSet<String>,
    /// Those a closure captures. A lifted body reads its captures by name, so none of these
    /// can be renamed where the closure is written.
    pub(super) captured: HashSet<String>,
}

impl Reads {
    pub(super) fn of(stmts: &mut [HirStmt]) -> Self {
        let mut reads = Self::default();
        let mut walk = Walk {
            scopes: Vec::new(),
            visit: &mut |name, captured| {
                if captured {
                    let _ = reads.captured.insert(name.clone());
                }
                let _ = reads.names.insert(name.clone());
            },
        };
        walk.block(stmts);
        reads
    }

    /// Add what the expression `expr` reads.
    pub(super) fn add(&mut self, expr: &HirExpr) {
        let mut stmts = [HirStmt::Expr(expr.clone())];
        self.extend(Self::of(&mut stmts));
    }

    pub(super) fn extend(&mut self, more: Self) {
        self.names.extend(more.names);
        self.captured.extend(more.captured);
    }
}

/// Make every read of `from` in `stmts` a read of `to`, a binding of the same type.
pub(super) fn rename(stmts: &mut [HirStmt], from: &str, to: &str) {
    let mut walk = Walk {
        scopes: Vec::new(),
        visit: &mut |name, _| {
            if name == from {
                *name = to.to_string();
            }
        },
    };
    walk.block(stmts);
}

struct Walk<'v> {
    /// The names each open block has bound so far, innermost last.
    scopes: Vec<HashSet<String>>,
    /// Called with each name read from outside, and whether a closure captures it.
    visit: &'v mut dyn FnMut(&mut String, bool),
}

impl Walk<'_> {
    fn read(&mut self, name: &mut String, captured: bool) {
        if !self.scopes.iter().any(|scope| scope.contains(name)) {
            (self.visit)(name, captured);
        }
    }

    fn bind(&mut self, name: &str) {
        if let Some(scope) = self.scopes.last_mut() {
            let _ = scope.insert(name.to_string());
        }
    }

    fn block(&mut self, stmts: &mut [HirStmt]) {
        self.block_with(&[], stmts);
    }

    fn block_with(&mut self, bound: &[&str], stmts: &mut [HirStmt]) {
        self.scopes.push(HashSet::new());
        for name in bound {
            self.bind(name);
        }
        for stmt in stmts {
            self.stmt(stmt);
        }
        let _ = self.scopes.pop();
    }

    fn stmt(&mut self, stmt: &mut HirStmt) {
        match stmt {
            HirStmt::VarDecl { name, init, .. } => {
                if let Some(init) = init {
                    self.expr(init);
                }
                self.bind(name);
            }
            HirStmt::Const { name, value, .. } => {
                self.expr(value);
                self.bind(name);
            }
            HirStmt::Assign { place, value, .. }
            | HirStmt::TensorCompoundAssign { place, value, .. } => {
                self.place(place);
                self.expr(value);
            }
            HirStmt::Return { value, .. } | HirStmt::Break { value, .. } => {
                if let Some(value) = value {
                    self.expr(value);
                }
            }
            HirStmt::Continue { .. } => {}
            HirStmt::If {
                condition,
                then_block,
                else_if_blocks,
                else_block,
                ..
            } => self.branches(condition, then_block, else_if_blocks, else_block),
            HirStmt::While {
                condition, body, ..
            } => {
                self.expr(condition);
                self.block(body);
            }
            HirStmt::ForRange {
                index,
                iterator,
                start,
                end,
                step,
                body,
                ..
            } => {
                self.expr(start);
                self.expr(end);
                if let Some(step) = step {
                    self.expr(step);
                }
                let mut bound = vec![iterator.as_str()];
                bound.extend(index.as_deref());
                self.block_with(&bound, body);
            }
            HirStmt::ForEach {
                index,
                iterator,
                iterable,
                body,
                ..
            } => {
                self.expr(iterable);
                let mut bound = vec![iterator.as_str()];
                bound.extend(index.as_deref());
                self.block_with(&bound, body);
            }
            HirStmt::ValElse {
                scrutinee,
                bindings,
                else_binding,
                else_block,
                ..
            } => {
                self.expr(scrutinee);
                let bound: Vec<&str> = else_binding.iter().map(|b| b.name.as_str()).collect();
                self.block_with(&bound, else_block);
                for binding in bindings {
                    self.bind(&binding.name);
                }
            }
            HirStmt::Expr(expr) => self.expr(expr),
        }
    }

    fn branches(
        &mut self,
        condition: &mut HirExpr,
        then_block: &mut [HirStmt],
        else_ifs: &mut [(HirExpr, Vec<HirStmt>)],
        otherwise: &mut Option<Vec<HirStmt>>,
    ) {
        self.expr(condition);
        self.block(then_block);
        for (condition, block) in else_ifs {
            self.expr(condition);
            self.block(block);
        }
        if let Some(block) = otherwise {
            self.block(block);
        }
    }

    fn place(&mut self, place: &mut HirPlace) {
        match place {
            HirPlace::Var { name, .. } => self.read(name, false),
            HirPlace::Field { object, .. } | HirPlace::TupleIndex { object, .. } => {
                self.expr(object);
            }
            HirPlace::Index { object, index, .. } => {
                self.expr(object);
                self.expr(index);
            }
            HirPlace::TensorIndex { object, axes, .. } => {
                self.expr(object);
                self.axes(axes);
            }
            HirPlace::Deref { pointer, .. } => self.expr(pointer),
        }
    }

    fn axes(&mut self, axes: &mut [HirTensorAxis]) {
        for axis in axes {
            if let HirTensorAxis::Position(position) | HirTensorAxis::Flat(position) = axis {
                self.expr(position);
            }
        }
    }

    fn all(&mut self, exprs: &mut [HirExpr]) {
        for expr in exprs {
            self.expr(expr);
        }
    }

    fn arm(&mut self, arm: &mut HirMatchArm) {
        self.scopes.push(HashSet::new());
        for binding in &arm.bindings {
            self.bind(&binding.name);
        }
        if let Some(guard) = &mut arm.guard {
            self.expr(guard);
        }
        self.expr(&mut arm.body);
        let _ = self.scopes.pop();
    }

    fn expr(&mut self, expr: &mut HirExpr) {
        match &mut expr.kind {
            HirExprKind::Variable(name) => self.read(name, false),
            HirExprKind::Closure { name, captures } => {
                // The lifted function is read by name like one that is called.
                self.read(name, false);
                for capture in captures {
                    self.read(&mut capture.name, true);
                }
            }
            HirExprKind::Literal(_)
            | HirExprKind::Path { .. }
            | HirExprKind::GridPosition { .. } => {}
            HirExprKind::Binary { left, right, .. } => {
                self.expr(left);
                self.expr(right);
            }
            HirExprKind::Unary { operand, .. }
            | HirExprKind::Reference { operand, .. }
            | HirExprKind::Deref { operand } => self.expr(operand),
            HirExprKind::Call { callee, args } => {
                self.expr(callee);
                self.all(args);
            }
            HirExprKind::StructLiteral { fields, base, .. } => {
                for field in fields {
                    self.expr(&mut field.value);
                }
                if let Some(base) = base {
                    self.expr(base);
                }
            }
            HirExprKind::FieldAccess { object, .. }
            | HirExprKind::TupleIndex { object, .. }
            | HirExprKind::NewtypeAccess { object } => self.expr(object),
            HirExprKind::Cast { value }
            | HirExprKind::DynCoerce { value }
            | HirExprKind::SliceCoerce { value }
            | HirExprKind::NewtypeConstruct { value, .. } => self.expr(value),
            HirExprKind::If {
                condition,
                then_block,
                else_if_blocks,
                else_block,
            } => self.branches(condition, then_block, else_if_blocks, else_block),
            HirExprKind::Block { stmts }
            | HirExprKind::Unsafe { stmts }
            | HirExprKind::Pool { stmts, .. } => self.block(stmts),
            HirExprKind::Loop { body, .. } => self.block(body),
            HirExprKind::KernelPartition {
                out,
                base,
                slice,
                body,
            } => {
                self.expr(out);
                self.block_with(&[base.as_str(), slice.as_str()], body);
            }
            HirExprKind::Range { start, end, .. } => {
                self.expr(start);
                self.expr(end);
            }
            HirExprKind::ArrayLiteral { elements }
            | HirExprKind::TensorLiteral { elements }
            | HirExprKind::TupleLiteral { elements }
            | HirExprKind::EnumConstruct {
                payload: elements, ..
            }
            | HirExprKind::TensorJoin {
                parts: elements, ..
            }
            | HirExprKind::TensorEinsum {
                operands: elements, ..
            }
            | HirExprKind::TensorSquare { dims: elements, .. } => self.all(elements),
            HirExprKind::TensorFill { value, dims } => {
                self.expr(value);
                self.all(dims);
            }
            HirExprKind::TensorRandom {
                rng,
                first,
                second,
                dims,
                ..
            } => {
                self.expr(rng);
                self.expr(first);
                self.expr(second);
                self.all(dims);
            }
            HirExprKind::TensorExtent { tensor, .. } => self.expr(tensor),
            HirExprKind::Index { object, index } => {
                self.expr(object);
                self.expr(index);
            }
            HirExprKind::TensorIndex { object, axes } => {
                self.expr(object);
                self.axes(axes);
            }
            HirExprKind::TensorShapeCast { receiver, .. }
            | HirExprKind::TensorDetach { receiver }
            | HirExprKind::TensorReduce { receiver, .. }
            | HirExprKind::TensorSort { receiver, .. } => self.expr(receiver),
            HirExprKind::TensorApply {
                receiver,
                operand,
                callee,
                ..
            } => {
                self.expr(receiver);
                if let Some(operand) = operand {
                    self.expr(operand);
                }
                self.expr(callee);
            }
            HirExprKind::TensorGather {
                object, indices, ..
            } => {
                self.expr(object);
                self.expr(indices);
            }
            HirExprKind::TensorSelect {
                mask,
                on_true,
                on_false,
            } => {
                self.expr(mask);
                self.expr(on_true);
                self.expr(on_false);
            }
            HirExprKind::Math { operand, args, .. } => {
                self.expr(operand);
                self.all(args);
            }
            HirExprKind::ArrayRest { array, .. } => self.expr(array),
            HirExprKind::Match { scrutinee, arms } => {
                self.expr(scrutinee);
                for arm in arms {
                    self.arm(arm);
                }
            }
            HirExprKind::CollectionNew { capacity } => {
                if let Some(capacity) = capacity {
                    self.expr(capacity);
                }
            }
            HirExprKind::InterpString { parts } => {
                for part in parts {
                    if let HirInterpPart::Formatted { expr, .. } = part {
                        self.expr(expr);
                    }
                }
            }
        }
    }
}
