//! What becomes of a borrow a `@no_grad` call returned, which the reverse pass reads and may not
//! call for again.
//!
//! The borrow itself is kept when what it is of stays in place until the derivative is done.
//! What a call lends is part of one of its arguments, so that is a question about those: a value
//! made inside a branch or a loop is moved into a record, and so is every value of a forward
//! function whose reverse pass is a function of its own. Only what such a function was lent can
//! last, and its caller says which of it does ([`callee::Active`](super::super::callee::Active)).

use std::collections::HashMap;

use neuro_hir::{HirExpr, HirExprKind, HirStmt, HirType};

use super::{Kept, Sweep};
use crate::LoweringError;
use crate::autodiff::emit;
use crate::autodiff::tape::{Entry, Leaf, Node, Op, is_copied_field};

/// How the reverse pass has a borrow again.
pub(super) enum Lent {
    /// As the borrow itself.
    Kept,
    /// As this borrow of a copy that is kept.
    Copied(Box<Kept>, HirExpr),
    /// Taken again, as this.
    Again(HirExpr),
}

/// The expression each borrow `nodes` bind was made as, at every level.
pub(super) fn borrows(nodes: &[Node]) -> HashMap<&str, &HirExpr> {
    let mut found = HashMap::new();
    let mut open = vec![nodes];
    while let Some(nodes) = open.pop() {
        for node in nodes {
            match node {
                Node::Entry(Entry {
                    name,
                    ty: HirType::Reference { .. },
                    op: Op::Constant(made),
                    ..
                }) => {
                    let _ = found.insert(name.as_str(), made);
                }
                Node::Entry(_) => {}
                Node::Branch(branch) => open.extend(branch.arms.iter().map(|arm| &*arm.nodes)),
                Node::Loop(looped) => open.extend([&*looped.condition, &*looped.body]),
            }
        }
    }
    found
}

impl Sweep<'_, '_> {
    /// How the reverse pass has `borrow`, which the forward pass `made`. A call is made once. One
    /// that lent a value nothing can copy, out of a value that is moved, is made again.
    pub(super) fn lent_by_a_call(
        &self,
        borrow: &Kept,
        made: HirExpr,
    ) -> Result<Lent, LoweringError> {
        let called = matches!(&made.kind, HirExprKind::Call { callee, .. }
            if !matches!(callee.kind, HirExprKind::FieldAccess { .. }));
        if !called {
            return Ok(Lent::Again(made));
        }
        if self.lasts(&made) {
            return Ok(Lent::Kept);
        }
        let span = made.span;
        let lent = Leaf::Var {
            name: borrow.name.clone(),
            ty: borrow.ty.clone(),
        };
        let Some(copy) = self.functions.referent(&lent, span)? else {
            return Ok(Lent::Again(made));
        };
        let held = Kept {
            name: format!("{}_lent", borrow.name),
            ty: copy.ty.clone(),
            made: Some(copy),
        };
        let held_as = Leaf::Var {
            name: held.name.clone(),
            ty: held.ty.clone(),
        };
        let again = emit::borrowed_as(&held_as, &borrow.ty, span);
        Ok(Lent::Copied(Box::new(held), again))
    }

    /// Whether what `expr` borrows is where it is now until the reverse pass is done.
    pub(super) fn lasts(&self, expr: &HirExpr) -> bool {
        if is_copied_field(&expr.ty) {
            return true;
        }
        let tail = |block: &[HirStmt]| matches!(block, [HirStmt::Expr(value)] if self.lasts(value));
        match &expr.kind {
            HirExprKind::Literal(_) => true,
            HirExprKind::Variable(name) => self.stays(name),
            HirExprKind::FieldAccess { object, .. }
            | HirExprKind::TupleIndex { object, .. }
            | HirExprKind::NewtypeAccess { object }
            | HirExprKind::Index { object, .. }
            | HirExprKind::TensorIndex { object, .. } => self.lasts(object),
            HirExprKind::Reference { operand, .. } | HirExprKind::Deref { operand } => {
                self.lasts(operand)
            }
            HirExprKind::SliceCoerce { value } => self.lasts(value),
            // A borrow a path chose, and a payload read, as the tape writes them.
            HirExprKind::If {
                then_block,
                else_block: Some(else_block),
                ..
            } => tail(then_block) && tail(else_block),
            HirExprKind::Match { scrutinee, .. } => self.lasts(scrutinee),
            HirExprKind::Call { callee, args } if matches!(expr.ty, HirType::Reference { .. }) => {
                match &callee.kind {
                    HirExprKind::FieldAccess { object, .. } => self.lasts(object),
                    // A tensor or a string given away cannot be lent back.
                    _ => args.iter().all(|arg| {
                        matches!(arg.ty, HirType::Tensor { .. } | HirType::String)
                            || self.lasts(arg)
                    }),
                }
            }
            _ => false,
        }
    }

    /// Whether the value bound to `name`, or what it borrows, stays in place.
    fn stays(&self, name: &str) -> bool {
        if let Some(made) = self.borrows.get(name) {
            return self.lasts(made);
        }
        !self.frames.iter().any(|frame| frame.bound.contains(name))
            && self
                .lasting
                .as_ref()
                .is_none_or(|inputs| inputs.contains(name))
    }
}
