//! `&mut` borrows of a local binding.
//!
//! A tape value is never written, so a `&mut` has nothing to point at. What it borrows is a
//! place of the body instead, and the binding holding the borrow stands for that place: a
//! read through it reads the place's value of that moment, and a write gives the borrowed
//! binding a new version. A call is given the place's value and writes back what its body left.

use ast_types::BinaryOp;
use neuro_hir::{HirExpr, HirExprKind, HirType};
use shared_types::Span;

use crate::LoweringError;

use super::leaf::local_root;
use super::positions::{integer_leaf, literal_position};
use super::{HIDDEN_PREFIX, Leaf, Linearizer, Op};

/// What a `&mut` the tape cannot follow is refused as.
pub(super) const UNKNOWN_BORROW: &str = "a `&mut` of anything but a local binding or a part of one; a borrow chosen by a branch is not followed";

/// What a use of a `&mut` whose binding went out of sight is refused as.
const HIDDEN_BORROW: &str =
    "a `&mut` of a binding another one has hidden since; give the later binding another name";

/// The arguments a call may write: the position of each, and the place it borrows.
pub(super) type Written = Vec<(usize, HirExpr)>;

pub(super) fn is_mutable_borrow(ty: &HirType) -> bool {
    matches!(ty, HirType::Reference { mutable: true, .. })
}

/// `&mut place`, as a binding holding the borrow is known to the tape.
pub(super) fn lent(place: HirExpr) -> HirExpr {
    let span = place.span;
    let ty = HirType::Reference {
        inner: Box::new(place.ty.referent().clone()),
        mutable: true,
    };
    let kind = HirExprKind::Reference {
        operand: Box::new(place),
        mutable: true,
    };
    HirExpr::new(kind, ty, span)
}

/// The place `leaf` borrows, when it is a `&mut` the tape follows.
pub(super) fn lent_place(leaf: &Leaf) -> Option<&HirExpr> {
    match leaf {
        Leaf::Const(HirExpr {
            kind:
                HirExprKind::Reference {
                    operand,
                    mutable: true,
                },
            ..
        }) => Some(operand),
        _ => None,
    }
}

/// Make the binding `place` is rooted at one no name reads.
fn lose_root(place: &mut HirExpr) {
    match &mut place.kind {
        HirExprKind::Variable(name) => name.clear(),
        HirExprKind::FieldAccess { object, .. }
        | HirExprKind::TupleIndex { object, .. }
        | HirExprKind::Index { object, .. }
        | HirExprKind::TensorIndex { object, .. } => lose_root(object),
        _ => {}
    }
}

impl<'f> Linearizer<'f> {
    /// The place the `&mut` value `borrow` stands for, `None` for one that is not a local of
    /// the body. Its positions are worked out now, as the borrow does.
    pub(super) fn lend(&mut self, borrow: &HirExpr) -> Result<Option<HirExpr>, LoweringError> {
        match &borrow.kind {
            HirExprKind::Reference {
                operand,
                mutable: true,
            } => self.fixed(operand),
            HirExprKind::SliceCoerce { value } => self.lend(value),
            _ if local_root(borrow).is_some() => self.fixed(borrow),
            _ => Ok(None),
        }
    }

    fn fixed(&mut self, place: &HirExpr) -> Result<Option<HirExpr>, LoweringError> {
        let span = place.span;
        let kind = match &place.kind {
            HirExprKind::Variable(name) => {
                let Some(leaf) = self.aliases.get(name) else {
                    return Ok(None);
                };
                return match lent_place(leaf).cloned() {
                    Some(place) => self.in_sight(&place).map(|()| Some(place)),
                    None => Ok(Some(place.clone())),
                };
            }
            HirExprKind::Deref { operand } => return self.lend(operand),
            HirExprKind::FieldAccess { object, field } => {
                let Some(object) = self.fixed(object)? else {
                    return Ok(None);
                };
                HirExprKind::FieldAccess {
                    object: Box::new(object),
                    field: field.clone(),
                }
            }
            HirExprKind::TupleIndex { object, index } => {
                let Some(object) = self.fixed(object)? else {
                    return Ok(None);
                };
                HirExprKind::TupleIndex {
                    object: Box::new(object),
                    index: *index,
                }
            }
            HirExprKind::Index { object, index } => {
                let Some(object) = self.fixed(object)? else {
                    return Ok(None);
                };
                let index = self.fixed_position(&object, index)?;
                HirExprKind::Index {
                    object: Box::new(object),
                    index: Box::new(index),
                }
            }
            // Only a walk over a tensor borrows its elements, each at the walk's own position.
            HirExprKind::TensorIndex { object, axes } => {
                let Some(object) = self.fixed(object)? else {
                    return Ok(None);
                };
                HirExprKind::TensorIndex {
                    object: Box::new(object),
                    axes: axes.clone(),
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(HirExpr::new(kind, place.ty.clone(), span)))
    }

    /// `index` as it is now, and in range of the sequence at `object`.
    fn fixed_position(
        &mut self,
        object: &HirExpr,
        index: &HirExpr,
    ) -> Result<HirExpr, LoweringError> {
        let counts = matches!(&index.kind, HirExprKind::Variable(name)
            if name.starts_with(HIDDEN_PREFIX));
        if counts || literal_position(index).is_some() {
            return Ok(index.clone());
        }
        let at = self.leaf(index)?;
        let held = self.leaf(object)?;
        self.check_in_range(&held, &at, index.span)?;
        let name = self.hidden();
        self.declare(&name, at);
        let kind = HirExprKind::Variable(name);
        Ok(HirExpr::new(kind, index.ty.clone(), index.span))
    }

    /// Refuse `place` when a later binding took the name it is rooted at.
    pub(super) fn in_sight(&self, place: &HirExpr) -> Result<(), LoweringError> {
        match local_root(place) {
            Some("") => Err(self.refuse(HIDDEN_BORROW, place.span)),
            _ => Ok(()),
        }
    }

    /// Note that `name` is about to mean another binding: no borrow of the one it meant can
    /// name its place any more.
    pub(super) fn hide(&mut self, name: &str) {
        for leaf in self.aliases.values_mut() {
            if lent_place(leaf).and_then(local_root) == Some(name)
                && let Leaf::Const(borrow) = leaf
                && let HirExprKind::Reference { operand, .. } = &mut borrow.kind
            {
                lose_root(operand);
            }
        }
    }

    /// The leaves of a call's `args`, whose callee takes them as `params`. An argument the
    /// callee may write, a `&mut` of a local, is the value it holds, listed in `written` with
    /// its position and the place to write back.
    pub(super) fn arguments(
        &mut self,
        params: &[HirType],
        args: &[&HirExpr],
    ) -> Result<(Vec<Leaf>, Written), LoweringError> {
        let mut leaves = Vec::with_capacity(args.len());
        let mut written = Vec::new();
        for (index, arg) in args.iter().enumerate() {
            let writes = params.get(index).is_some_and(is_mutable_borrow);
            let place = match is_mutable_borrow(&arg.ty) {
                true => self.lend(arg)?,
                // A method's receiver is borrowed by the call.
                false if writes => self.fixed(arg)?,
                false => None,
            };
            let Some(place) = place else {
                leaves.push(self.leaf(arg)?);
                continue;
            };
            leaves.push(self.leaf(&place)?);
            if writes {
                written.push((index, place));
            }
        }
        Ok((leaves, written))
    }

    /// `index == at` for the element `at` of a sequence.
    pub(super) fn is_at(&mut self, index: &Leaf, at: usize, span: Span) -> Leaf {
        let op = Op::Binary {
            op: BinaryOp::Equal,
            left: index.clone(),
            right: integer_leaf(at as i128, index.value_ty(), span),
        };
        self.push(&HirType::Bool, span, op)
    }
}
