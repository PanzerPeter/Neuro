//! An expression reduced to a leaf: every operation it performs pushed as one entry,
//! and the copies a place read needs so the forward replay can borrow its operands.

use ast_types::BinaryOp;
use neuro_hir::{HirExpr, HirExprKind, HirType};

use crate::autodiff::{FieldPath, PathStep, RECEIVER};
use crate::{LoweringError, is_numeric};

use super::positions::{describe_expr, literal_position};
use super::{CLONE_METHOD, Leaf, Linearizer, Op, Slot};

pub(super) fn is_arithmetic(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Add
            | BinaryOp::Subtract
            | BinaryOp::Multiply
            | BinaryOp::Divide
            | BinaryOp::MatMul
    )
}

/// The receiver of `expr` when `expr` is `receiver.clone()` on a tensor.
pub(super) fn cloned_tensor(expr: &HirExpr) -> Option<&HirExpr> {
    let HirExprKind::Call { callee, args } = &expr.kind else {
        return None;
    };
    match &callee.kind {
        HirExprKind::FieldAccess { object, field }
            if field == CLONE_METHOD
                && args.is_empty()
                && matches!(object.ty.referent(), HirType::Tensor { .. }) =>
        {
            Some(object)
        }
        _ => None,
    }
}

pub(super) fn is_array(ty: &HirType) -> bool {
    matches!(ty.referent(), HirType::Array { .. })
}

/// The steps from the receiver to `place`, when `place` is rooted at the receiver and every
/// array position in it is a literal.
pub(super) fn receiver_path(place: &HirExpr) -> Option<FieldPath> {
    match &place.kind {
        HirExprKind::Variable(name) if name == RECEIVER => Some(Vec::new()),
        HirExprKind::FieldAccess { object, field } => {
            let mut path = receiver_path(object)?;
            path.push(PathStep::Field(field.clone()));
            Some(path)
        }
        HirExprKind::Index { object, index } => {
            let position = literal_position(index)?;
            let mut path = receiver_path(object)?;
            path.push(PathStep::Element(position));
            Some(path)
        }
        _ => None,
    }
}

/// `place.clone()`, a fresh copy of the tensor at `place`, owned at `ty`.
pub(super) fn clone_call(place: HirExpr, ty: &HirType) -> HirExpr {
    let span = place.span;
    let method = HirExpr::new(
        HirExprKind::FieldAccess {
            object: Box::new(place),
            field: CLONE_METHOD.to_string(),
        },
        ty.clone(),
        span,
    );
    let call = HirExprKind::Call {
        callee: Box::new(method),
        args: Vec::new(),
    };
    HirExpr::new(call, ty.clone(), span)
}

/// Whether a field read of `ty` is a copy the replay can take as the primal did: a
/// number, a `bool` or a `char`, all `Copy`.
pub(super) fn is_copied_field(ty: &HirType) -> bool {
    is_numeric(ty) || matches!(ty, HirType::Bool | HirType::Char)
}

impl Slot {
    pub(super) fn leaf(&self) -> Leaf {
        Leaf::Var {
            name: self.name.clone(),
            ty: self.ty.clone(),
        }
    }
}

impl<'f> Linearizer<'f> {
    /// The value of the field or array element `place`, read from a struct or array the
    /// body cannot write: a number, `bool` or `char` is copied, a tensor borrowed, and a
    /// struct or array is the place itself.
    pub(super) fn place_value(&mut self, place: &HirExpr) -> Result<Leaf, LoweringError> {
        if is_copied_field(&place.ty) {
            let read = self.rebase_place(place)?;
            return Ok(self.push(&place.ty, place.span, Op::Constant(read)));
        }
        match place.ty {
            HirType::Tensor { .. } => self.field_borrow(place),
            HirType::Struct(_) | HirType::Array { .. } => {
                Ok(Leaf::Const(self.rebase_place(place)?))
            }
            _ => Err(self.refuse(describe_expr(place), place.span)),
        }
    }

    /// The field `field` of a struct the body built, when `expr` reads one: `None` when
    /// the struct it reads is a place.
    pub(super) fn built_field(&mut self, expr: &HirExpr) -> Result<Option<Leaf>, LoweringError> {
        let HirExprKind::FieldAccess { object, field } = &expr.kind else {
            return Ok(None);
        };
        let object = match &object.kind {
            HirExprKind::Deref { operand } => operand,
            _ => object,
        };
        let base = match &object.kind {
            HirExprKind::Variable(name) => self
                .aliases
                .get(name)
                .or_else(|| self.params.get(name))
                .cloned(),
            HirExprKind::FieldAccess { .. } => self.built_field(object)?,
            HirExprKind::StructLiteral { base: None, .. } => Some(self.leaf(object)?),
            _ => None,
        };
        let Some(Leaf::Struct { fields, .. }) = base else {
            return Ok(None);
        };
        match fields.into_iter().find(|(name, _)| name == field) {
            Some((_, value)) => Ok(Some(value)),
            None => Err(self.malformed("a field read the struct value does not have")),
        }
    }

    /// A borrow of the tensor field `place` names, taken where the body reads it. The primal
    /// reads such a field through a borrow of the receiver, so the derivative does the same:
    /// the replay and the reverse pass read every operand through a borrow anyway, and the
    /// receiver is never written while the derivative runs.
    pub(super) fn field_borrow(&mut self, place: &HirExpr) -> Result<Leaf, LoweringError> {
        let place = self.rebase_place(place)?;
        let listed = receiver_path(&place)
            .and_then(|path| self.wrt.iter().find(|(listed, _)| *listed == path));
        if let Some((_, borrow)) = listed {
            return Ok(borrow.clone());
        }
        Ok(self.borrow_of(place))
    }

    /// A shared borrow of the tensor at `place`, which is already rooted at a binding of
    /// the derivative function.
    pub(super) fn borrow_of(&mut self, place: HirExpr) -> Leaf {
        let span = place.span;
        let ty = HirType::Reference {
            inner: Box::new(place.ty.clone()),
            mutable: false,
        };
        let kind = HirExprKind::Reference {
            operand: Box::new(place),
            mutable: false,
        };
        let borrow = HirExpr::new(kind, ty.clone(), span);
        self.push(&ty, span, Op::Constant(borrow))
    }

    /// The field chain `place` with its root renamed to the binding that holds it in the
    /// derivative function: `self` or a parameter as written, or, inside an inlined callee,
    /// the caller's value the parameter stands for.
    ///
    /// The root is a constant by construction. The tape builds no struct or array value and
    /// never differentiates one, so one it can reach is the receiver or a parameter, and the
    /// body cannot assign to either; every field it reads is the same value at every read.
    /// An array position must be a literal, so that a read of a `wrt:` element is known to
    /// be that element.
    pub(super) fn rebase_place(&mut self, place: &HirExpr) -> Result<HirExpr, LoweringError> {
        let kind = match &place.kind {
            HirExprKind::FieldAccess { object, field } => {
                // A struct the body built holds a place as one of its fields.
                let object = match self.built_field(object)? {
                    Some(Leaf::Const(inner)) => inner,
                    Some(_) => return Err(self.refuse("a field of a computed value", place.span)),
                    None => self.rebase_place(object)?,
                };
                HirExprKind::FieldAccess {
                    object: Box::new(object),
                    field: field.clone(),
                }
            }
            HirExprKind::Index { object, index } => {
                if literal_position(index).is_none() {
                    return Err(self.refuse("an array element at a computed position", index.span));
                }
                HirExprKind::Index {
                    object: Box::new(self.rebase_place(object)?),
                    index: index.clone(),
                }
            }
            // A borrowed capture's field is read through the reference standing for it.
            HirExprKind::Deref { operand } if matches!(operand.kind, HirExprKind::Variable(_)) => {
                return self.rebase_place(operand);
            }
            HirExprKind::Variable(_) => match self.leaf(place)? {
                Leaf::Var { name, ty }
                    if matches!(ty.referent(), HirType::Struct(_) | HirType::Array { .. }) =>
                {
                    return Ok(HirExpr::new(HirExprKind::Variable(name), ty, place.span));
                }
                // An inlined callee's parameter standing for a field of the caller's value.
                Leaf::Const(inner)
                    if matches!(
                        inner.ty.referent(),
                        HirType::Struct(_) | HirType::Array { .. }
                    ) =>
                {
                    return Ok(inner);
                }
                _ => {
                    return Err(self.refuse(
                        "a field or element of a value that is neither a struct nor an array",
                        place.span,
                    ));
                }
            },
            _ => return Err(self.refuse("a field of a computed value", place.span)),
        };
        Ok(HirExpr::new(kind, place.ty.clone(), place.span))
    }
}
