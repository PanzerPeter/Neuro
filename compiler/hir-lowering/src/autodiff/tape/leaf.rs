//! Parts of a value: a field, tuple element, array element or enum payload read from a
//! place the derivative can name, or from an aggregate the body built, and the write of one
//! part of a local aggregate, which versions the whole binding.

use ast_types::BinaryOp;
use neuro_hir::{
    HirExpr, HirExprKind, HirMatchArm, HirMatchBinding, HirMatchTest, HirPatternStep, HirType,
};
use shared_types::{Literal, Span};

use crate::autodiff::{FieldPath, PathStep, RECEIVER};
use crate::extents::panic_text;
use crate::{LoweringError, is_numeric};

use super::borrows::lent_place;
use super::positions::{describe_expr, integer_leaf, is_scalar, literal_index, literal_position};
use super::sequences::values_of;
use super::views::slice_parts;
use super::{CLONE_METHOD, Leaf, Linearizer, Op, Slot};

/// The most elements of an array the body may change: each is a tape value of its own.
pub(super) const MAX_ARRAY_PARTS: usize = 1024;

/// The part of a built enum value holding its variant's tag.
pub(super) const TAG_PART: &str = "tag";

/// The binding a payload read names inside its generated `match`.
const PAYLOAD_BINDING: &str = "__ad_payload";

/// What a payload read of another variant panics with. A tag test comes first, so it is
/// never reached.
pub(super) const WRONG_VARIANT: &str = "a payload read of another variant";

/// The part of a built enum value holding payload `slot` of the variant tagged `tag`.
pub(super) fn payload_part(tag: u32, slot: usize) -> String {
    format!("{tag}.{slot}")
}

/// One step from a value to a part of it.
pub(super) enum Step<'a> {
    Field(&'a str),
    Tuple(usize),
    /// `.0` of a newtype. A body builds no newtype value, so this always reads a constant.
    Newtype,
    Element(&'a Leaf),
}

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

/// Whether a value of `ty` is held part by part once the body builds or changes it.
pub(super) fn is_aggregate(ty: &HirType) -> bool {
    matches!(
        ty,
        HirType::Struct(_) | HirType::Tuple(_) | HirType::Array { .. } | HirType::Enum(_)
    )
}

/// Whether a value of `ty` is read where it lives: an aggregate, a collection, a string or a
/// newtype.
pub(in crate::autodiff) fn is_place_type(ty: &HirType) -> bool {
    is_aggregate(ty)
        || matches!(
            ty,
            HirType::Collection { .. } | HirType::String | HirType::Newtype { .. }
        )
}

/// The expression naming the storage `leaf` stands for, `None` for a value that has none.
pub(super) fn place_of(leaf: &Leaf, span: Span) -> Option<HirExpr> {
    match leaf {
        Leaf::Var { name, ty } => Some(HirExpr::new(
            HirExprKind::Variable(name.clone()),
            ty.clone(),
            span,
        )),
        Leaf::Const(place) => Some(place.clone()),
        Leaf::Built { .. } | Leaf::Function { .. } | Leaf::Unset => None,
    }
}

/// The value at `place`, read through a borrow, so a `match` on it takes nothing out of it.
pub(super) fn through_borrow(place: HirExpr) -> HirExpr {
    let span = place.span;
    let referent = place.ty.referent().clone();
    let borrow = match place.ty {
        HirType::Reference { .. } => place,
        _ => HirExpr::new(
            HirExprKind::Reference {
                operand: Box::new(place),
                mutable: false,
            },
            HirType::Reference {
                inner: Box::new(referent.clone()),
                mutable: false,
            },
            span,
        ),
    };
    let kind = HirExprKind::Deref {
        operand: Box::new(borrow),
    };
    HirExpr::new(kind, referent, span)
}

/// Whether `place` is a local binding of the body, or a part of one.
pub(super) fn local_root(place: &HirExpr) -> Option<&str> {
    match &place.kind {
        HirExprKind::Variable(name) => Some(name),
        HirExprKind::FieldAccess { object, .. }
        | HirExprKind::TupleIndex { object, .. }
        | HirExprKind::Index { object, .. }
        | HirExprKind::TensorIndex { object, .. } => local_root(object),
        HirExprKind::Deref { operand } => local_root(operand),
        _ => None,
    }
}

impl Slot {
    pub(in crate::autodiff) fn leaf(&self) -> Leaf {
        Leaf::Var {
            name: self.name.clone(),
            ty: self.ty.clone(),
        }
    }
}

impl<'f> Linearizer<'f> {
    /// The part of `base` that `step` reaches, of type `ty`.
    pub(super) fn project(
        &mut self,
        base: &Leaf,
        step: Step<'_>,
        ty: &HirType,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let base = &self.settled(base, span)?;
        if let (Step::Element(index), Some(_)) = (&step, slice_parts(base)) {
            return self.slice_element(base, index, ty, span);
        }
        if let (Step::Element(index), Some(values)) = (&step, values_of(base)) {
            return Ok(self.element_of(&values.clone(), index, ty, span));
        }
        if let (Step::Element(index), HirType::Array { size, .. }) = (&step, base.value_ty()) {
            let position = literal_index(index).flatten();
            // A generated body is read at a position known only at run time; a part held on
            // the tape, or an element `wrt:` lists, is picked by comparing the position.
            if position.is_none() && (matches!(base, Leaf::Built { .. }) || self.reaches_wrt(base))
            {
                let size = *size;
                self.check_position(index, size, span);
                return self.pick(base, (0, size), index, ty, span);
            }
        }
        if let Leaf::Built { parts, .. } = base {
            let key = match step {
                Step::Field(name) => name.to_string(),
                Step::Tuple(index) => index.to_string(),
                Step::Newtype => return Err(self.refuse("a part of this value", span)),
                Step::Element(index) => match literal_index(index).flatten() {
                    Some(index) => index.to_string(),
                    None => return Err(self.malformed("a run-time element of a built value")),
                },
            };
            return match parts.iter().find(|(name, _)| *name == key) {
                Some((_, value)) => self.settled(value, span),
                None => Err(self.malformed("a read of a part the value does not have")),
            };
        }
        let Some(object) = place_of(base, span) else {
            return Err(self.refuse("a part of this value", span));
        };
        let object = Box::new(object);
        let kind = match step {
            Step::Field(field) => HirExprKind::FieldAccess {
                object,
                field: field.to_string(),
            },
            Step::Tuple(index) => HirExprKind::TupleIndex { object, index },
            Step::Newtype => HirExprKind::NewtypeAccess { object },
            Step::Element(index) => {
                let Some(index) = place_of(index, span) else {
                    return Err(self.malformed("an element position with no value"));
                };
                HirExprKind::Index {
                    object,
                    index: Box::new(index),
                }
            }
        };
        self.place_value(HirExpr::new(kind, ty.clone(), span))
    }

    /// Panic as an array read does when `index` is outside an array of `size`. [`Self::pick`]
    /// compares positions and would settle on the last element.
    pub(super) fn check_position(&mut self, index: &Leaf, size: usize, span: Span) {
        let marks = (0..size)
            .map(|_| {
                HirExpr::new(
                    HirExprKind::Literal(Literal::Boolean(true)),
                    HirType::Bool,
                    span,
                )
            })
            .collect();
        let ty = HirType::Array {
            element: Box::new(HirType::Bool),
            size,
        };
        let marks = HirExpr::new(
            HirExprKind::ArrayLiteral { elements: marks },
            ty.clone(),
            span,
        );
        let marks = self.push(&ty, span, Op::Constant(marks));
        if let (Some(object), Some(index)) = (place_of(&marks, span), place_of(index, span)) {
            let kind = HirExprKind::Index {
                object: Box::new(object),
                index: Box::new(index),
            };
            let read = HirExpr::new(kind, HirType::Bool, span);
            let _ = self.push(&HirType::Bool, span, Op::Constant(read));
        }
    }

    /// The element of `base` at the run-time position `index`, which lies in `low..high`: a
    /// branch per halving, so an adjoint reaches the element that was read.
    fn pick(
        &mut self,
        base: &Leaf,
        (low, high): (usize, usize),
        index: &Leaf,
        ty: &HirType,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        let at = integer_leaf(low as i128, index.value_ty(), span);
        if high - low <= 1 {
            return self.project(base, Step::Element(&at), ty, span);
        }
        let middle = low + (high - low) / 2;
        let below = Op::Binary {
            op: BinaryOp::Less,
            left: index.clone(),
            right: integer_leaf(middle as i128, index.value_ty(), span),
        };
        let below = self.push(&HirType::Bool, span, below);
        let value = self.fork(
            below,
            [
                &mut |this: &mut Self| this.pick(base, (low, middle), index, ty, span).map(Some),
                &mut |this: &mut Self| this.pick(base, (middle, high), index, ty, span).map(Some),
            ],
            span,
        )?;
        value.ok_or_else(|| self.malformed("an element read has no value"))
    }

    /// The value at `place`, which is rooted at a binding the derivative reads and never
    /// writes: a number, `bool`, `char` or borrow is copied, a tensor borrowed, and an
    /// aggregate, a collection or a string is the place itself.
    pub(super) fn place_value(&mut self, place: HirExpr) -> Result<Leaf, LoweringError> {
        let span = place.span;
        let ty = place.ty.clone();
        match &ty {
            _ if is_copied_field(&ty) => Ok(self.push(&ty, span, Op::Constant(place))),
            HirType::Reference {
                mutable: false,
                inner,
            } if !matches!(**inner, HirType::Function { .. } | HirType::DynObject(..)) => {
                Ok(self.push(&ty, span, Op::Constant(place)))
            }
            HirType::Tensor { .. } => Ok(self.field_borrow(place)),
            _ if is_place_type(&ty) => Ok(Leaf::Const(place)),
            _ => Err(self.refuse(describe_expr(&place), span)),
        }
    }

    /// The number, `bool` or `char` `leaf` holds, read through a borrow of one.
    pub(super) fn scalar_of(&mut self, leaf: Leaf, span: Span) -> Leaf {
        let HirType::Reference { inner, .. } = leaf.ty().clone() else {
            return leaf;
        };
        match place_of(&leaf, span) {
            Some(place) if is_scalar(&inner) => {
                let kind = HirExprKind::Deref {
                    operand: Box::new(place),
                };
                let read = HirExpr::new(kind, (*inner).clone(), span);
                self.push(&inner, span, Op::Constant(read))
            }
            _ => leaf,
        }
    }

    /// `leaf` as the parts it is made of, each place read where it lives. A value that is
    /// not an aggregate is itself.
    pub(super) fn expand(&mut self, leaf: &Leaf, span: Span) -> Result<Leaf, LoweringError> {
        if matches!(
            leaf,
            Leaf::Built { .. } | Leaf::Function { .. } | Leaf::Unset
        ) {
            return Ok(leaf.clone());
        }
        let ty = leaf.value_ty().clone();
        let mut parts = Vec::new();
        match &ty {
            HirType::Struct(name) => {
                let Some(declared) = self.functions.structs.get(name.as_str()).copied() else {
                    return Err(self.malformed("a value of a struct no item declares"));
                };
                for field in &declared.fields {
                    let value = self.project(leaf, Step::Field(&field.name), &field.ty, span)?;
                    parts.push((field.name.clone(), value));
                }
            }
            HirType::Tuple(elements) => {
                for (index, element) in elements.iter().enumerate() {
                    let value = self.project(leaf, Step::Tuple(index), element, span)?;
                    parts.push((index.to_string(), value));
                }
            }
            HirType::Array { element, size } => {
                if *size > MAX_ARRAY_PARTS {
                    let construct =
                        format!("a change to an array of more than {MAX_ARRAY_PARTS} elements");
                    return Err(self.refuse(&construct, span));
                }
                for index in 0..*size {
                    let at = integer_leaf(index as i128, &HirType::U64, span);
                    let value = self.project(leaf, Step::Element(&at), element, span)?;
                    parts.push((index.to_string(), value));
                }
            }
            HirType::Enum(name) => {
                let Some(declared) = self.functions.enums.get(name.as_str()).copied() else {
                    return Err(self.malformed("a value of an enum no item declares"));
                };
                let Some(place) = place_of(leaf, span) else {
                    return Err(self.malformed("an enum value with no place"));
                };
                let arms = (0..declared.variants.len() as u32)
                    .map(|tag| HirMatchArm {
                        tests: vec![HirMatchTest::Tag { tag }],
                        bindings: Vec::new(),
                        guard: None,
                        body: HirExpr::new(
                            HirExprKind::Literal(Literal::Integer(tag.into(), None)),
                            HirType::U32,
                            span,
                        ),
                    })
                    .collect();
                let kind = HirExprKind::Match {
                    scrutinee: Box::new(through_borrow(place)),
                    arms,
                };
                let tag = HirExpr::new(kind, HirType::U32, span);
                let tag = self.push(&HirType::U32, span, Op::Constant(tag));
                parts.push((TAG_PART.to_string(), tag.clone()));
                // A payload is read only where the value is of its variant.
                for (variant, tagged) in declared.variants.iter().zip(0u32..) {
                    if variant.fields.is_empty() {
                        continue;
                    }
                    let held = self.is_at(&tag, tagged as usize, span);
                    let values = self.only_if(held, span, |this| {
                        let fields = variant.fields.iter().enumerate();
                        fields
                            .map(|(slot, field)| {
                                this.payload(leaf, (tagged, slot), &field.ty, span)
                            })
                            .collect()
                    })?;
                    for (slot, value) in values.into_iter().enumerate() {
                        parts.push((payload_part(tagged, slot), value));
                    }
                }
            }
            _ => return Ok(leaf.clone()),
        }
        Ok(Leaf::Built { parts, ty })
    }

    /// Payload `slot`, of type `ty`, of the enum value `base`, whose tag is known to be `tag`.
    pub(super) fn payload(
        &mut self,
        base: &Leaf,
        (tag, slot): (u32, usize),
        ty: &HirType,
        span: Span,
    ) -> Result<Leaf, LoweringError> {
        if let Leaf::Built { parts, .. } = base {
            let key = payload_part(tag, slot);
            // A variant the body never builds has no payload, and no path reads it.
            let part = parts.iter().find(|(name, _)| *name == key);
            return match part {
                Some((_, value)) => self.settled(&value.clone(), span),
                None => Ok(Leaf::Unset),
            };
        }
        let Some(place) = place_of(base, span) else {
            return Err(self.malformed("a payload read of a value with no place"));
        };
        let arm = |tests, bindings, body| HirMatchArm {
            tests,
            bindings,
            guard: None,
            body,
        };
        let name = PAYLOAD_BINDING.to_string();
        let mut binding = HirMatchBinding::of_payload_slot(name.clone(), ty.clone(), slot);
        let mut scrutinee = through_borrow(place);
        let mut test = HirMatchTest::Tag { tag };
        // A payload that owns its value is borrowed where it lives.
        if self.functions.owns(ty)
            && let HirExprKind::Deref { operand } = scrutinee.kind
        {
            let step = HirPatternStep::Deref {
                ty: scrutinee.ty.clone(),
            };
            binding.ty = HirType::Reference {
                inner: Box::new(ty.clone()),
                mutable: false,
            };
            for path in &mut binding.paths {
                path.insert(0, step.clone());
            }
            test = HirMatchTest::Part {
                step,
                test: Box::new(test),
            };
            scrutinee = *operand;
        }
        let ty = &binding.ty.clone();
        let read = HirExpr::new(HirExprKind::Variable(name), ty.clone(), span);
        let kind = HirExprKind::Match {
            scrutinee: Box::new(scrutinee),
            arms: vec![
                arm(vec![test], vec![binding], read),
                arm(
                    vec![HirMatchTest::Wildcard],
                    Vec::new(),
                    panic_text(WRONG_VARIANT, span),
                ),
            ],
        };
        let value = HirExpr::new(kind, ty.clone(), span);
        Ok(self.push(ty, span, Op::Constant(value)))
    }

    /// `target = value` for a local binding or a part of one. The binding gets a new value
    /// with that part replaced, so nothing already read from it changes.
    pub(super) fn write(
        &mut self,
        target: &HirExpr,
        value: Leaf,
        span: Span,
    ) -> Result<(), LoweringError> {
        let (object, key) = match &target.kind {
            HirExprKind::Variable(name) => {
                if let Some(place) = self.aliases.get(name).and_then(lent_place).cloned() {
                    self.in_sight(&place)?;
                    return self.write(&place, value, span);
                }
                let _ = self.aliases.insert(name.clone(), value);
                return Ok(());
            }
            HirExprKind::Deref { operand } => return self.write(operand, value, span),
            HirExprKind::FieldAccess { object, field } => (object, field.clone()),
            HirExprKind::TupleIndex { object, index } => (object, index.to_string()),
            HirExprKind::Index { object, index } => {
                let base = self.leaf(object)?;
                let index = self.leaf(index)?;
                if !self.is_part_store(&base, &index) {
                    let stored = self.with_element(&base, &index, value, span)?;
                    return self.write(object, stored, span);
                }
                let position = literal_index(&index).flatten().unwrap_or_default();
                (object, position.to_string())
            }
            HirExprKind::TensorIndex { object, axes } => {
                let base = self.leaf(object)?;
                let at = self.spot(axes)?;
                let stored = self.stored(&base, at, value, span);
                return self.write(object, stored, span);
            }
            _ => return Err(self.refuse("an assignment to anything but a local binding", span)),
        };
        let base = self.leaf(object)?;
        let Leaf::Built { mut parts, ty } = self.expand(&base, span)? else {
            return Err(self.refuse("an assignment to a part of this value", span));
        };
        match parts.iter_mut().find(|(name, _)| *name == key) {
            Some((_, part)) => *part = value,
            None => return Err(self.malformed("a write of a part the value does not have")),
        }
        self.write(object, Leaf::Built { parts, ty }, span)
    }

    /// A borrow of the tensor field `place` names, taken where the body reads it. The primal
    /// reads such a field through a borrow of the receiver, so the derivative does the same:
    /// the replay and the reverse pass read every operand through a borrow anyway, and the
    /// receiver is never written while the derivative runs.
    fn field_borrow(&mut self, place: HirExpr) -> Leaf {
        let listed = receiver_path(&place)
            .and_then(|path| self.wrt.iter().find(|(listed, _)| *listed == path));
        if let Some((_, borrow)) = listed {
            return borrow.clone();
        }
        self.borrow_of(place)
    }

    /// A shared borrow of the value at `place`, which is already rooted at a binding of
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
}
