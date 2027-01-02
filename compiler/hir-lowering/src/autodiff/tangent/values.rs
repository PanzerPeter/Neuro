//! Values and places with their tangents: a binding beside its own, an aggregate holding both.

use neuro_hir::{HirExpr, HirExprKind, HirFieldInit, HirStmt, HirType};

use crate::LoweringError;
use crate::autodiff::emit::{self, STACK_TAKE};
use crate::autodiff::names::Reads;
use crate::autodiff::tape::{CLONE_METHOD, Leaf};

use super::{Activity, Both, Called, Pass, leaf, malformed, moving, tail, tangent_of};

impl<'s, 'f> Pass<'s, 'f> {
    /// `expr` and its tangent as the tuple a function or a block gives both by.
    pub(super) fn pair(&mut self, expr: &HirExpr) -> Result<HirExpr, LoweringError> {
        let (value, moving) = self.stored(expr)?;
        let ty = HirType::Tuple(vec![value.ty.clone(), moving.ty.clone()]);
        let kind = HirExprKind::TupleLiteral {
            elements: vec![value, moving],
        };
        Ok(HirExpr::new(kind, ty, expr.span))
    }

    /// [`Self::both`], with a zero for the tangent of a value that does not move.
    fn stored(&mut self, expr: &HirExpr) -> Result<(HirExpr, HirExpr), LoweringError> {
        let (value, moving) = self.both(expr)?;
        let moving = match moving {
            Some(moving) => moving,
            None => {
                // Made first: `value` may move what its extents are read from.
                let zero = emit::zero_like(&leaf(value.clone()), self.em.span())?;
                let held = self.em.fresh();
                let ty = zero.ty.clone();
                self.em.declare(held.clone(), zero);
                HirExpr::new(HirExprKind::Variable(held), ty, expr.span)
            }
        };
        Ok((value, moving))
    }

    /// `expr`, a number or a tensor, and its tangent, each as an operand. An operation is
    /// bound first.
    pub(super) fn both(&mut self, expr: &HirExpr) -> Result<Both, LoweringError> {
        if let Some(both) = self.place(expr)? {
            return Ok(both);
        }
        let activity = self.activity(expr)?;
        if activity == Activity::Constant {
            return Ok((self.value(expr)?, None));
        }
        let name = self.em.fresh();
        let _ = self.env.insert(name.clone(), activity);
        self.declare(&name, false, expr)?;
        let read =
            |name: String| HirExpr::new(HirExprKind::Variable(name), expr.ty.clone(), expr.span);
        Ok((read(name.clone()), Some(read(tangent_of(&name)))))
    }

    /// The tangent of an operand.
    pub(super) fn tangent(&mut self, expr: &HirExpr) -> Result<Option<Leaf>, LoweringError> {
        if self.activity(expr)? != Activity::Whole {
            return Ok(None);
        }
        Ok(self.both(expr)?.1.map(leaf))
    }

    /// `expr` and its tangent when it reads a place, copies one or takes a record off a stack.
    pub(super) fn place(&self, expr: &HirExpr) -> Result<Option<Both>, LoweringError> {
        let with = |kind: HirExprKind, ty: &HirType| HirExpr::new(kind, ty.clone(), expr.span);
        Ok(Some(match &expr.kind {
            HirExprKind::Literal(_) => (expr.clone(), None),
            HirExprKind::Variable(name) => {
                let activity = self.held(name);
                let ty = self.dual_type(&expr.ty, &activity)?;
                let moving = HirExprKind::Variable(tangent_of(name));
                (
                    with(expr.kind.clone(), &ty),
                    (activity == Activity::Whole).then(|| with(moving, &expr.ty)),
                )
            }
            HirExprKind::Reference { operand, mutable } => {
                let Some((value, moving)) = self.place(operand)? else {
                    return Ok(None);
                };
                let borrow = |operand: HirExpr| {
                    let ty = HirType::Reference {
                        inner: Box::new(operand.ty.clone()),
                        mutable: *mutable,
                    };
                    let kind = HirExprKind::Reference {
                        operand: Box::new(operand),
                        mutable: *mutable,
                    };
                    with(kind, &ty)
                };
                // A borrow whose type is not its operand's (a slice view) is kept as written.
                let value = match value.ty == operand.ty {
                    true => expr.clone(),
                    false => borrow(value),
                };
                (value, moving.map(borrow))
            }
            HirExprKind::Deref { operand } => {
                let Some((value, moving)) = self.place(operand)? else {
                    return Ok(None);
                };
                let read = |operand: HirExpr| {
                    let operand = Box::new(operand);
                    with(HirExprKind::Deref { operand }, &expr.ty)
                };
                (read(value), moving.map(read))
            }
            HirExprKind::TupleIndex { object, index } => {
                let whole = self.place_activity(object);
                let HirType::Tuple(types) = object.ty.referent() else {
                    return Ok(None);
                };
                let Some((value, _)) = self.place(object)? else {
                    return Ok(None);
                };
                let part = whole.part(*index, &expr.ty);
                let read = |index: usize, ty: &HirType| {
                    let kind = HirExprKind::TupleIndex {
                        object: Box::new(value.clone()),
                        index,
                    };
                    with(kind, ty)
                };
                let before = moving(types[..*index].iter(), &whole).count();
                (
                    read(*index, &self.dual_type(&expr.ty, &part)?),
                    (part == Activity::Whole).then(|| read(types.len() + before, &expr.ty)),
                )
            }
            HirExprKind::FieldAccess { object, field } => {
                let Some(index) = self.field(object, field) else {
                    return Ok(Some((expr.clone(), None)));
                };
                let Some((value, _)) = self.place(object)? else {
                    return Ok(None);
                };
                let part = self.place_activity(object).part(index, &expr.ty);
                let read = |field: String, ty: &HirType| {
                    let kind = HirExprKind::FieldAccess {
                        object: Box::new(value.clone()),
                        field,
                    };
                    with(kind, ty)
                };
                (
                    read(field.clone(), &self.dual_type(&expr.ty, &part)?),
                    (part == Activity::Whole).then(|| read(tangent_of(field), &expr.ty)),
                )
            }
            HirExprKind::Index { object, index } => {
                let Some((value, _)) = self.place(object)? else {
                    return Ok(None);
                };
                let part = self.place_activity(object).part(0, &expr.ty);
                let kind = HirExprKind::Index {
                    object: Box::new(value),
                    index: index.clone(),
                };
                (with(kind, &self.dual_type(&expr.ty, &part)?), None)
            }
            HirExprKind::Call { callee, args } if args.is_empty() => {
                let HirExprKind::FieldAccess { object, field } = &callee.kind else {
                    return Ok(None);
                };
                let taken = field == STACK_TAKE;
                if !taken && field != CLONE_METHOD {
                    return Ok(None);
                }
                let Some((value, moving)) = self.place(object)? else {
                    return Ok(None);
                };
                let step = |object: HirExpr, ty: &HirType| {
                    let method = HirExprKind::FieldAccess {
                        object: Box::new(object),
                        field: field.clone(),
                    };
                    let kind = HirExprKind::Call {
                        callee: Box::new(HirExpr::new(method, ty.clone(), callee.span)),
                        args: Vec::new(),
                    };
                    with(kind, ty)
                };
                let part = match taken {
                    true => self.place_activity(object).part(0, &expr.ty),
                    false => Activity::Constant,
                };
                (
                    step(value, &self.dual_type(&expr.ty, &part)?),
                    moving.map(|moving| step(moving, &expr.ty)),
                )
            }
            _ => return Ok(None),
        }))
    }

    /// `expr` alone, with the aggregates it reads at the types they have here.
    pub(super) fn value(&mut self, expr: &HirExpr) -> Result<HirExpr, LoweringError> {
        let mut reads = Reads::default();
        reads.add(expr);
        let aggregate = |name: &String| self.env.get(name).is_some_and(Activity::is_aggregate);
        let nested = matches!(expr.kind, HirExprKind::Block { .. });
        if !nested && !reads.names.iter().any(aggregate) {
            return Ok(expr.clone());
        }
        if let Some((value, _)) = self.place(expr)? {
            return Ok(value);
        }
        let mut value = expr.clone();
        match &mut value.kind {
            HirExprKind::Binary { left, right, .. } => {
                **left = self.value(left)?;
                **right = self.value(right)?;
            }
            HirExprKind::Unary { operand, .. } => **operand = self.value(operand)?,
            HirExprKind::Cast { value } => **value = self.value(value)?,
            HirExprKind::Block { stmts } => {
                let Some((last, before)) = tail(stmts) else {
                    *stmts = self.block(stmts)?;
                    return Ok(value);
                };
                let inner = self.nested(|this| {
                    this.stmts(before)?;
                    let last = this.value(last)?;
                    this.em.push(HirStmt::Expr(last));
                    Ok(())
                })?;
                *stmts = inner;
            }
            HirExprKind::Call { callee, args } if args.is_empty() => {
                let HirExprKind::FieldAccess { object, .. } = &mut callee.kind else {
                    return Err(malformed("a call reading a record"));
                };
                **object = self.value(object)?;
            }
            _ => return Err(malformed("an operation on a record")),
        }
        Ok(value)
    }

    /// `expr` as the value of something whose activity is `want`.
    pub(super) fn converted(
        &mut self,
        expr: &HirExpr,
        want: &Activity,
    ) -> Result<HirExpr, LoweringError> {
        if let HirExprKind::Call { callee, args } = &expr.kind
            && let Called::Derivative(name) = self.called(callee, args)
        {
            let (call, result) = self.derivative(name, args, expr)?;
            return match result == *want {
                true => Ok(call),
                false => Err(malformed(
                    "a call giving other tangents than it is read with",
                )),
            };
        }
        if !want.is_aggregate() {
            return self.value(expr);
        }
        let span = expr.span;
        let ty = self.dual_type(&expr.ty, want)?;
        let kind = match &expr.kind {
            HirExprKind::TupleLiteral { elements } => HirExprKind::TupleLiteral {
                elements: self
                    .parts(elements.iter(), &|index, ty| want.part(index, ty))?
                    .0,
            },
            HirExprKind::StructLiteral { fields, .. } => {
                let HirType::Struct(name) = &ty else {
                    return Err(malformed("a record that is no struct"));
                };
                let values = fields.iter().map(|field| &*field.value);
                let (values, moved) = self.parts(values, &|index, ty| want.part(index, ty))?;
                let names = fields.iter().map(|field| field.name.clone());
                let names = names.chain(moved.iter().map(|i| tangent_of(&fields[*i].name)));
                HirExprKind::StructLiteral {
                    name: name.clone(),
                    fields: names
                        .zip(values)
                        .map(|(name, value)| HirFieldInit {
                            name,
                            value: Box::new(value),
                            span,
                        })
                        .collect(),
                    base: None,
                }
            }
            HirExprKind::EnumConstruct {
                variant,
                tag,
                payload,
                ..
            } => {
                let HirType::Enum(name) = &ty else {
                    return Err(malformed("a record that is no enum"));
                };
                let part = |slot: usize, ty: &HirType| want.payload(*tag as usize, slot, ty);
                HirExprKind::EnumConstruct {
                    enum_name: name.clone(),
                    variant: variant.clone(),
                    tag: *tag,
                    payload: self.parts(payload.iter(), &part)?.0,
                }
            }
            HirExprKind::CollectionNew { .. } => expr.kind.clone(),
            HirExprKind::Block { stmts } => {
                let Some((value, before)) = tail(stmts) else {
                    return Err(malformed("a block giving nothing"));
                };
                let stmts = self.nested(|this| {
                    this.stmts(before)?;
                    let value = this.converted(value, want)?;
                    this.em.push(HirStmt::Expr(value));
                    Ok(())
                })?;
                HirExprKind::Block { stmts }
            }
            HirExprKind::TensorSort { .. } => return self.top(expr, &ty),
            _ => {
                let known = self.activity(expr)?;
                if known == Activity::Constant {
                    return self.still(expr, want);
                }
                return match self.place(expr)? {
                    Some((value, _)) if known == *want => Ok(value),
                    _ => Err(malformed(
                        "an aggregate read with other tangents than it has",
                    )),
                };
            }
        };
        Ok(HirExpr::new(kind, ty, span))
    }

    /// A tuple nothing of which moves, a `@no_grad` call's result, with the tangents `want` asks
    /// for.
    fn still(&mut self, expr: &HirExpr, want: &Activity) -> Result<HirExpr, LoweringError> {
        let HirType::Tuple(types) = &expr.ty else {
            return Err(malformed(
                "an aggregate without the tangents it is read with",
            ));
        };
        let whole = self.em.fresh();
        self.em.declare(whole.clone(), expr.clone());
        let whole = Leaf::Var {
            name: whole,
            ty: expr.ty.clone(),
        };
        let elements = types
            .iter()
            .enumerate()
            .map(|(index, ty)| {
                let part = self.em.tuple_field(&whole, index, ty.clone());
                emit::operand_owned(&part, expr.span)
            })
            .collect();
        let parts = HirExprKind::TupleLiteral { elements };
        self.converted(&HirExpr::new(parts, expr.ty.clone(), expr.span), want)
    }

    /// The parts of an aggregate literal and then the tangents they have by `want`, and the
    /// positions of the parts those are of.
    fn parts<'e>(
        &mut self,
        parts: impl Iterator<Item = &'e HirExpr>,
        want: &dyn Fn(usize, &HirType) -> Activity,
    ) -> Result<(Vec<HirExpr>, Vec<usize>), LoweringError> {
        let mut values = Vec::new();
        let (mut moving, mut moved) = (Vec::new(), Vec::new());
        for (index, part) in parts.enumerate() {
            let want = want(index, &part.ty);
            if want != Activity::Whole {
                values.push(self.converted(part, &want)?);
                continue;
            }
            let (value, tangent) = self.stored(part)?;
            values.push(value);
            moving.push(tangent);
            moved.push(index);
        }
        values.extend(moving);
        Ok((values, moved))
    }
}
