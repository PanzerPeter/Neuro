//! The statements of a first derivative, each followed by what it does to the tangents.

use ast_types::BinaryOp;
use neuro_hir::{
    HirClosure, HirExpr, HirExprKind, HirItem, HirMatchArm, HirMatchBinding, HirMatchTest,
    HirPatternStep, HirPlace, HirReduceOp, HirStmt, HirTensorAxis, HirType,
};
use shared_types::Span;

use crate::LoweringError;
use crate::autodiff::callee;
use crate::autodiff::emit::{self, STACK_PUSH};
use crate::autodiff::regions::Task;
use crate::autodiff::tape::{Leaf, Spot};

use super::{Activity, Called, Pass, leaf, malformed, root, tail, tangent_of, written};

impl<'s, 'f> Pass<'s, 'f> {
    /// For a traversal of a generated closure: the forward function it calls, and the
    /// inputs of that call for an element, each element standing as a read of its tensor at
    /// offset [`AT`]. `None` for a `@no_grad` function, which has no tangent.
    pub(super) fn traversed(
        &self,
        receiver: &HirExpr,
        operand: Option<&HirExpr>,
        callee: &HirExpr,
    ) -> Result<Option<(String, Vec<HirExpr>)>, LoweringError> {
        let HirExprKind::Closure { name, .. } = &callee.kind else {
            return Ok(None);
        };
        if !callee::is_closure(name) {
            return Ok(None);
        }
        let HirItem::Closure(closure) = self.item(name)? else {
            return Err(malformed("a traversal of no closure"));
        };
        let Some((
            HirExpr {
                kind: HirExprKind::Call { callee, args },
                ..
            },
            _,
        )) = tail(&closure.body)
        else {
            return Err(malformed("a generated closure that is no call"));
        };
        let HirExprKind::Variable(function) = &callee.kind else {
            return Err(malformed("a generated closure calling no function"));
        };
        if !callee::is_derivative(function) {
            return Ok(None);
        }
        let tensors: Vec<&HirExpr> = std::iter::once(receiver).chain(operand).collect();
        let inputs = args
            .iter()
            .map(|arg| outside(arg, &closure, &tensors))
            .collect();
        Ok(Some((function.clone(), inputs)))
    }

    pub(super) fn block(&mut self, stmts: &[HirStmt]) -> Result<Vec<HirStmt>, LoweringError> {
        self.nested(|this| this.stmts(stmts))
    }

    pub(super) fn nested(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<(), LoweringError>,
    ) -> Result<Vec<HirStmt>, LoweringError> {
        let outer = std::mem::take(&mut self.em.stmts);
        let done = body(self);
        let inner = std::mem::replace(&mut self.em.stmts, outer);
        done.map(|()| inner)
    }

    pub(super) fn stmts(&mut self, stmts: &[HirStmt]) -> Result<(), LoweringError> {
        for stmt in stmts {
            self.stmt(stmt)?;
        }
        Ok(())
    }

    fn stmt(&mut self, stmt: &HirStmt) -> Result<(), LoweringError> {
        let found = self.positions.take();
        match stmt {
            HirStmt::VarDecl {
                name,
                init: Some(init),
                mutable,
                ..
            } => {
                self.positions = found;
                self.declare(name, *mutable, init)?;
                self.positions = match &init.kind {
                    HirExprKind::TensorReduce {
                        receiver,
                        op: op @ (HirReduceOp::ArgMax | HirReduceOp::ArgMin),
                        axis,
                    } => {
                        let at = Leaf::Var {
                            name: name.clone(),
                            ty: init.ty.clone(),
                        };
                        Some(((**receiver).clone(), *op, *axis, at))
                    }
                    _ => None,
                };
            }
            HirStmt::Assign { place, value, span } => self.assign(place, value, *span)?,
            HirStmt::TensorCompoundAssign {
                place,
                op,
                value,
                ty,
                span,
            } => {
                let moving = self.tangent(value)?;
                self.em.push(stmt.clone());
                if let Some(moving) = moving {
                    self.em.push(HirStmt::TensorCompoundAssign {
                        place: self.beside(place)?,
                        op: *op,
                        value: emit::operand(&moving, *span),
                        ty: ty.clone(),
                        span: *span,
                    });
                }
            }
            HirStmt::Return {
                value: Some(value),
                span,
            } => {
                let returns = self.returns.clone();
                let value = match returns {
                    Activity::Whole => self.pair(value)?,
                    other => self.converted(value, &other)?,
                };
                self.em.push(HirStmt::Return {
                    value: Some(value),
                    span: *span,
                });
            }
            HirStmt::If {
                condition,
                then_block,
                else_if_blocks,
                else_block,
                span,
            } => {
                let condition = self.value(condition)?;
                let then_block = self.block(then_block)?;
                let mut others = Vec::with_capacity(else_if_blocks.len());
                for (condition, block) in else_if_blocks {
                    others.push((self.value(condition)?, self.block(block)?));
                }
                let else_block = match else_block {
                    Some(block) => Some(self.block(block)?),
                    None => None,
                };
                self.em.push(HirStmt::If {
                    condition,
                    then_block,
                    else_if_blocks: others,
                    else_block,
                    span: *span,
                });
            }
            HirStmt::While {
                label,
                condition,
                body,
                span,
            } => {
                let condition = self.value(condition)?;
                let body = self.block(body)?;
                self.em.push(HirStmt::While {
                    label: label.clone(),
                    condition,
                    body,
                    span: *span,
                });
            }
            HirStmt::ForRange { body, .. } => {
                let inner = self.block(body)?;
                let mut stmt = stmt.clone();
                if let HirStmt::ForRange { body, .. } = &mut stmt {
                    *body = inner;
                }
                self.em.push(stmt);
            }
            HirStmt::Expr(expr) => self.effect(expr)?,
            _ => self.em.push(stmt.clone()),
        }
        Ok(())
    }

    /// The place holding the tangent of `place`.
    fn beside(&self, place: &HirPlace) -> Result<HirPlace, LoweringError> {
        let moved = |expr: &HirExpr| match self.place(expr)? {
            Some((_, Some(moving))) => Ok(Box::new(moving)),
            _ => Err(malformed("a write into a value without a tangent")),
        };
        Ok(match place {
            HirPlace::Var { name, ty } => HirPlace::Var {
                name: tangent_of(name),
                ty: ty.clone(),
            },
            HirPlace::TensorIndex { object, axes, ty } => HirPlace::TensorIndex {
                object: moved(object)?,
                axes: axes.clone(),
                ty: ty.clone(),
            },
            HirPlace::Deref { pointer, ty } => HirPlace::Deref {
                pointer: moved(pointer)?,
                ty: ty.clone(),
            },
            _ => return Err(malformed("a write into a part of an aggregate")),
        })
    }

    fn assign(
        &mut self,
        place: &HirPlace,
        value: &HirExpr,
        span: Span,
    ) -> Result<(), LoweringError> {
        let activity = written(place).map(|name| self.held(name));
        let activity = activity.unwrap_or_default();
        if let HirPlace::Var { name, ty } = place {
            if activity != Activity::Whole {
                let ty = self.dual_type(ty, &activity)?;
                let value = self.converted(value, &activity)?;
                self.em.assign(name, &ty, value);
                return Ok(());
            }
            let (value, moving) = self.both(value)?;
            self.em.assign(name, ty, value);
            let whole = Leaf::Var {
                name: name.clone(),
                ty: ty.clone(),
            };
            let moving = match moving {
                Some(moving) => moving,
                None => emit::zero_like(&whole, span)?,
            };
            self.em.assign(&tangent_of(name), ty, moving);
            return Ok(());
        }
        // An element added to takes what is added alone, so nothing is read twice.
        if let (HirPlace::TensorIndex { object, axes, ty }, HirExprKind::Binary { op, left, right }) =
            (place, &value.kind)
            && *op == BinaryOp::Add
            && matches!(&left.kind, HirExprKind::TensorIndex { object: read, .. } if read == object)
        {
            let moving = self.tangent(right)?;
            self.em.push(HirStmt::Assign {
                place: place.clone(),
                value: value.clone(),
                span,
            });
            if let Some(moving) = moving {
                let place = self.beside(place)?;
                let HirPlace::TensorIndex { object, .. } = &place else {
                    return Err(malformed("an element beside no element"));
                };
                let held = HirExprKind::TensorIndex {
                    object: object.clone(),
                    axes: axes.clone(),
                };
                let kind = HirExprKind::Binary {
                    op: BinaryOp::Add,
                    left: Box::new(HirExpr::new(held, ty.clone(), span)),
                    right: Box::new(emit::operand(&moving, span)),
                };
                let value = HirExpr::new(kind, ty.clone(), span);
                self.em.push(HirStmt::Assign { place, value, span });
            }
            return Ok(());
        }
        let (stored, moving) = self.both(value)?;
        self.em.push(HirStmt::Assign {
            place: place.clone(),
            value: stored,
            span,
        });
        if activity == Activity::Whole {
            let moving = match moving {
                Some(moving) => moving,
                None => self.em.zero(&value.ty)?,
            };
            self.em.push(HirStmt::Assign {
                place: self.beside(place)?,
                value: moving,
                span,
            });
        }
        Ok(())
    }

    /// Emit `expr`, a statement run for what it does.
    fn effect(&mut self, expr: &HirExpr) -> Result<(), LoweringError> {
        let kind = match &expr.kind {
            HirExprKind::Loop { label, body } => HirExprKind::Loop {
                label: label.clone(),
                body: self.block(body)?,
            },
            HirExprKind::Block { stmts } if expr.ty == HirType::Void => HirExprKind::Block {
                stmts: self.block(stmts)?,
            },
            HirExprKind::Match { scrutinee, arms } if self.reads_active(expr) => {
                let whole = self.activity(scrutinee)?;
                let mut matched = Vec::with_capacity(arms.len());
                for arm in arms {
                    matched.push(self.arm(arm, &whole)?);
                }
                HirExprKind::Match {
                    scrutinee: Box::new(self.value(scrutinee)?),
                    arms: matched,
                }
            }
            HirExprKind::Call { callee, args } => {
                match (self.called(callee, args), args.as_slice()) {
                    (Called::Method(object, STACK_PUSH), [value]) => {
                        let Some(name) = root(object) else {
                            self.em.push(HirStmt::Expr(expr.clone()));
                            return Ok(());
                        };
                        let activity = self.held(name);
                        let ty = self.dual_type(&object.ty, &activity)?;
                        let value = self.converted(value, &activity.part(0, &value.ty))?;
                        self.em.push_whole(name, &ty, value);
                        return Ok(());
                    }
                    (Called::Region(Task::Add, region), [into, value, ..]) => {
                        let moving = self.tangent(value)?;
                        self.em.push(HirStmt::Expr(expr.clone()));
                        if let Some(moving) = moving {
                            let (Some((_, Some(into))), Some(region)) = (self.place(into)?, region)
                            else {
                                return Err(malformed("a part added into nothing"));
                            };
                            let regions = self.functions.regions();
                            let added = regions.add(into, &region, &moving, self.em.span());
                            self.em.push(HirStmt::Expr(added));
                        }
                        return Ok(());
                    }
                    (Called::Derivative(name), _) => {
                        let (call, _) = self.derivative(name, args, expr)?;
                        self.em.push(HirStmt::Expr(call));
                        return Ok(());
                    }
                    _ => {
                        let call = self.value(expr)?;
                        self.em.push(HirStmt::Expr(call));
                        return Ok(());
                    }
                }
            }
            _ => {
                let value = self.value(expr)?;
                self.em.push(HirStmt::Expr(value));
                return Ok(());
            }
        };
        let expr = HirExpr::new(kind, expr.ty.clone(), expr.span);
        self.em.push(HirStmt::Expr(expr));
        Ok(())
    }

    fn arm(&mut self, arm: &HirMatchArm, whole: &Activity) -> Result<HirMatchArm, LoweringError> {
        let mut bindings = Vec::with_capacity(arm.bindings.len());
        let mut moving = Vec::new();
        let mut still = Vec::new();
        for binding in &arm.bindings {
            let Some((variant, slot)) = slot_of(arm, binding) else {
                return Err(malformed("a record matched by more than its variant"));
            };
            let part = whole.payload(variant, slot, &binding.ty);
            let ty = self.dual_type(&binding.ty, &part)?;
            bindings.push(HirMatchBinding::of_payload_slot(
                binding.name.clone(),
                ty,
                slot,
            ));
            if part == Activity::Whole {
                moving.push(binding);
            } else if self.held(&binding.name) == Activity::Whole {
                still.push(binding);
            }
        }
        let slots = arm.bindings.len();
        for (index, binding) in moving.into_iter().enumerate() {
            bindings.push(HirMatchBinding::of_payload_slot(
                tangent_of(&binding.name),
                binding.ty.clone(),
                slots + index,
            ));
        }
        let HirExprKind::Block { stmts } = &arm.body.kind else {
            return Err(malformed("an arm that is no block"));
        };
        let stmts = self.nested(|this| {
            for binding in still {
                this.declare_still(&binding.name, &binding.ty)?;
            }
            this.stmts(stmts)
        })?;
        Ok(HirMatchArm {
            tests: arm.tests.clone(),
            bindings,
            guard: None,
            body: HirExpr::new(
                HirExprKind::Block { stmts },
                arm.body.ty.clone(),
                arm.body.span,
            ),
        })
    }

    /// Give `name` the tangent of a value that does not move.
    fn declare_still(&mut self, name: &str, ty: &HirType) -> Result<(), LoweringError> {
        let whole = Leaf::Var {
            name: name.to_string(),
            ty: ty.clone(),
        };
        let mut zero = emit::zero_like(&whole, self.em.span())?;
        if let HirType::Reference { .. } = ty {
            // The tangent of a borrow is read through one too.
            let held = self.em.fresh();
            self.em.declare(held.clone(), zero);
            let span = self.em.span();
            let ty = ty.referent().clone();
            zero = borrowed(HirExpr::new(HirExprKind::Variable(held), ty, span));
        }
        self.em.declare_mut(tangent_of(name), zero);
        Ok(())
    }

    /// The tangent of `expr`, a borrow a path chose, as the same choice between the tangents of
    /// what it may be of: a borrow of `still` for one that does not move.
    fn chosen(&self, expr: &HirExpr, still: &str) -> Result<HirExpr, LoweringError> {
        let mut moving = expr.clone();
        if let HirExprKind::If {
            then_block,
            else_block,
            ..
        } = &mut moving.kind
        {
            for block in std::iter::once(then_block).chain(else_block) {
                let Some((value, _)) = tail(block) else {
                    return Err(malformed("a chosen borrow with no value"));
                };
                *block = vec![HirStmt::Expr(self.chosen(value, still)?)];
            }
            return Ok(moving);
        }
        if let Some((_, Some(moving))) = self.place(expr)? {
            return Ok(moving);
        }
        let zero = HirExprKind::Variable(still.to_string());
        let ty = expr.ty.referent().clone();
        Ok(borrowed(HirExpr::new(zero, ty, expr.span)))
    }

    fn bind(&mut self, name: &str, mutable: bool, init: HirExpr) {
        match mutable {
            true => self.em.declare_mut(name.to_string(), init),
            false => self.em.declare(name.to_string(), init),
        }
    }

    /// Declare `name` holding `init`, and its tangent where it has one.
    pub(super) fn declare(
        &mut self,
        name: &str,
        mutable: bool,
        init: &HirExpr,
    ) -> Result<(), LoweringError> {
        if let Some((seed, direction)) = &self.seed
            && seed == name
        {
            let direction = direction.clone();
            self.bind(name, mutable, init.clone());
            self.em.declare(tangent_of(name), direction);
            return Ok(());
        }
        let activity = self.held(name);
        if activity != Activity::Whole {
            let init = self.converted(init, &activity)?;
            self.bind(name, mutable, init);
            return Ok(());
        }
        let ty = &init.ty;
        if let (HirExprKind::If { .. }, HirType::Reference { .. }) = (&init.kind, ty) {
            let value = self.value(init)?;
            self.bind(name, mutable, value);
            // Unread when every place moves, and then not emitted.
            let still = format!("{}_still", tangent_of(name));
            let read = HirExprKind::Variable(name.to_string());
            let whole = leaf(HirExpr::new(read, ty.clone(), init.span));
            let zero = emit::zero_like(&whole, self.em.span())?;
            self.em.declare(still.clone(), zero);
            let moving = self.chosen(init, &still)?;
            self.em.declare(tangent_of(name), moving);
            return Ok(());
        }
        if let Some((value, moving)) = self.place(init)? {
            self.bind(name, mutable, value);
            return match moving {
                Some(moving) => {
                    self.em.declare_mut(tangent_of(name), moving);
                    Ok(())
                }
                None => self.declare_still(name, ty),
            };
        }
        let pair = match &init.kind {
            HirExprKind::Block { stmts } => {
                let Some((value, before)) = tail(stmts) else {
                    return Err(malformed("a block giving nothing"));
                };
                let stmts = self.nested(|this| {
                    this.stmts(before)?;
                    let pair = this.pair(value)?;
                    this.em.push(HirStmt::Expr(pair));
                    Ok(())
                })?;
                let ty = HirType::Tuple(vec![ty.clone(), ty.clone()]);
                Some(HirExpr::new(HirExprKind::Block { stmts }, ty, init.span))
            }
            HirExprKind::Call { callee, args } => match self.called(callee, args) {
                Called::Derivative(function) => {
                    let (call, result) = self.derivative(function, args, init)?;
                    if result != Activity::Whole {
                        self.bind(name, mutable, call);
                        return self.declare_still(name, ty);
                    }
                    Some(call)
                }
                _ => None,
            },
            HirExprKind::TensorApply {
                receiver,
                operand,
                callee,
                ..
            } => {
                let inputs = self.traversed(receiver, operand.as_deref(), callee)?;
                if let Some((function, inputs)) = inputs
                    && self.activity(init)? == Activity::Whole
                {
                    return self.traverse(name, receiver, &function, &inputs, ty);
                }
                None
            }
            _ => None,
        };
        if let Some(pair) = pair {
            let both = self.em.fresh();
            let whole = Leaf::Var {
                name: both.clone(),
                ty: pair.ty.clone(),
            };
            self.em.declare(both, pair);
            self.em.declare_part(name, &whole, 0, ty);
            self.em.declare_part(&tangent_of(name), &whole, 1, ty);
            return Ok(());
        }
        let value = self.value(init)?;
        self.bind(name, mutable, value);
        let made = Leaf::Var {
            name: name.to_string(),
            ty: ty.clone(),
        };
        let moving = match self.activity(init)? {
            Activity::Constant => None,
            _ => self.derive(init, &made)?,
        };
        match moving {
            Some(moving) => {
                let moving = emit::operand_owned(&moving, self.em.span());
                self.em.declare_mut(tangent_of(name), moving);
                Ok(())
            }
            None => self.declare_still(name, ty),
        }
    }

    /// The call of the version of `name` its arguments need, and what it returns.
    pub(super) fn derivative(
        &mut self,
        name: &str,
        args: &[HirExpr],
        expr: &HirExpr,
    ) -> Result<(HirExpr, Activity), LoweringError> {
        let inputs = self.each(args)?;
        if inputs.iter().all(|input| *input == Activity::Constant) && !self.dense {
            return Ok((expr.clone(), Activity::Constant));
        }
        let instance = self.instance(name, inputs.clone())?;
        let changes = instance.result != Activity::Constant
            || inputs.iter().any(Activity::is_aggregate)
            || instance.writes.contains(&true);
        if !changes {
            return Ok((expr.clone(), Activity::Constant));
        }
        let instance = self.generate(name, inputs.clone())?;
        let mut passed = Vec::with_capacity(args.len());
        let mut moving = Vec::new();
        for (arg, activity) in args.iter().zip(&inputs) {
            if *activity != Activity::Whole {
                passed.push(self.converted(arg, activity)?);
                continue;
            }
            let (value, tangent) = self.both(arg)?;
            passed.push(value);
            moving.push(tangent.ok_or_else(|| malformed("an input lost its tangent"))?);
        }
        passed.extend(moving);
        let ty = self.returned(&expr.ty, &instance.result)?;
        let callee = HirType::Function {
            params: passed.iter().map(|arg| arg.ty.clone()).collect(),
            ret: Box::new(ty.clone()),
        };
        let callee = HirExpr::new(HirExprKind::Variable(instance.name), callee, expr.span);
        let call = HirExprKind::Call {
            callee: Box::new(callee),
            args: passed,
        };
        Ok((HirExpr::new(call, ty, expr.span), instance.result))
    }

    /// `name` and its tangent as one loop over the elements of a `.map` or a `.zip`, calling
    /// its function's version once per element for both.
    fn traverse(
        &mut self,
        name: &str,
        receiver: &HirExpr,
        function: &str,
        inputs: &[HirExpr],
        ty: &HirType,
    ) -> Result<(), LoweringError> {
        let span = self.em.span();
        let like = leaf(receiver.clone());
        let zero = self.em.zero(emit::element_type(ty))?;
        for name in [name.to_string(), tangent_of(name)] {
            let filled = emit::filled(ty, &like, zero.clone(), span);
            self.em.declare_mut(name, filled);
        }
        let element = emit::element_type(ty).clone();
        let at = Spot::Flat(Leaf::Var {
            name: AT.to_string(),
            ty: HirType::U64,
        });
        let body = self.nested(|this| {
            let callee = HirExpr::new(
                HirExprKind::Variable(function.to_string()),
                HirType::Void,
                span,
            );
            let call = HirExprKind::Call {
                callee: Box::new(callee),
                args: inputs.to_vec(),
            };
            let call = HirExpr::new(call, element.clone(), span);
            let (value, moving) = this.both(&call)?;
            this.em.write_element(name, ty, &at, &leaf(value), false);
            if let Some(moving) = moving {
                this.em
                    .write_element(&tangent_of(name), ty, &at, &leaf(moving), false);
            }
            Ok(())
        })?;
        let count = emit::element_count(&like, span);
        self.em.for_each(AT.to_string(), count, body);
        Ok(())
    }
}

/// The iterator of a loop over the elements of a traversal.
const AT: &str = "__ad_at";

fn borrowed(expr: HirExpr) -> HirExpr {
    let (ty, span) = (expr.ty.clone(), expr.span);
    let kind = HirExprKind::Reference {
        operand: Box::new(expr),
        mutable: false,
    };
    let ty = HirType::Reference {
        inner: Box::new(ty),
        mutable: false,
    };
    HirExpr::new(kind, ty, span)
}

/// `arg`, written in the body of `closure`, as the traversal's loop over `tensors` writes it.
fn outside(arg: &HirExpr, closure: &HirClosure, tensors: &[&HirExpr]) -> HirExpr {
    let captured = |name: &String| {
        let mut captures = closure.captures.iter();
        captures.find(|capture| capture.name == *name && capture.borrowed)
    };
    match &arg.kind {
        HirExprKind::Variable(name) => {
            let element = closure.params.iter().position(|param| param.name == *name);
            if let Some(tensor) = element.and_then(|index| tensors.get(index)) {
                let at = HirExpr::new(
                    HirExprKind::Variable(AT.to_string()),
                    HirType::U64,
                    arg.span,
                );
                let kind = HirExprKind::TensorIndex {
                    object: Box::new((*tensor).clone()),
                    axes: vec![HirTensorAxis::Flat(at)],
                };
                return HirExpr::new(kind, arg.ty.clone(), arg.span);
            }
            match captured(name) {
                Some(capture) => borrowed(HirExpr::new(
                    arg.kind.clone(),
                    capture.ty.referent().clone(),
                    arg.span,
                )),
                None => arg.clone(),
            }
        }
        // What a closure captured by borrow is the owner itself out here.
        HirExprKind::Deref { operand } => match &operand.kind {
            HirExprKind::Variable(name) if captured(name).is_some() => {
                HirExpr::new(operand.kind.clone(), arg.ty.clone(), arg.span)
            }
            _ => arg.clone(),
        },
        HirExprKind::Reference { operand, mutable } => {
            let kind = HirExprKind::Reference {
                operand: Box::new(outside(operand, closure, tensors)),
                mutable: *mutable,
            };
            HirExpr::new(kind, arg.ty.clone(), arg.span)
        }
        _ => arg.clone(),
    }
}

/// The variant and the payload slot `binding` reads in `arm`.
pub(super) fn slot_of(arm: &HirMatchArm, binding: &HirMatchBinding) -> Option<(usize, usize)> {
    let [HirMatchTest::Tag { tag }] = arm.tests.as_slice() else {
        return None;
    };
    let [path] = binding.paths.as_slice() else {
        return None;
    };
    match path.as_slice() {
        [HirPatternStep::EnumPayload { slot, .. }] => Some((*tag as usize, *slot)),
        _ => None,
    }
}
