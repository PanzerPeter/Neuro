//! Which values of a first derivative have a tangent, settled per function to a fixpoint.

use std::collections::HashSet;

use neuro_hir::{HirExpr, HirExprKind, HirItem, HirMathOp, HirSortKind, HirStmt, HirType};

use crate::LoweringError;
use crate::autodiff::callee;
use crate::autodiff::emit::{STACK_PUSH, STACK_TAKE};
use crate::autodiff::names::Reads;
use crate::autodiff::regions::Task;
use crate::autodiff::tape::{CLONE_METHOD, is_float_valued};

use super::operations::unruled;
use super::statements::slot_of;
use super::{Activity, Called, Key, Pass, full, operands, root, tail, written};

impl<'s, 'f> Pass<'s, 'f> {
    pub(super) fn settle(&mut self, body: &[HirStmt]) -> Result<(), LoweringError> {
        loop {
            self.changed = false;
            self.flow(body)?;
            if !self.changed {
                return Ok(());
            }
        }
    }

    fn note(&mut self, name: &str, ty: &HirType, activity: Activity) {
        let activity = match full(ty) {
            every if self.dense && every.is_aggregate() => every,
            _ => activity,
        };
        if activity == Activity::Constant {
            return;
        }
        let held = self.env.entry(name.to_string()).or_default();
        let joined = held.clone().join(activity);
        if *held != joined {
            *held = joined;
            self.changed = true;
        }
    }

    pub(super) fn held(&self, name: &str) -> Activity {
        self.env.get(name).cloned().unwrap_or_default()
    }

    fn flow(&mut self, stmts: &[HirStmt]) -> Result<(), LoweringError> {
        for stmt in stmts {
            match stmt {
                HirStmt::VarDecl {
                    name,
                    ty,
                    init: Some(init),
                    ..
                } => {
                    let activity = self.activity(init)?;
                    self.note(name, ty, activity);
                }
                HirStmt::Assign { place, value, .. }
                | HirStmt::TensorCompoundAssign { place, value, .. } => {
                    let activity = self.activity(value)?;
                    if let Some(name) = written(place) {
                        self.note(name, &value.ty, activity);
                    }
                }
                HirStmt::Return {
                    value: Some(value), ..
                } => {
                    let activity = self.activity(value)?;
                    self.returns = std::mem::take(&mut self.returns).join(activity);
                }
                HirStmt::If {
                    then_block,
                    else_if_blocks,
                    else_block,
                    ..
                } => {
                    self.flow(then_block)?;
                    for (_, block) in else_if_blocks {
                        self.flow(block)?;
                    }
                    self.flow(else_block.as_deref().unwrap_or_default())?;
                }
                HirStmt::While { body, .. } | HirStmt::ForRange { body, .. } => self.flow(body)?,
                HirStmt::Expr(expr) => {
                    let _ = self.activity(expr)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub(super) fn reads_active(&self, expr: &HirExpr) -> bool {
        let mut reads = Reads::default();
        reads.add(expr);
        reads.names.iter().any(|name| self.env.contains_key(name))
    }

    fn any(&mut self, exprs: &[&HirExpr]) -> Result<Activity, LoweringError> {
        let mut joined = Activity::Constant;
        for expr in exprs {
            joined = joined.join(self.activity(expr)?);
        }
        Ok(joined)
    }

    pub(super) fn each(&mut self, exprs: &[HirExpr]) -> Result<Vec<Activity>, LoweringError> {
        exprs.iter().map(|expr| self.activity(expr)).collect()
    }

    pub(super) fn activity(&mut self, expr: &HirExpr) -> Result<Activity, LoweringError> {
        let activity = match &expr.kind {
            HirExprKind::Variable(name) => self.held(name),
            HirExprKind::Reference { operand, .. } | HirExprKind::Deref { operand } => {
                self.activity(operand)?
            }
            HirExprKind::TupleIndex { object, index } => {
                self.activity(object)?.part(*index, &expr.ty)
            }
            HirExprKind::FieldAccess { object, field } => match self.field(object, field) {
                Some(index) => self.activity(object)?.part(index, &expr.ty),
                None => Activity::Constant,
            },
            HirExprKind::Index { object, .. } => self.activity(object)?.part(0, &expr.ty),
            HirExprKind::TupleLiteral { elements } => Activity::of_parts(self.each(elements)?),
            HirExprKind::StructLiteral { name, fields, .. } if callee::is_record(name) => {
                let mut parts = Vec::with_capacity(fields.len());
                for field in fields {
                    parts.push(self.activity(&field.value)?);
                }
                Activity::of_parts(parts)
            }
            HirExprKind::EnumConstruct {
                enum_name,
                tag,
                payload,
                ..
            } if callee::is_record(enum_name) => {
                let mut variants = vec![Activity::Constant; *tag as usize];
                variants.push(Activity::of_parts(self.each(payload)?));
                Activity::of_parts(variants)
            }
            HirExprKind::Block { stmts } => {
                self.flow(stmts)?;
                self.tail_activity(stmts)?
            }
            HirExprKind::If {
                then_block,
                else_block,
                ..
            } => {
                let otherwise = else_block.as_deref().unwrap_or_default();
                self.flow(then_block)?;
                self.flow(otherwise)?;
                let first = self.tail_activity(then_block)?;
                first.join(self.tail_activity(otherwise)?)
            }
            HirExprKind::Loop { body, .. } => {
                self.flow(body)?;
                Activity::Constant
            }
            HirExprKind::Match { scrutinee, arms } => {
                let whole = self.activity(scrutinee)?;
                for arm in arms {
                    for binding in &arm.bindings {
                        if let Some((variant, slot)) = slot_of(arm, binding) {
                            let part = whole.payload(variant, slot, &binding.ty);
                            self.note(&binding.name, &binding.ty, part);
                        }
                    }
                    let _ = self.activity(&arm.body)?;
                }
                Activity::Constant
            }
            HirExprKind::Call { callee, args } => self.call_activity(callee, args, expr)?,
            HirExprKind::TensorApply {
                receiver,
                operand,
                callee,
                ..
            } => match self.traversed(receiver, operand.as_deref(), callee)? {
                Some((function, inputs)) => {
                    let inputs = self.each(&inputs)?;
                    self.instance(&function, inputs)?.result
                }
                None => Activity::Constant,
            },
            HirExprKind::TensorSort { receiver, kind, .. } => {
                let whole = self.activity(receiver)?;
                match kind {
                    HirSortKind::Values => whole,
                    HirSortKind::Indices => Activity::Constant,
                    HirSortKind::TopK(_) => Activity::of_parts(vec![whole, Activity::Constant]),
                }
            }
            HirExprKind::Math {
                op: HirMathOp::Sign | HirMathOp::IsNan,
                ..
            }
            | HirExprKind::TensorDetach { .. }
            | HirExprKind::TensorFill { .. }
            | HirExprKind::TensorRandom { .. } => Activity::Constant,
            _ => match operands(expr) {
                Some(operands) => self.any(&operands)?,
                None if is_float_valued(&expr.ty) && self.reads_active(expr) => {
                    return Err(unruled(expr));
                }
                None => Activity::Constant,
            },
        };
        Ok(match activity {
            Activity::Whole if !is_float_valued(&expr.ty) => Activity::Constant,
            other => other,
        })
    }

    fn tail_activity(&mut self, stmts: &[HirStmt]) -> Result<Activity, LoweringError> {
        match tail(stmts) {
            Some((value, _)) => self.activity(value),
            None => Ok(Activity::Constant),
        }
    }

    fn call_activity(
        &mut self,
        callee: &HirExpr,
        args: &[HirExpr],
        expr: &HirExpr,
    ) -> Result<Activity, LoweringError> {
        match self.called(callee, args) {
            Called::Fence => Ok(Activity::Constant),
            Called::Region(task, _) => match (task, args) {
                (Task::Add, [into, value, ..]) => {
                    let activity = self.activity(value)?;
                    if let Some(name) = root(into) {
                        self.note(name, &value.ty, activity);
                    }
                    Ok(Activity::Constant)
                }
                (Task::Pick, [object, ..]) => self.activity(object),
                _ => Ok(Activity::Constant),
            },
            Called::Method(object, CLONE_METHOD) => self.activity(object),
            Called::Method(object, STACK_TAKE) => Ok(self.activity(object)?.part(0, &expr.ty)),
            Called::Method(object, STACK_PUSH) => {
                let element = Activity::of_parts(self.each(args)?);
                if let Some(name) = root(object)
                    && full(&object.ty).is_aggregate()
                {
                    self.note(name, &object.ty, element);
                }
                Ok(Activity::Constant)
            }
            Called::Method(..) => Ok(Activity::Constant),
            Called::Derivative(name) => {
                let inputs = self.each(args)?;
                if inputs.iter().all(|input| *input == Activity::Constant) && !self.dense {
                    return Ok(Activity::Constant);
                }
                let instance = self.instance(name, inputs)?;
                for (arg, writes) in args.iter().zip(&instance.writes) {
                    if let Some(name) = root(arg).filter(|_| *writes) {
                        self.note(name, arg.ty.referent(), Activity::Whole);
                    }
                }
                Ok(instance.result)
            }
        }
    }

    /// Whether the generated function `name`, or the other of its pair, reaches one of them.
    fn recursive(&self, name: &str) -> Result<bool, LoweringError> {
        let known = |this: &Self| {
            let calls = this.functions.calls.borrow();
            calls.tangents.recursive.get(name).copied()
        };
        if let Some(known) = known(self) {
            return Ok(known);
        }
        // A pair shares a record, so one of it that recurs decides for both.
        let pair: Vec<String> = callee::pair_of(name);
        let mut seen: HashSet<String> = HashSet::new();
        let mut open = pair.clone();
        let mut recursive = false;
        while let Some(next) = open.pop() {
            let mut body = match self.item(&next)? {
                HirItem::Function(function) => function.body,
                HirItem::Closure(closure) => closure.body,
                _ => continue,
            };
            for reached in Reads::of(&mut body).names {
                recursive |= pair.contains(&reached);
                let generated = callee::is_derivative(&reached) || callee::is_closure(&reached);
                if generated && seen.insert(reached.clone()) {
                    open.push(reached);
                }
            }
        }
        let mut calls = self.functions.calls.borrow_mut();
        let _ = calls.tangents.recursive.insert(name.to_string(), recursive);
        Ok(recursive)
    }

    pub(super) fn key(&self, function: &str, inputs: Vec<Activity>) -> Result<Key, LoweringError> {
        Ok(Key {
            function: function.to_string(),
            inputs,
            dense: self.dense || self.recursive(function)?,
        })
    }

    /// The activity of the aggregate a place names.
    pub(super) fn place_activity(&self, expr: &HirExpr) -> Activity {
        match &expr.kind {
            HirExprKind::Variable(name) => self.held(name),
            HirExprKind::Reference { operand, .. } | HirExprKind::Deref { operand } => {
                self.place_activity(operand)
            }
            HirExprKind::TupleIndex { object, index } => {
                self.place_activity(object).part(*index, &expr.ty)
            }
            HirExprKind::FieldAccess { object, field } => match self.field(object, field) {
                Some(index) => self.place_activity(object).part(index, &expr.ty),
                None => Activity::Constant,
            },
            HirExprKind::Index { object, .. } => self.place_activity(object).part(0, &expr.ty),
            _ => Activity::Constant,
        }
    }
}
