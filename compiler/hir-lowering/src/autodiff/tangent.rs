//! The tangent of a first derivative: what a second one is made of.
//!
//! `H v` is the derivative of the gradient along `v`. So the Hessian-vector product runs the
//! first derivative's body with a *tangent* beside every float that depends on the
//! differentiated parameter: how fast that float changes as the parameter moves along `v`.
//! Nothing is run backwards a second time. The records, stacks and states the first derivative
//! keeps are kept here with their tangents in them, a callee's forward pass still runs once, and
//! `@checkpoint` saves what it saves in the first derivative.
//!
//! It reads the statements [`super::sweep`] emitted, not a tape, because those are what holds
//! the records. They are a closed set: one operation per binding, on operands that are names.
//!
//! - A number or a tensor has its tangent in a binding of its own ([`tangent_of`]).
//! - A tuple, a stack, a callee's record and a branch's are one binding still, of a type with
//!   the tangents of its parts after the parts ([`Pass::dual_type`]).
//! - A generated function gets a version taking and returning tangents, one per set of inputs
//!   that have one ([`Pass::instance`]).
//!
//! Which values have a tangent is settled first, per function, to a fixpoint. A recursive
//! function holds its own record, so it and what it calls keep a tangent for every float of an
//! aggregate instead.
//!
//! What a fence stops (`.detach()`, a `@no_grad` call, a random draw) has none.

use std::collections::{HashMap, HashSet};

use ast_types::BinaryOp;
use neuro_hir::{
    HirClosure, HirCollectionKind, HirEnum, HirEnumField, HirEnumVariant, HirExpr, HirExprKind,
    HirField, HirFieldInit, HirFunction, HirItem, HirMatchArm, HirMatchBinding, HirMatchTest,
    HirMathOp, HirParam, HirPatternStep, HirPlace, HirReduceOp, HirSortKind, HirStmt, HirStruct,
    HirTarget, HirTensorAxis, HirType,
};
use shared_types::Span;

use super::callee;
use super::emit::{self, Emitter, STACK_PUSH, STACK_TAKE};
use super::names::Reads;
use super::regions::{Part, Region, Task};
use super::rules;
use super::tape::{CLONE_METHOD, Functions, Leaf, Spot, is_float_valued};
use crate::LoweringError;

/// The prefix of the functions generated here. No user name contains `__`.
const TANGENT_PREFIX: &str = "__ad_tan";

/// Ends the name of a value's tangent, and of a record's field holding one.
const TANGENT_SUFFIX: &str = "__d";

/// Which floats of a value have a tangent.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub(super) enum Activity {
    #[default]
    Constant,
    /// A number or a tensor that has one.
    Whole,
    /// Per element of a tuple, field of a record, variant of a branch's record and slot of that,
    /// or for the one element type of a stack.
    Parts(Vec<Activity>),
    /// Every float of a generated struct or enum.
    All,
}

impl Activity {
    fn of_parts(parts: Vec<Activity>) -> Self {
        match parts.iter().all(|part| *part == Activity::Constant) {
            true => Activity::Constant,
            false => Activity::Parts(parts),
        }
    }

    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Activity::Constant, other) | (other, Activity::Constant) => other,
            (Activity::Parts(mut left), Activity::Parts(right)) => {
                left.resize(left.len().max(right.len()), Activity::Constant);
                for (left, right) in left.iter_mut().zip(right) {
                    *left = std::mem::take(left).join(right);
                }
                Activity::Parts(left)
            }
            (Activity::All, _) | (_, Activity::All) => Activity::All,
            _ => Activity::Whole,
        }
    }

    /// The activity of part `index`, of type `ty`.
    fn part(&self, index: usize, ty: &HirType) -> Self {
        match self {
            Activity::Parts(parts) => parts.get(index).cloned().unwrap_or_default(),
            Activity::All => full(ty),
            Activity::Constant | Activity::Whole => Activity::Constant,
        }
    }

    /// The same of payload slot `slot` of a variant.
    fn payload(&self, variant: usize, slot: usize, ty: &HirType) -> Self {
        match self {
            Activity::Parts(variants) => variants
                .get(variant)
                .map(|payload| payload.part(slot, ty))
                .unwrap_or_default(),
            other => other.part(slot, ty),
        }
    }

    fn is_aggregate(&self) -> bool {
        matches!(self, Activity::Parts(_) | Activity::All)
    }
}

/// A tangent for every float in a value of type `ty`.
fn full(ty: &HirType) -> Activity {
    match ty {
        _ if is_float_valued(ty) => Activity::Whole,
        HirType::Tuple(parts) => Activity::of_parts(parts.iter().map(full).collect()),
        HirType::Collection {
            kind: HirCollectionKind::Vec,
            args,
        } if args.iter().any(|arg| full(arg).is_aggregate()) => {
            Activity::of_parts(args.iter().map(full).collect())
        }
        HirType::Struct(name) | HirType::Enum(name) if callee::is_record(name) => Activity::All,
        _ => Activity::Constant,
    }
}

/// The binding holding the tangent of the number or tensor `name`.
fn tangent_of(name: &str) -> String {
    format!("{name}{TANGENT_SUFFIX}")
}

/// A generated function called for inputs with these activities.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    function: String,
    inputs: Vec<Activity>,
    /// Whether its aggregates keep a tangent for every float.
    dense: bool,
}

#[derive(Clone)]
struct Instance {
    name: String,
    result: Activity,
    /// Whether it adds a tangent into each parameter.
    writes: Vec<bool>,
    env: HashMap<String, Activity>,
    emitted: bool,
}

/// The functions and types generated here so far.
#[derive(Default)]
pub(super) struct Tangents {
    instances: HashMap<Key, Instance>,
    types: HashMap<(String, Activity), String>,
    recursive: HashMap<String, bool>,
}

/// A first derivative whose tangent is wanted.
pub(super) struct Gradient<'a> {
    pub(super) stmts: &'a [HirStmt],
    /// The binding or parameter that moves, and the parameter holding its tangent.
    pub(super) seed: &'a str,
    pub(super) direction: &'a HirParam,
    pub(super) params: &'a [HirParam],
    /// The gradient, whose tangent is returned.
    pub(super) value: &'a Leaf,
}

/// The body giving how fast `gradient` changes along its direction.
pub(super) fn product(
    functions: &Functions<'_>,
    gradient: &Gradient<'_>,
    span: Span,
) -> Result<Vec<HirStmt>, LoweringError> {
    let mut pass = Pass::new(functions, span, false);
    let _ = pass.env.insert(gradient.seed.to_string(), Activity::Whole);
    pass.settle(gradient.stmts)?;
    let direction = HirExprKind::Variable(gradient.direction.name.clone());
    let direction = HirExpr::new(direction, gradient.direction.ty.clone(), span);
    match gradient.params.iter().any(|p| p.name == gradient.seed) {
        true => pass.em.declare(tangent_of(gradient.seed), direction),
        false => pass.seed = Some((gradient.seed.to_string(), direction)),
    }
    pass.stmts(gradient.stmts)?;
    let moves = gradient.value.var_name();
    let value = match moves.filter(|name| pass.env.get(*name) == Some(&Activity::Whole)) {
        Some(name) => Leaf::Var {
            name: tangent_of(name),
            ty: gradient.value.ty().clone(),
        },
        None => pass.em.zeros(gradient.value)?,
    };
    pass.em.push(HirStmt::Return {
        value: Some(emit::operand_owned(&value, span)),
        span,
    });
    Ok(live(pass.em.stmts))
}

/// One function being given its tangents.
struct Pass<'s, 'f> {
    functions: &'s Functions<'f>,
    em: Emitter,
    env: HashMap<String, Activity>,
    /// Whether `env` changed since it was last walked.
    changed: bool,
    returns: Activity,
    dense: bool,
    /// The binding that moves, and its tangent, where that is no parameter.
    seed: Option<(String, HirExpr)>,
    /// The positions the last statement found the extremes of a tensor along an axis at.
    positions: Option<(HirExpr, HirReduceOp, Option<usize>, Leaf)>,
}

fn malformed(detail: &str) -> LoweringError {
    LoweringError::Malformed {
        detail: format!("second derivative: {detail}"),
    }
}

/// Every operation the sweep emits has a rule, so this is a missing one.
fn unruled(expr: &HirExpr) -> LoweringError {
    let shown = format!("{:?}", expr.kind);
    let name = shown.split([' ', '(']).next().unwrap_or_default();
    malformed(&format!("no tangent rule for `{name}`"))
}

/// The operands of an operation giving a number or a tensor that the result depends on
/// differentiably. `None` for an expression that is no such operation.
fn operands(expr: &HirExpr) -> Option<Vec<&HirExpr>> {
    Some(match &expr.kind {
        HirExprKind::Binary { left, right, .. } => vec![left, right],
        HirExprKind::Unary { operand, .. } | HirExprKind::Math { operand, .. } => vec![operand],
        HirExprKind::Cast { value } => vec![value],
        HirExprKind::TensorReduce { receiver, .. }
        | HirExprKind::TensorShapeCast { receiver, .. } => vec![receiver],
        HirExprKind::TensorLiteral { elements } => elements.iter().collect(),
        HirExprKind::TensorEinsum { operands, .. } => operands.iter().collect(),
        HirExprKind::TensorJoin { parts, .. } => parts.iter().collect(),
        HirExprKind::TensorIndex { object, .. } | HirExprKind::TensorGather { object, .. } => {
            vec![object]
        }
        HirExprKind::TensorSelect {
            on_true, on_false, ..
        } => vec![on_true, on_false],
        _ => return None,
    })
}

/// The binding `expr` names or borrows.
fn root(expr: &HirExpr) -> Option<&str> {
    match &expr.kind {
        HirExprKind::Variable(name) => Some(name),
        HirExprKind::Reference { operand, .. } | HirExprKind::Deref { operand } => root(operand),
        _ => None,
    }
}

/// What a write changes.
fn written(place: &HirPlace) -> Option<&str> {
    match place {
        HirPlace::Var { name, .. } => Some(name),
        HirPlace::TensorIndex { object, .. } => root(object),
        HirPlace::Deref { pointer, .. } => root(pointer),
        _ => None,
    }
}

/// `expr`, an operand, as a tape leaf.
fn leaf(expr: HirExpr) -> Leaf {
    match expr.kind {
        HirExprKind::Variable(name) => Leaf::Var { name, ty: expr.ty },
        HirExprKind::Reference {
            operand,
            mutable: false,
        } if matches!(operand.kind, HirExprKind::Variable(_)) => leaf(*operand),
        _ => Leaf::Const(expr),
    }
}

/// The last statement's value, and the statements before it.
fn tail(stmts: &[HirStmt]) -> Option<(&HirExpr, &[HirStmt])> {
    match stmts.split_last() {
        Some((HirStmt::Expr(value), before)) => Some((value, before)),
        _ => None,
    }
}

fn same_shape(a: &HirType, b: &HirType) -> bool {
    match (a.referent(), b.referent()) {
        (HirType::Tensor { shape: a, .. }, HirType::Tensor { shape: b, .. }) => a == b,
        (a, b) => !matches!(
            (a, b),
            (HirType::Tensor { .. }, _) | (_, HirType::Tensor { .. })
        ),
    }
}

/// What a call reaches.
enum Called<'e> {
    Derivative(&'e str),
    Region(Task, Option<Box<Region>>),
    Method(&'e HirExpr, &'e str),
    /// A `@no_grad` function, or anything else a derivative treats as one value.
    Fence,
}

/// The same value with its tangent: what is stored in an aggregate or assigned.
type Both = (HirExpr, Option<HirExpr>);

impl<'s, 'f> Pass<'s, 'f> {
    fn new(functions: &'s Functions<'f>, span: Span, dense: bool) -> Self {
        Self {
            functions,
            em: Emitter::of_tangents(span, functions.regions()),
            env: HashMap::new(),
            changed: false,
            returns: Activity::Constant,
            dense,
            seed: None,
            positions: None,
        }
    }

    // ---- Which values have a tangent ----

    fn settle(&mut self, body: &[HirStmt]) -> Result<(), LoweringError> {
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

    fn held(&self, name: &str) -> Activity {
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

    fn reads_active(&self, expr: &HirExpr) -> bool {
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

    fn each(&mut self, exprs: &[HirExpr]) -> Result<Vec<Activity>, LoweringError> {
        exprs.iter().map(|expr| self.activity(expr)).collect()
    }

    fn activity(&mut self, expr: &HirExpr) -> Result<Activity, LoweringError> {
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

    fn called<'e>(&self, callee: &'e HirExpr, args: &[HirExpr]) -> Called<'e> {
        match &callee.kind {
            HirExprKind::FieldAccess { object, field } => Called::Method(object, field),
            HirExprKind::Variable(name) => {
                if let Some(helper) = self.functions.regions().helper(name) {
                    let first = match helper.task {
                        Task::Pick => 1,
                        Task::Add | Task::First => 2,
                    };
                    let rest = args.iter().skip(first).cloned().map(leaf).collect();
                    let region = helper.region(rest, self.em.span());
                    return Called::Region(helper.task, region.map(Box::new));
                }
                match callee::is_derivative(name) {
                    true => Called::Derivative(name),
                    false => Called::Fence,
                }
            }
            _ => Called::Fence,
        }
    }

    // ---- Generated functions and types ----

    fn item(&self, name: &str) -> Result<HirItem, LoweringError> {
        self.functions
            .calls
            .borrow()
            .item(name)
            .cloned()
            .ok_or_else(|| malformed(&format!("'{name}' was never generated")))
    }

    /// The position of the field `field` of the record `object` holds.
    fn field(&self, object: &HirExpr, field: &str) -> Option<usize> {
        let HirType::Struct(name) = object.ty.referent() else {
            return None;
        };
        match self.item(name).ok()? {
            HirItem::Struct(record) => record.fields.iter().position(|f| f.name == field),
            _ => None,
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

    fn key(&self, function: &str, inputs: Vec<Activity>) -> Result<Key, LoweringError> {
        Ok(Key {
            function: function.to_string(),
            inputs,
            dense: self.dense || self.recursive(function)?,
        })
    }

    /// What the version of `function` for `inputs` returns and adds into.
    fn instance(&self, function: &str, inputs: Vec<Activity>) -> Result<Instance, LoweringError> {
        let key = self.key(function, inputs)?;
        let known = |key: &Key| {
            let calls = self.functions.calls.borrow();
            calls.tangents.instances.get(key).cloned()
        };
        if let Some(instance) = known(&key) {
            return Ok(instance);
        }
        let HirItem::Function(callee) = self.item(function)? else {
            return Err(malformed("a call of a generated item that is no function"));
        };
        let sum = |param: &HirParam| matches!(param.ty, HirType::Reference { mutable: true, .. });
        let mut instance = Instance {
            name: String::new(),
            result: full(&callee.return_type),
            writes: callee.params.iter().map(sum).collect(),
            env: HashMap::new(),
            emitted: false,
        };
        {
            let mut calls = self.functions.calls.borrow_mut();
            let instances = &mut calls.tangents.instances;
            instance.name = format!("{TANGENT_PREFIX}{}", instances.len());
            // A dense one is known before its body is, which is what recursion meets.
            let _ = instances.insert(key.clone(), instance.clone());
        }
        let mut pass = Pass::new(self.functions, callee.span, key.dense);
        for (param, activity) in callee.params.iter().zip(&key.inputs) {
            if *activity != Activity::Constant {
                let _ = pass.env.insert(param.name.clone(), activity.clone());
            }
        }
        pass.settle(&callee.body)?;
        if !key.dense {
            instance.result = pass.returns;
            for (param, writes) in callee.params.iter().zip(&mut instance.writes) {
                *writes &= pass.env.contains_key(&param.name);
            }
        }
        instance.env = pass.env;
        let mut calls = self.functions.calls.borrow_mut();
        let _ = calls.tangents.instances.insert(key, instance.clone());
        Ok(instance)
    }

    /// Generate the version of `function` for `inputs`, once.
    fn generate(&self, function: &str, inputs: Vec<Activity>) -> Result<Instance, LoweringError> {
        let instance = self.instance(function, inputs.clone())?;
        if instance.emitted {
            return Ok(instance);
        }
        let key = self.key(function, inputs)?;
        {
            let mut calls = self.functions.calls.borrow_mut();
            if let Some(held) = calls.tangents.instances.get_mut(&key) {
                held.emitted = true;
            }
        }
        let HirItem::Function(callee) = self.item(function)? else {
            return Err(malformed("a call of a generated item that is no function"));
        };
        let mut pass = Pass::new(self.functions, callee.span, key.dense);
        pass.env = instance.env.clone();
        pass.returns = instance.result.clone();
        pass.stmts(&callee.body)?;
        let mut params = Vec::with_capacity(callee.params.len());
        let mut moving = Vec::new();
        for (param, activity) in callee.params.iter().zip(&key.inputs) {
            params.push(HirParam {
                ty: self.dual_type(&param.ty, activity)?,
                ..param.clone()
            });
            if *activity == Activity::Whole {
                moving.push(HirParam {
                    name: tangent_of(&param.name),
                    ..param.clone()
                });
            }
        }
        params.extend(moving);
        let generated = HirFunction {
            name: instance.name.clone(),
            params,
            return_type: self.returned(&callee.return_type, &instance.result)?,
            body: live(pass.em.stmts),
            result_extents: Vec::new(),
            target: HirTarget::Host,
            span: callee.span,
        };
        let mut calls = self.functions.calls.borrow_mut();
        calls.add(HirItem::Function(generated));
        Ok(instance)
    }

    /// What a function returning `ty` returns here.
    fn returned(&self, ty: &HirType, activity: &Activity) -> Result<HirType, LoweringError> {
        match activity {
            Activity::Whole => Ok(HirType::Tuple(vec![ty.clone(), ty.clone()])),
            other => self.dual_type(ty, other),
        }
    }

    /// The type of a value of type `ty` holding its tangents, those of an aggregate's own
    /// numbers and tensors after its parts.
    fn dual_type(&self, ty: &HirType, activity: &Activity) -> Result<HirType, LoweringError> {
        if !activity.is_aggregate() {
            return Ok(ty.clone());
        }
        match ty {
            HirType::Tuple(parts) => {
                let mut types = Vec::with_capacity(parts.len());
                for (index, part) in parts.iter().enumerate() {
                    types.push(self.dual_type(part, &activity.part(index, part))?);
                }
                types.extend(moving(parts.iter(), activity).cloned());
                Ok(HirType::Tuple(types))
            }
            HirType::Collection { kind, args } => {
                let mut types = Vec::with_capacity(args.len());
                for (index, arg) in args.iter().enumerate() {
                    types.push(self.dual_type(arg, &activity.part(index, arg))?);
                }
                Ok(HirType::Collection {
                    kind: *kind,
                    args: types,
                })
            }
            HirType::Struct(name) => self.dual_item(name, activity).map(HirType::Struct),
            HirType::Enum(name) => self.dual_item(name, activity).map(HirType::Enum),
            _ => Err(malformed("an aggregate that is not generated")),
        }
    }

    fn dual_item(&self, name: &str, activity: &Activity) -> Result<String, LoweringError> {
        let key = (name.to_string(), activity.clone());
        {
            let mut calls = self.functions.calls.borrow_mut();
            let types = &mut calls.tangents.types;
            if let Some(known) = types.get(&key) {
                return Ok(known.clone());
            }
            let made = format!("{name}{TANGENT_SUFFIX}{}", types.len());
            let _ = types.insert(key.clone(), made);
        }
        let made = {
            let calls = self.functions.calls.borrow();
            calls.tangents.types.get(&key).cloned().unwrap_or_default()
        };
        let item = match self.item(name)? {
            HirItem::Struct(record) => {
                let types: Vec<&HirType> = record.fields.iter().map(|f| &f.ty).collect();
                let mut fields = Vec::with_capacity(types.len());
                for (index, field) in record.fields.iter().enumerate() {
                    fields.push(HirField {
                        ty: self.dual_type(&field.ty, &activity.part(index, &field.ty))?,
                        ..field.clone()
                    });
                }
                for (index, field) in record.fields.iter().enumerate() {
                    if activity.part(index, &field.ty) == Activity::Whole {
                        fields.push(HirField {
                            name: tangent_of(&field.name),
                            ..field.clone()
                        });
                    }
                }
                HirItem::Struct(HirStruct {
                    name: made.clone(),
                    written_name: made.clone(),
                    fields,
                    span: record.span,
                })
            }
            HirItem::Enum(record) => {
                let mut variants = Vec::with_capacity(record.variants.len());
                for (tag, variant) in record.variants.iter().enumerate() {
                    let part = |slot: usize, ty: &HirType| activity.payload(tag, slot, ty);
                    let mut fields = Vec::with_capacity(variant.fields.len());
                    for (slot, field) in variant.fields.iter().enumerate() {
                        fields.push(HirEnumField {
                            ty: self.dual_type(&field.ty, &part(slot, &field.ty))?,
                            ..field.clone()
                        });
                    }
                    let whole = variant.fields.iter().enumerate();
                    fields.extend(
                        whole
                            .filter(|(slot, field)| part(*slot, &field.ty) == Activity::Whole)
                            .map(|(_, field)| field.clone()),
                    );
                    variants.push(HirEnumVariant {
                        fields,
                        ..variant.clone()
                    });
                }
                HirItem::Enum(HirEnum {
                    name: made.clone(),
                    variants,
                    span: record.span,
                })
            }
            _ => return Err(malformed("a record that is no type")),
        };
        self.functions.calls.borrow_mut().add(item);
        Ok(made)
    }

    /// For a traversal of a generated closure: the forward function it calls, and the
    /// inputs of that call for an element, each element standing as a read of its tensor at
    /// offset [`AT`]. `None` for a `@no_grad` function, which has no tangent.
    fn traversed(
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

    // ---- Emission ----

    fn block(&mut self, stmts: &[HirStmt]) -> Result<Vec<HirStmt>, LoweringError> {
        self.nested(|this| this.stmts(stmts))
    }

    fn nested(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<(), LoweringError>,
    ) -> Result<Vec<HirStmt>, LoweringError> {
        let outer = std::mem::take(&mut self.em.stmts);
        let done = body(self);
        let inner = std::mem::replace(&mut self.em.stmts, outer);
        done.map(|()| inner)
    }

    fn stmts(&mut self, stmts: &[HirStmt]) -> Result<(), LoweringError> {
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

    fn bind(&mut self, name: &str, mutable: bool, init: HirExpr) {
        match mutable {
            true => self.em.declare_mut(name.to_string(), init),
            false => self.em.declare(name.to_string(), init),
        }
    }

    /// Declare `name` holding `init`, and its tangent where it has one.
    fn declare(&mut self, name: &str, mutable: bool, init: &HirExpr) -> Result<(), LoweringError> {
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
    fn derivative(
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

    /// `expr` and its tangent as the tuple a function or a block gives both by.
    fn pair(&mut self, expr: &HirExpr) -> Result<HirExpr, LoweringError> {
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
    fn both(&mut self, expr: &HirExpr) -> Result<Both, LoweringError> {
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
    fn tangent(&mut self, expr: &HirExpr) -> Result<Option<Leaf>, LoweringError> {
        if self.activity(expr)? != Activity::Whole {
            return Ok(None);
        }
        Ok(self.both(expr)?.1.map(leaf))
    }

    /// `expr` and its tangent when it reads a place, copies one or takes a record off a stack.
    fn place(&self, expr: &HirExpr) -> Result<Option<Both>, LoweringError> {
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

    /// The activity of the aggregate a place names.
    fn place_activity(&self, expr: &HirExpr) -> Activity {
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

    /// `expr` alone, with the aggregates it reads at the types they have here.
    fn value(&mut self, expr: &HirExpr) -> Result<HirExpr, LoweringError> {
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
    fn converted(&mut self, expr: &HirExpr, want: &Activity) -> Result<HirExpr, LoweringError> {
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

    /// A `.topk()` with the tangent of its values, read where it found them.
    fn top(&mut self, expr: &HirExpr, ty: &HirType) -> Result<HirExpr, LoweringError> {
        let HirExprKind::TensorSort { receiver, axis, .. } = &expr.kind else {
            return Err(malformed("an aggregate that is no `.topk()`"));
        };
        let HirType::Tuple(types) = &expr.ty else {
            return Err(malformed("a `.topk()` that is no pair"));
        };
        let (Some(moving), [values_ty, indices_ty]) = (self.tangent(receiver)?, types.as_slice())
        else {
            return Err(malformed("a `.topk()` of nothing that moves"));
        };
        let name = self.em.fresh();
        self.em.declare(name.clone(), expr.clone());
        let whole = Leaf::Var {
            name,
            ty: expr.ty.clone(),
        };
        let values = self.em.tuple_field(&whole, 0, values_ty.clone());
        let indices = self.em.tuple_field(&whole, 1, indices_ty.clone());
        let picked = self.along(&moving, indices.clone(), *axis, values_ty);
        let elements = [values, indices, picked]
            .iter()
            .map(|part| emit::operand_owned(part, expr.span))
            .collect();
        let kind = HirExprKind::TupleLiteral { elements };
        Ok(HirExpr::new(kind, ty.clone(), expr.span))
    }

    /// The elements of `tensor` at the positions `indices` holds along `axis`.
    fn along(&mut self, tensor: &Leaf, indices: Leaf, axis: usize, ty: &HirType) -> Leaf {
        let region = Region {
            part: Part::Along { indices, axis },
            ty: ty.clone(),
        };
        self.em
            .read_element(tensor, &Spot::Region(Box::new(region)))
    }

    // ---- The tangent of each operation ----

    fn zero_of(&mut self, operand: &HirExpr) -> Result<HirExpr, LoweringError> {
        let zero = self.em.zeros(&leaf(operand.clone()))?;
        Ok(emit::operand(&zero, operand.span))
    }

    /// `moving`, the tangent of one operand of a sum, as the tangent of the whole, `made`.
    fn stretched(&mut self, moving: &Leaf, made: &Leaf) -> Result<Leaf, LoweringError> {
        if same_shape(moving.ty(), made.ty()) {
            return Ok(Leaf::Const(emit::copied(moving, self.em.span())));
        }
        let zeros = self.em.zeros(made)?;
        Ok(self
            .em
            .apply(BinaryOp::Add, &zeros, moving, made.value_ty()))
    }

    /// The tangent of `expr`, an operation bound to `made`. `None` when it is zero.
    fn derive(&mut self, expr: &HirExpr, made: &Leaf) -> Result<Option<Leaf>, LoweringError> {
        let span = expr.span;
        let ty = made.value_ty().clone();
        // An operation linear in its one operand is the same operation on the tangent.
        let linear = |operand: &Leaf| Box::new(emit::operand(operand, span));
        let kind = match &expr.kind {
            HirExprKind::Binary { op, left, right } => {
                return self.binary(*op, [left, right], made);
            }
            HirExprKind::Math { op, operand, args } => {
                let Some(moving) = self.tangent(operand)? else {
                    return Ok(None);
                };
                // The derivative of an elementwise function is a factor per element, so it
                // takes a tangent forward as it takes an adjoint back.
                let args: Vec<Leaf> = args.iter().cloned().map(leaf).collect();
                let operand = leaf((**operand).clone());
                let moved = rules::math(&mut self.em, *op, &operand, &args, made, &moving)?;
                return Ok(Some(moved));
            }
            HirExprKind::TensorReduce {
                receiver,
                op: op @ (HirReduceOp::Max | HirReduceOp::Min),
                axis,
            } => {
                let Some(moving) = self.tangent(receiver)? else {
                    return Ok(None);
                };
                return self.extreme(receiver, *op, *axis, &moving, made).map(Some);
            }
            HirExprKind::TensorSort {
                receiver,
                axis,
                descending,
                ..
            } => {
                let Some(moving) = self.tangent(receiver)? else {
                    return Ok(None);
                };
                let order = HirExprKind::TensorSort {
                    receiver: receiver.clone(),
                    kind: HirSortKind::Indices,
                    axis: *axis,
                    descending: *descending,
                };
                let order = self.em.bind(order, super::tape::positions_of(&ty));
                return Ok(Some(self.along(&moving, order, *axis, &ty)));
            }
            HirExprKind::TensorEinsum {
                operands,
                inputs,
                output,
                extents,
            } => {
                let mut total = None;
                for (index, operand) in operands.iter().enumerate() {
                    let Some(moving) = self.tangent(operand)? else {
                        continue;
                    };
                    let mut operands = operands.clone();
                    operands[index] = *linear(&moving);
                    let kind = HirExprKind::TensorEinsum {
                        operands,
                        inputs: inputs.clone(),
                        output: output.clone(),
                        extents: extents.clone(),
                    };
                    let term = self.em.bind(kind, ty.clone());
                    total = Some(match total {
                        Some(total) => self.em.apply(BinaryOp::Add, &total, &term, &ty),
                        None => term,
                    });
                }
                return Ok(total);
            }
            HirExprKind::TensorLiteral { elements } => {
                let mut moving = Vec::with_capacity(elements.len());
                for element in elements {
                    moving.push(match self.tangent(element)? {
                        Some(moving) => *linear(&moving),
                        None => self.em.zero(element.ty.referent())?,
                    });
                }
                HirExprKind::TensorLiteral { elements: moving }
            }
            HirExprKind::TensorJoin {
                parts,
                axis,
                new_axis,
            } => {
                let mut moving = Vec::with_capacity(parts.len());
                for part in parts {
                    moving.push(match self.tangent(part)? {
                        Some(moving) => *linear(&moving),
                        None => self.zero_of(part)?,
                    });
                }
                HirExprKind::TensorJoin {
                    parts: moving,
                    axis: *axis,
                    new_axis: *new_axis,
                }
            }
            HirExprKind::TensorSelect {
                mask,
                on_true,
                on_false,
            } => {
                let mut sides = Vec::with_capacity(2);
                for side in [on_true, on_false] {
                    sides.push(match self.tangent(side)? {
                        Some(moving) => linear(&moving),
                        None => Box::new(self.zero_of(side)?),
                    });
                }
                let [on_true, on_false] = <[Box<HirExpr>; 2]>::try_from(sides)
                    .map_err(|_| malformed("a select without two sides"))?;
                HirExprKind::TensorSelect {
                    mask: mask.clone(),
                    on_true,
                    on_false,
                }
            }
            HirExprKind::If {
                condition,
                then_block,
                else_block,
                ..
            } => {
                let mut sides = Vec::with_capacity(2);
                for side in [
                    then_block.as_slice(),
                    else_block.as_deref().unwrap_or_default(),
                ] {
                    let Some((value, [])) = tail(side) else {
                        return Err(malformed("a choice between more than two values"));
                    };
                    let moving = match self.tangent(value)? {
                        Some(moving) => *linear(&moving),
                        None => self.em.zero(value.ty.referent())?,
                    };
                    sides.push(vec![HirStmt::Expr(moving)]);
                }
                let otherwise = sides.pop();
                HirExprKind::If {
                    condition: condition.clone(),
                    then_block: sides.pop().unwrap_or_default(),
                    else_if_blocks: Vec::new(),
                    else_block: otherwise,
                }
            }
            HirExprKind::Call { callee, args } => {
                let (Called::Region(Task::Pick, Some(region)), [object, ..]) =
                    (self.called(callee, args), args.as_slice())
                else {
                    return Err(malformed("a call with no tangent rule"));
                };
                let Some(moving) = self.tangent(object)? else {
                    return Ok(None);
                };
                let at = Spot::Region(region);
                return Ok(Some(self.em.read_element(&moving, &at)));
            }
            HirExprKind::TensorShapeCast {
                receiver,
                permutation,
                dims,
            } => {
                // The cast takes its receiver, so it takes the tangent as well.
                let (_, Some(moving)) = self.both(receiver)? else {
                    return Ok(None);
                };
                HirExprKind::TensorShapeCast {
                    receiver: Box::new(moving),
                    permutation: permutation.clone(),
                    dims: dims.clone(),
                }
            }
            _ => {
                let [operand] = operands(expr).unwrap_or_default()[..] else {
                    return Err(unruled(expr));
                };
                let Some(moving) = self.tangent(operand)? else {
                    return Ok(None);
                };
                let moving = linear(&moving);
                match &expr.kind {
                    HirExprKind::Unary { op, .. } => HirExprKind::Unary {
                        op: *op,
                        operand: moving,
                    },
                    HirExprKind::Cast { .. } => HirExprKind::Cast { value: moving },
                    HirExprKind::TensorReduce { op, axis, .. } => HirExprKind::TensorReduce {
                        receiver: moving,
                        op: *op,
                        axis: *axis,
                    },
                    HirExprKind::TensorIndex { axes, .. } => HirExprKind::TensorIndex {
                        object: moving,
                        axes: axes.clone(),
                    },
                    HirExprKind::TensorGather { indices, axis, .. } => HirExprKind::TensorGather {
                        object: moving,
                        indices: indices.clone(),
                        axis: *axis,
                    },
                    _ => return Err(unruled(expr)),
                }
            }
        };
        Ok(Some(self.em.bind(kind, ty)))
    }

    /// The tangent of `.max()` or `.min()`: that of the element it is, the first at a tie, which
    /// is the one the first derivative sends the adjoint to.
    fn extreme(
        &mut self,
        receiver: &HirExpr,
        op: HirReduceOp,
        axis: Option<usize>,
        moving: &Leaf,
        made: &Leaf,
    ) -> Result<Leaf, LoweringError> {
        let span = receiver.span;
        let Some(axis) = axis else {
            let first = self
                .functions
                .regions()
                .first(&leaf(receiver.clone()), made, span);
            let first = self.em.bind(first.kind, first.ty);
            return Ok(self.em.read_element(moving, &Spot::Flat(first)));
        };
        let position = match op {
            HirReduceOp::Max => HirReduceOp::ArgMax,
            _ => HirReduceOp::ArgMin,
        };
        let ty = made.value_ty().clone();
        let found = self
            .positions
            .take()
            .filter(|(of, op, along, _)| of == receiver && *op == position && *along == Some(axis));
        let indices = match found {
            Some((.., indices)) => indices,
            None => {
                let kind = HirExprKind::TensorReduce {
                    receiver: Box::new(receiver.clone()),
                    op: position,
                    axis: Some(axis),
                };
                self.em.bind(kind, super::tape::positions_of(&ty))
            }
        };
        Ok(self.along(moving, indices, axis, &ty))
    }

    fn binary(
        &mut self,
        op: BinaryOp,
        [left, right]: [&HirExpr; 2],
        made: &Leaf,
    ) -> Result<Option<Leaf>, LoweringError> {
        let ty = made.value_ty().clone();
        let moving = [self.tangent(left)?, self.tangent(right)?];
        let [left, right] = [left, right].map(|operand| leaf(operand.clone()));
        let em = &mut self.em;
        Ok(match (op, moving) {
            (_, [None, None]) => None,
            (BinaryOp::Add | BinaryOp::Subtract, [Some(l), Some(r)]) => {
                Some(em.apply(op, &l, &r, &ty))
            }
            (BinaryOp::Add | BinaryOp::Subtract, [Some(only), None])
            | (BinaryOp::Add, [None, Some(only)]) => Some(self.stretched(&only, made)?),
            (BinaryOp::Subtract, [None, Some(r)]) => {
                let negated = em.negate(&r)?;
                match same_shape(negated.ty(), &ty) {
                    true => Some(negated),
                    false => Some(self.stretched(&negated, made)?),
                }
            }
            (BinaryOp::Multiply | BinaryOp::MatMul, [l, r]) => {
                let l = l.map(|l| em.apply(op, &l, &right, &ty));
                let r = r.map(|r| em.apply(op, &left, &r, &ty));
                match (l, r) {
                    (Some(l), Some(r)) => Some(em.apply(BinaryOp::Add, &l, &r, &ty)),
                    (l, r) => l.or(r),
                }
            }
            // `(l' - y r') / r`, divided apart where `l'` is smaller than the quotient.
            (BinaryOp::Divide, [l, Some(r)]) => {
                let back = em.apply(BinaryOp::Multiply, made, &r, &ty);
                match l {
                    Some(l) if same_shape(l.ty(), &ty) => {
                        let rest = em.apply(BinaryOp::Subtract, &l, &back, &ty);
                        Some(em.apply(BinaryOp::Divide, &rest, &right, &ty))
                    }
                    l => {
                        let back = em.apply(BinaryOp::Divide, &back, &right, &ty);
                        match l {
                            Some(l) => {
                                let ahead = em.apply(BinaryOp::Divide, &l, &right, &ty);
                                Some(em.apply(BinaryOp::Subtract, &ahead, &back, &ty))
                            }
                            None => Some(em.negate(&back)?),
                        }
                    }
                }
            }
            (BinaryOp::Divide, [Some(l), None]) => Some(em.apply(op, &l, &right, &ty)),
            _ => return Err(malformed("an operator with no tangent rule")),
        })
    }
}

/// The iterator of a loop over the elements of a traversal.
const AT: &str = "__ad_at";

/// The types among `parts` whose value has a tangent by `activity`.
fn moving<'t>(
    parts: impl Iterator<Item = &'t HirType>,
    activity: &Activity,
) -> impl Iterator<Item = &'t HirType> {
    parts
        .enumerate()
        .filter(|(index, ty)| activity.part(*index, ty) == Activity::Whole)
        .map(|(_, ty)| ty)
}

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
fn slot_of(arm: &HirMatchArm, binding: &HirMatchBinding) -> Option<(usize, usize)> {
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

/// `stmts` without the bindings nothing they return or do depends on: the loss, a tangent only
/// the loss needed, a value only its tangent's.
fn live(mut stmts: Vec<HirStmt>) -> Vec<HirStmt> {
    let mut uses = Uses::default();
    uses.block(&mut stmts);
    let mut open: Vec<String> = uses.roots.into_iter().collect();
    let mut live: HashSet<String> = open.iter().cloned().collect();
    while let Some(name) = open.pop() {
        for read in uses.reads.remove(&name).unwrap_or_default() {
            if live.insert(read.clone()) {
                open.push(read);
            }
        }
    }
    sweep(&mut stmts, &live);
    stmts
}

/// What each binding is made from, and what is needed whatever reads it.
#[derive(Default)]
struct Uses {
    reads: HashMap<String, HashSet<String>>,
    roots: HashSet<String>,
}

/// The binding a statement only gives a value to, by reading others.
fn gives(stmt: &HirStmt) -> Option<&str> {
    match stmt {
        HirStmt::VarDecl {
            name,
            init: Some(init),
            ..
        } if is_pure(init) => Some(name),
        HirStmt::Assign { place, value, .. } if is_pure(value) => match place {
            HirPlace::Deref { .. } => None,
            HirPlace::TensorIndex { object, .. }
                if matches!(object.ty, HirType::Reference { .. }) =>
            {
                None
            }
            place => written(place),
        },
        HirStmt::TensorCompoundAssign {
            place: HirPlace::Var { name, .. },
            value,
            ..
        } if is_pure(value) => Some(name),
        _ => None,
    }
}

/// Whether evaluating `expr` does nothing but give its value.
fn is_pure(expr: &HirExpr) -> bool {
    match &expr.kind {
        HirExprKind::Call { callee, args } => {
            args.is_empty()
                && matches!(&callee.kind, HirExprKind::FieldAccess { object, field }
                    if field == CLONE_METHOD && matches!(object.ty.referent(), HirType::Tensor { .. }))
        }
        HirExprKind::Block { .. }
        | HirExprKind::Loop { .. }
        | HirExprKind::Match { .. }
        | HirExprKind::TensorApply { .. } => false,
        HirExprKind::TupleLiteral { elements } => elements.iter().all(is_pure),
        HirExprKind::StructLiteral { fields, .. } => fields.iter().all(|f| is_pure(&f.value)),
        HirExprKind::EnumConstruct { payload, .. } => payload.iter().all(is_pure),
        _ => true,
    }
}

impl Uses {
    fn block(&mut self, stmts: &mut [HirStmt]) {
        for stmt in stmts {
            if let Some(name) = gives(stmt).map(str::to_string) {
                let reads = Reads::of(std::slice::from_mut(stmt)).names;
                self.reads.entry(name).or_default().extend(reads);
                continue;
            }
            match stmt {
                HirStmt::If {
                    condition,
                    then_block,
                    else_if_blocks,
                    else_block,
                    ..
                } => {
                    self.needs(condition);
                    self.block(then_block);
                    for (condition, block) in else_if_blocks {
                        self.needs(condition);
                        self.block(block);
                    }
                    if let Some(block) = else_block {
                        self.block(block);
                    }
                }
                HirStmt::While {
                    condition, body, ..
                } => {
                    self.needs(condition);
                    self.block(body);
                }
                HirStmt::ForRange {
                    start, end, body, ..
                } => {
                    self.needs(start);
                    self.needs(end);
                    self.block(body);
                }
                HirStmt::VarDecl {
                    init:
                        Some(HirExpr {
                            kind: HirExprKind::Block { stmts },
                            ..
                        }),
                    ..
                }
                | HirStmt::Expr(HirExpr {
                    kind: HirExprKind::Block { stmts } | HirExprKind::Loop { body: stmts, .. },
                    ..
                }) => self.block(stmts),
                HirStmt::Expr(HirExpr {
                    kind: HirExprKind::Match { scrutinee, arms },
                    ..
                }) => {
                    self.needs(scrutinee);
                    for arm in arms {
                        match &mut arm.body.kind {
                            HirExprKind::Block { stmts } => self.block(stmts),
                            _ => self.needs(&arm.body),
                        }
                    }
                }
                other => self
                    .roots
                    .extend(Reads::of(std::slice::from_mut(other)).names),
            }
        }
    }

    fn needs(&mut self, expr: &HirExpr) {
        let mut reads = Reads::default();
        reads.add(expr);
        self.roots.extend(reads.names);
    }
}

fn sweep(stmts: &mut Vec<HirStmt>, live: &HashSet<String>) {
    stmts.retain_mut(|stmt| {
        if let Some(name) = gives(stmt) {
            return live.contains(name);
        }
        match stmt {
            HirStmt::If {
                then_block,
                else_if_blocks,
                else_block,
                ..
            } => {
                sweep(then_block, live);
                for (_, block) in else_if_blocks {
                    sweep(block, live);
                }
                if let Some(block) = else_block {
                    sweep(block, live);
                }
            }
            HirStmt::While { body, .. } | HirStmt::ForRange { body, .. } => sweep(body, live),
            HirStmt::VarDecl {
                init:
                    Some(HirExpr {
                        kind: HirExprKind::Block { stmts },
                        ..
                    }),
                ..
            }
            | HirStmt::Expr(HirExpr {
                kind: HirExprKind::Block { stmts } | HirExprKind::Loop { body: stmts, .. },
                ..
            }) => sweep(stmts, live),
            HirStmt::Expr(HirExpr {
                kind: HirExprKind::Match { arms, .. },
                ..
            }) => {
                for arm in arms {
                    if let HirExprKind::Block { stmts } = &mut arm.body.kind {
                        sweep(stmts, live);
                    }
                }
            }
            _ => {}
        }
        true
    });
}

#[cfg(test)]
mod tests {
    use shared_types::Literal;

    use super::*;

    #[test]
    fn joining_keeps_every_tangent() {
        let left = Activity::Parts(vec![Activity::Whole]);
        let right = Activity::Parts(vec![Activity::Constant, Activity::Whole]);
        assert_eq!(
            left.join(right),
            Activity::Parts(vec![Activity::Whole, Activity::Whole])
        );
        assert_eq!(Activity::Constant.join(Activity::All), Activity::All);
    }

    #[test]
    fn a_value_nothing_reads_is_dropped_with_what_made_it() {
        let span = Span::new(0, 0);
        let number = |kind| HirExpr::new(kind, HirType::F32, span);
        let declare = |name: &str, init| HirStmt::VarDecl {
            name: name.to_string(),
            ty: HirType::F32,
            init: Some(init),
            mutable: false,
            span,
        };
        let read = |name: &str| number(HirExprKind::Variable(name.to_string()));
        let one = number(HirExprKind::Literal(Literal::Float(1.0, None)));
        let stmts = vec![
            declare("a", one.clone()),
            declare("b", read("a")),
            declare("c", one),
            HirStmt::Return {
                value: Some(read("c")),
                span,
            },
        ];
        let kept = live(stmts);
        assert!(matches!(&kept[0], HirStmt::VarDecl { name, .. } if name == "c"));
        assert_eq!(kept.len(), 2);
    }
}
