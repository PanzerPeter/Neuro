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

mod activity;
mod liveness;
mod operations;
mod statements;
mod values;

use std::collections::HashMap;

use neuro_hir::{
    HirCollectionKind, HirEnum, HirEnumField, HirEnumVariant, HirExpr, HirExprKind, HirField,
    HirFunction, HirItem, HirParam, HirPlace, HirReduceOp, HirStmt, HirStruct, HirTarget, HirType,
};
use shared_types::Span;

use super::callee;
use super::emit::{self, Emitter};
use super::regions::{Region, Task};
use super::tape::{Functions, Leaf, is_float_valued};
use crate::LoweringError;
use liveness::live;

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

    // ---- Emission ----

    // ---- The tangent of each operation ----
}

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
