//! One derivative per callee, chained at every call site.
//!
//! A call in a `@grad` body is not copied into the caller's tape. The callee gets a pair of
//! generated functions per signature and set of active inputs it is called at, shared by
//! every call site:
//!
//! ```text
//! __ad_fwd<N>(<inputs>) -> (R, Record)                    its forward pass
//! __ad_rev<N>(<inputs>, Record, <seeds>) -> A | (A, ...)  its reverse pass
//! ```
//!
//! The inputs are the call's arguments followed by a closure's captures. A function value
//! argument is not an input: the pair is generated per function it names, the way a generic
//! function gets an instance per type argument, and a passed closure's captures follow the
//! callee's own. A tensor, struct or
//! array is passed by shared borrow, a reference as it is, and a number by value, so the
//! caller keeps every value its own reverse pass reads again. The reverse function takes the
//! adjoint of the result, or one per float element of a tuple, and returns one adjoint per
//! active input, in input order. A tensor whose adjoint the caller is summing (in a loop, or
//! into a sum lent to the caller itself) is not returned: the reverse function takes a last
//! `&mut` parameter for it and adds into that, so a call per iteration makes no tensor.
//!
//! The record is a generated struct holding what the reverse function reads of the forward
//! computation, so that runs once. The caller stores it like any other value of its own.
//! The reverse function is passed only the inputs it reads, and a callee that keeps nothing
//! has no record. Both are known because a pair is built before the caller's own passes are
//! emitted. A recursive call reaches a pair still being built, so it assumes every input is
//! read and a record behind a `Vec`, without which the struct would hold itself.
//!
//! Two other functions come from the same tape. A call no adjoint reaches runs the forward
//! pass alone. A *joint* function runs both passes in one, keeping everything in its own
//! frame: a traversal calls one per element.

use std::collections::HashMap;

use neuro_hir::{
    HirCapture, HirClosure, HirCollectionKind, HirExpr, HirExprKind, HirField, HirFieldInit,
    HirFunction, HirItem, HirParam, HirStmt, HirStruct, HirTarget, HirType,
};
use shared_types::Span;

use crate::{LoweringError, is_numeric};

use super::emit::{self, Emitter};
use super::names::Reads;
use super::regions::Regions;
use super::reuse::move_last_uses;
use super::rules::Adjoints;
use super::sweep::{self, Sweep};
use super::tangent::Tangents;
use super::tape::{self, Functions, Leaf, Rerun, Tape, is_float_valued, is_place_type};

/// The prefixes of the generated functions. No user name contains `__`.
const FORWARD_PREFIX: &str = "__ad_fwd";
const REVERSE_PREFIX: &str = "__ad_rev";

/// Tells a pair's forward function from one that keeps nothing.
const KEPT_INFIX: &str = "_kept";
const JOINT_PREFIX: &str = "__ad_joint";
const CLOSURE_PREFIX: &str = "__ad_lambda";

/// The prefixes of the generated types: a pair's record, and a branch's.
const RECORD_PREFIX: &str = "__ad_record";
const ARMS_PREFIX: &str = "__ad_arms";

/// The prefix of a function copying a value a `@no_grad` call consumes.
const COPY_PREFIX: &str = "__ad_copy";

/// The reverse function's parameter holding the record, and the record's fields.
const RECORD: &str = "__ad_kept";
const FIELD_PREFIX: &str = "kept";

/// Starts the reverse function's last parameter, the adjoint of the callee's result. It
/// ends in the parameter's position, which tells the seeds of a tuple apart.
const SEED: &str = "__ad_seed";

/// Starts the parameter lending the sum an input's adjoint is added into, numbered as a seed.
const SUM: &str = "__ad_sum";

/// The prefix of a parameter holding a capture of a function value argument.
const CAPTURE_PREFIX: &str = "__ad_fncap";

/// Whether `name` is a generated forward, reverse or joint function.
pub(super) fn is_derivative(name: &str) -> bool {
    [FORWARD_PREFIX, REVERSE_PREFIX, JOINT_PREFIX]
        .iter()
        .any(|prefix| name.starts_with(prefix))
}

/// The generated functions sharing a record with `name`, itself first.
pub(super) fn pair_of(name: &str) -> Vec<String> {
    let kept = format!("{FORWARD_PREFIX}{KEPT_INFIX}");
    let other = match (name.strip_prefix(&kept), name.strip_prefix(REVERSE_PREFIX)) {
        (Some(number), _) => Some(format!("{REVERSE_PREFIX}{number}")),
        (_, Some(number)) => Some(format!("{kept}{number}")),
        _ => None,
    };
    std::iter::once(name.to_string()).chain(other).collect()
}

/// Whether `name` is a generated closure.
pub(super) fn is_closure(name: &str) -> bool {
    name.starts_with(CLOSURE_PREFIX)
}

/// Whether `name` is the type of a callee's or a branch's record.
pub(super) fn is_record(name: &str) -> bool {
    name.starts_with(RECORD_PREFIX) || name.starts_with(ARMS_PREFIX)
}

/// The type a call passes an input of type `ty` at, `None` for one it cannot pass
/// without moving or copying it: a function value, a struct the body built (its fields are
/// tape values, which a call is passed one by one by inlining it), or a value of any other
/// kind.
pub(super) fn passed_type(leaf: &Leaf) -> Option<HirType> {
    if matches!(leaf, Leaf::Function { .. } | Leaf::Built { .. }) {
        return None;
    }
    let ty = leaf.ty();
    match ty {
        // Shared whatever the caller holds, so a `&mut` and a `&` argument share one
        // derivative; the callee never writes through it.
        HirType::Reference { inner, .. } if !matches!(**inner, HirType::Function { .. }) => {
            Some(HirType::Reference {
                inner: inner.clone(),
                mutable: false,
            })
        }
        _ if is_place_type(ty) || matches!(ty, HirType::Tensor { .. }) => {
            Some(HirType::Reference {
                inner: Box::new(ty.clone()),
                mutable: false,
            })
        }
        _ if is_numeric(ty) || matches!(ty, HirType::Bool | HirType::Char) => Some(ty.clone()),
        _ => None,
    }
}

/// Whether a callee returning `ty` can be chained: a number, a `bool`, a `char` or a
/// tensor, each a value the generated functions return as they are, or a tuple of them.
pub(super) fn is_returned(ty: &HirType) -> bool {
    match ty {
        HirType::Tuple(elements) => elements.iter().all(is_returned_element),
        _ => is_returned_element(ty),
    }
}

fn is_returned_element(ty: &HirType) -> bool {
    is_numeric(ty) || matches!(ty, HirType::Bool | HirType::Char | HirType::Tensor { .. })
}

/// The expression a call passes `leaf` as, at the type [`passed_type`] gave it.
pub(super) fn pass(leaf: &Leaf, span: Span) -> HirExpr {
    match leaf.ty() {
        ty if is_place_type(ty) => HirExpr::new(
            HirExprKind::Reference {
                operand: Box::new(emit::operand_owned(leaf, span)),
                mutable: false,
            },
            HirType::Reference {
                inner: Box::new(ty.clone()),
                mutable: false,
            },
            span,
        ),
        // A closure's borrow of a string holds the string's address; `&string` is the fat
        // pointer itself.
        HirType::Reference {
            inner,
            mutable: true,
        } if **inner == HirType::String => {
            let string = HirExprKind::Deref {
                operand: Box::new(emit::operand_owned(leaf, span)),
            };
            HirExpr::new(
                HirExprKind::Reference {
                    operand: Box::new(HirExpr::new(string, HirType::String, span)),
                    mutable: false,
                },
                HirType::Reference {
                    inner: inner.clone(),
                    mutable: false,
                },
                span,
            )
        }
        _ => emit::operand(leaf, span),
    }
}

/// A function value argument the generated pair is specialized on: the callee parameter
/// it is passed for, the function or lifted closure it names, and that closure's captures,
/// which the pair takes as trailing inputs.
#[derive(Debug, Clone)]
pub(super) struct Target {
    pub(super) param: usize,
    pub(super) target: String,
    pub(super) captures: Vec<String>,
}

/// What a generated function is generated for: the callee, the function values it is called
/// with, and the types of the inputs it is passed and of its result.
#[derive(Debug, Clone)]
pub(super) struct Signature {
    pub(super) target: String,
    pub(super) targets: Vec<Target>,
    pub(super) inputs: Vec<HirType>,
    pub(super) result: HirType,
}

impl Signature {
    /// What tells two signatures apart. Where a closure's captures come from does not.
    fn key(&self) -> String {
        let bound: Vec<(usize, &str)> = self
            .targets
            .iter()
            .map(|bound| (bound.param, bound.target.as_str()))
            .collect();
        format!(
            "{} {bound:?} {:?} {:?}",
            self.target, self.inputs, self.result
        )
    }
}

/// The active inputs of a call by position, and those of them whose adjoint is added into a
/// tensor the reverse function is lent. `lasting` are the inputs of a pair that borrow what stays
/// in place until its reverse function is done.
#[derive(Debug, Clone, Copy)]
pub(super) struct Active<'a> {
    pub(super) inputs: &'a [usize],
    pub(super) lent: &'a [usize],
    pub(super) lasting: &'a [usize],
}

/// What a reverse function returns for adjoints of the types `types`.
pub(super) fn returned(mut types: Vec<HirType>) -> HirType {
    match types.len() {
        0 => HirType::Void,
        1 => types.remove(0),
        _ => HirType::Tuple(types),
    }
}

/// A callee's forward and reverse functions.
#[derive(Debug, Clone)]
pub(super) struct Pair {
    pub(super) forward: String,
    pub(super) reverse: String,
    /// Whether the reverse function takes each input.
    pub(super) reads: Vec<bool>,
    /// The type of the record passed between the two, when there is one.
    pub(super) record: Option<HirType>,
}

/// A pair asked for: built, or being built and `asked` for from inside itself.
enum Building {
    Done(Pair),
    Open { pair: Pair, asked: bool },
}

/// One generated function still to build: its name, what it is generated for, and the
/// active inputs of a joint one (`None` for a forward pass alone).
struct Request {
    name: String,
    /// The `@grad` function whose body first called it, which a refusal names.
    root: String,
    signature: Signature,
    active: Option<Vec<usize>>,
    /// The active inputs whose adjoint it adds into a tensor it is lent.
    lent: Vec<usize>,
    /// The first call asking for it, standing for a closure's position.
    span: Span,
}

/// Every generated function by what it is generated for, and the ones still to build.
#[derive(Default)]
pub(crate) struct Calls {
    names: HashMap<String, String>,
    pairs: HashMap<String, Building>,
    pending: Vec<Request>,
    /// The function copying a value of each type, by its mangled name, `None` for one nothing copies.
    pub(super) copies: HashMap<String, Option<String>>,
    /// Every item built so far, which a second derivative reads.
    built: Vec<HirItem>,
    /// Where each item of `built` is, by name.
    places: HashMap<String, usize>,
    /// Generated items not yet handed out.
    ready: Vec<HirItem>,
    /// How many closures and types were ever generated, which numbers the next.
    made: usize,
    /// The functions adding into a part of a tensor.
    pub(super) regions: Regions,
    pub(super) tangents: Tangents,
}

impl Calls {
    /// The calls of a program that moves a tensor to a device, or of one that does not.
    pub(crate) fn of(transfers: bool) -> Self {
        let calls = Self::default();
        calls.regions.set_transfers(transfers);
        calls
    }

    /// The forward pass of a call with `signature`, for a call no adjoint reaches.
    pub(super) fn forward(&mut self, root: &str, signature: &Signature, span: Span) -> String {
        self.name(FORWARD_PREFIX, (root, span), signature, None)
    }

    /// Both passes of a call with `signature` in one function, the inputs at `active`
    /// active.
    pub(super) fn joint(
        &mut self,
        root: &str,
        signature: &Signature,
        active: Active<'_>,
        span: Span,
    ) -> String {
        self.name(JOINT_PREFIX, (root, span), signature, Some(active))
    }

    /// The name of a new enum, a branch's record, that `declare` gives the item of.
    pub(super) fn arms(&mut self, declare: impl FnOnce(String) -> HirItem) -> String {
        let name = format!("{ARMS_PREFIX}{}", self.made);
        self.made += 1;
        self.add(declare(name.clone()));
        name
    }

    /// Note whether a value of `ty` can be copied, and name the function that does.
    pub(super) fn copy(&mut self, ty: &HirType, copies: bool) -> String {
        let name = format!("{COPY_PREFIX}{}", self.copies.len());
        let _ = self
            .copies
            .insert(crate::mangle_type(ty), copies.then(|| name.clone()));
        name
    }

    /// Name the function converting a value, `key` saying from what to what.
    pub(super) fn conversion(&mut self, key: String) -> String {
        let name = format!("{COPY_PREFIX}{}", self.copies.len());
        let _ = self.copies.insert(key, Some(name.clone()));
        name
    }

    /// Take back items [`derive_callees`] handed out before the function asking for them was done.
    pub(super) fn hand_back(&mut self, items: Vec<HirItem>) {
        self.ready.extend(items);
    }

    pub(super) fn item(&self, name: &str) -> Option<&HirItem> {
        self.built.get(*self.places.get(name)?)
    }

    pub(super) fn add(&mut self, item: HirItem) {
        let name = match &item {
            HirItem::Function(function) => &function.name,
            HirItem::Closure(closure) => &closure.name,
            HirItem::Struct(record) => &record.name,
            HirItem::Enum(record) => &record.name,
            _ => "",
        };
        let _ = self.places.insert(name.to_string(), self.built.len());
        self.built.push(item.clone());
        self.ready.push(item);
    }

    /// Lift a closure with `params`, returning `ret` by `body`, capturing `captures`.
    pub(super) fn closure(
        &mut self,
        params: Vec<HirParam>,
        ret: HirType,
        body: HirExpr,
        captures: Vec<HirCapture>,
        span: Span,
    ) -> String {
        let name = format!("{CLOSURE_PREFIX}{}", self.made);
        self.made += 1;
        let closure = HirClosure {
            name: name.clone(),
            captures,
            params,
            return_type: ret,
            body: vec![HirStmt::Expr(body)],
            span,
        };
        self.add(HirItem::Closure(closure));
        name
    }

    fn name(
        &mut self,
        prefix: &str,
        (root, span): (&str, Span),
        signature: &Signature,
        active: Option<Active<'_>>,
    ) -> String {
        let key = format!("{prefix} {} {active:?}", signature.key());
        if let Some(name) = self.names.get(&key) {
            return name.clone();
        }
        let name = format!("{prefix}{}", self.names.len());
        let _ = self.names.insert(key, name.clone());
        self.pending.push(Request {
            name: name.clone(),
            root: root.to_string(),
            signature: signature.clone(),
            active: active.map(|active| active.inputs.to_vec()),
            lent: active.map_or_else(Vec::new, |active| active.lent.to_vec()),
            span,
        });
        name
    }
}

/// Build every generated function the tapes asked for, and those their bodies ask for in
/// turn, until none is left, and hand out everything generated since the last time.
pub(super) fn derive_callees(functions: &Functions<'_>) -> Result<Vec<HirItem>, LoweringError> {
    loop {
        let mut calls = functions.calls.borrow_mut();
        let Some(request) = calls.pending.pop() else {
            let mut ready = std::mem::take(&mut calls.ready);
            ready.extend(calls.regions.take_ready());
            return Ok(ready);
        };
        drop(calls);
        let function = generate(functions, &request)?;
        functions
            .calls
            .borrow_mut()
            .add(HirItem::Function(function));
    }
}

/// The callee of a generated function as a tape reads it.
struct Prepared {
    primal: HirFunction,
    /// What each parameter is read as, and the target of each function-typed one.
    bound: HashMap<String, Leaf>,
}

impl Prepared {
    fn of(
        functions: &Functions<'_>,
        root: &str,
        signature: &Signature,
        span: Span,
    ) -> Result<Self, LoweringError> {
        let Some(callee) = functions.callee(&signature.target) else {
            return Err(LoweringError::Malformed {
                detail: format!(
                    "a call chained to '{}', which names no function",
                    signature.target
                ),
            });
        };
        let span = functions
            .function(&signature.target)
            .map_or(span, |function| function.span);
        // The callee's parameters other than those bound to a function value, then its own
        // captures, then each bound function value's captures, as the call passes them.
        let mut names: Vec<String> = Vec::with_capacity(signature.inputs.len());
        let mut bound = HashMap::with_capacity(signature.inputs.len());
        for (index, param) in callee.params.iter().enumerate() {
            if !signature.targets.iter().any(|bound| bound.param == index) {
                names.push(param.name.clone());
            }
        }
        names.extend(callee.captures.iter().map(|capture| capture.name.clone()));
        let mut types = signature.inputs.iter().skip(names.len());
        for target in &signature.targets {
            let Some(param) = callee.params.get(target.param) else {
                return Err(LoweringError::Malformed {
                    detail: "a function value bound past its callee's parameters".to_string(),
                });
            };
            let mut captures = Vec::with_capacity(target.captures.len());
            for capture in &target.captures {
                let name = format!("{CAPTURE_PREFIX}{}", names.len());
                let Some(ty) = types.next() else {
                    return Err(LoweringError::Malformed {
                        detail: "a function value's capture has no input".to_string(),
                    });
                };
                let leaf = Leaf::Var {
                    name: name.clone(),
                    ty: ty.clone(),
                };
                captures.push((capture.clone(), leaf));
                names.push(name);
            }
            let leaf = Leaf::Function {
                target: target.target.clone(),
                captures,
                ty: param.ty.clone(),
            };
            let _ = bound.insert(param.name.clone(), leaf);
        }
        let mut params = Vec::with_capacity(signature.inputs.len());
        for (name, ty) in names.into_iter().zip(&signature.inputs) {
            let leaf = Leaf::Var {
                name: name.clone(),
                ty: ty.clone(),
            };
            let _ = bound.insert(name.clone(), leaf);
            params.push(HirParam {
                name,
                ty: ty.clone(),
                span,
            });
        }
        // Named as the `@grad` function that reached it, so a refusal inside says where from.
        let primal = HirFunction {
            result_extents: Vec::new(),
            name: root.to_string(),
            params,
            return_type: signature.result.clone(),
            body: callee.body.to_vec(),
            target: HirTarget::Host,
            span,
        };
        Ok(Self { primal, bound })
    }

    fn tape(
        &self,
        functions: &Functions<'_>,
        active: &[usize],
        rerun: Rerun,
    ) -> Result<Tape, LoweringError> {
        let differentiated: Vec<&str> = active
            .iter()
            .map(|index| self.primal.params[*index].name.as_str())
            .collect();
        tape::linearize(
            &self.primal,
            &differentiated,
            functions,
            &self.bound,
            &[],
            rerun,
        )
    }

    fn function(
        &self,
        name: String,
        params: Vec<HirParam>,
        ret: HirType,
        body: Vec<HirStmt>,
    ) -> HirFunction {
        HirFunction {
            result_extents: Vec::new(),
            name,
            params,
            return_type: ret,
            body,
            target: HirTarget::Host,
            span: self.primal.span,
        }
    }

    /// The parameters taking the adjoints of the result.
    fn seeds(&self) -> Vec<HirParam> {
        let types: Vec<HirType> = match &self.primal.return_type {
            HirType::Tuple(elements) => elements
                .iter()
                .filter(|ty| is_float_valued(ty))
                .cloned()
                .collect(),
            ty => vec![ty.clone()],
        };
        types
            .into_iter()
            .enumerate()
            .map(|(index, ty)| HirParam {
                name: format!("{SEED}{}", self.primal.params.len() + index),
                ty,
                span: self.primal.span,
            })
            .collect()
    }

    /// The parameters lending the sums the adjoints of the inputs at `lent` are added into.
    fn sums(&self, lent: &[usize]) -> Vec<HirParam> {
        lent.iter()
            .map(|index| HirParam {
                name: format!("{SUM}{}", self.primal.params.len() + index),
                ty: HirType::Reference {
                    inner: Box::new(self.primal.params[*index].ty.referent().clone()),
                    mutable: true,
                },
                span: self.primal.span,
            })
            .collect()
    }

    /// The reverse pass of `tape` from `seeds`, ending in the return of the adjoint of each
    /// input at `active`, and the type it returns.
    fn reverse(
        &self,
        sweep: &mut Sweep<'_, '_>,
        em: &mut Emitter,
        tape: &Tape,
        seeds: &[HirParam],
        active: Active<'_>,
    ) -> Result<(Vec<HirStmt>, HirType), LoweringError> {
        let results: Vec<&Leaf> = match &tape.loss {
            Leaf::Built { parts, ty } => match ty {
                HirType::Tuple(elements) => parts
                    .iter()
                    .zip(elements)
                    .filter(|(_, ty)| is_float_valued(ty))
                    .map(|((_, part), _)| part)
                    .collect(),
                _ => Vec::new(),
            },
            loss => vec![loss],
        };
        let mut adjoints = Adjoints::default();
        for (result, seed) in results.into_iter().zip(seeds) {
            let seed = Leaf::Var {
                name: seed.name.clone(),
                ty: seed.ty.clone(),
            };
            adjoints.add(result, seed);
        }
        let span = em.span();
        for (index, sum) in active.lent.iter().zip(self.sums(active.lent)) {
            let input = self.primal.params[*index].name.clone();
            let _ = sweep.lent.insert(input, (sum.name, sum.ty));
        }
        em.nested(|em| {
            sweep.reverse(em, &tape.nodes, &mut adjoints)?;
            let mut values = Vec::with_capacity(active.inputs.len());
            let mut types = Vec::with_capacity(active.inputs.len());
            for index in active.inputs {
                let param = &self.primal.params[*index];
                let input = Leaf::Var {
                    name: param.name.clone(),
                    ty: param.ty.clone(),
                };
                if let Some((sum, ty)) = sweep.lent.get(&param.name) {
                    adjoints.deposit(em, &input, (sum, ty))?;
                    continue;
                }
                let ty = param.ty.referent().clone();
                let adjoint = match adjoints.materialize(em, &param.name, &ty)? {
                    Some(adjoint) => adjoint,
                    None if matches!(ty, HirType::Tensor { .. }) => em.zeros(&input)?,
                    None => em.float(0.0, &ty),
                };
                values.push(owned(em, &adjoint)?);
                types.push(ty);
            }
            let ty = returned(types);
            let value = match values.len() {
                0 | 1 => values.pop(),
                _ => {
                    let tuple = HirExprKind::TupleLiteral { elements: values };
                    Some(HirExpr::new(tuple, ty.clone(), span))
                }
            };
            em.push(HirStmt::Return { value, span });
            Ok(ty)
        })
    }
}

/// Build the forward pass or the joint function `request` asks for.
fn generate(functions: &Functions<'_>, request: &Request) -> Result<HirFunction, LoweringError> {
    let callee = Prepared::of(functions, &request.root, &request.signature, request.span)?;
    let active = request.active.as_deref().unwrap_or_default();
    let marked = functions
        .marks
        .checkpoint
        .contains(&request.signature.target);
    let rerun = match &request.active {
        None => Rerun::Nothing,
        Some(_) if marked => Rerun::Loops,
        Some(_) => Rerun::Inlined,
    };
    let tape = callee.tape(functions, active, rerun)?;
    let span = callee.primal.span;
    let mut em = Emitter::new(span, functions.regions());
    let mut sweep = Sweep::new(functions, &request.root, &tape);
    let mut params = callee.primal.params.clone();
    let (reverse, ty) = if request.active.is_some() {
        let seeds = callee.seeds();
        let wanted = Active {
            inputs: active,
            lent: &request.lent,
            lasting: &[],
        };
        let reverse = callee.reverse(&mut sweep, &mut em, &tape, &seeds, wanted)?;
        params.extend(seeds);
        params.extend(callee.sums(&request.lent));
        reverse
    } else {
        (Vec::new(), callee.primal.return_type.clone())
    };
    sweep.forward(&mut em, &tape.nodes)?;
    if request.active.is_none() {
        let value = result(&mut em, &tape.loss, &[])?;
        em.push(HirStmt::Return {
            value: Some(value),
            span,
        });
    }
    em.finish(&sweep, reverse);
    if tape.stores {
        move_last_uses(&mut em.stmts, []);
    }
    Ok(callee.function(request.name.clone(), params, ty, em.stmts))
}

/// The pair for a call with `signature` and the inputs `active` names, built now if no
/// other call has asked for it.
pub(super) fn pair(
    functions: &Functions<'_>,
    root: &str,
    signature: &Signature,
    active: Active<'_>,
    span: Span,
) -> Result<Pair, LoweringError> {
    let key = format!("{} {active:?}", signature.key());
    let mut calls = functions.calls.borrow_mut();
    match calls.pairs.get_mut(&key) {
        Some(Building::Done(pair)) => return Ok(pair.clone()),
        Some(Building::Open { pair, asked }) => {
            *asked = true;
            return Ok(pair.clone());
        }
        None => {}
    }
    let number = calls.pairs.len();
    let record = format!("{RECORD_PREFIX}{number}");
    let mut pair = Pair {
        forward: format!("{FORWARD_PREFIX}{KEPT_INFIX}{number}"),
        reverse: format!("{REVERSE_PREFIX}{number}"),
        reads: vec![true; signature.inputs.len()],
        record: Some(HirType::Collection {
            kind: HirCollectionKind::Vec,
            args: vec![HirType::Struct(record.clone())],
        }),
    };
    let open = Building::Open {
        pair: pair.clone(),
        asked: false,
    };
    let _ = calls.pairs.insert(key.clone(), open);
    drop(calls);

    let callee = Prepared::of(functions, root, signature, span)?;
    let rerun = match functions.marks.checkpoint.contains(&signature.target) {
        true => Rerun::Body,
        false => Rerun::Inlined,
    };
    let tape = callee.tape(functions, active.inputs, rerun)?;
    let span = callee.primal.span;
    let mut em = Emitter::new(span, functions.regions());
    let mut sweep = Sweep::new(functions, root, &tape);
    let input = |index: &usize| callee.primal.params[*index].name.clone();
    sweep.lasting = Some(active.lasting.iter().map(input).collect());
    let seeds = callee.seeds();
    let (mut reverse, adjoint_ty) = callee.reverse(&mut sweep, &mut em, &tape, &seeds, active)?;
    sweep.forward(&mut em, &tape.nodes)?;
    let kept = sweep.kept(&em, &tape.nodes, &sweep.stacks, &mut reverse)?;

    let mut calls = functions.calls.borrow_mut();
    let recursive = matches!(
        calls.pairs.get(&key),
        Some(Building::Open { asked: true, .. })
    );
    if !recursive {
        let reads = Reads::of(&mut reverse);
        for (param, read) in callee.primal.params.iter().zip(&mut pair.reads) {
            *read = reads.names.contains(&param.name);
        }
        pair.record = (!kept.is_empty()).then(|| HirType::Struct(record.clone()));
    }

    let mut value = result(&mut em, &tape.loss, &kept)?;
    let mut forward_ty = callee.primal.return_type.clone();
    let mut params: Vec<HirParam> = callee
        .primal
        .params
        .iter()
        .zip(&pair.reads)
        .filter(|(_, read)| **read)
        .map(|(param, _)| param.clone())
        .collect();
    let mut undone = Vec::new();
    if let Some(ty) = &pair.record {
        let struct_ty = HirType::Struct(record.clone());
        let field = |index: usize| format!("{FIELD_PREFIX}{index}");
        calls.add(HirItem::Struct(HirStruct {
            name: record.clone(),
            written_name: record.clone(),
            fields: kept
                .iter()
                .enumerate()
                .map(|(index, kept)| HirField {
                    name: field(index),
                    ty: kept.ty.clone(),
                    span,
                })
                .collect(),
            span,
        }));
        let built = HirExprKind::StructLiteral {
            name: record,
            fields: kept
                .iter()
                .enumerate()
                .map(|(index, kept)| HirFieldInit {
                    name: field(index),
                    value: Box::new(sweep::given(kept, false, &em)),
                    span,
                })
                .collect(),
            base: None,
        };
        let mut built = HirExpr::new(built, struct_ty.clone(), span);
        if recursive {
            // The result is taken first: it may be a value the record is about to hold.
            let held = em.fresh();
            let ty_of = value.ty.clone();
            em.declare(held.clone(), value);
            value = HirExpr::new(HirExprKind::Variable(held), ty_of, span);
            let boxed = em.fresh();
            em.declare_stack(&boxed, ty);
            em.push_whole(&boxed, ty, built);
            built = HirExpr::new(HirExprKind::Variable(boxed), ty.clone(), span);
        }
        forward_ty = HirType::Tuple(vec![forward_ty, ty.clone()]);
        let both = HirExprKind::TupleLiteral {
            elements: vec![value, built],
        };
        value = HirExpr::new(both, forward_ty.clone(), span);

        params.push(HirParam {
            name: RECORD.to_string(),
            ty: ty.clone(),
            span,
        });
        let (taken, ()) = em.nested(|em| {
            let whole = match recursive {
                true => em.take_last(RECORD, ty),
                false => Leaf::Var {
                    name: RECORD.to_string(),
                    ty: struct_ty.clone(),
                },
            };
            for (index, kept) in kept.iter().enumerate() {
                em.declare_field(&kept.name, &whole, field(index), &kept.ty);
            }
            Ok(())
        })?;
        undone = taken;
    }
    em.push(HirStmt::Return {
        value: Some(value),
        span,
    });
    params.extend(seeds);
    params.extend(callee.sums(active.lent));
    undone.extend(reverse);
    em.prepend_stacks(&sweep.stacks);
    if tape.stores {
        move_last_uses(&mut em.stmts, []);
        move_last_uses(&mut undone, []);
    }
    let forward = callee.function(
        pair.forward.clone(),
        callee.primal.params.clone(),
        forward_ty,
        em.stmts,
    );
    let reverse = callee.function(pair.reverse.clone(), params, adjoint_ty, undone);
    calls.add(HirItem::Function(forward));
    calls.add(HirItem::Function(reverse));
    let _ = calls.pairs.insert(key, Building::Done(pair.clone()));
    Ok(pair)
}

/// What a forward function returns for `loss`: each part moved out, unless it is borrowed,
/// held twice, or `kept` for the reverse pass, when it is a copy.
fn result(em: &mut Emitter, loss: &Leaf, kept: &[sweep::Kept]) -> Result<HirExpr, LoweringError> {
    let Leaf::Built { parts, ty } = loss else {
        if loss
            .var_name()
            .is_some_and(|name| kept.iter().any(|kept| kept.name == name))
        {
            return Ok(emit::copied(loss, em.span()));
        }
        return owned(em, loss);
    };
    let mut elements: Vec<HirExpr> = Vec::with_capacity(parts.len());
    for (index, (_, part)) in parts.iter().enumerate() {
        let again = part.var_name().is_some_and(|name| {
            let named = |other: &Leaf| other.var_name() == Some(name);
            kept.iter().any(|kept| kept.name == name)
                || parts[index + 1..].iter().any(|(_, later)| named(later))
        });
        elements.push(match again {
            true => emit::copied(part, em.span()),
            false => owned(em, part)?,
        });
    }
    let kind = HirExprKind::TupleLiteral { elements };
    Ok(HirExpr::new(kind, ty.clone(), em.span()))
}

/// `leaf` as a value the function owns and may return: a borrowed input is copied.
fn owned(em: &mut Emitter, leaf: &Leaf) -> Result<HirExpr, LoweringError> {
    let span = em.span();
    match leaf {
        Leaf::Function { .. } => Err(LoweringError::Malformed {
            detail: "a chained call returns a function value".to_string(),
        }),
        Leaf::Var {
            ty: HirType::Reference { .. },
            ..
        } => {
            let copy = em.copy(leaf)?;
            Ok(emit::operand_owned(&copy, span))
        }
        _ => Ok(emit::operand_owned(leaf, span)),
    }
}
