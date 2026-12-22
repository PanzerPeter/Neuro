//! One derivative per callee, chained at every call site.
//!
//! A call in a `@grad` body is not copied into the caller's tape. The callee gets two
//! generated functions per signature it is called at, shared by every call site:
//!
//! ```text
//! __ad_fwd<N>(<inputs>) -> R                       its forward replay
//! __ad_rev<N>(<inputs>, seed: R) -> A | (A, ...)   its reverse pass, per set of active inputs
//! ```
//!
//! The inputs are the call's arguments followed by a closure's captures. A function value
//! argument is not an input: the pair is generated per function it names, the way a generic
//! function gets an instance per type argument, and a passed closure's captures follow the
//! callee's own. A tensor, struct or
//! array is passed by shared borrow, a reference as it is, and a number by value, so the
//! caller keeps every value its own reverse pass reads again. The reverse function takes the
//! adjoint of the result and returns one adjoint per active input, in input order.
//!
//! The caller's forward pass calls `__ad_fwd<N>`; its reverse pass calls `__ad_rev<N>`,
//! which replays the callee's forward computation before sweeping it. That is Tapenade's
//! joint mode: each call is a checkpoint, nothing the callee computes outlives the call,
//! and the code grows with the call graph rather than the call tree. A recursive callee
//! calls its own generated functions, so recursion differentiates like any other call.

use std::collections::HashMap;

use neuro_hir::{
    HirCapture, HirClosure, HirExpr, HirExprKind, HirFunction, HirItem, HirParam, HirStmt,
    HirTarget, HirType,
};
use shared_types::Span;

use crate::{LoweringError, is_numeric};

use super::emit::{self, Emitter};
use super::rules::Adjoints;
use super::sweep;
use super::tape::{self, Functions, Leaf};

/// The prefixes of the generated functions. No user name contains `__`.
const FORWARD_PREFIX: &str = "__ad_fwd";
const REVERSE_PREFIX: &str = "__ad_rev";
const CLOSURE_PREFIX: &str = "__ad_lambda";

/// Starts the reverse function's last parameter, the adjoint of the callee's result. It
/// ends in the parameter's position, so the reverse function of a reverse function, which
/// a second derivative calls, does not shadow its callee's own seed.
const SEED: &str = "__ad_seed";

/// The prefix of a parameter holding a capture of a function value argument.
const CAPTURE_PREFIX: &str = "__ad_fncap";

/// The type a call passes an input of type `ty` at, `None` for one it cannot pass
/// without moving or copying it: a function value, a struct the body built (its fields are
/// tape values, which a call is passed one by one by inlining it), or a value of any other
/// kind.
pub(super) fn passed_type(leaf: &Leaf) -> Option<HirType> {
    if matches!(leaf, Leaf::Function { .. } | Leaf::Struct { .. }) {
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
        HirType::Tensor { .. } | HirType::Struct(_) | HirType::Array { .. } => {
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
/// tensor, each a value the generated functions return as they are.
pub(super) fn is_returned(ty: &HirType) -> bool {
    is_numeric(ty) || matches!(ty, HirType::Bool | HirType::Char | HirType::Tensor { .. })
}

/// The expression a call passes `leaf` as, at the type [`passed_type`] gave it.
pub(super) fn pass(leaf: &Leaf, span: Span) -> HirExpr {
    match leaf.ty() {
        ty @ (HirType::Struct(_) | HirType::Array { .. }) => HirExpr::new(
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

/// What a generated pair is generated for: the callee, the function values it is called
/// with, and the types of the inputs it is passed and of its result.
pub(super) struct Signature<'s> {
    pub(super) target: &'s str,
    pub(super) targets: &'s [Target],
    pub(super) inputs: &'s [HirType],
    pub(super) result: &'s HirType,
}

/// One generated function: its name, the callee and the types it is called at, and the
/// active inputs for a reverse function (`None` for a forward one).
struct Request {
    name: String,
    /// The `@grad` function whose body first called it, which a refusal names.
    root: String,
    target: String,
    targets: Vec<Target>,
    inputs: Vec<HirType>,
    result: HirType,
    active: Option<Vec<usize>>,
    /// Whether the body's own calls take one reverse function per active input, as a body
    /// a second derivative is taken of must.
    split: bool,
    /// The first call asking for it, standing for a closure's position.
    span: Span,
}

/// Every generated function by what it is generated for, and the ones still to build.
#[derive(Default)]
pub(crate) struct Calls {
    names: HashMap<String, String>,
    pending: Vec<Request>,
    /// Every function and closure built so far, which a second derivative calls like any
    /// callee.
    pub(super) built: Vec<HirItem>,
    /// Generated closures not yet handed out as items.
    closures: Vec<HirClosure>,
    /// How many closures were ever generated, which numbers the next.
    made: usize,
}

impl Calls {
    /// The forward function of a call with `signature`.
    pub(super) fn forward(&mut self, root: &str, signature: &Signature<'_>, span: Span) -> String {
        self.name(FORWARD_PREFIX, (root, span), signature, None, false)
    }

    /// The reverse function of a call with `signature`, the inputs at `active` active, its
    /// own calls split per active input when `split` is set.
    pub(super) fn reverse(
        &mut self,
        root: &str,
        signature: &Signature<'_>,
        active: &[usize],
        split: bool,
        span: Span,
    ) -> String {
        self.name(REVERSE_PREFIX, (root, span), signature, Some(active), split)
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
        self.built.push(HirItem::Closure(closure.clone()));
        self.closures.push(closure);
        name
    }

    fn name(
        &mut self,
        prefix: &str,
        (root, span): (&str, Span),
        signature: &Signature<'_>,
        active: Option<&[usize]>,
        split: bool,
    ) -> String {
        let Signature {
            target,
            targets,
            inputs,
            result,
        } = signature;
        let bound: Vec<(usize, &str)> = targets
            .iter()
            .map(|bound| (bound.param, bound.target.as_str()))
            .collect();
        let key = format!("{prefix} {target} {bound:?} {inputs:?} {result:?} {active:?} {split}");
        if let Some(name) = self.names.get(&key) {
            return name.clone();
        }
        let name = format!("{prefix}{}", self.names.len());
        let _ = self.names.insert(key, name.clone());
        self.pending.push(Request {
            name: name.clone(),
            root: root.to_string(),
            target: target.to_string(),
            targets: targets.to_vec(),
            inputs: inputs.to_vec(),
            result: (*result).clone(),
            active: active.map(<[usize]>::to_vec),
            split,
            span,
        });
        name
    }
}

/// Build every generated function the tapes asked for, and those their bodies ask for in
/// turn, until none is left.
pub(super) fn derive_callees(functions: &Functions<'_>) -> Result<Vec<HirItem>, LoweringError> {
    let mut items = Vec::new();
    loop {
        let mut calls = functions.calls.borrow_mut();
        let Some(request) = calls.pending.pop() else {
            items.extend(calls.closures.drain(..).map(HirItem::Closure));
            return Ok(items);
        };
        drop(calls);
        let function = generate(functions, &request)?;
        let built = HirItem::Function(function.clone());
        functions.calls.borrow_mut().built.push(built);
        items.push(HirItem::Function(function));
    }
}

fn generate(functions: &Functions<'_>, request: &Request) -> Result<HirFunction, LoweringError> {
    let Some(callee) = functions.callee(&request.target) else {
        return Err(LoweringError::Malformed {
            detail: format!(
                "a call chained to '{}', which names no function",
                request.target
            ),
        });
    };
    let span = functions
        .function(&request.target)
        .map_or(request.span, |function| function.span);
    // The callee's parameters other than those bound to a function value, then its own
    // captures, then each bound function value's captures, as the call passes them.
    let mut names: Vec<String> = Vec::with_capacity(request.inputs.len());
    let mut bound = HashMap::with_capacity(request.inputs.len());
    for (index, param) in callee.params.iter().enumerate() {
        if !request.targets.iter().any(|bound| bound.param == index) {
            names.push(param.name.clone());
        }
    }
    names.extend(callee.captures.iter().map(|capture| capture.name.clone()));
    let mut types = request.inputs.iter().skip(names.len());
    for target in &request.targets {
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
    let mut params = Vec::with_capacity(request.inputs.len() + 1);
    for (name, ty) in names.into_iter().zip(&request.inputs) {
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
        name: request.root.clone(),
        params: params.clone(),
        return_type: request.result.clone(),
        body: callee.body.to_vec(),
        target: HirTarget::Host,
        span,
    };
    let active = request.active.as_deref().unwrap_or_default();
    let differentiated: Vec<&str> = active
        .iter()
        .map(|index| params[*index].name.as_str())
        .collect();
    let tape = tape::linearize(
        &primal,
        &differentiated,
        functions,
        &bound,
        &[],
        request.split,
    )?;
    // A split body is one a second derivative is taken of, which cannot read back the
    // element store a run-time read's adjoint is.
    if let (true, Some(span)) = (request.split, tape::run_time_read(&tape.nodes)) {
        return Err(super::run_time_read(&request.root, span));
    }
    let mut em = Emitter::new(span);
    sweep::forward(&mut em, &tape.nodes)?;

    let (value, return_type) = match &request.active {
        None => (owned(&mut em, &tape.loss)?, request.result.clone()),
        Some(active) => {
            let name = format!("{SEED}{}", params.len());
            let seed = Leaf::Var {
                name: name.clone(),
                ty: request.result.clone(),
            };
            params.push(HirParam {
                name,
                ty: request.result.clone(),
                span,
            });
            let mut adjoints = Adjoints::default();
            adjoints.add(&tape.loss, seed);
            sweep::reverse(&mut em, &tape.nodes, &mut adjoints, &tape.active)?;
            let mut values = Vec::with_capacity(active.len());
            let mut types = Vec::with_capacity(active.len());
            for index in active {
                let param = &params[*index];
                let ty = param.ty.referent().clone();
                let adjoint = match adjoints.materialize(&mut em, &param.name, &ty)? {
                    Some(adjoint) => adjoint,
                    None if emit::tensor_parts(&ty).is_some() => em.zeros(&ty),
                    None => em.float(0.0, &ty),
                };
                values.push(owned(&mut em, &adjoint)?);
                types.push(ty);
            }
            match (values.len(), types.len()) {
                (1, 1) => (values.remove(0), types.remove(0)),
                _ => {
                    let ty = HirType::Tuple(types);
                    let tuple = HirExprKind::TupleLiteral { elements: values };
                    (HirExpr::new(tuple, ty.clone(), span), ty)
                }
            }
        }
    };
    let mut body = em.stmts;
    body.push(HirStmt::Return {
        value: Some(value),
        span,
    });
    Ok(HirFunction {
        result_extents: Vec::new(),
        name: request.name.clone(),
        params,
        return_type,
        body,
        target: HirTarget::Host,
        span,
    })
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
