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
//! The inputs are the call's arguments followed by a closure's captures. A tensor, struct or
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
    HirExpr, HirExprKind, HirFunction, HirItem, HirParam, HirStmt, HirTarget, HirType,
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

/// The reverse function's last parameter, the adjoint of the callee's result.
const SEED: &str = "__ad_seed";

/// The type a call passes an input of type `ty` at, `None` for one it cannot pass
/// without moving or copying it: a function value, or a value of any other kind.
pub(super) fn passed_type(leaf: &Leaf) -> Option<HirType> {
    if matches!(leaf, Leaf::Function { .. }) {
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

/// One generated function: its name, the callee and the types it is called at, and the
/// active inputs for a reverse function (`None` for a forward one).
struct Request {
    name: String,
    /// The `@grad` function whose body first called it, which a refusal names.
    root: String,
    target: String,
    inputs: Vec<HirType>,
    result: HirType,
    active: Option<Vec<usize>>,
    /// The first call asking for it, standing for a closure's position.
    span: Span,
}

/// Every generated function by what it is generated for, and the ones still to build.
#[derive(Default)]
pub(crate) struct Calls {
    names: HashMap<String, String>,
    pending: Vec<Request>,
}

impl Calls {
    /// The forward function of `target` called on `inputs`.
    pub(super) fn forward(
        &mut self,
        root: &str,
        target: &str,
        inputs: &[HirType],
        result: &HirType,
        span: Span,
    ) -> String {
        self.name(FORWARD_PREFIX, (root, span), target, inputs, result, None)
    }

    /// The reverse function of `target` called on `inputs`, the ones at `active` active.
    pub(super) fn reverse(
        &mut self,
        root: &str,
        target: &str,
        inputs: &[HirType],
        result: &HirType,
        active: &[usize],
        span: Span,
    ) -> String {
        self.name(
            REVERSE_PREFIX,
            (root, span),
            target,
            inputs,
            result,
            Some(active),
        )
    }

    fn name(
        &mut self,
        prefix: &str,
        (root, span): (&str, Span),
        target: &str,
        inputs: &[HirType],
        result: &HirType,
        active: Option<&[usize]>,
    ) -> String {
        let key = format!("{prefix} {target} {inputs:?} {result:?} {active:?}");
        if let Some(name) = self.names.get(&key) {
            return name.clone();
        }
        let name = format!("{prefix}{}", self.names.len());
        let _ = self.names.insert(key, name.clone());
        self.pending.push(Request {
            name: name.clone(),
            root: root.to_string(),
            target: target.to_string(),
            inputs: inputs.to_vec(),
            result: result.clone(),
            active: active.map(<[usize]>::to_vec),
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
        let Some(request) = functions.calls.borrow_mut().pending.pop() else {
            return Ok(items);
        };
        items.push(HirItem::Function(generate(functions, &request)?));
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
    let names = callee
        .params
        .iter()
        .map(|param| param.name.as_str())
        .chain(callee.captures.iter().map(|capture| capture.name.as_str()));
    let mut params = Vec::with_capacity(request.inputs.len() + 1);
    let mut bound = HashMap::with_capacity(request.inputs.len());
    for (name, ty) in names.zip(&request.inputs) {
        let leaf = Leaf::Var {
            name: name.to_string(),
            ty: ty.clone(),
        };
        let _ = bound.insert(name.to_string(), leaf);
        params.push(HirParam {
            name: name.to_string(),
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
    let tape = tape::linearize(&primal, &differentiated, functions, &bound, &[], false)?;
    let mut em = Emitter::new(span);
    sweep::forward(&mut em, &tape.nodes)?;

    let (value, return_type) = match &request.active {
        None => (owned(&mut em, &tape.loss)?, request.result.clone()),
        Some(active) => {
            let seed = Leaf::Var {
                name: SEED.to_string(),
                ty: request.result.clone(),
            };
            params.push(HirParam {
                name: SEED.to_string(),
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
