//! Reverse-mode differentiation of a `@grad` function over its lowered HIR.
//!
//! `@grad func f` lowers to `f` itself and a pure sibling
//!
//! ```text
//! __f__rev(<f's parameters>) -> (<f's result>, <gradient>)
//! ```
//!
//! returning the loss and its gradient: the tangent of the one differentiated parameter, or
//! the struct `f::Grad` with a field per parameter ([`types`]). `grad(f(args))` is a call of
//! `__f__rev` ([`calls`]). The derivative is produced here, at compile time,
//! as ordinary HIR: nothing is recorded while the program runs, and every backend emits
//! `__f__rev` like any other function. The shapes are still in the types at this level,
//! which is the reason the transform lives here rather than over LLVM IR.
//!
//! Three steps. [`tape::linearize`] flattens the body into single-operation bindings,
//! keeping branches and loops as nested tapes and an early exit as a flag they carry,
//! turning each call to a user function into a call of that callee's own generated
//! derivative ([`callee`]), and marking which values depend on a differentiated parameter.
//! [`sweep::forward`] emits those bindings again, reading every tensor operand through a borrow. [`sweep::reverse`]
//! walks the tape backwards from a `1.0` seed at the loss, emitting each operation's
//! adjoint rule ([`rules`]) and summing the adjoints of values used more than once.
//!
//! At a point where the primal's control flow changes (a condition on the edge of
//! switching, a trip count about to change) the derivative is that of the path the primal
//! executes there, because the reverse pass follows exactly that path. This is the
//! language's rule, not an accident of the implementation.
//!
//! A `@grad` method is derived the same way, keyed `Type__method`: a method `__method__rev`
//! in the same `impl`, taking the receiver as the primal does. The tape reads the receiver's fields as constants, except the tensors a `wrt:`
//! path names (`self.encoder.w`, `self.heads[1]`): each is borrowed once at the top of the
//! derivative and that borrow is differentiated like a parameter, its gradient named after
//! the path's last segment (`w`, `heads_1`).
//!
//! A call through a function value is chained or inlined like any other call, so its
//! target must be known here. A function-typed parameter of the `@grad` function itself has no target of
//! its own: the function is derived once per distinct set of targets its `grad`
//! call sites pass ([`Specialization`]), and never on its own.
//!
//! `@grad(order: 2)` also yields each differentiated parameter's Hessian, shaped `S ++ S`
//! for a parameter of shape `S`, last in the returned triple. It is the same
//! transform applied twice: the first derivative's body, extended to return
//! `<gradient, v>` for a direction parameter `v`, is itself linearized and swept, giving
//! `__f__hvp__<param>`, the Hessian-vector product `H v`. `__f__rev` runs it once per unit
//! direction, one row at a time ([`hessian_vector_product`], [`assemble_hessian`]).
//!
//! Without `wrt:` every float scalar and float tensor parameter is differentiated; with it,
//! what it lists ([`Wrt`]).

mod callee;
mod calls;
mod emit;
mod names;
mod rules;
mod sweep;
mod tape;
mod types;

pub(crate) use calls::{GRAD_BUILTIN, KnownTarget};
use std::collections::{HashMap, HashSet};

use ast_types::{Attribute, BinaryOp, Expr, Parameter};
use neuro_hir::{
    HirCapture, HirExpr, HirExprKind, HirFieldInit, HirFunction, HirImpl, HirItem, HirMethod,
    HirParam, HirPlace, HirStmt, HirTarget, HirTensorAxis, HirType,
};
use shared_types::{Literal, Span};

use crate::LoweringError;
use emit::Emitter;
use rules::Adjoints;
use sweep::Sweep;
use tape::{Functions, Leaf, Rerun};

pub(crate) use callee::Calls;
pub(crate) use types::{GradResults, grad_takes_functions, with_gradient_structs};

/// The attribute asking for a derivative.
const GRAD_ATTRIBUTE: &str = "grad";

/// The attribute making a function a constant to every derivative that calls it.
const NO_GRAD_ATTRIBUTE: &str = "no_grad";

/// The attribute rerunning a function's body in the reverse pass instead of keeping records.
const CHECKPOINT_ATTRIBUTE: &str = "checkpoint";

/// A generated derivative's name. No declared name contains `__`.
const REVERSE_PREFIX: &str = "__";
const REVERSE_SUFFIX: &str = "__rev";

/// The prefix of the parameters a specialized derivative takes a closure's captures by.
/// No user name contains `__`, and the tape's own names continue with a digit.
const CAPTURE_PREFIX: &str = "__ad_capture";

/// How a method's key joins its type and name, the mangling every slice uses for
/// `Type__method`.
pub(crate) const METHOD_SEPARATOR: &str = "__";

/// The `@grad` argument selecting what is differentiated.
const WRT_LABEL: &str = "wrt";

/// The `@grad` argument selecting how many derivatives `grad` returns, and the one
/// value of it above the default that the checker accepts.
const ORDER_LABEL: &str = "order";
const SECOND_ORDER: i128 = 2;

/// Joins a derivative's key to a parameter in the name of that parameter's Hessian-vector
/// product, `__<key>__hvp__<param>`.
const HVP_INFIX: &str = "__hvp__";

/// The private tensor method that moves a derivative to its receiver's device.
const HOME_METHOD: &str = "__derivative_home";

/// The direction a Hessian-vector product multiplies the Hessian by.
const DIRECTION: &str = "__ad_direction";

/// The receiver, the root of every `wrt:` field path.
const RECEIVER: &str = "self";

/// Every lowered struct's fields in declaration order, by name: what a field path walks.
pub(crate) type StructFields = HashMap<String, Vec<(String, HirType)>>;

/// What a `@grad` function differentiates and what `grad` of a call to it returns.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GradParams {
    /// Every parameter's name, in declaration order.
    pub(crate) names: Vec<String>,
    pub(crate) wrt: Wrt,
    /// `(result, gradient)`, and the Hessian last under `order: 2`.
    pub(crate) result: HirType,
    /// Whether the function is `@checkpoint` as well.
    pub(crate) checkpoint: bool,
}

/// What the attributes of the functions a derivative calls say of them, by lowered name:
/// `Type__name` for a method.
#[derive(Clone, Default)]
pub(crate) struct Marks {
    /// The `@no_grad` functions, a constant to every derivative.
    pub(crate) no_grad: HashSet<String>,
    pub(crate) checkpoint: HashSet<String>,
    /// The structs with a `Clone`, derived ones included.
    pub(crate) cloned: HashSet<String>,
}

impl Marks {
    pub(crate) fn add(&mut self, name: &str, attributes: &[Attribute]) {
        for (attribute, marked) in [
            (NO_GRAD_ATTRIBUTE, &mut self.no_grad),
            (CHECKPOINT_ATTRIBUTE, &mut self.checkpoint),
        ] {
            if attributes.iter().any(|attr| attr.name.name == attribute) {
                let _ = marked.insert(name.to_string());
            }
        }
    }
}

impl GradParams {
    /// What the `@grad` among `attributes` asks of a function taking `params`, whose `grad`
    /// returns `result`.
    pub(crate) fn of(
        params: &[Parameter],
        attributes: &[Attribute],
        result: HirType,
    ) -> Result<Self, LoweringError> {
        Ok(Self {
            names: params.iter().map(|param| param.name.name.clone()).collect(),
            wrt: Wrt::of(params, attributes)?,
            result,
            checkpoint: attributes
                .iter()
                .any(|attr| attr.name.name == CHECKPOINT_ATTRIBUTE),
        })
    }

    /// The parts of what `grad` returns: the loss, the gradient and the Hessian, if any.
    fn parts(&self) -> &[HirType] {
        match &self.result {
            HirType::Tuple(parts) => parts,
            _ => &[],
        }
    }

    fn hessian(&self) -> Option<&HirType> {
        self.parts().get(2)
    }
}

/// What a `@grad` function differentiates: parameters by name, and the tensors its `wrt:`
/// reaches from the receiver.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Wrt {
    params: Vec<String>,
    fields: Vec<FieldPath>,
}

/// A path from the receiver to a tensor, one step per field or array position.
pub(crate) type FieldPath = Vec<PathStep>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PathStep {
    Field(String),
    Element(usize),
}

impl Wrt {
    /// The selection a `@grad` attribute among `attributes` makes. The checker has refused
    /// every `wrt:` entry that is not a parameter name or a field path rooted at `self`.
    fn of(params: &[Parameter], attributes: &[Attribute]) -> Result<Self, LoweringError> {
        let fields = match types::grad_argument(attributes, WRT_LABEL) {
            Some(Expr::ArrayLiteral { elements, .. }) => elements
                .iter()
                .filter(|entry| !matches!(entry, Expr::Identifier(name) if name.name != RECEIVER))
                .map(|entry| field_path(entry).ok_or_else(unchecked_wrt))
                .collect::<Result<_, _>>()?,
            Some(_) => return Err(unchecked_wrt()),
            None => Vec::new(),
        };
        let params = types::differentiated(params, attributes)
            .into_iter()
            .map(|param| param.name.name.clone())
            .collect();
        Ok(Wrt { params, fields })
    }

    fn selects(&self, name: &str) -> bool {
        self.params.iter().any(|param| param == name)
    }
}

fn unchecked_wrt() -> LoweringError {
    LoweringError::Malformed {
        detail: "a `wrt:` entry the checker should have refused".to_string(),
    }
}

/// The steps of a field path rooted at `self`, `self.a.b[1]`.
fn field_path(entry: &Expr) -> Option<FieldPath> {
    match entry {
        Expr::Identifier(ident) if ident.name == RECEIVER => Some(Vec::new()),
        Expr::FieldAccess { object, field, .. } => {
            let mut path = field_path(object)?;
            path.push(PathStep::Field(field.name.clone()));
            Some(path)
        }
        Expr::Index { object, index, .. } => {
            let Expr::Literal(Literal::Integer(position, _), _) = index.as_ref() else {
                return None;
            };
            let mut path = field_path(object)?;
            path.push(PathStep::Element(usize::try_from(*position).ok()?));
            Some(path)
        }
        _ => None,
    }
}

/// What a field path's gradient is named: the path's last field, followed by the array
/// positions read from it, `w` for `self.layer.w` and `heads_1` for `self.heads[1]`.
fn field_key(path: &[PathStep]) -> String {
    let field = path
        .iter()
        .rposition(|step| matches!(step, PathStep::Field(_)))
        .unwrap_or(0);
    let steps: Vec<String> = path[field.min(path.len())..]
        .iter()
        .map(|step| match step {
            PathStep::Field(name) => name.clone(),
            PathStep::Element(position) => position.to_string(),
        })
        .collect();
    steps.join("_")
}

/// The place `path` names below `root`, typed step by step from the struct layouts.
fn field_place(
    root: HirExpr,
    path: &[PathStep],
    structs: &StructFields,
    span: Span,
) -> Result<HirExpr, LoweringError> {
    path.iter().try_fold(root, |place, step| {
        step_place(place, step, structs, span).ok_or_else(|| LoweringError::Malformed {
            detail: format!("the `wrt:` path '{}' reaches nothing", field_key(path)),
        })
    })
}

fn step_place(
    place: HirExpr,
    step: &PathStep,
    structs: &StructFields,
    span: Span,
) -> Option<HirExpr> {
    let ty = match (step, place.ty.referent()) {
        (PathStep::Field(field), HirType::Struct(owner)) => {
            let (_, ty) = structs.get(owner)?.iter().find(|(name, _)| name == field)?;
            ty.clone()
        }
        (PathStep::Element(_), HirType::Array { element, .. }) => (**element).clone(),
        _ => return None,
    };
    let object = Box::new(place);
    let kind = match step {
        PathStep::Field(field) => HirExprKind::FieldAccess {
            object,
            field: field.clone(),
        },
        PathStep::Element(position) => HirExprKind::Index {
            object,
            index: Box::new(HirExpr::new(
                HirExprKind::Literal(Literal::Integer(i128::try_from(*position).ok()?, None)),
                HirType::I64,
                span,
            )),
        },
    };
    Some(HirExpr::new(kind, ty, span))
}

pub(crate) fn is_grad(attributes: &[Attribute]) -> bool {
    attributes
        .iter()
        .any(|attr| attr.name.name == GRAD_ATTRIBUTE)
}

/// Whether `name` is a derivative [`reverse_name`] named.
fn is_reverse_name(name: &str) -> bool {
    name.starts_with(REVERSE_PREFIX) && name.ends_with(REVERSE_SUFFIX)
}

/// The generated derivative of the lowered function `function`.
pub(crate) fn reverse_name(function: &str) -> String {
    format!("{REVERSE_PREFIX}{function}{REVERSE_SUFFIX}")
}

/// A tensor a method's `wrt:` reaches through its receiver: the name of its gradient, its path, and the place the derivative reads it at.
#[derive(Clone)]
pub(super) struct WrtField {
    pub(super) name: String,
    pub(super) path: FieldPath,
    pub(super) place: HirExpr,
}

/// A `@grad` function taking function-typed parameters, derived for the targets one
/// `grad` call site passes them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Specialization {
    /// The lowered `@grad` function.
    pub(crate) function: String,
    /// What the derivative is named after, `__<key>__rev`.
    pub(crate) key: String,
    /// Each function-typed parameter, by name, with its target.
    pub(crate) targets: Vec<(String, Target)>,
}

/// A function value's target as a call site writes it: a function or a lifted closure by
/// name, and the closure's captures in its layout order. The derivative takes each capture
/// as one more parameter, which the call site passes by reading the captured binding.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Target {
    pub(crate) name: String,
    pub(crate) captures: Vec<HirCapture>,
}

/// Build `__f__rev` for each `@grad` function named in `grads`, and one
/// per entry of `specializations`, out of the fully lowered `items`. It runs once
/// every function is lowered, generic instances and closures included, because a `@grad`
/// body may call any of them. A function taking a function-typed parameter is derived
/// only through its specializations. `marks` says what a call to a marked function is to a
/// derivative.
pub(crate) fn derive_reverses(
    items: &[HirItem],
    grads: &[String],
    specializations: &[Specialization],
    grad_params: &HashMap<String, GradParams>,
    marks: &Marks,
    calls: &mut Calls,
) -> Result<Vec<HirItem>, LoweringError> {
    let functions = Functions::of(items, marks, std::mem::take(calls));
    let primal = |name: &str| {
        functions
            .function(name)
            .ok_or_else(|| LoweringError::Malformed {
                detail: format!("`@grad` function '{name}' was never lowered"),
            })
    };
    let mut derived = Vec::with_capacity(grads.len() + specializations.len());
    for name in grads {
        let primal = primal(name)?;
        // Only a call site knows what a function-typed parameter calls.
        if takes_function(&primal.params) {
            continue;
        }
        derived.extend(derive_reverse(
            primal,
            name,
            &functions,
            &HashMap::new(),
            Vec::new(),
            grad_of(grad_params, name)?,
            &[],
            None,
        )?);
    }
    for specialization in specializations {
        if functions.function(&specialization.function).is_none() {
            // A method's, which `derive_method_reverses` derives beside the method.
            continue;
        }
        let primal = primal(&specialization.function)?;
        let (bound, extra) = bind_targets(primal, specialization)?;
        derived.extend(derive_reverse(
            primal,
            &specialization.key,
            &functions,
            &bound,
            extra,
            grad_of(grad_params, &specialization.function)?,
            &[],
            None,
        )?);
    }
    derived.extend(callee::derive_callees(&functions)?);
    *calls = functions.calls.into_inner();
    Ok(derived)
}

/// What `specialization` binds the function-typed parameters of `primal` to, and the
/// parameters the derivative takes for the captures its targets read.
fn bind_targets(
    primal: &HirFunction,
    specialization: &Specialization,
) -> Result<(HashMap<String, Leaf>, Vec<HirParam>), LoweringError> {
    let mut bound = HashMap::with_capacity(specialization.targets.len());
    let mut extra = Vec::new();
    for (param, target) in &specialization.targets {
        let Some(declared) = primal.params.iter().find(|p| p.name == *param) else {
            return Err(LoweringError::Malformed {
                detail: format!("'{}' has no parameter '{param}'", primal.name),
            });
        };
        let mut captures = Vec::with_capacity(target.captures.len());
        for capture in &target.captures {
            let name = format!("{CAPTURE_PREFIX}{}", extra.len());
            let leaf = Leaf::Var {
                name: name.clone(),
                ty: capture.ty.clone(),
            };
            captures.push((capture.name.clone(), leaf));
            extra.push(HirParam {
                name,
                ty: capture.ty.clone(),
                span: primal.span,
            });
        }
        let leaf = Leaf::Function {
            target: target.name.clone(),
            captures,
            ty: declared.ty.clone(),
        };
        let _ = bound.insert(param.clone(), leaf);
    }
    Ok((bound, extra))
}

fn takes_function(params: &[HirParam]) -> bool {
    params
        .iter()
        .any(|param| matches!(param.ty, HirType::Function { .. }))
}

fn grad_of<'g>(
    grad_params: &'g HashMap<String, GradParams>,
    key: &str,
) -> Result<&'g GradParams, LoweringError> {
    grad_params
        .get(key)
        .ok_or_else(|| LoweringError::Malformed {
            detail: format!("`@grad` function '{key}' was never registered"),
        })
}

/// Give each lowered `@grad` method, one `grad_params` has under its `Type__method` key, a
/// derivative method `__m__rev` in an `impl` of its own, or one per entry of
/// `specializations` when it takes a function value. The derivative is a method so that it
/// takes the receiver exactly as the primal does, and every backend dispatches it like any
/// other method of the type. The `impl` is never a trait's, whose methods the trait lists.
pub(crate) fn derive_method_reverses(
    items: &mut Vec<HirItem>,
    specializations: &[Specialization],
    grad_params: &HashMap<String, GradParams>,
    structs: &StructFields,
    marks: &Marks,
    calls: &mut Calls,
) -> Result<(), LoweringError> {
    let mut derived = Vec::new();
    {
        let functions = Functions::of(items, marks, std::mem::take(calls));
        let blocks = items.iter().filter_map(|item| match item {
            HirItem::Impl(block) => Some(block),
            _ => None,
        });
        let methods = blocks.flat_map(|block| block.methods.iter().map(move |m| (block, m)));
        for (block, method) in methods {
            let (type_name, method_name) = (&block.type_name, &method.name);
            let key = method_key(type_name, method_name);
            let Some(grad) = grad_params.get(&key) else {
                continue;
            };
            // The primal as the transform reads it: named for diagnostics as the program
            // spells it, with `self` left a free variable of the body, which the replay
            // re-reads exactly as the primal did.
            let primal = HirFunction {
                result_extents: Vec::new(),
                name: format!("{type_name}.{method_name}"),
                params: method.params.clone(),
                return_type: method.return_type.clone(),
                body: method.body.clone(),
                target: HirTarget::Host,
                span: method.span,
            };
            let receiver = HirExpr::new(
                HirExprKind::Variable(RECEIVER.to_string()),
                block.self_type.clone(),
                method.span,
            );
            let mut fields = Vec::with_capacity(grad.wrt.fields.len());
            for path in &grad.wrt.fields {
                fields.push(WrtField {
                    name: field_key(path),
                    path: path.clone(),
                    place: field_place(receiver.clone(), path, structs, method.span)?,
                });
            }
            let mut derive = |key: &str, bound: &HashMap<String, Leaf>, extra: Vec<HirParam>| {
                let held = method.self_param.as_ref().map(|_| &receiver);
                let mut items =
                    derive_reverse(&primal, key, &functions, bound, extra, grad, &fields, held)?;
                let HirItem::Function(reverse) = items.remove(0) else {
                    return Err(LoweringError::Malformed {
                        detail: format!("the derivative of '{}' is no function", primal.name),
                    });
                };
                let reverse = HirMethod {
                    name: reverse_name(
                        key.strip_prefix(type_name.as_str())
                            .and_then(|rest| rest.strip_prefix(METHOD_SEPARATOR))
                            .unwrap_or(key),
                    ),
                    self_param: method.self_param.clone(),
                    params: reverse.params,
                    return_type: reverse.return_type,
                    body: reverse.body,
                    span: reverse.span,
                };
                derived.push(HirItem::Impl(HirImpl {
                    type_name: type_name.clone(),
                    self_type: block.self_type.clone(),
                    trait_name: None,
                    span: reverse.span,
                    methods: vec![reverse],
                }));
                // The Hessian-vector products of `order: 2`, and what they call.
                derived.extend(items);
                Ok(())
            };
            // Only a call site knows what a function-typed parameter calls.
            if takes_function(&primal.params) {
                for specialization in specializations.iter().filter(|s| s.function == key) {
                    let (bound, extra) = bind_targets(&primal, specialization)?;
                    derive(&specialization.key, &bound, extra)?;
                }
            } else {
                derive(&key, &HashMap::new(), Vec::new())?;
            }
        }
        derived.extend(callee::derive_callees(&functions)?);
        *calls = functions.calls.into_inner();
    }
    items.extend(derived);
    Ok(())
}

fn method_key(type_name: &str, method: &str) -> String {
    format!("{type_name}{METHOD_SEPARATOR}{method}")
}

/// A first derivative's body, up to the gradients it takes.
struct Derivative {
    em: Emitter,
    /// The loss, held where the reverse sweep cannot overwrite it.
    loss: Leaf,
    gradients: Vec<Gradient>,
    /// Where the first element read at a position known only at run time is, whose adjoint
    /// is an element store no tape can read back.
    run_time_read: Option<Span>,
}

/// One gradient a derivative takes: its name, the value holding it, its type, the
/// differentiated value, and where that was named.
struct Gradient {
    field: String,
    value: Leaf,
    of: HirExpr,
    ty: HirType,
}

/// The first derivative of `primal`: its forward replay and reverse sweep, and each
/// gradient `wrt` and `fields` select, materialized. `bound` gives function-typed
/// parameters their targets.
fn differentiate(
    primal: &HirFunction,
    functions: &Functions<'_>,
    bound: &HashMap<String, Leaf>,
    wrt: &Wrt,
    fields: &[WrtField],
    split: bool,
    rerun: Rerun,
) -> Result<Derivative, LoweringError> {
    let differentiated: Vec<_> = primal
        .params
        .iter()
        .filter(|param| wrt.selects(&param.name))
        .collect();
    let names: Vec<&str> = differentiated
        .iter()
        .map(|param| param.name.as_str())
        .collect();
    let tape = tape::linearize(primal, &names, functions, bound, fields, rerun)?;

    let mut em = Emitter::new(primal.span);
    let mut sweep = Sweep::new(functions, &primal.name, split, &tape.active);
    let loss_ty = primal.return_type.referent();

    // Each gradient as (name, the tape value it is the adjoint of, the differentiated value).
    let mut targets: Vec<(&str, &str, HirExpr)> = differentiated
        .iter()
        .map(|param| {
            let name = param.name.as_str();
            let read = HirExprKind::Variable(name.to_string());
            let value = tape.numbers.get(name).map_or(name, String::as_str);
            (
                name,
                value,
                HirExpr::new(read, param.ty.clone(), param.span),
            )
        })
        .collect();
    for (field, borrow) in fields.iter().zip(&tape.fields) {
        let Some(borrow) = borrow.var_name() else {
            return Err(LoweringError::Malformed {
                detail: format!("the `wrt:` field '{}' was not borrowed", field.name),
            });
        };
        targets.push((&field.name, borrow, field.place.clone()));
    }

    let (reverse, gradients) = em.nested(|em| {
        let mut adjoints = Adjoints::default();
        let one = em.float(1.0, emit::element_type(loss_ty));
        let seed = match loss_ty {
            HirType::Tensor { .. } => em.literal(&[one], loss_ty),
            _ => one,
        };
        adjoints.add(&tape.loss, seed);
        sweep.reverse(em, &tape.nodes, &mut adjoints)?;
        let mut gradients = Vec::with_capacity(targets.len());
        for (field, target, of) in targets {
            let ty = of.ty.referent().clone();
            let value = match adjoints.materialize(em, target, &ty)? {
                Some(gradient) => gradient,
                None => em.zeros(&Leaf::Var {
                    name: target.to_string(),
                    ty: ty.clone(),
                })?,
            };
            gradients.push(Gradient {
                field: field.to_string(),
                value,
                ty,
                of,
            });
        }
        Ok(gradients)
    })?;
    sweep.forward(&mut em, &tape.nodes)?;
    // A borrowed loss (a field read as the result) is copied, since it is returned owned.
    let loss = match &tape.loss {
        Leaf::Var {
            ty: HirType::Tensor { .. },
            ..
        } => tape.loss.clone(),
        loss => em.snapshot(loss)?,
    };
    em.finish(&sweep, reverse);
    Ok(Derivative {
        em,
        loss,
        gradients,
        run_time_read: tape::run_time_read(&tape.nodes),
    })
}

/// Build `__<key>__rev` for the lowered `@grad` function `primal`, where `key` is the name
/// its generated items are derived from: the function's own name, a specialization's key, or
/// `Type__method` for a method. `bound` gives function-typed parameters their targets, and
/// `extra` are the parameters the derivative takes after `primal`'s, for the captures those
/// targets read. `grad` says what is differentiated and what the derivative returns, and
/// `fields` are the tensors it picks of a method's `receiver`. Second derivatives add one
/// `__<key>__hvp__<param>` per differentiated value, after the derivative.
#[expect(
    clippy::too_many_arguments,
    reason = "each is a separate part of what is derived"
)]
fn derive_reverse(
    primal: &HirFunction,
    key: &str,
    functions: &Functions<'_>,
    bound: &HashMap<String, Leaf>,
    extra: Vec<HirParam>,
    grad: &GradParams,
    fields: &[WrtField],
    receiver: Option<&HirExpr>,
) -> Result<Vec<HirItem>, LoweringError> {
    // A second derivative linearizes the first one's body, so its calls are split: a record
    // crossing a call is something no tape reads.
    // ponytail: `@checkpoint` saves no memory under `order: 2`, since the second pass would have
    // to read a stack by position; a node for that read is the upgrade.
    let rerun = match (grad.hessian().is_some(), grad.checkpoint) {
        (true, _) => Rerun::Nothing,
        (false, true) => Rerun::Loops,
        (false, false) => Rerun::Inlined,
    };
    let split = grad.hessian().is_some();
    let mut held = primal.clone();
    let mut derivative = differentiate(primal, functions, bound, &grad.wrt, fields, split, rerun)?;
    let span = primal.span;
    let mut hessians = Vec::new();
    let mut generated = Vec::new();
    if split {
        // A Hessian-vector product is a free function, so it takes the receiver as a
        // parameter.
        let taken = receiver.map(|receiver| HirParam {
            name: RECEIVER.to_string(),
            ty: receiver.ty.clone(),
            span,
        });
        held.params = taken.into_iter().chain(held.params).collect();
        // The first derivative calls generated functions, which the second one chains like
        // any callee, so they are built first and made callable, with those an earlier
        // derivative built. Their bodies only call functions already built, so the functions
        // the second pass asks for are closed.
        generated = callee::derive_callees(functions)?;
        let mut callable = functions.items.to_vec();
        let built = functions.calls.borrow().built.clone();
        callable.extend(built);
        let second = Functions::of(&callable, functions.marks, functions.calls.take());
        for gradient in &derivative.gradients {
            let hvp =
                hessian_vector_product(&held, key, &second, &derivative, gradient, &extra, fields)?;
            hessians.push(hvp);
        }
        generated.extend(callee::derive_callees(&second)?);
        functions.calls.replace(second.calls.into_inner());
    }

    let gradients: Vec<_> = derivative
        .gradients
        .iter()
        .map(|gradient| (gradient, gradient.value.clone()))
        .collect();
    let mut second = Vec::with_capacity(hessians.len());
    for (gradient, hvp) in derivative.gradients.iter().zip(&hessians) {
        let hessian = assemble_hessian(&mut derivative.em, &held, hvp, &gradient.ty)?;
        second.push((gradient, hessian));
    }

    let mut params = primal.params.clone();
    params.extend(extra);
    let [_, gradient_ty, rest @ ..] = grad.parts() else {
        return Err(LoweringError::Malformed {
            detail: format!("`grad` of '{}' returns no gradient", primal.name),
        });
    };
    let mut elements = vec![
        emit::operand_owned(&derivative.loss, span),
        gathered(gradient_ty, &gradients, span),
    ];
    elements.extend(rest.iter().map(|ty| gathered(ty, &second, span)));
    let result = HirExpr::new(
        HirExprKind::TupleLiteral { elements },
        grad.result.clone(),
        span,
    );
    let mut body = derivative.em.stmts;
    body.push(HirStmt::Return {
        value: Some(result),
        span,
    });

    let mut items = vec![HirItem::Function(HirFunction {
        result_extents: Vec::new(),
        name: reverse_name(key),
        params,
        return_type: grad.result.clone(),
        body,
        target: HirTarget::Host,
        span,
    })];
    items.extend(hessians.into_iter().map(HirItem::Function));
    items.extend(generated);
    Ok(items)
}

/// `derivatives` as `grad` returns them: the struct `ty` with one field each, or the one
/// there is. A tensor goes to the device of the value it is the derivative of.
fn gathered(ty: &HirType, derivatives: &[(&Gradient, Leaf)], span: Span) -> HirExpr {
    let placed = |gradient: &Gradient, value: &Leaf| {
        let value = emit::operand_owned(value, span);
        if !matches!(value.ty, HirType::Tensor { .. }) {
            return value;
        }
        let ty = value.ty.clone();
        let callee = HirExprKind::FieldAccess {
            object: Box::new(gradient.of.clone()),
            field: HOME_METHOD.to_string(),
        };
        let call = HirExprKind::Call {
            callee: Box::new(HirExpr::new(callee, ty.clone(), span)),
            args: vec![value],
        };
        HirExpr::new(call, ty, span)
    };
    if let (HirType::Struct(name), false) = (ty, derivatives.is_empty()) {
        let fields = derivatives
            .iter()
            .map(|(gradient, value)| HirFieldInit {
                name: gradient.field.clone(),
                value: Box::new(placed(gradient, value)),
                span: gradient.of.span,
            })
            .collect();
        let literal = HirExprKind::StructLiteral {
            name: name.clone(),
            fields,
            base: None,
        };
        return HirExpr::new(literal, ty.clone(), span);
    }
    match derivatives {
        [(gradient, value), ..] => placed(gradient, value),
        [] => HirExpr::new(
            HirExprKind::TupleLiteral { elements: vec![] },
            HirType::Void,
            span,
        ),
    }
}

/// `__<key>__hvp__<param>`: the product of `gradient`'s parameter's Hessian with a
/// direction `v`, taking `primal`'s parameters (function-typed ones aside, which the
/// derivative has already bound to their targets), `extra`, and `v` last. `functions` can
/// also call the generated functions the derivative calls, and `gradient` may be one of
/// `fields` rather than a parameter's.
///
/// It is reverse mode applied to reverse mode. `derivative`'s body, followed by
/// `<gradient, v>`, is a function of the parameters whose gradient is `H v`, since the
/// Hessian is symmetric; that body is linearized and swept exactly as a `@grad` body is.
fn hessian_vector_product(
    primal: &HirFunction,
    key: &str,
    functions: &Functions<'_>,
    derivative: &Derivative,
    gradient: &Gradient,
    extra: &[HirParam],
    fields: &[WrtField],
) -> Result<HirFunction, LoweringError> {
    if let Some(span) = derivative.run_time_read {
        return Err(run_time_read(&primal.name, span));
    }
    let span = primal.span;
    let direction_ty = match &gradient.ty {
        tensor @ HirType::Tensor { .. } => HirType::Reference {
            inner: Box::new(tensor.clone()),
            mutable: false,
        },
        scalar => scalar.clone(),
    };
    let direction = Leaf::Var {
        name: DIRECTION.to_string(),
        ty: direction_ty.clone(),
    };
    let mut em = derivative.em.clone();
    let product = em.binary(BinaryOp::Multiply, &gradient.value, &direction)?;
    let projected = match &gradient.ty {
        HirType::Tensor { .. } => em.sum_all(&product),
        _ => product,
    };
    let loss_ty = emit::element_type(&gradient.ty).clone();
    let mut body = em.stmts;
    body.push(HirStmt::Return {
        value: Some(emit::operand_owned(&projected, span)),
        span,
    });

    // A parameter the Hessian's loop cannot pass by value on every call (a struct, an array,
    // a string) is taken by shared borrow, and the body reads it through the borrow.
    let mut bound = HashMap::new();
    let mut params: Vec<HirParam> = primal
        .params
        .iter()
        .filter(|param| !matches!(param.ty, HirType::Function { .. }))
        .cloned()
        .map(|mut param| {
            if !is_repeated(&param.ty) {
                param.ty = HirType::Reference {
                    inner: Box::new(param.ty),
                    mutable: false,
                };
                let leaf = Leaf::Var {
                    name: param.name.clone(),
                    ty: param.ty.clone(),
                };
                let _ = bound.insert(param.name.clone(), leaf);
            }
            param
        })
        .collect();
    params.extend_from_slice(extra);
    params.push(HirParam {
        name: DIRECTION.to_string(),
        ty: direction_ty,
        span,
    });
    // Named as the primal, so a construct the second sweep refuses is reported against it.
    let projection = HirFunction {
        result_extents: Vec::new(),
        name: primal.name.clone(),
        params,
        return_type: loss_ty,
        body,
        target: HirTarget::Host,
        span,
    };
    let field: Vec<WrtField> = fields
        .iter()
        .filter(|field| field.name == gradient.field)
        .cloned()
        .collect();
    let wrt = Wrt {
        params: match field.is_empty() {
            true => vec![gradient.field.clone()],
            false => Vec::new(),
        },
        fields: Vec::new(),
    };
    let second = differentiate(
        &projection,
        functions,
        &bound,
        &wrt,
        &field,
        false,
        Rerun::Nothing,
    )?;
    let [hvp] = second.gradients.as_slice() else {
        return Err(LoweringError::Malformed {
            detail: format!("the Hessian of '{}' took other gradients", gradient.field),
        });
    };
    let mut body = second.em.stmts;
    body.push(HirStmt::Return {
        value: Some(emit::operand_owned(&hvp.value, span)),
        span,
    });
    Ok(HirFunction {
        result_extents: Vec::new(),
        name: format!("{REVERSE_PREFIX}{key}{HVP_INFIX}{}", gradient.field),
        params: projection.params,
        return_type: gradient.ty.clone(),
        body,
        target: HirTarget::Host,
        span,
    })
}

/// The refusal of a slice at a position known only at run time under `order: 2`: its adjoint
/// is a loop of element stores, which the second sweep cannot read back.
fn run_time_read(function: &str, span: Span) -> LoweringError {
    LoweringError::NotDifferentiable {
        function: function.to_string(),
        construct: "a slice at a position known only at run time, under `order: 2`".to_string(),
        span,
    }
}

/// Emit into `em` the Hessian of a parameter of type `ty`, one row per element:
/// row `i` is `hvp` along the `i`-th unit direction. The rows are written into an `[n, n]`
/// tensor, which is then re-described at `S ++ S`.
// ponytail: n Hessian-vector products, each a full second sweep, so the Hessian costs n
// times the derivative; a forward-over-reverse sweep carrying n tangents at once is the
// upgrade if large Hessians need it.
fn assemble_hessian(
    em: &mut Emitter,
    primal: &HirFunction,
    hvp: &HirFunction,
    ty: &HirType,
) -> Result<Leaf, LoweringError> {
    let span = em.span();
    // Each parameter as the derivative holds it: the primal's own, then the extra ones.
    let mut args = Vec::with_capacity(hvp.params.len());
    for param in &hvp.params[..hvp.params.len().saturating_sub(1)] {
        let held = primal.params.iter().find(|held| held.name == param.name);
        args.push(repeated_argument(held.unwrap_or(param)));
    }
    let callee = HirExpr::new(
        HirExprKind::Variable(hvp.name.clone()),
        HirType::Function {
            params: hvp.params.iter().map(|param| param.ty.clone()).collect(),
            ret: Box::new(ty.clone()),
        },
        span,
    );
    // A number's second derivative is the one product along `1`.
    let Some((element, extents)) = emit::tensor_parts(ty) else {
        args.push(emit::operand(&em.float(1.0, ty), span));
        let value = em.fresh();
        let call = HirExprKind::Call {
            callee: Box::new(callee),
            args,
        };
        em.declare(value.clone(), HirExpr::new(call, ty.clone(), span));
        return Ok(Leaf::Var {
            name: value,
            ty: ty.clone(),
        });
    };
    let element = element.clone();
    let hessian_ty = emit::tensor_type(&element, &[extents.as_slice(), &extents].concat());
    let count = extents.iter().product::<usize>();
    let flat_ty = emit::tensor_type(&element, &[count]);
    let square_ty = emit::tensor_type(&element, &[count, count]);
    let variable = |name: &str, ty: &HirType| {
        HirExpr::new(HirExprKind::Variable(name.to_string()), ty.clone(), span)
    };

    let size = em.fresh();
    em.declare(
        size.clone(),
        em.count(i128::try_from(count).unwrap_or(i128::MAX)),
    );
    let square = em.fresh();
    let zero = em.zero(&square_ty)?;
    em.declare_mut(square.clone(), zero);
    let row = em.fresh();
    em.declare_mut(row.clone(), em.count(0));
    let (rows, ()) = em.nested(|em| {
        let unit = em.fresh();
        let zero = em.zero(&flat_ty)?;
        em.declare_mut(unit.clone(), zero);
        em.push(HirStmt::Assign {
            place: HirPlace::TensorIndex {
                object: Box::new(variable(&unit, &flat_ty)),
                axes: vec![HirTensorAxis::Position(variable(&row, &HirType::I64))],
                ty: element.clone(),
            },
            value: HirExpr::new(
                HirExprKind::Literal(Literal::Float(1.0, None)),
                element.clone(),
                span,
            ),
            span,
        });
        let unit = Leaf::Var {
            name: unit,
            ty: flat_ty.clone(),
        };
        let direction = em.reshape(&unit, ty.clone())?;
        let mut call_args = args.clone();
        call_args.push(emit::operand(&direction, span));
        let product = em.fresh();
        em.declare(
            product.clone(),
            HirExpr::new(
                HirExprKind::Call {
                    callee: Box::new(callee.clone()),
                    args: call_args,
                },
                ty.clone(),
                span,
            ),
        );
        let product = Leaf::Var {
            name: product,
            ty: ty.clone(),
        };
        let flat = em.reshape(&product, flat_ty.clone())?;
        let column = em.fresh();
        em.declare_mut(column.clone(), em.count(0));
        let (columns, ()) = em.nested(|em| {
            let at = |name: &str| HirTensorAxis::Position(variable(name, &HirType::I64));
            em.push(HirStmt::Assign {
                place: HirPlace::TensorIndex {
                    object: Box::new(variable(&square, &square_ty)),
                    axes: vec![at(&row), at(&column)],
                    ty: element.clone(),
                },
                value: HirExpr::new(
                    HirExprKind::TensorIndex {
                        object: Box::new(emit::operand(&flat, span)),
                        axes: vec![at(&column)],
                    },
                    element.clone(),
                    span,
                ),
                span,
            });
            em.step(&column, 1);
            Ok(())
        })?;
        em.push(HirStmt::While {
            label: None,
            condition: em.compare(BinaryOp::Less, &column, Some(&size)),
            body: columns,
            span,
        });
        em.step(&row, 1);
        Ok(())
    })?;
    em.push(HirStmt::While {
        label: None,
        condition: em.compare(BinaryOp::Less, &row, Some(&size)),
        body: rows,
        span,
    });
    let square = Leaf::Var {
        name: square,
        ty: square_ty,
    };
    em.reshape(&square, hessian_ty)
}

/// Whether the Hessian's loop passes a parameter of type `ty` as it is on every call: a
/// borrow or a number, or an owned tensor, which it copies.
fn is_repeated(ty: &HirType) -> bool {
    matches!(ty, HirType::Reference { .. } | HirType::Tensor { .. })
        || crate::is_numeric(ty)
        || matches!(ty, HirType::Bool | HirType::Char)
}

/// What the Hessian's loop passes for `param` of `primal` on every one of its calls. A
/// borrow or a number is passed as it is, and an owned tensor copied, since each call
/// consumes one. Any other value is lent: the Hessian-vector product takes it by borrow.
fn repeated_argument(param: &HirParam) -> HirExpr {
    let span = param.span;
    let read = HirExpr::new(
        HirExprKind::Variable(param.name.clone()),
        param.ty.clone(),
        span,
    );
    match &param.ty {
        HirType::Tensor { .. } => {
            let method = HirExpr::new(
                HirExprKind::FieldAccess {
                    object: Box::new(read),
                    field: tape::CLONE_METHOD.to_string(),
                },
                param.ty.clone(),
                span,
            );
            HirExpr::new(
                HirExprKind::Call {
                    callee: Box::new(method),
                    args: Vec::new(),
                },
                param.ty.clone(),
                span,
            )
        }
        ty if is_repeated(ty) => read,
        ty => HirExpr::new(
            HirExprKind::Reference {
                operand: Box::new(read),
                mutable: false,
            },
            HirType::Reference {
                inner: Box::new(ty.clone()),
                mutable: false,
            },
            span,
        ),
    }
}
