//! Linearization of a `@grad` body into a tape of single-operation bindings.
//!
//! Every value the body computes becomes one [`Entry`] whose operands are [`Leaf`]s: a
//! named value or a scalar constant written in place. Control flow keeps its structure:
//! an `if` or a `match` becomes a [`Branch`] holding one tape per arm, every loop a [`Loop`]
//! holding the tapes of its condition and body, and an early exit a flag those carry
//! ([`exits`]). The reverse sweep then walks tapes backwards and
//! never has to walk an expression.
//!
//! Mutation is versioning. Each assignment rebinds the name to the leaf of its new value,
//! so within one straight-line tape every value keeps its own binding. A binding an arm
//! or a loop body reassigns leaves the construct through a [`Slot`], the one mutable
//! binding the derivative function declares per such value.
//!
//! The rule set is closed on purpose. A construct outside it is refused with its span
//! even when it would be inactive, because the forward replay re-emits the whole body
//! with every tensor operand BORROWED (the reverse pass reads operands again after the
//! forward ops that, in the primal, might have consumed them), and only a construct this
//! module rebuilds can be re-emitted that way.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use ast_types::{BinaryOp, UnaryOp};
use neuro_hir::{
    HirCapture, HirClosure, HirCollectionKind, HirEnum, HirExpr, HirExprKind, HirFunction, HirImpl,
    HirItem, HirMathOp, HirMethod, HirParam, HirReduceOp, HirSelfParam, HirStmt, HirStruct,
    HirTensorApply, HirTensorAxis, HirType,
};
use shared_types::Span;

use crate::{LoweringError, is_numeric};

use super::callee::{Calls, Signature};
use super::emit::{self, tensor_parts};
use super::{FieldPath, METHOD_SEPARATOR, Marks, RECEIVER, WrtField};
use exits::{Frame, FrameKind, Guard};
use leaf::{Step, TAG_PART, clone_call, cloned_tensor, is_arithmetic, payload_part};
use positions::{
    bool_leaf, describe_expr, integer_leaf, is_scalar, is_slot_type, known_bool, literal_index,
    repeats, slice_sources,
};

mod calls;
mod control;
mod copies;
mod exits;
mod leaf;
mod matching;
mod merge;
mod positions;
mod stacks;

pub(super) use leaf::is_place_type;
pub(super) use positions::is_float_valued;

/// The prefix of every name the tape generates. User names may not contain `__`, so no
/// generated name can shadow a binding the body declared.
const ENTRY_PREFIX: &str = "__ad_v";

/// The prefix of a binding only the tape reads, which no source can spell.
const HIDDEN_PREFIX: &str = "#";

/// The tensor method that copies a buffer into a fresh handle, as every backend spells it.
pub(super) const CLONE_METHOD: &str = "clone";

/// What a function value chosen at run time is refused as.
const RUN_TIME_TARGET: &str =
    "a function value chosen at run time; call each function directly where the choice is made";

/// The trait whose impl runs code when a value is dropped.
const DROP_TRAIT: &str = "Drop";

/// What a call to a `@gpu` function is refused as. Differentiating through a call runs the
/// callee's body inside the host derivative, which `@gpu` forbids.
const GPU_CALL: &str = "a call to a `@gpu` function, whose body would run on the host inside the derivative; mark it `@no_grad` to call it as a constant";

/// What a call to a `@kernel` function is refused as. It writes through `&mut` tensors on
/// the device and returns nothing, so the tape has no value to differentiate.
const KERNEL_CALL: &str = "a call to a `@kernel` function, which writes its result through `&mut` tensors on the GPU and has no derivative; call it outside the `@grad` body";

/// A tape operand.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Leaf {
    /// A tape entry, a slot, a parameter, or a module constant, at the type it is read
    /// at: a parameter keeps its reference type.
    Var { name: String, ty: HirType },
    /// A value written in place wherever it is needed: a scalar literal, which is `Copy`,
    /// or a struct or array place rooted at a binding of the derivative function, which the
    /// body cannot assign to, so every read of it is the same value.
    Const(HirExpr),
    /// An aggregate the body built or changed, held part by part: a read of a part is the
    /// part's leaf, so an active tensor in it is differentiated like any other tape value.
    /// A struct's parts are named by field, a tuple's and an array's by position, and an
    /// enum's are its tag and the payloads of the variants it was built as. It becomes a
    /// value again only where a call needs one ([`emit::operand`]).
    Built {
        parts: Vec<(String, Leaf)>,
        ty: HirType,
    },
    /// No value: what an arm that leaves the body gives in place of one, and what a returned
    /// value, a `break` value or an uninitialized binding is before it is set. No path that
    /// reads it can run.
    Unset,
    /// A function value whose target is known here: a function or a lifted closure by
    /// name, each capture bound to the leaf it snapshots where the closure was written.
    /// It is never an operand. A call through it calls the target, and a slot refuses
    /// it, which is what refuses a target chosen at run time.
    Function {
        target: String,
        captures: Vec<(String, Leaf)>,
        ty: HirType,
    },
}

impl Leaf {
    pub(super) fn ty(&self) -> &HirType {
        match self {
            Leaf::Var { ty, .. } | Leaf::Function { ty, .. } | Leaf::Built { ty, .. } => ty,
            Leaf::Unset => &HirType::Void,
            Leaf::Const(expr) => &expr.ty,
        }
    }

    /// The type of the value itself, looking through a borrowed parameter.
    pub(super) fn value_ty(&self) -> &HirType {
        self.ty().referent()
    }

    pub(super) fn var_name(&self) -> Option<&str> {
        match self {
            Leaf::Var { name, .. } => Some(name),
            Leaf::Const(_) | Leaf::Function { .. } | Leaf::Built { .. } | Leaf::Unset => None,
        }
    }
}

/// Where one element of a tensor is.
#[derive(Debug, Clone)]
pub(super) enum Spot {
    /// A position per axis, each of which may be known only at run time.
    Axes(Vec<Leaf>),
    /// The row-major offset in the whole tensor, in range by construction.
    Flat(Leaf),
}

impl Spot {
    /// The index a read or a write of the element is written with.
    pub(super) fn axes(&self, span: Span) -> Vec<HirTensorAxis> {
        match self {
            Spot::Axes(positions) => positions
                .iter()
                .map(|leaf| HirTensorAxis::Position(emit::operand(leaf, span)))
                .collect(),
            Spot::Flat(at) => vec![HirTensorAxis::Flat(emit::operand(at, span))],
        }
    }
}

/// The one operation a tape entry performs.
#[derive(Debug, Clone)]
pub(super) enum Op {
    Binary {
        op: BinaryOp,
        left: Leaf,
        right: Leaf,
    },
    Unary {
        op: UnaryOp,
        operand: Leaf,
    },
    Reduce {
        receiver: Leaf,
        op: HirReduceOp,
        axis: Option<usize>,
    },
    /// A tensor built from scalar elements, `Tensor::scalar(v)` among them.
    Literal(Vec<Leaf>),
    /// One element read.
    Read {
        object: Leaf,
        at: Spot,
    },
    /// `object` with `value` stored at `at`, or added to the element there. Only a loop over
    /// every element writes one, into a tensor nothing reads until the loop is done, so the
    /// replay moves `object` and writes its buffer in place. A store is into an element
    /// still holding the zero the tensor was filled with.
    Write {
        object: Leaf,
        at: Spot,
        value: Box<Leaf>,
        add: bool,
    },
    /// A slice. `sources[r]` is the row-major offset in `object` of the result's element
    /// `r`, or `None` when some position is known only at run time.
    Slice {
        object: Leaf,
        axes: Vec<HirTensorAxis>,
        sources: Option<Vec<usize>>,
    },
    /// `.t()`, `.permute(...)`, `.reshape(...)` or `.flatten(...)`. The node consumes its
    /// receiver, so the replay casts a copy.
    ShapeCast {
        receiver: Leaf,
        permutation: Option<Vec<usize>>,
    },
    /// `value as T` between two integer or float types.
    Convert(Leaf),
    /// An elementwise math function of a scalar or a tensor. The exponent of a `Pow` and the
    /// bounds of a `Clamp` are read but never differentiated.
    Math {
        op: HirMathOp,
        operand: Leaf,
        args: Vec<Leaf>,
    },
    /// An `einsum` contraction, with the HIR node's letter tables.
    Einsum {
        operands: Vec<Leaf>,
        inputs: Vec<Vec<usize>>,
        output: Vec<usize>,
        extents: Vec<usize>,
    },
    /// A value with no operand at all (`zeros()`, `ones()`, `identity()`), replayed as
    /// written.
    Constant(HirExpr),
    /// A call chained to its callee's generated functions, boxed for its size.
    Call(Box<ChainedCall>),
    /// Element `index` of the tuple a chained call returned, `of`.
    Part {
        of: Leaf,
        index: usize,
    },
    /// `.map(f)` or `.zip(other, f)` as one traversal, boxed for its size.
    Traverse(Box<Traversal>),
}

/// A call of the callee `signature` names on `inputs`: its arguments, then a closure's
/// captures. `active` lists the inputs an adjoint goes back to, and is empty when nothing
/// of the result has one.
#[derive(Debug, Clone)]
pub(super) struct ChainedCall {
    pub(super) signature: Signature,
    pub(super) inputs: Vec<Leaf>,
    pub(super) active: Vec<usize>,
}

/// A `.map(f)` or `.zip(other, f)` as one traversal calling `forward`, a closure over the
/// callee's generated forward function. The reverse pass calls the callee's joint function
/// once per element, for the inputs at `active`: the element of the receiver, that of `other`,
/// then `captures`, whose adjoints sum over every element.
#[derive(Debug, Clone)]
pub(super) struct Traversal {
    pub(super) kind: HirTensorApply,
    pub(super) receiver: Leaf,
    pub(super) other: Option<Leaf>,
    pub(super) forward: Lambda,
    pub(super) signature: Signature,
    pub(super) captures: Vec<Leaf>,
    pub(super) active: Vec<usize>,
}

/// A closure the derivative generated: the lifted item's name, the tape values it captures,
/// and the types of its parameters and result.
#[derive(Debug, Clone)]
pub(super) struct Lambda {
    pub(super) name: String,
    pub(super) captures: Vec<HirCapture>,
    pub(super) params: Vec<HirType>,
    pub(super) ret: HirType,
}

impl Lambda {
    /// The closure value, as a traversal's function argument.
    pub(super) fn value(&self, span: Span) -> HirExpr {
        let kind = HirExprKind::Closure {
            name: self.name.clone(),
            captures: self.captures.clone(),
        };
        let ty = HirType::Function {
            params: self.params.clone(),
            ret: Box::new(self.ret.clone()),
        };
        HirExpr::new(kind, ty, span)
    }
}

#[derive(Debug, Clone)]
pub(super) struct Entry {
    pub(super) name: String,
    pub(super) ty: HirType,
    pub(super) op: Op,
    pub(super) span: Span,
    /// Whether the value depends on a differentiated parameter, and so has an adjoint.
    pub(super) active: bool,
}

/// A value a branch or a loop leaves behind: the value of an `if` expression, or a
/// binding an arm or the loop body reassigns. It lives in a mutable binding of its own,
/// declared before the construct, because its value is decided inside it.
#[derive(Debug, Clone)]
pub(super) struct Slot {
    pub(super) name: String,
    pub(super) ty: HirType,
    pub(super) active: bool,
}

impl Slot {
    fn is_float(&self) -> bool {
        is_float_valued(&self.ty)
    }
}

/// One arm of a [`Branch`]: its tape, and the value it gives each of the branch's merges.
#[derive(Debug)]
pub(super) struct Arm {
    pub(super) nodes: Vec<Node>,
    pub(super) outs: Vec<Leaf>,
}

/// An `if`. An `else if` chain is an `else` arm holding the next branch, and a missing
/// `else` is an empty arm.
#[derive(Debug)]
pub(super) struct Branch {
    pub(super) condition: Leaf,
    pub(super) merges: Vec<Slot>,
    pub(super) arms: [Arm; 2],
    /// Names what the arm taken keeps for the reverse pass.
    pub(super) record: String,
    /// Whether this is code of a `@checkpoint` function, always the first arm, whose reverse
    /// pass runs it again instead of reading what it kept.
    pub(super) checkpoint: bool,
    pub(super) span: Span,
}

/// A binding a loop body reassigns: its slot, and the value it held before the loop.
#[derive(Debug)]
pub(super) struct Carried {
    pub(super) slot: Slot,
    pub(super) entry: Leaf,
}

/// A `while`. The body reads each carried value through its slot and leaves the next
/// iteration's value in `outs`; `count` names the iteration counter the forward pass
/// keeps, which is how the reverse pass knows how many iterations to undo.
#[derive(Debug)]
pub(super) struct Loop {
    pub(super) carried: Vec<Carried>,
    pub(super) condition: Vec<Node>,
    pub(super) test: Leaf,
    pub(super) body: Vec<Node>,
    pub(super) outs: Vec<Leaf>,
    pub(super) count: String,
    /// Names the stack each iteration pushes what it keeps onto.
    pub(super) record: String,
    pub(super) span: Span,
}

#[derive(Debug)]
pub(super) enum Node {
    Entry(Entry),
    Branch(Branch),
    Loop(Loop),
    /// A record pushed onto a stack of the derivative being read, part by part. `active`
    /// says which parts have an adjoint.
    Push {
        stack: String,
        values: Vec<Leaf>,
        active: Vec<bool>,
    },
    /// The last record of `stack` taken off it, each part bound to one of `taken`.
    Pop {
        stack: String,
        taken: Vec<Slot>,
    },
}

/// What of a tape the reverse pass runs again.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Rerun {
    /// Nothing: no reverse pass is emitted, or a second derivative reads it back.
    Nothing,
    /// The `@checkpoint` callees inlined into it.
    Inlined,
    /// Its loops as well: both passes of a `@checkpoint` function are in one frame, where its
    /// other values are read as soon as they are made, so running them again would save none.
    Loops,
    /// All of it: the reverse pass of a `@checkpoint` function is a function of its own.
    Body,
}

pub(super) struct Tape {
    pub(super) nodes: Vec<Node>,
    pub(super) active: HashSet<String>,
    pub(super) loss: Leaf,
    /// The borrow of each `wrt:` field, in the order `linearize` was given them: the value
    /// whose adjoint is that field's gradient.
    pub(super) fields: Vec<Leaf>,
    /// The value read from each differentiated parameter that borrows a number.
    pub(super) numbers: HashMap<String, String>,
}

/// Every lowered function, method and lifted closure of the program by name: what a call
/// reaches.
pub(super) struct Functions<'f> {
    named: HashMap<&'f str, &'f HirFunction>,
    closures: HashMap<&'f str, &'f HirClosure>,
    /// Each method and associated function by its `Type__name` key, with its parameters as
    /// a call passes them: the receiver first, as a parameter named `self`.
    methods: HashMap<String, (Vec<HirParam>, &'f HirMethod)>,
    /// Every struct by name, which a by-value copy walks.
    pub(super) structs: HashMap<&'f str, &'f HirStruct>,
    /// Every enum by name, which a by-value copy and a pattern read.
    enums: HashMap<&'f str, &'f HirEnum>,
    /// The types with a `Drop` impl, which no copy the derivative makes may duplicate.
    pub(super) dropped: HashSet<&'f str>,
    /// The `@no_grad` functions, which a call runs as written, and the `@checkpoint` ones,
    /// whose body the reverse pass runs again.
    pub(super) marks: &'f Marks,
    /// What `of` was built from, so a second derivative can add the generated functions.
    pub(super) items: &'f [HirItem],
    /// The callee derivatives the tapes asked for, generated once each.
    pub(super) calls: RefCell<Calls>,
}

impl<'f> Functions<'f> {
    pub(super) fn of(items: &'f [HirItem], marks: &'f Marks, calls: Calls) -> Self {
        let mut functions = Functions {
            named: HashMap::new(),
            closures: HashMap::new(),
            methods: HashMap::new(),
            structs: HashMap::new(),
            enums: HashMap::new(),
            dropped: HashSet::new(),
            marks,
            items,
            calls: RefCell::new(calls),
        };
        for item in items {
            match item {
                HirItem::Function(function) => {
                    let _ = functions.named.insert(function.name.as_str(), function);
                }
                HirItem::Closure(closure) => {
                    let _ = functions.closures.insert(closure.name.as_str(), closure);
                }
                HirItem::Struct(declared) => {
                    let _ = functions.structs.insert(declared.name.as_str(), declared);
                }
                HirItem::Enum(declared) => {
                    let _ = functions.enums.insert(declared.name.as_str(), declared);
                }
                HirItem::Impl(block) => functions.add_impl(block),
                _ => {}
            }
        }
        functions
    }

    fn add_impl(&mut self, block: &'f HirImpl) {
        if block.trait_name.as_deref() == Some(DROP_TRAIT) {
            let _ = self.dropped.insert(block.type_name.as_str());
        }
        for method in &block.methods {
            let mut params = Vec::with_capacity(method.params.len() + 1);
            let receiver = match method.self_param {
                Some(HirSelfParam::Ref) => Some(reference(&block.self_type, false)),
                Some(HirSelfParam::RefMut) => Some(reference(&block.self_type, true)),
                Some(HirSelfParam::Owned) => Some(block.self_type.clone()),
                None => None,
            };
            if let Some(ty) = receiver {
                params.push(HirParam {
                    name: RECEIVER.to_string(),
                    ty,
                    span: method.span,
                });
            }
            params.extend(method.params.iter().cloned());
            let key = format!("{}{METHOD_SEPARATOR}{}", block.type_name, method.name);
            let _ = self.methods.insert(key, (params, method));
        }
    }

    /// Whether a value of `ty` owns something, so reading it out of a place moves it.
    fn owns(&self, ty: &HirType) -> bool {
        match ty {
            HirType::Struct(name) => {
                self.dropped.contains(name.as_str())
                    || self
                        .structs
                        .get(name.as_str())
                        .is_none_or(|declared| declared.fields.iter().any(|f| self.owns(&f.ty)))
            }
            HirType::Enum(name) => {
                self.dropped.contains(name.as_str())
                    || self.enums.get(name.as_str()).is_none_or(|declared| {
                        let mut fields = declared.variants.iter().flat_map(|v| &v.fields);
                        fields.any(|field| self.owns(&field.ty))
                    })
            }
            HirType::Tuple(elements) => elements.iter().any(|element| self.owns(element)),
            HirType::Array { element, .. } => self.owns(element),
            HirType::Newtype { inner, .. } => self.owns(inner),
            HirType::Reference { mutable, .. } => *mutable,
            _ => !is_scalar(ty),
        }
    }

    pub(super) fn function(&self, name: &str) -> Option<&'f HirFunction> {
        self.named.get(name).copied()
    }

    /// The function a capture-free closure only forwards its parameters to, as a function
    /// named as a value lowers (`apply(square, x)`), so every site passing it shares the
    /// function's own derivative instead of one per lifted closure.
    pub(super) fn forwarded(&self, name: &str) -> Option<String> {
        let closure = self.closures.get(name)?;
        let [HirStmt::Expr(body)] = closure.body.as_slice() else {
            return None;
        };
        let HirExprKind::Call { callee, args } = &body.kind else {
            return None;
        };
        let HirExprKind::Variable(target) = &callee.kind else {
            return None;
        };
        let forwards = closure.captures.is_empty()
            && args.len() == closure.params.len()
            && args.iter().zip(&closure.params).all(|(arg, param)| {
                arg.ty == param.ty
                    && matches!(&arg.kind, HirExprKind::Variable(read) if *read == param.name)
            });
        (forwards && self.function(target).is_some()).then(|| target.clone())
    }

    pub(super) fn callee(&'f self, name: &str) -> Option<Callee<'f>> {
        if let Some((key, (params, method))) = self.methods.get_key_value(name) {
            return Some(Callee {
                name: key,
                captures: &[],
                params,
                return_type: &method.return_type,
                body: &method.body,
            });
        }
        if let Some(function) = self.function(name) {
            return Some(Callee {
                name: &function.name,
                captures: &[],
                params: visible_params(function),
                return_type: &function.return_type,
                body: &function.body,
            });
        }
        let closure = self.closures.get(name)?;
        Some(Callee {
            name: &closure.name,
            captures: &closure.captures,
            params: &closure.params,
            return_type: &closure.return_type,
            body: &closure.body,
        })
    }
}

fn reference(ty: &HirType, mutable: bool) -> HirType {
    HirType::Reference {
        inner: Box::new(ty.clone()),
        mutable,
    }
}

/// `function`'s parameters a call writes: a `@track_caller` function's hidden location is
/// left out, so an inlined body's panics name the line they are written on.
pub(super) fn visible_params(function: &HirFunction) -> &[neuro_hir::HirParam] {
    match function.params.split_last() {
        Some((last, visible)) if last.name == neuro_hir::CALLER_LOCATION_PARAM => visible,
        _ => &function.params,
    }
}

/// What a call reads of a function or a closure: a closure's captures are parameters
/// bound where the closure was written rather than where it is called.
pub(super) struct Callee<'f> {
    pub(super) name: &'f str,
    pub(super) captures: &'f [HirCapture],
    pub(super) params: &'f [HirParam],
    pub(super) return_type: &'f HirType,
    pub(super) body: &'f [HirStmt],
}

/// Linearize `primal`'s body. `differentiated` names the parameters the derivative is
/// taken with respect to; they seed the activity set. A call to one of `functions` becomes
/// a call of the callee's own derivative. `bound` gives a function-typed parameter of `primal` the target a call site
/// passed it, and any other parameter it names the leaf it is read as; a function-typed
/// parameter it does not name has no known target, and a call through it is refused.
///
/// Each of `fields` is borrowed once, ahead of the body, and that borrow seeds the activity
/// set too: every read of the field, in a branch, a loop or an inlined callee, is that one
/// value, so all of their adjoints meet in it.
pub(super) fn linearize<'f>(
    primal: &'f HirFunction,
    differentiated: &[&str],
    functions: &'f Functions<'f>,
    bound: &HashMap<String, Leaf>,
    fields: &[WrtField],
    rerun: Rerun,
) -> Result<Tape, LoweringError> {
    // Every function-typed parameter is bound in `params`, so it takes precedence over a
    // top-level function of the same name, as it does in the primal.
    let mut params: HashMap<String, Leaf> = primal
        .params
        .iter()
        .filter(|param| matches!(param.ty, HirType::Function { .. }))
        .map(|param| {
            let leaf = bound
                .get(&param.name)
                .cloned()
                .unwrap_or_else(|| Leaf::Var {
                    name: param.name.clone(),
                    ty: param.ty.clone(),
                });
            (param.name.clone(), leaf)
        })
        .collect();
    params.extend(
        bound
            .iter()
            .map(|(name, leaf)| (name.clone(), leaf.clone())),
    );
    let mut linearizer = Linearizer {
        function: &primal.name,
        functions,
        inlining: vec![primal.name.as_str()],
        nodes: Vec::new(),
        aliases: HashMap::new(),
        params,
        scopes: Vec::new(),
        frames: Vec::new(),
        guards: Vec::new(),
        active: differentiated.iter().map(|name| name.to_string()).collect(),
        stacks: HashMap::new(),
        rerun,
        wrt: Vec::with_capacity(fields.len()),
        // A generated closure's parameters are tape names of the body it was written in,
        // so the entries here are numbered past them.
        next: primal
            .params
            .iter()
            .filter_map(|param| param.name.strip_prefix(ENTRY_PREFIX)?.parse::<usize>().ok())
            .map(|number| number + 1)
            .max()
            .unwrap_or(0),
    };
    // A borrowed number is read once, ahead of the body, and that value is what is
    // differentiated: a read through the borrow is otherwise a constant.
    let mut numbers = HashMap::new();
    for param in &primal.params {
        let HirType::Reference { inner, .. } = &param.ty else {
            continue;
        };
        if !differentiated.contains(&param.name.as_str()) || !is_scalar(inner) {
            continue;
        }
        let read = HirExprKind::Variable(param.name.clone());
        let kind = HirExprKind::Deref {
            operand: Box::new(HirExpr::new(read, param.ty.clone(), param.span)),
        };
        let value = HirExpr::new(kind, (**inner).clone(), param.span);
        let leaf = linearizer.push(inner, param.span, Op::Constant(value));
        if let Some(name) = leaf.var_name() {
            let _ = linearizer.active.insert(name.to_string());
            let _ = numbers.insert(param.name.clone(), name.to_string());
        }
        let _ = linearizer.params.insert(param.name.clone(), leaf);
    }
    for field in fields {
        let borrow = linearizer.borrow_of(field.place.clone());
        // Active by name only: the entry itself stays inactive, so the reverse sweep leaves
        // its adjoint in place for the bundle to take, as it does a parameter's.
        if let Some(name) = borrow.var_name() {
            let _ = linearizer.active.insert(name.to_string());
        }
        linearizer.wrt.push((field.path.clone(), borrow));
    }
    let mut loss = linearizer
        .body_value(&primal.body, true)?
        .ok_or_else(|| linearizer.malformed("the body has no final loss expression"))?;
    match rerun {
        Rerun::Nothing | Rerun::Inlined => {}
        Rerun::Loops => merge::checkpoint_loops(&mut linearizer.nodes),
        Rerun::Body => {
            let nodes = std::mem::take(&mut linearizer.nodes);
            [loss] = linearizer.checkpointed(nodes, [loss], primal.span)?;
        }
    }
    Ok(Tape {
        nodes: linearizer.nodes,
        active: linearizer.active,
        loss,
        fields: linearizer.wrt.into_iter().map(|(_, copy)| copy).collect(),
        numbers,
    })
}

/// The head of a `for` over a range, as `HirStmt::ForRange` carries it.
struct ForRange<'a> {
    label: Option<&'a str>,
    index: Option<&'a str>,
    iterator: &'a str,
    start: &'a HirExpr,
    end: &'a HirExpr,
    inclusive: bool,
    reversed: bool,
    step: Option<&'a HirExpr>,
}

/// The bindings one arm or loop body declares, so that leaving it can undo them.
#[derive(Default)]
struct Scope {
    declared: HashSet<String>,
    /// The value an outer binding had when a binding of this scope shadowed it.
    shadowed: HashMap<String, Leaf>,
}

/// A nested statement list, linearized: its tape, its value when it has one, and what
/// each binding visible outside it holds at its end.
struct Scoped {
    nodes: Vec<Node>,
    value: Option<Leaf>,
    exit: HashMap<String, Leaf>,
}

/// The body of an arm, as `fork` runs it.
type ArmBody<'a, 'f> =
    &'a mut dyn FnMut(&mut Linearizer<'f>) -> Result<Option<Leaf>, LoweringError>;

struct Linearizer<'f> {
    function: &'f str,
    functions: &'f Functions<'f>,
    /// The functions being inlined, outermost first. A call to one of them is recursion,
    /// which inlining cannot unfold.
    inlining: Vec<&'f str>,
    nodes: Vec<Node>,
    /// Each body binding, resolved to the leaf that holds its current value. A binding is
    /// never a tape entry of its own: `val y = x` is `x` under a second name.
    aliases: HashMap<String, Leaf>,
    /// The parameters of an inlined callee, bound to its arguments. Kept apart from
    /// `aliases` so that assigning to one is refused, as it is for the `@grad` function's
    /// own: through a `&mut` it would write the caller's value.
    params: HashMap<String, Leaf>,
    scopes: Vec<Scope>,
    /// The body and the loops being linearized, outermost first.
    frames: Vec<Frame>,
    /// The branches still open, outermost first.
    guards: Vec<Guard>,
    active: HashSet<String>,
    /// The stacks of the derivative being read, by the name of each on this tape.
    stacks: HashMap<String, stacks::Stack>,
    rerun: Rerun,
    /// The borrow each `wrt:` field path is read through.
    wrt: Vec<(FieldPath, Leaf)>,
    next: usize,
}

impl<'f> Linearizer<'f> {
    fn refuse(&self, construct: &str, span: Span) -> LoweringError {
        LoweringError::NotDifferentiable {
            function: self.function.to_string(),
            construct: construct.to_string(),
            span,
        }
    }

    fn malformed(&self, detail: &str) -> LoweringError {
        LoweringError::Malformed {
            detail: format!("`@grad` function '{}': {detail}", self.function),
        }
    }

    fn fresh(&mut self) -> String {
        let name = format!("{ENTRY_PREFIX}{}", self.next);
        self.next += 1;
        name
    }

    /// A name for a binding only the tape reads: an exit's flag, a counted loop's counter.
    /// A second derivative linearizes a body whose own bindings
    /// have [`Self::fresh`] names, so one of those could shadow it.
    fn hidden(&mut self) -> String {
        let name = format!("{HIDDEN_PREFIX}{}", self.next);
        self.next += 1;
        name
    }

    fn is_active(&self, leaf: &Leaf) -> bool {
        leaf.var_name()
            .is_some_and(|name| self.active.contains(name))
    }

    fn push(&mut self, ty: &HirType, span: Span, op: Op) -> Leaf {
        let active = (is_float_valued(ty) || matches!(op, Op::Call(_)))
            && match &op {
                Op::Binary { left, right, .. } => self.is_active(left) || self.is_active(right),
                Op::Unary { operand, .. } => self.is_active(operand),
                Op::Reduce { receiver, .. } => self.is_active(receiver),
                Op::Literal(elements) => elements.iter().any(|leaf| self.is_active(leaf)),
                Op::Read { object, .. } | Op::Slice { object, .. } => self.is_active(object),
                Op::Write { object, value, .. } => self.is_active(object) || self.is_active(value),
                Op::ShapeCast { receiver, .. } => self.is_active(receiver),
                Op::Convert(operand) | Op::Math { operand, .. } => self.is_active(operand),
                Op::Einsum { operands, .. } => operands.iter().any(|leaf| self.is_active(leaf)),
                Op::Call(call) => !call.active.is_empty(),
                Op::Part { of, .. } => self.is_active(of),
                Op::Traverse(traversal) => !traversal.active.is_empty(),
                Op::Constant(_) => false,
            };
        let name = self.fresh();
        if active {
            let _ = self.active.insert(name.clone());
        }
        self.nodes.push(Node::Entry(Entry {
            name: name.clone(),
            ty: ty.clone(),
            op,
            span,
            active,
        }));
        Leaf::Var {
            name,
            ty: ty.clone(),
        }
    }

    /// Refuse an operator on two tensors one of which has a run-time extent, when either has
    /// an adjoint: how far an operand was stretched is known only at run time.
    fn known_extents(&self, operands: [&Leaf; 2], span: Span) -> Result<(), LoweringError> {
        let tensor = |leaf: &Leaf| matches!(leaf.value_ty(), HirType::Tensor { .. });
        let known = |leaf: &Leaf| tensor_parts(leaf.ty()).is_some();
        let active = operands.iter().any(|leaf| self.is_active(leaf));
        if active && operands.iter().all(|l| tensor(l)) && !operands.iter().all(|l| known(l)) {
            return Err(self.refuse(
                "an operator joining two shapes, one of them known only at run time",
                span,
            ));
        }
        Ok(())
    }

    /// The position a scalar tensor index names.
    fn spot(&mut self, axes: &[HirTensorAxis]) -> Result<Spot, LoweringError> {
        if let [HirTensorAxis::Flat(at)] = axes {
            return Ok(Spot::Flat(self.leaf(at)?));
        }
        let mut positions = Vec::with_capacity(axes.len());
        for axis in axes {
            let HirTensorAxis::Position(position) = axis else {
                return Err(self.malformed("an element read with a range axis"));
            };
            positions.push(self.leaf(position)?);
        }
        Ok(Spot::Axes(positions))
    }

    /// Bind a declared name, remembering what it shadows so the enclosing scope gets the
    /// outer binding back.
    fn declare(&mut self, name: &str, leaf: Leaf) {
        if let Some(scope) = self.scopes.last_mut()
            && scope.declared.insert(name.to_string())
            && let Some(outer) = self.aliases.get(name)
        {
            let _ = scope.shadowed.insert(name.to_string(), outer.clone());
        }
        let _ = self.aliases.insert(name.to_string(), leaf);
    }

    /// A new slot of type `ty` holding one of `values`, active when any of them is. A slot
    /// owns its tensor, so one standing for a borrow (a copied parameter or field, which the
    /// tape reads in place) holds a copy of what the borrow names.
    fn slot(&mut self, ty: &HirType, values: &[&Leaf], span: Span) -> Result<Slot, LoweringError> {
        // A function value leaving a branch or a loop is one whose target the path decides.
        if matches!(ty, HirType::Function { .. }) {
            return Err(self.refuse(RUN_TIME_TARGET, span));
        }
        let ty = ty.referent();
        if !is_slot_type(ty) {
            return Err(self.refuse(
                "a value of this type carried out of a branch or a loop",
                span,
            ));
        }
        let name = self.fresh();
        let active = is_float_valued(ty) && values.iter().any(|value| self.is_active(value));
        if active {
            let _ = self.active.insert(name.clone());
        }
        Ok(Slot {
            name,
            ty: ty.clone(),
            active,
        })
    }

    /// Run `body` as a nested statement list starting from the bindings `before`.
    fn scoped(
        &mut self,
        before: &HashMap<String, Leaf>,
        body: ArmBody<'_, 'f>,
    ) -> Result<Scoped, LoweringError> {
        self.aliases = before.clone();
        let outer = std::mem::take(&mut self.nodes);
        self.scopes.push(Scope::default());
        let open = self.guards.len();
        let value = body(self).and_then(|value| self.close_guards(open, value));
        let mut scope = self.scopes.pop().unwrap_or_default();
        let nodes = std::mem::replace(&mut self.nodes, outer);
        let value = value?;
        let mut exit = std::mem::take(&mut self.aliases);
        for name in scope.declared {
            match scope.shadowed.remove(&name) {
                Some(outer) => {
                    let _ = exit.insert(name, outer);
                }
                None => {
                    let _ = exit.remove(&name);
                }
            }
        }
        Ok(Scoped { nodes, value, exit })
    }

    /// What a function body returns, `None` for one that is not `valued`. Its returns are
    /// exits of the frame it opens, and its last expression is one more return.
    fn body_value(
        &mut self,
        stmts: &[HirStmt],
        valued: bool,
    ) -> Result<Option<Leaf>, LoweringError> {
        let (skip, result) = (self.hidden(), self.hidden());
        let span = Span::new(0, 0);
        let _ = self.aliases.insert(skip.clone(), bool_leaf(false, span));
        let _ = self.aliases.insert(result.clone(), Leaf::Unset);
        let frame = Frame {
            kind: FrameKind::Body,
            skip: skip.clone(),
            value: result.clone(),
        };
        let outer = std::mem::replace(&mut self.frames, vec![frame]);
        let before = self.aliases.clone();
        let body = self.scoped(&before, &mut |this: &mut Self| {
            let value = this.arm(stmts, valued)?;
            if let (Some(value), false) = (value, this.exited()) {
                let _ = this.aliases.insert(result.clone(), value);
            }
            Ok(None)
        })?;
        self.frames = outer;
        self.nodes.extend(body.nodes);
        self.aliases = body.exit;
        let _ = self.aliases.remove(&skip);
        let value = self.aliases.remove(&result);
        Ok(value.filter(|value| *value != Leaf::Unset))
    }

    fn block(&mut self, stmts: &[HirStmt]) -> Result<(), LoweringError> {
        for stmt in stmts {
            // Nothing after an exit every path takes can run.
            if self.exited() {
                break;
            }
            self.stmt(stmt)?;
        }
        Ok(())
    }

    /// The statements of an arm; when it is `valued`, its trailing expression is its value,
    /// and an arm that leaves instead has [`Leaf::Unset`].
    fn arm(&mut self, stmts: &[HirStmt], valued: bool) -> Result<Option<Leaf>, LoweringError> {
        if !valued {
            self.block(stmts)?;
            return Ok(None);
        }
        let Some((last, leading)) = stmts.split_last() else {
            return Err(self.malformed("an arm that should have a value is empty"));
        };
        self.block(leading)?;
        if !self.exited() {
            match last {
                HirStmt::Expr(value) if value.ty != HirType::Void => {
                    return self.leaf(value).map(Some);
                }
                _ => self.stmt(last)?,
            }
        }
        if self.exited() {
            return Ok(Some(Leaf::Unset));
        }
        Err(self.malformed("an arm that should have a value has none"))
    }

    fn leaf(&mut self, expr: &HirExpr) -> Result<Leaf, LoweringError> {
        // A tape value is never written after it is made (mutation is versioning), so a
        // copy of one is the value itself. Through a field, the copy is the field's.
        if let Some(receiver) = cloned_tensor(expr) {
            return self.leaf(receiver);
        }
        match &expr.kind {
            HirExprKind::Literal(_)
                if is_scalar(&expr.ty) || *expr.ty.referent() == HirType::String =>
            {
                Ok(Leaf::Const(expr.clone()))
            }
            HirExprKind::Variable(name) => {
                if let Some(leaf) = self.aliases.get(name).or_else(|| self.params.get(name)) {
                    return Ok(leaf.clone());
                }
                if matches!(expr.ty, HirType::Function { .. })
                    && self.functions.callee(name).is_some()
                {
                    return Ok(Leaf::Function {
                        target: name.clone(),
                        captures: Vec::new(),
                        ty: expr.ty.clone(),
                    });
                }
                Ok(Leaf::Var {
                    name: name.clone(),
                    ty: expr.ty.clone(),
                })
            }
            HirExprKind::Closure { name, captures } => {
                if let Some(target) = self.functions.forwarded(name) {
                    return Ok(Leaf::Function {
                        target,
                        captures: Vec::new(),
                        ty: expr.ty.clone(),
                    });
                }
                let mut bound = Vec::with_capacity(captures.len());
                for capture in captures {
                    // A borrowed capture's type is the closure's reference to the binding;
                    // the binding itself holds the value.
                    let ty = match capture.borrowed {
                        true => capture.ty.referent().clone(),
                        false => capture.ty.clone(),
                    };
                    let read = HirExprKind::Variable(capture.name.clone());
                    let read = HirExpr::new(read, ty, expr.span);
                    bound.push((capture.name.clone(), self.leaf(&read)?));
                }
                Ok(Leaf::Function {
                    target: name.clone(),
                    captures: bound,
                    ty: expr.ty.clone(),
                })
            }
            // `x |> |v| ...` desugars to a block binding the closure and calling it.
            HirExprKind::Block { stmts } => {
                let value = self.block_value(stmts, true)?;
                value.ok_or_else(|| self.malformed("a block value has no tail"))
            }
            HirExprKind::TensorApply {
                kind,
                receiver,
                operand,
                callee,
            } => self.traverse(*kind, receiver, operand.as_deref(), callee, expr),
            // Reading through `&x` reads `x`, a borrowed temporary's tape value included; the
            // replay borrows every tensor operand anyway. A field is a borrow of its own, and
            // a struct a value the body never writes.
            HirExprKind::Reference {
                operand,
                mutable: false,
            } => self.leaf(operand),
            // A sequence borrowed as a slice is read where it lives, like the borrow of one.
            HirExprKind::SliceCoerce { value } => self.leaf(value),
            HirExprKind::StructLiteral { fields, base, .. } => {
                let mut parts = Vec::with_capacity(fields.len());
                for field in fields {
                    parts.push((field.name.clone(), self.leaf(&field.value)?));
                }
                if let Some(base) = base {
                    let base = self.leaf(base)?;
                    let Leaf::Built { parts: rest, .. } = self.expand(&base, expr.span)? else {
                        return Err(self.malformed("a struct update from no struct"));
                    };
                    let rest = rest
                        .into_iter()
                        .filter(|(name, _)| !fields.iter().any(|field| field.name == *name));
                    parts.extend(rest);
                }
                Ok(Leaf::Built {
                    parts,
                    ty: expr.ty.clone(),
                })
            }
            HirExprKind::TupleLiteral { elements } | HirExprKind::ArrayLiteral { elements } => {
                let mut parts = Vec::with_capacity(elements.len());
                for (index, element) in elements.iter().enumerate() {
                    parts.push((index.to_string(), self.leaf(element)?));
                }
                Ok(Leaf::Built {
                    parts,
                    ty: expr.ty.clone(),
                })
            }
            HirExprKind::EnumConstruct { tag, payload, .. } => {
                let held = integer_leaf((*tag).into(), &HirType::U32, expr.span);
                let mut parts = vec![(TAG_PART.to_string(), held)];
                for (slot, value) in payload.iter().enumerate() {
                    parts.push((payload_part(*tag, slot), self.leaf(value)?));
                }
                Ok(Leaf::Built {
                    parts,
                    ty: expr.ty.clone(),
                })
            }
            // Reading through a borrow reads what it stands for: a binding of the body is its
            // own value, and a borrowed number of the caller's is copied.
            HirExprKind::Deref { operand } => {
                let leaf = self.leaf(operand)?;
                Ok(self.scalar_of(leaf, expr.span))
            }
            HirExprKind::FieldAccess { object, field } => {
                let object = self.leaf(object)?;
                self.project(&object, Step::Field(field), &expr.ty, expr.span)
            }
            HirExprKind::TupleIndex { object, index } => {
                let object = self.leaf(object)?;
                self.project(&object, Step::Tuple(*index), &expr.ty, expr.span)
            }
            HirExprKind::NewtypeAccess { object } => {
                let object = self.leaf(object)?;
                self.project(&object, Step::Newtype, &expr.ty, expr.span)
            }
            HirExprKind::Index { object, index } => {
                let object = self.leaf(object)?;
                let sequence = match object.value_ty() {
                    HirType::Array { .. } | HirType::Slice(_) => true,
                    HirType::Collection { kind, .. } => *kind == HirCollectionKind::Vec,
                    _ => false,
                };
                if !sequence {
                    return Err(self.refuse(describe_expr(expr), expr.span));
                }
                let index = self.leaf(index)?;
                self.project(&object, Step::Element(&index), &expr.ty, expr.span)
            }
            HirExprKind::Match { scrutinee, arms } => {
                let value = self.match_value(scrutinee, arms, true, expr.span)?;
                value.ok_or_else(|| self.malformed("a `match` expression has no value"))
            }
            HirExprKind::Loop { label, body } => self.loop_value(label.as_deref(), body, expr.span),
            HirExprKind::Binary {
                op: op @ (BinaryOp::And | BinaryOp::Or),
                left,
                right,
            } => self.short_circuit(*op, left, right, expr),
            HirExprKind::Binary { op, left, right }
                if (is_arithmetic(*op) && is_float_valued(&expr.ty))
                    || (is_scalar(&expr.ty) && is_compared(&left.ty) && is_compared(&right.ty)) =>
            {
                let left = self.leaf(left)?;
                let right = self.leaf(right)?;
                self.known_extents([&left, &right], expr.span)?;
                let op = Op::Binary {
                    op: *op,
                    left,
                    right,
                };
                Ok(self.push(&expr.ty, expr.span, op))
            }
            HirExprKind::Unary { op, operand }
                if (*op == UnaryOp::Negate && is_float_valued(&expr.ty)) || is_scalar(&expr.ty) =>
            {
                let operand = self.leaf(operand)?;
                if let (UnaryOp::Not, Some(known)) = (op, known_bool(&operand)) {
                    return Ok(bool_leaf(!known, expr.span));
                }
                let op = Op::Unary { op: *op, operand };
                Ok(self.push(&expr.ty, expr.span, op))
            }
            HirExprKind::If {
                condition,
                then_block,
                else_if_blocks,
                else_block,
            } => {
                let value = self.if_chain(
                    condition,
                    then_block,
                    else_if_blocks,
                    else_block.as_deref(),
                    true,
                    expr.span,
                )?;
                value.ok_or_else(|| self.malformed("an `if` expression has no value"))
            }
            HirExprKind::TensorReduce {
                receiver,
                op: op @ (HirReduceOp::Sum | HirReduceOp::Mean),
                axis,
            } if is_float_valued(&expr.ty) => {
                let receiver = self.leaf(receiver)?;
                if axis.is_some()
                    && self.is_active(&receiver)
                    && tensor_parts(receiver.ty()).is_none()
                {
                    return Err(self.refuse(
                        "a reduction along an axis of a tensor of dynamic shape",
                        expr.span,
                    ));
                }
                let op = Op::Reduce {
                    receiver,
                    op: *op,
                    axis: *axis,
                };
                Ok(self.push(&expr.ty, expr.span, op))
            }
            HirExprKind::TensorLiteral { elements } => {
                let elements = elements
                    .iter()
                    .map(|element| self.leaf(element))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(self.push(&expr.ty, expr.span, Op::Literal(elements)))
            }
            // A constructor whose dynamic axes read run-time values is not a constant: its
            // replay would read locals the derivative does not have. The extents of a tensor
            // are, being a tape value's.
            HirExprKind::TensorFill { value, dims }
                if matches!(value.kind, HirExprKind::Literal(_))
                    && dims
                        .iter()
                        .all(|dim| matches!(dim.kind, HirExprKind::TensorExtent { .. })) =>
            {
                let mut read = Vec::with_capacity(dims.len());
                for dim in dims {
                    let dim = self.leaf(dim)?;
                    read.push(emit::operand(&dim, expr.span));
                }
                let kind = HirExprKind::TensorFill {
                    value: value.clone(),
                    dims: read,
                };
                let filled = HirExpr::new(kind, expr.ty.clone(), expr.span);
                Ok(self.push(&expr.ty, expr.span, Op::Constant(filled)))
            }
            HirExprKind::TensorExtent { tensor, axis } => {
                let tensor = self.leaf(tensor)?;
                let extent = emit::extent(&tensor, *axis, expr.span);
                Ok(self.push(&expr.ty, expr.span, Op::Constant(extent)))
            }
            HirExprKind::TensorSquare { dims, .. } if dims.is_empty() => {
                Ok(self.push(&expr.ty, expr.span, Op::Constant(expr.clone())))
            }
            HirExprKind::TensorIndex { object, axes } if is_scalar(&expr.ty) => {
                let at = self.spot(axes)?;
                let object = self.leaf(object)?;
                let op = Op::Read { object, at };
                Ok(self.push(&expr.ty, expr.span, op))
            }
            HirExprKind::TensorIndex { object, axes }
                if tensor_parts(&expr.ty).is_some() && tensor_parts(&object.ty).is_some() =>
            {
                let sources = slice_sources(&object.ty, axes);
                let object = self.leaf(object)?;
                let mut read = Vec::with_capacity(axes.len());
                for axis in axes {
                    read.push(match axis {
                        HirTensorAxis::Position(position) => {
                            let position = self.leaf(position)?;
                            HirTensorAxis::Position(emit::operand(&position, expr.span))
                        }
                        other => other.clone(),
                    });
                }
                let op = Op::Slice {
                    object,
                    axes: read,
                    sources,
                };
                Ok(self.push(&expr.ty, expr.span, op))
            }
            HirExprKind::TensorShapeCast {
                receiver,
                permutation,
                ..
            } if is_float_valued(&expr.ty)
                && tensor_parts(&expr.ty).is_some()
                && tensor_parts(&receiver.ty).is_some() =>
            {
                let receiver = self.leaf(receiver)?;
                let op = Op::ShapeCast {
                    receiver,
                    permutation: permutation.clone(),
                };
                Ok(self.push(&expr.ty, expr.span, op))
            }
            HirExprKind::Cast { value }
                if is_numeric(&expr.ty)
                    && (is_numeric(&value.ty)
                        || matches!(value.ty, HirType::Bool | HirType::Char)) =>
            {
                let operand = self.leaf(value)?;
                Ok(self.push(&expr.ty, expr.span, Op::Convert(operand)))
            }
            HirExprKind::Math { op, operand, args } if is_float_valued(&expr.ty) => {
                let operand = self.leaf(operand)?;
                let args = args
                    .iter()
                    .map(|arg| self.leaf(arg))
                    .collect::<Result<_, _>>()?;
                let op = Op::Math {
                    op: *op,
                    operand,
                    args,
                };
                Ok(self.push(&expr.ty, expr.span, op))
            }
            HirExprKind::TensorEinsum {
                operands,
                inputs,
                output,
                extents,
            } if is_float_valued(&expr.ty) => {
                // The adjoint of an operand walked along its diagonal would have to be
                // written back along that diagonal, which no contraction can express.
                if inputs.iter().any(|letters| repeats(letters)) {
                    return Err(self.refuse("an `einsum` operand that repeats a letter", expr.span));
                }
                let Some(extents) = extents.iter().copied().collect::<Option<Vec<usize>>>() else {
                    return Err(self.refuse("an `einsum` over a dynamic extent", expr.span));
                };
                let mut leaves = Vec::with_capacity(operands.len());
                for operand in operands {
                    leaves.push(self.leaf(operand)?);
                }
                let op = Op::Einsum {
                    operands: leaves,
                    inputs: inputs.clone(),
                    output: output.clone(),
                    extents,
                };
                Ok(self.push(&expr.ty, expr.span, op))
            }
            // The value is the receiver's, but the entry is a constant, so no adjoint reaches
            // the receiver through it. The replay detaches a copy: the reverse pass reads the
            // receiver again, and a second pass over this derivative must meet the fence too.
            HirExprKind::TensorDetach { receiver } => {
                let receiver = self.leaf(receiver)?;
                let copy = clone_call(emit::operand_owned(&receiver, expr.span), &expr.ty);
                let kind = HirExprKind::TensorDetach {
                    receiver: Box::new(copy),
                };
                let detached = HirExpr::new(kind, expr.ty.clone(), expr.span);
                Ok(self.push(&expr.ty, expr.span, Op::Constant(detached)))
            }
            HirExprKind::Call { callee, args } => match self.stack_step(callee, args, expr.span)? {
                Some(value) => Ok(value),
                None => self.call(callee, args, expr),
            },
            _ => Err(self.refuse(describe_expr(expr), expr.span)),
        }
    }
}

/// Whether an operator that gives a number or a `bool` may take an operand of `ty`.
fn is_compared(ty: &HirType) -> bool {
    is_scalar(ty) || *ty.referent() == HirType::String
}

/// Where the first active slice at a position known only at run time is in `nodes`. Its
/// adjoint is a loop of element stores into a zero tensor, which no second derivative reads
/// back.
pub(super) fn run_time_read(nodes: &[Node]) -> Option<Span> {
    nodes.iter().find_map(|node| match node {
        Node::Entry(Entry {
            op: Op::Slice { sources: None, .. },
            active: true,
            span,
            ..
        }) => Some(*span),
        Node::Entry(_) => None,
        Node::Branch(branch) => branch.arms.iter().find_map(|arm| run_time_read(&arm.nodes)),
        Node::Loop(looped) => {
            run_time_read(&looped.condition).or_else(|| run_time_read(&looped.body))
        }
        Node::Push { .. } | Node::Pop { .. } => None,
    })
}

/// The row-major offset an element read names, when every position is a literal inside
/// its extent. `None` for a read placed only at run time.
pub(super) fn literal_offset(object_ty: &HirType, at: &Spot) -> Option<usize> {
    let Spot::Axes(positions) = at else {
        return None;
    };
    let (_, extents) = tensor_parts(object_ty)?;
    if extents.len() != positions.len() {
        return None;
    }
    let mut flat = 0usize;
    for (position, extent) in positions.iter().zip(&extents) {
        let index = literal_index(position)?.filter(|index| index < extent)?;
        flat = flat * extent + index;
    }
    Some(flat)
}
