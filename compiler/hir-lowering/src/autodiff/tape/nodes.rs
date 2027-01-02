//! What a tape is made of: entries whose operands are leaves, and the branches and loops
//! holding tapes of their own.

use ast_types::{BinaryOp, UnaryOp};
use neuro_hir::{
    HirCapture, HirExpr, HirExprKind, HirMathOp, HirReduceOp, HirTensorApply, HirTensorAxis,
    HirType,
};
use shared_types::Span;

use crate::autodiff::callee::Signature;
use crate::autodiff::emit;
use crate::autodiff::regions::Region;

use super::positions::is_float_valued;

/// A tape operand.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::autodiff) enum Leaf {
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
    pub(in crate::autodiff) fn ty(&self) -> &HirType {
        match self {
            Leaf::Var { ty, .. } | Leaf::Function { ty, .. } | Leaf::Built { ty, .. } => ty,
            Leaf::Unset => &HirType::Void,
            Leaf::Const(expr) => &expr.ty,
        }
    }

    /// The type of the value itself, looking through a borrowed parameter.
    pub(in crate::autodiff) fn value_ty(&self) -> &HirType {
        self.ty().referent()
    }

    pub(in crate::autodiff) fn var_name(&self) -> Option<&str> {
        match self {
            Leaf::Var { name, .. } => Some(name),
            Leaf::Const(_) | Leaf::Function { .. } | Leaf::Built { .. } | Leaf::Unset => None,
        }
    }
}

/// Where an element of a tensor is, or a larger part of it.
#[derive(Debug, Clone)]
pub(in crate::autodiff) enum Spot {
    /// A position per axis, each of which may be known only at run time.
    Axes(Vec<Leaf>),
    /// The row-major offset in the whole tensor, in range by construction.
    Flat(Leaf),
    /// More than one element.
    Region(Box<Region>),
}

impl Spot {
    /// The index a read or a write of the element is written with. A region has none.
    pub(in crate::autodiff) fn axes(&self, span: Span) -> Vec<HirTensorAxis> {
        match self {
            Spot::Axes(positions) => positions
                .iter()
                .map(|leaf| HirTensorAxis::Position(emit::operand(leaf, span)))
                .collect(),
            Spot::Flat(at) => vec![HirTensorAxis::Flat(emit::operand(at, span))],
            Spot::Region(_) => Vec::new(),
        }
    }
}

/// The one operation a tape entry performs.
#[derive(Debug, Clone)]
pub(in crate::autodiff) enum Op {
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
    /// `object` with `value` stored at `at`, or added to the element there. One that
    /// `replaces` is a store the body wrote, and starts from a copy of `object`, which a last
    /// use turns into a move. Any other is of a loop over every element, into a tensor nothing
    /// reads until the loop is done, so the replay moves `object` and writes its buffer in
    /// place; it stores into an element still holding the zero the tensor was filled with.
    Write {
        object: Leaf,
        at: Spot,
        value: Box<Leaf>,
        add: bool,
        replaces: bool,
    },
    /// Elements picked out of `object`: a slice, a gather, an extreme, a sort. `value` reads
    /// them, and `at` is where they were.
    Taken {
        value: Box<HirExpr>,
        object: Leaf,
        at: Spot,
    },
    /// `mask.select(on_true, on_false)`, the mask read but never differentiated.
    Select {
        mask: Box<Leaf>,
        on_true: Leaf,
        on_false: Leaf,
    },
    /// `Tensor::concat` or `Tensor::stack`, as the HIR node has them.
    Join {
        parts: Vec<Leaf>,
        axis: usize,
        new_axis: bool,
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
pub(in crate::autodiff) struct ChainedCall {
    pub(in crate::autodiff) signature: Signature,
    pub(in crate::autodiff) inputs: Vec<Leaf>,
    pub(in crate::autodiff) active: Vec<usize>,
}

/// A `.map(f)` or `.zip(other, f)` as one traversal calling `forward`, a closure over the
/// callee's generated forward function. The reverse pass calls the callee's joint function
/// once per element, for the inputs at `active`: the element of the receiver, that of `other`,
/// then `captures`, whose adjoints sum over every element.
#[derive(Debug, Clone)]
pub(in crate::autodiff) struct Traversal {
    pub(in crate::autodiff) kind: HirTensorApply,
    pub(in crate::autodiff) receiver: Leaf,
    pub(in crate::autodiff) other: Option<Leaf>,
    pub(in crate::autodiff) forward: Lambda,
    pub(in crate::autodiff) signature: Signature,
    pub(in crate::autodiff) captures: Vec<Leaf>,
    pub(in crate::autodiff) active: Vec<usize>,
}

/// A closure the derivative generated: the lifted item's name, the tape values it captures,
/// and the types of its parameters and result.
#[derive(Debug, Clone)]
pub(in crate::autodiff) struct Lambda {
    pub(in crate::autodiff) name: String,
    pub(in crate::autodiff) captures: Vec<HirCapture>,
    pub(in crate::autodiff) params: Vec<HirType>,
    pub(in crate::autodiff) ret: HirType,
}

impl Lambda {
    /// The closure value, as a traversal's function argument.
    pub(in crate::autodiff) fn value(&self, span: Span) -> HirExpr {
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
pub(in crate::autodiff) struct Entry {
    pub(in crate::autodiff) name: String,
    pub(in crate::autodiff) ty: HirType,
    pub(in crate::autodiff) op: Op,
    pub(in crate::autodiff) span: Span,
    /// Whether the value depends on a differentiated parameter, and so has an adjoint.
    pub(in crate::autodiff) active: bool,
}

/// A value a branch or a loop leaves behind: the value of an `if` expression, or a
/// binding an arm or the loop body reassigns. It lives in a mutable binding of its own,
/// declared before the construct, because its value is decided inside it.
#[derive(Debug, Clone)]
pub(in crate::autodiff) struct Slot {
    pub(in crate::autodiff) name: String,
    pub(in crate::autodiff) ty: HirType,
    pub(in crate::autodiff) active: bool,
}

impl Slot {
    pub(super) fn is_float(&self) -> bool {
        is_float_valued(&self.ty)
    }
}

/// One arm of a [`Branch`]: its tape, and the value it gives each of the branch's merges.
#[derive(Debug)]
pub(in crate::autodiff) struct Arm {
    pub(in crate::autodiff) nodes: Vec<Node>,
    pub(in crate::autodiff) outs: Vec<Leaf>,
}

/// An `if`. An `else if` chain is an `else` arm holding the next branch, and a missing
/// `else` is an empty arm.
#[derive(Debug)]
pub(in crate::autodiff) struct Branch {
    pub(in crate::autodiff) condition: Leaf,
    pub(in crate::autodiff) merges: Vec<Slot>,
    pub(in crate::autodiff) arms: [Arm; 2],
    /// Names what the arm taken keeps for the reverse pass.
    pub(in crate::autodiff) record: String,
    /// Whether this is code of a `@checkpoint` function, always the first arm, whose reverse
    /// pass runs it again instead of reading what it kept.
    pub(in crate::autodiff) checkpoint: bool,
    pub(in crate::autodiff) span: Span,
}

/// A binding a loop body reassigns: its slot, and the value it held before the loop.
#[derive(Debug)]
pub(in crate::autodiff) struct Carried {
    pub(in crate::autodiff) slot: Slot,
    pub(in crate::autodiff) entry: Leaf,
}

/// A `while`. The body reads each carried value through its slot and leaves the next
/// iteration's value in `outs`; `count` names the iteration counter the forward pass
/// keeps, which is how the reverse pass knows how many iterations to undo.
#[derive(Debug)]
pub(in crate::autodiff) struct Loop {
    pub(in crate::autodiff) carried: Vec<Carried>,
    pub(in crate::autodiff) condition: Vec<Node>,
    pub(in crate::autodiff) test: Leaf,
    pub(in crate::autodiff) body: Vec<Node>,
    pub(in crate::autodiff) outs: Vec<Leaf>,
    pub(in crate::autodiff) count: String,
    /// Names the stack each iteration pushes what it keeps onto.
    pub(in crate::autodiff) record: String,
    pub(in crate::autodiff) span: Span,
}

#[derive(Debug)]
pub(in crate::autodiff) enum Node {
    Entry(Entry),
    Branch(Branch),
    Loop(Loop),
}
