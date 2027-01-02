//! HIR builders for the derivative function's body.
//!
//! Every builder binds its result to a fresh `val` and hands back a [`Leaf`] naming it,
//! so no emitted expression nests another. That keeps ownership trivial for the backend:
//! each temporary is a binding it drops at the function's exit, and every tensor operand
//! is read through a borrow and never consumed. The one exception is [`Emitter::reshape`],
//! whose HIR node consumes its receiver by definition.

mod operations;

use ast_types::BinaryOp;
use neuro_hir::{
    AxisNames, HirExpr, HirExprKind, HirFieldInit, HirPlace, HirStmt, HirTensorApply, HirType,
    static_shape,
};
use shared_types::{Literal, Span};

use super::callee;
use super::regions::{Part, Region, Regions};
use super::sweep::{Kept, Sweep};
use super::tape::{CLONE_METHOD, Lambda, Leaf, Slot, Spot};
use crate::{LoweringError, is_full_float, is_integer};

/// The prefix of a reverse-pass temporary, distinct from the tape's own entries.
pub(super) const TEMP_PREFIX: &str = "__ad_t";

/// The prefix of a temporary of a function given tangents, whose body already has those of the
/// function it was made from.
const TANGENT_TEMP_PREFIX: &str = "__ad_u";

/// The steps of a generated stack. The second is the backend's own: it tests nothing.
pub(super) const STACK_PUSH: &str = "push";
pub(super) const STACK_TAKE: &str = "__take_last";

/// The operand expression that reads `leaf` without consuming it: an owned tensor binding
/// is borrowed, a borrowed parameter and a scalar are read as they are.
pub(super) fn operand(leaf: &Leaf, span: Span) -> HirExpr {
    match leaf {
        Leaf::Const(expr) => expr.clone(),
        Leaf::Built { .. } => built(leaf, span),
        // No rule reads a function value (a call through one names its target, and a slot
        // refuses one), so this only keeps the match total. It names the target.
        Leaf::Function { target, ty, .. } => {
            HirExpr::new(HirExprKind::Variable(target.clone()), ty.clone(), span)
        }
        Leaf::Unset => never(span),
        Leaf::Var { name, ty } => {
            let read = HirExpr::new(HirExprKind::Variable(name.clone()), ty.clone(), span);
            if !matches!(ty, HirType::Tensor { .. }) {
                return read;
            }
            HirExpr::new(
                HirExprKind::Reference {
                    operand: Box::new(read),
                    mutable: false,
                },
                HirType::Reference {
                    inner: Box::new(ty.clone()),
                    mutable: false,
                },
                span,
            )
        }
    }
}

/// The expression that MOVES `leaf` out of its binding, for the one place a value
/// changes owner: the returned bundle.
pub(super) fn operand_owned(leaf: &Leaf, span: Span) -> HirExpr {
    match leaf {
        Leaf::Const(expr) => expr.clone(),
        Leaf::Built { .. } => built(leaf, span),
        Leaf::Function { target, ty, .. } => {
            HirExpr::new(HirExprKind::Variable(target.clone()), ty.clone(), span)
        }
        Leaf::Unset => never(span),
        Leaf::Var { name, ty } => {
            HirExpr::new(HirExprKind::Variable(name.clone()), ty.clone(), span)
        }
    }
}

/// An expression no path evaluates, standing for a value no path set.
fn never(span: Span) -> HirExpr {
    let kind = HirExprKind::Block { stmts: Vec::new() };
    HirExpr::new(kind, HirType::Void, span)
}

/// An aggregate the body built, as a fresh literal: each tensor or string in it a copy of
/// its tape value, which the derivative reads again after the aggregate is gone, and each
/// other part read as it is.
fn built(leaf: &Leaf, span: Span) -> HirExpr {
    let Leaf::Built { parts, ty } = leaf else {
        return operand_owned(leaf, span);
    };
    let part = |leaf: &Leaf| match leaf {
        Leaf::Built { .. } => built(leaf, span),
        _ if matches!(leaf.ty(), HirType::Tensor { .. } | HirType::String)
            || matches!(leaf.value_ty(), HirType::Tensor { .. }) =>
        {
            cloned(leaf, span)
        }
        _ => operand_owned(leaf, span),
    };
    let values = || parts.iter().map(|(_, value)| part(value)).collect();
    let kind = match ty {
        HirType::Struct(name) => HirExprKind::StructLiteral {
            name: name.clone(),
            fields: parts
                .iter()
                .map(|(name, value)| HirFieldInit {
                    name: name.clone(),
                    value: Box::new(part(value)),
                    span,
                })
                .collect(),
            base: None,
        },
        HirType::Tuple(_) => HirExprKind::TupleLiteral { elements: values() },
        _ => HirExprKind::ArrayLiteral { elements: values() },
    };
    HirExpr::new(kind, ty.clone(), span)
}

/// `leaf.clone()`, a fresh owned copy of a tensor or a string.
fn cloned(leaf: &Leaf, span: Span) -> HirExpr {
    let read = operand_owned(leaf, span);
    let ty = leaf.value_ty().clone();
    // A string literal may be typed as a borrow, and what holds this copy owns it.
    if let HirExprKind::Literal(_) = read.kind {
        return HirExpr::new(read.kind, ty, span);
    }
    let method = HirExprKind::FieldAccess {
        object: Box::new(read),
        field: CLONE_METHOD.to_string(),
    };
    let call = HirExprKind::Call {
        callee: Box::new(HirExpr::new(method, ty.clone(), span)),
        args: Vec::new(),
    };
    HirExpr::new(call, ty, span)
}

/// `&leaf` of type `ty`, as a slice when that is what `ty` borrows.
pub(super) fn borrowed_as(leaf: &Leaf, ty: &HirType, span: Span) -> HirExpr {
    let kind = HirExprKind::Reference {
        operand: Box::new(operand_owned(leaf, span)),
        mutable: false,
    };
    if !matches!(ty.referent(), HirType::Slice(_)) {
        return HirExpr::new(kind, ty.clone(), span);
    }
    let whole = HirType::Reference {
        inner: Box::new(leaf.ty().clone()),
        mutable: false,
    };
    let kind = HirExprKind::SliceCoerce {
        value: Box::new(HirExpr::new(kind, whole, span)),
    };
    HirExpr::new(kind, ty.clone(), span)
}

/// The value at `place`, part of a generated stack, as one the reader may keep.
pub(super) fn copied_place(place: HirExpr) -> HirExpr {
    let span = place.span;
    copied(&Leaf::Const(place), span)
}

/// `leaf` as a value the reader may keep while `leaf` goes on being read.
pub(super) fn copied(leaf: &Leaf, span: Span) -> HirExpr {
    match leaf.value_ty() {
        HirType::Tensor { .. } | HirType::String => cloned(leaf, span),
        _ => operand_owned(leaf, span),
    }
}

/// The extent of axis `axis` of the tensor `leaf` holds.
pub(super) fn extent(leaf: &Leaf, axis: usize, span: Span) -> HirExpr {
    let known = match leaf.value_ty() {
        HirType::Tensor { shape, .. } => shape.get(axis).copied().flatten(),
        _ => None,
    };
    let kind = match known {
        Some(extent) => HirExprKind::Literal(Literal::Integer(extent as i128, None)),
        None => HirExprKind::TensorExtent {
            tensor: Box::new(operand(leaf, span)),
            axis,
        },
    };
    HirExpr::new(kind, HirType::U64, span)
}

/// How many elements the tensor `leaf` holds has.
pub(super) fn element_count(leaf: &Leaf, span: Span) -> HirExpr {
    let HirType::Tensor { shape, .. } = leaf.value_ty() else {
        return HirExpr::new(
            HirExprKind::Literal(Literal::Integer(1, None)),
            HirType::U64,
            span,
        );
    };
    let known: usize = shape.iter().flatten().product();
    let known = HirExprKind::Literal(Literal::Integer(known as i128, None));
    let mut count = HirExpr::new(known, HirType::U64, span);
    for (axis, _) in shape.iter().enumerate().filter(|(_, at)| at.is_none()) {
        let kind = HirExprKind::Binary {
            op: BinaryOp::Multiply,
            left: Box::new(count),
            right: Box::new(extent(leaf, axis, span)),
        };
        count = HirExpr::new(kind, HirType::U64, span);
    }
    count
}

/// A tensor of type `ty` with the constant `value` at every element, whose run-time extents
/// are those of `like`.
pub(super) fn filled(ty: &HirType, like: &Leaf, value: HirExpr, span: Span) -> HirExpr {
    let dims = match ty {
        HirType::Tensor { shape, .. } => (0..shape.len())
            .filter(|axis| shape[*axis].is_none())
            .map(|axis| extent(like, axis, span))
            .collect(),
        _ => Vec::new(),
    };
    let kind = HirExprKind::TensorFill {
        value: Box::new(value),
        dims,
    };
    HirExpr::new(kind, ty.clone(), span)
}

/// The zero of `leaf`'s type and extents: the adjoint of a value nothing reached.
pub(super) fn zero_like(leaf: &Leaf, span: Span) -> Result<HirExpr, LoweringError> {
    match leaf.value_ty() {
        ty @ HirType::Tensor { element, .. } => Ok(filled(ty, leaf, zero(element, span)?, span)),
        ty => zero(ty, span),
    }
}

/// The `&mut` a call is lent of the running sum `name`, a binding of type `ty`: a borrow the
/// function holds is passed on.
pub(super) fn lent(name: &str, ty: &HirType, span: Span) -> HirExpr {
    let read = HirExpr::new(HirExprKind::Variable(name.to_string()), ty.clone(), span);
    if let HirType::Reference { .. } = ty {
        return read;
    }
    let kind = HirExprKind::Reference {
        operand: Box::new(read),
        mutable: true,
    };
    let ty = HirType::Reference {
        inner: Box::new(ty.clone()),
        mutable: true,
    };
    HirExpr::new(kind, ty, span)
}

/// The element of `tensor` at `at`, as a place or a value is written.
fn element_place(tensor: HirExpr, at: &Spot, span: Span) -> (HirPlace, HirExpr) {
    let ty = element_type(&tensor.ty).clone();
    let axes = at.axes(span);
    let place = HirPlace::TensorIndex {
        object: Box::new(tensor.clone()),
        axes: axes.clone(),
        ty: ty.clone(),
    };
    let object = Box::new(tensor);
    (
        place,
        HirExpr::new(HirExprKind::TensorIndex { object, axes }, ty, span),
    )
}

/// The zero of `ty` a slot starts from. No path reads it, so a run-time extent is 0.
pub(super) fn zero(ty: &HirType, span: Span) -> Result<HirExpr, LoweringError> {
    let literal =
        |value: Literal, ty: &HirType| HirExpr::new(HirExprKind::Literal(value), ty.clone(), span);
    let value = match ty {
        HirType::Tensor { element, shape, .. } => {
            let none = HirExprKind::Literal(Literal::Integer(0, None));
            let none = HirExpr::new(none, HirType::U64, span);
            let kind = HirExprKind::TensorFill {
                value: Box::new(zero(element, span)?),
                dims: vec![none; shape.iter().filter(|extent| extent.is_none()).count()],
            };
            return Ok(HirExpr::new(kind, ty.clone(), span));
        }
        HirType::F16 | HirType::BF16 | HirType::F32 | HirType::F64 => Literal::Float(0.0, None),
        HirType::Bool => Literal::Boolean(false),
        HirType::Char => Literal::Char('\0'),
        HirType::String => Literal::String(String::new()),
        ty if is_integer(ty) => Literal::Integer(0, None),
        _ => return Err(malformed("a zero of a type no slot holds")),
    };
    Ok(literal(value, ty))
}

/// A call of the generated function `function` on `inputs`, each passed as
/// [`callee::pass`] passes it, and then the values `moved` into it.
pub(super) fn call(
    function: &str,
    inputs: &[Leaf],
    moved: Vec<HirExpr>,
    ty: &HirType,
    span: Span,
) -> HirExpr {
    let mut params: Vec<HirType> = inputs
        .iter()
        .map(|input| callee::passed_type(input).unwrap_or_else(|| input.ty().clone()))
        .collect();
    let mut args: Vec<HirExpr> = inputs
        .iter()
        .map(|input| callee::pass(input, span))
        .collect();
    params.extend(moved.iter().map(|value| value.ty.clone()));
    args.extend(moved);
    let callee = HirExpr::new(
        HirExprKind::Variable(function.to_string()),
        HirType::Function {
            params,
            ret: Box::new(ty.clone()),
        },
        span,
    );
    let kind = HirExprKind::Call {
        callee: Box::new(callee),
        args,
    };
    HirExpr::new(kind, ty.clone(), span)
}

/// `stack.method(args)`, a step of a generated stack.
fn stack_step(stack: &str, ty: &HirType, method: &str, args: Vec<HirExpr>, span: Span) -> HirExpr {
    let element = match ty {
        HirType::Collection { args, .. } => args.first().cloned().unwrap_or(HirType::Void),
        _ => HirType::Void,
    };
    let result = if args.is_empty() {
        element
    } else {
        HirType::Void
    };
    let object = HirExprKind::Variable(stack.to_string());
    let method = HirExprKind::FieldAccess {
        object: Box::new(HirExpr::new(object, ty.clone(), span)),
        field: method.to_string(),
    };
    let kind = HirExprKind::Call {
        callee: Box::new(HirExpr::new(method, result.clone(), span)),
        args,
    };
    HirExpr::new(kind, result, span)
}

/// `receiver.map(f)` or `receiver.zip(other, f)` of the generated closure `lambda`, every
/// tensor operand borrowed.
pub(super) fn traversal(
    kind: HirTensorApply,
    receiver: &Leaf,
    other: Option<&Leaf>,
    lambda: &Lambda,
    ty: &HirType,
    span: Span,
) -> HirExpr {
    let kind = HirExprKind::TensorApply {
        kind,
        receiver: Box::new(operand(receiver, span)),
        operand: other.map(|other| Box::new(operand(other, span))),
        callee: Box::new(lambda.value(span)),
    };
    HirExpr::new(kind, ty.clone(), span)
}

pub(super) fn tensor_type(element: &HirType, extents: &[usize]) -> HirType {
    HirType::Tensor {
        element: Box::new(element.clone()),
        shape: static_shape(extents),
        names: AxisNames::default(),
    }
}

/// A tensor type's element type and static extents.
pub(super) fn tensor_parts(ty: &HirType) -> Option<(&HirType, Vec<usize>)> {
    let HirType::Tensor { element, shape, .. } = ty.referent() else {
        return None;
    };
    let extents = shape.iter().copied().collect::<Option<Vec<_>>>()?;
    Some((element, extents))
}

/// The element type of a float value or of a float tensor.
pub(super) fn element_type(ty: &HirType) -> &HirType {
    match ty.referent() {
        HirType::Tensor { element, .. } => element,
        other => other,
    }
}

fn malformed(detail: &str) -> LoweringError {
    LoweringError::Malformed {
        detail: format!("derivative transform: {detail}"),
    }
}

/// The result type of an arithmetic operator the tape accepted, re-derived here because
/// the reverse pass builds operator applications the primal never wrote.
fn arithmetic_type(
    op: BinaryOp,
    left: &HirType,
    right: &HirType,
) -> Result<HirType, LoweringError> {
    let (l, r) = (tensor_parts(left), tensor_parts(right));
    match (l, r) {
        (Some((element, a)), Some((_, b))) if op == BinaryOp::MatMul => {
            let ([rows, _], [_, columns]) = (a.as_slice(), b.as_slice()) else {
                return Err(malformed("`@` on operands that are not matrices"));
            };
            Ok(tensor_type(element, &[*rows, *columns]))
        }
        (Some((element, a)), Some((_, b))) => {
            let rank = a.len().max(b.len());
            let mut joined = vec![0usize; rank];
            for (axis, slot) in joined.iter_mut().enumerate() {
                let pick = |extents: &[usize]| {
                    (axis + extents.len())
                        .checked_sub(rank)
                        .map_or(1, |k| extents[k])
                };
                let (x, y) = (pick(&a), pick(&b));
                *slot = match (x, y) {
                    _ if x == y => x,
                    (1, other) | (other, 1) => other,
                    _ => return Err(malformed("operands whose shapes do not broadcast")),
                };
            }
            Ok(tensor_type(element, &joined))
        }
        (Some(_), None) => Ok(left.referent().clone()),
        (None, Some(_)) => Ok(right.referent().clone()),
        (None, None) => Ok(left.referent().clone()),
    }
}

pub(super) struct Emitter {
    pub(super) stmts: Vec<HirStmt>,
    prefix: &'static str,
    counter: usize,
    span: Span,
    regions: Regions,
}

impl Emitter {
    pub(super) fn new(span: Span, regions: Regions) -> Self {
        Self {
            stmts: Vec::new(),
            prefix: TEMP_PREFIX,
            counter: 0,
            span,
            regions,
        }
    }

    /// An emitter for the body of a function given tangents.
    pub(super) fn of_tangents(span: Span, regions: Regions) -> Self {
        Self {
            prefix: TANGENT_TEMP_PREFIX,
            ..Self::new(span, regions)
        }
    }

    pub(super) fn span(&self) -> Span {
        self.span
    }

    /// Emit what follows at `span`, which a panic it raises names. Gives the span until now.
    pub(super) fn at(&mut self, span: Span) -> Span {
        std::mem::replace(&mut self.span, span)
    }

    pub(super) fn push(&mut self, stmt: HirStmt) {
        self.stmts.push(stmt);
    }

    /// Run `body` against an empty statement list and hand back what it emitted: the
    /// statements of a nested block.
    pub(super) fn nested<R>(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<R, LoweringError>,
    ) -> Result<(Vec<HirStmt>, R), LoweringError> {
        let outer = std::mem::take(&mut self.stmts);
        let result = body(self);
        let inner = std::mem::replace(&mut self.stmts, outer);
        Ok((inner, result?))
    }

    /// Declare `name` bound to `init`, the form every value of the function takes.
    pub(super) fn declare(&mut self, name: String, init: HirExpr) {
        self.declare_as(name, init, false);
    }

    /// Declare the mutable binding `name`: a slot, a running adjoint, or a counter.
    pub(super) fn declare_mut(&mut self, name: String, init: HirExpr) {
        self.declare_as(name, init, true);
    }

    fn declare_as(&mut self, name: String, init: HirExpr, mutable: bool) {
        self.stmts.push(HirStmt::VarDecl {
            name,
            ty: init.ty.clone(),
            init: Some(init),
            mutable,
            span: self.span,
        });
    }

    /// `name = value`, for a binding `declare_mut` made.
    pub(super) fn assign(&mut self, name: &str, ty: &HirType, value: HirExpr) {
        self.stmts.push(HirStmt::Assign {
            place: HirPlace::Var {
                name: name.to_string(),
                ty: ty.clone(),
            },
            value,
            span: self.span,
        });
    }

    pub(super) fn fresh(&mut self) -> String {
        let name = format!("{}{}", self.prefix, self.counter);
        self.counter += 1;
        name
    }

    pub(super) fn bind(&mut self, kind: HirExprKind, ty: HirType) -> Leaf {
        let name = self.fresh();
        self.declare(name.clone(), HirExpr::new(kind, ty.clone(), self.span));
        Leaf::Var { name, ty }
    }

    /// A fresh binding holding `leaf`'s current value, for a value about to be moved or
    /// about to change: a tensor is copied, a scalar read, a constant kept as written.
    pub(super) fn snapshot(&mut self, leaf: &Leaf) -> Result<Leaf, LoweringError> {
        match leaf {
            Leaf::Var { .. }
                if tensor_parts(leaf.ty()).is_some() && is_full_float(element_type(leaf.ty())) =>
            {
                self.copy(leaf)
            }
            Leaf::Var { .. } | Leaf::Const(_)
                if matches!(leaf.value_ty(), HirType::Tensor { .. } | HirType::String)
                    && !matches!(
                        leaf,
                        Leaf::Const(HirExpr {
                            kind: HirExprKind::TensorFill { .. },
                            ..
                        })
                    ) =>
            {
                let copy = cloned(leaf, self.span);
                Ok(self.bind(copy.kind, copy.ty))
            }
            Leaf::Const(_) | Leaf::Function { .. } | Leaf::Built { .. } | Leaf::Unset => {
                Ok(leaf.clone())
            }
            Leaf::Var { name, ty } => {
                let read = HirExprKind::Variable(name.clone());
                let HirType::Reference { inner, .. } = ty else {
                    return Ok(self.bind(read, ty.clone()));
                };
                // A slot owns the number a borrow lends, as it owns a tensor.
                let kind = HirExprKind::Deref {
                    operand: Box::new(HirExpr::new(read, ty.clone(), self.span)),
                };
                Ok(self.bind(kind, (**inner).clone()))
            }
        }
    }

    /// A fresh binding `leaf`'s value is moved to, for a binding about to be given another.
    pub(super) fn take(&mut self, leaf: &Leaf) -> Leaf {
        match leaf {
            Leaf::Var { ty, .. } => {
                let moved = operand_owned(leaf, self.span);
                self.bind(moved.kind, ty.clone())
            }
            _ => leaf.clone(),
        }
    }

    /// `name = name + value`, on the buffer `name` holds or borrows when it is a tensor.
    pub(super) fn add_into(
        &mut self,
        name: &str,
        ty: &HirType,
        value: &Leaf,
    ) -> Result<(), LoweringError> {
        if !matches!(ty.referent(), HirType::Tensor { .. }) {
            let held = Leaf::Var {
                name: name.to_string(),
                ty: ty.clone(),
            };
            let total = self.binary(BinaryOp::Add, &held, value)?;
            self.assign(name, ty, operand_owned(&total, self.span));
            return Ok(());
        }
        let place = match ty {
            HirType::Reference { inner, .. } => HirPlace::Deref {
                pointer: Box::new(HirExpr::new(
                    HirExprKind::Variable(name.to_string()),
                    ty.clone(),
                    self.span,
                )),
                ty: (**inner).clone(),
            },
            _ => HirPlace::Var {
                name: name.to_string(),
                ty: ty.clone(),
            },
        };
        self.stmts.push(HirStmt::TensorCompoundAssign {
            place,
            op: BinaryOp::Add,
            value: operand(value, self.span),
            ty: ty.referent().clone(),
            span: self.span,
        });
        Ok(())
    }

    /// Store `value` at `at` in the tensor `name` holds or borrows, or `add` it to what is
    /// there. A region is only ever added to.
    pub(super) fn write_element(
        &mut self,
        name: &str,
        ty: &HirType,
        at: &Spot,
        value: &Leaf,
        add: bool,
    ) {
        let span = self.span;
        if let Spot::Region(region) = at {
            let added = self.regions.add(lent(name, ty, span), region, value, span);
            self.stmts.push(HirStmt::Expr(added));
            return;
        }
        let tensor = HirExpr::new(HirExprKind::Variable(name.to_string()), ty.clone(), span);
        let (place, held) = element_place(tensor, at, span);
        let mut value = operand(value, span);
        if add {
            let ty = held.ty.clone();
            value = self.applied(BinaryOp::Add, held, value, ty);
        }
        self.stmts.push(HirStmt::Assign { place, value, span });
    }

    /// A row-major offset known now.
    pub(super) fn offset(&self, flat: usize) -> Leaf {
        let kind = HirExprKind::Literal(Literal::Integer(flat as i128, None));
        Leaf::Const(HirExpr::new(kind, HirType::U64, self.span))
    }

    /// The element of `tensor` at `at`, or a copy of the region.
    pub(super) fn read_element(&mut self, tensor: &Leaf, at: &Spot) -> Leaf {
        if let Spot::Region(region) = at {
            let read = self.region(tensor, region);
            return self.bind(read.kind, read.ty);
        }
        let (_, read) = element_place(operand(tensor, self.span), at, self.span);
        self.bind(read.kind, read.ty)
    }

    /// `tensor[region]`, by the operation of the language that reads it where there is one.
    pub(super) fn region(&self, tensor: &Leaf, region: &Region) -> HirExpr {
        let read = || Box::new(operand(tensor, self.span));
        let kind = match &region.part {
            Part::Slice(axes) => HirExprKind::TensorIndex {
                object: read(),
                axes: axes.clone(),
            },
            Part::Rows { indices, axis } => HirExprKind::TensorGather {
                object: read(),
                indices: Box::new(operand(indices, self.span)),
                axis: *axis,
            },
            Part::Along { .. } => return self.regions.pick(tensor, region, self.span),
            Part::Diagonal(letters) => {
                let extents = match &region.ty {
                    HirType::Tensor { shape, .. } => shape.clone(),
                    _ => Vec::new(),
                };
                HirExprKind::TensorEinsum {
                    operands: vec![*read()],
                    inputs: vec![letters.clone()],
                    output: (0..extents.len()).collect(),
                    extents,
                }
            }
        };
        HirExpr::new(kind, region.ty.clone(), self.span)
    }

    /// `for at in 0..count { body }`.
    pub(super) fn for_each(&mut self, at: String, count: HirExpr, body: Vec<HirStmt>) {
        let zero = HirExprKind::Literal(Literal::Integer(0, None));
        self.stmts.push(HirStmt::ForRange {
            label: None,
            index: None,
            iterator: at,
            start: HirExpr::new(zero, HirType::U64, self.span),
            end: count,
            inclusive: false,
            reversed: false,
            step: None,
            body,
            span: self.span,
        });
    }

    /// Declare the empty stack `name` of type `ty`, a `Vec` of tuples.
    pub(super) fn declare_stack(&mut self, name: &str, ty: &HirType) {
        let empty = HirExprKind::CollectionNew { capacity: None };
        self.declare_mut(name.to_string(), HirExpr::new(empty, ty.clone(), self.span));
    }

    /// Push the tuple of `parts` onto `stack`.
    pub(super) fn push_onto(&mut self, stack: &str, ty: &HirType, parts: Vec<HirExpr>) {
        let element = HirType::Tuple(parts.iter().map(|part| part.ty.clone()).collect());
        let record = HirExprKind::TupleLiteral { elements: parts };
        let record = HirExpr::new(record, element, self.span);
        self.push_whole(stack, ty, record);
    }

    /// Push `value` onto `stack`.
    pub(super) fn push_whole(&mut self, stack: &str, ty: &HirType, value: HirExpr) {
        let push = stack_step(stack, ty, STACK_PUSH, vec![value], self.span);
        self.stmts.push(HirStmt::Expr(push));
    }

    /// Declare `stacks` ahead of everything emitted so far.
    pub(super) fn prepend_stacks(&mut self, stacks: &[Kept]) {
        let body = std::mem::take(&mut self.stmts);
        for stack in stacks {
            self.declare_stack(&stack.name, &stack.ty);
        }
        self.stmts.extend(body);
    }

    /// Close a function holding both passes: the forward one is what was emitted so far.
    pub(super) fn finish(&mut self, sweep: &Sweep<'_, '_>, reverse: Vec<HirStmt>) {
        self.prepend_stacks(&sweep.stacks);
        self.stmts.extend(reverse);
    }

    /// The last record pushed onto `stack`, moved out of it.
    pub(super) fn take_last(&mut self, stack: &str, ty: &HirType) -> Leaf {
        let taken = stack_step(stack, ty, STACK_TAKE, Vec::new(), self.span);
        self.bind(taken.kind, taken.ty)
    }

    /// Declare `name` as element `index` of the tuple `whole`, moved out of it.
    pub(super) fn declare_part(&mut self, name: &str, whole: &Leaf, index: usize, ty: &HirType) {
        let kind = HirExprKind::TupleIndex {
            object: Box::new(operand_owned(whole, self.span)),
            index,
        };
        self.declare_mut(name.to_string(), HirExpr::new(kind, ty.clone(), self.span));
    }

    /// Declare `name` as the field `field` of the struct `whole`, moved out of it.
    pub(super) fn declare_field(&mut self, name: &str, whole: &Leaf, field: String, ty: &HirType) {
        let kind = HirExprKind::FieldAccess {
            object: Box::new(operand_owned(whole, self.span)),
            field,
        };
        self.declare_mut(name.to_string(), HirExpr::new(kind, ty.clone(), self.span));
    }

    pub(super) fn zero(&self, ty: &HirType) -> Result<HirExpr, LoweringError> {
        zero(ty, self.span)
    }

    /// An iteration counter's value `value`.
    pub(super) fn count(&self, value: i128) -> HirExpr {
        HirExpr::new(
            HirExprKind::Literal(Literal::Integer(value, None)),
            HirType::I64,
            self.span,
        )
    }

    pub(super) fn counter(&self, name: &str) -> Box<HirExpr> {
        Box::new(HirExpr::new(
            HirExprKind::Variable(name.to_string()),
            HirType::I64,
            self.span,
        ))
    }

    /// `name = name + step` on an iteration counter.
    pub(super) fn step(&mut self, name: &str, step: i128) {
        let next = HirExpr::new(
            HirExprKind::Binary {
                op: BinaryOp::Add,
                left: self.counter(name),
                right: Box::new(self.count(step)),
            },
            HirType::I64,
            self.span,
        );
        self.assign(name, &HirType::I64, next);
    }

    /// `val slot = first + number as T`: the value of a loop's counter in iteration `number`.
    pub(super) fn counted(&self, slot: &Slot, first: &Leaf, number: &str) -> HirStmt {
        let number = HirExprKind::Cast {
            value: self.counter(number),
        };
        let number = HirExpr::new(number, slot.ty.clone(), self.span);
        let value = self.applied(
            BinaryOp::Add,
            operand(first, self.span),
            number,
            slot.ty.clone(),
        );
        HirStmt::VarDecl {
            name: slot.name.clone(),
            ty: slot.ty.clone(),
            init: Some(value),
            mutable: false,
            span: self.span,
        }
    }

    /// `left op right` on two iteration counters, or on one and a constant.
    pub(super) fn compare(&self, op: BinaryOp, left: &str, right: Option<&str>) -> HirExpr {
        let right = match right {
            Some(name) => self.counter(name),
            None => Box::new(self.count(0)),
        };
        HirExpr::new(
            HirExprKind::Binary {
                op,
                left: self.counter(left),
                right,
            },
            HirType::Bool,
            self.span,
        )
    }

    /// `left op right` on two `i64` values.
    pub(super) fn integer(&self, op: BinaryOp, left: HirExpr, right: HirExpr) -> HirExpr {
        self.applied(op, left, right, HirType::I64)
    }

    /// The comparison `left op right`.
    pub(super) fn test(&self, op: BinaryOp, left: HirExpr, right: HirExpr) -> HirExpr {
        self.applied(op, left, right, HirType::Bool)
    }

    /// How many records `stack` holds, as an `i64`.
    pub(super) fn stack_length(&self, stack: &str, ty: &HirType) -> HirExpr {
        let object = HirExprKind::Variable(stack.to_string());
        let method = HirExprKind::FieldAccess {
            object: Box::new(HirExpr::new(object, ty.clone(), self.span)),
            field: "len".to_string(),
        };
        let call = HirExprKind::Call {
            callee: Box::new(HirExpr::new(method, HirType::U64, self.span)),
            args: Vec::new(),
        };
        let value = Box::new(HirExpr::new(call, HirType::U64, self.span));
        HirExpr::new(HirExprKind::Cast { value }, HirType::I64, self.span)
    }

    /// The place of part `part` of the record of `stack` at the position the counter `at`
    /// holds.
    pub(super) fn stack_part(&self, stack: &str, ty: &HirType, at: &str, part: usize) -> HirExpr {
        let record = match ty {
            HirType::Collection { args, .. } => args.first().cloned().unwrap_or(HirType::Void),
            _ => HirType::Void,
        };
        let part_ty = match &record {
            HirType::Tuple(parts) => parts.get(part).cloned().unwrap_or(HirType::Void),
            _ => HirType::Void,
        };
        let object = HirExprKind::Variable(stack.to_string());
        let kind = HirExprKind::Index {
            object: Box::new(HirExpr::new(object, ty.clone(), self.span)),
            index: self.counter(at),
        };
        let kind = HirExprKind::TupleIndex {
            object: Box::new(HirExpr::new(kind, record, self.span)),
            index: part,
        };
        HirExpr::new(kind, part_ty, self.span)
    }

    fn read(&self, leaf: &Leaf) -> Box<HirExpr> {
        Box::new(operand(leaf, self.span))
    }
}
