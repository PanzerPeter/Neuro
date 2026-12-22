//! HIR builders for the derivative function's body.
//!
//! Every builder binds its result to a fresh `val` and hands back a [`Leaf`] naming it,
//! so no emitted expression nests another. That keeps ownership trivial for the backend:
//! each temporary is a binding it drops at the function's exit, and every tensor operand
//! is read through a borrow and never consumed. The one exception is [`Emitter::reshape`],
//! whose HIR node consumes its receiver by definition.

use ast_types::{BinaryOp, UnaryOp};
use neuro_hir::{
    AxisNames, HirExpr, HirExprKind, HirFieldInit, HirMathOp, HirPlace, HirReduceOp, HirStmt,
    HirTensorApply, HirTensorAxis, HirType, static_shape,
};
use shared_types::{Literal, Span};

use super::callee;
use super::tape::{CLONE_METHOD, Lambda, Leaf};
use crate::LoweringError;

/// The prefix of a reverse-pass temporary, distinct from the tape's own entries.
const TEMP_PREFIX: &str = "__ad_t";

/// The operand expression that reads `leaf` without consuming it: an owned tensor binding
/// is borrowed, a borrowed parameter and a scalar are read as they are.
pub(super) fn operand(leaf: &Leaf, span: Span) -> HirExpr {
    match leaf {
        Leaf::Const(expr) => expr.clone(),
        Leaf::Struct { .. } => built_struct(leaf, span),
        // No rule reads a function value (a call through one names its target, and a slot
        // refuses one), so this only keeps the match total. It names the target.
        Leaf::Function { target, ty, .. } => {
            HirExpr::new(HirExprKind::Variable(target.clone()), ty.clone(), span)
        }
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
        Leaf::Struct { .. } => built_struct(leaf, span),
        Leaf::Function { target, ty, .. } => {
            HirExpr::new(HirExprKind::Variable(target.clone()), ty.clone(), span)
        }
        Leaf::Var { name, ty } => {
            HirExpr::new(HirExprKind::Variable(name.clone()), ty.clone(), span)
        }
    }
}

/// A struct value the body built, as a fresh literal: each tensor field a copy of its tape
/// value, which the derivative reads again after the struct is gone, and each other field
/// read as it is.
fn built_struct(leaf: &Leaf, span: Span) -> HirExpr {
    let field = |leaf: &Leaf| match leaf {
        Leaf::Struct { .. } => built_struct(leaf, span),
        _ if matches!(leaf.value_ty(), HirType::Tensor { .. }) => {
            let ty = leaf.value_ty().clone();
            let method = HirExpr::new(
                HirExprKind::FieldAccess {
                    object: Box::new(operand_owned(leaf, span)),
                    field: CLONE_METHOD.to_string(),
                },
                ty.clone(),
                span,
            );
            let call = HirExprKind::Call {
                callee: Box::new(method),
                args: Vec::new(),
            };
            HirExpr::new(call, ty, span)
        }
        _ => operand_owned(leaf, span),
    };
    let (Leaf::Struct { fields, ty }, HirType::Struct(name)) = (leaf, leaf.ty()) else {
        return operand_owned(leaf, span);
    };
    let fields = fields
        .iter()
        .map(|(name, value)| HirFieldInit {
            name: name.clone(),
            value: Box::new(field(value)),
            span,
        })
        .collect();
    let kind = HirExprKind::StructLiteral {
        name: name.clone(),
        fields,
        base: None,
    };
    HirExpr::new(kind, ty.clone(), span)
}

/// A call of the generated function `function` on `inputs`, each passed as
/// [`callee::pass`] passes it, and then `seed` moved in when it is given.
pub(super) fn call(
    function: &str,
    inputs: &[Leaf],
    seed: Option<&Leaf>,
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
    if let Some(seed) = seed {
        params.push(seed.value_ty().clone());
        args.push(operand_owned(seed, span));
    }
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

/// Clonable so that a second derivative can extend a copy of the first's body.
#[derive(Clone)]
pub(super) struct Emitter {
    pub(super) stmts: Vec<HirStmt>,
    counter: usize,
    span: Span,
}

impl Emitter {
    pub(super) fn new(span: Span) -> Self {
        Self {
            stmts: Vec::new(),
            counter: 0,
            span,
        }
    }

    pub(super) fn span(&self) -> Span {
        self.span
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
        let name = format!("{TEMP_PREFIX}{}", self.counter);
        self.counter += 1;
        name
    }

    fn bind(&mut self, kind: HirExprKind, ty: HirType) -> Leaf {
        let name = self.fresh();
        self.declare(name.clone(), HirExpr::new(kind, ty.clone(), self.span));
        Leaf::Var { name, ty }
    }

    /// A fresh binding holding `leaf`'s current value, for a value about to be moved or
    /// about to change: a tensor is copied, a scalar read, a constant kept as written.
    pub(super) fn snapshot(&mut self, leaf: &Leaf) -> Result<Leaf, LoweringError> {
        match leaf {
            Leaf::Const(_) | Leaf::Function { .. } | Leaf::Struct { .. } => Ok(leaf.clone()),
            Leaf::Var { .. } if tensor_parts(leaf.ty()).is_some() => self.copy(leaf),
            Leaf::Var { name, ty } => {
                let read = HirExprKind::Variable(name.clone());
                Ok(self.bind(read, ty.clone()))
            }
        }
    }

    /// The zero of `ty`: the placeholder a slot starts from and the adjoint of a value
    /// nothing reached.
    pub(super) fn zero(&self, ty: &HirType) -> Result<HirExpr, LoweringError> {
        let literal = |value: Literal, ty: &HirType| {
            HirExpr::new(HirExprKind::Literal(value), ty.clone(), self.span)
        };
        let kind = match ty {
            HirType::Tensor { element, .. } => HirExprKind::TensorFill {
                value: Box::new(literal(Literal::Float(0.0, None), element)),
                dims: Vec::new(),
            },
            HirType::F32 | HirType::F64 => return Ok(literal(Literal::Float(0.0, None), ty)),
            HirType::Bool => return Ok(literal(Literal::Boolean(false), ty)),
            HirType::I8
            | HirType::I16
            | HirType::I32
            | HirType::I64
            | HirType::U8
            | HirType::U16
            | HirType::U32
            | HirType::U64 => return Ok(literal(Literal::Integer(0, None), ty)),
            _ => return Err(malformed("a zero of a type no slot holds")),
        };
        Ok(HirExpr::new(kind, ty.clone(), self.span))
    }

    /// An iteration counter's value `value`.
    pub(super) fn count(&self, value: i128) -> HirExpr {
        HirExpr::new(
            HirExprKind::Literal(Literal::Integer(value, None)),
            HirType::I64,
            self.span,
        )
    }

    fn counter(&self, name: &str) -> Box<HirExpr> {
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

    fn read(&self, leaf: &Leaf) -> Box<HirExpr> {
        Box::new(operand(leaf, self.span))
    }

    /// A float constant at `ty`, which is always a scalar element type.
    pub(super) fn float(&self, value: f64, ty: &HirType) -> Leaf {
        Leaf::Const(HirExpr::new(
            HirExprKind::Literal(Literal::Float(value, None)),
            ty.clone(),
            self.span,
        ))
    }

    pub(super) fn binary(
        &mut self,
        op: BinaryOp,
        left: &Leaf,
        right: &Leaf,
    ) -> Result<Leaf, LoweringError> {
        let ty = arithmetic_type(op, left.ty(), right.ty())?;
        let kind = HirExprKind::Binary {
            op,
            left: self.read(left),
            right: self.read(right),
        };
        Ok(self.bind(kind, ty))
    }

    /// `-operand`. The language has no unary minus on a tensor, so a tensor is scaled by
    /// `-1`, which is exact.
    pub(super) fn negate(&mut self, operand: &Leaf) -> Result<Leaf, LoweringError> {
        if tensor_parts(operand.ty()).is_some() {
            let minus_one = self.float(-1.0, element_type(operand.ty()));
            return self.binary(BinaryOp::Multiply, operand, &minus_one);
        }
        let kind = HirExprKind::Unary {
            op: UnaryOp::Negate,
            operand: self.read(operand),
        };
        Ok(self.bind(kind, operand.value_ty().clone()))
    }

    /// A fresh copy of a tensor, for an adjoint two owners would otherwise share.
    /// Multiplying by one is exact for every float, `-0.0` and NaN included.
    pub(super) fn copy(&mut self, tensor: &Leaf) -> Result<Leaf, LoweringError> {
        let one = self.float(1.0, element_type(tensor.ty()));
        self.binary(BinaryOp::Multiply, tensor, &one)
    }

    /// The reverse function `function` called on `inputs` with the result's adjoint `seed`.
    pub(super) fn call(
        &mut self,
        function: &str,
        inputs: &[Leaf],
        seed: &Leaf,
        ty: HirType,
    ) -> Leaf {
        let call = call(function, inputs, Some(seed), &ty, self.span);
        self.bind(call.kind, ty)
    }

    /// Element `index` of the tuple `tuple`, moved out of it.
    pub(super) fn tuple_field(&mut self, tuple: &Leaf, index: usize, ty: HirType) -> Leaf {
        let kind = HirExprKind::TupleIndex {
            object: Box::new(operand_owned(tuple, self.span)),
            index,
        };
        self.bind(kind, ty)
    }

    /// `receiver.zip(other, f)` of the generated closure `lambda`, a tensor of `receiver`'s
    /// shape holding `lambda`'s results.
    pub(super) fn zip(&mut self, receiver: &Leaf, other: &Leaf, lambda: &Lambda) -> Leaf {
        let mut ty = receiver.value_ty().clone();
        if let HirType::Tensor { element, .. } = &mut ty {
            **element = lambda.ret.clone();
        }
        let zipped = traversal(
            HirTensorApply::Zip,
            receiver,
            Some(other),
            lambda,
            &ty,
            self.span,
        );
        self.bind(zipped.kind, ty)
    }

    pub(super) fn sum_all(&mut self, tensor: &Leaf) -> Leaf {
        let kind = HirExprKind::TensorReduce {
            receiver: self.read(tensor),
            op: HirReduceOp::Sum,
            axis: None,
        };
        self.bind(kind, element_type(tensor.ty()).clone())
    }

    pub(super) fn sum_axis(&mut self, tensor: &Leaf, axis: usize) -> Result<Leaf, LoweringError> {
        let (element, mut extents) =
            tensor_parts(tensor.ty()).ok_or_else(|| malformed("an axis sum of a non-tensor"))?;
        if axis >= extents.len() {
            return Err(malformed("an axis sum past the tensor's rank"));
        }
        let _ = extents.remove(axis);
        let ty = tensor_type(element, &extents);
        let kind = HirExprKind::TensorReduce {
            receiver: self.read(tensor),
            op: HirReduceOp::Sum,
            axis: Some(axis),
        };
        Ok(self.bind(kind, ty))
    }

    /// Re-describe `tensor`'s buffer at `ty`, CONSUMING it: the node moves the buffer into
    /// the result. Callers pass an adjoint no other rule reads again.
    pub(super) fn reshape(&mut self, tensor: &Leaf, ty: HirType) -> Result<Leaf, LoweringError> {
        self.shape_cast(tensor, ty, None)
    }

    /// [`Emitter::reshape`], reordering the axes when `permutation` is given: result axis
    /// `d` is `tensor`'s axis `permutation[d]`. Consumes `tensor` the same way.
    pub(super) fn shape_cast(
        &mut self,
        tensor: &Leaf,
        ty: HirType,
        permutation: Option<Vec<usize>>,
    ) -> Result<Leaf, LoweringError> {
        let Leaf::Var { name, ty: from } = tensor else {
            return Err(malformed("a reshape of a constant"));
        };
        let receiver = HirExpr::new(HirExprKind::Variable(name.clone()), from.clone(), self.span);
        let kind = HirExprKind::TensorShapeCast {
            receiver: Box::new(receiver),
            permutation,
            dims: Vec::new(),
        };
        Ok(self.bind(kind, ty))
    }

    /// `op` applied to `operand`, a float scalar or a float tensor, with the scalar `args`
    /// the function takes (a `Pow`'s exponent). The result has the operand's value type.
    pub(super) fn math(&mut self, op: HirMathOp, operand: &Leaf, args: &[&Leaf]) -> Leaf {
        let kind = HirExprKind::Math {
            op,
            operand: self.read(operand),
            args: args.iter().map(|arg| *self.read(arg)).collect(),
        };
        self.bind(kind, operand.value_ty().clone())
    }

    /// `on_true` where `left == right` and `on_false` where not: per element for a tensor
    /// `left`, through a mask and a select, and as an `if` for a scalar one. `on_false` may
    /// be a scalar, which a select broadcasts.
    pub(super) fn select_equal(
        &mut self,
        left: &Leaf,
        right: &Leaf,
        on_true: &Leaf,
        on_false: &Leaf,
    ) -> Leaf {
        let ty = on_true.value_ty().clone();
        let equal = |mask_ty: HirType, em: &Self| {
            HirExpr::new(
                HirExprKind::Binary {
                    op: BinaryOp::Equal,
                    left: em.read(left),
                    right: em.read(right),
                },
                mask_ty,
                em.span,
            )
        };
        if let HirType::Tensor { shape, names, .. } = left.value_ty() {
            let mask_ty = HirType::Tensor {
                element: Box::new(HirType::Bool),
                shape: shape.clone(),
                names: names.clone(),
            };
            let mask = equal(mask_ty.clone(), self);
            let mask = self.bind(mask.kind, mask_ty);
            let kind = HirExprKind::TensorSelect {
                mask: self.read(&mask),
                on_true: self.read(on_true),
                on_false: self.read(on_false),
            };
            return self.bind(kind, ty);
        }
        let kind = HirExprKind::If {
            condition: Box::new(equal(HirType::Bool, self)),
            then_block: vec![HirStmt::Expr(*self.read(on_true))],
            else_if_blocks: Vec::new(),
            else_block: Some(vec![HirStmt::Expr(*self.read(on_false))]),
        };
        self.bind(kind, ty)
    }

    /// `value as ty`, between two integer or float types.
    pub(super) fn convert(&mut self, value: &Leaf, ty: &HirType) -> Leaf {
        let kind = HirExprKind::Cast {
            value: self.read(value),
        };
        self.bind(kind, ty.clone())
    }

    /// A zero tensor of type `ty` holding `value` at `positions`, which may be known only
    /// at run time: the adjoint of an element read the compiler cannot place.
    pub(super) fn scatter(
        &mut self,
        value: &Leaf,
        positions: &[Leaf],
        ty: &HirType,
    ) -> Result<Leaf, LoweringError> {
        let (element, _) =
            tensor_parts(ty).ok_or_else(|| malformed("an element write into a non-tensor"))?;
        let name = self.fresh();
        let zero = self.zero(ty)?;
        self.declare_mut(name.clone(), zero);
        let axes = positions
            .iter()
            .map(|leaf| HirTensorAxis::Position(operand(leaf, self.span)))
            .collect();
        self.stmts.push(HirStmt::Assign {
            place: HirPlace::TensorIndex {
                object: Box::new(HirExpr::new(
                    HirExprKind::Variable(name.clone()),
                    ty.clone(),
                    self.span,
                )),
                axes,
                ty: element.clone(),
            },
            value: operand(value, self.span),
            span: self.span,
        });
        Ok(Leaf::Var {
            name,
            ty: ty.clone(),
        })
    }

    /// A tensor of type `ty` with `value` at every element. The fill node takes a
    /// constant only, so a computed value is broadcast over a fill of ones instead.
    pub(super) fn fill(&mut self, value: &Leaf, ty: &HirType) -> Result<Leaf, LoweringError> {
        if let Leaf::Const(_) = value {
            let kind = HirExprKind::TensorFill {
                value: self.read(value),
                dims: Vec::new(),
            };
            return Ok(self.bind(kind, ty.clone()));
        }
        let one = self.float(1.0, element_type(ty));
        let ones = self.fill(&one, ty)?;
        self.binary(BinaryOp::Multiply, &ones, value)
    }

    pub(super) fn zeros(&mut self, ty: &HirType) -> Leaf {
        let zero = self.float(0.0, element_type(ty));
        let kind = HirExprKind::TensorFill {
            value: self.read(&zero),
            dims: Vec::new(),
        };
        self.bind(kind, ty.clone())
    }

    pub(super) fn literal(&mut self, elements: &[Leaf], ty: &HirType) -> Leaf {
        let kind = HirExprKind::TensorLiteral {
            elements: elements
                .iter()
                .map(|leaf| operand(leaf, self.span))
                .collect(),
        };
        self.bind(kind, ty.clone())
    }

    /// The element of `tensor` at row-major offset `flat`.
    pub(super) fn element(&mut self, tensor: &Leaf, flat: usize) -> Result<Leaf, LoweringError> {
        let (element, extents) =
            tensor_parts(tensor.ty()).ok_or_else(|| malformed("an element of a non-tensor"))?;
        // A rank-0 tensor has no axis to name a position on; its only element is its sum.
        if extents.is_empty() {
            return Ok(self.sum_all(tensor));
        }
        let mut positions = vec![0usize; extents.len()];
        let mut rest = flat;
        for (slot, extent) in positions.iter_mut().zip(&extents).rev() {
            *slot = rest % extent;
            rest /= extent;
        }
        let axes = positions
            .into_iter()
            .map(|position| {
                HirTensorAxis::Position(HirExpr::new(
                    HirExprKind::Literal(Literal::Integer(position as i128, None)),
                    HirType::I64,
                    self.span,
                ))
            })
            .collect();
        let kind = HirExprKind::TensorIndex {
            object: self.read(tensor),
            axes,
        };
        Ok(self.bind(kind, element.clone()))
    }

    pub(super) fn einsum(
        &mut self,
        operands: &[&Leaf],
        inputs: Vec<Vec<usize>>,
        output: Vec<usize>,
        extents: Vec<usize>,
        ty: HirType,
    ) -> Leaf {
        let kind = HirExprKind::TensorEinsum {
            operands: operands
                .iter()
                .map(|leaf| operand(leaf, self.span))
                .collect(),
            inputs,
            output,
            extents: extents.into_iter().map(Some).collect(),
        };
        self.bind(kind, ty)
    }
}
