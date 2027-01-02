//! The operations an [`Emitter`] binds: arithmetic, comparisons, calls and the tensor operations.

use ast_types::{BinaryOp, UnaryOp};
use neuro_hir::{HirExpr, HirExprKind, HirMathOp, HirReduceOp, HirStmt, HirTensorAxis, HirType};
use shared_types::Literal;

use crate::LoweringError;
use crate::autodiff::tape::Leaf;

use super::{
    Emitter, arithmetic_type, call, element_type, filled, malformed, operand, operand_owned,
    tensor_parts, tensor_type, zero_like,
};

impl Emitter {
    pub(super) fn applied(
        &self,
        op: BinaryOp,
        left: HirExpr,
        right: HirExpr,
        ty: HirType,
    ) -> HirExpr {
        let kind = HirExprKind::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
        };
        HirExpr::new(kind, ty, self.span)
    }

    /// A float constant at `ty`, which is always a scalar element type.
    pub(in crate::autodiff) fn float(&self, value: f64, ty: &HirType) -> Leaf {
        Leaf::Const(HirExpr::new(
            HirExprKind::Literal(Literal::Float(value, None)),
            ty.clone(),
            self.span,
        ))
    }

    pub(in crate::autodiff) fn binary(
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

    /// `left op right` of the known type `ty`, for operands a tape does not take.
    pub(in crate::autodiff) fn apply(
        &mut self,
        op: BinaryOp,
        left: &Leaf,
        right: &Leaf,
        ty: &HirType,
    ) -> Leaf {
        let kind = HirExprKind::Binary {
            op,
            left: self.read(left),
            right: self.read(right),
        };
        self.bind(kind, ty.clone())
    }

    /// `-operand`. The language has no unary minus on a tensor, so a tensor is scaled by
    /// `-1`, which is exact.
    pub(in crate::autodiff) fn negate(&mut self, operand: &Leaf) -> Result<Leaf, LoweringError> {
        if matches!(operand.value_ty(), HirType::Tensor { .. }) {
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
    pub(in crate::autodiff) fn copy(&mut self, tensor: &Leaf) -> Result<Leaf, LoweringError> {
        let one = self.float(1.0, element_type(tensor.ty()));
        self.binary(BinaryOp::Multiply, tensor, &one)
    }

    /// The reverse function `function` called on `inputs`, with a record, the result's adjoints
    /// and the borrows it adds into `moved` into it. One that returns nothing is a statement.
    pub(in crate::autodiff) fn call(
        &mut self,
        function: &str,
        inputs: &[Leaf],
        moved: Vec<HirExpr>,
        ty: HirType,
    ) -> Leaf {
        let call = call(function, inputs, moved, &ty, self.span);
        if ty == HirType::Void {
            self.push(HirStmt::Expr(call));
            return Leaf::Unset;
        }
        self.bind(call.kind, ty)
    }

    /// Element `index` of the tuple `tuple`, moved out of it.
    pub(in crate::autodiff) fn tuple_field(
        &mut self,
        tuple: &Leaf,
        index: usize,
        ty: HirType,
    ) -> Leaf {
        let kind = HirExprKind::TupleIndex {
            object: Box::new(operand_owned(tuple, self.span)),
            index,
        };
        self.bind(kind, ty)
    }

    pub(in crate::autodiff) fn sum_all(&mut self, tensor: &Leaf) -> Leaf {
        let kind = HirExprKind::TensorReduce {
            receiver: self.read(tensor),
            op: HirReduceOp::Sum,
            axis: None,
        };
        self.bind(kind, element_type(tensor.ty()).clone())
    }

    pub(in crate::autodiff) fn sum_axis(
        &mut self,
        tensor: &Leaf,
        axis: usize,
    ) -> Result<Leaf, LoweringError> {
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
    pub(in crate::autodiff) fn reshape(
        &mut self,
        tensor: &Leaf,
        ty: HirType,
    ) -> Result<Leaf, LoweringError> {
        self.shape_cast(tensor, ty, None)
    }

    /// [`Emitter::reshape`], reordering the axes when `permutation` is given: result axis
    /// `d` is `tensor`'s axis `permutation[d]`. Consumes `tensor` the same way.
    pub(in crate::autodiff) fn shape_cast(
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
    pub(in crate::autodiff) fn math(
        &mut self,
        op: HirMathOp,
        operand: &Leaf,
        args: &[&Leaf],
    ) -> Leaf {
        let kind = HirExprKind::Math {
            op,
            operand: self.read(operand),
            args: args.iter().map(|arg| *self.read(arg)).collect(),
        };
        self.bind(kind, operand.value_ty().clone())
    }

    /// `mask.select(on_true, on_false)`, of type `ty`.
    pub(in crate::autodiff) fn select(
        &mut self,
        mask: &Leaf,
        on_true: &Leaf,
        on_false: &Leaf,
        ty: &HirType,
    ) -> Leaf {
        let kind = HirExprKind::TensorSelect {
            mask: self.read(mask),
            on_true: self.read(on_true),
            on_false: self.read(on_false),
        };
        self.bind(kind, ty.clone())
    }

    /// `on_true` where `left == right` and `on_false` where not: per element for a tensor
    /// `left`, through a mask and a select, and as an `if` for a scalar one. `on_false` may
    /// be a scalar, which a select broadcasts.
    pub(in crate::autodiff) fn select_equal(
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
            return self.select(&mask, on_true, on_false, &ty);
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
    pub(in crate::autodiff) fn convert(&mut self, value: &Leaf, ty: &HirType) -> Leaf {
        let kind = HirExprKind::Cast {
            value: self.read(value),
        };
        self.bind(kind, ty.clone())
    }

    /// A tensor of `like`'s type and extents with `value` at every element. The fill node takes
    /// a constant only, so a computed value is broadcast over a fill of ones instead.
    pub(in crate::autodiff) fn fill(
        &mut self,
        value: &Leaf,
        like: &Leaf,
    ) -> Result<Leaf, LoweringError> {
        if let Leaf::Const(value) = value {
            let filled = filled(like.value_ty(), like, value.clone(), self.span);
            return Ok(self.bind(filled.kind, filled.ty));
        }
        let one = self.float(1.0, element_type(like.ty()));
        let ones = self.fill(&one, like)?;
        self.binary(BinaryOp::Multiply, &ones, value)
    }

    /// The adjoint of `leaf`, which nothing reached.
    pub(in crate::autodiff) fn zeros(&mut self, leaf: &Leaf) -> Result<Leaf, LoweringError> {
        let zero = zero_like(leaf, self.span)?;
        Ok(self.bind(zero.kind, zero.ty))
    }

    pub(in crate::autodiff) fn literal(&mut self, elements: &[Leaf], ty: &HirType) -> Leaf {
        let kind = HirExprKind::TensorLiteral {
            elements: elements
                .iter()
                .map(|leaf| operand(leaf, self.span))
                .collect(),
        };
        self.bind(kind, ty.clone())
    }

    /// The element of `tensor` at row-major offset `flat`.
    pub(in crate::autodiff) fn element(
        &mut self,
        tensor: &Leaf,
        flat: usize,
    ) -> Result<Leaf, LoweringError> {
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

    pub(in crate::autodiff) fn einsum(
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
