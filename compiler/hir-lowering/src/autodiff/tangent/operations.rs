//! The tangent rule of each operation the sweep emits.

use ast_types::BinaryOp;
use neuro_hir::{HirExpr, HirExprKind, HirReduceOp, HirSortKind, HirStmt, HirType};

use crate::LoweringError;
use crate::autodiff::emit;
use crate::autodiff::regions::{Part, Region, Task};
use crate::autodiff::rules;
use crate::autodiff::tape::{Leaf, Spot};

use super::{Called, Pass, leaf, malformed, operands, tail};

/// Every operation the sweep emits has a rule, so this is a missing one.
pub(super) fn unruled(expr: &HirExpr) -> LoweringError {
    let shown = format!("{:?}", expr.kind);
    let name = shown.split([' ', '(']).next().unwrap_or_default();
    malformed(&format!("no tangent rule for `{name}`"))
}

fn same_shape(a: &HirType, b: &HirType) -> bool {
    match (a.referent(), b.referent()) {
        (HirType::Tensor { shape: a, .. }, HirType::Tensor { shape: b, .. }) => a == b,
        (a, b) => !matches!(
            (a, b),
            (HirType::Tensor { .. }, _) | (_, HirType::Tensor { .. })
        ),
    }
}

impl<'s, 'f> Pass<'s, 'f> {
    /// A `.topk()` with the tangent of its values, read where it found them.
    pub(super) fn top(&mut self, expr: &HirExpr, ty: &HirType) -> Result<HirExpr, LoweringError> {
        let HirExprKind::TensorSort { receiver, axis, .. } = &expr.kind else {
            return Err(malformed("an aggregate that is no `.topk()`"));
        };
        let HirType::Tuple(types) = &expr.ty else {
            return Err(malformed("a `.topk()` that is no pair"));
        };
        let (Some(moving), [values_ty, indices_ty]) = (self.tangent(receiver)?, types.as_slice())
        else {
            return Err(malformed("a `.topk()` of nothing that moves"));
        };
        let name = self.em.fresh();
        self.em.declare(name.clone(), expr.clone());
        let whole = Leaf::Var {
            name,
            ty: expr.ty.clone(),
        };
        let values = self.em.tuple_field(&whole, 0, values_ty.clone());
        let indices = self.em.tuple_field(&whole, 1, indices_ty.clone());
        let picked = self.along(&moving, indices.clone(), *axis, values_ty);
        let elements = [values, indices, picked]
            .iter()
            .map(|part| emit::operand_owned(part, expr.span))
            .collect();
        let kind = HirExprKind::TupleLiteral { elements };
        Ok(HirExpr::new(kind, ty.clone(), expr.span))
    }

    /// The elements of `tensor` at the positions `indices` holds along `axis`.
    fn along(&mut self, tensor: &Leaf, indices: Leaf, axis: usize, ty: &HirType) -> Leaf {
        let region = Region {
            part: Part::Along { indices, axis },
            ty: ty.clone(),
        };
        self.em
            .read_element(tensor, &Spot::Region(Box::new(region)))
    }

    fn zero_of(&mut self, operand: &HirExpr) -> Result<HirExpr, LoweringError> {
        let zero = self.em.zeros(&leaf(operand.clone()))?;
        Ok(emit::operand(&zero, operand.span))
    }

    /// `moving`, the tangent of one operand of a sum, as the tangent of the whole, `made`.
    fn stretched(&mut self, moving: &Leaf, made: &Leaf) -> Result<Leaf, LoweringError> {
        if same_shape(moving.ty(), made.ty()) {
            return Ok(Leaf::Const(emit::copied(moving, self.em.span())));
        }
        let zeros = self.em.zeros(made)?;
        Ok(self
            .em
            .apply(BinaryOp::Add, &zeros, moving, made.value_ty()))
    }

    /// The tangent of `expr`, an operation bound to `made`. `None` when it is zero.
    pub(super) fn derive(
        &mut self,
        expr: &HirExpr,
        made: &Leaf,
    ) -> Result<Option<Leaf>, LoweringError> {
        let span = expr.span;
        let ty = made.value_ty().clone();
        // An operation linear in its one operand is the same operation on the tangent.
        let linear = |operand: &Leaf| Box::new(emit::operand(operand, span));
        let kind = match &expr.kind {
            HirExprKind::Binary { op, left, right } => {
                return self.binary(*op, [left, right], made);
            }
            HirExprKind::Math { op, operand, args } => {
                let Some(moving) = self.tangent(operand)? else {
                    return Ok(None);
                };
                // The derivative of an elementwise function is a factor per element, so it
                // takes a tangent forward as it takes an adjoint back.
                let args: Vec<Leaf> = args.iter().cloned().map(leaf).collect();
                let operand = leaf((**operand).clone());
                let moved = rules::math(&mut self.em, *op, &operand, &args, made, &moving)?;
                return Ok(Some(moved));
            }
            HirExprKind::TensorReduce {
                receiver,
                op: op @ (HirReduceOp::Max | HirReduceOp::Min),
                axis,
            } => {
                let Some(moving) = self.tangent(receiver)? else {
                    return Ok(None);
                };
                return self.extreme(receiver, *op, *axis, &moving, made).map(Some);
            }
            HirExprKind::TensorSort {
                receiver,
                axis,
                descending,
                ..
            } => {
                let Some(moving) = self.tangent(receiver)? else {
                    return Ok(None);
                };
                let order = HirExprKind::TensorSort {
                    receiver: receiver.clone(),
                    kind: HirSortKind::Indices,
                    axis: *axis,
                    descending: *descending,
                };
                let order = self
                    .em
                    .bind(order, crate::autodiff::tape::positions_of(&ty));
                return Ok(Some(self.along(&moving, order, *axis, &ty)));
            }
            HirExprKind::TensorEinsum {
                operands,
                inputs,
                output,
                extents,
            } => {
                let mut total = None;
                for (index, operand) in operands.iter().enumerate() {
                    let Some(moving) = self.tangent(operand)? else {
                        continue;
                    };
                    let mut operands = operands.clone();
                    operands[index] = *linear(&moving);
                    let kind = HirExprKind::TensorEinsum {
                        operands,
                        inputs: inputs.clone(),
                        output: output.clone(),
                        extents: extents.clone(),
                    };
                    let term = self.em.bind(kind, ty.clone());
                    total = Some(match total {
                        Some(total) => self.em.apply(BinaryOp::Add, &total, &term, &ty),
                        None => term,
                    });
                }
                return Ok(total);
            }
            HirExprKind::TensorLiteral { elements } => {
                let mut moving = Vec::with_capacity(elements.len());
                for element in elements {
                    moving.push(match self.tangent(element)? {
                        Some(moving) => *linear(&moving),
                        None => self.em.zero(element.ty.referent())?,
                    });
                }
                HirExprKind::TensorLiteral { elements: moving }
            }
            HirExprKind::TensorJoin {
                parts,
                axis,
                new_axis,
            } => {
                let mut moving = Vec::with_capacity(parts.len());
                for part in parts {
                    moving.push(match self.tangent(part)? {
                        Some(moving) => *linear(&moving),
                        None => self.zero_of(part)?,
                    });
                }
                HirExprKind::TensorJoin {
                    parts: moving,
                    axis: *axis,
                    new_axis: *new_axis,
                }
            }
            HirExprKind::TensorSelect {
                mask,
                on_true,
                on_false,
            } => {
                let mut sides = Vec::with_capacity(2);
                for side in [on_true, on_false] {
                    sides.push(match self.tangent(side)? {
                        Some(moving) => linear(&moving),
                        None => Box::new(self.zero_of(side)?),
                    });
                }
                let [on_true, on_false] = <[Box<HirExpr>; 2]>::try_from(sides)
                    .map_err(|_| malformed("a select without two sides"))?;
                HirExprKind::TensorSelect {
                    mask: mask.clone(),
                    on_true,
                    on_false,
                }
            }
            HirExprKind::If {
                condition,
                then_block,
                else_block,
                ..
            } => {
                let mut sides = Vec::with_capacity(2);
                for side in [
                    then_block.as_slice(),
                    else_block.as_deref().unwrap_or_default(),
                ] {
                    let Some((value, [])) = tail(side) else {
                        return Err(malformed("a choice between more than two values"));
                    };
                    let moving = match self.tangent(value)? {
                        Some(moving) => *linear(&moving),
                        None => self.em.zero(value.ty.referent())?,
                    };
                    sides.push(vec![HirStmt::Expr(moving)]);
                }
                let otherwise = sides.pop();
                HirExprKind::If {
                    condition: condition.clone(),
                    then_block: sides.pop().unwrap_or_default(),
                    else_if_blocks: Vec::new(),
                    else_block: otherwise,
                }
            }
            HirExprKind::Call { callee, args } => {
                let (Called::Region(Task::Pick, Some(region)), [object, ..]) =
                    (self.called(callee, args), args.as_slice())
                else {
                    return Err(malformed("a call with no tangent rule"));
                };
                let Some(moving) = self.tangent(object)? else {
                    return Ok(None);
                };
                let at = Spot::Region(region);
                return Ok(Some(self.em.read_element(&moving, &at)));
            }
            HirExprKind::TensorShapeCast {
                receiver,
                permutation,
                dims,
            } => {
                // The cast takes its receiver, so it takes the tangent as well.
                let (_, Some(moving)) = self.both(receiver)? else {
                    return Ok(None);
                };
                HirExprKind::TensorShapeCast {
                    receiver: Box::new(moving),
                    permutation: permutation.clone(),
                    dims: dims.clone(),
                }
            }
            _ => {
                let [operand] = operands(expr).unwrap_or_default()[..] else {
                    return Err(unruled(expr));
                };
                let Some(moving) = self.tangent(operand)? else {
                    return Ok(None);
                };
                let moving = linear(&moving);
                match &expr.kind {
                    HirExprKind::Unary { op, .. } => HirExprKind::Unary {
                        op: *op,
                        operand: moving,
                    },
                    HirExprKind::Cast { .. } => HirExprKind::Cast { value: moving },
                    HirExprKind::TensorReduce { op, axis, .. } => HirExprKind::TensorReduce {
                        receiver: moving,
                        op: *op,
                        axis: *axis,
                    },
                    HirExprKind::TensorIndex { axes, .. } => HirExprKind::TensorIndex {
                        object: moving,
                        axes: axes.clone(),
                    },
                    HirExprKind::TensorGather { indices, axis, .. } => HirExprKind::TensorGather {
                        object: moving,
                        indices: indices.clone(),
                        axis: *axis,
                    },
                    _ => return Err(unruled(expr)),
                }
            }
        };
        Ok(Some(self.em.bind(kind, ty)))
    }

    /// The tangent of `.max()` or `.min()`: that of the element it is, the first at a tie, which
    /// is the one the first derivative sends the adjoint to.
    fn extreme(
        &mut self,
        receiver: &HirExpr,
        op: HirReduceOp,
        axis: Option<usize>,
        moving: &Leaf,
        made: &Leaf,
    ) -> Result<Leaf, LoweringError> {
        let span = receiver.span;
        let Some(axis) = axis else {
            let first = self
                .functions
                .regions()
                .first(&leaf(receiver.clone()), made, span);
            let first = self.em.bind(first.kind, first.ty);
            return Ok(self.em.read_element(moving, &Spot::Flat(first)));
        };
        let position = match op {
            HirReduceOp::Max => HirReduceOp::ArgMax,
            _ => HirReduceOp::ArgMin,
        };
        let ty = made.value_ty().clone();
        let found = self
            .positions
            .take()
            .filter(|(of, op, along, _)| of == receiver && *op == position && *along == Some(axis));
        let indices = match found {
            Some((.., indices)) => indices,
            None => {
                let kind = HirExprKind::TensorReduce {
                    receiver: Box::new(receiver.clone()),
                    op: position,
                    axis: Some(axis),
                };
                self.em.bind(kind, crate::autodiff::tape::positions_of(&ty))
            }
        };
        Ok(self.along(moving, indices, axis, &ty))
    }

    fn binary(
        &mut self,
        op: BinaryOp,
        [left, right]: [&HirExpr; 2],
        made: &Leaf,
    ) -> Result<Option<Leaf>, LoweringError> {
        let ty = made.value_ty().clone();
        let moving = [self.tangent(left)?, self.tangent(right)?];
        let [left, right] = [left, right].map(|operand| leaf(operand.clone()));
        let em = &mut self.em;
        Ok(match (op, moving) {
            (_, [None, None]) => None,
            (BinaryOp::Add | BinaryOp::Subtract, [Some(l), Some(r)]) => {
                Some(em.apply(op, &l, &r, &ty))
            }
            (BinaryOp::Add | BinaryOp::Subtract, [Some(only), None])
            | (BinaryOp::Add, [None, Some(only)]) => Some(self.stretched(&only, made)?),
            (BinaryOp::Subtract, [None, Some(r)]) => {
                let negated = em.negate(&r)?;
                match same_shape(negated.ty(), &ty) {
                    true => Some(negated),
                    false => Some(self.stretched(&negated, made)?),
                }
            }
            (BinaryOp::Multiply | BinaryOp::MatMul, [l, r]) => {
                let l = l.map(|l| em.apply(op, &l, &right, &ty));
                let r = r.map(|r| em.apply(op, &left, &r, &ty));
                match (l, r) {
                    (Some(l), Some(r)) => Some(em.apply(BinaryOp::Add, &l, &r, &ty)),
                    (l, r) => l.or(r),
                }
            }
            // `(l' - y r') / r`, divided apart where `l'` is smaller than the quotient.
            (BinaryOp::Divide, [l, Some(r)]) => {
                let back = em.apply(BinaryOp::Multiply, made, &r, &ty);
                match l {
                    Some(l) if same_shape(l.ty(), &ty) => {
                        let rest = em.apply(BinaryOp::Subtract, &l, &back, &ty);
                        Some(em.apply(BinaryOp::Divide, &rest, &right, &ty))
                    }
                    l => {
                        let back = em.apply(BinaryOp::Divide, &back, &right, &ty);
                        match l {
                            Some(l) => {
                                let ahead = em.apply(BinaryOp::Divide, &l, &right, &ty);
                                Some(em.apply(BinaryOp::Subtract, &ahead, &back, &ty))
                            }
                            None => Some(em.negate(&back)?),
                        }
                    }
                }
            }
            (BinaryOp::Divide, [Some(l), None]) => Some(em.apply(op, &l, &right, &ty)),
            _ => return Err(malformed("an operator with no tangent rule")),
        })
    }
}
