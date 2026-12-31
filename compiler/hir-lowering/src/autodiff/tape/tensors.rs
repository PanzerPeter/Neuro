//! The tensor operations that pick, join, compare or draw elements.
//!
//! One that picks elements out of a tensor is an [`Op::Taken`]: its adjoint goes back to where
//! they were. Which elements an extreme or a sort picks is worked out once, ahead of it, as
//! positions the reverse pass reads. An operation whose result has no derivative (a mask, a
//! position, an integer tensor) is a constant run as written.

use ast_types::BinaryOp;
use neuro_hir::{HirExpr, HirExprKind, HirReduceOp, HirSortKind, HirStmt, HirTensorAxis, HirType};
use shared_types::Span;

use crate::LoweringError;
use crate::autodiff::emit::{self, element_type, tensor_parts};
use crate::autodiff::regions::{Part, Region, Task};

use super::leaf::{clone_call, local_root};
use super::positions::{describe_expr, integer_leaf, is_float_valued};
use super::{Leaf, Linearizer, Op, Spot};

/// The generator's field a draw advances.
const RNG_POSITION: &str = "position";

pub(super) fn is_tensor(ty: &HirType) -> bool {
    matches!(ty.referent(), HirType::Tensor { .. })
}

impl Linearizer<'_> {
    /// `expr`, linearized and read as an operand.
    fn read(&mut self, expr: &HirExpr) -> Result<Box<HirExpr>, LoweringError> {
        let leaf = self.leaf(expr)?;
        Ok(Box::new(emit::operand(&leaf, expr.span)))
    }

    /// The value `kind` computes from operands already read, which has no derivative.
    fn constant(&mut self, kind: HirExprKind, ty: &HirType, span: Span) -> Leaf {
        let value = HirExpr::new(kind, ty.clone(), span);
        self.push(ty, span, Op::Constant(value))
    }

    /// What `value` reads out of `object` at `region`.
    fn taken(&mut self, object: Leaf, value: HirExpr, part: Part) -> Leaf {
        let (ty, span) = (value.ty.clone(), value.span);
        let at = Spot::Region(Box::new(Region {
            part,
            ty: ty.clone(),
        }));
        let value = Box::new(value);
        self.push(&ty, span, Op::Taken { value, object, at })
    }

    /// An operation on tensors the arms of [`Self::leaf`] do not cover.
    pub(super) fn tensor(&mut self, expr: &HirExpr) -> Result<Leaf, LoweringError> {
        let span = expr.span;
        let kind = match &expr.kind {
            HirExprKind::Cast { value } if is_tensor(&expr.ty) => {
                let operand = self.leaf(value)?;
                if is_float_valued(&expr.ty) {
                    return Ok(self.push(&expr.ty, span, Op::Convert(operand)));
                }
                if self.is_active(&operand) && !crate::is_integer(element_type(&expr.ty)) {
                    return Err(self.refuse(
                        "a cast to a half-precision or smaller float of a value the derivative \
                         depends on",
                        span,
                    ));
                }
                HirExprKind::Cast {
                    value: Box::new(emit::operand(&operand, span)),
                }
            }
            HirExprKind::TensorShapeCast {
                receiver,
                permutation,
                dims,
            } if dims.is_empty() && !is_float_valued(&expr.ty) => {
                let from = receiver.ty.referent().clone();
                let receiver = self.leaf(receiver)?;
                let copy = clone_call(emit::operand_owned(&receiver, span), &from);
                HirExprKind::TensorShapeCast {
                    receiver: Box::new(copy),
                    permutation: permutation.clone(),
                    dims: Vec::new(),
                }
            }
            HirExprKind::TensorReduce { receiver, op, axis } => {
                let receiver = self.leaf(receiver)?;
                let extreme = matches!(op, HirReduceOp::Max | HirReduceOp::Min);
                if extreme && self.is_active(&receiver) {
                    return self.extreme(receiver, *op, *axis, expr);
                }
                HirExprKind::TensorReduce {
                    receiver: Box::new(emit::operand(&receiver, span)),
                    op: *op,
                    axis: *axis,
                }
            }
            HirExprKind::TensorSort { .. } => return self.sorted(expr),
            HirExprKind::TensorSelect {
                mask,
                on_true,
                on_false,
            } => {
                let mask = self.leaf(mask)?;
                let on_true = self.leaf(on_true)?;
                let on_false = self.leaf(on_false)?;
                self.known_extents(&[&mask, &on_true, &on_false], span)?;
                let op = Op::Select {
                    mask: Box::new(mask),
                    on_true,
                    on_false,
                };
                return Ok(self.push(&expr.ty, span, op));
            }
            HirExprKind::TensorJoin {
                parts,
                axis,
                new_axis,
            } => {
                let mut leaves = Vec::with_capacity(parts.len());
                for part in parts {
                    leaves.push(self.leaf(part)?);
                }
                let known = leaves.iter().all(|leaf| tensor_parts(leaf.ty()).is_some());
                if !known && leaves.iter().any(|leaf| self.is_active(leaf)) {
                    return Err(self.refuse("a join of tensors of dynamic shape", span));
                }
                let op = Op::Join {
                    parts: leaves,
                    axis: *axis,
                    new_axis: *new_axis,
                };
                return Ok(self.push(&expr.ty, span, op));
            }
            HirExprKind::TensorGather {
                object,
                indices,
                axis,
            } => {
                let object = self.leaf(object)?;
                let indices = self.leaf(indices)?;
                let kind = HirExprKind::TensorGather {
                    object: Box::new(emit::operand(&object, span)),
                    indices: Box::new(emit::operand(&indices, span)),
                    axis: *axis,
                };
                let value = HirExpr::new(kind, expr.ty.clone(), span);
                let axis = *axis;
                return Ok(self.taken(object, value, Part::Rows { indices, axis }));
            }
            HirExprKind::TensorIndex { object, axes } => {
                let object = self.leaf(object)?;
                let known = tensor_parts(&expr.ty).is_some() && tensor_parts(object.ty()).is_some();
                if !known && self.is_active(&object) {
                    return Err(self.refuse("a slice of a tensor of dynamic shape", span));
                }
                let mut read = Vec::with_capacity(axes.len());
                for axis in axes {
                    read.push(match axis {
                        HirTensorAxis::Position(at) => HirTensorAxis::Position(*self.read(at)?),
                        other => other.clone(),
                    });
                }
                let kind = HirExprKind::TensorIndex {
                    object: Box::new(emit::operand(&object, span)),
                    axes: read.clone(),
                };
                let value = HirExpr::new(kind, expr.ty.clone(), span);
                return Ok(self.taken(object, value, Part::Slice(read)));
            }
            HirExprKind::TensorRandom { .. } => return self.drawn(expr),
            _ => return Err(self.refuse(describe_expr(expr), span)),
        };
        Ok(self.constant(kind, &expr.ty, span))
    }

    /// `.max()` or `.min()` of `receiver`, whose adjoint goes to the element it is: the first
    /// at a tie, as `.argmax()` answers.
    fn extreme(
        &mut self,
        receiver: Leaf,
        op: HirReduceOp,
        axis: Option<usize>,
        expr: &HirExpr,
    ) -> Result<Leaf, LoweringError> {
        let span = expr.span;
        let reduce = |op: HirReduceOp| HirExprKind::TensorReduce {
            receiver: Box::new(emit::operand(&receiver, span)),
            op,
            axis,
        };
        let value = reduce(op);
        let Some(axis) = axis else {
            let value = self.constant(value, &expr.ty, span);
            let first = self.functions.regions().first(&receiver, &value, span);
            let at = Spot::Flat(self.push(&HirType::U64, span, Op::Constant(first)));
            let op = Op::Taken {
                value: Box::new(emit::operand(&value, span)),
                object: receiver,
                at,
            };
            return Ok(self.push(&expr.ty, span, op));
        };
        let position = match op {
            HirReduceOp::Max => HirReduceOp::ArgMax,
            _ => HirReduceOp::ArgMin,
        };
        let indices = self.constant(reduce(position), &positions_of(&expr.ty), span);
        let value = HirExpr::new(value, expr.ty.clone(), span);
        Ok(self.taken(receiver, value, Part::Along { indices, axis }))
    }

    /// `.sort()`, `.argsort()` or `.topk()`. A sort the derivative goes through is its order
    /// and the elements read in that order, so nothing is sorted twice.
    fn sorted(&mut self, expr: &HirExpr) -> Result<Leaf, LoweringError> {
        let span = expr.span;
        let HirExprKind::TensorSort {
            receiver,
            kind,
            axis,
            descending,
        } = &expr.kind
        else {
            return Err(self.malformed("a sort that is none"));
        };
        let (axis, descending) = (*axis, *descending);
        let receiver = self.leaf(receiver)?;
        let sort = |kind: HirSortKind| HirExprKind::TensorSort {
            receiver: Box::new(emit::operand(&receiver, span)),
            kind,
            axis,
            descending,
        };
        match (kind, &expr.ty) {
            (HirSortKind::TopK(_), HirType::Tuple(types)) => {
                let [values_ty, indices_ty] = types.as_slice() else {
                    return Err(self.malformed("a `.topk` that is no pair"));
                };
                let of = self.constant(sort(*kind), &expr.ty, span);
                let part = |of: &Leaf, index: usize| Op::Part {
                    of: of.clone(),
                    index,
                };
                let indices = self.push(indices_ty, span, part(&of, 1));
                let values = if self.is_active(&receiver) {
                    let read = HirExprKind::TupleIndex {
                        object: Box::new(emit::operand_owned(&of, span)),
                        index: 0,
                    };
                    let read = HirExpr::new(read, values_ty.clone(), span);
                    let indices = indices.clone();
                    self.taken(receiver, read, Part::Along { indices, axis })
                } else {
                    self.push(values_ty, span, part(&of, 0))
                };
                Ok(Leaf::Built {
                    parts: vec![("0".to_string(), values), ("1".to_string(), indices)],
                    ty: expr.ty.clone(),
                })
            }
            (HirSortKind::Values, _) if self.is_active(&receiver) => {
                let order = sort(HirSortKind::Indices);
                let indices = self.constant(order, &positions_of(&expr.ty), span);
                let region = Region {
                    part: Part::Along { indices, axis },
                    ty: expr.ty.clone(),
                };
                let value = self.functions.regions().pick(&receiver, &region, span);
                Ok(self.taken(receiver, value, region.part))
            }
            _ => Ok(self.constant(sort(*kind), &expr.ty, span)),
        }
    }

    /// A random tensor. The draw is a function of the generator's state alone, so it runs on a
    /// copy of that state, and the generator left behind is the same one further on.
    fn drawn(&mut self, expr: &HirExpr) -> Result<Leaf, LoweringError> {
        let span = expr.span;
        let HirExprKind::TensorRandom {
            rng,
            distribution,
            first,
            second,
            dims,
        } = &expr.kind
        else {
            return Err(self.malformed("a random tensor that is none"));
        };
        let place = match &rng.kind {
            HirExprKind::Reference { operand, .. }
                if local_root(operand).is_some_and(|name| self.aliases.contains_key(name)) =>
            {
                operand
            }
            _ => {
                return Err(self.refuse(
                    "a random tensor drawn from a generator that is not a `mut` binding of the \
                     body; bind a copy of it first",
                    span,
                ));
            }
        };
        let held = self.leaf(place)?;
        let state = self.expand(&held, span)?;
        let (first, second) = (*self.read(first)?, *self.read(second)?);
        let mut extents = Vec::with_capacity(dims.len());
        for dim in dims {
            extents.push(self.leaf(dim)?);
        }
        let name = self.fresh();
        let owner = place.ty.referent().clone();
        let copy = HirStmt::VarDecl {
            name: name.clone(),
            ty: owner.clone(),
            init: Some(emit::operand_owned(&state, span)),
            mutable: true,
            span,
        };
        let kind = HirExprKind::TensorRandom {
            rng: Box::new(emit::lent(&name, &owner, span)),
            distribution: *distribution,
            first: Box::new(first),
            second: Box::new(second),
            dims: extents
                .iter()
                .map(|leaf| emit::operand(leaf, span))
                .collect(),
        };
        let draw = HirExpr::new(kind, expr.ty.clone(), span);
        let stmts = vec![copy, HirStmt::Expr(draw)];
        let drawn = self.constant(HirExprKind::Block { stmts }, &expr.ty, span);

        let known: usize = match &expr.ty {
            HirType::Tensor { shape, .. } => shape.iter().flatten().product(),
            _ => 0,
        };
        let mut count = integer_leaf(known as i128, &HirType::U64, span);
        for extent in extents {
            count = self.integers(BinaryOp::Multiply, count, extent, span);
        }
        let Leaf::Built { mut parts, ty } = state else {
            return Err(self.malformed("a generator with no fields"));
        };
        let Some((_, position)) = parts.iter_mut().find(|(name, _)| name == RNG_POSITION) else {
            return Err(self.malformed("a generator with no position"));
        };
        *position = self.integers(BinaryOp::Add, position.clone(), count, span);
        self.write(place, Leaf::Built { parts, ty }, span)?;
        Ok(drawn)
    }

    /// `left op right` on two `u64`s.
    fn integers(&mut self, op: BinaryOp, left: Leaf, right: Leaf, span: Span) -> Leaf {
        self.push(&HirType::U64, span, Op::Binary { op, left, right })
    }

    /// A call of a function the first derivative generated for a part of a tensor, read back
    /// for the second one. `None` for any other call.
    pub(super) fn region_step(
        &mut self,
        callee: &HirExpr,
        args: &[HirExpr],
        expr: &HirExpr,
    ) -> Result<Option<Leaf>, LoweringError> {
        let HirExprKind::Variable(name) = &callee.kind else {
            return Ok(None);
        };
        let regions = self.functions.regions();
        let (Some(helper), Some((tensor, rest))) = (regions.helper(name), args.split_first())
        else {
            return Ok(None);
        };
        let span = expr.span;
        // An `&mut` of the sum is what the call writes; the sum itself is what the tape holds.
        let place = match &tensor.kind {
            HirExprKind::Reference { operand, .. } => operand,
            _ => tensor,
        };
        let object = self.leaf(place)?;
        let mut operands = Vec::with_capacity(rest.len());
        for arg in rest {
            operands.push(self.leaf(arg)?);
        }
        let lost = || LoweringError::Malformed {
            detail: "derivative transform: a region call without its positions".to_string(),
        };
        let leaf = match helper.task {
            Task::First => {
                let value = operands.first().ok_or_else(lost)?;
                let first = regions.first(&object, value, span);
                self.push(&HirType::U64, span, Op::Constant(first))
            }
            Task::Pick => {
                let region = helper.region(operands, span).ok_or_else(lost)?;
                let value = regions.pick(&object, &region, span);
                self.taken(object, value, region.part)
            }
            Task::Add => {
                let value = operands.remove(0);
                let region = helper.region(operands, span).ok_or_else(lost)?;
                let ty = object.ty().clone();
                let op = Op::Write {
                    object,
                    at: Spot::Region(Box::new(region)),
                    value: Box::new(value),
                    add: true,
                };
                let leaf = self.push(&ty, span, op);
                self.write(place, leaf, span)?;
                Leaf::Unset
            }
        };
        Ok(Some(leaf))
    }
}

/// The type of the `i32` positions along an axis of a tensor picked as `ty`.
fn positions_of(ty: &HirType) -> HirType {
    match ty.referent() {
        HirType::Tensor { shape, names, .. } => HirType::Tensor {
            element: Box::new(HirType::I32),
            shape: shape.clone(),
            names: names.clone(),
        },
        other => other.clone(),
    }
}
