// The by-value tensor operators `a + b`, `&a + &b`, `a @ b` and the scalar broadcast,
// plus the shape rule the element-wise ones share with in-place compound assignment.
//
// Reached from the binary-operator arm of `check_expr` and from
// `check_tensor_compound_assign`. Adds methods to the same `impl TypeChecker` block as
// the rest of `type_checkers`.

use super::TypeChecker;
use crate::errors::TypeError;
use crate::types::{ArrayLen, TensorAxis, Type};
use ast_types::{BinaryOp, Expr};
use shared_types::Span;

/// The extent an axis absent from a lower-rank operand behaves as: a missing leading
/// axis contributes one element and is stretched across the result's, which is what
/// makes `[2, 3] * [3]` the row-wise product rather than a rank error.
const IMPLICIT_LEADING_EXTENT: usize = 1;

/// Whether `op` is one of the arithmetic operators defined on tensors: the element-wise
/// family and `@`. The comparisons and the mask operators are the tensor's too, but answer
/// a `bool` mask instead (see [`is_mask_operator`]).
fn is_tensor_operator(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Add
            | BinaryOp::Subtract
            | BinaryOp::Multiply
            | BinaryOp::Divide
            | BinaryOp::Modulo
            | BinaryOp::MatMul
    )
}

/// Whether `op` answers a `bool` mask on tensors: the six comparisons, element by element,
/// and `&`, `|`, `^` between two masks.
fn is_mask_operator(op: BinaryOp) -> bool {
    op.is_comparison() || is_mask_logic(op)
}

/// The logical operators a mask has: `&`, `|` and `^`, element by element.
pub(crate) fn is_mask_logic(op: BinaryOp) -> bool {
    matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor)
}

/// Join two operand shapes under the broadcast rule, or `None` when they do not
/// broadcast.
///
/// The rule is NumPy's, which is what the ecosystem a Neuro user arrives from means by
/// the word: shapes align at the TRAILING axis, an extent of 1 stretches across a larger
/// one, and an operand of lower rank supplies the innermost axes and repeats across the
/// leading ones. A shape parameter's extent is never the axis that STRETCHES: whether a
/// shape parameter is 1 is not known until the instantiation, so an operand stretched on
/// that guess would read index 0 forever against an axis that turns out to be wider. It
/// is still stretched INTO, since the literal 1 on the other side is known here.
pub(crate) fn broadcast_shapes(
    left: &[TensorAxis],
    right: &[TensorAxis],
) -> Option<Vec<TensorAxis>> {
    let rank = left.len().max(right.len());
    let mut result = Vec::with_capacity(rank);
    for position in 0..rank {
        // Counted from the trailing end, which is where the two shapes are aligned.
        let depth = rank - 1 - position;
        let l = left.len().checked_sub(depth + 1).map(|i| &left[i]);
        let r = right.len().checked_sub(depth + 1).map(|i| &right[i]);
        result.push(match (l, r) {
            (Some(l), Some(r)) => join_axes(l, r)?,
            (Some(present), None) | (None, Some(present)) => present.clone(),
            (None, None) => return None,
        });
    }
    Some(result)
}

/// The result axis two aligned operand axes produce, or `None` when neither stretches
/// into the other.
///
/// A splice joins only the same splice: aligned at the same depth from the end, the two
/// stand for the same axes whatever the instantiation, while against anything else the
/// axes it stands for would align differently per rank.
///
/// A dynamic axis joins only the same name: it is never stretched, so a literal 1 beside
/// it is no broadcast, and an anonymous `?` equals nothing (see `ArrayLen::aligns_with`).
fn join_axes(left: &TensorAxis, right: &TensorAxis) -> Option<TensorAxis> {
    let spliced = |axis: &TensorAxis| matches!(axis.extent, ArrayLen::Splice(_));
    if (spliced(left) || spliced(right)) && left.extent != right.extent {
        return None;
    }
    if left.extent == right.extent {
        // Both operands walk this axis, so a name either supplies is the result's and a
        // disagreement is a dimension-name mismatch rather than a silent relabel.
        if !left.names_agree_with(right) || !left.extent.aligns_with(&right.extent) {
            return None;
        }
        let name = left.name.clone().or_else(|| right.name.clone());
        return Some(TensorAxis {
            name,
            extent: left.extent.clone(),
        });
    }
    // A stretched axis contributes no extent and no name: the axis the result keeps is
    // entirely the other operand's.
    match (&left.extent, &right.extent) {
        (ArrayLen::Fixed(IMPLICIT_LEADING_EXTENT), other) if !other.is_dynamic() => {
            Some(right.clone())
        }
        (other, ArrayLen::Fixed(IMPLICIT_LEADING_EXTENT)) if !other.is_dynamic() => {
            Some(left.clone())
        }
        _ => None,
    }
}

/// The first pair of aligned axes, counted from the trailing end, that a dynamic axis
/// refuses to join, as the two extents written. `None` when every dynamic axis they share
/// joins: a failed broadcast with no such pair is a plain shape mismatch.
fn dynamic_conflict(left: &[TensorAxis], right: &[TensorAxis]) -> Option<(String, String)> {
    left.iter()
        .rev()
        .zip(right.iter().rev())
        .find(|(l, r)| {
            (l.extent.is_dynamic() || r.extent.is_dynamic()) && !l.extent.aligns_with(&r.extent)
        })
        .map(|(l, r)| (l.extent.to_string(), r.extent.to_string()))
}

/// Whether two shapes describe the same element layout. Axis NAMES are deliberately left
/// out: the broadcast join already rejected a disagreement between two walked axes, and
/// an axis a stretch filled in carries the other operand's name legitimately.
fn shapes_have_equal_extents(left: &[TensorAxis], right: &[TensorAxis]) -> bool {
    left.len() == right.len() && left.iter().zip(right).all(|(l, r)| l.extent == r.extent)
}

/// How a tensor operator reads one of its operands.
enum Operand {
    /// A tensor, with its element type and shape, and whether it is owned (and so
    /// consumed by the operator) rather than borrowed.
    Tensor {
        element: Type,
        shape: Vec<TensorAxis>,
        owned: bool,
    },
    /// A scalar broadcast across every element of the other operand.
    Scalar(Type),
}

fn classify(ty: &Type, arithmetic: bool) -> Option<Operand> {
    if let Type::Tensor { element, shape } = ty.referent() {
        return Some(Operand::Tensor {
            element: (**element).clone(),
            shape: shape.clone(),
            owned: !matches!(ty, Type::Reference { .. }),
        });
    }
    // A half-precision scalar broadcasts against a tensor like any other: the operation
    // is the tensor's, and only two half scalars fall back to the scalar rule.
    arithmetic.then(|| Operand::Scalar(ty.clone()))
}

impl TypeChecker {
    /// The element type an operand of `ty` would broadcast against, when `ty` is a
    /// tensor.
    ///
    /// This is what types a bare literal written beside a tensor: `matrix * 2.0` is
    /// the scalar broadcast, and the literal there is the element's type rather than
    /// the `f64` the language default would otherwise pick and the operator then reject.
    pub(crate) fn tensor_element_expectation(ty: &Type) -> Option<Type> {
        match ty.referent() {
            Type::Tensor { element, .. } => Some((**element).clone()),
            _ => None,
        }
    }

    /// The element type a scalar written to the LEFT of a tensor operand should take, so
    /// `0.5 * matrix` is the scalar broadcast it reads as.
    ///
    /// The right operand has not been checked yet at this point (an operator types its
    /// left side first) so the tensor is recognized from the binding rather than from a
    /// type. That is what keeps the lookahead free of side effects: a speculative
    /// `check_expr` would record any diagnostic the discarded attempt produced. A scalar
    /// beside anything else needs its suffix, exactly as it does today.
    pub(crate) fn scalar_broadcast_expectation(&self, right: &Expr) -> Option<Type> {
        let Expr::Identifier(name) = right else {
            return None;
        };
        let ty = self
            .symbols
            .lookup(&name.name)
            .map(|info| info.ty.clone())?;
        Self::tensor_element_expectation(&ty)
    }

    /// Whether `value_ty` may sit on the right of `target OP= value`, reporting why not.
    ///
    /// Compound assignment takes the by-value operator's broadcast rules, with one
    /// asymmetry the in-place update forces: the result is written back into the buffer
    /// the target already owns, so the join has to come back as the TARGET's shape. An
    /// operand may therefore be stretched up to it but never past it: `w -= row` is the
    /// row-wise update, `row -= w` has nowhere to put the wider result.
    pub(crate) fn compound_assign_operand_fits(
        &mut self,
        value_ty: &Type,
        target_ty: &Type,
        op: BinaryOp,
        span: Span,
    ) -> bool {
        let Type::Tensor {
            element: target_element,
            shape: target_shape,
        } = target_ty
        else {
            return false;
        };
        // A mask's logical operators are its compound forms; arithmetic is the rest's. A
        // tensor has no other bitwise operator, and so no other bitwise compound form.
        let mask_target = **target_element == Type::Bool;
        let admitted = match mask_target {
            true => is_mask_logic(op),
            false => is_tensor_operator(op),
        };
        if !admitted {
            // Arithmetic on a mask is refused for its element, as the by-value operator is.
            let error = match mask_target && is_tensor_operator(op) {
                true => TypeError::TensorElementNotArithmetic {
                    op: format!("{op}="),
                    element: Type::Bool,
                    span,
                },
                false => TypeError::InvalidBinaryOperator {
                    op: format!("{op}="),
                    left: target_ty.clone(),
                    right: value_ty.clone(),
                    span,
                },
            };
            self.record_error(error);
            return false;
        }
        let scalar_fits = match mask_target {
            true => value_ty.is_bool(),
            false => self.is_arithmetic(value_ty),
        };
        match classify(value_ty, scalar_fits) {
            Some(Operand::Scalar(scalar)) if target_element.is_compatible_with(&scalar) => true,
            Some(Operand::Tensor { element, shape, .. })
                if target_element.is_compatible_with(&element) =>
            {
                let joined = broadcast_shapes(target_shape, &shape);
                if let Some(joined) = &joined
                    && shapes_have_equal_extents(joined, target_shape)
                {
                    return true;
                }
                if joined.is_none() {
                    self.record_axis_join_failure(
                        &format!("{op}="),
                        (target_ty, target_shape),
                        (value_ty, &shape),
                        span,
                    );
                    return false;
                }
                self.record_error(TypeError::TensorBroadcastMismatch {
                    op: format!("{op}="),
                    left: target_ty.clone(),
                    right: value_ty.clone(),
                    span,
                });
                false
            }
            _ => {
                self.record_error(TypeError::Mismatch {
                    expected: target_ty.clone(),
                    found: value_ty.clone(),
                    span,
                });
                false
            }
        }
    }

    /// Report an element-wise or compound join that failed on the shapes `left` and `right`:
    /// a dynamic axis refused the join when one did, otherwise the shapes simply do not
    /// broadcast.
    pub(crate) fn record_axis_join_failure(
        &mut self,
        op: &str,
        (left_ty, left): (&Type, &[TensorAxis]),
        (right_ty, right): (&Type, &[TensorAxis]),
        span: Span,
    ) {
        match dynamic_conflict(left, right) {
            Some((left_axis, right_axis)) => {
                self.record_error(TypeError::TensorDynamicAxisMismatch {
                    op: op.to_string(),
                    left: left_ty.clone(),
                    right: right_ty.clone(),
                    left_axis,
                    right_axis,
                    span,
                })
            }
            None => self.record_error(TypeError::TensorBroadcastMismatch {
                op: op.to_string(),
                left: left_ty.clone(),
                right: right_ty.clone(),
                span,
            }),
        }
    }

    /// Check `left OP right` where at least one operand is a tensor, answering the
    /// freshly allocated result's type.
    ///
    /// A by-value operator allocates rather than updating in place, so unlike `OP=` it
    /// reads both operands and consumes neither's buffer into the other's. An owned
    /// operand is still moved (its buffer is released once the result is built) while
    /// a borrowed one is only read, which is what lets a weight stay in a training loop.
    pub(crate) fn check_tensor_binary(
        &mut self,
        left: &Expr,
        left_ty: &Type,
        op: BinaryOp,
        right: &Expr,
        right_ty: &Type,
        span: Span,
    ) -> Type {
        if !is_tensor_operator(op) && !is_mask_operator(op) {
            self.record_error(TypeError::InvalidBinaryOperator {
                op: op.to_string(),
                left: left_ty.clone(),
                right: right_ty.clone(),
                span,
            });
            return Type::Unknown;
        }
        // A scalar broadcasts beside a tensor: a number beside one with arithmetic, a `bool`
        // beside a mask under `&`, `|`, `^`, `==` and `!=`.
        let scalar_fits = |checker: &Self, ty: &Type| match ty.is_bool() {
            true => is_mask_logic(op) || matches!(op, BinaryOp::Equal | BinaryOp::NotEqual),
            false => checker.is_arithmetic(ty),
        };
        let (Some(lhs), Some(rhs)) = (
            classify(left_ty, scalar_fits(self, left_ty)),
            classify(right_ty, scalar_fits(self, right_ty)),
        ) else {
            self.record_error(TypeError::InvalidBinaryOperator {
                op: op.to_string(),
                left: left_ty.clone(),
                right: right_ty.clone(),
                span,
            });
            return Type::Unknown;
        };

        let Some(result) = self.join_operands(&lhs, op, &rhs, left_ty, right_ty, span) else {
            return Type::Unknown;
        };

        // The move is recorded only once the operands are known to combine: a rejected
        // operator leaves the bindings usable, so the one diagnostic is the shape error
        // rather than a use-after-move cascade behind it.
        // Whether the right operand was already invalid on the way in. A move that
        // predates this expression was reported where the operand was read, so only a
        // move this expression itself performs is news below.
        let right_moved_on_entry = self.place_moved_at(right).is_some();

        if matches!(lhs, Operand::Tensor { owned: true, .. }) {
            self.record_move(left);
        }
        if matches!(rhs, Operand::Tensor { owned: true, .. }) {
            // Both operands are type-checked before either move is recorded, so the
            // right one was read while a binding the left has since moved out of still
            // looked owned. `a + a` would otherwise pass the checker and hand codegen
            // two owners of one buffer, which frees it twice. The compound form applies
            // the same rule to `w += w`.
            if !right_moved_on_entry && let Some((name, moved_at)) = self.place_moved_at(right) {
                self.record_error(TypeError::UseOfMovedValue {
                    name,
                    span: right.span(),
                    moved_at,
                });
                return Type::Unknown;
            }
            self.record_move(right);
        }
        result
    }

    /// The result type of two classified operands, or `None` once a diagnostic has been
    /// recorded for them.
    fn join_operands(
        &mut self,
        lhs: &Operand,
        op: BinaryOp,
        rhs: &Operand,
        left_ty: &Type,
        right_ty: &Type,
        span: Span,
    ) -> Option<Type> {
        // `@` is the one tensor operator that is not element-wise, so it joins its
        // operands by contraction rather than by the broadcast rule below.
        let (element, shape) = if matches!(op, BinaryOp::MatMul) {
            self.matmul_shape(lhs, rhs, left_ty, right_ty, span)?
        } else {
            self.broadcast_operands(lhs, rhs, op, left_ty, right_ty, span)?
        };

        // A comparison or a mask operator answers one `bool` per element. An ordering needs
        // the operands' arithmetic, equality holds between two masks too, and `&`, `|`, `^`
        // join masks only.
        if is_mask_operator(op) {
            let admitted = match op {
                BinaryOp::Equal | BinaryOp::NotEqual => {
                    element == Type::Bool || self.is_arithmetic(&element)
                }
                _ if op.is_comparison() => self.is_arithmetic(&element),
                _ => element == Type::Bool,
            };
            if !admitted {
                self.record_error(TypeError::TensorMaskOperand {
                    op: op.to_string(),
                    element,
                    span,
                });
                return None;
            }
            return Some(Type::Tensor {
                element: Box::new(Type::Bool),
                shape,
            });
        }
        let result = Type::Tensor {
            element: Box::new(element.clone()),
            shape,
        };
        // The element carries the arithmetic: `bool` has none. A half-precision element
        // does, although its scalar does not: the scalar restriction stops at tensor ops.
        if !self.is_arithmetic(&element) {
            self.record_error(TypeError::TensorElementNotArithmetic {
                op: op.to_string(),
                element,
                span,
            });
            return None;
        }
        Some(result)
    }

    /// The contracted shape of `[.., M, K] @ [.., K, N]`, or `None` once a diagnostic has
    /// been recorded for the operands.
    ///
    /// The two trailing axes of each operand are the matrix, which neither broadcasts nor
    /// stretches: the inner axis is contracted away. The axes in front are batch axes and
    /// broadcast. A scalar operand has nothing to contract and a rank-1 operand no inner
    /// axis to name: both are the shape error rather than a silently different operation.
    fn matmul_shape(
        &mut self,
        lhs: &Operand,
        rhs: &Operand,
        left_ty: &Type,
        right_ty: &Type,
        span: Span,
    ) -> Option<(Type, Vec<TensorAxis>)> {
        let (
            Operand::Tensor { element, shape, .. },
            Operand::Tensor {
                element: other_element,
                shape: other_shape,
                ..
            },
        ) = (lhs, rhs)
        else {
            self.record_error(TypeError::TensorMatMulMismatch {
                left: left_ty.clone(),
                right: right_ty.clone(),
                span,
            });
            return None;
        };
        // FP8 operands may mix the two formats: each is decoded and the product is `f32`.
        let fp8 = element.is_fp8() && other_element.is_fp8();
        if !fp8 && !element.is_compatible_with(other_element) {
            self.record_error(TypeError::Mismatch {
                expected: left_ty.clone(),
                found: right_ty.clone(),
                span,
            });
            return None;
        }
        let mismatch = |checker: &mut Self| {
            checker.record_error(TypeError::TensorMatMulMismatch {
                left: left_ty.clone(),
                right: right_ty.clone(),
                span,
            });
            None
        };
        // A splice may stand for batch axes, which align the same way whatever it binds,
        // but not for a matrix axis: which axis is the matrix would change per instance.
        for (operand, ty) in [(shape, left_ty), (other_shape, right_ty)] {
            if operand
                .iter()
                .rev()
                .take(2)
                .any(|axis| matches!(axis.extent, ArrayLen::Splice(_)))
            {
                self.reject_splice(operand, "`@`", ty, span);
                return None;
            }
        }
        let (Some((left_batch, [rows, inner])), Some((right_batch, [contracted, columns]))) = (
            shape.split_last_chunk::<2>(),
            other_shape.split_last_chunk::<2>(),
        ) else {
            return mismatch(self);
        };
        // A shape parameter counts as equal to itself, which is what makes the `K` of
        // `matmul<M, N, K>` check once at the declaration rather than per instantiation.
        // A dynamic contracted axis joins only the same name.
        if !inner.extent.aligns_with(&contracted.extent) || !inner.names_agree_with(contracted) {
            if inner.extent.is_dynamic() || contracted.extent.is_dynamic() {
                self.record_error(TypeError::TensorDynamicAxisMismatch {
                    op: "`@`".to_string(),
                    left: left_ty.clone(),
                    right: right_ty.clone(),
                    left_axis: inner.extent.to_string(),
                    right_axis: contracted.extent.to_string(),
                    span,
                });
                return None;
            }
            return mismatch(self);
        }
        // The batch axes broadcast as an element-wise operator's whole shapes do.
        let Some(mut result) = broadcast_shapes(left_batch, right_batch) else {
            if dynamic_conflict(left_batch, right_batch).is_some() {
                self.record_axis_join_failure(
                    "`@`",
                    (left_ty, left_batch),
                    (right_ty, right_batch),
                    span,
                );
                return None;
            }
            return mismatch(self);
        };
        result.extend([rows.clone(), columns.clone()]);
        Some((if fp8 { Type::F32 } else { element.clone() }, result))
    }

    /// The element type and broadcast-joined shape of an element-wise operator's
    /// operands, or `None` once a diagnostic has been recorded for them.
    fn broadcast_operands(
        &mut self,
        lhs: &Operand,
        rhs: &Operand,
        op: BinaryOp,
        left_ty: &Type,
        right_ty: &Type,
        span: Span,
    ) -> Option<(Type, Vec<TensorAxis>)> {
        let parts = match (lhs, rhs) {
            (
                Operand::Tensor { element, shape, .. },
                Operand::Tensor {
                    element: other_element,
                    shape: other_shape,
                    ..
                },
            ) => {
                if !element.is_compatible_with(other_element) {
                    self.record_error(TypeError::Mismatch {
                        expected: left_ty.clone(),
                        found: right_ty.clone(),
                        span,
                    });
                    return None;
                }
                let Some(joined) = broadcast_shapes(shape, other_shape) else {
                    self.record_axis_join_failure(
                        &op.to_string(),
                        (left_ty, shape),
                        (right_ty, other_shape),
                        span,
                    );
                    return None;
                };
                (element.clone(), joined)
            }
            (Operand::Tensor { element, shape, .. }, Operand::Scalar(scalar))
            | (Operand::Scalar(scalar), Operand::Tensor { element, shape, .. }) => {
                // A scalar is broadcast, not converted: the language has no implicit numeric
                // conversion, so the scalar already carries the element's own type.
                if !element.is_compatible_with(scalar) {
                    self.record_error(TypeError::Mismatch {
                        expected: left_ty.clone(),
                        found: right_ty.clone(),
                        span,
                    });
                    return None;
                }
                (element.clone(), shape.clone())
            }
            // Two scalars never reach here: the caller routes to this rule only when an
            // operand is a tensor.
            (Operand::Scalar(_), Operand::Scalar(_)) => return None,
        };

        Some(parts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis(extent: usize) -> TensorAxis {
        TensorAxis {
            name: None,
            extent: ArrayLen::Fixed(extent),
        }
    }

    fn named(name: &str, extent: usize) -> TensorAxis {
        TensorAxis {
            name: Some(name.to_string()),
            extent: ArrayLen::Fixed(extent),
        }
    }

    fn extents(shape: &[TensorAxis]) -> Vec<ArrayLen> {
        shape.iter().map(|a| a.extent.clone()).collect()
    }

    #[test]
    fn equal_shapes_join_to_themselves() {
        let shape = vec![axis(2), axis(3)];
        let joined = broadcast_shapes(&shape, &shape).expect("equal shapes broadcast");
        assert_eq!(extents(&joined), extents(&shape));
    }

    #[test]
    fn a_size_one_axis_stretches() {
        let joined = broadcast_shapes(&[axis(1), axis(3)], &[axis(2), axis(3)])
            .expect("a size-1 axis stretches");
        assert_eq!(
            extents(&joined),
            vec![ArrayLen::Fixed(2), ArrayLen::Fixed(3)]
        );
    }

    #[test]
    fn a_lower_rank_operand_supplies_the_innermost_axes() {
        let joined =
            broadcast_shapes(&[axis(2), axis(3)], &[axis(3)]).expect("a rank-1 operand aligns");
        assert_eq!(
            extents(&joined),
            vec![ArrayLen::Fixed(2), ArrayLen::Fixed(3)]
        );
    }

    #[test]
    fn a_rank_zero_operand_broadcasts_like_a_scalar() {
        let joined = broadcast_shapes(&[axis(2), axis(3)], &[]).expect("rank 0 broadcasts");
        assert_eq!(
            extents(&joined),
            vec![ArrayLen::Fixed(2), ArrayLen::Fixed(3)]
        );
    }

    #[test]
    fn an_extent_neither_equal_nor_one_does_not_broadcast() {
        assert!(broadcast_shapes(&[axis(2)], &[axis(3)]).is_none());
    }

    #[test]
    fn a_symbolic_extent_is_stretched_into_but_never_stretched() {
        let n = TensorAxis {
            name: None,
            extent: ArrayLen::Param("N".to_string()),
        };
        assert!(broadcast_shapes(std::slice::from_ref(&n), std::slice::from_ref(&n)).is_some());
        let stretched_into =
            broadcast_shapes(std::slice::from_ref(&n), &[axis(1)]).expect("a literal 1 stretches");
        assert_eq!(stretched_into[0].extent, ArrayLen::Param("N".to_string()));
        assert!(broadcast_shapes(std::slice::from_ref(&n), &[axis(3)]).is_none());
    }

    #[test]
    fn a_stretched_axis_contributes_no_name() {
        let joined = broadcast_shapes(&[named("batch", 1)], &[named("width", 4)])
            .expect("a size-1 axis stretches");
        assert_eq!(joined[0].name.as_deref(), Some("width"));
    }

    #[test]
    fn walked_axes_with_disagreeing_names_do_not_broadcast() {
        assert!(broadcast_shapes(&[named("height", 4)], &[named("width", 4)]).is_none());
    }
}
