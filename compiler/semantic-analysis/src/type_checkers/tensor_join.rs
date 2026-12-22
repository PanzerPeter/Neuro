// Joining and splitting tensors: `Tensor::concat(parts, axis:)`, `Tensor::stack(parts, axis:)`
// and `tensor.split_at(axis:, at:)`.
//
// Reached from the `Tensor::` associated-call arm of `check_call_expr` and from the
// builtin-method arm. The arguments that decide the result's shape are read as syntax, the way
// a reduction's axis is: an `axis:` may be a dimension NAME no value scope declares, and `at:`
// is a constant expression, as a `.reshape` entry is.
//
// A join READS its parts: it allocates its own result, so a tensor written as a part stays
// usable and a borrowed one is accepted. A split takes its receiver as a shape cast does,
// consuming an owned one and reading a borrowed one.

use super::TypeChecker;
use super::tensor_shape::{CONST_FOLD_DEPTH, const_integer, declared_names};
use crate::errors::TypeError;
use crate::types::{ArrayLen, ExtentExpr, TensorAxis, Type};
use ast_types::{Expr, GenericArg};
use shared_types::{Identifier, Span};

pub(crate) const CONCAT_FUNCTION: &str = "concat";
pub(crate) const STACK_FUNCTION: &str = "stack";
pub(crate) const SPLIT_AT_METHOD: &str = "split_at";

/// Whether `function` names one of the two joins.
pub(crate) fn is_join_function(function: &str) -> bool {
    matches!(function, CONCAT_FUNCTION | STACK_FUNCTION)
}

impl TypeChecker {
    /// Type-check `Tensor::concat(parts, axis:)` or `Tensor::stack(parts, axis:)` and return the
    /// tensor it builds.
    pub(crate) fn check_tensor_join(
        &mut self,
        function: &Identifier,
        type_args: &[GenericArg],
        args: &[Expr],
        span: Span,
    ) -> Type {
        let name = format!("`Tensor::{}`", function.name);
        let new_axis = function.name == STACK_FUNCTION;
        let invalid = |reason: &str, span: Span| TypeError::TensorJoinInvalid {
            function: name.clone(),
            reason: reason.to_string(),
            span,
        };
        if !type_args.is_empty() {
            self.record_error(invalid(
                "takes its element type and shape from its parts, so it is written without a turbofish",
                span,
            ));
        }
        let Some((Expr::ArrayLiteral { elements, .. }, rest)) = args.split_first() else {
            for arg in args {
                self.check_expr(arg, None);
            }
            self.record_error(invalid(
                "takes its parts as an array literal of tensors, e.g. `Tensor::concat([a, b], axis: 0)`",
                args.first().map_or(span, Expr::span),
            ));
            return Type::Unknown;
        };
        let types: Vec<Type> = elements
            .iter()
            .map(|part| self.check_call_operand(part, None).unwrap_or(Type::Unknown))
            .collect();
        let Some(axis_arg) = rest.first().filter(|_| rest.len() == 1) else {
            self.record_error(TypeError::ArgumentCountMismatch {
                expected: 2,
                found: args.len(),
                span,
            });
            return Type::Unknown;
        };
        if elements.is_empty() {
            self.record_error(invalid(
                "joins at least one tensor; an empty list has no element type or shape",
                span,
            ));
            return Type::Unknown;
        }
        if types.iter().any(|ty| matches!(ty, Type::Unknown)) {
            return Type::Unknown;
        }

        let mut element: Option<Type> = None;
        let mut shapes: Vec<Vec<TensorAxis>> = Vec::with_capacity(types.len());
        for (part, ty) in elements.iter().zip(&types) {
            let Type::Tensor {
                element: part_element,
                shape,
            } = ty.referent()
            else {
                self.record_error(invalid(
                    &format!("joins tensors, and this part is `{ty}`"),
                    part.span(),
                ));
                return Type::Unknown;
            };
            if self.reject_splice(shape, &name, ty.referent(), part.span()) {
                return Type::Unknown;
            }
            match &element {
                None => element = Some((**part_element).clone()),
                Some(first) if first != &**part_element => {
                    self.record_error(invalid(
                        &format!(
                            "joins tensors of one element type; this part's is `{part_element}` and the first part's `{first}`"
                        ),
                        part.span(),
                    ));
                    return Type::Unknown;
                }
                Some(_) => {}
            }
            if let Some(first) = shapes.first()
                && first.len() != shape.len()
            {
                self.record_error(invalid(
                    &format!(
                        "joins tensors of one rank; this part has rank {} and the first part rank {}",
                        shape.len(),
                        first.len()
                    ),
                    part.span(),
                ));
                return Type::Unknown;
            }
            shapes.push(shape.clone());
        }
        let (Some(element), Some(first)) = (element, shapes.first()) else {
            return Type::Unknown;
        };
        let rank = first.len();
        let result_rank = if new_axis { rank + 1 } else { rank };
        let names_from = match new_axis {
            true => None,
            false => Some(first.as_slice()),
        };
        let Some(axis) = self.join_axis(names_from, result_rank, axis_arg, &name) else {
            return Type::Unknown;
        };

        // Every axis but a concat's joined one has one extent in every part, and a name where
        // more than one part writes one.
        let mut result: Vec<TensorAxis> = first.clone();
        for (part, shape) in elements.iter().zip(&shapes).skip(1) {
            for (position, (axis_of_part, axis_of_result)) in
                shape.iter().zip(result.iter_mut()).enumerate()
            {
                let joined = !new_axis && position == axis;
                if !joined && !axis_of_part.extent.aligns_with(&axis_of_result.extent) {
                    let hint = match axis_of_part.extent == ArrayLen::Dynamic(None) {
                        true => {
                            "; a `?` axis agrees with nothing, so write `?B` in both or narrow with `.as_shape`"
                        }
                        false => "",
                    };
                    let rule = match new_axis {
                        true => "of one shape",
                        false => "whose axes agree except the joined one",
                    };
                    self.record_error(invalid(
                        &format!(
                            "joins tensors {rule}; axis {position} is `{}` in this part and `{}` in the first{hint}",
                            axis_of_part.extent, axis_of_result.extent
                        ),
                        part.span(),
                    ));
                    return Type::Unknown;
                }
                if !axis_of_part.names_agree_with(axis_of_result) {
                    self.record_error(invalid(
                        &format!(
                            "joins tensors whose axes carry the same names; axis {position} is `{}` in this part and `{}` in the first",
                            axis_of_part, axis_of_result
                        ),
                        part.span(),
                    ));
                    return Type::Unknown;
                }
                if axis_of_result.name.is_none() {
                    axis_of_result.name.clone_from(&axis_of_part.name);
                }
            }
        }
        if new_axis {
            result.insert(
                axis,
                TensorAxis {
                    name: None,
                    extent: ArrayLen::Fixed(shapes.len()),
                },
            );
        } else {
            // The joined extent is the parts' added up, written over extent parameters where
            // they are some, and dynamic when any part is.
            let sum = shapes
                .iter()
                .try_fold(ExtentExpr::constant(0), |sum, shape| {
                    sum.checked_add(&shape[axis].extent.extent()?).ok()
                })
                .and_then(ArrayLen::from_extent);
            result[axis].extent = sum.unwrap_or(ArrayLen::Dynamic(None));
        }
        Type::Tensor {
            element: Box::new(element),
            shape: result,
        }
    }

    /// Type-check `recv.split_at(axis:, at:)` and return the pair of halves: the first `at`
    /// positions along `axis`, and the rest.
    pub(crate) fn check_split_at(
        &mut self,
        recv: &Type,
        object: &Expr,
        args: &[Expr],
        span: Span,
    ) -> Type {
        let Type::Tensor { element, shape } = recv.referent() else {
            return Type::Unknown;
        };
        let (element, shape) = (element.clone(), shape.clone());
        let name = format!("`.{SPLIT_AT_METHOD}`");
        let [axis_arg, at_arg] = args else {
            self.record_error(TypeError::ArgumentCountMismatch {
                expected: 2,
                found: args.len(),
                span,
            });
            return Type::Unknown;
        };
        if self.reject_splice(&shape, &name, recv.referent(), span) {
            return Type::Unknown;
        }
        let Some(axis) = self.join_axis(Some(&shape), shape.len(), axis_arg, &name) else {
            return Type::Unknown;
        };
        let Some(at) = self.reshape_extent(at_arg, CONST_FOLD_DEPTH) else {
            self.record_error(TypeError::TensorJoinArgNotConstant {
                function: name,
                label: "at".to_string(),
                example: "at: 64".to_string(),
                span: at_arg.span(),
            });
            return Type::Unknown;
        };
        let extent = shape[axis].extent.clone();
        let out_of_range = || TypeError::TensorSplitOutOfRange {
            at: at.to_string(),
            extent: extent.to_string(),
            span,
        };
        let Some(head) = ArrayLen::from_extent(at.clone()) else {
            self.record_error(out_of_range());
            return Type::Unknown;
        };
        // On a dynamic axis the second half is dynamic and `at` is checked at run time. A
        // static one leaves `extent - at`, refused here when it is a negative constant and at
        // the instance when it is symbolic and comes out negative there.
        let tail = match extent.extent() {
            None => ArrayLen::Dynamic(None),
            Some(total) => {
                let Some(tail) = total.checked_sub(&at).ok().and_then(ArrayLen::from_extent) else {
                    self.record_error(out_of_range());
                    return Type::Unknown;
                };
                tail
            }
        };
        if !matches!(recv, Type::Reference { .. }) {
            self.record_move(object);
        }
        let half = |extent: ArrayLen| {
            let mut halved = shape.clone();
            halved[axis] = shape[axis].with_extent(extent);
            Type::Tensor {
                element: element.clone(),
                shape: halved,
            }
        };
        Type::Tuple(vec![half(head), half(tail)])
    }

    /// The axis an `axis:` argument names: a dimension name of `names` (a stack's axis is a
    /// position in its result, so it passes none), or an index, negative counting from the end,
    /// of an axis among `rank`.
    pub(super) fn join_axis(
        &mut self,
        names: Option<&[TensorAxis]>,
        rank: usize,
        entry: &Expr,
        function: &str,
    ) -> Option<usize> {
        if let Expr::Identifier(ident) = entry {
            let Some(shape) = names else {
                self.record_error(TypeError::TensorJoinInvalid {
                    function: function.to_string(),
                    reason: "takes `axis:` as a position in its result, where the new axis has no name; write it as an integer, e.g. `axis: 0`".to_string(),
                    span: entry.span(),
                });
                return None;
            };
            let found = shape
                .iter()
                .position(|axis| axis.name.as_deref() == Some(ident.name.as_str()));
            if found.is_none() {
                self.record_error(TypeError::UnknownTensorAxisName {
                    name: ident.name.clone(),
                    declared: declared_names(shape),
                    span: entry.span(),
                });
            }
            return found;
        }
        let Some(value) = const_integer(entry) else {
            self.record_error(TypeError::TensorJoinArgNotConstant {
                function: function.to_string(),
                label: "axis".to_string(),
                example: "axis: 0".to_string(),
                span: entry.span(),
            });
            return None;
        };
        let signed_rank = i128::try_from(rank).ok()?;
        let resolved = if value < 0 {
            value + signed_rank
        } else {
            value
        };
        let axis = usize::try_from(resolved).ok().filter(|axis| *axis < rank);
        if axis.is_none() {
            self.record_error(TypeError::TensorAxisOutOfRange {
                axis: value.unsigned_abs() as usize,
                rank,
                span: entry.span(),
            });
        }
        axis
    }
}
