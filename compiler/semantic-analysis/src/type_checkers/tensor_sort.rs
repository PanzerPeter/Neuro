// The order-based selections `.sort()`, `.argsort()`, and `.topk()` on a tensor.
//
// Reached from the builtin-method arm of `check_call_expr`. All three order one axis of
// the receiver and differ only in what they hand back: the reordered elements, the
// ordering itself, or the leading `k` of both. The argument list arrives in declaration
// order (`axis` then `descending`, or `k` then `axis`) because the argument-binding
// pass fills an omitted one from the default the specification gives. An all-positional
// call is the exception: binding leaves it as written, so its count is checked here.
//
// Every argument is read as syntax rather than as a value, the way a reduction's axis is:
// an axis may be a dimension NAME that no value scope declares, and `k` and `descending`
// decide the result's shape and the comparator the backend emits, both of which are
// settled before any element exists.
//
// The receiver is READ, not consumed: the result is a fresh allocation, so ordering a
// weight must not move it out of whatever owns it.

use super::TypeChecker;
use super::tensor_reduce::INDEX_AXIS_MAX;
use super::tensor_shape::{const_integer, declared_names};
use crate::errors::TypeError;
use crate::types::{ArrayLen, TensorAxis, Type};
use ast_types::Expr;
use shared_types::{Literal, Span};

pub(crate) const SORT_METHOD: &str = "sort";
pub(crate) const ARGSORT_METHOD: &str = "argsort";
pub(crate) const TOPK_METHOD: &str = "topk";

/// The element type of the index tensors `.argsort` and `.topk` produce, which the
/// language spells `Tensor<i32, ...>`.
pub(crate) const INDEX_ELEMENT: Type = Type::I32;

/// Whether `method` names one of the three order-based selections.
pub(crate) fn is_sort_method(method: &str) -> bool {
    matches!(method, SORT_METHOD | ARGSORT_METHOD | TOPK_METHOD)
}

impl TypeChecker {
    /// Type-check one selection and return the type it produces: the receiver's own type
    /// for `.sort`, an index tensor of the same shape for `.argsort`, and a pair of
    /// tensors whose sorted axis is `k` long for `.topk`.
    pub(crate) fn check_tensor_sort(
        &mut self,
        element: &Type,
        shape: &[TensorAxis],
        method: &str,
        args: &[Expr],
        call_span: Span,
    ) -> Type {
        if !self.is_arithmetic(element) {
            self.record_error(TypeError::TensorSortElementType {
                method: method.to_string(),
                element: element.clone(),
                span: call_span,
            });
            return Type::Unknown;
        }
        // An extent parameter, a splice or a dynamic axis has no number here: an empty
        // sorted axis and `k` past its extent are then checked at the instance or at run
        // time, and only a concrete extent is checked now.
        if shape.is_empty() {
            self.record_error(TypeError::TensorSortRankZero {
                method: method.to_string(),
                span: call_span,
            });
            return Type::Unknown;
        }

        if method == TOPK_METHOD {
            return self.check_topk(element, shape, args, call_span);
        }
        // An all-positional call is left unbound, so a surplus reaches here uncounted.
        if args.len() > 2 {
            self.record_error(TypeError::ArgumentCountMismatch {
                expected: 2,
                found: args.len(),
                span: call_span,
            });
            return Type::Unknown;
        }
        let Some(axis) = self.sort_axis(shape, args.first(), method, call_span) else {
            return Type::Unknown;
        };
        if !self.sorted_axis_is_populated(shape, axis, method, call_span) {
            return Type::Unknown;
        }
        if args.len() > 1 && self.const_bool(&args[1], method).is_none() {
            return Type::Unknown;
        }
        if method == ARGSORT_METHOD {
            if !self.positions_reach(shape, axis, method, call_span) {
                return Type::Unknown;
            }
            return Type::Tensor {
                element: Box::new(INDEX_ELEMENT),
                shape: shape.to_vec(),
            };
        }
        Type::Tensor {
            element: Box::new(element.clone()),
            shape: shape.to_vec(),
        }
    }

    /// `.topk(k:, axis:)`: the leading `k` of the ordering, as a values tensor and an
    /// index tensor paired in a tuple.
    fn check_topk(
        &mut self,
        element: &Type,
        shape: &[TensorAxis],
        args: &[Expr],
        call_span: Span,
    ) -> Type {
        let Some(k) = self.const_index(args.first(), call_span) else {
            return Type::Unknown;
        };
        let Some(axis) = self.sort_axis(shape, args.get(1), TOPK_METHOD, call_span) else {
            return Type::Unknown;
        };
        if k == 0 {
            self.record_error(TypeError::TensorTopKZero { span: call_span });
            return Type::Unknown;
        }
        if !self.positions_reach(shape, axis, TOPK_METHOD, call_span) {
            return Type::Unknown;
        }
        // A dynamic axis's extent is a run-time number, so `k` past it is the run-time
        // index check's to report.
        if let ArrayLen::Fixed(extent) = shape[axis].extent
            && k > extent
        {
            self.record_error(TypeError::TensorTopKOutOfRange {
                k,
                extent,
                span: call_span,
            });
            return Type::Unknown;
        }
        // The selected axis is `k` long rather than what the receiver declared, so a name
        // it carried no longer describes it and is dropped: `[batch, classes]` topped at
        // 5 is `[batch, 5]`, not five `classes`.
        let mut selected = shape.to_vec();
        selected[axis] = TensorAxis {
            name: None,
            extent: ArrayLen::Fixed(k),
        };
        Type::Tuple(vec![
            Type::Tensor {
                element: Box::new(element.clone()),
                shape: selected.clone(),
            },
            Type::Tensor {
                element: Box::new(INDEX_ELEMENT),
                shape: selected,
            },
        ])
    }

    /// Refuse an index result along an axis longer than an `i32` position reaches, as
    /// `.argmax` does. A dynamic or symbolic axis is measured where its extent is known: at
    /// run time, or at the instance.
    fn positions_reach(
        &mut self,
        shape: &[TensorAxis],
        axis: usize,
        method: &str,
        span: Span,
    ) -> bool {
        let ArrayLen::Fixed(extent) = shape[axis].extent else {
            return true;
        };
        let extent = extent as u64;
        if extent <= INDEX_AXIS_MAX {
            return true;
        }
        self.record_error(TypeError::TensorIndexAxisTooLong {
            method: method.to_string(),
            extent,
            span,
        });
        false
    }

    /// Reject a selection over an empty axis. There is no ordering of no elements, and
    /// reporting it here keeps the backend's walk free of a zero-length special case.
    fn sorted_axis_is_populated(
        &mut self,
        shape: &[TensorAxis],
        axis: usize,
        method: &str,
        span: Span,
    ) -> bool {
        if shape[axis].extent != ArrayLen::Fixed(0) {
            return true;
        }
        self.record_error(TypeError::TensorSortEmpty {
            method: method.to_string(),
            span,
        });
        false
    }

    /// The receiver axis an `axis:` argument names: a dimension name, a non-negative
    /// index, or a negative index counting from the end, which is how the language spells the
    /// last axis.
    fn sort_axis(
        &mut self,
        shape: &[TensorAxis],
        entry: Option<&Expr>,
        method: &str,
        call_span: Span,
    ) -> Option<usize> {
        let Some(entry) = entry else {
            // The last axis, which is `axis: -1`, and around a splice the same rule.
            let last = shape.len() - 1;
            return self
                .axis_clear_of_splice(shape, -1, last, method, call_span)
                .then_some(last);
        };
        if let Expr::Identifier(ident) = entry {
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
            self.record_error(TypeError::TensorSortArgNotConstant {
                method: method.to_string(),
                label: "axis".to_string(),
                example: "axis: 0".to_string(),
                span: entry.span(),
            });
            return None;
        };
        let rank = i128::try_from(shape.len()).ok()?;
        let resolved = if value < 0 { value + rank } else { value };
        let axis = usize::try_from(resolved).ok().filter(|a| *a < shape.len());
        let Some(found) = axis else {
            self.record_error(TypeError::TensorAxisOutOfRange {
                axis: value.unsigned_abs() as usize,
                rank: shape.len(),
                span: call_span,
            });
            return None;
        };
        self.axis_clear_of_splice(shape, value, found, method, entry.span())
            .then_some(found)
    }

    /// A non-negative constant count written as an argument, which `k:` has to be: the
    /// result's shape is built from it.
    fn const_index(&mut self, entry: Option<&Expr>, call_span: Span) -> Option<usize> {
        let span = entry.map(Expr::span).unwrap_or(call_span);
        let value = entry
            .and_then(const_integer)
            .and_then(|v| usize::try_from(v).ok());
        if value.is_none() {
            self.record_error(TypeError::TensorSortArgNotConstant {
                method: TOPK_METHOD.to_string(),
                label: "k".to_string(),
                example: "k: 5".to_string(),
                span,
            });
        }
        value
    }

    /// The value of a `descending:` argument, which has to be a `true`/`false` literal:
    /// the backend picks one comparator for the whole call.
    fn const_bool(&mut self, entry: &Expr, method: &str) -> Option<bool> {
        let value = const_boolean(entry);
        if value.is_none() {
            self.record_error(TypeError::TensorSortArgNotConstant {
                method: method.to_string(),
                label: "descending".to_string(),
                example: "descending: true".to_string(),
                span: entry.span(),
            });
        }
        value
    }
}

/// The value of a boolean constant expression written as an argument.
pub(crate) fn const_boolean(expr: &Expr) -> Option<bool> {
    match expr {
        Expr::Literal(Literal::Boolean(value), _) => Some(*value),
        Expr::Paren(inner, _) => const_boolean(inner),
        _ => None,
    }
}
