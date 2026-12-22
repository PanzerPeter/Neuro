// The mask methods: `.any()`, `.all()`, `.count()` and `.select(a, b)` on a `bool` tensor and
// `.is_nan()` on a float tensor, plus the diagnostic a mask gets where a condition is read.
//
// Reached from the builtin-method arm of `check_call_expr` and from the condition checks of
// `if`, `while` and match guards. The element-wise comparisons and the mask operators
// themselves are binary operators, checked with the broadcast rule in `tensor_broadcast.rs`.
//
// The reductions and `.is_nan()` read their receiver, as every reduction and math method
// does. `.select` takes its three operands as an operator takes its two: an owned tensor is
// consumed and a borrowed one read.

use super::TypeChecker;
use super::tensor_broadcast::broadcast_shapes;
use crate::errors::TypeError;
use crate::types::{TensorAxis, Type};
use ast_types::Expr;
use shared_types::Span;

pub(crate) const ANY_METHOD: &str = "any";
pub(crate) const ALL_METHOD: &str = "all";
pub(crate) const COUNT_METHOD: &str = "count";
pub(crate) const SELECT_METHOD: &str = "select";

/// Whether `method` reduces a mask: `.any()`, `.all()` or `.count()`.
pub(crate) fn is_mask_reduction(method: &str) -> bool {
    matches!(method, ANY_METHOD | ALL_METHOD | COUNT_METHOD)
}

impl TypeChecker {
    /// `.any()` and `.all()` answer a `bool`, `.count()` the number of `true` elements as a
    /// `u64`. An empty mask has an answer for each (`false`, `true`, `0`), so no run is refused
    /// as empty the way `.max()`'s is.
    pub(crate) fn check_mask_reduction(&mut self, method: &str, args: &[Expr], span: Span) -> Type {
        self.check_call_args(args, &[], span);
        match method {
            COUNT_METHOD => Type::U64,
            _ => Type::Bool,
        }
    }

    /// `mask.select(on_true, on_false)`: a tensor of the two values' element type over the
    /// broadcast of all three shapes. A value is a tensor or a scalar, and the two share an
    /// element type, as two operands of an operator do. A bare literal takes its element
    /// type from the other value, as a scalar beside a tensor does.
    pub(crate) fn check_mask_select(
        &mut self,
        mask: (&Expr, &Type, &[TensorAxis]),
        args: &[Expr],
        span: Span,
    ) -> Type {
        let (object, mask_ty, mask_shape) = mask;
        let [on_true, on_false] = args else {
            self.record_error(TypeError::ArgumentCountMismatch {
                expected: 2,
                found: args.len(),
                span,
            });
            return Type::Unknown;
        };
        let first_expectation = self.scalar_broadcast_expectation(on_false);
        let mut first = self
            .check_call_operand(on_true, first_expectation.as_ref())
            .unwrap_or(Type::Unknown)
            .auto_deref();
        let second_expectation =
            Self::tensor_element_expectation(&first).unwrap_or_else(|| first.clone());
        let second = self
            .check_call_operand(on_false, Some(&second_expectation))
            .unwrap_or(Type::Unknown)
            .auto_deref();
        if first_expectation.is_none()
            && super::expressions::is_bare_literal(on_true)
            && let Some(element) = Self::tensor_element_expectation(&second)
        {
            first = self
                .check_expr(on_true, Some(&element))
                .unwrap_or(Type::Unknown);
        }
        if matches!(first, Type::Unknown) || matches!(second, Type::Unknown) {
            return Type::Unknown;
        }

        let element_of = |ty: &Type| match ty.referent() {
            Type::Tensor { element, .. } => (**element).clone(),
            _ => ty.clone(),
        };
        let element = element_of(&first);
        let scalar = |checker: &Self, ty: &Type| ty.is_bool() || checker.is_arithmetic(ty);
        if !scalar(self, &element) {
            self.record_error(TypeError::TensorSelectValue {
                found: first,
                span: on_true.span(),
            });
            return Type::Unknown;
        }
        if !element.is_compatible_with(&element_of(&second)) {
            self.record_error(TypeError::Mismatch {
                expected: first,
                found: second,
                span: on_false.span(),
            });
            return Type::Unknown;
        }

        let mut shape = mask_shape.to_vec();
        for value in [&first, &second] {
            let Type::Tensor { shape: own, .. } = value.referent() else {
                continue;
            };
            let Some(joined) = broadcast_shapes(&shape, own) else {
                let joined_ty = Type::Tensor {
                    element: Box::new(Type::Bool),
                    shape: shape.clone(),
                };
                self.record_axis_join_failure(
                    "`.select`",
                    (&joined_ty, &shape),
                    (value, own),
                    span,
                );
                return Type::Unknown;
            };
            shape = joined;
        }

        self.consume_operands(&[(object, mask_ty), (on_true, &first), (on_false, &second)]);
        Type::Tensor {
            element: Box::new(element),
            shape,
        }
    }

    /// Record the move of every owned tensor among `operands`, in order. Each is read before
    /// any is moved, so a binding written twice (`m.select(a, a)`) is caught here: the second
    /// read is of a value the first has since moved.
    fn consume_operands(&mut self, operands: &[(&Expr, &Type)]) {
        let moved_on_entry: Vec<bool> = operands
            .iter()
            .map(|(expr, _)| self.place_moved_at(expr).is_some())
            .collect();
        for ((expr, ty), moved) in operands.iter().zip(moved_on_entry) {
            if !matches!(ty, Type::Tensor { .. }) {
                continue;
            }
            if !moved && let Some((name, moved_at)) = self.place_moved_at(expr) {
                self.record_error(TypeError::UseOfMovedValue {
                    name,
                    span: expr.span(),
                    moved_at,
                });
                return;
            }
            self.record_move(expr);
        }
    }

    /// Report a condition of type `found`, which is not a `bool`. A mask gets the reduction
    /// that makes it one named, since `if a == b` on two tensors reads as whole-value
    /// equality and is not.
    pub(crate) fn report_condition_type(&mut self, found: Type, span: Span) {
        let mask =
            matches!(found.referent(), Type::Tensor { element, .. } if **element == Type::Bool);
        self.record_error(match mask {
            true => TypeError::TensorMaskCondition { found, span },
            false => TypeError::Mismatch {
                expected: Type::Bool,
                found,
                span,
            },
        });
    }
}
