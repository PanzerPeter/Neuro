// Indexing a tensor by a tensor of indices: `t.gather(ids, axis:)`.
//
// Reached from the builtin-method arm of `check_call_expr`. The argument-binding pass hands a
// labelled call over as `[ids, axis]`; an all-positional `t.gather(ids)` arrives as written,
// along the leading axis. The axis is read as syntax, as a join's is: it may be a dimension
// NAME no value scope declares.
//
// A gather READS both its receiver and its indices: it allocates its own result, so neither
// is moved and a borrow of either is accepted. Whether each index lies inside the axis is a
// run-time question, answered where the element is read.

use super::TypeChecker;
use super::tensor_reduce::INDEX_AXIS_MAX;
use super::tensor_sort::INDEX_ELEMENT;
use crate::errors::TypeError;
use crate::types::{ArrayLen, TensorAxis, Type};
use ast_types::Expr;
use shared_types::Span;

pub(crate) const GATHER_METHOD: &str = "gather";

impl TypeChecker {
    /// Type-check `recv.gather(ids, axis:)` and return the tensor it builds: the receiver's
    /// shape with the gathered axis replaced by the whole shape of `ids`.
    pub(crate) fn check_gather(&mut self, recv: &Type, args: &[Expr], span: Span) -> Type {
        let Type::Tensor { element, shape } = recv.referent() else {
            return Type::Unknown;
        };
        let (element, shape) = (element.clone(), shape.clone());
        let (ids, axis_arg) = match args {
            [ids] => (ids, None),
            [ids, axis] => (ids, Some(axis)),
            _ => {
                for arg in args {
                    self.check_expr(arg, None);
                }
                self.record_error(TypeError::ArgumentCountMismatch {
                    expected: 2,
                    found: args.len(),
                    span,
                });
                return Type::Unknown;
            }
        };
        let ids_ty = self.check_call_operand(ids, None).unwrap_or(Type::Unknown);
        if matches!(ids_ty, Type::Unknown) {
            return Type::Unknown;
        }
        let invalid = |reason: String, span: Span| TypeError::TensorGatherInvalid { reason, span };
        let Type::Tensor {
            element: index_element,
            shape: index_shape,
        } = ids_ty.referent()
        else {
            self.record_error(invalid(
                format!(
                    "takes a `Tensor<{INDEX_ELEMENT}, ...>` of indices, and this is `{ids_ty}`; one position is read by indexing, e.g. `t[i]`"
                ),
                ids.span(),
            ));
            return Type::Unknown;
        };
        if **index_element != INDEX_ELEMENT {
            self.record_error(invalid(
                format!(
                    "takes `{INDEX_ELEMENT}` indices, and this tensor holds `{index_element}`; convert it with `.cast::<{INDEX_ELEMENT}>()`"
                ),
                ids.span(),
            ));
            return Type::Unknown;
        }
        let index_shape = index_shape.clone();
        let name = format!("`.{GATHER_METHOD}`");
        if self.reject_splice(&shape, &name, recv.referent(), span)
            || self.reject_splice(&index_shape, &name, ids_ty.referent(), ids.span())
        {
            return Type::Unknown;
        }
        let axis = match axis_arg {
            Some(entry) => self.join_axis(Some(&shape), shape.len(), entry, &name),
            None if shape.is_empty() => {
                self.record_error(TypeError::TensorAxisOutOfRange {
                    axis: 0,
                    rank: 0,
                    span,
                });
                None
            }
            None => Some(0),
        };
        let Some(axis) = axis else {
            return Type::Unknown;
        };
        // A dynamic or symbolic axis is measured where its extent is known: at run time, or at
        // the instance.
        if let ArrayLen::Fixed(extent) = shape[axis].extent
            && extent as u64 > INDEX_AXIS_MAX
        {
            self.record_error(invalid(
                format!(
                    "takes `{INDEX_ELEMENT}` indices, which reach {INDEX_AXIS_MAX}, and the axis it indexes holds {extent} elements"
                ),
                span,
            ));
            return Type::Unknown;
        }

        let mut result: Vec<TensorAxis> = shape[..axis].to_vec();
        result.extend(index_shape);
        result.extend_from_slice(&shape[axis + 1..]);
        for (position, axis_of_result) in result.iter().enumerate() {
            let Some(axis_name) = &axis_of_result.name else {
                continue;
            };
            if result[..position]
                .iter()
                .any(|earlier| earlier.name.as_ref() == Some(axis_name))
            {
                self.record_error(invalid(
                    format!(
                        "gives its result the receiver's axis names around the indices' names, and both name an axis `{axis_name}`; a shape names each axis once"
                    ),
                    span,
                ));
                return Type::Unknown;
            }
        }
        Type::Tensor {
            element,
            shape: result,
        }
    }
}
