//! Indexing a tensor by a tensor of indices: `t.gather(ids, axis:)`.
//!
//! Reached from the method-call arm of `lower_expr`. The indices are a value and lowered as
//! one; the axis may be a dimension NAME, so it is read as syntax, as a join's is. The call
//! becomes a [`HirExprKind::TensorGather`], whose indices `mlir-backend` checks element by
//! element where it reads them.

use ast_types::Expr;
use neuro_hir::{AxisNames, HirExpr, HirExprKind, HirType};
use shared_types::Span;

use crate::tensor_reduce::INDEX_AXIS_MAX;
use crate::tensor_sort::resolve_axis;
use crate::{Lowerer, LoweringError, instance_check, malformed};

pub(crate) const GATHER_METHOD: &str = "gather";

impl Lowerer {
    /// Lower `receiver.gather(ids, axis:)`: the receiver's shape with `axis` replaced by the
    /// whole shape of `ids`, the names following the extents.
    pub(crate) fn lower_gather(
        &mut self,
        receiver: HirExpr,
        args: &[Expr],
        span: Span,
    ) -> Result<HirExpr, LoweringError> {
        let HirType::Tensor {
            element,
            shape,
            names,
        } = receiver.ty.referent().clone()
        else {
            return Err(malformed(
                "`.gather` reached lowering on a non-tensor receiver".to_string(),
            ));
        };
        let Some(ids) = args.first() else {
            return Err(malformed(
                "`.gather` reached lowering without its indices".to_string(),
            ));
        };
        let indices = self.lower_expr(ids, None)?;
        let HirType::Tensor {
            shape: index_shape,
            names: index_names,
            ..
        } = indices.ty.referent().clone()
        else {
            return Err(malformed(
                "`.gather` reached lowering with indices that are no tensor".to_string(),
            ));
        };
        // Written without `axis:`, a gather picks along the leading axis.
        let axis = match args.get(1) {
            Some(entry) => resolve_axis(shape.len(), &names, Some(entry), GATHER_METHOD)?,
            None => 0,
        };
        // The checker measures a concrete axis; one sized by an extent parameter is measured
        // here, at its instance, and a dynamic one where the call runs.
        if shape[axis].is_some_and(|extent| extent > INDEX_AXIS_MAX) {
            return Err(instance_check(
                "`.gather` takes `i32` indices, and the axis it indexes is longer than \
                 2147483647 elements at this instance"
                    .to_string(),
                span,
            ));
        }
        let mut outer_names = names.0;
        outer_names.resize(shape.len(), None);
        let mut inner_names = index_names.0;
        inner_names.resize(index_shape.len(), None);
        let ty = HirType::Tensor {
            element,
            shape: splice(&shape, &index_shape, axis),
            names: AxisNames(splice(&outer_names, &inner_names, axis)),
        };
        let kind = HirExprKind::TensorGather {
            object: Box::new(receiver),
            indices: Box::new(indices),
            axis,
        };
        Ok(HirExpr::new(kind, ty, span))
    }
}

/// `outer` with its entry at `axis` replaced by every entry of `inner`.
fn splice<T: Clone>(outer: &[T], inner: &[T], axis: usize) -> Vec<T> {
    let mut result = outer[..axis].to_vec();
    result.extend_from_slice(inner);
    result.extend_from_slice(&outer[axis + 1..]);
    result
}

#[cfg(test)]
mod tests {
    use super::splice;

    #[test]
    fn the_indices_shape_takes_the_place_of_the_gathered_axis() {
        assert_eq!(splice(&[1, 2, 3], &[7, 8], 1), vec![1, 7, 8, 3]);
        assert_eq!(splice(&[1, 2], &[], 0), vec![2]);
        assert_eq!(splice(&[1, 2], &[9], 1), vec![1, 9]);
    }
}
