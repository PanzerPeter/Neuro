// `.gather` as one `linalg.generic` over the result, on the host and on a GPU.
//
// The result's axes are the object's with the gathered axis replaced by the indices' axes, so
// each result position names one index (its coordinates on the inserted axes) and the object
// position to read (the other coordinates around that index). The body reads the index,
// checks it against the gathered axis's extent through the status word (`crate::guards`), and
// reads the object only when it lies inside: an index past the end, or a negative one, which
// is a huge `index` once sign-extended, reads nothing and yields the destination's own
// element, which the caller's panic discards.

use crate::{
    errors::MlirError,
    guards::Lowering,
    lower::map_type,
    tensor_arithmetic::{
        Extent, Generic, OperandAxes, build_expression, dim_of, dynamic_sizes, empty_tensor,
        indexing_maps, iterator_types, tensor_parts,
    },
    tensor_layout::linalg_index,
    tensor_reduce::{append, apply, yield_value},
    tensor_sort::scf_yield,
};

use melior::{
    Context,
    dialect::{
        arith::{self, CmpiPredicate},
        scf,
    },
    ir::{
        Block, BlockLike, Location, Region, RegionLike, Type, Value, operation::OperationBuilder,
    },
};
use neuro_hir::{HirExpr, HirExprKind, HirType};

/// Lower `gather`, a `TensorGather`, into a fresh tensor of its type.
pub(crate) fn build_gather<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    gather: &HirExpr,
    scope: &[(String, Value<'c, 'a>)],
    lowering: &Lowering<'c, 'a>,
) -> Result<Option<Value<'c, 'a>>, MlirError> {
    let HirExprKind::TensorGather {
        object,
        indices,
        axis,
    } = &gather.kind
    else {
        return Ok(None);
    };
    let axis = *axis;
    let (Some((element, result_shape)), Some((_, object_shape)), Some((index, index_shape))) = (
        tensor_parts(&gather.ty),
        tensor_parts(&object.ty),
        tensor_parts(&indices.ty),
    ) else {
        return Ok(None);
    };
    let (rank, inserted) = (result_shape.len(), index_shape.len());
    if *index != HirType::I32
        || axis >= object_shape.len()
        || rank + 1 != object_shape.len() + inserted
    {
        return Ok(None);
    }
    let Some(table) = build_expression(context, location, block, object, scope, lowering)? else {
        return Ok(None);
    };
    let Some(ids) = build_expression(context, location, block, indices, scope, lowering)? else {
        return Ok(None);
    };

    // Each result axis is walked by the operand it came from, at its own position there.
    let source = |dimension: usize| match dimension {
        dimension if dimension < axis => (table, dimension),
        dimension if dimension < axis + inserted => (ids, dimension - axis),
        dimension => (table, dimension + 1 - inserted),
    };
    let mut extents = Vec::with_capacity(rank);
    for (dimension, extent) in result_shape.iter().enumerate() {
        extents.push(match extent {
            Some(extent) => Extent::Static(*extent),
            None => {
                let (operand, position) = source(dimension);
                Extent::Dynamic(dim_of(context, location, block, operand, position)?)
            }
        });
    }
    let bound = match object_shape[axis] {
        Some(extent) => Extent::Static(extent),
        None => Extent::Dynamic(dim_of(context, location, block, table, axis)?),
    }
    .index(context, location, block)?;

    let tensor_type = map_type(context, &gather.ty)?;
    let element_type = map_type(context, element)?;
    let index_type = map_type(context, index)?;
    let empty = append(
        block,
        empty_tensor(location, tensor_type, &dynamic_sizes(&extents))?,
    )?;

    let body = Block::new(&[(element_type, location)]);
    let mut coordinates = Vec::with_capacity(rank);
    for dimension in 0..rank {
        coordinates.push(append(&body, linalg_index(context, location, dimension)?)?);
    }
    let id = extract(
        location,
        &body,
        ids,
        &coordinates[axis..axis + inserted],
        index_type,
    )?;
    let position = append(&body, arith::index_cast(id, Type::index(context), location))?;
    let outside = append(
        &body,
        arith::cmpi(context, CmpiPredicate::Uge, position, bound, location),
    )?;
    let outside = lowering.index_check(&body, outside, gather.span.start)?;

    let skip = Block::new(&[]);
    scf_yield(&skip, location, &[body.argument(0)?.into()])?;
    let take = Block::new(&[]);
    let mut at: Vec<Value> = coordinates[..axis].to_vec();
    at.push(position);
    at.extend_from_slice(&coordinates[axis + inserted..]);
    let value = extract(location, &take, table, &at, element_type)?;
    scf_yield(&take, location, &[value])?;
    let skip_region = Region::new();
    skip_region.append_block(skip);
    let take_region = Region::new();
    take_region.append_block(take);
    let value = append(
        &body,
        scf::r#if(outside, &[element_type], skip_region, take_region, location),
    )?;
    yield_value(&body, location, value)?;

    let own: OperandAxes = Some((0..rank).map(Some).collect());
    Ok(Some(apply(
        context,
        location,
        block,
        Generic {
            inputs: &[],
            destination: empty,
            indexing_maps: indexing_maps(context, rank, &[&own])?,
            iterators: iterator_types(context, rank, 0)?,
        },
        tensor_type,
        body,
    )?))
}

/// `tensor.extract` of `tensor`'s element `at`, of type `ty`, appended to `block`.
fn extract<'c, 'b>(
    location: Location<'c>,
    block: &'b Block<'c>,
    tensor: Value<'c, '_>,
    at: &[Value<'c, '_>],
    ty: Type<'c>,
) -> Result<Value<'c, 'b>, MlirError> {
    let mut operands = vec![tensor];
    operands.extend_from_slice(at);
    append(
        block,
        OperationBuilder::new("tensor.extract", location)
            .add_operands(&operands)
            .add_results(&[ty])
            .build()?,
    )
}

#[cfg(test)]
mod tests {
    use crate::bridge::tests::{
        assert_launches_on_gpu, assert_lowered, mlir_of, operand, outlined, tensor_of,
    };
    use neuro_hir::{HirExpr, HirExprKind, HirType};
    use shared_types::Span;

    fn gather(
        object: (&str, &HirType),
        indices: (&str, &HirType),
        axis: usize,
        result: &HirType,
    ) -> HirExpr {
        HirExpr::new(
            HirExprKind::TensorGather {
                object: Box::new(operand(object.0, object.1)),
                indices: Box::new(operand(indices.0, indices.1)),
                axis,
            },
            result.clone(),
            Span::new(0, 1),
        )
    }

    /// `table.gather(ids)` over a `[5, 3]` table and `[2, 4]` indices: one generic whose body
    /// reads an index, checks it, and reads the row only when it lies inside.
    #[test]
    fn a_gather_reads_checks_and_picks_in_one_generic() {
        let table = tensor_of(HirType::F32, vec![Some(5), Some(3)]);
        let ids = tensor_of(HirType::I32, vec![Some(2), Some(4)]);
        let result = tensor_of(HirType::F32, vec![Some(2), Some(4), Some(3)]);
        let body = gather(("t", &table), ("i", &ids), 0, &result);
        let program = outlined(&[("t", table), ("i", ids)], body, result);
        let mlir = mlir_of(&program);
        assert!(
            mlir.contains("linalg.generic")
                && mlir.contains("memref.atomic_rmw")
                && mlir.contains("scf.if"),
            "{mlir}"
        );
        assert_lowered(&program);
        assert_launches_on_gpu(&program);
    }

    /// Along a dynamic middle axis with dynamic indices: the bound is read off the table and
    /// the inserted axis off the indices.
    #[test]
    fn a_dynamic_gather_reads_its_extents_off_both_operands() {
        let table = tensor_of(HirType::Bool, vec![Some(2), None, Some(3)]);
        let ids = tensor_of(HirType::I32, vec![None]);
        let result = tensor_of(HirType::Bool, vec![Some(2), None, Some(3)]);
        let body = gather(("t", &table), ("i", &ids), 1, &result);
        let program = outlined(&[("t", table), ("i", ids)], body, result);
        let mlir = mlir_of(&program);
        assert!(mlir.contains("tensor.dim"), "{mlir}");
        assert_lowered(&program);
    }
}
