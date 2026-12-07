// Matrix products: `@` as a contracting `linalg.generic` over the batch, row, column and
// contracted axes, with the destination zeroed first and integer bodies checked.

use super::{
    BROADCAST_EXTENT, ELEMENTWISE_BODY_ARGUMENTS, Generic, OperandAxes, arithmetic,
    build_expression, cast_elements, dynamic_sizes, empty_tensor, fill_block, generic_op,
    half_precision, indexing_maps, iterator_types, result_extents, tensor_parts, widen_operand,
    with_element,
};
use crate::{
    errors::MlirError,
    guards::{At, Element, Lowering, Side},
    lower::map_type,
    schedule,
    tensor_mma::{Product, build_product},
};
use ast_types::BinaryOp;
use melior::{
    Context,
    dialect::arith,
    ir::{
        Attribute, Block, BlockLike, Location, Region, RegionLike, Type, Value,
        attribute::{FloatAttribute, IntegerAttribute},
        operation::OperationBuilder,
    },
};
use neuro_hir::{HirExpr, HirExprKind, HirType};

/// Lower `a @ b` over two rank-2 tensors into the canonical `linalg` matrix product:
/// a `tensor.empty` destination, a `linalg.generic` that fills it with the element's
/// zero, and a second one that accumulates the product into it.
///
/// The fill is not optional. A reduction READS its destination at every point (that is
/// what makes it an accumulator) and `tensor.empty` is undefined memory, so the sum
/// would start from whatever the allocator last left there.
pub(super) fn build_matmul<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    expression: &HirExpr,
    scope: &[(String, Value<'c, 'a>)],
    lowering: &Lowering<'c, 'a>,
) -> Result<Option<Value<'c, 'a>>, MlirError> {
    let HirExprKind::Binary { left, right, .. } = &expression.kind else {
        return Ok(None);
    };
    let Some((narrow, result_shape)) = tensor_parts(&expression.ty) else {
        return Ok(None);
    };
    // A half-precision product accumulates in `f32` and is rounded once at the end, so
    // its operands are widened and the whole contraction runs as an `f32` one. An FP8 product
    // is an `f32` one already, over its operands decoded.
    let wide = HirType::F32;
    let half = half_precision(narrow);
    let element = if half { &wide } else { narrow };
    let Some(kind) = arithmetic(BinaryOp::MatMul, element) else {
        return Ok(None);
    };
    let Some(zero) = zero_attribute(context, element, map_type(context, element)?) else {
        return Ok(None);
    };
    let Some((left_axes, right_axes, contracted)) = contraction_axes(left, right, result_shape)
    else {
        return Ok(None);
    };
    let Some(lhs) = build_expression(context, location, block, left, scope, lowering)? else {
        return Ok(None);
    };
    let Some(rhs) = build_expression(context, location, block, right, scope, lowering)? else {
        return Ok(None);
    };
    if let Side::Device(units) = lowering.side
        && let (Some((left_element, left_shape)), Some((right_element, right_shape))) =
            (tensor_parts(&left.ty), tensor_parts(&right.ty))
        && let Some(formats) = units.admit(left_element, right_element)
    {
        let Some(extents) = result_extents(
            context,
            location,
            block,
            result_shape,
            &[(lhs, &left_axes), (rhs, &right_axes)],
        )?
        else {
            return Ok(None);
        };
        let product = Product {
            formats,
            shapes: [left_shape, right_shape, result_shape],
            axes: (&left_axes, &right_axes),
        };
        return build_product(
            context,
            location,
            block,
            (lhs, rhs),
            (
                &product,
                &dynamic_sizes(&extents),
                map_type(context, &expression.ty)?,
            ),
            &mut lowering.helpers(),
        )
        .map(Some);
    }
    let lhs = widen_operand(context, location, block, (lhs, &left.ty), element)?;
    let rhs = widen_operand(context, location, block, (rhs, &right.ty), element)?;
    let computed = with_element(&expression.ty, element);

    let tensor_type = map_type(context, &computed)?;
    let element_type = map_type(context, element)?;
    let rank = result_shape.len();

    // A dynamic result axis is read off whichever operand walks it. The contracted axis needs
    // no size: `linalg` takes its trip count from the operands, which carry it.
    let Some(extents) = result_extents(
        context,
        location,
        block,
        result_shape,
        &[(lhs, &left_axes), (rhs, &right_axes)],
    )?
    else {
        return Ok(None);
    };
    let empty = block
        .append_operation(empty_tensor(
            location,
            tensor_type,
            &dynamic_sizes(&extents),
        )?)
        .result(0)?
        .into();
    let identity = block
        .append_operation(arith::constant(context, zero, location))
        .result(0)?
        .into();
    let fill_body = Region::new();
    fill_body.append_block(fill_block(location, element_type)?);
    let destination_axes: OperandAxes = Some((0..rank).map(Some).collect());
    let filled = block
        .append_operation(generic_op(
            context,
            location,
            Generic {
                inputs: &[identity],
                destination: empty,
                indexing_maps: indexing_maps(context, rank, &[&None, &destination_axes])?,
                iterators: iterator_types(context, rank, 0)?,
            },
            tensor_type,
            fill_body,
        )?)
        .result(0)?
        .into();

    // The index space is the result's axes, then the contracted one.
    let contraction_rank = rank + 1;
    let accumulator_axes = destination_axes;
    let checks = lowering.checks();
    let body = Region::new();
    body.append_block(contraction_block(
        location,
        element_type,
        lowering,
        kind,
        expression.span.start,
    )?);
    let mut contraction = generic_op(
        context,
        location,
        Generic {
            inputs: &[lhs, rhs],
            destination: filled,
            indexing_maps: indexing_maps(
                context,
                contraction_rank,
                &[&left_axes, &right_axes, &accumulator_axes],
            )?,
            iterators: iterator_types(context, contraction_rank, 1)?,
        },
        tensor_type,
        body,
    )?;
    // The schedule's blocks divide static extents, so a dynamic contraction keeps the naive nest.
    if let Some(extents) = static_loops(result_shape.iter().chain([&contracted]))
        && lowering.checks() == checks
    {
        schedule::tag(
            context,
            &mut contraction,
            lowering.side,
            (&extents, rank),
            element,
        );
    }

    let product = block.append_operation(contraction).result(0)?.into();
    match half {
        true => {
            cast_elements(context, location, block, product, (element, &expression.ty)).map(Some)
        }
        false => Ok(Some(product)),
    }
}

/// How each operand of a `[.., M, K] @ [.., K, N] -> [.., M, N]` is read over the index space
/// `(batch.., row, column, contracted)`, and the contracted extent (`None` when it is dynamic).
/// `None` where the shapes are not that product: an operand below rank 2, the contracted axes
/// disagreeing, or a batch axis that neither matches nor stretches. A `?` axis matches only the
/// same `?` axis, which the frontend has already required.
///
/// The frontend has already checked this. It is re-derived here rather than imported from a
/// sibling stage.
pub(super) fn contraction_axes(
    left: &HirExpr,
    right: &HirExpr,
    result: &[Option<usize>],
) -> Option<(OperandAxes, OperandAxes, Option<usize>)> {
    let (_, left_shape) = tensor_parts(&left.ty)?;
    let (_, right_shape) = tensor_parts(&right.ty)?;
    let (result_batch, [rows, columns]) = result.split_last_chunk::<2>()?;
    let (left_batch, [left_rows, inner]) = left_shape.split_last_chunk::<2>()?;
    let (right_batch, [contracted, right_columns]) = right_shape.split_last_chunk::<2>()?;
    if left_rows != rows || right_columns != columns || inner != contracted {
        return None;
    }
    let batch = result_batch.len();
    // A batch axis is walked where its extent is the result's and read at `0` where it is
    // stretched; a lower-rank operand's batch axes are the innermost ones.
    let batch_axes = |shape: &[Option<usize>]| {
        let offset = batch.checked_sub(shape.len())?;
        shape
            .iter()
            .enumerate()
            .map(|(axis, extent)| match extent {
                matched if *matched == result_batch[offset + axis] => Some(Some(offset + axis)),
                Some(BROADCAST_EXTENT) => Some(None),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
    };
    let (row, column, reduced) = (batch, batch + 1, batch + 2);
    let mut left_axes = batch_axes(left_batch)?;
    left_axes.extend([Some(row), Some(reduced)]);
    let mut right_axes = batch_axes(right_batch)?;
    right_axes.extend([Some(reduced), Some(column)]);
    Some((Some(left_axes), Some(right_axes), *contracted))
}

/// The static extents of `extents`, or `None` as soon as one is dynamic.
pub(super) fn static_loops<'a>(
    extents: impl Iterator<Item = &'a Option<usize>>,
) -> Option<Vec<u64>> {
    extents
        .map(|extent| extent.map(|extent| extent as u64))
        .collect()
}

/// The additive identity of `element`, as the attribute an `arith.constant` carries.
/// `None` for an element the language gives no arithmetic, which is the same set
/// `arithmetic` refuses.
pub(super) fn zero_attribute<'c>(
    context: &'c Context,
    element: &HirType,
    element_type: Type<'c>,
) -> Option<Attribute<'c>> {
    match element {
        HirType::F16 | HirType::BF16 | HirType::F32 | HirType::F64 => {
            Some(FloatAttribute::new(context, element_type, 0.0).into())
        }
        HirType::I8
        | HirType::I16
        | HirType::I32
        | HirType::I64
        | HirType::U8
        | HirType::U16
        | HirType::U32
        | HirType::U64 => Some(IntegerAttribute::new(element_type, 0).into()),
        _ => None,
    }
}

/// The matrix-product body: multiply the two operand elements and add the product to
/// the accumulator the destination already carries, each with the host's checks.
pub(super) fn contraction_block<'c>(
    location: Location<'c>,
    element: Type<'c>,
    lowering: &Lowering<'c, '_>,
    kind: Element,
    offset: usize,
) -> Result<Block<'c>, MlirError> {
    let block = Block::new(&[(element, location); ELEMENTWISE_BODY_ARGUMENTS]);
    let at = At {
        offset,
        position: None,
    };
    let lowered = |op, operands| {
        lowering
            .arith(&block, op, kind, operands, at)?
            .ok_or(MlirError::ModuleVerificationFailed)
    };
    let product = lowered(
        BinaryOp::Multiply,
        (block.argument(0)?.into(), block.argument(1)?.into()),
    )?;
    let summed = lowered(BinaryOp::Add, (block.argument(2)?.into(), product))?;

    block.append_operation(
        OperationBuilder::new("linalg.yield", location)
            .add_operands(&[summed])
            .build()?,
    );

    Ok(block)
}
