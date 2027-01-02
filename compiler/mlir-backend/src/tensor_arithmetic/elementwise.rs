// Element-wise operators: `a OP b` over two tensors, or a tensor and a scalar constant.

use ast_types::BinaryOp;
use melior::Context;
use melior::dialect::arith;
use melior::ir::attribute::{FloatAttribute, IntegerAttribute};
use melior::ir::operation::OperationBuilder;
use melior::ir::{Attribute, Block, BlockLike, Location, Region, RegionLike, Type, Value};
use neuro_hir::{HirExpr, HirExprKind, HirType};
use shared_types::Literal;

use crate::errors::MlirError;
use crate::guards::{At, Element, Lowering};
use crate::lower::map_type;

use super::{
    ELEMENTWISE_BODY_ARGUMENTS, Extent, Generic, arithmetic, broadcast_axes, build_expression,
    dynamic_sizes, empty_tensor, generic_op, indexing_maps, iterator_types, result_extents,
    row_major, tensor_parts,
};

/// A scalar constant of an `f32`, `f64`, integer or `bool` type, the operand a scalar broadcast
/// reads.
/// A half-precision one is left to the LLVM backend, which rounds it as a scalar's own value.
pub(super) fn scalar_constant<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    literal: &Literal,
    ty: &HirType,
) -> Result<Option<Value<'c, 'a>>, MlirError> {
    let element_type = map_type(context, ty)?;
    let attribute: Attribute<'c> = match (literal, ty) {
        (Literal::Float(value, _), HirType::F32 | HirType::F64) => {
            FloatAttribute::new(context, element_type, *value).into()
        }
        (Literal::Integer(value, _), HirType::F32 | HirType::F64) => {
            FloatAttribute::new(context, element_type, *value as f64).into()
        }
        (Literal::Boolean(value), HirType::Bool) => {
            IntegerAttribute::new(element_type, i64::from(*value)).into()
        }
        // The low 64 bits are the constant's two's-complement pattern at every width,
        // `u64` values past `i64::MAX` included.
        (
            Literal::Integer(value, _),
            HirType::I8
            | HirType::I16
            | HirType::I32
            | HirType::I64
            | HirType::U8
            | HirType::U16
            | HirType::U32
            | HirType::U64,
        ) => IntegerAttribute::new(element_type, *value as i64).into(),
        _ => return Ok(None),
    };
    Ok(Some(
        block
            .append_operation(arith::constant(context, attribute, location))
            .result(0)?
            .into(),
    ))
}

/// Lower `a OP b` over two tensors into `tensor.empty` plus a `linalg.generic`.
pub(super) fn build_elementwise<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    expression: &HirExpr,
    scope: &[(String, Value<'c, 'a>)],
    lowering: &Lowering<'c, 'a>,
) -> Result<Option<Value<'c, 'a>>, MlirError> {
    let HirExprKind::Binary { op, left, right } = &expression.kind else {
        return Ok(None);
    };
    let Some((element, result_shape)) = tensor_parts(&expression.ty) else {
        return Ok(None);
    };
    let Some(kind) = arithmetic(*op, element) else {
        return Ok(None);
    };
    let Some(axes) = [&left.ty, &right.ty]
        .into_iter()
        .map(|operand| broadcast_axes(operand, element, result_shape))
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let Some(lhs) = build_expression(context, location, block, left, scope, lowering)? else {
        return Ok(None);
    };
    let Some(rhs) = build_expression(context, location, block, right, scope, lowering)? else {
        return Ok(None);
    };
    let Some(extents) = result_extents(
        context,
        location,
        block,
        result_shape,
        &[(lhs, &axes[0]), (rhs, &axes[1])],
    )?
    else {
        return Ok(None);
    };

    let tensor_type = map_type(context, &expression.ty)?;
    let element_type = map_type(context, element)?;
    let rank = result_shape.len();

    let destination = block
        .append_operation(empty_tensor(
            location,
            tensor_type,
            &dynamic_sizes(&extents),
        )?)
        .result(0)?
        .into();

    // The destination walks every result axis in order; that identity map is what
    // makes the operation element-wise rather than a gather.
    let destination_axes = Some((0..rank).map(Some).collect());
    let body = Region::new();
    body.append_block(scalar_body(
        context,
        location,
        (element_type, &extents),
        lowering,
        (*op, kind),
        expression.span.start,
    )?);
    let generic = generic_op(
        context,
        location,
        Generic {
            inputs: &[lhs, rhs],
            destination,
            indexing_maps: indexing_maps(context, rank, &[&axes[0], &axes[1], &destination_axes])?,
            iterators: iterator_types(context, rank, 0)?,
        },
        tensor_type,
        body,
    )?;

    Ok(Some(block.append_operation(generic).result(0)?.into()))
}

/// The `linalg.generic` body: apply `op` to the two input elements and yield it.
fn scalar_body<'c>(
    context: &'c Context,
    location: Location<'c>,
    (element, extents): (Type<'c>, &[Extent<'c, '_>]),
    lowering: &Lowering<'c, '_>,
    (op, kind): (BinaryOp, Element),
    offset: usize,
) -> Result<Block<'c>, MlirError> {
    // The region takes one argument per operand, so the third is whatever the
    // destination already holds. An element-wise write overwrites it unread.
    let block = Block::new(&[(element, location); ELEMENTWISE_BODY_ARGUMENTS]);

    // A division's two checks report different diagnostics, so which element failed first
    // decides which one the host gives.
    let position = match (op, kind) {
        (BinaryOp::Divide | BinaryOp::Modulo, Element::Signed(_) | Element::Unsigned(_)) => {
            Some(row_major(context, location, &block, extents)?)
        }
        _ => None,
    };
    let operands = (block.argument(0)?.into(), block.argument(1)?.into());
    let value = lowering
        .arith(&block, op, kind, operands, At { offset, position })?
        .ok_or(MlirError::ModuleVerificationFailed)?;

    block.append_operation(
        OperationBuilder::new("linalg.yield", location)
            .add_operands(&[value])
            .build()?,
    );

    Ok(block)
}
