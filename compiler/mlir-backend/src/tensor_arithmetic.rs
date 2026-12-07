use crate::{
    errors::MlirError,
    guards::{At, Element, Guard, Lowering, MAX_SITES, Overflow, Side},
    lower::{dynamic_extent, map_type},
    schedule,
    tensor_apply::build_traversal,
    tensor_cast::{build_cast, convert},
    tensor_compound::build_compound,
    tensor_einsum::build_einsum,
    tensor_gather::build_gather,
    tensor_join::build_join,
    tensor_layout::{build_permute, build_slice, build_unit_reshape, linalg_index},
    tensor_mask::build_mask,
    tensor_math::build_math,
    tensor_mma::{Helper, Product, build_product},
    tensor_reduce::{append, build_reduce, index_constant},
    tensor_sort::build_sort,
};

use ast_types::{BinaryOp, UnaryOp};
use melior::{
    Context,
    dialect::{arith, func},
    ir::{
        Attribute, Block, BlockLike, Identifier, Location, Operation, Region, RegionLike, Type,
        TypeLike, Value, ValueLike,
        attribute::{DenseI32ArrayAttribute, FloatAttribute, IntegerAttribute},
        operation::OperationBuilder,
        r#type::RankedTensorType,
    },
};
use neuro_hir::{HirExpr, HirExprKind, HirFunction, HirMathOp, HirSortKind, HirStmt, HirType};
use shared_types::Literal;

/// How many region arguments `linalg.generic` passes an element-wise binary body:
/// one per operand, the destination's included.
const ELEMENTWISE_BODY_ARGUMENTS: usize = 3;

/// How many region arguments the zero-fill `linalg.generic` passes: the scalar it
/// writes, then the destination slot it writes over.
const FILL_BODY_ARGUMENTS: usize = 2;

/// The only extent that may be stretched across a larger result axis. Any other
/// mismatch is a shape error the frontend owns, not something to lower.
const BROADCAST_EXTENT: usize = 1;

/// Where a stretched axis reads: element `0`, at every point of the result axis
/// it covers. Written into the operand's affine map in place of a dimension.
const STRETCHED_INDEX: &str = "0";

/// How one operand is read at each point of the result's index space.
///
/// `None` is a scalar operand: it has no index space, so its affine map has no
/// results and `linalg.generic` hands the same value to every point. `Some(axes)`
/// is a tensor, one entry per axis of that operand: the result axis it walks, or
/// `None` where a size-1 extent is stretched and the operand is read at index 0.
pub(crate) type OperandAxes = Option<Vec<Option<usize>>>;

/// A built body: its region, its checks, and the tensor-core kernel functions it calls.
pub(crate) type Body<'c> = (Region<'c>, Vec<Guard>, Vec<Helper>);

/// Build the body region of a function whose statements are all tensor arithmetic.
///
/// `Ok(None)` is an ordinary answer rather than a failure: scalar code and any tensor
/// operation this path does not lower stay with the LLVM backend. A body it cannot
/// express leaves its function as the external declaration it already was, which is
/// why the caller treats `None` as "declare".
///
/// A body whose integer arithmetic carries checks comes back with them, in the order their
/// numbers count, and its block takes the status word they report through as its last
/// parameter.
pub(crate) fn build_body<'c>(
    context: &'c Context,
    location: Location<'c>,
    function: &HirFunction,
    (overflow, side): (Overflow, Side),
) -> Result<Option<Body<'c>>, MlirError> {
    // A compound assignment writes a buffer in place and a traversal calls back into the
    // LLVM backend's code, neither of which a GPU body can do: a device runs both as
    // per-thread launchers of its own.
    if let Side::Host(_) = side {
        if let Some((region, sites)) =
            build_compound(context, location, function, (overflow, side))?
        {
            return Ok(Some((region, sites, Vec::new())));
        }
        if let Some((region, sites)) = build_traversal(context, location, function)? {
            return Ok(Some((region, sites, Vec::new())));
        }
    }
    // Cheap filter first: a function that does not hand a tensor back (or `.topk`'s
    // pair of them) cannot be one of these, and every scalar function hits it.
    if !matches!(
        function.return_type,
        HirType::Tensor { .. } | HirType::Tuple(_)
    ) {
        return Ok(None);
    }

    let mut slots = Vec::with_capacity(function.params.len());
    for param in &function.params {
        slots.push((map_type(context, read_type(&param.ty))?, location));
    }

    let block = Block::new(&slots);

    let (built, sites, helpers) = {
        // Every tensor operation beyond the arithmetic this path was built for is lowered for
        // a GPU body only. On the host it stays the LLVM backend's.
        let lowering = Lowering::new(context, location, &block, (function.target, side), overflow);
        let mut scope: Vec<(String, Value<'c, '_>)> = Vec::with_capacity(function.params.len());
        for (index, param) in function.params.iter().enumerate() {
            scope.push((param.name.clone(), block.argument(index)?.into()));
        }
        let built = build_statements(
            context,
            location,
            &block,
            &function.body,
            &mut scope,
            &lowering,
        )?;
        let (sites, helpers) = lowering.into_parts();
        (built, sites, helpers)
    };

    // A check's site number has a fixed width (`MAX_SITES`), so a body with more checks
    // stays with the LLVM backend.
    if !built || sites.len() > MAX_SITES {
        return Ok(None);
    }

    let region = Region::new();
    region.append_block(block);

    Ok(Some((region, sites, helpers)))
}

/// A tensor's element type and its shape, `None` for every other type. A shared
/// borrow of a tensor answers for the tensor, since reading is all an operand does.
pub(crate) fn tensor_parts(ty: &HirType) -> Option<(&HirType, &[Option<usize>])> {
    match read_type(ty) {
        HirType::Tensor { element, shape, .. } => Some((element.as_ref(), shape.as_slice())),
        _ => None,
    }
}

/// The type a body reads through `ty`: the tensor itself for a borrowed tensor, `ty`
/// otherwise. An operand behind `&mut` (`w * w` with `w: &mut Tensor`) is only read; the one
/// body that writes through a `&mut` is a compound assignment's, which reads its target's
/// type for itself.
pub(crate) fn read_type(ty: &HirType) -> &HirType {
    match ty {
        HirType::Reference { inner, .. } if matches!(**inner, HirType::Tensor { .. }) => inner,
        _ => ty,
    }
}

/// Append the statements to `block`, reporting whether all of them were expressible.
fn build_statements<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    statements: &[HirStmt],
    scope: &mut Vec<(String, Value<'c, 'a>)>,
    lowering: &Lowering<'c, 'a>,
) -> Result<bool, MlirError> {
    let Some((last, leading)) = statements.split_last() else {
        return Ok(false);
    };

    for statement in leading {
        let HirStmt::VarDecl {
            name,
            init: Some(init),
            ..
        } = statement
        else {
            return Ok(false);
        };
        let Some(value) = build_expression(context, location, block, init, scope, lowering)? else {
            return Ok(false);
        };
        scope.push((name.clone(), value));
    }

    // The body must end in a value: a `return` or a tail expression. A function
    // that falls off its end has nothing to hand back.
    let (HirStmt::Return {
        value: Some(value), ..
    }
    | HirStmt::Expr(value)) = last
    else {
        return Ok(false);
    };
    // `.topk` hands back two tensors, its values and its indices, as two results.
    let results = match &value.kind {
        HirExprKind::TensorSort {
            kind: HirSortKind::TopK(_),
            ..
        } => build_sort(context, location, block, value, scope, lowering)?,
        _ => build_expression(context, location, block, value, scope, lowering)?
            .map(|result| vec![result]),
    };
    let Some(results) = results else {
        return Ok(false);
    };
    // Handing an argument back unchanged is no arithmetic. Through this path it
    // would also cost a copy into a fresh buffer, where the LLVM backend returns
    // the handle it was given.
    for index in 0..block.argument_count() {
        if results.contains(&Value::from(block.argument(index)?)) {
            return Ok(false);
        }
    }
    block.append_operation(func::r#return(&results, location));

    Ok(true)
}

/// Lower one expression, yielding the SSA value it produces. A body for a GPU `target`
/// also lowers the reductions, the sorts, elementwise math, slices, permutations and
/// `einsum`.
pub(crate) fn build_expression<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    expression: &HirExpr,
    scope: &[(String, Value<'c, 'a>)],
    lowering: &Lowering<'c, 'a>,
) -> Result<Option<Value<'c, 'a>>, MlirError> {
    match &expression.kind {
        // Searched from the back so a shadowing binding wins over the one it hides.
        HirExprKind::Variable(name) => Ok(scope
            .iter()
            .rev()
            .find(|(bound, _)| bound == name)
            .map(|(_, value)| *value)),
        // `&a + &b` reads the same elements `a + b` does; tensor values carry no
        // identity for a borrow to preserve.
        HirExprKind::Reference { operand, .. } => {
            build_expression(context, location, block, operand, scope, lowering)
        }
        HirExprKind::TensorReduce { .. } => build_reduce(
            context,
            location,
            block,
            expression,
            &expression.ty,
            scope,
            lowering,
        ),
        HirExprKind::TensorSort {
            kind: HirSortKind::Values | HirSortKind::Indices,
            ..
        } => Ok(
            build_sort(context, location, block, expression, scope, lowering)?
                .and_then(|results| results.into_iter().next()),
        ),
        // A whole-tensor reduction or a full contraction reaches a GPU body boxed in a
        // one-element tensor, since a body hands back buffers only.
        HirExprKind::TensorLiteral { elements } => match elements.as_slice() {
            [
                reduce @ HirExpr {
                    kind: HirExprKind::TensorReduce { axis: None, .. },
                    ..
                },
            ] => build_reduce(
                context,
                location,
                block,
                reduce,
                &expression.ty,
                scope,
                lowering,
            ),
            [
                einsum @ HirExpr {
                    kind: HirExprKind::TensorEinsum { .. },
                    ..
                },
            ] => build_einsum(
                context,
                location,
                block,
                einsum,
                &expression.ty,
                scope,
                lowering,
            ),
            _ => Ok(None),
        },
        HirExprKind::TensorEinsum { .. } => build_einsum(
            context,
            location,
            block,
            expression,
            &expression.ty,
            scope,
            lowering,
        ),
        HirExprKind::Math {
            op: HirMathOp::IsNan,
            ..
        }
        | HirExprKind::TensorSelect { .. }
        | HirExprKind::Unary {
            op: UnaryOp::BitNot,
            ..
        } => build_mask(context, location, block, expression, scope, lowering),
        HirExprKind::Math { .. } => {
            build_math(context, location, block, expression, scope, lowering)
        }
        HirExprKind::Cast { .. } => {
            build_cast(context, location, block, expression, scope, lowering)
        }
        HirExprKind::TensorIndex { .. } => {
            build_slice(context, location, block, expression, scope, lowering)
        }
        HirExprKind::TensorJoin { .. } => {
            build_join(context, location, block, expression, scope, lowering)
        }
        HirExprKind::TensorGather { .. } => {
            build_gather(context, location, block, expression, scope, lowering)
        }
        HirExprKind::TensorShapeCast {
            permutation: Some(_),
            ..
        } => build_permute(context, location, block, expression, scope, lowering),
        HirExprKind::TensorShapeCast { .. } => {
            build_unit_reshape(context, location, block, expression, scope, lowering)
        }
        // `@` contracts an axis instead of walking the result element for element, so it
        // is a different index space rather than a different body.
        HirExprKind::Binary {
            op: BinaryOp::MatMul,
            ..
        } => build_matmul(context, location, block, expression, scope, lowering),
        // A comparison or a mask operator answers a mask, whatever its operands hold.
        HirExprKind::Binary { op, .. }
            if op.is_comparison()
                || matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor) =>
        {
            build_mask(context, location, block, expression, scope, lowering)
        }
        HirExprKind::Binary { .. } => {
            build_elementwise(context, location, block, expression, scope, lowering)
        }
        // Host code reaches this path through the outliner, which passes a scalar constant
        // as a parameter, but a `@gpu` body is lowered whole: `a * 2.0` there must lower as
        // `a * s` does for a scalar parameter `s`.
        HirExprKind::Literal(literal) => {
            scalar_constant(context, location, block, literal, &expression.ty)
        }
        // `-1.0` is a negation over the literal's magnitude, folded the same way.
        HirExprKind::Unary {
            op: UnaryOp::Negate,
            operand,
        } => match &operand.kind {
            HirExprKind::Literal(Literal::Float(value, suffix)) => scalar_constant(
                context,
                location,
                block,
                &Literal::Float(-value, *suffix),
                &expression.ty,
            ),
            HirExprKind::Literal(Literal::Integer(value, suffix)) => scalar_constant(
                context,
                location,
                block,
                &Literal::Integer(-value, *suffix),
                &expression.ty,
            ),
            _ => Ok(None),
        },
        _ => Ok(None),
    }
}

/// A scalar constant of an `f32`, `f64`, integer or `bool` type, the operand a scalar broadcast
/// reads.
/// A half-precision one is left to the LLVM backend, which rounds it as a scalar's own value.
fn scalar_constant<'c, 'a>(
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
fn build_elementwise<'c, 'a>(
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

/// Lower `a @ b` over two rank-2 tensors into the canonical `linalg` matrix product:
/// a `tensor.empty` destination, a `linalg.generic` that fills it with the element's
/// zero, and a second one that accumulates the product into it.
///
/// The fill is not optional. A reduction READS its destination at every point (that is
/// what makes it an accumulator) and `tensor.empty` is undefined memory, so the sum
/// would start from whatever the allocator last left there.
fn build_matmul<'c, 'a>(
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

/// `operand`, a tensor of type `ty`, converted to `element` when it holds another type: a half
/// or FP8 operand of a contraction that computes in `f32`.
pub(crate) fn widen_operand<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    (operand, ty): (Value<'c, 'a>, &HirType),
    element: &HirType,
) -> Result<Value<'c, 'a>, MlirError> {
    match tensor_parts(ty) {
        Some((from, _)) if from != element => cast_elements(
            context,
            location,
            block,
            operand,
            (from, &with_element(ty, element)),
        ),
        _ => Ok(operand),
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
fn contraction_axes(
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
fn static_loops<'a>(extents: impl Iterator<Item = &'a Option<usize>>) -> Option<Vec<u64>> {
    extents
        .map(|extent| extent.map(|extent| extent as u64))
        .collect()
}

/// The additive identity of `element`, as the attribute an `arith.constant` carries.
/// `None` for an element the language gives no arithmetic, which is the same set
/// `arithmetic` refuses.
fn zero_attribute<'c>(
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

/// The zero-fill body: hand the scalar input straight through to the destination slot.
pub(crate) fn fill_block<'c>(
    location: Location<'c>,
    element: Type<'c>,
) -> Result<Block<'c>, MlirError> {
    let block = Block::new(&[(element, location); FILL_BODY_ARGUMENTS]);
    let value = block.argument(0)?.into();

    block.append_operation(
        OperationBuilder::new("linalg.yield", location)
            .add_operands(&[value])
            .build()?,
    );

    Ok(block)
}

/// The matrix-product body: multiply the two operand elements and add the product to
/// the accumulator the destination already carries, each with the host's checks.
fn contraction_block<'c>(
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

/// How an operand participates in a result of shape `result`, or `None` where it
/// cannot: a stretched extent other than 1, a rank above the result's, an extent
/// that cannot be proven equal to a `?`, or a different element type.
///
/// Shapes align at their **trailing** axis, so an operand of lower rank supplies
/// the innermost axes and is repeated across the leading ones.
pub(crate) fn broadcast_axes(
    operand: &HirType,
    element: &HirType,
    result: &[Option<usize>],
) -> Option<OperandAxes> {
    if operand == element {
        return Some(None);
    }

    let (operand_element, shape) = tensor_parts(operand)?;
    if operand_element != element {
        return None;
    }
    let offset = result.len().checked_sub(shape.len())?;

    shape
        .iter()
        .enumerate()
        .map(|(axis, extent)| match extent {
            matched if *matched == result[offset + axis] => Some(Some(offset + axis)),
            // A `?` operand extent is never stretched: nothing here can prove it
            // is 1, and guessing wrong would silently read the wrong element.
            Some(BROADCAST_EXTENT) => Some(None),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()
        .map(Some)
}

/// One axis's extent inside a body: a constant, or the `index` a dynamic axis is read as off an
/// operand. A destination's dynamic axes are sized from these, and a dynamic axis's run
/// positions are computed from them.
#[derive(Clone, Copy)]
pub(crate) enum Extent<'c, 'a> {
    Static(usize),
    Dynamic(Value<'c, 'a>),
}

impl<'c, 'a> Extent<'c, 'a> {
    /// The extent as an `index`: a constant appended to `block` when it is static.
    pub(crate) fn index<'b>(
        self,
        context: &'c Context,
        location: Location<'c>,
        block: &'b Block<'c>,
    ) -> Result<Value<'c, 'b>, MlirError>
    where
        'a: 'b,
    {
        match self {
            Extent::Static(extent) => index_constant(context, location, block, extent),
            Extent::Dynamic(value) => Ok(value),
        }
    }
}

/// `a * b`, folded at compile time when both are static.
pub(crate) fn multiply<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    (a, b): (Extent<'c, 'a>, Extent<'c, 'a>),
) -> Result<Extent<'c, 'a>, MlirError> {
    match (a, b) {
        (Extent::Static(a), Extent::Static(b)) => Ok(Extent::Static(a * b)),
        (a, b) => {
            let a = a.index(context, location, block)?;
            let b = b.index(context, location, block)?;
            Ok(Extent::Dynamic(append(block, arith::muli(a, b, location))?))
        }
    }
}

/// The extent of each axis of a result of shape `result`: a static axis as it is, and a
/// dynamic one read off the first operand that walks it, at that operand's own position for
/// it. `walks` pairs each operand with how it is read over the result's index space. `None`
/// where a dynamic axis no operand walks, which the frontend's shape rules rule out: a
/// stretched operand is size 1 there and says nothing about the result.
pub(crate) fn result_extents<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    result: &[Option<usize>],
    walks: &[(Value<'c, 'a>, &OperandAxes)],
) -> Result<Option<Vec<Extent<'c, 'a>>>, MlirError> {
    let mut extents = Vec::with_capacity(result.len());
    for (axis, extent) in result.iter().enumerate() {
        if let Some(extent) = extent {
            extents.push(Extent::Static(*extent));
            continue;
        }
        let Some((value, position)) = walks.iter().find_map(|(value, axes)| {
            let position = axes
                .as_ref()?
                .iter()
                .position(|walked| *walked == Some(axis))?;
            Some((*value, position))
        }) else {
            return Ok(None);
        };
        extents.push(Extent::Dynamic(dim_of(
            context, location, block, value, position,
        )?));
    }
    Ok(Some(extents))
}

/// The `index` sizes of a destination of `extents`: one per dynamic axis, in axis order, which
/// is what `tensor.empty` takes.
pub(crate) fn dynamic_sizes<'c, 'a>(extents: &[Extent<'c, 'a>]) -> Vec<Value<'c, 'a>> {
    extents
        .iter()
        .filter_map(|extent| match extent {
            Extent::Dynamic(size) => Some(*size),
            Extent::Static(_) => None,
        })
        .collect()
}

/// The tensor or memref type of `element` over `shape`, a `None` axis being MLIR's dynamic
/// extent.
pub(crate) fn shape_type<'c>(element: Type<'c>, shape: &[Option<usize>]) -> Type<'c> {
    let extents: Vec<u64> = shape
        .iter()
        .map(|extent| extent.map_or_else(dynamic_extent, |extent| extent as u64))
        .collect();
    RankedTensorType::new(&extents, element, None).into()
}

/// What one `linalg.generic` needs beyond its types: the inputs it reads, the
/// destination it writes into, and the two attributes that say how each is walked.
pub(crate) struct Generic<'c, 'a> {
    pub(crate) inputs: &'a [Value<'c, 'a>],
    pub(crate) destination: Value<'c, 'a>,
    pub(crate) indexing_maps: Attribute<'c>,
    pub(crate) iterators: Attribute<'c>,
}

/// Assemble one `linalg.generic`, with `body` as its region.
///
/// Every `linalg.generic` this crate emits goes through here: they differ only in
/// their maps, their iterators and their body, which are exactly the arguments.
pub(crate) fn generic_op<'c>(
    context: &'c Context,
    location: Location<'c>,
    generic: Generic<'c, '_>,
    tensor_type: Type<'c>,
    body: Region<'c>,
) -> Result<Operation<'c>, MlirError> {
    let mut operands = generic.inputs.to_vec();
    operands.push(generic.destination);
    // `linalg.generic` splits its operands into the inputs it reads and the
    // destinations it writes; there is exactly one of the latter here.
    let segments = [generic.inputs.len() as i32, 1];

    Ok(OperationBuilder::new("linalg.generic", location)
        .add_operands(&operands)
        .add_results(&[tensor_type])
        .add_attributes(&[
            (
                Identifier::new(context, "indexing_maps"),
                generic.indexing_maps,
            ),
            (
                Identifier::new(context, "iterator_types"),
                generic.iterators,
            ),
            (
                Identifier::new(context, "operandSegmentSizes"),
                DenseI32ArrayAttribute::new(context, &segments).into(),
            ),
        ])
        .add_regions([body])
        .build()?)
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

/// The row-major position of the element a `linalg.generic` over `extents` is computing,
/// as an `index`. A dynamic extent is the run-time value its operand carries, so the position
/// is the one the host's loops reach at run time.
pub(crate) fn row_major<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    extents: &[Extent<'c, '_>],
) -> Result<Value<'c, 'a>, MlirError> {
    let mut position = index_constant(context, location, block, 0)?;
    for (dimension, extent) in extents.iter().enumerate() {
        let extent = extent.index(context, location, block)?;
        let at = append(block, linalg_index(context, location, dimension)?)?;
        let scaled = append(block, arith::muli(position, extent, location))?;
        position = append(block, arith::addi(scaled, at, location))?;
    }
    Ok(position)
}

/// Whether `element` is a half-precision float. Contractions, reductions and math widen it to
/// `f32`, compute there and round back once; plain element-wise arithmetic computes in the half.
pub(crate) fn half_precision(element: &HirType) -> bool {
    matches!(element, HirType::F16 | HirType::BF16)
}

/// `tensor`, a tensor type, with `element` in place of its own.
pub(crate) fn with_element(tensor: &HirType, element: &HirType) -> HirType {
    match read_type(tensor) {
        HirType::Tensor { shape, names, .. } => HirType::Tensor {
            element: Box::new(element.clone()),
            shape: shape.clone(),
            names: names.clone(),
        },
        other => other.clone(),
    }
}

/// `source`, a tensor of `from` elements, converted element by element to the tensor
/// `target` as `as` converts a scalar (see `tensor_cast.rs`).
pub(crate) fn cast_elements<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    source: Value<'c, 'a>,
    (from, target): (&HirType, &HirType),
) -> Result<Value<'c, 'a>, MlirError> {
    let Some((element, shape)) = tensor_parts(target) else {
        return Err(MlirError::ModuleVerificationFailed);
    };
    let tensor_type = map_type(context, target)?;
    let to = map_type(context, element)?;
    let rank = shape.len();
    let body = Block::new(&[(map_type(context, from)?, location), (to, location)]);
    let value = body.argument(0)?.into();
    let converted = convert(context, location, &body, value, (from, element))?;
    body.append_operation(
        OperationBuilder::new("linalg.yield", location)
            .add_operands(&[converted])
            .build()?,
    );
    let region = Region::new();
    region.append_block(body);
    let own: OperandAxes = Some((0..rank).map(Some).collect());
    // The source has the target's shape, so its own dimensions size the destination.
    let Some(extents) = result_extents(context, location, block, shape, &[(source, &own)])? else {
        return Err(MlirError::ModuleVerificationFailed);
    };
    let destination = block
        .append_operation(empty_tensor(
            location,
            tensor_type,
            &dynamic_sizes(&extents),
        )?)
        .result(0)?
        .into();
    Ok(block
        .append_operation(generic_op(
            context,
            location,
            Generic {
                inputs: &[source],
                destination,
                indexing_maps: indexing_maps(context, rank, &[&own, &own])?,
                iterators: iterator_types(context, rank, 0)?,
            },
            tensor_type,
            region,
        )?)
        .result(0)?
        .into())
}

/// The destination `linalg.generic` writes its result into. `sizes` carries one
/// extent per dynamic axis, in shape order, which is what `tensor.empty` expects.
pub(crate) fn empty_tensor<'c>(
    location: Location<'c>,
    tensor: Type<'c>,
    sizes: &[Value<'c, '_>],
) -> Result<Operation<'c>, MlirError> {
    Ok(OperationBuilder::new("tensor.empty", location)
        .add_operands(sizes)
        .add_results(&[tensor])
        .build()?)
}

/// The run-time extent of `axis` of `value`, a tensor or a memref, read back off the value.
pub(crate) fn dim_of<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    value: Value<'c, '_>,
    axis: usize,
) -> Result<Value<'c, 'a>, MlirError> {
    let index = Type::index(context);
    let position = index_constant(context, location, block, axis)?;
    let name = match value.r#type().is_mem_ref() {
        true => "memref.dim",
        false => "tensor.dim",
    };
    append(
        block,
        OperationBuilder::new(name, location)
            .add_operands(&[value, position])
            .add_results(&[index])
            .build()?,
    )
}

/// How `op` computes one element of `element`, or `None` where the language gives tensors
/// no such arithmetic. `@` is a multiply and an add.
fn arithmetic(op: BinaryOp, element: &HirType) -> Option<Element> {
    let kind = Element::computed(element)?;
    matches!(
        op,
        BinaryOp::Add
            | BinaryOp::Subtract
            | BinaryOp::Multiply
            | BinaryOp::Divide
            | BinaryOp::Modulo
            | BinaryOp::MatMul
    )
    .then_some(kind)
}

/// One affine map per `linalg.generic` operand, in operand order, saying where
/// that operand is read at each point of the result's index space.
pub(crate) fn indexing_maps<'c>(
    context: &'c Context,
    rank: usize,
    operands: &[&OperandAxes],
) -> Result<Attribute<'c>, MlirError> {
    let maps = operands
        .iter()
        .map(|axes| affine_map(rank, axes))
        .collect::<Vec<_>>()
        .join(", ");

    parse_attribute(context, &format!("[{maps}]"))
}

/// The affine map for one operand: the result's dimensions on the left, and on
/// the right the operand's own index per axis: a dimension where it walks that
/// axis, `0` where it is stretched, and nothing at all when it is a scalar.
fn affine_map(rank: usize, axes: &OperandAxes) -> String {
    let dimensions = (0..rank)
        .map(|axis| format!("d{axis}"))
        .collect::<Vec<_>>()
        .join(", ");
    let results = match axes {
        None => String::new(),
        Some(axes) => axes
            .iter()
            .map(|walked| match walked {
                Some(axis) => format!("d{axis}"),
                None => STRETCHED_INDEX.to_string(),
            })
            .collect::<Vec<_>>()
            .join(", "),
    };

    format!("affine_map<({dimensions}) -> ({results})>")
}

/// One iterator per axis of the index space: the leading `rank - reductions` are
/// `parallel`, the trailing `reductions` accumulate.
///
/// An element-wise operation has no reduction: every one of its axes is independent.
/// A matrix product has exactly one, the contracted axis, and it comes last because
/// that is the order the affine maps above number the dimensions in.
pub(crate) fn iterator_types<'c>(
    context: &'c Context,
    rank: usize,
    reductions: usize,
) -> Result<Attribute<'c>, MlirError> {
    let reduced: Vec<bool> = (0..rank).map(|axis| axis >= rank - reductions).collect();
    iterators(context, &reduced)
}

/// One iterator per axis of the index space, `reduction` where `reduced` holds and
/// `parallel` elsewhere.
pub(crate) fn iterators<'c>(
    context: &'c Context,
    reduced: &[bool],
) -> Result<Attribute<'c>, MlirError> {
    let iterators = reduced
        .iter()
        .map(|reduced| match reduced {
            false => "#linalg.iterator_type<parallel>",
            true => "#linalg.iterator_type<reduction>",
        })
        .collect::<Vec<_>>()
        .join(", ");

    parse_attribute(context, &format!("[{iterators}]"))
}

pub(crate) fn parse_attribute<'c>(
    context: &'c Context,
    source: &str,
) -> Result<Attribute<'c>, MlirError> {
    Attribute::parse(context, source).ok_or_else(|| MlirError::AttributeSyntax(source.to_string()))
}

#[cfg(test)]
mod tests {
    use crate::{
        bridge::tests::{assert_launches_on_gpu, assert_lowered, mlir_of},
        lower::lower_program,
    };

    use neuro_hir::{
        AxisNames, HirExpr, HirExprKind, HirFunction, HirItem, HirParam, HirProgram, HirStmt,
        HirType, static_shape,
    };
    use shared_types::Span;

    use ast_types::BinaryOp;

    fn span() -> Span {
        Span::new(0, 1)
    }

    fn tensor(element: HirType, extents: &[usize]) -> HirType {
        HirType::Tensor {
            element: Box::new(element),
            shape: static_shape(extents),
            names: AxisNames::default(),
        }
    }

    fn variable(name: &str, ty: HirType) -> HirExpr {
        HirExpr::new(HirExprKind::Variable(name.to_string()), ty, span())
    }

    fn binary(op: BinaryOp, left: HirExpr, right: HirExpr, ty: HirType) -> HirExpr {
        HirExpr::new(
            HirExprKind::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            },
            ty,
            span(),
        )
    }

    /// `func f(a: T, b: T) -> T { <body> }` over one tensor type.
    fn program_over(ty: HirType, body: Vec<HirStmt>) -> HirProgram {
        HirProgram {
            items: vec![HirItem::Function(HirFunction {
                result_extents: Vec::new(),
                name: "f".to_string(),
                params: vec![
                    HirParam {
                        name: "a".to_string(),
                        ty: ty.clone(),
                        span: span(),
                    },
                    HirParam {
                        name: "b".to_string(),
                        ty: ty.clone(),
                        span: span(),
                    },
                ],
                return_type: ty,
                body,
                target: neuro_hir::HirTarget::FollowsOperands,
                span: span(),
            })],
        }
    }

    /// `return a OP b` for a tensor of `element` shaped `extents`.
    fn returns_binary(op: BinaryOp, element: HirType, extents: &[usize]) -> HirProgram {
        let ty = tensor(element, extents);
        let sum = binary(
            op,
            variable("a", ty.clone()),
            variable("b", ty.clone()),
            ty.clone(),
        );

        program_over(
            ty,
            vec![HirStmt::Return {
                value: Some(sum),
                span: span(),
            }],
        )
    }

    /// `func f(a: A, b: B) -> R { return a + b }`, the shape every broadcast case
    /// takes: two operand types that differ from each other and from the result.
    fn returns_sum_over(left: HirType, right: HirType, result: HirType) -> HirProgram {
        let sum = binary(
            BinaryOp::Add,
            variable("a", left.clone()),
            variable("b", right.clone()),
            result.clone(),
        );

        HirProgram {
            items: vec![HirItem::Function(HirFunction {
                result_extents: Vec::new(),
                name: "f".to_string(),
                params: vec![
                    HirParam {
                        name: "a".to_string(),
                        ty: left,
                        span: span(),
                    },
                    HirParam {
                        name: "b".to_string(),
                        ty: right,
                        span: span(),
                    },
                ],
                return_type: result,
                body: vec![HirStmt::Return {
                    value: Some(sum),
                    span: span(),
                }],
                target: neuro_hir::HirTarget::FollowsOperands,
                span: span(),
            })],
        }
    }

    /// A tensor with one `?` axis and one static one, the shape a batch of rows
    /// arriving from outside the program takes.
    fn dynamic_rows(columns: usize) -> HirType {
        HirType::Tensor {
            element: Box::new(HirType::F32),
            shape: vec![None, Some(columns)],
            names: AxisNames::default(),
        }
    }

    #[test]
    fn lowers_tensor_addition_to_a_linalg_generic() {
        let ir = returns_binary(BinaryOp::Add, HirType::F32, &[2, 3]);
        let ir = lower_program(&ir).expect("tensor addition should lower");

        assert!(
            ir.contains("linalg.generic"),
            "expected a linalg.generic op:\n{ir}"
        );
        assert!(
            ir.contains("tensor.empty"),
            "expected the destination tensor:\n{ir}"
        );
        assert!(
            ir.contains("arith.addf"),
            "expected the element-wise body op:\n{ir}"
        );
        assert!(
            ir.contains("linalg.yield"),
            "expected the body terminator:\n{ir}"
        );
        assert!(
            ir.contains("tensor<2x3xf32>"),
            "expected the mapped tensor type:\n{ir}"
        );
    }

    #[test]
    fn lowers_every_arithmetic_operator() {
        for (op, expected) in [
            (BinaryOp::Add, "arith.addf"),
            (BinaryOp::Subtract, "arith.subf"),
            (BinaryOp::Multiply, "arith.mulf"),
            (BinaryOp::Divide, "arith.divf"),
        ] {
            let ir = lower_program(&returns_binary(op, HirType::F64, &[4]))
                .expect("each operator should lower");
            assert!(ir.contains(expected), "expected {expected}:\n{ir}");
        }
    }

    #[test]
    fn integer_division_follows_the_element_signedness() {
        let signed = lower_program(&returns_binary(BinaryOp::Divide, HirType::I32, &[8]))
            .expect("a signed tensor should lower");
        assert!(signed.contains("arith.divsi"), "expected divsi:\n{signed}");

        let unsigned = lower_program(&returns_binary(BinaryOp::Divide, HirType::U32, &[8]))
            .expect("an unsigned tensor should lower");
        assert!(
            unsigned.contains("arith.divui"),
            "expected divui:\n{unsigned}"
        );
    }

    #[test]
    fn lowers_a_chain_through_a_local_binding() {
        let ty = tensor(HirType::F32, &[2, 2]);
        let sum = binary(
            BinaryOp::Add,
            variable("a", ty.clone()),
            variable("b", ty.clone()),
            ty.clone(),
        );
        let scaled = binary(
            BinaryOp::Multiply,
            variable("sum", ty.clone()),
            variable("b", ty.clone()),
            ty.clone(),
        );

        let program = program_over(
            ty.clone(),
            vec![
                HirStmt::VarDecl {
                    name: "sum".to_string(),
                    ty,
                    init: Some(sum),
                    mutable: false,
                    span: span(),
                },
                HirStmt::Return {
                    value: Some(scaled),
                    span: span(),
                },
            ],
        );

        let ir = lower_program(&program).expect("a two-step body should lower");
        assert_eq!(
            ir.matches("linalg.generic").count(),
            2,
            "expected one generic per operator:\n{ir}"
        );
    }

    #[test]
    fn rank_zero_tensors_lower_without_an_iterator() {
        let ir = lower_program(&returns_binary(BinaryOp::Add, HirType::F32, &[]))
            .expect("a rank-0 tensor should lower");

        assert!(ir.contains("tensor<f32>"), "expected a rank-0 type:\n{ir}");
        assert!(
            ir.contains("iterator_types = []"),
            "expected no iterators:\n{ir}"
        );
    }

    #[test]
    fn a_size_one_axis_is_stretched_across_the_result() {
        let result = tensor(HirType::F32, &[2, 3]);
        let row = tensor(HirType::F32, &[1, 3]);

        let ir = lower_program(&returns_sum_over(result.clone(), row, result))
            .expect("a size-1 axis should broadcast");
        assert!(
            ir.contains("affine_map<(d0, d1) -> (0, d1)>"),
            "expected the stretched axis to read index 0:\n{ir}"
        );
        assert!(
            ir.contains("affine_map<(d0, d1) -> (d0, d1)>"),
            "expected the other operand to keep its identity map:\n{ir}"
        );
    }

    #[test]
    fn a_lower_rank_operand_aligns_at_the_trailing_axis() {
        let result = tensor(HirType::F32, &[2, 3]);
        let row = tensor(HirType::F32, &[3]);

        let ir = lower_program(&returns_sum_over(result.clone(), row, result))
            .expect("a lower-rank operand should broadcast");
        assert!(
            ir.contains("affine_map<(d0, d1) -> (d1)>"),
            "expected the operand to supply the innermost axis only:\n{ir}"
        );
    }

    #[test]
    fn a_scalar_operand_broadcasts_with_an_empty_map() {
        let result = tensor(HirType::F32, &[2, 3]);

        let ir = lower_program(&returns_sum_over(result.clone(), HirType::F32, result))
            .expect("a scalar operand should broadcast");
        assert!(
            ir.contains("affine_map<(d0, d1) -> ()>"),
            "expected the scalar to be read at every point:\n{ir}"
        );
        assert!(
            ir.contains("arith.addf"),
            "expected the element-wise body op:\n{ir}"
        );
    }

    #[test]
    fn a_dynamic_extent_sizes_its_destination_from_an_operand() {
        let ty = dynamic_rows(4);

        let ir = lower_program(&returns_sum_over(ty.clone(), ty.clone(), ty))
            .expect("a `?` axis should lower");
        assert!(
            ir.contains("tensor.dim"),
            "expected the extent read off an operand:\n{ir}"
        );
        assert!(
            ir.contains("tensor.empty("),
            "expected the destination to take a size operand:\n{ir}"
        );
        assert!(
            ir.contains("linalg.generic"),
            "expected the body to lower:\n{ir}"
        );
    }

    #[test]
    fn an_extent_unprovable_against_a_dynamic_axis_stays_a_declaration() {
        // A `?` operand extent may or may not be 1 at run time. Stretching it on
        // the chance that it is would silently read the wrong element.
        let program = returns_sum_over(
            dynamic_rows(4),
            tensor(HirType::F32, &[4]),
            tensor(HirType::F32, &[2, 4]),
        );

        let ir = lower_program(&program).expect("the function should still declare");
        assert!(
            !ir.contains("linalg.generic"),
            "expected no body for an unprovable extent:\n{ir}"
        );
        assert!(
            ir.contains("private"),
            "expected the external declaration:\n{ir}"
        );
    }

    #[test]
    fn a_stretched_extent_other_than_one_stays_a_declaration() {
        let program = returns_sum_over(
            tensor(HirType::F32, &[2, 3]),
            tensor(HirType::F32, &[2]),
            tensor(HirType::F32, &[2, 3]),
        );

        let ir = lower_program(&program).expect("the function should still declare");
        assert!(
            !ir.contains("linalg.generic"),
            "expected no body for an incompatible extent:\n{ir}"
        );
    }

    #[test]
    fn an_operand_outranking_the_result_stays_a_declaration() {
        let program = returns_sum_over(
            tensor(HirType::F32, &[3]),
            tensor(HirType::F32, &[2, 3]),
            tensor(HirType::F32, &[3]),
        );

        let ir = lower_program(&program).expect("the function should still declare");
        assert!(
            !ir.contains("linalg.generic"),
            "expected no body for an over-ranked operand:\n{ir}"
        );
    }

    #[test]
    fn a_differing_element_type_stays_a_declaration() {
        // There is no implicit conversion in the language, so a mixed-element
        // operation is a frontend error rather than something to lower.
        let program = returns_sum_over(
            tensor(HirType::F32, &[4]),
            tensor(HirType::F64, &[4]),
            tensor(HirType::F32, &[4]),
        );

        let ir = lower_program(&program).expect("the function should still declare");
        assert!(
            !ir.contains("linalg.generic"),
            "expected no body for mixed element types:\n{ir}"
        );
    }

    /// `func f(a: Tensor<T, [M, K]>, b: Tensor<T, [K, N]>) -> Tensor<T, [M, N]> { return a @ b }`
    fn returns_product(element: HirType, m: usize, k: usize, n: usize) -> HirProgram {
        returns_batched_product(element, (&[m, k], &[k, n]), &[m, n])
    }

    fn returns_batched_product(
        element: HirType,
        (left, right): (&[usize], &[usize]),
        result: &[usize],
    ) -> HirProgram {
        let left = tensor(element.clone(), left);
        let right = tensor(element.clone(), right);
        let result = tensor(element, result);
        let product = binary(
            BinaryOp::MatMul,
            variable("a", left.clone()),
            variable("b", right.clone()),
            result.clone(),
        );

        HirProgram {
            items: vec![HirItem::Function(HirFunction {
                result_extents: Vec::new(),
                name: "f".to_string(),
                params: vec![
                    HirParam {
                        name: "a".to_string(),
                        ty: left,
                        span: span(),
                    },
                    HirParam {
                        name: "b".to_string(),
                        ty: right,
                        span: span(),
                    },
                ],
                return_type: result,
                body: vec![HirStmt::Return {
                    value: Some(product),
                    span: span(),
                }],
                target: neuro_hir::HirTarget::FollowsOperands,
                span: span(),
            })],
        }
    }

    #[test]
    fn lowers_a_matrix_product_to_a_contracting_linalg_generic() {
        let ir = lower_program(&returns_product(HirType::F32, 2, 3, 4))
            .expect("a matrix product should lower");

        assert!(
            ir.contains("affine_map<(d0, d1, d2) -> (d0, d2)>"),
            "expected the left operand to read a row:\n{ir}"
        );
        assert!(
            ir.contains("affine_map<(d0, d1, d2) -> (d2, d1)>"),
            "expected the right operand to read a column:\n{ir}"
        );
        assert!(
            ir.contains("affine_map<(d0, d1, d2) -> (d0, d1)>"),
            "expected the accumulator to walk the result:\n{ir}"
        );
        assert!(
            ir.contains(r#""parallel", "parallel", "reduction""#),
            "expected the contracted axis to reduce, and only it:\n{ir}"
        );
        assert!(
            ir.contains("arith.mulf") && ir.contains("arith.addf"),
            "expected a multiply-accumulate body:\n{ir}"
        );
        assert!(
            ir.contains("tensor<2x4xf32>"),
            "expected the contracted result type:\n{ir}"
        );
    }

    /// The batch axes lead the index space; a stretched one reads index 0 and a missing one
    /// is not read at all.
    #[test]
    fn a_batched_product_walks_its_batch_axes() {
        let program =
            returns_batched_product(HirType::F32, (&[2, 1, 3, 4], &[4, 5]), &[2, 1, 3, 5]);
        let ir = lower_program(&program).expect("a batched product should lower");
        let stretched = returns_batched_product(HirType::F32, (&[1, 3, 4], &[2, 4, 5]), &[2, 3, 5]);
        let stretched = lower_program(&stretched).expect("a stretched batch should lower");

        assert!(
            ir.contains("affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d4)>")
                && ir.contains("affine_map<(d0, d1, d2, d3, d4) -> (d4, d3)>"),
            "expected batch axes in front of the matrix maps:\n{ir}"
        );
        assert!(
            stretched.contains("affine_map<(d0, d1, d2, d3) -> (0, d1, d3)>")
                && stretched.contains("affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>"),
            "expected the stretched batch axis to read index 0:\n{stretched}"
        );
        assert!(
            stretched.contains(r#""parallel", "parallel", "parallel", "reduction""#),
            "expected one reduction, after the batch and matrix axes:\n{stretched}"
        );
    }

    /// A reduction READS its destination at every point, so an uninitialized
    /// `tensor.empty` would start each sum from whatever was already there.
    #[test]
    fn a_matrix_product_zeroes_its_destination_first() {
        let ir = lower_program(&returns_product(HirType::F32, 2, 2, 2))
            .expect("a matrix product should lower");

        let fill = ir
            .find("arith.constant")
            .expect("expected the element's zero");
        let product = ir.find(r#""reduction""#).expect("expected the contraction");
        assert!(fill < product, "the fill must precede the product:\n{ir}");
        assert!(
            ir.contains("0.000000e+00"),
            "expected a zero of the element type:\n{ir}"
        );
    }

    #[test]
    fn an_integer_matrix_product_checks_its_multiply_and_its_add() {
        let ir = lower_program(&returns_product(HirType::I32, 2, 2, 2))
            .expect("a matrix product should lower");

        assert!(
            ir.contains("llvm.intr.smul.with.overflow")
                && ir.contains("llvm.intr.sadd.with.overflow"),
            "expected the checked multiply-accumulate:\n{ir}"
        );
        assert!(
            ir.contains("memref<1xi64>"),
            "a checked body takes its status word:\n{ir}"
        );
    }

    #[test]
    fn an_unsigned_element_takes_the_unsigned_checks() {
        let ir = lower_program(&returns_binary(BinaryOp::Subtract, HirType::U8, &[4]))
            .expect("an unsigned subtraction should lower");
        assert!(ir.contains("llvm.intr.usub.with.overflow"), "{ir}");

        let ir = lower_program(&returns_binary(BinaryOp::Divide, HirType::U16, &[4]))
            .expect("an unsigned division should lower");
        assert!(
            ir.contains("arith.divui") && !ir.contains("arith.divsi"),
            "{ir}"
        );
    }

    #[test]
    fn a_float_body_takes_no_status_word() {
        let ir = lower_program(&returns_binary(BinaryOp::Divide, HirType::F32, &[4]))
            .expect("a float division should lower");
        assert!(
            !ir.contains("memref<1xi64>") && !ir.contains("scf.if"),
            "{ir}"
        );
    }

    /// `@` over a dynamic row axis: the destination takes the run-time row count from the left
    /// operand, and the contraction is the static one.
    #[test]
    fn a_dynamic_row_axis_sizes_a_matrix_product() {
        let left = dynamic_rows(3);
        let right = tensor(HirType::F32, &[3, 4]);
        let result = HirType::Tensor {
            element: Box::new(HirType::F32),
            shape: vec![None, Some(4)],
            names: AxisNames(vec![None, None]),
        };
        let program = binary_over(BinaryOp::MatMul, left, right, result);
        let ir = mlir_of(&program);

        assert!(
            ir.contains("tensor.dim"),
            "the rows come from the left operand:\n{ir}"
        );
        assert!(ir.contains(r#""reduction""#), "{ir}");
        assert_lowered(&program);
        assert_launches_on_gpu(&program);
    }

    /// A dynamic contracted axis has no size of its own in the destination, which `linalg` takes
    /// from the operands, and the schedule keeps the naive nest rather than tiling it.
    #[test]
    fn a_dynamic_contracted_axis_is_the_operands_trip_count() {
        let left = HirType::Tensor {
            element: Box::new(HirType::F32),
            shape: vec![Some(2), None],
            names: AxisNames::default(),
        };
        let right = dynamic_rows(4);
        let result = tensor(HirType::F32, &[2, 4]);
        let program = binary_over(BinaryOp::MatMul, left, right, result);

        let ir = mlir_of(&program);
        assert!(ir.contains(r#""reduction""#), "{ir}");
        assert!(
            !ir.contains("neuro.tiles"),
            "a dynamic contraction is not tiled:\n{ir}"
        );
        assert_lowered(&program);
        assert_launches_on_gpu(&program);
    }

    /// A dynamic batch axis leads the index space and is walked by both operands, as a static
    /// one is, so the contraction runs over every batch element.
    #[test]
    fn a_dynamic_batch_axis_leads_the_index_space() {
        let left = HirType::Tensor {
            element: Box::new(HirType::F32),
            shape: vec![None, Some(2), Some(3)],
            names: AxisNames::default(),
        };
        let right = HirType::Tensor {
            element: Box::new(HirType::F32),
            shape: vec![None, Some(3), Some(4)],
            names: AxisNames::default(),
        };
        let result = HirType::Tensor {
            element: Box::new(HirType::F32),
            shape: vec![None, Some(2), Some(4)],
            names: AxisNames::default(),
        };
        let program = binary_over(BinaryOp::MatMul, left, right, result);

        let ir = mlir_of(&program);
        assert!(
            ir.contains("affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>")
                && ir.contains("affine_map<(d0, d1, d2, d3) -> (d0, d3, d2)>"),
            "{ir}"
        );
        assert_lowered(&program);
        assert_launches_on_gpu(&program);
    }

    /// An element-wise operation over a dynamic axis sizes its destination from the operand that
    /// walks it, and a lower-rank operand still aligns at the trailing axis.
    #[test]
    fn a_dynamic_broadcast_extends_rank_without_stretching_the_dynamic_axis() {
        let matrix = dynamic_rows(3);
        let row = tensor(HirType::F32, &[3]);
        let program = returns_sum_over(matrix.clone(), row, matrix);

        let ir = mlir_of(&program);
        assert!(
            ir.contains("affine_map<(d0, d1) -> (d1)>") && ir.contains("tensor.dim"),
            "{ir}"
        );
        assert_lowered(&program);
        assert_launches_on_gpu(&program);
    }

    #[test]
    fn a_dynamic_scalar_broadcast_lowers() {
        let vector = HirType::Tensor {
            element: Box::new(HirType::F32),
            shape: vec![None],
            names: AxisNames::default(),
        };
        let program = returns_sum_over(vector.clone(), HirType::F32, vector);

        let ir = mlir_of(&program);
        assert!(ir.contains("affine_map<(d0) -> ()>"), "{ir}");
        assert_lowered(&program);
        assert_launches_on_gpu(&program);
    }

    /// An integer division over a dynamic axis reports its element's position, which is a
    /// run-time row-major index: the extents it multiplies by are read off the operands.
    #[test]
    fn a_dynamic_integer_division_takes_its_position_from_the_run_time_extents() {
        let ty = HirType::Tensor {
            element: Box::new(HirType::I32),
            shape: vec![None, Some(3)],
            names: AxisNames::default(),
        };
        let program = returns_binary_over(BinaryOp::Divide, ty);

        let ir = mlir_of(&program);
        assert!(
            ir.contains("memref<1xi64>")
                && ir.contains("linalg.index")
                && ir.contains("tensor.dim"),
            "a checked division reads its run-time position:\n{ir}"
        );
        assert_lowered(&program);
        assert_launches_on_gpu(&program);
    }

    /// `returns_binary` over a tensor of `ty`, which may be dynamic.
    fn returns_binary_over(op: BinaryOp, ty: HirType) -> HirProgram {
        let sum = binary(
            op,
            variable("a", ty.clone()),
            variable("b", ty.clone()),
            ty.clone(),
        );
        program_over(
            ty,
            vec![HirStmt::Return {
                value: Some(sum),
                span: span(),
            }],
        )
    }

    /// `func f(a: L, b: R) -> T { return a @ b }` over possibly dynamic operands.
    fn binary_over(op: BinaryOp, left: HirType, right: HirType, result: HirType) -> HirProgram {
        let product = binary(
            op,
            variable("a", left.clone()),
            variable("b", right.clone()),
            result.clone(),
        );
        HirProgram {
            items: vec![HirItem::Function(HirFunction {
                result_extents: Vec::new(),
                name: "f".to_string(),
                params: vec![
                    HirParam {
                        name: "a".to_string(),
                        ty: left,
                        span: span(),
                    },
                    HirParam {
                        name: "b".to_string(),
                        ty: right,
                        span: span(),
                    },
                ],
                return_type: result,
                body: vec![HirStmt::Return {
                    value: Some(product),
                    span: span(),
                }],
                target: neuro_hir::HirTarget::FollowsOperands,
                span: span(),
            })],
        }
    }

    #[test]
    fn a_scalar_body_stays_a_declaration() {
        // Scalar arithmetic stays on the LLVM backend.
        let program = HirProgram {
            items: vec![HirItem::Function(HirFunction {
                result_extents: Vec::new(),
                name: "add".to_string(),
                params: vec![
                    HirParam {
                        name: "a".to_string(),
                        ty: HirType::I32,
                        span: span(),
                    },
                    HirParam {
                        name: "b".to_string(),
                        ty: HirType::I32,
                        span: span(),
                    },
                ],
                return_type: HirType::I32,
                body: vec![HirStmt::Return {
                    value: Some(binary(
                        BinaryOp::Add,
                        variable("a", HirType::I32),
                        variable("b", HirType::I32),
                        HirType::I32,
                    )),
                    span: span(),
                }],
                target: neuro_hir::HirTarget::FollowsOperands,
                span: span(),
            })],
        };

        let ir = lower_program(&program).expect("a scalar function should still declare");
        assert!(
            !ir.contains("linalg.generic"),
            "expected scalar arithmetic to stay on inkwell:\n{ir}"
        );
    }
}
