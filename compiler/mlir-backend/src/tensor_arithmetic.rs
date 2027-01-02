use crate::errors::MlirError;
use crate::guards::{Element, Guard, Lowering, Overflow, Side, finish};
use crate::lower::{dynamic_extent, map_type};
use crate::tensor_apply::build_traversal;
use crate::tensor_cast::{build_cast, convert};
use crate::tensor_compound::build_compound;
use crate::tensor_einsum::build_einsum;
use crate::tensor_gather::build_gather;
use crate::tensor_join::build_join;
use crate::tensor_layout::{build_permute, build_slice, build_unit_reshape, linalg_index};
use crate::tensor_mask::build_mask;
use crate::tensor_math::build_math;
use crate::tensor_mma::Helper;
use crate::tensor_reduce::{append, build_reduce, index_constant};
use crate::tensor_sort::build_sort;

use ast_types::{BinaryOp, UnaryOp};
use melior::Context;
use melior::dialect::{arith, func};
use melior::ir::attribute::DenseI32ArrayAttribute;
use melior::ir::operation::OperationBuilder;
use melior::ir::r#type::RankedTensorType;
use melior::ir::{
    Attribute, Block, BlockLike, Identifier, Location, Operation, Region, RegionLike, Type,
    TypeLike, Value, ValueLike,
};
use neuro_hir::{HirExpr, HirExprKind, HirFunction, HirMathOp, HirSortKind, HirStmt, HirType};
use shared_types::Literal;

mod elementwise;
mod matmul;
use elementwise::{build_elementwise, scalar_constant};
use matmul::build_matmul;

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
    tiers: (Overflow, Side),
) -> Result<Option<Body<'c>>, MlirError> {
    let body = build_any(context, location, function, tiers)?;
    if let Some((region, sites, _)) = &body {
        finish(context, region, sites.len())?;
    }
    Ok(body)
}

/// [`build_body`] before its checks know how many of them there are.
fn build_any<'c>(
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

    if !built {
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
/// no such arithmetic. `@` is one contraction step, `Lowering::multiply_add`.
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
pub(crate) fn affine_map(rank: usize, axes: &OperandAxes) -> String {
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
mod tests;
