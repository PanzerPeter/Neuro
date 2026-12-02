// Masks as `linalg`: the element-wise comparisons and mask operators, `~`, `.select`, a float
// tensor's `.is_nan()`, and the mask reductions `.any()`, `.all()` and `.count()`.
//
// Each element-wise one is one `linalg.generic` over the result's index space, its operands
// read with the trailing-axis broadcast of `broadcast_axes` and a scalar read at every point.
// A mask is a tensor of `i1`, one byte an element in memory on the host and on a device alike.
// A comparison compares in the operands' own type, a half-precision one widened to `f32`
// first, which is exact. A float comparison is ordered, so one with NaN is false, `!=`
// included, as the scalar operators are.
//
// A mask reduction folds the whole tensor into a one-element tensor in row-major order: `ori`
// from `false`, `andi` from `true`, or a `u64` count from 0. Each is exact in any order, so it
// takes no lanes, as an integer sum takes none.

use crate::{
    errors::MlirError,
    guards::{Element, Lowering},
    lower::map_type,
    tensor_arithmetic::{
        Generic, OperandAxes, broadcast_axes, build_expression, dynamic_sizes, empty_tensor,
        indexing_maps, iterator_types, iterators, read_type, result_extents, tensor_parts,
    },
    tensor_reduce::{append, apply, yield_value},
};

use ast_types::{BinaryOp, UnaryOp};
use melior::{
    Context,
    dialect::arith::{self, CmpfPredicate, CmpiPredicate},
    ir::{
        Block, BlockLike, Location, Type, Value, attribute::IntegerAttribute, r#type::IntegerType,
    },
};
use neuro_hir::{HirExpr, HirExprKind, HirMathOp, HirReduceOp, HirType};

/// The width a `.count()` is folded and returned in: a `u64`.
const COUNT_BITS: u32 = 64;

/// What one element of a mask operation computes from its operands' elements.
#[derive(Clone, Copy)]
enum Body {
    /// A comparison of two elements of one type.
    Compare(BinaryOp, Element),
    /// `&`, `|` or `^` of two mask elements.
    Logic(BinaryOp),
    /// `~` of a mask element.
    Not,
    /// The first element picks the second where it holds and the third where it does not.
    Select,
    /// Whether a float element is NaN; `true` widens a half-precision one first.
    IsNan { half: bool },
}

/// Lower `expression` when it is a mask operation, `None` for anything else.
pub(crate) fn build_mask<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    expression: &HirExpr,
    scope: &[(String, Value<'c, 'a>)],
    lowering: &Lowering<'c, 'a>,
) -> Result<Option<Value<'c, 'a>>, MlirError> {
    let (body, operands): (Body, Vec<&HirExpr>) = match &expression.kind {
        HirExprKind::Binary { op, left, right } if op.is_comparison() => {
            let element = element_of(&left.ty);
            let kind = match element {
                HirType::Bool => Element::Unsigned(1),
                other => match Element::computed(other) {
                    Some(kind) => kind,
                    None => return Ok(None),
                },
            };
            (Body::Compare(*op, kind), vec![left, right])
        }
        HirExprKind::Binary {
            op: op @ (BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor),
            left,
            right,
        } => (Body::Logic(*op), vec![left, right]),
        HirExprKind::Unary {
            op: UnaryOp::BitNot,
            operand,
        } => (Body::Not, vec![operand]),
        HirExprKind::TensorSelect {
            mask,
            on_true,
            on_false,
        } => (Body::Select, vec![mask, on_true, on_false]),
        HirExprKind::Math {
            op: HirMathOp::IsNan,
            operand,
            ..
        } => {
            let half = matches!(element_of(&operand.ty), HirType::F16 | HirType::BF16);
            (Body::IsNan { half }, vec![operand])
        }
        _ => return Ok(None),
    };
    elementwise(
        context, location, block, expression, &operands, scope, lowering, body,
    )
}

/// The element type of an operand: a tensor's element, or a scalar itself.
fn element_of(ty: &HirType) -> &HirType {
    match read_type(ty) {
        HirType::Tensor { element, .. } => element,
        other => other,
    }
}

/// One `linalg.generic` computing `body` at every point of `expression`'s shape from
/// `operands`, each broadcast up to it.
#[expect(
    clippy::too_many_arguments,
    reason = "the lowering's shared context, then the operation itself"
)]
fn elementwise<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    expression: &HirExpr,
    operands: &[&HirExpr],
    scope: &[(String, Value<'c, 'a>)],
    lowering: &Lowering<'c, 'a>,
    body: Body,
) -> Result<Option<Value<'c, 'a>>, MlirError> {
    let Some((result_element, result_shape)) = tensor_parts(&expression.ty) else {
        return Ok(None);
    };
    let mut values = Vec::with_capacity(operands.len());
    let mut walks: Vec<OperandAxes> = Vec::with_capacity(operands.len());
    let mut slots = Vec::with_capacity(operands.len() + 1);
    for operand in operands {
        let element = element_of(&operand.ty);
        let Some(axes) = broadcast_axes(&operand.ty, element, result_shape) else {
            return Ok(None);
        };
        let Some(value) = build_expression(context, location, block, operand, scope, lowering)?
        else {
            return Ok(None);
        };
        values.push(value);
        walks.push(axes);
        slots.push((map_type(context, element)?, location));
    }
    let pairs: Vec<(Value<'c, 'a>, &OperandAxes)> = values.iter().copied().zip(&walks).collect();
    let Some(extents) = result_extents(context, location, block, result_shape, &pairs)? else {
        return Ok(None);
    };
    let tensor_type = map_type(context, &expression.ty)?;
    slots.push((map_type(context, result_element)?, location));
    let destination = append(
        block,
        empty_tensor(location, tensor_type, &dynamic_sizes(&extents))?,
    )?;

    let generic_block = Block::new(&slots);
    let arguments = (0..operands.len())
        .map(|index| Ok(generic_block.argument(index)?.into()))
        .collect::<Result<Vec<Value>, MlirError>>()?;
    let value = element_value(context, location, &generic_block, body, &arguments)?;
    yield_value(&generic_block, location, value)?;

    let rank = result_shape.len();
    let written: OperandAxes = Some((0..rank).map(Some).collect());
    let mut maps: Vec<&OperandAxes> = walks.iter().collect();
    maps.push(&written);
    apply(
        context,
        location,
        block,
        Generic {
            inputs: &values,
            destination,
            indexing_maps: indexing_maps(context, rank, &maps)?,
            iterators: iterator_types(context, rank, 0)?,
        },
        tensor_type,
        generic_block,
    )
    .map(Some)
}

/// `body` over one point's operand elements, appended to `block`.
fn element_value<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    body: Body,
    arguments: &[Value<'c, '_>],
) -> Result<Value<'c, 'a>, MlirError> {
    let wide = Type::float32(context);
    let widen = |value| append(block, arith::extf(value, wide, location));
    match (body, arguments) {
        (Body::Compare(op, kind), [lhs, rhs]) => {
            let (lhs, rhs) = match kind {
                Element::Half => (widen(*lhs)?, widen(*rhs)?),
                _ => (*lhs, *rhs),
            };
            let operation = match kind {
                Element::Float | Element::Half => {
                    arith::cmpf(context, float_predicate(op), lhs, rhs, location)
                }
                Element::Signed(_) => {
                    arith::cmpi(context, integer_predicate(op, true), lhs, rhs, location)
                }
                Element::Unsigned(_) => {
                    arith::cmpi(context, integer_predicate(op, false), lhs, rhs, location)
                }
            };
            append(block, operation)
        }
        (Body::Logic(op), [lhs, rhs]) => append(
            block,
            match op {
                BinaryOp::BitAnd => arith::andi(*lhs, *rhs, location),
                BinaryOp::BitOr => arith::ori(*lhs, *rhs, location),
                _ => arith::xori(*lhs, *rhs, location),
            },
        ),
        (Body::Not, [value]) => {
            let all = bool_constant(context, location, block, true)?;
            append(block, arith::xori(*value, all, location))
        }
        (Body::Select, [mask, on_true, on_false]) => {
            append(block, arith::select(*mask, *on_true, *on_false, location))
        }
        (Body::IsNan { half }, [value]) => {
            let value = match half {
                true => widen(*value)?,
                false => *value,
            };
            append(
                block,
                arith::cmpf(context, CmpfPredicate::Uno, value, value, location),
            )
        }
        _ => Err(MlirError::ModuleVerificationFailed),
    }
}

/// The ordered float predicate of a comparison: false wherever an operand is NaN.
fn float_predicate(op: BinaryOp) -> CmpfPredicate {
    match op {
        BinaryOp::Equal => CmpfPredicate::Oeq,
        BinaryOp::NotEqual => CmpfPredicate::One,
        BinaryOp::Less => CmpfPredicate::Olt,
        BinaryOp::LessEqual => CmpfPredicate::Ole,
        BinaryOp::Greater => CmpfPredicate::Ogt,
        _ => CmpfPredicate::Oge,
    }
}

fn integer_predicate(op: BinaryOp, signed: bool) -> CmpiPredicate {
    match (op, signed) {
        (BinaryOp::Equal, _) => CmpiPredicate::Eq,
        (BinaryOp::NotEqual, _) => CmpiPredicate::Ne,
        (BinaryOp::Less, true) => CmpiPredicate::Slt,
        (BinaryOp::Less, false) => CmpiPredicate::Ult,
        (BinaryOp::LessEqual, true) => CmpiPredicate::Sle,
        (BinaryOp::LessEqual, false) => CmpiPredicate::Ule,
        (BinaryOp::Greater, true) => CmpiPredicate::Sgt,
        (BinaryOp::Greater, false) => CmpiPredicate::Ugt,
        (_, true) => CmpiPredicate::Sge,
        (_, false) => CmpiPredicate::Uge,
    }
}

fn bool_constant<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    value: bool,
) -> Result<Value<'c, 'a>, MlirError> {
    let ty = IntegerType::new(context, 1).into();
    append(
        block,
        arith::constant(
            context,
            IntegerAttribute::new(ty, i64::from(value)).into(),
            location,
        ),
    )
}

/// `&`, `|` or `^` of two mask elements, for a compound assignment's body.
pub(crate) fn mask_logic<'c, 'a>(
    block: &'a Block<'c>,
    location: Location<'c>,
    op: BinaryOp,
    (lhs, rhs): (Value<'c, '_>, Value<'c, '_>),
) -> Result<Value<'c, 'a>, MlirError> {
    append(
        block,
        match op {
            BinaryOp::BitAnd => arith::andi(lhs, rhs, location),
            BinaryOp::BitOr => arith::ori(lhs, rhs, location),
            _ => arith::xori(lhs, rhs, location),
        },
    )
}

/// Lower `reduce`, a whole-tensor `.any()`, `.all()` or `.count()`, into `result`, a
/// one-element tensor, or `None` for any other reduction.
pub(crate) fn build_mask_reduce<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    reduce: &HirExpr,
    result: &HirType,
    scope: &[(String, Value<'c, 'a>)],
    lowering: &Lowering<'c, 'a>,
) -> Result<Option<Value<'c, 'a>>, MlirError> {
    let HirExprKind::TensorReduce {
        receiver,
        op,
        axis: None,
    } = &reduce.kind
    else {
        return Ok(None);
    };
    let seed = match op {
        HirReduceOp::Any => false,
        HirReduceOp::All => true,
        HirReduceOp::Count => false,
        _ => return Ok(None),
    };
    let Some((_, source_shape)) = tensor_parts(&receiver.ty) else {
        return Ok(None);
    };
    let Some(source) = build_expression(context, location, block, receiver, scope, lowering)?
    else {
        return Ok(None);
    };
    let tensor_type = map_type(context, result)?;
    let folded = match op {
        HirReduceOp::Count => IntegerType::new(context, COUNT_BITS).into(),
        _ => IntegerType::new(context, 1).into(),
    };
    let seed = append(
        block,
        arith::constant(
            context,
            IntegerAttribute::new(folded, i64::from(seed)).into(),
            location,
        ),
    )?;
    let empty = append(block, empty_tensor(location, tensor_type, &[])?)?;

    // The result's one axis, then every source axis, folded in row-major order.
    let result_axes: OperandAxes = Some(vec![Some(0)]);
    let fill = Block::new(&[(folded, location), (folded, location)]);
    let filled = fill.argument(0)?.into();
    yield_value(&fill, location, filled)?;
    let seeded = apply(
        context,
        location,
        block,
        Generic {
            inputs: &[seed],
            destination: empty,
            indexing_maps: indexing_maps(context, 1, &[&None, &result_axes])?,
            iterators: iterator_types(context, 1, 0)?,
        },
        tensor_type,
        fill,
    )?;

    let space = source_shape.len() + 1;
    let walk: OperandAxes = Some((1..space).map(Some).collect());
    let reduced: Vec<bool> = (0..space).map(|dimension| dimension > 0).collect();
    let bit = IntegerType::new(context, 1).into();
    let step = Block::new(&[(bit, location), (folded, location)]);
    let element: Value = step.argument(0)?.into();
    let accumulator: Value = step.argument(1)?.into();
    let next = match op {
        HirReduceOp::Any => append(&step, arith::ori(accumulator, element, location))?,
        HirReduceOp::All => append(&step, arith::andi(accumulator, element, location))?,
        _ => {
            let one = append(&step, arith::extui(element, folded, location))?;
            append(&step, arith::addi(accumulator, one, location))?
        }
    };
    yield_value(&step, location, next)?;
    apply(
        context,
        location,
        block,
        Generic {
            inputs: &[source],
            destination: seeded,
            indexing_maps: indexing_maps(context, space, &[&walk, &result_axes])?,
            iterators: iterators(context, &reduced)?,
        },
        tensor_type,
        step,
    )
    .map(Some)
}
