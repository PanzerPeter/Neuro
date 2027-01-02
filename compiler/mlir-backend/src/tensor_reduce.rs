// `.sum()`, `.mean()`, `.max()` and `.min()` as `linalg`, for host and GPU bodies.
//
// A float run folds in the language's order (`neuro_hir::SHORT_LANES`): 32 lanes, lane `l`
// folding run positions `l, l + 32, ...` from the fold's identity (`-0.0` for a sum, which every
// float survives unchanged, and a NaN for `.max()` / `.min()`, which every number replaces),
// then a halving tree over the lanes. On a GPU (`build_lanes`) one all-parallel generic over
// the result's axes and the 32 lanes runs one thread per lane, each an `scf.for` over its rows,
// so a warp's adjacent threads read adjacent elements. On the host (`build_host_short`) the
// run axis is reshaped into (row, lane) and one generic folds every whole row with the lane
// loop innermost, adjacent elements into adjacent partials, which vectorizes; a ragged tail
// row folds in one more pass. The tree (`build_tree`) is one all-parallel generic per result
// element that reads the 32 lanes with `tensor.extract`, so the partials are no operand the
// elementwise fusion could fold the lane pass into. A whole-tensor reduction writes a
// one-element tensor (its one parallel axis has extent 1), since a GPU body returns buffers
// only.
//
// A run longer than `REDUCE_LANES` first folds in 4096 lanes: one more all-parallel generic
// over the result's axes and a lane axis, one GPU thread per lane, each running an `scf.for`
// over its run positions `lane, lane + REDUCE_LANES, ...` into a partials tensor, whose lane
// axis is then a run of 4096 for the 32 lanes above. The host takes the same order nested the
// other way (`build_host_lanes`): an `scf.for` over the run's rows of lanes outside one
// all-parallel generic per row over every lane, the partials in the source's own layout.
//
// An integer reduction folds left to right in one `linalg.generic` whose index space is the
// result's axes followed by the reduced ones, seeded with 0 (a sum) or the run's first element
// (`.max()` / `.min()`), a sum carrying the host's overflow check: where an overflow is caught
// depends on the order of the additions.
//
// A dynamic float run may be longer than `REDUCE_LANES`, and the shape it folds in is decided
// at run time, so it always takes the 4096-lane pass, with `min(length, REDUCE_LANES)` lanes.
// Every lane starts inside the run, so the lanes of a short run are its elements in order, and
// the 32 lanes after give a short static run's bits. A mean divides by the run-time count; an
// integer mean divides as integer `/` does.

mod host_lanes;
mod lanes;

use crate::errors::MlirError;
use crate::guards::{At, Element, Lowering, Side};
use crate::lower::map_type;
use crate::tensor_arithmetic::{
    Extent, Generic, OperandAxes, build_expression, cast_elements, dynamic_sizes, empty_tensor,
    fill_block, generic_op, half_precision, indexing_maps, iterator_types, iterators, multiply,
    result_extents, tensor_parts, with_element,
};
use crate::tensor_mask::build_mask_reduce;
use crate::tensor_position::build_position;
use crate::tensor_sort::precedes;

use ast_types::BinaryOp;
use host_lanes::{HOST_LANE_ROW_LOOP_MAX_ROWS, build_host_lanes, build_host_short};
use lanes::{build_lanes, build_tree};
use melior::Context;
use melior::dialect::arith;
use melior::ir::attribute::{FloatAttribute, IntegerAttribute};
use melior::ir::operation::OperationBuilder;
use melior::ir::r#type::IntegerType;
use melior::ir::{Block, BlockLike, Location, Region, RegionLike, Type, Value, ValueLike};
use neuro_hir::{HirExpr, HirExprKind, HirReduceOp, HirType, REDUCE_LANES, SHORT_LANES};

/// How many region arguments a fold body takes: the source element, then the accumulator.
const FOLD_BODY_ARGUMENTS: usize = 2;

/// The seed of a sum: adding it to any float gives that float back, `-0.0` included.
const SUM_SEED: f64 = -0.0;

/// Lower `reduce`, a `TensorReduce`, into a tensor of type `result`: the reduction's own
/// type for an axis, or a one-element tensor for a whole-tensor reduction.
pub(crate) fn build_reduce<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    reduce: &HirExpr,
    result: &HirType,
    scope: &[(String, Value<'c, 'a>)],
    lowering: &Lowering<'c, 'a>,
) -> Result<Option<Value<'c, 'a>>, MlirError> {
    let HirExprKind::TensorReduce { receiver, op, axis } = &reduce.kind else {
        return Ok(None);
    };
    if matches!(op, HirReduceOp::Any | HirReduceOp::All | HirReduceOp::Count) {
        return build_mask_reduce(context, location, block, reduce, result, scope, lowering);
    }
    if matches!(op, HirReduceOp::ArgMax | HirReduceOp::ArgMin) {
        return build_position(context, location, block, reduce, result, scope, lowering);
    }
    let (Some((element, source_shape)), Some((_, extents))) =
        (tensor_parts(&receiver.ty), tensor_parts(result))
    else {
        return Ok(None);
    };
    // A half-precision run folds in `f32` and is rounded once at the end, so a long sum
    // does not stall where one more element no longer changes a 16-bit total.
    let half = half_precision(element);
    let wide = HirType::F32;
    let narrow = element;
    let (element, folded_type) = match half {
        true => (&wide, with_element(result, &wide)),
        false => (element, result.clone()),
    };
    let Some(layout) = ReduceLayout::new(source_shape, extents, *axis) else {
        return Ok(None);
    };
    let Some(kind) = Element::of(element) else {
        return Ok(None);
    };
    let Some(source) = build_expression(context, location, block, receiver, scope, lowering)?
    else {
        return Ok(None);
    };
    let source = match half {
        true => cast_elements(
            context,
            location,
            block,
            source,
            (narrow, &with_element(&receiver.ty, &wide)),
        )?,
        false => source,
    };
    // The run-time extent of every source axis, and of the run each result element folds.
    let dims = source_extents(context, location, block, source, source_shape)?;
    let length = run_length(context, location, block, &dims, *axis)?;

    let tensor_type = map_type(context, &folded_type)?;
    let element_type = map_type(context, element)?;
    let fold = Fold {
        lowering,
        op: *op,
        kind,
        offset: reduce.span.start,
    };
    // A float run past `REDUCE_LANES` folds in lanes. A dynamic run may be that long, so it
    // always does, with as many lanes as its length needs: a short run's lanes are its elements,
    // in the order the sequential fold takes them, so the bits are the same.
    let laned = kind == Element::Float
        && match length {
            Extent::Static(length) => length > REDUCE_LANES,
            Extent::Dynamic(_) => true,
        };
    let (source, layout) = match layout.lanes {
        Some(ref run) if laned => {
            let static_source = source_shape.iter().all(Option::is_some);
            let lanes = Lanes {
                context,
                location,
                source,
                run,
                dims: &dims,
                length,
                fold: &fold,
                element_type,
                width: REDUCE_LANES,
            };
            // A last-axis run of a few rows folds lane by lane on the host too: the same
            // order, so the same bits, with each partial kept in a register.
            let few_rows = match length {
                Extent::Static(length) => {
                    length.div_ceil(REDUCE_LANES) <= HOST_LANE_ROW_LOOP_MAX_ROWS
                        && run.axis.is_some_and(|axis| axis + 1 == run.extents.len())
                }
                Extent::Dynamic(_) => false,
            };
            let host_length = match (lowering.side, length) {
                (Side::Host(_), Extent::Static(length)) if static_source && !few_rows => {
                    Some(length)
                }
                _ => None,
            };
            let (partials, (shape, axis)) = match host_length {
                Some(length) => (
                    build_host_lanes(block, lanes, length)?,
                    (run.host_partials(REDUCE_LANES), run.axis),
                ),
                None => {
                    let count = match length {
                        Extent::Static(_) => Some(REDUCE_LANES),
                        Extent::Dynamic(_) => None,
                    };
                    (
                        build_lanes(block, &lanes, None)?,
                        (run.partials(count), Some(run.result_rank)),
                    )
                }
            };
            let Some(partial_layout) = ReduceLayout::new(&shape, extents, axis) else {
                return Ok(None);
            };
            (partials, partial_layout)
        }
        _ => (source, layout),
    };
    let parallel = layout.result_rank;
    let result_axes: OperandAxes = Some((0..parallel).map(Some).collect());
    // The result's dynamic axes are the source's kept ones, in order. A whole-tensor result is
    // one static element.
    let empty = block
        .append_operation(empty_tensor(
            location,
            tensor_type,
            &dynamic_sizes(&kept_extents(&dims, *axis)),
        )?)
        .result(0)?
        .into();

    let folded = match kind {
        // A float run folds in `SHORT_LANES` lanes and a halving tree, the language's order:
        // the run itself, or the lane totals a long run left above.
        Element::Float => {
            let Some(run) = layout.lanes.as_ref() else {
                return Ok(None);
            };
            let dims = source_extents(context, location, block, source, &run.extents)?;
            let length = run_length(context, location, block, &dims, run.axis)?;
            let lanes = Lanes {
                context,
                location,
                source,
                run,
                dims: &dims,
                length,
                fold: &fold,
                element_type,
                width: SHORT_LANES,
            };
            let seed = match op {
                HirReduceOp::Sum | HirReduceOp::Mean => SUM_SEED,
                _ => f64::NAN,
            };
            let static_run = run.extents.iter().all(Option::is_some);
            let (partials, lane_at) = match (lowering.side, length) {
                (Side::Host(_), Extent::Static(length)) if static_run && length >= SHORT_LANES => {
                    build_host_short(block, lanes, length, seed)?
                }
                _ => (
                    build_lanes(block, &lanes, Some(seed))?,
                    (run.result_rank, run.result_rank),
                ),
            };
            build_tree(
                block,
                &lanes,
                partials,
                lane_at,
                (empty, tensor_type),
                parallel,
            )?
        }
        // An integer run folds left to right, its overflow check at each step.
        _ => {
            let (seed_input, seed_axes) = match op {
                HirReduceOp::Sum | HirReduceOp::Mean => {
                    let zero = IntegerAttribute::new(element_type, 0).into();
                    (
                        append(block, arith::constant(context, zero, location))?,
                        None,
                    )
                }
                HirReduceOp::Max | HirReduceOp::Min => (source, Some(layout.first.clone())),
                HirReduceOp::Any
                | HirReduceOp::All
                | HirReduceOp::Count
                | HirReduceOp::ArgMax
                | HirReduceOp::ArgMin => return Ok(None),
            };
            let seeded = apply(
                context,
                location,
                block,
                Generic {
                    inputs: &[seed_input],
                    destination: empty,
                    indexing_maps: indexing_maps(context, parallel, &[&seed_axes, &result_axes])?,
                    iterators: iterator_types(context, parallel, 0)?,
                },
                tensor_type,
                fill_block(location, element_type)?,
            )?;

            // The host's loops nest in index-space order, so there the fold keeps the source's own
            // axis order: reducing an outer axis then reads the source row by row, its inner loop over
            // independent accumulators, rather than down a column per result element. Each element
            // still folds its run in run order, so the bits do not change. A GPU keeps the result's
            // axes first, its threads.
            let (walk, written, reduced): (OperandAxes, OperandAxes, Vec<bool>) =
                match (lowering.side, layout.axis) {
                    (Side::Host(_), Some(axis)) => (
                        Some((0..layout.space).map(Some).collect()),
                        Some((0..layout.space).filter(|&d| d != axis).map(Some).collect()),
                        (0..layout.space).map(|d| d == axis).collect(),
                    ),
                    _ => (
                        Some(layout.walk.clone()),
                        result_axes.clone(),
                        (0..layout.space).map(|d| d >= parallel).collect(),
                    ),
                };
            apply(
                context,
                location,
                block,
                Generic {
                    inputs: &[source],
                    destination: seeded,
                    indexing_maps: indexing_maps(context, layout.space, &[&walk, &written])?,
                    iterators: iterators(context, &reduced)?,
                },
                tensor_type,
                fold_block(context, location, element_type, &fold)?,
            )?
        }
    };
    let value = match *op {
        HirReduceOp::Mean => {
            let count = count_of(context, location, block, element_type, kind, length)?;
            apply(
                context,
                location,
                block,
                Generic {
                    inputs: &[count],
                    destination: folded,
                    indexing_maps: indexing_maps(context, parallel, &[&None, &result_axes])?,
                    iterators: iterator_types(context, parallel, 0)?,
                },
                tensor_type,
                mean_block(location, element_type, kind, count.r#type())?,
            )?
        }
        _ => folded,
    };
    Ok(Some(match half {
        true => cast_elements(context, location, block, value, (&wide, result))?,
        false => value,
    }))
}

/// The run-time extent of each axis of `source`, of shape `shape`: a static one as it is, a
/// dynamic one read off `source` itself.
pub(crate) fn source_extents<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    source: Value<'c, 'a>,
    shape: &[Option<usize>],
) -> Result<Vec<Extent<'c, 'a>>, MlirError> {
    let own: OperandAxes = Some((0..shape.len()).map(Some).collect());
    result_extents(context, location, block, shape, &[(source, &own)])?
        .ok_or(MlirError::ModuleVerificationFailed)
}

/// The extents a reduction's result keeps: the source's, but the reduced axis. A whole-tensor
/// reduction keeps none, its result being one static element.
pub(crate) fn kept_extents<'c, 'a>(
    dims: &[Extent<'c, 'a>],
    axis: Option<usize>,
) -> Vec<Extent<'c, 'a>> {
    match axis {
        None => Vec::new(),
        Some(axis) => dims
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != axis)
            .map(|(_, extent)| *extent)
            .collect(),
    }
}

/// How many elements one run folds: the reduced axis's extent, or every element's for a
/// whole-tensor reduction. Multiplied out at run time only when an extent is dynamic.
fn run_length<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    dims: &[Extent<'c, 'a>],
    axis: Option<usize>,
) -> Result<Extent<'c, 'a>, MlirError> {
    let reduced = match axis {
        Some(axis) => &dims[axis..=axis],
        None => dims,
    };
    reduced
        .iter()
        .try_fold(Extent::Static(1), |product, extent| {
            multiply(context, location, block, (product, *extent))
        })
}

/// `length` as the float a mean divides by, of `element`.
fn count_of<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    element: Type<'c>,
    kind: Element,
    length: Extent<'c, '_>,
) -> Result<Value<'c, 'a>, MlirError> {
    // An integer count is `i64` whatever the element: a run longer than the element's range
    // has a mean inside it, but its count does not fit there.
    let wide: Type<'c> = IntegerType::new(context, 64).into();
    let integer = kind != Element::Float;
    match length {
        Extent::Static(length) => append(
            block,
            arith::constant(
                context,
                match integer {
                    true => IntegerAttribute::new(wide, length as i64).into(),
                    false => FloatAttribute::new(context, element, length as f64).into(),
                },
                location,
            ),
        ),
        Extent::Dynamic(length) => {
            let length = append(block, arith::index_cast(length, wide, location))?;
            if integer {
                return Ok(length);
            }
            append(
                block,
                OperationBuilder::new("arith.sitofp", location)
                    .add_operands(&[length])
                    .add_results(&[element])
                    .build()?,
            )
        }
    }
}

/// What one fold step computes: the reduction, its element, and where a sum's overflow
/// check points.
struct Fold<'l, 'c, 'a> {
    lowering: &'l Lowering<'c, 'a>,
    op: HirReduceOp,
    kind: Element,
    offset: usize,
}

/// Where one reduction's index space puts each axis.
pub(crate) struct ReduceLayout {
    /// The index space's rank: the result's axes, then the reduced ones.
    pub(crate) space: usize,
    pub(crate) result_rank: usize,
    /// The index-space dimension each source axis walks during the fold.
    pub(crate) walk: Vec<Option<usize>>,
    /// Each source axis read over the result's index space when taking a run's first
    /// element: the result axis it matches, or element 0 of a reduced axis.
    pub(crate) first: Vec<Option<usize>>,
    /// The reduced source axis, `None` for a whole-tensor reduction.
    axis: Option<usize>,
    /// Where a run's elements sit, for folding a long run in lanes.
    lanes: Option<Run>,
}

/// The source shape and reduced axis, which place each run position in the source.
struct Run {
    /// The source's extents, `None` where one is dynamic.
    extents: Vec<Option<usize>>,
    /// The reduced axis; `None` for a whole-tensor reduction, whose run is the source in
    /// row-major order.
    axis: Option<usize>,
    result_rank: usize,
}

impl Run {
    /// The partials tensor's extents: the result's, then one per lane, `lanes` of them (`None`
    /// when that count is only known at run time).
    fn partials(&self, lanes: Option<usize>) -> Vec<Option<usize>> {
        let mut extents: Vec<Option<usize>> = match self.axis {
            None => vec![Some(1)],
            Some(axis) => (0..self.extents.len())
                .filter(|&i| i != axis)
                .map(|i| self.extents[i])
                .collect(),
        };
        extents.push(lanes);
        extents
    }

    /// The host's partials tensor of `width` lanes: the source's shape with a lane axis in the
    /// reduced axis's place, or the lanes alone for a whole-tensor reduction. Reducing it along
    /// that axis is then the source's own reduction, its loops walking the lanes in order.
    fn host_partials(&self, width: usize) -> Vec<Option<usize>> {
        let Some(axis) = self.axis else {
            return vec![Some(width)];
        };
        let mut extents = self.extents.clone();
        extents[axis] = Some(width);
        extents
    }
}

impl ReduceLayout {
    /// `None` for a source that does not reduce to the result shape it implies.
    pub(crate) fn new(
        source: &[Option<usize>],
        result: &[Option<usize>],
        axis: Option<usize>,
    ) -> Option<Self> {
        let rank = source.len();
        let Some(axis) = axis else {
            // One parallel axis of extent 1, then every source axis reduced.
            return (result == [Some(1)]).then(|| Self {
                space: rank + 1,
                result_rank: 1,
                walk: (1..=rank).map(Some).collect(),
                first: vec![None; rank],
                axis: None,
                lanes: Some(Run {
                    extents: source.to_vec(),
                    axis: None,
                    result_rank: 1,
                }),
            });
        };
        if axis >= rank {
            return None;
        }
        let kept: Vec<Option<usize>> = (0..rank)
            .filter(|&i| i != axis)
            .map(|i| source[i])
            .collect();
        if kept != result {
            return None;
        }
        let result_axis = |i: usize| (i != axis).then(|| if i < axis { i } else { i - 1 });
        Some(Self {
            space: rank,
            result_rank: rank - 1,
            walk: (0..rank)
                .map(|i| Some(result_axis(i).unwrap_or(rank - 1)))
                .collect(),
            first: (0..rank).map(result_axis).collect(),
            axis: Some(axis),
            lanes: Some(Run {
                extents: source.to_vec(),
                axis: Some(axis),
                result_rank: rank - 1,
            }),
        })
    }
}

/// One run's lanes: the source they read, the run they cover, and the fold they run.
#[derive(Clone, Copy)]
struct Lanes<'r, 'c, 'v> {
    context: &'c Context,
    location: Location<'c>,
    source: Value<'c, 'v>,
    run: &'r Run,
    /// The run-time extent of each source axis.
    dims: &'r [Extent<'c, 'v>],
    /// How many elements one run folds.
    length: Extent<'c, 'v>,
    fold: &'r Fold<'r, 'c, 'v>,
    element_type: Type<'c>,
    /// How many lanes: `REDUCE_LANES` for a long run, `SHORT_LANES` for the fold after.
    width: usize,
}

pub(crate) fn index_constant<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    at: &'a Block<'c>,
    value: usize,
) -> Result<Value<'c, 'a>, MlirError> {
    let index = Type::index(context);
    append(
        at,
        arith::constant(
            context,
            IntegerAttribute::new(index, value as i64).into(),
            location,
        ),
    )
}

/// Append one `linalg.generic` with `body` as its single block, yielding its result.
pub(crate) fn apply<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    generic: Generic<'c, '_>,
    tensor_type: Type<'c>,
    body: Block<'c>,
) -> Result<Value<'c, 'a>, MlirError> {
    let region = Region::new();
    region.append_block(body);
    Ok(block
        .append_operation(generic_op(context, location, generic, tensor_type, region)?)
        .result(0)?
        .into())
}

/// One fold step over `(element, accumulator)`. A sum adds the element to the
/// accumulator. `.max()` / `.min()` keep the element when it is a number that sorts
/// before the accumulator, or when the accumulator is NaN: the LLVM backend's sorting
/// comparator, so a NaN never wins and a NaN seed gives way to the first number.
fn fold_block<'c>(
    context: &'c Context,
    location: Location<'c>,
    element: Type<'c>,
    fold: &Fold<'_, 'c, '_>,
) -> Result<Block<'c>, MlirError> {
    let block = Block::new(&[(element, location); FOLD_BODY_ARGUMENTS]);
    let value: Value = block.argument(0)?.into();
    let carried: Value = block.argument(1)?.into();
    let folded = fold_step(context, location, &block, fold, value, carried)?;
    yield_value(&block, location, folded)?;
    Ok(block)
}

/// `value` folded into `carried`, appended to `block`. An integer sum carries the host's
/// overflow check, at the reduction.
fn fold_step<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    fold: &Fold<'_, 'c, '_>,
    value: Value<'c, '_>,
    carried: Value<'c, '_>,
) -> Result<Value<'c, 'a>, MlirError> {
    let descending = match fold.op {
        HirReduceOp::Sum | HirReduceOp::Mean => {
            let at = At {
                offset: fold.offset,
                position: None,
            };
            return fold
                .lowering
                .arith(block, BinaryOp::Add, fold.kind, (carried, value), at)?
                .ok_or(MlirError::ModuleVerificationFailed);
        }
        HirReduceOp::Max => true,
        // A mask's reductions fold in `tensor_mask.rs`, and the positions in
        // `tensor_position.rs`, never here.
        HirReduceOp::Min
        | HirReduceOp::Any
        | HirReduceOp::All
        | HirReduceOp::Count
        | HirReduceOp::ArgMax
        | HirReduceOp::ArgMin => false,
    };
    let wins = precedes(
        context,
        location,
        block,
        (value, carried),
        fold.kind,
        descending,
    )?;
    append(block, arith::select(wins, value, carried, location))
}

/// A mean's last step over `(length, total)`: the total divided by the run length. An integer
/// total divides as integer `/` does, truncating toward zero, in 64 bits beside the `i64` count.
/// The run is not empty (that is checked before the fold) and the quotient is no larger than the
/// total, so neither of `/`'s guards can fire and it narrows back without loss.
fn mean_block<'c>(
    location: Location<'c>,
    element: Type<'c>,
    kind: Element,
    count: Type<'c>,
) -> Result<Block<'c>, MlirError> {
    let block = Block::new(&[(count, location), (element, location)]);
    let length: Value = block.argument(0)?.into();
    let total: Value = block.argument(1)?.into();
    let mean = match kind {
        Element::Float | Element::Half => append(&block, arith::divf(total, length, location))?,
        Element::Signed(bits) => {
            let wide = match bits < 64 {
                true => append(&block, arith::extsi(total, count, location))?,
                false => total,
            };
            narrow(
                &block,
                location,
                element,
                bits,
                arith::divsi(wide, length, location),
            )?
        }
        Element::Unsigned(bits) => {
            let wide = match bits < 64 {
                true => append(&block, arith::extui(total, count, location))?,
                false => total,
            };
            narrow(
                &block,
                location,
                element,
                bits,
                arith::divui(wide, length, location),
            )?
        }
    };
    yield_value(&block, location, mean)?;
    Ok(block)
}

/// `quotient`, a 64-bit integer, appended to `block` and truncated to `element`'s `bits`.
fn narrow<'c, 'a>(
    block: &'a Block<'c>,
    location: Location<'c>,
    element: Type<'c>,
    bits: u32,
    quotient: melior::ir::Operation<'c>,
) -> Result<Value<'c, 'a>, MlirError> {
    let quotient = append(block, quotient)?;
    match bits < 64 {
        true => append(block, arith::trunci(quotient, element, location)),
        false => Ok(quotient),
    }
}

pub(crate) fn append<'c, 'a>(
    block: &'a Block<'c>,
    operation: melior::ir::Operation<'c>,
) -> Result<Value<'c, 'a>, MlirError> {
    Ok(block.append_operation(operation).result(0)?.into())
}

pub(crate) fn yield_value<'c>(
    block: &Block<'c>,
    location: Location<'c>,
    value: Value<'c, '_>,
) -> Result<(), MlirError> {
    block.append_operation(
        OperationBuilder::new("linalg.yield", location)
            .add_operands(&[value])
            .build()?,
    );
    Ok(())
}

#[cfg(test)]
mod tests;
