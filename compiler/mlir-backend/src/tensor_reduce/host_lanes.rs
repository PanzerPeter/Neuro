// The host's nesting of the same lanes: rows outside, adjacent elements folded into adjacent
// partials, which vectorizes.

use melior::dialect::arith;
use melior::ir::attribute::FloatAttribute;
use melior::ir::operation::OperationBuilder;
use melior::ir::r#type::RankedTensorType;
use melior::ir::{Block, BlockLike, Identifier, Region, RegionLike, Type, Value};
use neuro_hir::REDUCE_LANES;

use crate::errors::MlirError;
use crate::tensor_arithmetic::{
    Generic, OperandAxes, empty_tensor, fill_block, indexing_maps, iterator_types, iterators,
    parse_attribute,
};
use crate::tensor_layout::linalg_index;

use super::lanes::{flattened, read_run};
use super::{Lanes, append, apply, fold_block, index_constant, yield_value};

/// The most rows of lanes a host last-axis run may span and still fold lane by lane
/// ([`build_lanes`](super::lanes::build_lanes)) rather than row by row
/// ([`build_host_lanes`]). Measured: up to 16 rows the lane loop keeps each partial in a
/// register and runs 10 to 40% faster; at 64 it is four times slower.
pub(super) const HOST_LANE_ROW_LOOP_MAX_ROWS: usize = 16;

/// The host's lanes, in the same order as [`build_lanes`](super::lanes::build_lanes) but
/// nested the other way: the partials are seeded from the run's first row, then an
/// `scf.for` over the full rows runs one all-parallel `linalg.generic` over every lane at
/// once, and a last generic folds a ragged tail. Each lane still folds its own positions
/// in run order, so the bits are the device's, but the inner loop now walks lanes,
/// independent accumulators over adjacent elements, which vectorizes where one lane's
/// chain down a 16 KB stride did not. A whole-tensor source is collapsed to rank 1 first,
/// so a run position is an index rather than a division and a remainder per axis. An axis
/// reduction's generic keeps the source's own axis order (the lane in the reduced axis's
/// place), so an outer-axis reduction reads its rows contiguously, as the host fold below
/// does.
pub(super) fn build_host_lanes<'c, 'a>(
    block: &'a Block<'c>,
    lanes: Lanes<'_, 'c, 'a>,
    length: usize,
) -> Result<Value<'c, 'a>, MlirError> {
    let (context, location) = (lanes.context, lanes.location);
    let mut flat = None;
    let lanes = flattened(block, lanes, length, &mut flat)?;
    // The run is longer than the lanes, so it has a second row, ragged or not, which the
    // seed folds in at once rather than writing the partials only to read them back.
    let full = length / REDUCE_LANES;
    let ragged = !length.is_multiple_of(REDUCE_LANES);
    let constant = |value| index_constant(context, location, block, value);
    let mut partials = host_lane_pass(block, &lanes, None, (constant(1)?, full == 1))?;
    if full > 2 {
        let partials_type = lanes.partials_type(&lanes.run.host_partials(lanes.width));
        let step = Block::new(&[(Type::index(context), location), (partials_type, location)]);
        let row: Value = step.argument(0)?.into();
        let carried: Value = step.argument(1)?.into();
        let folded = host_lane_pass(&step, &lanes, Some(carried), (row, false))?;
        step.append_operation(
            OperationBuilder::new("scf.yield", location)
                .add_operands(&[folded])
                .build()?,
        );
        let region = Region::new();
        region.append_block(step);
        partials = append(
            block,
            OperationBuilder::new("scf.for", location)
                .add_operands(&[constant(2)?, constant(full)?, constant(1)?, partials])
                .add_results(&[partials_type])
                .add_regions([region])
                .build()?,
        )?;
    }
    if ragged && full > 1 {
        partials = host_lane_pass(block, &lanes, Some(partials), (constant(full)?, true))?;
    }
    Ok(partials)
}

/// The host's `SHORT_LANES` lanes over a static run of `length`, at least one row of lanes
/// long, in the same order as [`build_lanes`](super::lanes::build_lanes) with a seed: the partials (the source's shape,
/// the lanes in the reduced axis's place) start at `seed`, one generic folds every whole row
/// of lanes, and a last pass folds a ragged tail. The whole rows are the source reshaped so
/// the run axis splits into (row, lane): the generic's loops then nest row outside lane, and
/// its inner loop adds adjacent elements into adjacent partials, which vectorizes.
///
/// Returns the partials and where the tree finds a lane: (the lane axis, how many result axes
/// index the partials).
pub(super) fn build_host_short<'c, 'a>(
    block: &'a Block<'c>,
    lanes: Lanes<'_, 'c, 'a>,
    length: usize,
    seed: f64,
) -> Result<(Value<'c, 'a>, (usize, usize)), MlirError> {
    let whole = lanes.run.axis.is_none();
    let mut flat = None;
    let lanes = flattened(block, lanes, length, &mut flat)?;
    let (context, location, element_type) = (lanes.context, lanes.location, lanes.element_type);
    let width = lanes.width;
    let extents: Vec<usize> = lanes.run.extents.iter().flatten().copied().collect();
    let rank = extents.len();
    let axis = lanes.run.axis.unwrap_or(0);
    let shape = lanes.run.host_partials(width);
    let partials_type = lanes.partials_type(&shape);
    let own: OperandAxes = Some((0..rank).map(Some).collect());

    let seed = append(
        block,
        arith::constant(
            context,
            FloatAttribute::new(context, element_type, seed).into(),
            location,
        ),
    )?;
    let empty = append(block, empty_tensor(location, partials_type, &[])?)?;
    let mut partials = apply(
        context,
        location,
        block,
        Generic {
            inputs: &[seed],
            destination: empty,
            indexing_maps: indexing_maps(context, rank, &[&None, &own])?,
            iterators: iterator_types(context, rank, 0)?,
        },
        partials_type,
        fill_block(location, element_type)?,
    )?;

    let full = length / width;
    let list = |values: &[usize]| {
        values
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut whole_rows = lanes.source;
    if !length.is_multiple_of(width) {
        let mut sizes = extents.clone();
        sizes[axis] = full * width;
        let slice_type = RankedTensorType::new(
            &sizes.iter().map(|&n| n as u64).collect::<Vec<_>>(),
            element_type,
            None,
        )
        .into();
        whole_rows = append(
            block,
            OperationBuilder::new("tensor.extract_slice", location)
                .add_operands(&[whole_rows])
                .add_attributes(&[
                    (
                        Identifier::new(context, "operandSegmentSizes"),
                        parse_attribute(context, "array<i32: 1, 0, 0, 0>")?,
                    ),
                    (
                        Identifier::new(context, "static_offsets"),
                        parse_attribute(context, &format!("array<i64: {}>", list(&vec![0; rank])))?,
                    ),
                    (
                        Identifier::new(context, "static_sizes"),
                        parse_attribute(context, &format!("array<i64: {}>", list(&sizes)))?,
                    ),
                    (
                        Identifier::new(context, "static_strides"),
                        parse_attribute(context, &format!("array<i64: {}>", list(&vec![1; rank])))?,
                    ),
                ])
                .add_results(&[slice_type])
                .build()?,
        )?;
    }
    // The run axis splits into (row, lane); every other axis keeps its place, one further
    // along past the run axis.
    let mut split = extents.clone();
    split.splice(axis..=axis, [full, width]);
    let reassociation = (0..rank)
        .map(|d| match d.cmp(&axis) {
            std::cmp::Ordering::Less => format!("[{d}]"),
            std::cmp::Ordering::Equal => format!("[{d}, {}]", d + 1),
            std::cmp::Ordering::Greater => format!("[{}]", d + 1),
        })
        .collect::<Vec<_>>()
        .join(", ");
    let split_type = RankedTensorType::new(
        &split.iter().map(|&n| n as u64).collect::<Vec<_>>(),
        element_type,
        None,
    )
    .into();
    let rows = append(
        block,
        OperationBuilder::new("tensor.expand_shape", location)
            .add_operands(&[whole_rows])
            .add_attributes(&[
                (
                    Identifier::new(context, "reassociation"),
                    parse_attribute(context, &format!("[{reassociation}]"))?,
                ),
                (
                    Identifier::new(context, "static_output_shape"),
                    parse_attribute(context, &format!("array<i64: {}>", list(&split)))?,
                ),
            ])
            .add_results(&[split_type])
            .build()?,
    )?;
    let space = rank + 1;
    let walk: OperandAxes = Some((0..space).map(Some).collect());
    let written: OperandAxes = Some((0..space).filter(|&d| d != axis).map(Some).collect());
    let reduced: Vec<bool> = (0..space).map(|d| d == axis).collect();
    partials = apply(
        context,
        location,
        block,
        Generic {
            inputs: &[rows],
            destination: partials,
            indexing_maps: indexing_maps(context, space, &[&walk, &written])?,
            iterators: iterators(context, &reduced)?,
        },
        partials_type,
        fold_block(context, location, element_type, lanes.fold)?,
    )?;
    if !length.is_multiple_of(width) {
        let row = index_constant(context, location, block, full)?;
        partials = host_lane_pass(block, &lanes, Some(partials), (row, true))?;
    }
    Ok((partials, (axis, if whole { 0 } else { rank - 1 })))
}

/// One host generic over the partials folding run row `row` (`ragged` when it may end
/// before the lanes do) into each lane of `from`, or into each lane's first element when
/// there is no `from` yet.
fn host_lane_pass<'c, 'b>(
    at: &'b Block<'c>,
    lanes: &Lanes<'_, 'c, '_>,
    from: Option<Value<'c, '_>>,
    (row, ragged): (Value<'c, '_>, bool),
) -> Result<Value<'c, 'b>, MlirError> {
    let (context, location, element_type) = (lanes.context, lanes.location, lanes.element_type);
    let run = lanes.run;
    let shape = run.host_partials(lanes.width);
    let rank = shape.len();
    let partials_type = lanes.partials_type(&shape);
    // The partials keep the source's axes, so the lane is the reduced axis's dimension and
    // every other dimension is the source axis it names.
    let lane_dimension = run.axis.unwrap_or(0);
    let body = Block::new(&[(element_type, location)]);
    let kept: Vec<Value> = (0..rank)
        .filter(|&dimension| dimension != lane_dimension)
        .map(|dimension| append(&body, linalg_index(context, location, dimension)?))
        .collect::<Result<_, MlirError>>()?;
    let lane = append(&body, linalg_index(context, location, lane_dimension)?)?;
    let (destination, carried) = match from {
        Some(from) => (from, body.argument(0)?.into()),
        None => (
            append(at, empty_tensor(location, partials_type, &[])?)?,
            read_run(
                context,
                location,
                &body,
                lanes.source,
                run,
                lanes.dims,
                &kept,
                lane,
                element_type,
            )?,
        ),
    };
    let value = lanes.fold_row(&body, &kept, lane, row, carried, ragged)?;
    yield_value(&body, location, value)?;
    let own = Some((0..rank).map(Some).collect());
    apply(
        context,
        location,
        at,
        Generic {
            inputs: &[],
            destination,
            indexing_maps: indexing_maps(context, rank, &[&own])?,
            iterators: iterator_types(context, rank, 0)?,
        },
        partials_type,
        body,
    )
}
