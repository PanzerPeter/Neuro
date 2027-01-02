// Folding a float run in lanes, and the halving tree that combines them.

use melior::Context;
use melior::dialect::arith::{self, CmpiPredicate};
use melior::ir::attribute::FloatAttribute;
use melior::ir::operation::OperationBuilder;
use melior::ir::r#type::RankedTensorType;
use melior::ir::{Block, BlockLike, Identifier, Location, Region, RegionLike, Type, Value};
use neuro_hir::SHORT_LANES;

use crate::errors::MlirError;
use crate::tensor_arithmetic::{
    Extent, Generic, dynamic_sizes, empty_tensor, indexing_maps, iterator_types, multiply,
    parse_attribute, shape_type,
};
use crate::tensor_layout::linalg_index;

use super::{Lanes, Run, append, apply, fold_step, index_constant, kept_extents, yield_value};

impl<'c> Lanes<'_, 'c, '_> {
    /// The type of a partials tensor of extents `shape`.
    pub(super) fn partials_type(&self, shape: &[Option<usize>]) -> Type<'c> {
        shape_type(self.element_type, shape)
    }

    /// Run position `row * width + lane` folded into `carried`. A `ragged` row may
    /// end before the lanes do: past the run's end the lane keeps `carried`.
    pub(super) fn fold_row<'b>(
        &self,
        block: &'b Block<'c>,
        kept: &[Value<'c, '_>],
        lane: Value<'c, '_>,
        row: Value<'c, '_>,
        carried: Value<'c, '_>,
        ragged: bool,
    ) -> Result<Value<'c, 'b>, MlirError> {
        let (context, location) = (self.context, self.location);
        let width = index_constant(context, location, block, self.width)?;
        let scaled = append(block, arith::muli(row, width, location))?;
        let position = append(block, arith::addi(scaled, lane, location))?;
        let read = |at| {
            read_run(
                context,
                location,
                block,
                self.source,
                self.run,
                self.dims,
                kept,
                at,
                self.element_type,
            )
        };
        if !ragged {
            return fold_step(
                context,
                location,
                block,
                self.fold,
                read(position)?,
                carried,
            );
        }
        let end = self.length.index(context, location, block)?;
        let inside = append(
            block,
            arith::cmpi(context, CmpiPredicate::Ult, position, end, location),
        )?;
        // A position past the run's end reads element 0, which a non-empty run always has. Its
        // answer is discarded below, so only that the read is in bounds matters.
        let zero = index_constant(context, location, block, 0)?;
        let at = append(block, arith::select(inside, position, zero, location))?;
        let folded = fold_step(context, location, block, self.fold, read(at)?, carried)?;
        append(block, arith::select(inside, folded, carried, location))
    }
}

/// Fold a run's lanes into a partials tensor of the result's axes and a lane axis, one GPU
/// thread per lane. Lane `l` folds run positions `l + k * width` in order while they are
/// inside the run.
///
/// Without a `seed`, lane `l` starts at run position `l`, and a dynamic run has
/// `min(length, width)` lanes, so every lane starts inside the run and no partial is a
/// placeholder: the partials are no bigger than the run needs. With one, there are always
/// `width` lanes, each starting at the seed, the fold's identity, which a lane past the run's
/// end keeps.
pub(super) fn build_lanes<'c, 'a>(
    block: &'a Block<'c>,
    lanes: &Lanes<'_, 'c, '_>,
    seed: Option<f64>,
) -> Result<Value<'c, 'a>, MlirError> {
    let (context, location, element_type) = (lanes.context, lanes.location, lanes.element_type);
    let run = lanes.run;
    let index = Type::index(context);
    let lane_count = match (lanes.length, seed) {
        (Extent::Static(_), _) | (_, Some(_)) => Extent::Static(lanes.width),
        (Extent::Dynamic(length), None) => {
            let width = index_constant(context, location, block, lanes.width)?;
            Extent::Dynamic(append(block, arith::minui(length, width, location))?)
        }
    };
    let static_lanes = match lane_count {
        Extent::Static(count) => Some(count),
        Extent::Dynamic(_) => None,
    };
    let partials = run.partials(static_lanes);
    let partials_type = lanes.partials_type(&partials);
    let rank = run.result_rank + 1;
    let mut sizes = dynamic_sizes(&kept_extents(lanes.dims, run.axis));
    if let Extent::Dynamic(count) = lane_count {
        sizes.push(count);
    }
    let empty = append(block, empty_tensor(location, partials_type, &sizes)?)?;

    let body = Block::new(&[(element_type, location)]);
    // The result position, one `linalg.index` per surviving source axis.
    let kept: Vec<Value> = (0..run.result_rank)
        .map(|dimension| append(&body, linalg_index(context, location, dimension)?))
        .collect::<Result<_, _>>()?;
    let lane = append(&body, linalg_index(context, location, run.result_rank)?)?;
    let (start, start_row) = match seed {
        Some(seed) => (
            append(
                &body,
                arith::constant(
                    context,
                    FloatAttribute::new(context, element_type, seed).into(),
                    location,
                ),
            )?,
            0,
        ),
        None => (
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
            1,
        ),
    };
    let first = index_constant(context, location, &body, start_row)?;
    let one = index_constant(context, location, &body, 1)?;
    let rows = match lanes.length {
        Extent::Static(length) => {
            index_constant(context, location, &body, length.div_ceil(lanes.width))?
        }
        Extent::Dynamic(_) => {
            let length = lanes.length.index(context, location, &body)?;
            let slack = index_constant(context, location, &body, lanes.width - 1)?;
            let biased = append(&body, arith::addi(length, slack, location))?;
            let width = index_constant(context, location, &body, lanes.width)?;
            append(&body, arith::divui(biased, width, location))?
        }
    };
    // Every row is whole when a static run divides into them; otherwise any may end early.
    let ragged =
        !matches!(lanes.length, Extent::Static(length) if length.is_multiple_of(lanes.width));

    let step = Block::new(&[(index, location), (element_type, location)]);
    let row: Value = step.argument(0)?.into();
    let carried: Value = step.argument(1)?.into();
    let kept_value = lanes.fold_row(&step, &kept, lane, row, carried, ragged)?;
    step.append_operation(
        OperationBuilder::new("scf.yield", location)
            .add_operands(&[kept_value])
            .build()?,
    );
    let region = Region::new();
    region.append_block(step);
    let lane_value = append(
        &body,
        OperationBuilder::new("scf.for", location)
            .add_operands(&[first, rows, one, start])
            .add_results(&[element_type])
            .add_regions([region])
            .build()?,
    )?;
    yield_value(&body, location, lane_value)?;

    let own = Some((0..rank).map(Some).collect());
    apply(
        context,
        location,
        block,
        Generic {
            inputs: &[],
            destination: empty,
            indexing_maps: indexing_maps(context, rank, &[&own])?,
            iterators: iterator_types(context, rank, 0)?,
        },
        partials_type,
        body,
    )
}

/// `lanes` with a whole-tensor source of rank above 1 collapsed to rank 1, so a run position
/// is an index rather than a division and a remainder per axis. `flat` holds the run and
/// extents the collapsed lanes borrow.
pub(super) fn flattened<'r, 'c, 'a>(
    block: &'a Block<'c>,
    lanes: Lanes<'r, 'c, 'a>,
    length: usize,
    flat: &'r mut Option<(Run, [Extent<'c, 'a>; 1])>,
) -> Result<Lanes<'r, 'c, 'a>, MlirError> {
    let rank = lanes.run.extents.len();
    if lanes.run.axis.is_some() || rank == 1 {
        return Ok(lanes);
    }
    let (context, location) = (lanes.context, lanes.location);
    let reassociation = (0..rank).map(|d| d.to_string()).collect::<Vec<_>>();
    let flat_type = RankedTensorType::new(&[length as u64], lanes.element_type, None).into();
    let source = append(
        block,
        OperationBuilder::new("tensor.collapse_shape", location)
            .add_operands(&[lanes.source])
            .add_attributes(&[(
                Identifier::new(context, "reassociation"),
                parse_attribute(context, &format!("[[{}]]", reassociation.join(", ")))?,
            )])
            .add_results(&[flat_type])
            .build()?,
    )?;
    let (run, dims) = flat.insert((
        Run {
            extents: vec![Some(length)],
            axis: None,
            result_rank: 1,
        },
        [Extent::Static(length)],
    ));
    Ok(Lanes {
        source,
        run,
        dims,
        length: Extent::Static(length),
        ..lanes
    })
}

/// The lanes of `partials` combined by halving into `destination`, one result element per
/// point: for `s = SHORT_LANES / 2, ..., 2, 1` in turn, lane `l` takes in lane `l + s` for
/// every `l < s`. `lane_at` is the partials' lane axis and how many leading result axes index
/// the partials. The lanes are read with `tensor.extract`, so the partials are no operand for
/// the elementwise fusion to fold the lane pass into, which on a GPU keeps the lanes on their
/// own threads.
pub(super) fn build_tree<'c, 'a>(
    block: &'a Block<'c>,
    lanes: &Lanes<'_, 'c, 'a>,
    partials: Value<'c, 'a>,
    (lane_axis, kept): (usize, usize),
    (destination, tensor_type): (Value<'c, 'a>, Type<'c>),
    rank: usize,
) -> Result<Value<'c, 'a>, MlirError> {
    let (context, location, element_type) = (lanes.context, lanes.location, lanes.element_type);
    let body = Block::new(&[(element_type, location)]);
    let mut at: Vec<Value> = (0..kept)
        .map(|dimension| append(&body, linalg_index(context, location, dimension)?))
        .collect::<Result<_, MlirError>>()?;
    at.insert(lane_axis, index_constant(context, location, &body, 0)?);
    let mut values = Vec::with_capacity(SHORT_LANES);
    for lane in 0..SHORT_LANES {
        at[lane_axis] = index_constant(context, location, &body, lane)?;
        let mut operands = vec![partials];
        operands.extend(at.iter().copied());
        values.push(append(
            &body,
            OperationBuilder::new("tensor.extract", location)
                .add_operands(&operands)
                .add_results(&[element_type])
                .build()?,
        )?);
    }
    let mut stride = SHORT_LANES / 2;
    while stride > 0 {
        for lane in 0..stride {
            values[lane] = fold_step(
                context,
                location,
                &body,
                lanes.fold,
                values[lane + stride],
                values[lane],
            )?;
        }
        stride /= 2;
    }
    yield_value(&body, location, values[0])?;
    let own = Some((0..rank).map(Some).collect());
    apply(
        context,
        location,
        block,
        Generic {
            inputs: &[],
            destination,
            indexing_maps: indexing_maps(context, rank, &[&own])?,
            iterators: iterator_types(context, rank, 0)?,
        },
        tensor_type,
        body,
    )
}

/// The source element at run position `position` of the run whose result position is
/// `kept`: along the reduced axis for an axis reduction, and row-major through every axis
/// for a whole-tensor one. `dims` are the source's extents, read at run time where dynamic.
#[expect(
    clippy::too_many_arguments,
    reason = "the builder's context, location and block travel beside the run's operands, so a parameter struct would only rename them"
)]
pub(super) fn read_run<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    at: &'a Block<'c>,
    source: Value<'c, '_>,
    run: &Run,
    dims: &[Extent<'c, '_>],
    kept: &[Value<'c, '_>],
    position: Value<'c, '_>,
    element_type: Type<'c>,
) -> Result<Value<'c, 'a>, MlirError> {
    let mut operands: Vec<Value> = vec![source];
    match run.axis {
        // `kept` holds one index per surviving axis, in order, so axis `i` past the reduced
        // one is `kept[i - 1]`.
        Some(axis) => operands.extend((0..dims.len()).map(|i| match i.cmp(&axis) {
            std::cmp::Ordering::Less => kept[i],
            std::cmp::Ordering::Equal => position,
            std::cmp::Ordering::Greater => kept[i - 1],
        })),
        None => {
            // An axis's coordinate is the position divided by the product of the extents after
            // it, modulo its own extent.
            let mut strides = vec![Extent::Static(1); dims.len()];
            let mut stride = Extent::Static(1);
            for (slot, extent) in strides.iter_mut().zip(dims).rev() {
                *slot = stride;
                stride = multiply(context, location, at, (stride, *extent))?;
            }
            for (axis, (stride, extent)) in strides.iter().zip(dims).enumerate() {
                let mut coordinate = position;
                if !matches!(stride, Extent::Static(1)) {
                    let divisor = stride.index(context, location, at)?;
                    coordinate = append(at, arith::divui(coordinate, divisor, location))?;
                }
                if axis > 0 {
                    let modulus = extent.index(context, location, at)?;
                    coordinate = append(at, arith::remui(coordinate, modulus, location))?;
                }
                operands.push(coordinate);
            }
        }
    }
    append(
        at,
        OperationBuilder::new("tensor.extract", location)
            .add_operands(&operands)
            .add_results(&[element_type])
            .build()?,
    )
}
