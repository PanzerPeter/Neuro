// `Tensor::concat` and `Tensor::stack` as one `linalg.generic` over the result, on the host and
// on a GPU.
//
// The body reads each result element from the part that holds it. Its position along the
// joined axis is compared with where each part ends, in order, and a nest of `scf.if` picks the
// part, so only that part is read: a part of extent 0 is never touched. A concat reads the part
// at that position less where the part starts; a stack reads it with the joined axis dropped,
// since each part fills one position of the new axis.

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
    ir::{Block, Location, Region, RegionLike, Type, Value, operation::OperationBuilder},
};
use neuro_hir::{HirExpr, HirExprKind};

/// One part of a join: its value and its shape.
struct Part<'c, 'a, 's> {
    value: Value<'c, 'a>,
    shape: &'s [Option<usize>],
}

/// Lower `join`, a `TensorJoin`, into a fresh tensor of its type.
pub(crate) fn build_join<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    join: &HirExpr,
    scope: &[(String, Value<'c, 'a>)],
    lowering: &Lowering<'c, 'a>,
) -> Result<Option<Value<'c, 'a>>, MlirError> {
    let HirExprKind::TensorJoin {
        parts,
        axis,
        new_axis,
    } = &join.kind
    else {
        return Ok(None);
    };
    let (axis, new_axis) = (*axis, *new_axis);
    let Some((element, result_shape)) = tensor_parts(&join.ty) else {
        return Ok(None);
    };
    let rank = result_shape.len();
    let part_rank = if new_axis { rank - 1 } else { rank };
    if axis >= rank || parts.is_empty() {
        return Ok(None);
    }
    let mut built = Vec::with_capacity(parts.len());
    for part in parts {
        let Some((_, shape)) = tensor_parts(&part.ty) else {
            return Ok(None);
        };
        if shape.len() != part_rank {
            return Ok(None);
        }
        let Some(value) = build_expression(context, location, block, part, scope, lowering)? else {
            return Ok(None);
        };
        built.push(Part { value, shape });
    }

    // Where each part ends along the joined axis: a running sum of their extents there.
    let mut ends: Vec<Extent> = Vec::with_capacity(built.len());
    let mut end = Extent::Static(0);
    for part in &built {
        // A stack's part fills one position; a concat's spans its own extent there.
        let length = match new_axis {
            true => Extent::Static(1),
            false => match part.shape[axis] {
                Some(extent) => Extent::Static(extent),
                None => Extent::Dynamic(dim_of(context, location, block, part.value, axis)?),
            },
        };
        end = match (end, length) {
            (Extent::Static(sum), Extent::Static(more)) => Extent::Static(sum + more),
            (sum, more) => {
                let sum = sum.index(context, location, block)?;
                let more = more.index(context, location, block)?;
                Extent::Dynamic(append(block, arith::addi(sum, more, location))?)
            }
        };
        ends.push(end);
    }

    // A dynamic result axis is the joined one, whose extent is where the last part ends, or
    // one every part has, read off the first part that is dynamic there.
    let mut extents = Vec::with_capacity(rank);
    for (dimension, extent) in result_shape.iter().enumerate() {
        if let Some(extent) = extent {
            extents.push(Extent::Static(*extent));
            continue;
        }
        if dimension == axis && !new_axis {
            extents.push(end);
            continue;
        }
        let position = match new_axis && dimension > axis {
            true => dimension - 1,
            false => dimension,
        };
        let Some(part) = built.iter().find(|part| part.shape[position].is_none()) else {
            return Ok(None);
        };
        extents.push(Extent::Dynamic(dim_of(
            context, location, block, part.value, position,
        )?));
    }

    let tensor_type = map_type(context, &join.ty)?;
    let element_type = map_type(context, element)?;
    let empty = append(
        block,
        empty_tensor(location, tensor_type, &dynamic_sizes(&extents))?,
    )?;
    let mut bounds = Vec::with_capacity(ends.len());
    for end in &ends {
        bounds.push(end.index(context, location, block)?);
    }

    let body = Block::new(&[(element_type, location)]);
    let mut coordinates = Vec::with_capacity(rank);
    for dimension in 0..rank {
        coordinates.push(append(&body, linalg_index(context, location, dimension)?)?);
    }
    let along = coordinates[axis];
    let read = Read {
        context,
        location,
        element: element_type,
        coordinates: &coordinates,
        axis,
        new_axis,
    };

    // The nest is built from the inside out: the last part is what every comparison falls
    // through to, and each earlier part wraps the nest so far in the branch it does not take.
    let last = built.len() - 1;
    let value = match last {
        0 => read.part(&body, built[0].value, None)?,
        _ => {
            let mut inner = Block::new(&[]);
            let value = read.part(&inner, built[last].value, start_of(&bounds, last))?;
            scf_yield(&inner, location, &[value])?;
            for index in (1..last).rev() {
                let outer = Block::new(&[]);
                let part = (&built[index], start_of(&bounds, index));
                let value = read.choose(&outer, part, along, bounds[index], inner)?;
                scf_yield(&outer, location, &[value])?;
                inner = outer;
            }
            read.choose(&body, (&built[0], None), along, bounds[0], inner)?
        }
    };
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

/// Where part `index` starts along the joined axis, `None` for the first, which starts at 0.
fn start_of<'c, 'a>(bounds: &[Value<'c, 'a>], index: usize) -> Option<Value<'c, 'a>> {
    index.checked_sub(1).map(|before| bounds[before])
}

/// How the body reads one element of a part at the result position it is computing.
struct Read<'c, 'v, 'x> {
    context: &'c Context,
    location: Location<'c>,
    element: Type<'c>,
    coordinates: &'x [Value<'c, 'v>],
    axis: usize,
    new_axis: bool,
}

impl<'c, 'v, 'x> Read<'c, 'v, 'x> {
    /// The element of `part` at the result position, appended to `block`. A concat's part is
    /// read along the joined axis at the position less `start`.
    fn part<'b>(
        &self,
        block: &'b Block<'c>,
        part: Value<'c, '_>,
        start: Option<Value<'c, '_>>,
    ) -> Result<Value<'c, 'b>, MlirError> {
        let mut indices: Vec<Value> = Vec::with_capacity(self.coordinates.len());
        for (dimension, &coordinate) in self.coordinates.iter().enumerate() {
            if dimension != self.axis {
                indices.push(coordinate);
                continue;
            }
            if self.new_axis {
                continue;
            }
            indices.push(match start {
                Some(start) => append(block, arith::subi(coordinate, start, self.location))?,
                None => coordinate,
            });
        }
        let mut operands = vec![part];
        operands.extend(indices);
        append(
            block,
            OperationBuilder::new("tensor.extract", self.location)
                .add_operands(&operands)
                .add_results(&[self.element])
                .build()?,
        )
    }

    /// `if along < end { part } else { otherwise }`, appended to `block`: part `part` holds the
    /// result position when it lies before the part's end, and the nest in `otherwise` decides
    /// among the later parts when it does not.
    fn choose<'b>(
        &self,
        block: &'b Block<'c>,
        (part, start): (&Part<'c, '_, '_>, Option<Value<'c, '_>>),
        along: Value<'c, '_>,
        end: Value<'c, '_>,
        otherwise: Block<'c>,
    ) -> Result<Value<'c, 'b>, MlirError> {
        let then = Block::new(&[]);
        let value = self.part(&then, part.value, start)?;
        scf_yield(&then, self.location, &[value])?;
        self.branch(block, along, end, then, otherwise)
    }

    /// The `scf.if` taking `then` when `along < end` and `otherwise` when not.
    fn branch<'b>(
        &self,
        block: &'b Block<'c>,
        along: Value<'c, '_>,
        end: Value<'c, '_>,
        then: Block<'c>,
        otherwise: Block<'c>,
    ) -> Result<Value<'c, 'b>, MlirError> {
        let before = append(
            block,
            arith::cmpi(self.context, CmpiPredicate::Ult, along, end, self.location),
        )?;
        let then_region = Region::new();
        then_region.append_block(then);
        let else_region = Region::new();
        else_region.append_block(otherwise);
        append(
            block,
            scf::r#if(
                before,
                &[self.element],
                then_region,
                else_region,
                self.location,
            ),
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::bridge::tests::{
        assert_launches_on_gpu, assert_lowered, mlir_of, operand, outlined, tensor_of,
    };
    use neuro_hir::{HirExpr, HirExprKind, HirType};
    use shared_types::Span;

    fn join(parts: &[(&str, &HirType)], axis: usize, new_axis: bool, result: &HirType) -> HirExpr {
        HirExpr::new(
            HirExprKind::TensorJoin {
                parts: parts.iter().map(|(name, ty)| operand(name, ty)).collect(),
                axis,
                new_axis,
            },
            result.clone(),
            Span::new(0, 1),
        )
    }

    /// `Tensor::concat([a, b], axis: 1)` over `[2, 3]` and `[2, 1]`: one generic whose body picks
    /// the part through an `scf.if`.
    #[test]
    fn a_concat_lowers_to_one_generic_choosing_its_part() {
        let a = tensor_of(HirType::F32, vec![Some(2), Some(3)]);
        let b = tensor_of(HirType::F32, vec![Some(2), Some(1)]);
        let result = tensor_of(HirType::F32, vec![Some(2), Some(4)]);
        let body = join(&[("a", &a), ("b", &b)], 1, false, &result);
        let program = outlined(&[("a", a), ("b", b)], body, result);
        let mlir = mlir_of(&program);
        assert!(
            mlir.contains("scf.if") && mlir.contains("linalg.generic"),
            "{mlir}"
        );
        assert_lowered(&program);
        assert_launches_on_gpu(&program);
    }

    /// Three `[?, 2]` masks stacked on a new axis 1: the result's leading axis is read off a
    /// part, and each part is read with the new axis dropped.
    #[test]
    fn a_dynamic_stack_of_masks_lowers() {
        let part = tensor_of(HirType::Bool, vec![None, Some(2)]);
        let result = tensor_of(HirType::Bool, vec![None, Some(3), Some(2)]);
        let body = join(
            &[("a", &part), ("b", &part), ("c", &part)],
            1,
            true,
            &result,
        );
        let program = outlined(
            &[("a", part.clone()), ("b", part.clone()), ("c", part)],
            body,
            result,
        );
        let mlir = mlir_of(&program);
        assert!(mlir.contains("tensor.dim"), "{mlir}");
        assert_lowered(&program);
        assert_launches_on_gpu(&program);
    }

    /// A concat whose joined axis is dynamic: the result's extent is the sum of the parts'.
    #[test]
    fn a_dynamic_joined_axis_is_the_sum_of_the_parts() {
        let a = tensor_of(HirType::I32, vec![None]);
        let b = tensor_of(HirType::I32, vec![Some(3)]);
        let result = tensor_of(HirType::I32, vec![None]);
        let body = join(&[("a", &a), ("b", &b)], 0, false, &result);
        let program = outlined(&[("a", a), ("b", b)], body, result);
        let mlir = mlir_of(&program);
        assert!(
            mlir.contains("tensor.dim") && mlir.contains("arith.addi"),
            "{mlir}"
        );
        assert_lowered(&program);
    }
}
