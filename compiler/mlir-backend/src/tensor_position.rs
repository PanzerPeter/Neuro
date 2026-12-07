// `.argmax(axis:)` and `.argmin(axis:)` as one `linalg.generic` with two destinations, on the
// host and on a GPU.
//
// The index space is the reduction's (`ReduceLayout`): the result's axes, parallel, then the
// reduced axis, so each result element is one thread folding its run in order. The fold carries
// the extreme so far and its position. Both are seeded with the run's first element and `0`, and
// an element replaces them only when it strictly precedes the extreme under `.max()` / `.min()`'s
// comparator (`precedes`): a NaN never wins, a NaN seed gives way to the first number, and at a
// tie the earlier position stays, which is the lowest. Which element wins does not depend on the
// fold order, so a long run needs none of the lane order a float sum keeps. A half-precision run
// is compared in `f32`, which holds every half exactly and orders them the same way.

use crate::{
    errors::MlirError,
    guards::{Element, Lowering},
    lower::map_type,
    tensor_arithmetic::{
        Generic, OperandAxes, build_expression, cast_elements, dynamic_sizes, empty_tensor,
        fill_block, half_precision, indexing_maps, iterator_types, iterators, tensor_parts,
        with_element,
    },
    tensor_layout::linalg_index,
    tensor_reduce::{ReduceLayout, append, apply, kept_extents, source_extents},
    tensor_sort::precedes,
};

use melior::{
    Context,
    dialect::arith,
    ir::{
        Block, BlockLike, Identifier, Location, Region, RegionLike, Type, Value,
        attribute::{DenseI32ArrayAttribute, IntegerAttribute},
        operation::OperationBuilder,
        r#type::IntegerType,
    },
};
use neuro_hir::{HirExpr, HirExprKind, HirReduceOp, HirType};

/// The width of a position: the language's index tensors hold `i32`.
const POSITION_BITS: u32 = 32;

/// Lower `reduce`, an `ArgMax` / `ArgMin` `TensorReduce`, into the `i32` tensor `result`.
pub(crate) fn build_position<'c, 'a>(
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
        axis: Some(axis),
    } = &reduce.kind
    else {
        return Ok(None);
    };
    let (Some((element, source_shape)), Some((_, extents))) =
        (tensor_parts(&receiver.ty), tensor_parts(result))
    else {
        return Ok(None);
    };
    let half = half_precision(element);
    let compared = match half {
        true => &HirType::F32,
        false => element,
    };
    let (Some(layout), Some(kind)) = (
        ReduceLayout::new(source_shape, extents, Some(*axis)),
        Element::of(compared),
    ) else {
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
            (element, &with_element(&receiver.ty, compared)),
        )?,
        false => source,
    };
    let dims = source_extents(context, location, block, source, source_shape)?;
    let sizes = dynamic_sizes(&kept_extents(&dims, Some(*axis)));
    let parallel = layout.result_rank;
    let result_axes: OperandAxes = Some((0..parallel).map(Some).collect());
    let element_type = map_type(context, compared)?;
    let position_type: Type<'c> = IntegerType::new(context, POSITION_BITS).into();
    let extremes_type = map_type(context, &with_element(result, compared))?;
    let positions_type = map_type(context, result)?;
    let seed = |tensor_type, input, input_axes: &OperandAxes, element| {
        let empty = block
            .append_operation(empty_tensor(location, tensor_type, &sizes)?)
            .result(0)?
            .into();
        apply(
            context,
            location,
            block,
            Generic {
                inputs: &[input],
                destination: empty,
                indexing_maps: indexing_maps(context, parallel, &[input_axes, &result_axes])?,
                iterators: iterator_types(context, parallel, 0)?,
            },
            tensor_type,
            fill_block(location, element)?,
        )
    };
    let extremes = seed(
        extremes_type,
        source,
        &Some(layout.first.clone()),
        element_type,
    )?;
    let zero = append(
        block,
        arith::constant(
            context,
            IntegerAttribute::new(position_type, 0).into(),
            location,
        ),
    )?;
    let positions = seed(positions_type, zero, &None, position_type)?;

    let walk: OperandAxes = Some(layout.walk.clone());
    let reduced: Vec<bool> = (0..layout.space).map(|d| d >= parallel).collect();
    let body = fold_block(
        context,
        location,
        (element_type, position_type),
        kind,
        (*op == HirReduceOp::ArgMax, parallel),
    )?;
    let region = Region::new();
    region.append_block(body);
    let fold = OperationBuilder::new("linalg.generic", location)
        .add_operands(&[source, extremes, positions])
        .add_results(&[extremes_type, positions_type])
        .add_attributes(&[
            (
                Identifier::new(context, "indexing_maps"),
                indexing_maps(context, layout.space, &[&walk, &result_axes, &result_axes])?,
            ),
            (
                Identifier::new(context, "iterator_types"),
                iterators(context, &reduced)?,
            ),
            (
                Identifier::new(context, "operandSegmentSizes"),
                DenseI32ArrayAttribute::new(context, &[1, 2]).into(),
            ),
        ])
        .add_regions([region])
        .build()?;
    Ok(Some(block.append_operation(fold).result(1)?.into()))
}

/// The fold over `(element, extreme, position)`: the element and its position along the
/// reduced index-space dimension `reduced` replace the pair when the element strictly
/// precedes the extreme, descending for `.argmax`.
fn fold_block<'c>(
    context: &'c Context,
    location: Location<'c>,
    (element, position): (Type<'c>, Type<'c>),
    kind: Element,
    (descending, reduced): (bool, usize),
) -> Result<Block<'c>, MlirError> {
    let block = Block::new(&[
        (element, location),
        (element, location),
        (position, location),
    ]);
    let value: Value = block.argument(0)?.into();
    let extreme: Value = block.argument(1)?.into();
    let held: Value = block.argument(2)?.into();
    let index = append(&block, linalg_index(context, location, reduced)?)?;
    let here = append(&block, arith::index_cast(index, position, location))?;
    let wins = precedes(
        context,
        location,
        &block,
        (value, extreme),
        kind,
        descending,
    )?;
    let extreme = append(&block, arith::select(wins, value, extreme, location))?;
    let held = append(&block, arith::select(wins, here, held, location))?;
    block.append_operation(
        OperationBuilder::new("linalg.yield", location)
            .add_operands(&[extreme, held])
            .build()?,
    );
    Ok(block)
}

#[cfg(test)]
mod tests {
    use crate::{GpuTarget, lower_for_gpu, lower_for_link};

    use neuro_hir::HirProgram;

    /// A program with a transfer, so lowering outlines its operations. The harness binds no
    /// named arguments, so the axis is positional.
    fn program(body: &str) -> HirProgram {
        let source = format!(
            "enum Device {{\n    CPU,\n    GPU(i32)\n}}\n\nfunc main() -> i32 {{\n    val m: Tensor<f32, [37, 19]> = Tensor::ones()\n    val g = m.clone().to(Device::GPU(0))\n{body}\n    return 0\n}}\n"
        );
        let ast = syntax_parsing::parse(&source).expect("the program parses");
        hir_lowering::lower_program(&ast).expect("the program lowers to HIR")
    }

    #[test]
    fn a_position_has_a_host_body_and_a_device_body() {
        for body in ["    val r = g.argmax(1)", "    val r = g.argmin(0)"] {
            let program = program(body);
            let target = GpuTarget::Nvidia {
                chip: "sm_80".to_string(),
            };
            let device = lower_for_gpu(&program, &target, crate::Overflow::Checked)
                .expect("a position lowers for the device");
            assert_eq!(device.functions.len(), 1, "`{body}`");
            assert!(
                device.llvm_ir.contains("call void @mgpuLaunchKernel"),
                "`{body}`:\n{}",
                device.llvm_ir
            );
            let host = lower_for_link(
                &program,
                crate::Overflow::Checked,
                crate::guards::BASELINE_VECTOR_BYTES,
            )
            .expect("the host lowers");
            assert_eq!(host.functions.len(), 1, "`{body}`");
        }
    }
}
