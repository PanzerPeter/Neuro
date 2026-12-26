// Slices and permuting shape casts as `linalg`, for GPU bodies: each is a copy into a fresh
// tensor, as on the host, where a slice is never a view.
//
// A permutation is a `linalg.generic` whose input map sends each receiver axis to the result
// dimension it became. A slice reads its source at an index the body computes from the result
// position (`linalg.index`): a range axis walks `start + d * step` (back from `end - 1` when
// reversed), and a position axis reads one fixed index. A position is either a literal in
// range, or, in a function outlined to follow its operands, a parameter the call site has
// already checked against its extent with the host's own guard; a GPU body cannot stop the
// program, so it never reads a position nothing checked. A dynamic axis is read at run time: an
// open one survives at the source's extent less its start, a constant range keeps its static
// extent (the call site checks where either ends or starts), and a literal position on a
// dynamic axis is left to the caller since nothing here can check it.

use crate::{
    errors::MlirError,
    guards::Lowering,
    lower::map_type,
    tensor_arithmetic::{
        Extent, Generic, OperandAxes, affine_map, build_expression, dynamic_sizes, empty_tensor,
        fill_block, indexing_maps, iterator_types, parse_attribute, result_extents, tensor_parts,
    },
    tensor_reduce::{append, apply, index_constant, yield_value},
};

use melior::{
    Context,
    dialect::arith,
    ir::{
        Block, Identifier, Location, Operation, Type, Value, attribute::IntegerAttribute,
        operation::OperationBuilder, r#type::IntegerType,
    },
};
use neuro_hir::{HirExpr, HirExprKind, HirTensorAxis, HirType};
use shared_types::Literal;

/// The width of the integer attribute `linalg.index` names its dimension with.
const DIMENSION_BITS: u32 = 64;

/// How a slice reads one source axis.
enum Read<'c, 'a> {
    /// Along result dimension `dimension`: `first + d * stride`.
    Walk {
        dimension: usize,
        first: i64,
        stride: i64,
    },
    /// At one index, the same at every point.
    At(Value<'c, 'a>),
}

/// Lower `t[...]` with at least one axis surviving into a fresh tensor of the slice's type.
pub(crate) fn build_slice<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    slice: &HirExpr,
    scope: &[(String, Value<'c, 'a>)],
    lowering: &Lowering<'c, 'a>,
) -> Result<Option<Value<'c, 'a>>, MlirError> {
    let HirExprKind::TensorIndex { object, axes } = &slice.kind else {
        return Ok(None);
    };
    let (Some((element, result_shape)), Some((_, source_shape))) =
        (tensor_parts(&slice.ty), tensor_parts(&object.ty))
    else {
        return Ok(None);
    };
    if axes.len() != source_shape.len() {
        return Ok(None);
    }
    let Some(source) = build_expression(context, location, block, object, scope, lowering)? else {
        return Ok(None);
    };

    let index = Type::index(context);
    let mut reads = Vec::with_capacity(axes.len());
    // Each source axis's result dimension, or `None` where a position drops it.
    let mut walked: Vec<Option<usize>> = Vec::with_capacity(axes.len());
    let mut dimension = 0;
    for (axis, extent) in axes.iter().zip(source_shape) {
        let read = match axis {
            HirTensorAxis::From { start } => {
                let Ok(first) = i64::try_from(*start) else {
                    return Ok(None);
                };
                walked.push(Some(dimension));
                dimension += 1;
                Read::Walk {
                    dimension: dimension - 1,
                    first,
                    stride: 1,
                }
            }
            HirTensorAxis::Range {
                start,
                end,
                reversed,
                step,
            } => {
                let (Ok(start), Ok(end), Ok(step)) = (
                    i64::try_from(*start),
                    i64::try_from(*end),
                    i64::try_from(*step),
                ) else {
                    return Ok(None);
                };
                walked.push(Some(dimension));
                dimension += 1;
                match reversed {
                    true => Read::Walk {
                        dimension: dimension - 1,
                        first: end - 1,
                        stride: -step,
                    },
                    false => Read::Walk {
                        dimension: dimension - 1,
                        first: start,
                        stride: step,
                    },
                }
            }
            // Only a derivative's element loop has one, which is no tensor operation.
            HirTensorAxis::Flat(_) => return Ok(None),
            HirTensorAxis::Position(position) => {
                walked.push(None);
                let Some(at) =
                    position_index(context, location, block, position, *extent, scope, lowering)?
                else {
                    return Ok(None);
                };
                Read::At(at)
            }
        };
        reads.push(read);
    }
    if dimension != result_shape.len() {
        return Ok(None);
    }

    let tensor_type = map_type(context, &slice.ty)?;
    let element_type = map_type(context, element)?;
    let rank = result_shape.len();
    let own: OperandAxes = Some((0..rank).map(Some).collect());
    // A surviving whole axis is dynamic in the result exactly when it is in the source, and its
    // extent is the source's.
    let walked_axes: OperandAxes = Some(walked);
    let Some(mut extents) = result_extents(
        context,
        location,
        block,
        result_shape,
        &[(source, &walked_axes)],
    )?
    else {
        return Ok(None);
    };
    // An open axis survives at the source's extent less where it starts.
    for (axis, read) in axes.iter().zip(walked_axes.iter().flatten()) {
        if let (HirTensorAxis::From { start }, Some(dimension)) = (axis, read)
            && *start > 0
            && let Some(Extent::Dynamic(size)) = extents.get(*dimension).copied()
        {
            let start = index_constant(context, location, block, *start)?;
            extents[*dimension] =
                Extent::Dynamic(append(block, arith::subi(size, start, location))?);
        }
    }
    let empty = append(
        block,
        empty_tensor(location, tensor_type, &dynamic_sizes(&extents))?,
    )?;

    let body = Block::new(&[(element_type, location)]);
    let mut indices = Vec::with_capacity(reads.len());
    for read in &reads {
        indices.push(match read {
            Read::At(at) => *at,
            Read::Walk {
                dimension,
                first,
                stride,
            } => walk(context, location, &body, index, *dimension, *first, *stride)?,
        });
    }
    let mut operands = vec![source];
    operands.extend(indices);
    let value = append(
        &body,
        OperationBuilder::new("tensor.extract", location)
            .add_operands(&operands)
            .add_results(&[element_type])
            .build()?,
    )?;
    yield_value(&body, location, value)?;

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

/// One position axis as an `index`: a literal inside the axis, or a parameter of a function
/// outlined to follow its operands, whose call site has checked it. Anything else would be an
/// unchecked read on a GPU, so it leaves the slice to the LLVM backend.
fn position_index<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    position: &HirExpr,
    extent: Option<usize>,
    scope: &[(String, Value<'c, 'a>)],
    lowering: &Lowering<'c, 'a>,
) -> Result<Option<Value<'c, 'a>>, MlirError> {
    let index = Type::index(context);
    match &position.kind {
        // A literal is checked against a static extent only. On a dynamic one nothing can
        // check it here, so it is left to the caller, as a `@gpu` body's position is.
        HirExprKind::Literal(Literal::Integer(value, _))
            if usize::try_from(*value)
                .is_ok_and(|value| extent.is_some_and(|extent| value < extent)) =>
        {
            Ok(Some(append(
                block,
                arith::constant(
                    context,
                    IntegerAttribute::new(index, *value as i64).into(),
                    location,
                ),
            )?))
        }
        HirExprKind::Variable(_) if lowering.target.outlined() => {
            let Some(value) =
                build_expression(context, location, block, position, scope, lowering)?
            else {
                return Ok(None);
            };
            let cast = match position.ty {
                HirType::U8 | HirType::U16 | HirType::U32 | HirType::U64 => "arith.index_castui",
                HirType::I8 | HirType::I16 | HirType::I32 | HirType::I64 => "arith.index_cast",
                _ => return Ok(None),
            };
            Ok(Some(append(
                block,
                OperationBuilder::new(cast, location)
                    .add_operands(&[value])
                    .add_results(&[index])
                    .build()?,
            )?))
        }
        _ => Ok(None),
    }
}

/// `first + d * stride` for the index-space dimension `dimension`, inside a body.
fn walk<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    body: &'a Block<'c>,
    index: Type<'c>,
    dimension: usize,
    first: i64,
    stride: i64,
) -> Result<Value<'c, 'a>, MlirError> {
    let at = append(body, linalg_index(context, location, dimension)?)?;
    if first == 0 && stride == 1 {
        return Ok(at);
    }
    let constant = |value: i64| {
        append(
            body,
            arith::constant(
                context,
                IntegerAttribute::new(index, value).into(),
                location,
            ),
        )
    };
    let stride = constant(stride)?;
    let first = constant(first)?;
    let scaled = append(body, arith::muli(at, stride, location))?;
    append(body, arith::addi(first, scaled, location))
}

pub(crate) fn linalg_index<'c>(
    context: &'c Context,
    location: Location<'c>,
    dimension: usize,
) -> Result<Operation<'c>, MlirError> {
    let width = IntegerType::new(context, DIMENSION_BITS).into();
    Ok(OperationBuilder::new("linalg.index", location)
        .add_attributes(&[(
            Identifier::new(context, "dim"),
            IntegerAttribute::new(width, dimension as i64).into(),
        )])
        .add_results(&[Type::index(context)])
        .build()?)
}

/// Lower a permuting shape cast (`.t()`, `.permute(...)`) into a fresh tensor whose axis `d`
/// walks receiver axis `permutation[d]`.
pub(crate) fn build_permute<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    cast: &HirExpr,
    scope: &[(String, Value<'c, 'a>)],
    lowering: &Lowering<'c, 'a>,
) -> Result<Option<Value<'c, 'a>>, MlirError> {
    let HirExprKind::TensorShapeCast {
        receiver,
        permutation: Some(permutation),
        ..
    } = &cast.kind
    else {
        return Ok(None);
    };
    let (Some((element, result_shape)), Some((_, source_shape))) =
        (tensor_parts(&cast.ty), tensor_parts(&receiver.ty))
    else {
        return Ok(None);
    };
    let rank = result_shape.len();
    if permutation.len() != rank || source_shape.len() != rank {
        return Ok(None);
    }
    let mut walked = vec![None; rank];
    for (dimension, &axis) in permutation.iter().enumerate() {
        let Some(slot) = walked.get_mut(axis) else {
            return Ok(None);
        };
        *slot = Some(dimension);
    }
    if walked.contains(&None) {
        return Ok(None);
    }
    let Some(source) = build_expression(context, location, block, receiver, scope, lowering)?
    else {
        return Ok(None);
    };

    let tensor_type = map_type(context, &cast.ty)?;
    let element_type = map_type(context, element)?;
    let own: OperandAxes = Some((0..rank).map(Some).collect());
    let read: OperandAxes = Some(walked);
    // Result axis `d` walks the receiver axis it came from, which is where its extent is read.
    let Some(extents) = result_extents(context, location, block, result_shape, &[(source, &read)])?
    else {
        return Ok(None);
    };
    let empty = append(
        block,
        empty_tensor(location, tensor_type, &dynamic_sizes(&extents))?,
    )?;
    Ok(Some(apply(
        context,
        location,
        block,
        Generic {
            inputs: &[source],
            destination: empty,
            indexing_maps: indexing_maps(context, rank, &[&read, &own])?,
            iterators: iterator_types(context, rank, 0)?,
        },
        tensor_type,
        fill_block(location, element_type)?,
    )?))
}

/// Lower an order-preserving shape cast that only inserts or drops axes of extent 1 (a
/// reduction's `keep: true`, a reshape that adds a unit axis) into a copy whose input map
/// reads each source axis at the result axis of the same extent, and a dropped unit axis at
/// index 0. One that regroups elements across axes of static extents reads each element at
/// the result's row-major position ([`regroup_map`]).
pub(crate) fn build_unit_reshape<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    cast: &HirExpr,
    scope: &[(String, Value<'c, 'a>)],
    lowering: &Lowering<'c, 'a>,
) -> Result<Option<Value<'c, 'a>>, MlirError> {
    let HirExprKind::TensorShapeCast {
        receiver,
        permutation: None,
        ..
    } = &cast.kind
    else {
        return Ok(None);
    };
    let (Some((element, result_shape)), Some((_, source_shape))) =
        (tensor_parts(&cast.ty), tensor_parts(&receiver.ty))
    else {
        return Ok(None);
    };
    let fixed = |shape: &[Option<usize>]| shape.iter().copied().collect::<Option<Vec<usize>>>();
    let read = unit_axes_map(source_shape, result_shape);
    let regrouped = fixed(source_shape).zip(fixed(result_shape));
    if read.is_none() && regrouped.is_none() {
        return Ok(None);
    }
    let Some(source) = build_expression(context, location, block, receiver, scope, lowering)?
    else {
        return Ok(None);
    };
    let rank = result_shape.len();
    let own: OperandAxes = Some((0..rank).map(Some).collect());
    let maps = match (read, regrouped) {
        (Some(read), _) => indexing_maps(context, rank, &[&Some(read), &own])?,
        (None, Some((from, to))) => parse_attribute(
            context,
            &format!("[{}, {}]", regroup_map(&from, &to), affine_map(rank, &own)),
        )?,
        (None, None) => return Ok(None),
    };
    let tensor_type = map_type(context, &cast.ty)?;
    let empty = append(block, empty_tensor(location, tensor_type, &[])?)?;
    Ok(Some(apply(
        context,
        location,
        block,
        Generic {
            inputs: &[source],
            destination: empty,
            indexing_maps: maps,
            iterators: iterator_types(context, rank, 0)?,
        },
        tensor_type,
        fill_block(location, map_type(context, element)?)?,
    )?))
}

/// The map reading a source of static extents `from` at the row-major position of a result
/// element of extents `to`: the position is the result's index flattened, and each source index
/// is its quotient by that axis's stride, taken modulo the axis's extent.
fn regroup_map(from: &[usize], to: &[usize]) -> String {
    let strides = |extents: &[usize]| -> Vec<usize> {
        (0..extents.len())
            .map(|axis| extents[axis + 1..].iter().product())
            .collect()
    };
    let dims: Vec<String> = (0..to.len()).map(|axis| format!("d{axis}")).collect();
    let flat: Vec<String> = strides(to)
        .iter()
        .zip(&dims)
        .map(|(stride, dim)| format!("{dim} * {stride}"))
        .collect();
    let flat = flat.join(" + ");
    let reads: Vec<String> = strides(from)
        .iter()
        .zip(from)
        .enumerate()
        .map(|(axis, (stride, extent))| match axis {
            0 => format!("({flat}) floordiv {stride}"),
            _ => format!("(({flat}) floordiv {stride}) mod {extent}"),
        })
        .collect();
    format!(
        "affine_map<({}) -> ({})>",
        dims.join(", "),
        reads.join(", ")
    )
}

/// For each source axis, the result axis it is read at, or `None` for a unit axis read at 0:
/// the axes of extent other than 1 pair up in order. `None` when the two static shapes
/// differ in anything but unit axes, or either has a dynamic extent.
fn unit_axes_map(source: &[Option<usize>], result: &[Option<usize>]) -> Option<Vec<Option<usize>>> {
    let mut walked = result
        .iter()
        .enumerate()
        .filter(|(_, extent)| **extent != Some(1));
    let mut read = Vec::with_capacity(source.len());
    for extent in source {
        let extent = (*extent)?;
        if extent == 1 {
            read.push(None);
            continue;
        }
        let (axis, matched) = walked.next()?;
        if *matched != Some(extent) {
            return None;
        }
        read.push(Some(axis));
    }
    walked.next().is_none().then_some(read)
}

#[cfg(test)]
mod tests {
    use crate::{
        GpuTarget, MlirError,
        bridge::tests::{
            assert_launches_on_gpu, assert_lowered, mlir_of, operand, outlined, tensor_of,
        },
        lower_for_gpu,
    };

    use neuro_hir::{HirExpr, HirExprKind, HirExtent, HirProgram, HirTensorAxis, HirType};
    use shared_types::Span;

    fn parse(source: &str) -> HirProgram {
        let ast = syntax_parsing::parse(source).expect("the program parses");
        hir_lowering::lower_program(&ast).expect("the program lowers to HIR")
    }

    fn program(body: &str) -> HirProgram {
        parse(&format!(
            "enum Device {{\n    CPU,\n    GPU(i32)\n}}\n\nfunc main() -> i32 {{\n    val m: Tensor<f32, [37, 19]> = Tensor::ones()\n    val g = m.clone().to(Device::GPU(0))\n{body}\n    return 0\n}}\n"
        ))
    }

    #[test]
    fn a_unit_axis_reshape_pairs_the_other_axes_in_order() {
        use super::unit_axes_map;
        // A `[4]` reshaped to `[4, 1]`: its axis is read at result axis 0.
        assert_eq!(
            unit_axes_map(&[Some(4)], &[Some(4), Some(1)]),
            Some(vec![Some(0)])
        );
        // A unit axis dropped is read at 0.
        assert_eq!(
            unit_axes_map(&[Some(1), Some(3)], &[Some(3)]),
            Some(vec![None, Some(0)])
        );
        // Regrouping elements, or a dynamic extent, is not a unit-axis reshape.
        assert_eq!(unit_axes_map(&[Some(4), Some(3)], &[Some(12)]), None);
        assert_eq!(unit_axes_map(&[None], &[None, Some(1)]), None);
    }

    fn nvidia() -> GpuTarget {
        GpuTarget::Nvidia {
            chip: "sm_80".to_string(),
        }
    }

    fn launches(program: &HirProgram) -> usize {
        let bodies =
            lower_for_gpu(program, &nvidia(), crate::Overflow::Checked).expect("the body lowers");
        assert_eq!(bodies.functions.len(), 1, "one outlined body");
        bodies
            .llvm_ir
            .matches("call void @mgpuLaunchKernel")
            .count()
    }

    #[test]
    fn a_stepped_and_reversed_slice_is_one_gather() {
        assert_eq!(
            launches(&program("    val s = g[(3..30).step(4), (0..19).rev()]")),
            1
        );
    }

    #[test]
    fn a_checked_position_is_a_parameter_of_the_gather() {
        let program = program("    val k = 5u64\n    val s = g[k, 2..17]");
        let bodies =
            lower_for_gpu(&program, &nvidia(), crate::Overflow::Checked).expect("the body lowers");
        assert_eq!(bodies.functions.len(), 1);
        // The position crosses as itself, after the receiver's rank-2 descriptor.
        assert!(
            bodies.llvm_ir.contains("i64 %5, i64 %6, i64 %7"),
            "{}",
            bodies.llvm_ir
        );
    }

    #[test]
    fn a_permutation_is_one_copy() {
        assert_eq!(launches(&program("    val t = g.clone().t()")), 1);
    }

    #[test]
    fn a_gpu_body_slices_only_at_literal_positions() {
        let source = |body: &str| {
            format!(
                "@gpu\nfunc row(a: &Tensor<f32, [4, 3]>) -> Tensor<f32, [3]> {{\n{body}\n}}\n\nfunc main() -> i32 {{\n    val a = Tensor::<f32, [4, 3]>::ones()\n    val r = row(&a)\n    return 0\n}}\n"
            )
        };
        lower_for_gpu(
            &parse(&source("    a[2, ..]")),
            &nvidia(),
            crate::Overflow::Checked,
        )
        .expect("a literal position lowers");
        let refused = lower_for_gpu(
            &parse(&source("    val i = 2u64\n    a[i, ..]")),
            &nvidia(),
            crate::Overflow::Checked,
        );
        assert!(
            matches!(refused, Err(MlirError::GpuBodiesNotLowered(_))),
            "nothing checks a `@gpu` body's position: {refused:?}"
        );
    }

    /// `.t()` of a tensor whose rows are dynamic: the result's columns are, and each reads its
    /// own receiver axis.
    #[test]
    fn a_dynamic_transpose_reads_its_extent_off_the_receiver() {
        let span = Span::new(0, 1);
        let source = tensor_of(HirType::F32, vec![None, Some(3)]);
        let result = tensor_of(HirType::F32, vec![Some(3), None]);
        let transpose = HirExpr::new(
            HirExprKind::TensorShapeCast {
                receiver: Box::new(operand("a", &source)),
                permutation: Some(vec![1, 0]),
                dims: vec![HirExtent::Axis {
                    operand: 0,
                    axis: 0,
                }],
            },
            result.clone(),
            span,
        );
        let program = outlined(&[("a", source)], transpose, result);
        let mlir = mlir_of(&program);
        assert!(mlir.contains("tensor.dim"), "{mlir}");
        assert_lowered(&program);
        assert_launches_on_gpu(&program);
    }

    /// `a[.., 1..3]` over a dynamic row axis: the whole axis survives at its run-time extent, and
    /// the constant range keeps its static two columns.
    #[test]
    fn a_whole_dynamic_axis_and_a_constant_range_slice_lower() {
        let span = Span::new(0, 1);
        let source = tensor_of(HirType::F32, vec![None, Some(4)]);
        let result = tensor_of(HirType::F32, vec![None, Some(2)]);
        let slice = HirExpr::new(
            HirExprKind::TensorIndex {
                object: Box::new(operand("a", &source)),
                axes: vec![
                    HirTensorAxis::From { start: 0 },
                    HirTensorAxis::Range {
                        start: 1,
                        end: 3,
                        reversed: false,
                        step: 1,
                    },
                ],
            },
            result.clone(),
            span,
        );
        let program = outlined(&[("a", source)], slice, result);
        let mlir = mlir_of(&program);
        assert!(
            mlir.contains("tensor.dim") && mlir.contains("tensor<?x2xf32>"),
            "{mlir}"
        );
        assert_lowered(&program);
        assert_launches_on_gpu(&program);
    }
}
