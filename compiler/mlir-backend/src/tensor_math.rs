// Elementwise math (`.exp()`, `.log()`, `.sqrt()`, `.tanh()`, `.sin()`, `.cos()`, `.erf()`,
// `.abs()`, `.pow(p)`, `.clamp(lo, hi)`) as `linalg`, on the host and for GPU bodies.
//
// One `linalg.generic` per call: the operand walked with the identity map, `.pow`'s exponent and
// `.clamp`'s bounds scalars every point reads, and the `math` dialect op of the function's name as
// the body. On the host each becomes an LLVM intrinsic, or for `erf` a C library call, and the
// LLVM backend points every one but `sqrt` and `abs` at its own host math library, the one a
// scalar call uses. The GPU conversion turns each into the vendor's device math library
// (libdevice on NVIDIA, ocml on AMD), which `neuroc` embeds. `sqrt` is correctly rounded there as
// on the host, and `abs` on a device is its cleared sign bit. The transcendental functions are
// the device library's, which may differ from the host's in the last bits. `clamp` is `arith.maximumf` then `arith.minimumf`, NaN-propagating and exact
// on either side. `sign`, which only a derivative writes, is two compares.

use crate::{
    errors::MlirError,
    guards::{Lowering, Side},
    lower::map_type,
    tensor_arithmetic::{
        Generic, OperandAxes, build_expression, cast_elements, dynamic_sizes, empty_tensor,
        half_precision, indexing_maps, iterator_types, result_extents, tensor_parts, with_element,
    },
    tensor_reduce::{append, apply, yield_value},
};

use melior::{
    Context,
    dialect::arith::{self, CmpfPredicate},
    ir::{
        Block, BlockLike, Location, Type, Value,
        attribute::{FloatAttribute, IntegerAttribute},
        operation::OperationBuilder,
        r#type::IntegerType,
    },
};
use neuro_hir::{HirExpr, HirExprKind, HirMathOp, HirType};

/// Lower `math`, a `Math` over a float tensor, into a fresh tensor of the operand's shape.
/// A scalar operand is the LLVM backend's.
pub(crate) fn build_math<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    math: &HirExpr,
    scope: &[(String, Value<'c, 'a>)],
    lowering: &Lowering<'c, 'a>,
) -> Result<Option<Value<'c, 'a>>, MlirError> {
    let HirExprKind::Math { op, operand, args } = &math.kind else {
        return Ok(None);
    };
    let Some((element, shape)) = tensor_parts(&math.ty) else {
        return Ok(None);
    };
    if !matches!(
        element,
        HirType::F16 | HirType::BF16 | HirType::F32 | HirType::F64
    ) || args.len() != arity(*op)
    {
        return Ok(None);
    }
    // A half-precision element is computed in `f32` and rounded back once, as the LLVM
    // backend computes a scalar one.
    let half = half_precision(element);
    let narrow = element;
    let wide = HirType::F32;
    let element = if half { &wide } else { element };
    let Some(source) = build_expression(context, location, block, operand, scope, lowering)? else {
        return Ok(None);
    };
    let source = match half {
        true => cast_elements(
            context,
            location,
            block,
            source,
            (narrow, &with_element(&math.ty, &wide)),
        )?,
        false => source,
    };
    let mut inputs = vec![source];
    for arg in args {
        let Some(scalar) = build_expression(context, location, block, arg, scope, lowering)? else {
            return Ok(None);
        };
        let scalar = match half_precision(&arg.ty) {
            true => append(block, arith::extf(scalar, Type::float32(context), location))?,
            false => scalar,
        };
        inputs.push(scalar);
    }

    let tensor_type = map_type(context, &with_element(&math.ty, element))?;
    let element_type = map_type(context, element)?;
    let rank = shape.len();
    let own: OperandAxes = Some((0..rank).map(Some).collect());
    let scalar: OperandAxes = None;
    let mut maps = vec![&own];
    maps.extend(args.iter().map(|_| &scalar));
    maps.push(&own);
    // The operand has the result's shape, so its own dimensions size the destination.
    let Some(extents) = result_extents(context, location, block, shape, &[(source, &own)])? else {
        return Ok(None);
    };
    let empty = append(
        block,
        empty_tensor(location, tensor_type, &dynamic_sizes(&extents))?,
    )?;
    let value = apply(
        context,
        location,
        block,
        Generic {
            inputs: &inputs,
            destination: empty,
            indexing_maps: indexing_maps(context, rank, &maps)?,
            iterators: iterator_types(context, rank, 0)?,
        },
        tensor_type,
        math_block(
            context,
            location,
            element_type,
            *op,
            inputs.len(),
            matches!(lowering.side, Side::Device(_)),
        )?,
    )?;
    Ok(Some(match half {
        true => cast_elements(context, location, block, value, (&wide, &math.ty))?,
        false => value,
    }))
}

/// The scalar arguments `op` takes: `.pow`'s exponent, `.clamp`'s two bounds.
fn arity(op: HirMathOp) -> usize {
    match op {
        HirMathOp::Pow => 1,
        HirMathOp::Clamp => 2,
        _ => 0,
    }
}

/// The body over `(element, args..., destination)`: the function applied to the element.
/// On a device, `abs` clears the sign bit, which is `fabs` exactly and needs no vendor math
/// library.
fn math_block<'c>(
    context: &'c Context,
    location: Location<'c>,
    element: Type<'c>,
    op: HirMathOp,
    inputs: usize,
    device: bool,
) -> Result<Block<'c>, MlirError> {
    let block = Block::new(&vec![(element, location); inputs + 1]);
    let value: Value = block.argument(0)?.into();
    let result = match op {
        HirMathOp::Sign => sign(context, location, &block, element, value)?,
        HirMathOp::Abs if device => magnitude(context, location, &block, element, value)?,
        HirMathOp::Pow => {
            let power = block.argument(1)?.into();
            append(
                &block,
                math_op("math.powf", &[value, power], element, location)?,
            )?
        }
        HirMathOp::Clamp => {
            let (lo, hi) = (block.argument(1)?.into(), block.argument(2)?.into());
            let raised = append(
                &block,
                math_op("arith.maximumf", &[value, lo], element, location)?,
            )?;
            append(&block, arith::minimumf(raised, hi, location))?
        }
        unary => {
            let name = match unary {
                HirMathOp::Exp => "math.exp",
                HirMathOp::Log => "math.log",
                HirMathOp::Sqrt => "math.sqrt",
                HirMathOp::Tanh => "math.tanh",
                HirMathOp::Sin => "math.sin",
                HirMathOp::Cos => "math.cos",
                HirMathOp::Erf => "math.erf",
                _ => "math.absf",
            };
            append(&block, math_op(name, &[value], element, location)?)?
        }
    };
    yield_value(&block, location, result)?;
    Ok(block)
}

fn math_op<'c>(
    name: &str,
    operands: &[Value<'c, '_>],
    element: Type<'c>,
    location: Location<'c>,
) -> Result<melior::ir::Operation<'c>, MlirError> {
    Ok(OperationBuilder::new(name, location)
        .add_operands(operands)
        .add_results(&[element])
        .build()?)
}

/// `value` with its sign bit cleared: `fabs`, `-0.0` and a negative NaN included.
fn magnitude<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    element: Type<'c>,
    value: Value<'c, 'a>,
) -> Result<Value<'c, 'a>, MlirError> {
    let width = if element == Type::float32(context) {
        32
    } else {
        64
    };
    let bits = IntegerType::new(context, width).into();
    let raw = append(block, arith::bitcast(value, bits, location))?;
    let mask = append(
        block,
        arith::constant(
            context,
            IntegerAttribute::new(bits, (u64::MAX >> (65 - width)) as i64).into(),
            location,
        ),
    )?;
    let cleared = append(block, arith::andi(raw, mask, location))?;
    append(block, arith::bitcast(cleared, element, location))
}

/// `1` above zero, `-1` below, and the value itself otherwise (either zero, or NaN), as the
/// LLVM backend computes it: both compares are ordered, so NaN fails each.
fn sign<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    element: Type<'c>,
    value: Value<'c, 'a>,
) -> Result<Value<'c, 'a>, MlirError> {
    let constant = |number: f64| {
        append(
            block,
            arith::constant(
                context,
                FloatAttribute::new(context, element, number).into(),
                location,
            ),
        )
    };
    let zero = constant(0.0)?;
    let one = constant(1.0)?;
    let minus_one = constant(-1.0)?;
    let above = append(
        block,
        arith::cmpf(context, CmpfPredicate::Ogt, value, zero, location),
    )?;
    let below = append(
        block,
        arith::cmpf(context, CmpfPredicate::Olt, value, zero, location),
    )?;
    let negative = append(block, arith::select(below, minus_one, value, location))?;
    append(block, arith::select(above, one, negative, location))
}

#[cfg(test)]
mod tests {
    use crate::{GpuTarget, context::new_context, lower::build_linkable_module};

    use crate::bridge::tests::{
        assert_launches_on_gpu, assert_lowered, mlir_of, operand, outlined, tensor_of,
    };

    use neuro_hir::{HirExpr, HirExprKind, HirMathOp, HirProgram, HirTarget, HirType};
    use shared_types::Span;

    fn program(body: &str) -> HirProgram {
        let source = format!(
            "enum Device {{\n    CPU,\n    GPU(i32)\n}}\n\nfunc main() -> i32 {{\n    val m: Tensor<f32, [37, 19]> = Tensor::ones()\n    val g = m.clone().to(Device::GPU(0))\n{body}\n    return 0\n}}\n"
        );
        let ast = syntax_parsing::parse(&source).expect("the program parses");
        hir_lowering::lower_program(&ast).expect("the program lowers to HIR")
    }

    /// The device bodies before they are lowered for any GPU.
    fn device_module(program: &HirProgram) -> String {
        let context = new_context();
        let (module, _) = build_linkable_module(
            &context,
            program,
            (
                crate::Overflow::Checked,
                crate::guards::Side::Device(crate::tensor_mma::MatrixUnits::None),
            ),
            &|function| function.target == HirTarget::FollowsOperands,
        )
        .expect("the bodies build");
        module.as_operation().to_string()
    }

    #[test]
    fn each_function_is_the_math_op_of_its_name() {
        for (call, op) in [
            ("g.exp()", "math.exp"),
            ("g.log()", "math.log"),
            ("g.sqrt()", "math.sqrt"),
            ("g.tanh()", "math.tanh"),
            ("g.sin()", "math.sin"),
            ("g.cos()", "math.cos"),
            ("g.erf()", "math.erf"),
        ] {
            let text = device_module(&program(&format!("    val r = {call}")));
            assert!(text.contains(op), "`{call}`:\n{text}");
        }
    }

    #[test]
    fn a_device_abs_clears_the_sign_bit_and_calls_no_library() {
        let text = device_module(&program("    val r = g.abs()"));
        assert!(text.contains("arith.andi"), "{text}");
        assert!(!text.contains("math."), "{text}");
    }

    #[test]
    fn a_power_reads_its_exponent_at_every_point() {
        let text = device_module(&program("    val r = g.pow(1.5f32)"));
        assert!(text.contains("math.powf"), "{text}");
        assert!(
            text.contains("affine_map<(d0, d1) -> ()>"),
            "the exponent is a scalar every point reads:\n{text}"
        );
    }

    #[test]
    fn a_clamp_reads_both_bounds_at_every_point() {
        let text = device_module(&program("    val r = g.clamp(-1.0f32, 2.5f32)"));
        assert!(
            text.contains("arith.maximumf") && text.contains("arith.minimumf"),
            "{text}"
        );
        assert!(
            text.contains("[#map, #map1, #map1, #map]")
                && text.contains("#map1 = affine_map<(d0, d1) -> ()>"),
            "each bound is a scalar every point reads:\n{text}"
        );
    }

    /// The device math library is embedded, so a math function runs on a GPU whatever the
    /// machine has installed, even a toolkit that lacks one.
    #[test]
    fn a_math_function_runs_on_a_gpu_on_every_machine() {
        for target in [
            GpuTarget::Nvidia {
                chip: "sm_80".to_string(),
            },
            GpuTarget::Amd {
                chip: "gfx90a".to_string(),
            },
        ] {
            let bodies = crate::gpu::lower_with_format(
                &program("    val r = g.erf()\n    val s = g.sin().cos()"),
                &target,
                crate::Overflow::Checked,
                "isa",
            )
            .expect("the embedded library links the calls");
            assert_eq!(bodies.functions.len(), 2, "{target:?}");
            assert!(
                !bodies.llvm_ir.contains(".extern .func __nv_")
                    && !bodies.llvm_ir.contains("__ocml_erf"),
                "{target:?}: every library call is linked"
            );
        }
    }

    /// `a.exp()` over a dynamic axis: the result is sized from the operand, and the element
    /// function is the `math` op of its name.
    #[test]
    fn a_dynamic_math_function_sizes_its_result_from_the_operand() {
        let span = Span::new(0, 1);
        let source = tensor_of(HirType::F32, vec![None]);
        let exp = HirExpr::new(
            HirExprKind::Math {
                op: HirMathOp::Exp,
                operand: Box::new(operand("a", &source)),
                args: Vec::new(),
            },
            source.clone(),
            span,
        );
        let program = outlined(&[("a", source.clone())], exp, source);
        let mlir = mlir_of(&program);
        assert!(
            mlir.contains("math.exp") && mlir.contains("tensor.dim"),
            "{mlir}"
        );
        assert_lowered(&program);
        assert_launches_on_gpu(&program);
    }
}
