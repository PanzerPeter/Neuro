// `.cast::<U>()` as one `linalg.generic` converting each element the way `as` converts a
// scalar, on the host and on a GPU.
//
// Integers widen by the source's signedness and narrow by truncation; a `bool` widens as the
// `0` or `1` it is. A float converts to an integer saturating, with NaN as `0`, as the LLVM
// backend's scalar `as` does through `fpto[su]i.sat`: the plain `arith` conversion is poison
// for a value the integer cannot hold, so the out-of-range sides are chosen around it, at the
// bounds `-2^(w-1)` and `2^(w-1)` (`2^w` unsigned), which every float type holds exactly.
// `f16` and `bf16` have the same width and neither holds the other, so one becomes the other
// through `f32`, which holds both; a half also converts to an integer from its exact `f32`.
// An FP8 element decodes to its exact `f32` and converts on from there, and every type encodes
// to FP8 from the `f64` that holds it exactly (`tensor_fp8.rs`).

use crate::{
    errors::MlirError,
    guards::Lowering,
    lower::map_type,
    tensor_arithmetic::{build_expression, cast_elements, half_precision, tensor_parts},
    tensor_fp8::{self, Fp8Format},
    tensor_reduce::append,
};

use melior::{
    Context,
    dialect::arith::{self, CmpfPredicate},
    ir::{
        Block, Location, Type, Value,
        attribute::{FloatAttribute, IntegerAttribute},
        r#type::IntegerType,
    },
};
use neuro_hir::{HirExpr, HirExprKind, HirType};

/// Lower `cast`, a `Cast` between two tensor types, into a fresh tensor of its own type.
pub(crate) fn build_cast<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    cast: &HirExpr,
    scope: &[(String, Value<'c, 'a>)],
    lowering: &Lowering<'c, 'a>,
) -> Result<Option<Value<'c, 'a>>, MlirError> {
    let HirExprKind::Cast { value } = &cast.kind else {
        return Ok(None);
    };
    let (Some((from, _)), Some(_)) = (tensor_parts(&value.ty), tensor_parts(&cast.ty)) else {
        return Ok(None);
    };
    let Some(source) = build_expression(context, location, block, value, scope, lowering)? else {
        return Ok(None);
    };
    Ok(Some(cast_elements(
        context,
        location,
        block,
        source,
        (from, &cast.ty),
    )?))
}

/// `value`, of the scalar type `from`, converted to `to` as `as` converts it, appended to
/// `block`.
pub(crate) fn convert<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    value: Value<'c, 'a>,
    (from, to): (&HirType, &HirType),
) -> Result<Value<'c, 'a>, MlirError> {
    if from == to {
        return Ok(value);
    }
    if let Some(format) = Fp8Format::of(from) {
        let wide = tensor_fp8::decode(context, location, block, value, format)?;
        return convert(context, location, block, wide, (&HirType::F32, to));
    }
    if let Some(format) = Fp8Format::of(to) {
        let exact = convert(context, location, block, value, (from, &HirType::F64))?;
        return tensor_fp8::encode(context, location, block, exact, format);
    }
    let target = map_type(context, to)?;
    match (integer_bits(from), integer_bits(to)) {
        (Some(a), Some(b)) if a < b => append(
            block,
            match signed(from) {
                true => arith::extsi(value, target, location),
                false => arith::extui(value, target, location),
            },
        ),
        // Signed and unsigned of one width share their bits.
        (Some(a), Some(b)) if a == b => Ok(value),
        (Some(_), Some(_)) => append(block, arith::trunci(value, target, location)),
        (Some(_), None) => append(
            block,
            match signed(from) {
                true => arith::sitofp(value, target, location),
                false => arith::uitofp(value, target, location),
            },
        ),
        (None, Some(bits)) => {
            // A half converts from the `f32` that holds it exactly.
            let (value, from) = match half_precision(from) {
                true => (
                    convert(context, location, block, value, (from, &HirType::F32))?,
                    &HirType::F32,
                ),
                false => (value, from),
            };
            saturate(context, location, block, value, from, (to, bits))
        }
        (None, None) => {
            let (from_bits, to_bits) = (float_bits(from), float_bits(to));
            if from_bits == to_bits {
                // `f16` and `bf16`: through `f32`, which holds both.
                let wide = convert(context, location, block, value, (from, &HirType::F32))?;
                return convert(context, location, block, wide, (&HirType::F32, to));
            }
            append(
                block,
                match from_bits < to_bits {
                    true => arith::extf(value, target, location),
                    false => arith::truncf(value, target, location),
                },
            )
        }
    }
}

/// The float `value` of type `from` (`f32` or `f64`) as the integer `to` of `bits`: truncated
/// toward zero, the type's minimum or maximum past either end, and `0` for NaN.
fn saturate<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    value: Value<'c, 'a>,
    from: &HirType,
    (to, bits): (&HirType, u32),
) -> Result<Value<'c, 'a>, MlirError> {
    let float = map_type(context, from)?;
    let integer: Type<'c> = IntegerType::new(context, bits).into();
    let float_constant = |number: f64| {
        append(
            block,
            arith::constant(
                context,
                FloatAttribute::new(context, float, number).into(),
                location,
            ),
        )
    };
    let integer_constant = |number: i64| {
        append(
            block,
            arith::constant(
                context,
                IntegerAttribute::new(integer, number).into(),
                location,
            ),
        )
    };
    let compare = |predicate, bound| {
        append(
            block,
            arith::cmpf(context, predicate, value, bound, location),
        )
    };
    let span = 2f64.powi(bits as i32);
    // Each bound is the first value past the range on its side, and is a power of two (or
    // `-1`), so every float type writes it exactly.
    let (truncated, (low, minimum), (high, maximum)) = match signed(to) {
        true => (
            append(block, arith::fptosi(value, integer, location))?,
            (-span / 2.0, signed_minimum(bits)),
            (span / 2.0, signed_maximum(bits)),
        ),
        false => (
            append(block, arith::fptoui(value, integer, location))?,
            (-1.0, 0),
            // Every bit set, which is `u64::MAX` read as an `i64` too.
            (span, -1),
        ),
    };
    let below = match signed(to) {
        // `-2^(w-1)` itself is the minimum, so only what lies under it saturates.
        true => compare(CmpfPredicate::Olt, float_constant(low)?)?,
        // Above `-1` the value truncates to `0`, which an unsigned type holds.
        false => compare(CmpfPredicate::Ole, float_constant(low)?)?,
    };
    let above = compare(CmpfPredicate::Oge, float_constant(high)?)?;
    let nan = append(
        block,
        arith::cmpf(context, CmpfPredicate::Uno, value, value, location),
    )?;
    let low_side = append(
        block,
        arith::select(below, integer_constant(minimum)?, truncated, location),
    )?;
    let high_side = append(
        block,
        arith::select(above, integer_constant(maximum)?, low_side, location),
    )?;
    append(
        block,
        arith::select(nan, integer_constant(0)?, high_side, location),
    )
}

fn signed_minimum(bits: u32) -> i64 {
    i64::MIN >> (64 - bits)
}

fn signed_maximum(bits: u32) -> i64 {
    i64::MAX >> (64 - bits)
}

/// The width of an integer or `bool` type, and `None` for a float.
fn integer_bits(ty: &HirType) -> Option<u32> {
    Some(match ty {
        HirType::Bool => 1,
        HirType::I8 | HirType::U8 => 8,
        HirType::I16 | HirType::U16 => 16,
        HirType::I32 | HirType::U32 => 32,
        HirType::I64 | HirType::U64 => 64,
        _ => return None,
    })
}

fn float_bits(ty: &HirType) -> u32 {
    match ty {
        HirType::F16 | HirType::BF16 => 16,
        HirType::F32 => 32,
        _ => 64,
    }
}

fn signed(ty: &HirType) -> bool {
    matches!(ty, HirType::I8 | HirType::I16 | HirType::I32 | HirType::I64)
}

#[cfg(test)]
mod tests {
    use crate::bridge::tests::{assert_lowered, mlir_of, operand, outlined, tensor_of};

    use neuro_hir::{HirExpr, HirExprKind, HirType};
    use shared_types::Span;

    /// `f(x)`: `x`, a `[4]` tensor of `from`, cast to `to`.
    fn cast(from: HirType, to: HirType) -> String {
        let source = tensor_of(from, vec![Some(4)]);
        let target = tensor_of(to, vec![Some(4)]);
        let body = HirExpr::new(
            HirExprKind::Cast {
                value: Box::new(operand("x", &source)),
            },
            target.clone(),
            Span::new(0, 0),
        );
        let program = outlined(&[("x", source)], body, target);
        assert_lowered(&program);
        mlir_of(&program)
    }

    #[test]
    fn a_float_to_an_integer_saturates_around_the_plain_conversion() {
        let mlir = cast(HirType::F32, HirType::I32);
        assert!(mlir.contains("arith.fptosi"), "{mlir}");
        assert!(
            mlir.contains("arith.cmpf uno"),
            "NaN converts to 0:\n{mlir}"
        );
        assert_eq!(mlir.matches("arith.select").count(), 3, "{mlir}");
        let unsigned = cast(HirType::F64, HirType::U8);
        assert!(unsigned.contains("arith.fptoui"), "{unsigned}");
    }

    #[test]
    fn halves_meet_through_f32_and_one_width_shares_its_bits() {
        let mlir = cast(HirType::F16, HirType::BF16);
        assert!(
            mlir.contains("arith.extf") && mlir.contains("arith.truncf"),
            "{mlir}"
        );
        let same_width = cast(HirType::I64, HirType::U64);
        assert!(!same_width.contains("arith.trunci"), "{same_width}");
        let mask = cast(HirType::Bool, HirType::I32);
        assert!(mask.contains("arith.extui"), "{mask}");
    }

    #[test]
    fn fp8_decodes_to_f32_and_encodes_from_f64() {
        let mlir = cast(HirType::F8E4M3, HirType::F32);
        assert!(mlir.contains("arith.bitcast"), "{mlir}");
        let mlir = cast(HirType::F32, HirType::F8E5M2);
        assert!(
            mlir.contains("arith.extf") && mlir.contains("arith.trunci"),
            "{mlir}"
        );
    }
}
