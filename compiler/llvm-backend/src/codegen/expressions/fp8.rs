// FP8 values, which LLVM has no type for. Each is its byte pattern in an `i8`, and everything
// the language does with one is a conversion: `as`, a literal, `==` / `!=` through the
// `f32` both operands decode to.
//
// Decoding is exact: every FP8 value is an `f32`. Encoding rounds to nearest, ties to even,
// once, from an `f64` that holds the source exactly (every other float, and every integer an
// FP8 value can reach). Narrowing an `f64` through `f32` first would round twice, and a value
// just above a midpoint would land on it and then tie the wrong way. Past the largest finite
// value, `f8e4m3` (no infinity) saturates and `f8e5m2` overflows to infinity as IEEE does.
// `mlir-backend/src/tensor_fp8.rs` computes the same functions for `.cast` and `@`.

use inkwell::IntPredicate;
use inkwell::values::{BasicValueEnum, FloatValue, IntValue};

use crate::codegen::context::CodegenContext;
use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;

/// The layout of one FP8 format: a sign bit, then the exponent, then `mantissa` bits.
pub(crate) struct Fp8Format {
    mantissa: u32,
    bias: i32,
    /// The magnitude code of the largest finite value.
    max_finite: u8,
    /// The magnitude code a value past `max_finite` rounds to: itself for the saturating
    /// format, infinity for the IEEE one.
    overflow: u8,
    nan: u8,
    /// The first magnitude code that is not a number: NaN, or infinity then NaN.
    special: u8,
}

/// `f8e4m3`: bias 7, no infinity, NaN only at `S.1111.111`, largest finite 448.
const E4M3: Fp8Format = Fp8Format {
    mantissa: 3,
    bias: 7,
    max_finite: 0x7E,
    overflow: 0x7E,
    nan: 0x7F,
    special: 0x7F,
};

/// `f8e5m2`: bias 15, IEEE infinities and NaNs in the top exponent, largest finite 57344.
const E5M2: Fp8Format = Fp8Format {
    mantissa: 2,
    bias: 15,
    max_finite: 0x7B,
    overflow: 0x7C,
    nan: 0x7E,
    special: 0x7C,
};

const F64_SIGN: u64 = 1 << 63;
const F64_INFINITY: u64 = 0x7FF0_0000_0000_0000;
const F64_MANTISSA: u32 = 52;
const F64_BIAS: i32 = 1023;
const F32_MANTISSA: u32 = 23;
const F32_BIAS: i32 = 127;
const F32_INFINITY: u32 = 0x7F80_0000;
const SIGN: u8 = 0x80;

impl Fp8Format {
    pub(crate) fn of(ty: &Type) -> Option<&'static Fp8Format> {
        match ty {
            Type::F8E4M3 => Some(&E4M3),
            Type::F8E5M2 => Some(&E5M2),
            _ => None,
        }
    }

    /// The `f64` bits of the smallest normal value; below them the code is subnormal.
    fn min_normal_bits(&self) -> u64 {
        ((1 - self.bias + F64_BIAS) as u64) << F64_MANTISSA
    }

    /// The power of two whose `f64` spacing is the format's subnormal step, so adding a
    /// subnormal magnitude to it rounds that magnitude to a whole number of steps, to
    /// nearest and ties to even, in the hardware's own addition.
    fn subnormal_magic(&self) -> f64 {
        let exponent = 1 - self.bias - self.mantissa as i32 + F64_MANTISSA as i32;
        f64::from_bits(((exponent + F64_BIAS) as u64) << F64_MANTISSA)
    }

    /// Subtracted from an `f64` bit pattern shifted down to this format's width, to move
    /// its exponent from the `f64` bias to this format's bias.
    fn rebias(&self) -> u64 {
        ((F64_BIAS - self.bias) as u64) << self.mantissa
    }

    /// The code nearest `value`.
    pub(crate) fn encode(&self, value: f64) -> u8 {
        let bits = value.to_bits();
        let sign = ((bits >> 56) as u8) & SIGN;
        let magnitude = bits & !F64_SIGN;
        if magnitude > F64_INFINITY {
            return self.nan | sign;
        }
        let code = if magnitude < self.min_normal_bits() {
            let magic = self.subnormal_magic();
            (f64::from_bits(magnitude) + magic).to_bits() - magic.to_bits()
        } else {
            let shift = F64_MANTISSA - self.mantissa;
            let even = (magnitude >> shift) & 1;
            ((magnitude + (1 << (shift - 1)) - 1 + even) >> shift) - self.rebias()
        };
        match code > u64::from(self.max_finite) {
            true => self.overflow | sign,
            false => code as u8 | sign,
        }
    }

    /// The value `code` stands for.
    #[cfg(test)]
    pub(crate) fn decode(&self, code: u8) -> f32 {
        let sign = u32::from(code & SIGN) << 24;
        let magnitude = u32::from(code & !SIGN);
        let fraction = magnitude & ((1 << self.mantissa) - 1);
        let shift = F32_MANTISSA - self.mantissa;
        let bits = if magnitude >= u32::from(self.special) {
            F32_INFINITY | (fraction << shift)
        } else if magnitude >> self.mantissa == 0 {
            (fraction as f32 * self.subnormal_step()).to_bits()
        } else {
            (magnitude << shift) + (((F32_BIAS - self.bias) as u32) << F32_MANTISSA)
        };
        f32::from_bits(bits | sign)
    }

    /// The value of the lowest mantissa bit of a subnormal, `2^(1 - bias - mantissa)`.
    fn subnormal_step(&self) -> f32 {
        let exponent = 1 - self.bias - self.mantissa as i32;
        f32::from_bits(((exponent + F32_BIAS) as u32) << F32_MANTISSA)
    }
}

impl<'ctx> CodegenContext<'ctx> {
    /// The `i8` constant `value` rounds to in `format`.
    pub(crate) fn fp8_constant(&self, value: f64, format: &Fp8Format) -> BasicValueEnum<'ctx> {
        self.context
            .i8_type()
            .const_int(u64::from(format.encode(value)), false)
            .into()
    }

    /// `value`, of type `from`, converted to `to` as `as` converts it, where one of the two
    /// is an FP8 type.
    pub(crate) fn convert_fp8(
        &mut self,
        value: BasicValueEnum<'ctx>,
        (from, to): (&Type, &Type),
        target: inkwell::types::BasicTypeEnum<'ctx>,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        if let Some(format) = Fp8Format::of(from) {
            let wide = self.fp8_to_f32(value.into_int_value(), format)?;
            if let Some(narrow) = Fp8Format::of(to) {
                let exact =
                    self.builder
                        .build_float_ext(wide, self.context.f64_type(), "fp8.wide")?;
                return Ok(self.fp8_from_f64(exact, narrow)?.into());
            }
            if to.is_integer() {
                return self.saturating_float_to_int(
                    wide,
                    target.into_int_type(),
                    to.is_unsigned_int(),
                );
            }
            // Every FP8 value is exact in each wider float, so either direction is exact.
            let target = target.into_float_type();
            return Ok(match target.get_bit_width() > 32 {
                true => self.builder.build_float_ext(wide, target, "fp8.f2f")?,
                false => self.builder.build_float_trunc(wide, target, "fp8.f2f")?,
            }
            .into());
        }
        let Some(format) = Fp8Format::of(to) else {
            return Err(CodegenError::InternalError(
                "an FP8 conversion with no FP8 side".to_string(),
            ));
        };
        let f64_type = self.context.f64_type();
        let exact = match value {
            BasicValueEnum::FloatValue(float) => {
                self.builder.build_float_ext(float, f64_type, "fp8.src")?
            }
            BasicValueEnum::IntValue(int) if from.is_unsigned_int() => self
                .builder
                .build_unsigned_int_to_float(int, f64_type, "fp8.src")?,
            BasicValueEnum::IntValue(int) => self
                .builder
                .build_signed_int_to_float(int, f64_type, "fp8.src")?,
            _ => {
                return Err(CodegenError::InternalError(
                    "an FP8 conversion from a value that is not a number".to_string(),
                ));
            }
        };
        Ok(self.fp8_from_f64(exact, format)?.into())
    }

    /// The `f32` the code `code` stands for. Exact.
    pub(crate) fn fp8_to_f32(
        &self,
        code: IntValue<'ctx>,
        format: &Fp8Format,
    ) -> CodegenResult<FloatValue<'ctx>> {
        let (b, i32_type) = (&self.builder, self.context.i32_type());
        let constant = |n: u32| i32_type.const_int(u64::from(n), false);
        let code = b.build_int_z_extend(code, i32_type, "fp8.code")?;
        let sign = b.build_left_shift(
            b.build_and(code, constant(u32::from(SIGN)), "fp8.sign")?,
            constant(24),
            "fp8.sign",
        )?;
        let magnitude = b.build_and(code, constant(u32::from(!SIGN)), "fp8.mag")?;
        let fraction = b.build_and(magnitude, constant((1 << format.mantissa) - 1), "fp8.frac")?;
        let shift = constant(F32_MANTISSA - format.mantissa);
        let special = b.build_or(
            constant(F32_INFINITY),
            b.build_left_shift(fraction, shift, "fp8.special")?,
            "fp8.special",
        )?;
        let normal = b.build_int_add(
            b.build_left_shift(magnitude, shift, "fp8.normal")?,
            constant(((F32_BIAS - format.bias) as u32) << F32_MANTISSA),
            "fp8.normal",
        )?;
        let f32_type = self.context.f32_type();
        let steps = b.build_unsigned_int_to_float(fraction, f32_type, "fp8.steps")?;
        let subnormal = b.build_float_mul(
            steps,
            f32_type.const_float(f64::from(format.subnormal_step())),
            "fp8.subnormal",
        )?;
        let subnormal = b.build_bit_cast(subnormal, i32_type, "fp8.subnormal")?;
        let is_special = b.build_int_compare(
            IntPredicate::UGE,
            magnitude,
            constant(u32::from(format.special)),
            "fp8.is_special",
        )?;
        let is_subnormal = b.build_int_compare(
            IntPredicate::ULT,
            magnitude,
            constant(1 << format.mantissa),
            "fp8.is_subnormal",
        )?;
        let finite = b.build_select(
            is_subnormal,
            subnormal.into_int_value(),
            normal,
            "fp8.finite",
        )?;
        let bits = b.build_select(is_special, special, finite.into_int_value(), "fp8.bits")?;
        let bits = b.build_or(bits.into_int_value(), sign, "fp8.bits")?;
        Ok(b.build_bit_cast(bits, f32_type, "fp8.value")?
            .into_float_value())
    }

    /// The code nearest `value`, an `f64`, in `format`: [`Fp8Format::encode`] at run time.
    pub(crate) fn fp8_from_f64(
        &self,
        value: FloatValue<'ctx>,
        format: &Fp8Format,
    ) -> CodegenResult<IntValue<'ctx>> {
        let (b, i64_type) = (&self.builder, self.context.i64_type());
        let constant = |n: u64| i64_type.const_int(n, false);
        let f64_type = self.context.f64_type();
        let bits = b
            .build_bit_cast(value, i64_type, "fp8.bits")?
            .into_int_value();
        let sign = b.build_and(
            b.build_right_shift(bits, constant(56), false, "fp8.sign")?,
            constant(u64::from(SIGN)),
            "fp8.sign",
        )?;
        let magnitude = b.build_and(bits, constant(!F64_SIGN), "fp8.mag")?;

        let magic = format.subnormal_magic();
        let absolute = b.build_bit_cast(magnitude, f64_type, "fp8.abs")?;
        let rounded = b.build_float_add(
            absolute.into_float_value(),
            f64_type.const_float(magic),
            "fp8.magic",
        )?;
        let subnormal = b.build_int_sub(
            b.build_bit_cast(rounded, i64_type, "fp8.magic")?
                .into_int_value(),
            constant(magic.to_bits()),
            "fp8.subnormal",
        )?;

        let shift = u64::from(F64_MANTISSA - format.mantissa);
        let even = b.build_and(
            b.build_right_shift(magnitude, constant(shift), false, "fp8.even")?,
            constant(1),
            "fp8.even",
        )?;
        let biased = b.build_int_add(
            b.build_int_add(magnitude, constant((1 << (shift - 1)) - 1), "fp8.half")?,
            even,
            "fp8.tie",
        )?;
        let normal = b.build_int_sub(
            b.build_right_shift(biased, constant(shift), false, "fp8.normal")?,
            constant(format.rebias()),
            "fp8.normal",
        )?;

        let is_subnormal = b.build_int_compare(
            IntPredicate::ULT,
            magnitude,
            constant(format.min_normal_bits()),
            "fp8.is_subnormal",
        )?;
        let code = b
            .build_select(is_subnormal, subnormal, normal, "fp8.code")?
            .into_int_value();
        let past = b.build_int_compare(
            IntPredicate::UGT,
            code,
            constant(u64::from(format.max_finite)),
            "fp8.past",
        )?;
        let code = b
            .build_select(past, constant(u64::from(format.overflow)), code, "fp8.code")?
            .into_int_value();
        let is_nan = b.build_int_compare(
            IntPredicate::UGT,
            magnitude,
            constant(F64_INFINITY),
            "fp8.is_nan",
        )?;
        let code = b
            .build_select(is_nan, constant(u64::from(format.nan)), code, "fp8.code")?
            .into_int_value();
        let code = b.build_or(code, sign, "fp8.signed")?;
        Ok(b.build_int_truncate(code, self.context.i8_type(), "fp8")?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The finite values of `format` in increasing order, from every code.
    fn finite_values(format: &Fp8Format) -> Vec<f64> {
        let mut values: Vec<f64> = (0..=u8::MAX)
            .map(|code| f64::from(format.decode(code)))
            .filter(|value| value.is_finite())
            .collect();
        values.sort_by(f64::total_cmp);
        values.dedup();
        values
    }

    /// Round to nearest, ties to the code with an even mantissa, by search over the values.
    fn reference(format: &Fp8Format, value: f64) -> u8 {
        let values = finite_values(format);
        let largest = values[values.len() - 1];
        let magnitude = value.abs();
        let sign = if value.is_sign_negative() { SIGN } else { 0 };
        let past_largest = |m: f64| {
            // The midpoint between the largest value and the next one the exponent would
            // give, where rounding leaves the finite range.
            let ulp = largest - values[values.len() - 2];
            m >= largest + ulp / 2.0
        };
        if past_largest(magnitude) {
            return format.overflow | sign;
        }
        let code_of = |v: f64| {
            (0..=0x7Fu8)
                .find(|&code| f64::from(format.decode(code)) == v)
                .expect("a decoded value has a code")
        };
        let above = values
            .iter()
            .copied()
            .find(|&v| v >= magnitude)
            .unwrap_or(largest);
        let below = values
            .iter()
            .copied()
            .rev()
            .find(|&v| v <= magnitude)
            .unwrap_or(0.0);
        let (to_above, to_below) = (above - magnitude, magnitude - below);
        let tie_goes_below = to_above == to_below && code_of(below) % 2 == 0;
        let chosen = if to_below < to_above || tie_goes_below {
            below
        } else {
            above
        };
        code_of(chosen) | sign
    }

    #[test]
    fn decoding_gives_the_documented_values() {
        assert_eq!(E4M3.decode(0x7E), 448.0);
        assert_eq!(E4M3.decode(0x01), 2f32.powi(-9));
        assert_eq!(E4M3.decode(0x08), 2f32.powi(-6));
        assert_eq!(E4M3.decode(0x38), 1.0);
        assert_eq!(E4M3.decode(0xB8), -1.0);
        assert!(E4M3.decode(0x7F).is_nan() && E4M3.decode(0xFF).is_nan());
        assert_eq!(E5M2.decode(0x7B), 57344.0);
        assert_eq!(E5M2.decode(0x01), 2f32.powi(-16));
        assert_eq!(E5M2.decode(0x3C), 1.0);
        assert_eq!(E5M2.decode(0x7C), f32::INFINITY);
        assert_eq!(E5M2.decode(0xFC), f32::NEG_INFINITY);
        assert!(E5M2.decode(0x7D).is_nan() && E5M2.decode(0x7E).is_nan());
    }

    #[test]
    fn every_code_encodes_back_to_itself() {
        for format in [&E4M3, &E5M2] {
            for code in 0..=u8::MAX {
                let value = f64::from(format.decode(code));
                if value.is_nan() {
                    assert!(format.decode(format.encode(value)).is_nan());
                    continue;
                }
                assert_eq!(format.encode(value), code, "code {code:#04x}");
            }
        }
    }

    /// Every value between and around two neighbours, midpoints and their neighbouring
    /// doubles included, rounds as the search over the format's values says.
    #[test]
    fn encoding_rounds_to_nearest_even_once() {
        for format in [&E4M3, &E5M2] {
            let values = finite_values(format);
            for pair in values.windows(2) {
                let (low, high) = (pair[0], pair[1]);
                let middle = (low + high) / 2.0;
                for value in [
                    low,
                    (low + middle) / 2.0,
                    middle.next_down(),
                    middle,
                    middle.next_up(),
                    (middle + high) / 2.0,
                ] {
                    for signed in [value, -value] {
                        assert_eq!(
                            format.encode(signed),
                            reference(format, signed),
                            "{signed:e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn past_the_range_saturates_or_overflows_by_format() {
        assert_eq!(E4M3.encode(463.999), 0x7E);
        assert_eq!(E4M3.encode(464.0), 0x7E);
        assert_eq!(E4M3.encode(1e300), 0x7E);
        assert_eq!(E4M3.encode(f64::INFINITY), 0x7E);
        assert_eq!(E4M3.encode(f64::NEG_INFINITY), 0xFE);
        assert_eq!(E5M2.encode(61439.0), 0x7B);
        assert_eq!(E5M2.encode(61440.0), 0x7C);
        assert_eq!(E5M2.encode(f64::NEG_INFINITY), 0xFC);
        assert!(E4M3.decode(E4M3.encode(f64::NAN)).is_nan());
        assert!(E5M2.decode(E5M2.encode(f64::NAN)).is_nan());
        assert_eq!(E4M3.encode(-0.0), 0x80);
        assert_eq!(
            E4M3.encode(2f64.powi(-11)),
            0x00,
            "a quarter step rounds to zero"
        );
    }
}
