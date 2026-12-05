// FP8 elements, which a tensor holds as their byte patterns in `i8` (LLVM, and so MLIR's lowering
// to it, has no FP8 type). `.cast` and the operands of `@` and `einsum` convert them with the
// integer and float operations below, which lower on the host and on a GPU alike.
//
// Decoding is exact: every FP8 value is an `f32`. Encoding rounds to nearest, ties to even, once,
// from an `f64` that holds the source exactly: through `f32` a value just above a midpoint would
// round onto it and then tie the wrong way. Past the largest finite value `f8e4m3` (no infinity)
// saturates and `f8e5m2` overflows to infinity, as the scalar `as` in the LLVM backend does
// (`codegen/expressions/fp8.rs`, whose unit tests check the algorithm against a search over
// every value).

use crate::{errors::MlirError, tensor_reduce::append};

use melior::{
    Context,
    dialect::arith::{self, CmpiPredicate},
    ir::{
        Block, Location, Value,
        attribute::{FloatAttribute, IntegerAttribute},
        r#type::IntegerType,
    },
};
use neuro_hir::HirType;

/// The layout of one FP8 format: a sign bit, then the exponent, then `mantissa` bits.
pub(crate) struct Fp8Format {
    mantissa: u32,
    bias: i32,
    /// The magnitude code of the largest finite value.
    max_finite: u8,
    /// The magnitude code past `max_finite` rounds to: itself, or infinity.
    overflow: u8,
    nan: u8,
    /// The first magnitude code that is not a finite number.
    special: u8,
}

const E4M3: Fp8Format = Fp8Format {
    mantissa: 3,
    bias: 7,
    max_finite: 0x7E,
    overflow: 0x7E,
    nan: 0x7F,
    special: 0x7F,
};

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
    pub(crate) fn of(ty: &HirType) -> Option<&'static Fp8Format> {
        match ty {
            HirType::F8E4M3 => Some(&E4M3),
            HirType::F8E5M2 => Some(&E5M2),
            _ => None,
        }
    }
}

/// Integer and float constants appended to one block.
struct Constants<'c, 'a> {
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
}

impl<'c, 'a> Constants<'c, 'a> {
    fn integer(&self, bits: u32, value: u64) -> Result<Value<'c, 'a>, MlirError> {
        let ty = IntegerType::new(self.context, bits).into();
        append(
            self.block,
            arith::constant(
                self.context,
                IntegerAttribute::new(ty, value as i64).into(),
                self.location,
            ),
        )
    }

    fn float(&self, ty: melior::ir::Type<'c>, value: f64) -> Result<Value<'c, 'a>, MlirError> {
        append(
            self.block,
            arith::constant(
                self.context,
                FloatAttribute::new(self.context, ty, value).into(),
                self.location,
            ),
        )
    }
}

/// The `f32` the `i8` code `code` stands for in `format`. Exact.
pub(crate) fn decode<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    code: Value<'c, 'a>,
    format: &Fp8Format,
) -> Result<Value<'c, 'a>, MlirError> {
    let constants = Constants {
        context,
        location,
        block,
    };
    let word = |n: u32| constants.integer(32, u64::from(n));
    let i32_type = IntegerType::new(context, 32).into();
    let f32_type = melior::ir::Type::float32(context);
    let code = append(block, arith::extui(code, i32_type, location))?;
    let sign = append(block, arith::andi(code, word(u32::from(SIGN))?, location))?;
    let sign = append(block, arith::shli(sign, word(24)?, location))?;
    let magnitude = append(block, arith::andi(code, word(u32::from(!SIGN))?, location))?;
    let fraction = append(
        block,
        arith::andi(magnitude, word((1 << format.mantissa) - 1)?, location),
    )?;
    let shift = word(F32_MANTISSA - format.mantissa)?;
    let shifted_fraction = append(block, arith::shli(fraction, shift, location))?;
    let special = append(
        block,
        arith::ori(word(F32_INFINITY)?, shifted_fraction, location),
    )?;
    let shifted = append(block, arith::shli(magnitude, shift, location))?;
    let normal = append(
        block,
        arith::addi(
            shifted,
            word(((F32_BIAS - format.bias) as u32) << F32_MANTISSA)?,
            location,
        ),
    )?;
    let steps = append(block, arith::uitofp(fraction, f32_type, location))?;
    let step = 2f64.powi(1 - format.bias - format.mantissa as i32);
    let subnormal = append(
        block,
        arith::mulf(steps, constants.float(f32_type, step)?, location),
    )?;
    let subnormal = append(block, arith::bitcast(subnormal, i32_type, location))?;
    let is_special = append(
        block,
        arith::cmpi(
            context,
            CmpiPredicate::Uge,
            magnitude,
            word(u32::from(format.special))?,
            location,
        ),
    )?;
    let is_subnormal = append(
        block,
        arith::cmpi(
            context,
            CmpiPredicate::Ult,
            magnitude,
            word(1 << format.mantissa)?,
            location,
        ),
    )?;
    let finite = append(
        block,
        arith::select(is_subnormal, subnormal, normal, location),
    )?;
    let bits = append(block, arith::select(is_special, special, finite, location))?;
    let bits = append(block, arith::ori(bits, sign, location))?;
    append(block, arith::bitcast(bits, f32_type, location))
}

/// The `i8` code nearest `value`, an `f64`, in `format`.
pub(crate) fn encode<'c, 'a>(
    context: &'c Context,
    location: Location<'c>,
    block: &'a Block<'c>,
    value: Value<'c, 'a>,
    format: &Fp8Format,
) -> Result<Value<'c, 'a>, MlirError> {
    let constants = Constants {
        context,
        location,
        block,
    };
    let word = |n: u64| constants.integer(64, n);
    let i64_type = IntegerType::new(context, 64).into();
    let f64_type = melior::ir::Type::float64(context);
    let compare =
        |predicate, lhs, rhs| append(block, arith::cmpi(context, predicate, lhs, rhs, location));
    let bits = append(block, arith::bitcast(value, i64_type, location))?;
    let sign = append(block, arith::shrui(bits, word(56)?, location))?;
    let sign = append(block, arith::andi(sign, word(u64::from(SIGN))?, location))?;
    let magnitude = append(block, arith::andi(bits, word(!F64_SIGN)?, location))?;

    // Adding a subnormal magnitude to the power of two whose spacing is the format's subnormal
    // step rounds it to a whole number of steps, in the float addition's own rounding.
    let exponent = 1 - format.bias - format.mantissa as i32 + F64_MANTISSA as i32;
    let magic = f64::from_bits(((exponent + F64_BIAS) as u64) << F64_MANTISSA);
    let absolute = append(block, arith::bitcast(magnitude, f64_type, location))?;
    let rounded = append(
        block,
        arith::addf(absolute, constants.float(f64_type, magic)?, location),
    )?;
    let rounded = append(block, arith::bitcast(rounded, i64_type, location))?;
    let subnormal = append(
        block,
        arith::subi(rounded, word(magic.to_bits())?, location),
    )?;

    let shift = u64::from(F64_MANTISSA - format.mantissa);
    let even = append(block, arith::shrui(magnitude, word(shift)?, location))?;
    let even = append(block, arith::andi(even, word(1)?, location))?;
    let biased = append(
        block,
        arith::addi(magnitude, word((1 << (shift - 1)) - 1)?, location),
    )?;
    let biased = append(block, arith::addi(biased, even, location))?;
    let normal = append(block, arith::shrui(biased, word(shift)?, location))?;
    let rebias = ((F64_BIAS - format.bias) as u64) << format.mantissa;
    let normal = append(block, arith::subi(normal, word(rebias)?, location))?;

    let min_normal = ((1 - format.bias + F64_BIAS) as u64) << F64_MANTISSA;
    let is_subnormal = compare(CmpiPredicate::Ult, magnitude, word(min_normal)?)?;
    let code = append(
        block,
        arith::select(is_subnormal, subnormal, normal, location),
    )?;
    let past = compare(
        CmpiPredicate::Ugt,
        code,
        word(u64::from(format.max_finite))?,
    )?;
    let code = append(
        block,
        arith::select(past, word(u64::from(format.overflow))?, code, location),
    )?;
    let is_nan = compare(CmpiPredicate::Ugt, magnitude, word(F64_INFINITY)?)?;
    let code = append(
        block,
        arith::select(is_nan, word(u64::from(format.nan))?, code, location),
    )?;
    let code = append(block, arith::ori(code, sign, location))?;
    append(
        block,
        arith::trunci(code, IntegerType::new(context, 8).into(), location),
    )
}
