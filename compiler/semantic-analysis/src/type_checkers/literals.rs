use super::TypeChecker;
use crate::errors::TypeError;
use crate::types::Type;
use shared_types::{FloatSuffix, IntSuffix, Span};

/// The smallest magnitude an `f16` literal rounds up to infinity from: its largest finite
/// value, 65504, plus half a unit in the last place (32 / 2).
const F16_OVERFLOW_AT: f64 = 65520.0;

/// The same bounds for the FP8 formats: `f8e4m3`'s largest finite value 448 plus 16, past
/// which it would round to its NaN pattern, and `f8e5m2`'s 57344 plus 4096. The tie at 464
/// itself goes to 448, whose significand is the even one, so `f8e4m3` overflows only past it.
const F8E4M3_OVERFLOW_PAST: f64 = 464.0;
const F8E5M2_OVERFLOW_AT: f64 = 61440.0;

/// The same bound for `bf16`: `2^128 - 2^119`, its largest finite value plus half an ulp.
const BF16_OVERFLOW_AT: f64 = 3.396_177_529_230_46e38;

impl TypeChecker {
    /// Whether an integer literal's value fits the range of a target type.
    ///
    /// The value is an `i128` so both ends of every type are expressible: `u64::MAX`
    /// exceeds an `i64`, and the most negative value of a signed type is written as a
    /// negation whose magnitude is one past that type's maximum.
    pub(crate) fn check_integer_range(&self, value: i128, target_ty: &Type) -> bool {
        let (min, max) = match target_ty {
            Type::I8 => (i8::MIN as i128, i8::MAX as i128),
            Type::I16 => (i16::MIN as i128, i16::MAX as i128),
            Type::I32 => (i32::MIN as i128, i32::MAX as i128),
            Type::I64 => (i64::MIN as i128, i64::MAX as i128),
            Type::U8 => (0, u8::MAX as i128),
            Type::U16 => (0, u16::MAX as i128),
            Type::U32 => (0, u32::MAX as i128),
            Type::U64 => (0, u64::MAX as i128),
            _ => return false, // Not an integer type
        };
        value >= min && value <= max
    }

    /// Infer the type of an integer literal based on expected type
    /// Returns the inferred type and whether it's valid
    pub(crate) fn infer_integer_type(
        &mut self,
        value: i128,
        expected: Option<&Type>,
        span: Span,
    ) -> Type {
        if let Some(exp_ty) = expected {
            // A `T: Integer` may be instantiated as `i8` or as `u8`, and the body is checked
            // once, so its literal must fit both.
            if matches!(exp_ty, Type::Generic(_)) && self.is_integral(exp_ty) {
                if self.check_integer_range(value, &Type::I8)
                    && self.check_integer_range(value, &Type::U8)
                {
                    return exp_ty.clone();
                }
                self.record_error(TypeError::IntegerLiteralOutOfRange {
                    value,
                    ty: exp_ty.clone(),
                    span,
                });
                return Type::Unknown;
            }
            // If expected type is an integer type, try to use it
            if exp_ty.is_integer() {
                if self.check_integer_range(value, exp_ty) {
                    return exp_ty.clone();
                } else {
                    // Value doesn't fit in expected type
                    self.record_error(TypeError::IntegerLiteralOutOfRange {
                        value,
                        ty: exp_ty.clone(),
                        span,
                    });
                    return Type::Unknown;
                }
            }
        }

        // No expected type or expected type is not integer: default to i32
        // Also validate that the value fits in i32
        if self.check_integer_range(value, &Type::I32) {
            Type::I32
        } else {
            // Value doesn't fit in default i32, report an error
            self.record_error(TypeError::IntegerLiteralOutOfRange {
                value,
                ty: Type::I32,
                span,
            });
            Type::Unknown
        }
    }

    /// Resolve the type for a suffix-annotated integer literal, range-checking
    /// the value against the suffix type.
    pub(crate) fn infer_suffixed_integer_type(
        &mut self,
        value: i128,
        suffix: &IntSuffix,
        span: Span,
    ) -> Type {
        let ty = suffix_to_type(suffix);
        if self.check_integer_range(value, &ty) {
            ty
        } else {
            self.record_error(TypeError::IntegerLiteralOutOfRange { value, ty, span });
            Type::Unknown
        }
    }

    /// Refuse a float literal whose value rounds past its type's largest finite value (to
    /// infinity, or for `f8e4m3` to its NaN pattern), as an integer
    /// literal that does not fit is refused: the programmer wrote a number, not `inf`.
    /// The lexer parses every float literal as an `f64`, so one past `f64`'s range has
    /// already become infinite; the narrower types round from that `f64`.
    pub(crate) fn check_float_range(&mut self, value: f64, ty: &Type, span: Span) {
        let magnitude = value.abs();
        let overflows = match ty {
            Type::F64 => magnitude.is_infinite(),
            Type::F32 => (magnitude as f32).is_infinite(),
            Type::F16 => magnitude >= F16_OVERFLOW_AT,
            Type::BF16 => magnitude >= BF16_OVERFLOW_AT,
            Type::F8E4M3 => magnitude > F8E4M3_OVERFLOW_PAST,
            Type::F8E5M2 => magnitude >= F8E5M2_OVERFLOW_AT,
            // A `T: Float` literal must fit every float type, and `f16`'s range is the
            // narrowest.
            Type::Generic(_) => magnitude >= F16_OVERFLOW_AT,
            _ => false,
        };
        if overflows {
            self.record_error(TypeError::FloatLiteralOutOfRange {
                ty: ty.clone(),
                span,
            });
        }
    }

    /// Infer the type of a float literal based on expected type
    pub(crate) fn infer_float_type(&self, expected: Option<&Type>) -> Type {
        match expected {
            // FP8 has no arithmetic, but a literal is a value, not an operation.
            Some(exp_ty) if self.is_floating(exp_ty) || exp_ty.is_fp8() => exp_ty.clone(),
            _ => Type::F64,
        }
    }

    /// Resolve the type for a suffix-annotated float literal. The suffix
    /// overrides contextual inference; mismatches with an explicit annotation
    /// surface through the normal assignment type-check path.
    pub(crate) fn infer_suffixed_float_type(&self, suffix: &FloatSuffix) -> Type {
        float_suffix_to_type(suffix)
    }
}

pub(crate) fn float_suffix_to_type(suffix: &FloatSuffix) -> Type {
    match suffix {
        FloatSuffix::F16 => Type::F16,
        FloatSuffix::BF16 => Type::BF16,
        FloatSuffix::F32 => Type::F32,
        FloatSuffix::F64 => Type::F64,
    }
}

pub(crate) fn suffix_to_type(suffix: &IntSuffix) -> Type {
    match suffix {
        IntSuffix::I8 => Type::I8,
        IntSuffix::I16 => Type::I16,
        IntSuffix::I32 => Type::I32,
        IntSuffix::I64 => Type::I64,
        IntSuffix::U8 => Type::U8,
        IntSuffix::U16 => Type::U16,
        IntSuffix::U32 => Type::U32,
        IntSuffix::U64 => Type::U64,
    }
}
