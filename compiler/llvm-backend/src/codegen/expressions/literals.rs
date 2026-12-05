// Codegen for expressions: Literals, identifiers, constant folding, and casts.

use inkwell::intrinsics::Intrinsic;
use inkwell::values::*;
use neuro_hir::{HirExpr, HirExprKind};

use super::fp8::Fp8Format;
use crate::codegen::context::CodegenContext;
use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;

/// The inclusive value range of an integer type, as the widest signed integer that
/// holds every bound (`u64::MAX` does not fit an `i64`).
///
/// Used by the constant folder to reject a folded result the type cannot hold, the
/// same overflow the run-time checked arithmetic traps on.
fn int_type_range(ty: &Type) -> Option<(i128, i128)> {
    Some(match ty {
        Type::I8 => (i8::MIN as i128, i8::MAX as i128),
        Type::I16 => (i16::MIN as i128, i16::MAX as i128),
        Type::I32 => (i32::MIN as i128, i32::MAX as i128),
        Type::I64 => (i64::MIN as i128, i64::MAX as i128),
        Type::U8 => (0, u8::MAX as i128),
        Type::U16 => (0, u16::MAX as i128),
        Type::U32 => (0, u32::MAX as i128),
        Type::U64 => (0, u64::MAX as i128),
        _ => return None,
    })
}

/// The bit width of an integer type, which bounds a shift amount.
fn int_type_bits(ty: &Type) -> Option<u32> {
    Some(match ty {
        Type::I8 | Type::U8 => 8,
        Type::I16 | Type::U16 => 16,
        Type::I32 | Type::U32 => 32,
        Type::I64 | Type::U64 => 64,
        _ => return None,
    })
}

/// Truncate `f` toward zero into `ty`, clamping to the type's bounds and mapping NaN
/// to zero, the same total function `llvm.fpto{s,u}i.sat` computes at run time. Rust's
/// float-to-integer `as` is defined as exactly that saturating conversion.
fn saturating_float_to_int(f: f64, ty: &Type) -> i128 {
    match ty {
        Type::I8 => f as i8 as i128,
        Type::I16 => f as i16 as i128,
        Type::I32 => f as i32 as i128,
        Type::I64 => f as i64 as i128,
        Type::U8 => f as u8 as i128,
        Type::U16 => f as u16 as i128,
        Type::U32 => f as u32 as i128,
        Type::U64 => f as u64 as i128,
        _ => 0,
    }
}

/// The Neuro spelling of an integer type, for diagnostics.
fn int_type_name(ty: &Type) -> Option<&'static str> {
    Some(match ty {
        Type::I8 => "i8",
        Type::I16 => "i16",
        Type::I32 => "i32",
        Type::I64 => "i64",
        Type::U8 => "u8",
        Type::U16 => "u16",
        Type::U32 => "u32",
        Type::U64 => "u64",
        _ => return None,
    })
}

/// Reduce `v` to the value `ty` actually stores, discarding the bits above its width.
///
/// The folder computes in `i128` so no intermediate is lost, but a bitwise operator
/// applied to an unsigned operand produces a value the type cannot hold (`!0u8` is
/// `-1` in `i128`, `255` in `u8`). Truncating here keeps every folded value inside its
/// own type's range, which is what makes the arithmetic range check below meaningful.
fn truncate_int_to(v: i128, ty: &Type) -> i128 {
    match ty {
        Type::I8 => v as i8 as i128,
        Type::I16 => v as i16 as i128,
        Type::I32 => v as i32 as i128,
        Type::I64 => v as i64 as i128,
        Type::U8 => v as u8 as i128,
        Type::U16 => v as u16 as i128,
        Type::U32 => v as u32 as i128,
        Type::U64 => v as u64 as i128,
        _ => v,
    }
}

/// Apply `op` unless the division would overflow `ty`.
///
/// `MIN / -1` and `MIN % -1` both panic on the debug tier, but neither is caught by
/// the range check on its own: the remainder is `0`, which every type holds, and the
/// `i128` the folder computes in is far wider than the operands' type. The overflowing
/// pair is therefore recognised against the operand type's own minimum and reported as
/// the overflow it is.
fn divides_evenly(a: i128, b: i128, ty: &Type, op: fn(i128, i128) -> Option<i128>) -> Option<i128> {
    if b == -1 && int_type_range(ty).is_some_and(|(min, _)| a == min) {
        return None;
    }
    op(a, b)
}

/// Accept `value` only if it is representable in `ty`, else report the overflow.
///
/// A `const` initializer is evaluated by the compiler, so it never reaches the run-time
/// tier that would decide between panicking and wrapping. Both rules cannot hold at once
/// for the same written constant, and picking either would make the tier observable in a
/// value, so an overflowing constant expression is rejected outright.
///
/// `value` is `None` when the `i128` computation itself overflowed, which only the widest
/// `u64` operands can do.
fn checked_arith(value: Option<i128>, ty: &Type, op: &'static str) -> CodegenResult<FoldedConst> {
    let overflow = || CodegenError::ConstOverflow {
        op,
        ty: int_type_name(ty).unwrap_or("the target integer type"),
    };
    let v = value.ok_or_else(overflow)?;
    match int_type_range(ty) {
        Some((min, max)) if v < min || v > max => Err(overflow()),
        _ => Ok(FoldedConst::Int(v)),
    }
}

/// Trailing byte appended to a string literal's `.rodata` storage so the pointer
/// doubles as a valid C string for FFI. It is deliberately **excluded** from the
/// fat pointer's `len` field: `len` is the UTF-8 byte count of the literal's
/// content, and consumers must treat `len` as authoritative rather than scanning
/// for this terminator: interior NUL bytes (`"a\0b"`) are legal content.
const STRING_NULL_TERMINATOR: u8 = 0;

enum FoldedConst {
    /// Widened past `i64` so every integer type the language has, `u64` included,
    /// and every saturated float-to-integer cast is represented exactly.
    Int(i128),
    Float(f64),
    Bool(bool),
    Str(String),
}

impl FoldedConst {
    fn from_literal(lit: &shared_types::Literal) -> Self {
        match lit {
            shared_types::Literal::Integer(v, _) => FoldedConst::Int(*v),
            shared_types::Literal::Float(v, _) => FoldedConst::Float(*v),
            shared_types::Literal::Boolean(v) => FoldedConst::Bool(*v),
            // A `char` const folds as its 32-bit code point; `map_int_type(Char)`
            // (i32) gives the slot the correct width when emitted.
            shared_types::Literal::Char(c) => FoldedConst::Int(*c as i128),
            shared_types::Literal::String(s) => FoldedConst::Str(s.clone()),
        }
    }

    fn from_llvm(bv: BasicValueEnum<'_>) -> CodegenResult<Self> {
        match bv {
            BasicValueEnum::IntValue(i) => {
                // LLVM stores booleans as i1 integers; anything else is a general int.
                if i.get_type().get_bit_width() == 1 {
                    Ok(FoldedConst::Bool(i.get_zero_extended_constant() != Some(0)))
                } else {
                    Ok(FoldedConst::Int(
                        i.get_sign_extended_constant().unwrap_or(0) as i128,
                    ))
                }
            }
            BasicValueEnum::FloatValue(f) => Ok(FoldedConst::Float(
                f.get_constant().map(|(v, _)| v).unwrap_or(0.0),
            )),
            BasicValueEnum::StructValue(_) => Err(CodegenError::InternalError(
                "cannot reconstruct string const for nested evaluation".into(),
            )),
            _ => Err(CodegenError::InternalError(
                "unexpected LLVM value kind in const context".into(),
            )),
        }
    }

    fn cast_to(self, target: &Type) -> Self {
        match (self, target) {
            (FoldedConst::Int(i), t) if t.is_integer() => FoldedConst::Int(truncate_int_to(i, t)),
            (FoldedConst::Int(i), t) if t.is_float() => FoldedConst::Float(i as f64),
            (FoldedConst::Float(f), t) if t.is_integer() => {
                FoldedConst::Int(saturating_float_to_int(f, t))
            }
            (FoldedConst::Float(f), t) if t.is_float() => FoldedConst::Float(f),
            (FoldedConst::Bool(b), t) if t.is_integer() => FoldedConst::Int(b as i128),
            (v, _) => v,
        }
    }
}

impl<'ctx> CodegenContext<'ctx> {
    /// Generate code for a literal expression.
    ///
    /// `ty` is the literal's *resolved* type, taken from its HIR node. An unsuffixed
    /// literal has no width of its own. The frontend picks one from the context
    /// (`take(0.75)` where `take` wants `f32`), and the emitted constant must use that
    /// type. Falling back to the suffix default here would produce a `double` where the
    /// callee expects a `float`, which nothing downstream coerces at a call or return.
    /// The suffix rule stays as the fallback for the few positions where the resolved
    /// type is not itself numeric (a generic parameter left abstract, say).
    pub(crate) fn codegen_literal(
        &self,
        lit: &shared_types::Literal,
        ty: &Type,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        match lit {
            shared_types::Literal::Integer(val, suffix_opt) => {
                use shared_types::IntSuffix;
                let llvm_ty = if ty.is_int_like() {
                    self.type_mapper.map_int_type(ty)
                } else {
                    match suffix_opt {
                        None | Some(IntSuffix::I32) | Some(IntSuffix::U32) => {
                            self.context.i32_type()
                        }
                        Some(IntSuffix::I8) | Some(IntSuffix::U8) => self.context.i8_type(),
                        Some(IntSuffix::I16) | Some(IntSuffix::U16) => self.context.i16_type(),
                        Some(IntSuffix::I64) | Some(IntSuffix::U64) => self.context.i64_type(),
                    }
                };
                Ok(llvm_ty
                    .const_int(*val as u64, !ty.is_unsigned_like())
                    .into())
            }
            shared_types::Literal::Float(val, suffix_opt) => {
                use shared_types::FloatSuffix;
                if let Some(format) = Fp8Format::of(ty) {
                    return Ok(self.fp8_constant(*val, format));
                }
                let llvm_ty = match ty {
                    Type::F16 => self.context.f16_type(),
                    Type::BF16 => self.context.bf16_type(),
                    Type::F32 => self.context.f32_type(),
                    Type::F64 => self.context.f64_type(),
                    _ => match suffix_opt {
                        Some(FloatSuffix::F16) => self.context.f16_type(),
                        Some(FloatSuffix::BF16) => self.context.bf16_type(),
                        Some(FloatSuffix::F32) => self.context.f32_type(),
                        None | Some(FloatSuffix::F64) => self.context.f64_type(),
                    },
                };
                Ok(llvm_ty.const_float(*val).into())
            }
            shared_types::Literal::Boolean(val) => Ok(self
                .context
                .bool_type()
                .const_int(*val as u64, false)
                .into()),
            // A `char` is its 32-bit Unicode scalar value held in an i32.
            shared_types::Literal::Char(c) => {
                Ok(self.context.i32_type().const_int(*c as u64, false).into())
            }
            shared_types::Literal::String(s) => {
                // Literals are not heap-allocated: the UTF-8 bytes live in `.rodata` for the
                // program's lifetime, followed by the `STRING_NULL_TERMINATOR`.
                let global_string = self.text_global(s, "str");

                // `len` is the content's UTF-8 byte count and excludes the appended terminator;
                // it is the authoritative length (interior NULs included). See STRING_NULL_TERMINATOR.
                let byte_len = self.context.i64_type().const_int(s.len() as u64, false);

                // Build { ptr, i64 } via insertvalue instructions rather than a constant
                // aggregate so that LLVM emits a PC-relative reference for the pointer field,
                // which is required for PIE/PIC builds (avoids R_X86_64_32 relocations).
                let ptr_type = self.context.ptr_type(inkwell::AddressSpace::default());
                let fat_ptr_type = self
                    .context
                    .struct_type(&[ptr_type.into(), self.context.i64_type().into()], false);

                let with_ptr = self
                    .builder
                    .build_insert_value(
                        fat_ptr_type.get_undef(),
                        global_string.as_pointer_value(),
                        0,
                        "str.ptr",
                    )
                    .map_err(|e| CodegenError::LlvmError(format!("failed to insert ptr: {}", e)))?
                    .into_struct_value();

                let fat_ptr = self
                    .builder
                    .build_insert_value(with_ptr, byte_len, 1, "str.fat")
                    .map_err(|e| CodegenError::LlvmError(format!("failed to insert len: {}", e)))?
                    .into_struct_value();

                Ok(fat_ptr.into())
            }
        }
    }

    /// Generate code for an identifier (variable reference).
    ///
    /// A local or parameter is resolved before `const_values`, so it shadows a module
    /// constant of the same name as the checker resolves it. A body-level `const` that
    /// shadows a local unbinds the local for its scope (`bind_const`).
    pub(crate) fn codegen_identifier(&self, name: &str) -> CodegenResult<BasicValueEnum<'ctx>> {
        let Some(ptr) = self.variables.get(name) else {
            return self
                .const_values
                .get(name)
                .copied()
                .ok_or_else(|| CodegenError::UndefinedVariable(name.to_string()));
        };

        let var_type = self.variable_types.get(name).ok_or_else(|| {
            CodegenError::InternalError(format!("missing type for variable {}", name))
        })?;

        self.builder
            .build_load(*var_type, *ptr, name)
            .map_err(|e| CodegenError::LlvmError(format!("failed to load variable: {}", e)))
    }

    /// Like `codegen_const_expr` but emits the LLVM constant at the width/type
    /// specified by `declared_ty`, avoiding silent i32 truncation for i64/u8/etc.
    pub(crate) fn codegen_const_expr_typed(
        &self,
        expr: &HirExpr,
        declared_ty: &crate::types::Type,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let folded = Self::fold_const(expr, &self.const_values)?;
        Ok(self.const_folded_to_llvm_typed(&folded, declared_ty))
    }

    /// Rust-level constant folder. Returns a `FoldedConst` scalar.
    fn fold_const(
        expr: &HirExpr,
        consts: &std::collections::HashMap<String, BasicValueEnum<'_>>,
    ) -> CodegenResult<FoldedConst> {
        match &expr.kind {
            HirExprKind::Literal(lit) => Ok(FoldedConst::from_literal(lit)),
            HirExprKind::Unary { op, operand } => {
                let v = Self::fold_const(operand, consts)?;
                let ty = crate::types::Type::from_hir(&expr.ty);
                match op {
                    ast_types::UnaryOp::Negate => match v {
                        FoldedConst::Int(i) => checked_arith(i.checked_neg(), &ty, "-"),
                        FoldedConst::Float(f) => Ok(FoldedConst::Float(-f)),
                        _ => Err(CodegenError::InternalError(
                            "negate on non-numeric const".into(),
                        )),
                    },
                    ast_types::UnaryOp::Not => match v {
                        FoldedConst::Bool(b) => Ok(FoldedConst::Bool(!b)),
                        _ => Err(CodegenError::InternalError("not on non-bool const".into())),
                    },
                    ast_types::UnaryOp::BitNot => match v {
                        // `!` cannot overflow: every bit pattern of the type is a value
                        // of the type. Truncating keeps `!0u8` at `255` rather than the
                        // `i128` `-1`.
                        FoldedConst::Int(i) => Ok(FoldedConst::Int(truncate_int_to(!i, &ty))),
                        _ => Err(CodegenError::InternalError(
                            "bitnot on non-integer const".into(),
                        )),
                    },
                }
            }
            HirExprKind::Binary { op, left, right } => {
                let l = Self::fold_const(left, consts)?;
                let r = Self::fold_const(right, consts)?;
                use ast_types::BinaryOp;
                // The node's own resolved type bounds the arithmetic below. A comparison
                // resolves to `bool`, for which `int_type_range` yields no bounds and the
                // check is a no-op, so the arithmetic arms are the only ones it reaches.
                let ty = crate::types::Type::from_hir(&expr.ty);
                match (l, r) {
                    (FoldedConst::Int(a), FoldedConst::Int(b)) => match op {
                        BinaryOp::Add => checked_arith(a.checked_add(b), &ty, "+"),
                        BinaryOp::Subtract => checked_arith(a.checked_sub(b), &ty, "-"),
                        BinaryOp::Multiply => checked_arith(a.checked_mul(b), &ty, "*"),
                        BinaryOp::Divide => {
                            if b == 0 {
                                Err(CodegenError::InternalError("const division by zero".into()))
                            } else {
                                checked_arith(
                                    divides_evenly(a, b, &ty, i128::checked_div),
                                    &ty,
                                    "/",
                                )
                            }
                        }
                        BinaryOp::Modulo => {
                            if b == 0 {
                                Err(CodegenError::InternalError(
                                    "const remainder by zero".into(),
                                ))
                            } else {
                                checked_arith(
                                    divides_evenly(a, b, &ty, i128::checked_rem),
                                    &ty,
                                    "%",
                                )
                            }
                        }
                        BinaryOp::Equal => Ok(FoldedConst::Bool(a == b)),
                        BinaryOp::NotEqual => Ok(FoldedConst::Bool(a != b)),
                        BinaryOp::Less => Ok(FoldedConst::Bool(a < b)),
                        BinaryOp::Greater => Ok(FoldedConst::Bool(a > b)),
                        BinaryOp::LessEqual => Ok(FoldedConst::Bool(a <= b)),
                        BinaryOp::GreaterEqual => Ok(FoldedConst::Bool(a >= b)),
                        BinaryOp::And => Ok(FoldedConst::Bool(a != 0 && b != 0)),
                        BinaryOp::Or => Ok(FoldedConst::Bool(a != 0 || b != 0)),
                        // Bitwise operators have no overflow rule at run time, and the
                        // bits an in-range `<<` shifts out are discarded. Truncating to
                        // the node's type reproduces that instead of keeping the wider
                        // `i128` result.
                        BinaryOp::BitAnd => Ok(FoldedConst::Int(truncate_int_to(a & b, &ty))),
                        BinaryOp::BitOr => Ok(FoldedConst::Int(truncate_int_to(a | b, &ty))),
                        BinaryOp::BitXor => Ok(FoldedConst::Int(truncate_int_to(a ^ b, &ty))),
                        // An amount outside the type's width is an overflow: the debug
                        // tier panics and the release tier masks, so like an overflowing
                        // `+` it has no one value to fold to and is refused.
                        BinaryOp::Shl => match int_type_bits(&ty) {
                            Some(bits) if (0..i128::from(bits)).contains(&b) => {
                                Ok(FoldedConst::Int(truncate_int_to(a << b, &ty)))
                            }
                            _ => checked_arith(None, &ty, "<<"),
                        },
                        BinaryOp::MatMul => Err(CodegenError::InternalError(
                            "operator '@' is not valid in const expressions".into(),
                        )),
                        BinaryOp::NullCoalesce => Err(CodegenError::InternalError(
                            "operator '??' is not valid in const expressions".into(),
                        )),
                    },
                    (FoldedConst::Bool(a), FoldedConst::Bool(b)) => match op {
                        BinaryOp::And => Ok(FoldedConst::Bool(a && b)),
                        BinaryOp::Or => Ok(FoldedConst::Bool(a || b)),
                        BinaryOp::Equal => Ok(FoldedConst::Bool(a == b)),
                        BinaryOp::NotEqual => Ok(FoldedConst::Bool(a != b)),
                        // Defensive: semantic analysis already rejects e.g. `bool < bool`.
                        _ => Err(CodegenError::InternalError(
                            "unsupported binary op on bool const".into(),
                        )),
                    },
                    (FoldedConst::Float(a), FoldedConst::Float(b)) => match op {
                        BinaryOp::Add => Ok(FoldedConst::Float(a + b)),
                        BinaryOp::Subtract => Ok(FoldedConst::Float(a - b)),
                        BinaryOp::Multiply => Ok(FoldedConst::Float(a * b)),
                        BinaryOp::Divide => Ok(FoldedConst::Float(a / b)),
                        BinaryOp::Modulo => Ok(FoldedConst::Float(a % b)),
                        BinaryOp::Equal => Ok(FoldedConst::Bool(a == b)),
                        BinaryOp::NotEqual => Ok(FoldedConst::Bool(a != b)),
                        BinaryOp::Less => Ok(FoldedConst::Bool(a < b)),
                        BinaryOp::Greater => Ok(FoldedConst::Bool(a > b)),
                        BinaryOp::LessEqual => Ok(FoldedConst::Bool(a <= b)),
                        BinaryOp::GreaterEqual => Ok(FoldedConst::Bool(a >= b)),
                        _ => Err(CodegenError::InternalError(
                            "unsupported binary op on float const".into(),
                        )),
                    },
                    _ => Err(CodegenError::InternalError(
                        "type mismatch in const binary expression".into(),
                    )),
                }
            }
            HirExprKind::Cast { value } => {
                let v = Self::fold_const(value, consts)?;
                // The cast's target type is this expression's resolved type.
                let target = crate::types::Type::from_hir(&expr.ty);
                Ok(v.cast_to(&target))
            }
            HirExprKind::Variable(name) => {
                // Reconstruct FoldedConst from an already-emitted LLVM const value.
                let bv = consts
                    .get(name)
                    .copied()
                    .ok_or_else(|| CodegenError::UndefinedVariable(name.clone()))?;
                FoldedConst::from_llvm(bv)
            }
            _ => Err(CodegenError::InternalError(
                "non-constant expression in const context".into(),
            )),
        }
    }

    fn const_folded_to_llvm_typed(
        &self,
        v: &FoldedConst,
        ty: &crate::types::Type,
    ) -> BasicValueEnum<'ctx> {
        if let (FoldedConst::Float(f), Some(format)) = (v, Fp8Format::of(ty)) {
            return self.fp8_constant(*f, format);
        }
        match v {
            FoldedConst::Int(i) => {
                let llvm_int = self.type_mapper.map_int_type(ty);
                llvm_int.const_int(*i as u64, !ty.is_unsigned_int()).into()
            }
            FoldedConst::Float(f) => match ty {
                crate::types::Type::F16 => self.context.f16_type().const_float(*f).into(),
                crate::types::Type::BF16 => self.context.bf16_type().const_float(*f).into(),
                crate::types::Type::F32 => self.context.f32_type().const_float(*f).into(),
                _ => self.context.f64_type().const_float(*f).into(),
            },
            _ => self.const_folded_to_llvm(v),
        }
    }

    fn const_folded_to_llvm(&self, v: &FoldedConst) -> BasicValueEnum<'ctx> {
        match v {
            FoldedConst::Int(i) => self.context.i32_type().const_int(*i as u64, true).into(),
            FoldedConst::Float(f) => self.context.f64_type().const_float(*f).into(),
            FoldedConst::Bool(b) => self.context.bool_type().const_int(*b as u64, false).into(),
            FoldedConst::Str(s) => {
                let bytes: Vec<_> = s
                    .bytes()
                    .chain(std::iter::once(STRING_NULL_TERMINATOR))
                    .map(|b| self.context.i8_type().const_int(b as u64, false))
                    .collect();
                let arr = self.context.i8_type().const_array(&bytes);
                let global = self.module.add_global(arr.get_type(), None, "str.data");
                global.set_initializer(&arr);
                global.set_constant(true);
                global.set_linkage(inkwell::module::Linkage::Private);
                let ptr_type = self.context.ptr_type(inkwell::AddressSpace::default());
                // Length excludes the appended terminator, an identical contract to the
                // runtime-literal path above.
                let len = self.context.i64_type().const_int(s.len() as u64, false);
                let fat_type = self
                    .context
                    .struct_type(&[ptr_type.into(), self.context.i64_type().into()], false);
                fat_type
                    .const_named_struct(&[global.as_pointer_value().into(), len.into()])
                    .into()
            }
        }
    }

    /// Convert `value` to `int_type` through `llvm.fpto{s,u}i.sat`: truncation toward zero,
    /// clamped to the type's bounds, with NaN mapped to zero. The one float-to-integer
    /// conversion the backend emits, shared by `as` and `.to_checked`.
    pub(crate) fn saturating_float_to_int(
        &self,
        value: FloatValue<'ctx>,
        int_type: inkwell::types::IntType<'ctx>,
        unsigned: bool,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let name = if unsigned {
            "llvm.fptoui.sat"
        } else {
            "llvm.fptosi.sat"
        };
        let intrinsic = Intrinsic::find(name).ok_or_else(|| {
            CodegenError::LlvmError(format!("intrinsic `{}` is unavailable", name))
        })?;
        // Both the result and the argument type are overloaded, in that order,
        // giving e.g. `llvm.fptosi.sat.i32.f64`.
        let declaration = intrinsic
            .get_declaration(&self.module, &[int_type.into(), value.get_type().into()])
            .ok_or_else(|| {
                CodegenError::LlvmError(format!(
                    "could not declare `{}` for this operand type",
                    name
                ))
            })?;
        self.builder
            .build_call(declaration, &[value.into()], "cast_f2i")?
            .try_as_basic_value()
            .basic()
            .ok_or_else(|| {
                CodegenError::InternalError(
                    "saturating float-to-int cast returned void".to_string(),
                )
            })
    }

    /// Generate an `as` type cast from inner to target
    pub(crate) fn codegen_cast(
        &mut self,
        inner: &HirExpr,
        target_type: &crate::types::Type,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let value = self.codegen_expr(inner)?;
        let inner_ty = Type::from_hir(&inner.ty);

        if &inner_ty == target_type {
            return Ok(value);
        }

        let target_llvm = self.type_mapper.map_type(target_type)?;
        if inner_ty.is_fp8() || target_type.is_fp8() {
            return self.convert_fp8(value, (&inner_ty, target_type), target_llvm);
        }

        match (&inner_ty, target_type) {
            // Bool to int
            (crate::types::Type::Bool, t2) if t2.is_integer() => {
                let int_value = value.into_int_value();
                Ok(self
                    .builder
                    .build_int_z_extend(int_value, target_llvm.into_int_type(), "cast_bool")?
                    .into())
            }
            // Float to Int.
            //
            // Lowered through `llvm.fptosi.sat` / `llvm.fptoui.sat` rather than the
            // plain `fptosi` / `fptoui`. The plain instructions are defined *only* when
            // the truncated value fits the target and yield `poison` otherwise, so an
            // out-of-range cast made the program's output a function of the optimizer
            // rather than of its source: `1e300 as i32` printed one value at `-O 0`,
            // another at `-O 3`, and a NaN cast printed stack garbage. The saturating
            // intrinsics are total: every in-range value still truncates toward zero,
            // an out-of-range one clamps to the target's bound, and NaN maps to zero,
            // which is also what the constant folder computes, so a folded cast and a
            // run-time one now agree.
            (t1, t2) if t1.is_float() && t2.is_integer() => self.saturating_float_to_int(
                value.into_float_value(),
                target_llvm.into_int_type(),
                t2.is_unsigned_int(),
            ),
            // Int to Float
            (t1, t2) if t1.is_integer() && t2.is_float() => {
                let int_value = value.into_int_value();
                if t1.is_unsigned_int() {
                    Ok(self
                        .builder
                        .build_unsigned_int_to_float(
                            int_value,
                            target_llvm.into_float_type(),
                            "cast_u2f",
                        )?
                        .into())
                } else {
                    Ok(self
                        .builder
                        .build_signed_int_to_float(
                            int_value,
                            target_llvm.into_float_type(),
                            "cast_s2f",
                        )?
                        .into())
                }
            }
            // Float to Float. Direction is chosen by bit width, not a fixed
            // F32/F64 pair, so f16/bf16 widen and narrow correctly:
            // widening uses `fpext`, narrowing `fptrunc`. f16<->bf16 share a width
            // but differ in format, and LLVM has no direct conversion, so route
            // through f32 (widen then narrow).
            (t1, t2) if t1.is_float() && t2.is_float() => {
                let float_value = value.into_float_value();
                let target_ft = target_llvm.into_float_type();
                let from_w = float_value.get_type().get_bit_width();
                let to_w = target_ft.get_bit_width();

                if from_w == to_w {
                    let f32t = self.context.f32_type();
                    let widened = self
                        .builder
                        .build_float_ext(float_value, f32t, "cast_f2f_w")?;
                    Ok(self
                        .builder
                        .build_float_trunc(widened, target_ft, "cast_f2f_n")?
                        .into())
                } else if to_w > from_w {
                    Ok(self
                        .builder
                        .build_float_ext(float_value, target_ft, "cast_f2f")?
                        .into())
                } else {
                    Ok(self
                        .builder
                        .build_float_trunc(float_value, target_ft, "cast_f2f")?
                        .into())
                }
            }
            // Int to Int, including casts to/from `char` (a 32-bit code point).
            // `is_int_like` covers integers plus `char`; widening uses zero-extension
            // for unsigned and `char`, sign-extension otherwise.
            (t1, t2) if t1.is_int_like() && t2.is_int_like() => {
                let int_value = value.into_int_value();
                let from_width = int_value.get_type().get_bit_width();
                let to_width = target_llvm.into_int_type().get_bit_width();

                if to_width > from_width {
                    if t1.is_unsigned_like() {
                        Ok(self
                            .builder
                            .build_int_z_extend(int_value, target_llvm.into_int_type(), "cast_ext")?
                            .into())
                    } else {
                        Ok(self
                            .builder
                            .build_int_s_extend(int_value, target_llvm.into_int_type(), "cast_ext")?
                            .into())
                    }
                } else if to_width < from_width {
                    Ok(self
                        .builder
                        .build_int_truncate(int_value, target_llvm.into_int_type(), "cast_trunc")?
                        .into())
                } else {
                    Ok(value)
                }
            }
            _ => Err(CodegenError::InternalError(
                "Invalid cast reached backend".to_string(),
            )),
        }
    }
}
