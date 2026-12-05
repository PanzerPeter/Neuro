// Codegen for expressions: Binary operators: arithmetic, comparison, logical, string equality.

use ast_types::BinaryOp;
use inkwell::intrinsics::Intrinsic;
use inkwell::values::*;
use inkwell::{FloatPredicate, IntPredicate};
use neuro_hir::HirExpr;

use super::fp8::Fp8Format;
use crate::codegen::context::CodegenContext;
use crate::errors::{CodegenError, CodegenResult};
use crate::types::Type;

/// The diagnostic a debug-build arithmetic overflow panics with.
const OVERFLOW_PANIC: &str = "integer overflow";
/// The diagnostic a debug-build shift by at least its operand's width (or by a negative
/// amount) panics with.
const SHIFT_OVERFLOW_PANIC: &str = "shift overflow";
/// The diagnostic a zero divisor panics with, for `/` and for `%`.
const DIVIDE_BY_ZERO_PANIC: &str = "division by zero";
const REMAINDER_BY_ZERO_PANIC: &str = "remainder by zero";

impl<'ctx> CodegenContext<'ctx> {
    /// Compare two string fat-pointers for byte-level equality.
    ///
    /// Uses the length field for an O(1) short-circuit before falling back to
    /// `memcmp`. When lengths differ the length passed to `memcmp` is set to 0
    /// (memcmp with n=0 returns 0), so `len_eq` being false drives the final AND
    /// to false without reading out-of-bounds memory.
    pub(crate) fn codegen_string_eq(
        &self,
        lhs: BasicValueEnum<'ctx>,
        rhs: BasicValueEnum<'ctx>,
    ) -> CodegenResult<IntValue<'ctx>> {
        let lhs_struct = lhs.into_struct_value();
        let rhs_struct = rhs.into_struct_value();

        let ptr1 = self
            .builder
            .build_extract_value(lhs_struct, 0, "s1.ptr")?
            .into_pointer_value();
        let len1 = self.string_len(lhs_struct)?;

        let ptr2 = self
            .builder
            .build_extract_value(rhs_struct, 0, "s2.ptr")?
            .into_pointer_value();
        let len2 = self.string_len(rhs_struct)?;

        let len_eq = self
            .builder
            .build_int_compare(IntPredicate::EQ, len1, len2, "len_eq")?;

        let zero_len = self.context.i64_type().const_int(0, false);
        let cmp_len = self
            .builder
            .build_select(len_eq, len1, zero_len, "cmp_len")?;

        let memcmp_fn = self.get_or_declare_memcmp();
        let call = self
            .builder
            .build_call(
                memcmp_fn,
                &[ptr1.into(), ptr2.into(), cmp_len.into()],
                "memcmp_res",
            )
            .map_err(|e| CodegenError::LlvmError(format!("failed to call memcmp: {}", e)))?;

        let memcmp_val = call
            .try_as_basic_value()
            .basic()
            .ok_or_else(|| CodegenError::InternalError("memcmp returned void".to_string()))?
            .into_int_value();

        let content_eq = self.builder.build_int_compare(
            IntPredicate::EQ,
            memcmp_val,
            self.context.i32_type().const_int(0, false),
            "content_eq",
        )?;

        self.builder
            .build_and(len_eq, content_eq, "str_eq")
            .map_err(CodegenError::from)
    }

    /// Concatenate two string fat-pointers into a new owned `string`.
    ///
    /// Allocates `len1 + len2` bytes via `malloc` and copies both operands' bytes
    /// in with `memcpy`, returning a fresh `{ ptr, len }` with its owner bit set. The
    /// operands are read, not consumed. The buffer has no null terminator (consistent
    /// with the fat-pointer `len` contract).
    pub(crate) fn codegen_string_concat(
        &self,
        lhs: BasicValueEnum<'ctx>,
        rhs: BasicValueEnum<'ctx>,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let lhs_struct = lhs.into_struct_value();
        let rhs_struct = rhs.into_struct_value();

        let ptr1 = self
            .builder
            .build_extract_value(lhs_struct, 0, "cat.s1.ptr")?
            .into_pointer_value();
        let len1 = self.string_len(lhs_struct)?;
        let ptr2 = self
            .builder
            .build_extract_value(rhs_struct, 0, "cat.s2.ptr")?
            .into_pointer_value();
        let len2 = self.string_len(rhs_struct)?;

        let total_len = self.builder.build_int_add(len1, len2, "cat.len")?;

        let malloc_fn = self.alloc_fn()?;
        let buf = self
            .builder
            .build_call(malloc_fn, &[total_len.into()], "cat.buf")
            .map_err(|e| CodegenError::LlvmError(format!("failed to call malloc: {}", e)))?
            .try_as_basic_value()
            .basic()
            .ok_or_else(|| CodegenError::InternalError("malloc returned void".to_string()))?
            .into_pointer_value();

        let memcpy_fn = self.get_or_declare_memcpy();
        self.builder
            .build_call(memcpy_fn, &[buf.into(), ptr1.into(), len1.into()], "")
            .map_err(|e| CodegenError::LlvmError(format!("failed to call memcpy: {}", e)))?;

        // SAFETY: `buf` was just allocated with `len1 + len2` bytes, so offsetting
        // by `len1` stays within the allocation; the second copy writes the
        // remaining `len2` bytes starting at that offset.
        let dst2 = unsafe {
            self.builder
                .build_in_bounds_gep(self.context.i8_type(), buf, &[len1], "cat.dst2")?
        };
        self.builder
            .build_call(memcpy_fn, &[dst2.into(), ptr2.into(), len2.into()], "")
            .map_err(|e| CodegenError::LlvmError(format!("failed to call memcpy: {}", e)))?;

        self.build_owned_string_value(buf, total_len)
    }

    /// Normalize a string operand to its `{ ptr, len }` fat-pointer struct value.
    ///
    /// An owned `string` and an immutable `&string` are both already the struct; only a
    /// `&mut string`, which is the referent's address, has to be loaded through.
    fn load_string_fatptr(
        &self,
        value: BasicValueEnum<'ctx>,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        match value {
            BasicValueEnum::PointerValue(ptr) => {
                let string_ty = self.type_mapper.map_type(&Type::String)?;
                self.builder
                    .build_load(string_ty, ptr, "deref.str")
                    .map_err(CodegenError::from)
            }
            other => Ok(other),
        }
    }

    /// Emit a short-circuiting logical `&&` or `||`.
    ///
    /// Operands are guaranteed `bool` (i1) by semantic analysis. The LHS is
    /// evaluated first; the RHS is only evaluated on the branch where the result
    /// is not yet decided:
    ///   - `&&`: `if lhs { rhs } else { false }`
    ///   - `||`: `if lhs { true } else { rhs }`
    ///
    /// The two incoming values are merged with a phi node in the merge block.
    fn codegen_short_circuit(
        &mut self,
        left: &HirExpr,
        op: BinaryOp,
        right: &HirExpr,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let parent_fn = self.current_function.ok_or_else(|| {
            CodegenError::InternalError("logical operator outside a function".into())
        })?;

        let bool_ty = self.context.bool_type();

        // Evaluate the LHS in the current block.
        let lhs = self.codegen_expr(left)?.into_int_value();
        // The phi's predecessor for the short-circuit edge is the block we end up
        // in after evaluating the LHS (it may itself have appended blocks).
        let entry_bb = self.builder.get_insert_block().ok_or_else(|| {
            CodegenError::InternalError("no insertion block for logical operator".into())
        })?;

        let rhs_bb = self.context.append_basic_block(parent_fn, "logic.rhs");
        let merge_bb = self.context.append_basic_block(parent_fn, "logic.merge");

        // `&&` evaluates the RHS when the LHS is true; `||` when it is false.
        match op {
            BinaryOp::And => self
                .builder
                .build_conditional_branch(lhs, rhs_bb, merge_bb)?,
            _ => self
                .builder
                .build_conditional_branch(lhs, merge_bb, rhs_bb)?,
        };

        // RHS block: evaluate the RHS, then branch to merge. Capture the block we
        // actually end up in, because RHS codegen may append further blocks (a nested
        // if-expression, say), so the phi uses the current block, not `rhs_bb`.
        self.builder.position_at_end(rhs_bb);
        let rhs = self.codegen_expr(right)?.into_int_value();
        let rhs_end_bb = self.builder.get_insert_block().ok_or_else(|| {
            CodegenError::InternalError("no insertion block after logical RHS".into())
        })?;
        let rhs_terminated = self.current_block_terminated();
        if !rhs_terminated {
            self.builder.build_unconditional_branch(merge_bb)?;
        }

        // The short-circuit constant: `&&` yields false, `||` yields true.
        let short_circuit_val = match op {
            BinaryOp::And => bool_ty.const_int(0, false),
            _ => bool_ty.const_int(1, false),
        };

        self.builder.position_at_end(merge_bb);
        let phi = self.builder.build_phi(bool_ty, "logic.result")?;
        // Skip the RHS incoming edge if that block terminated (e.g. RHS diverged).
        if rhs_terminated {
            phi.add_incoming(&[(&short_circuit_val, entry_bb)]);
        } else {
            phi.add_incoming(&[(&short_circuit_val, entry_bb), (&rhs, rhs_end_bb)]);
        }

        Ok(phi.as_basic_value())
    }

    /// Panic unless `ok`, with the diagnostic this backend's own integer arithmetic gives a
    /// failure of `kind` at `offset`. Raised for a check an external body reported, so a
    /// body computed elsewhere fails exactly as one computed here would.
    pub(crate) fn codegen_body_guard(
        &mut self,
        ok: IntValue<'ctx>,
        kind: crate::BodyGuardKind,
        offset: usize,
    ) -> CodegenResult<()> {
        let message = match kind {
            crate::BodyGuardKind::Overflow => OVERFLOW_PANIC,
            crate::BodyGuardKind::DivisionByZero => DIVIDE_BY_ZERO_PANIC,
            crate::BodyGuardKind::RemainderByZero => REMAINDER_BY_ZERO_PANIC,
            crate::BodyGuardKind::ShiftOverflow => SHIFT_OVERFLOW_PANIC,
            crate::BodyGuardKind::RangeStep => crate::codegen::statements::RANGE_STEP_NOT_POSITIVE,
            crate::BodyGuardKind::IndexOutOfBounds => super::tensor_index::INDEX_OUT_OF_BOUNDS,
        };
        self.codegen_guard_or_panic(ok, message, offset)
    }

    /// The amount a shift by `amount` applies, which the overflow rule decides.
    ///
    /// LLVM's `shl` / `lshr` / `ashr` by at least the operand's width is poison, so the
    /// amount never reaches one unchecked. An amount outside `0..width` is an overflow:
    /// the debug tier panics, exactly as for `+`, and the release tier wraps it to
    /// `amount & (width - 1)`. A signed negative amount reads as a huge unsigned one, so
    /// one compare covers both. The mask is a single `and`, which folds away wherever the
    /// amount is provably in range.
    pub(crate) fn shift_amount(
        &mut self,
        amount: IntValue<'ctx>,
        offset: usize,
    ) -> CodegenResult<IntValue<'ctx>> {
        let int_ty = amount.get_type();
        let width = u64::from(int_ty.get_bit_width());
        if self.overflow_checks {
            let in_range = self.builder.build_int_compare(
                IntPredicate::ULT,
                amount,
                int_ty.const_int(width, false),
                "shift.ok",
            )?;
            self.codegen_guard_or_panic(in_range, SHIFT_OVERFLOW_PANIC, offset)?;
            return Ok(amount);
        }
        Ok(self
            .builder
            .build_and(amount, int_ty.const_int(width - 1, false), "shift.amt")?)
    }

    /// Emit integer `+`, `-`, or `*`.
    ///
    /// In debug builds (`-O0`, `overflow_checks` enabled) the operation uses the
    /// LLVM `{s,u}{add,sub,mul}.with.overflow` intrinsic and panics when the result
    /// overflows, matching the overflow rule that debug arithmetic panics on
    /// overflow. In release builds the plain wrapping instruction is emitted, giving
    /// two's-complement wraparound.
    ///
    /// `offset` keys the panic diagnostic's source location. Overflow is a panic like
    /// any other, so it prints a message and aborts rather than executing a bare
    /// `llvm.trap`: a trap surfaces only as `SIGILL`, which tells the programmer
    /// neither what failed nor where.
    pub(super) fn codegen_int_arith(
        &mut self,
        op: BinaryOp,
        lhs: IntValue<'ctx>,
        rhs: IntValue<'ctx>,
        unsigned: bool,
        offset: usize,
        name: &str,
    ) -> CodegenResult<IntValue<'ctx>> {
        if !self.overflow_checks {
            return self.emit_wrapping_int_arith(op, lhs, rhs, name);
        }

        let intrinsic_name = match (op, unsigned) {
            (BinaryOp::Add, false) => "llvm.sadd.with.overflow",
            (BinaryOp::Add, true) => "llvm.uadd.with.overflow",
            (BinaryOp::Subtract, false) => "llvm.ssub.with.overflow",
            (BinaryOp::Subtract, true) => "llvm.usub.with.overflow",
            (BinaryOp::Multiply, false) => "llvm.smul.with.overflow",
            (BinaryOp::Multiply, true) => "llvm.umul.with.overflow",
            _ => return self.emit_wrapping_int_arith(op, lhs, rhs, name),
        };

        let int_ty = lhs.get_type();
        let intrinsic = Intrinsic::find(intrinsic_name).ok_or_else(|| {
            CodegenError::InternalError(format!("missing LLVM intrinsic {intrinsic_name}"))
        })?;
        let decl = intrinsic
            .get_declaration(&self.module, &[int_ty.into()])
            .ok_or_else(|| {
                CodegenError::InternalError(format!(
                    "could not declare LLVM intrinsic {intrinsic_name}"
                ))
            })?;

        let agg = self
            .builder
            .build_call(decl, &[lhs.into(), rhs.into()], name)?
            .try_as_basic_value()
            .basic()
            .ok_or_else(|| {
                CodegenError::InternalError("overflow intrinsic returned void".to_string())
            })?
            .into_struct_value();

        let result = self
            .builder
            .build_extract_value(agg, 0, "arith.res")?
            .into_int_value();
        let overflowed = self
            .builder
            .build_extract_value(agg, 1, "arith.ovf")?
            .into_int_value();

        let ok = self.builder.build_not(overflowed, "arith.ok")?;
        self.codegen_guard_or_panic(ok, OVERFLOW_PANIC, offset)?;
        Ok(result)
    }

    /// Emit the plain wrapping integer instruction (release-build path).
    fn emit_wrapping_int_arith(
        &self,
        op: BinaryOp,
        lhs: IntValue<'ctx>,
        rhs: IntValue<'ctx>,
        name: &str,
    ) -> CodegenResult<IntValue<'ctx>> {
        let value = match op {
            BinaryOp::Add => self.builder.build_int_add(lhs, rhs, name),
            BinaryOp::Subtract => self.builder.build_int_sub(lhs, rhs, name),
            BinaryOp::Multiply => self.builder.build_int_mul(lhs, rhs, name),
            _ => {
                return Err(CodegenError::InternalError(
                    "emit_wrapping_int_arith called with a non-arithmetic operator".to_string(),
                ));
            }
        };
        value.map_err(CodegenError::from)
    }

    /// Emit integer `/` or `%`, with the guards LLVM's `sdiv` / `udiv` / `srem` /
    /// `urem` need in order to stay defined.
    ///
    /// Two operand pairs are undefined behaviour for those instructions rather than
    /// merely surprising: a zero divisor, and `MIN / -1`, whose quotient is not
    /// representable. Unguarded they do not misbehave quietly: at `-O0` the hardware
    /// raises `SIGFPE` and the process dies with no diagnostic, and at `-O1` and above
    /// the optimizer takes the operation for unreachable, folds the surrounding code
    /// around a poison value, and the program prints a garbage answer and carries on.
    ///
    /// A zero divisor panics in **every** build. It is not an overflow and has no
    /// two's-complement answer to wrap to, so there is no defined release behaviour the
    /// check could be omitted in favour of. The only alternative to the guard is the
    /// undefined behaviour above. The cost is one never-taken branch in front of an
    /// instruction that already costs tens of cycles, and it folds away entirely
    /// whenever the divisor is a constant or its range is known.
    ///
    /// `MIN / -1` *is* an integer overflow and so follows the same rule the other
    /// arithmetic operators do: a panic in debug builds, the two's-complement wrap in
    /// release. The release path produces that wrap by dividing by `1` instead, since
    /// `MIN / 1` is `MIN` and `MIN % 1` is `0`, exactly the wrapped results, without
    /// ever handing `-1` to the instruction.
    pub(super) fn codegen_int_div_rem(
        &mut self,
        op: BinaryOp,
        lhs: IntValue<'ctx>,
        rhs: IntValue<'ctx>,
        unsigned: bool,
        offset: usize,
        name: &str,
    ) -> CodegenResult<IntValue<'ctx>> {
        let int_ty = lhs.get_type();
        let is_remainder = matches!(op, BinaryOp::Modulo);

        let nonzero = self.builder.build_int_compare(
            IntPredicate::NE,
            rhs,
            int_ty.const_zero(),
            "div.nonzero",
        )?;
        let message = if is_remainder {
            REMAINDER_BY_ZERO_PANIC
        } else {
            DIVIDE_BY_ZERO_PANIC
        };
        self.codegen_guard_or_panic(nonzero, message, offset)?;

        if unsigned {
            // No unsigned pair overflows: the divisor is now known non-zero and every
            // quotient of two unsigned values is representable.
            return if is_remainder {
                self.builder
                    .build_int_unsigned_rem(lhs, rhs, name)
                    .map_err(CodegenError::from)
            } else {
                self.builder
                    .build_int_unsigned_div(lhs, rhs, name)
                    .map_err(CodegenError::from)
            };
        }

        // `MIN` is the bit pattern with only the sign bit set, which sits at a different
        // place in each width, and `const_int` truncates rather than sign-extends, so the
        // shift has to be by this operand's own width less one.
        let min = int_ty.const_int(1u64 << (int_ty.get_bit_width() - 1), false);
        let lhs_is_min =
            self.builder
                .build_int_compare(IntPredicate::EQ, lhs, min, "div.lhs.min")?;
        let rhs_is_minus_one = self.builder.build_int_compare(
            IntPredicate::EQ,
            rhs,
            int_ty.const_all_ones(),
            "div.rhs.neg1",
        )?;
        let overflows = self
            .builder
            .build_and(lhs_is_min, rhs_is_minus_one, "div.overflow")?;

        let divisor = if self.overflow_checks {
            let ok = self.builder.build_not(overflows, "div.ok")?;
            self.codegen_guard_or_panic(ok, OVERFLOW_PANIC, offset)?;
            rhs
        } else {
            self.builder
                .build_select(overflows, int_ty.const_int(1, false), rhs, "div.rhs.safe")?
                .into_int_value()
        };

        if is_remainder {
            self.builder
                .build_int_signed_rem(lhs, divisor, name)
                .map_err(CodegenError::from)
        } else {
            self.builder
                .build_int_signed_div(lhs, divisor, name)
                .map_err(CodegenError::from)
        }
    }

    /// Generate code for a binary expression. `offset` is the expression's source
    /// position, keying the diagnostic of any runtime guard the operator needs.
    pub(crate) fn codegen_binary(
        &mut self,
        left: &HirExpr,
        op: BinaryOp,
        right: &HirExpr,
        left_ty: &Type,
        offset: usize,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        // `&&` and `||` short-circuit: the RHS must only be evaluated when
        // the LHS does not already decide the result. This requires branching, so
        // it is handled before the eager operand evaluation below.
        if matches!(op, BinaryOp::And | BinaryOp::Or) {
            return self.codegen_short_circuit(left, op, right);
        }

        let lhs = self.codegen_expr(left)?;
        let rhs = self.codegen_expr(right)?;

        // String equality compares UTF-8 bytes. Either operand may be an
        // owned `string` (a `{ ptr, len }` struct value) or a `&string` slice (a
        // pointer to one); each is normalized to the fat-pointer struct before the
        // byte compare. Handled before the numeric coercion below, which assumes a
        // scalar left type and would mis-coerce a borrowed (pointer) operand.
        if matches!(op, BinaryOp::Equal | BinaryOp::NotEqual)
            && matches!(left_ty.referent(), Type::String)
        {
            let lhs_str = self.load_string_fatptr(lhs)?;
            let rhs_str = self.load_string_fatptr(rhs)?;
            let eq = self.codegen_string_eq(lhs_str, rhs_str)?;
            // The compare reads both byte runs and keeps neither, so an operand built
            // for this comparison alone is dead the moment it answers.
            self.release_string_temporary(left, lhs_str)?;
            self.release_string_temporary(right, rhs_str)?;
            return match op {
                BinaryOp::Equal => Ok(eq.into()),
                _ => Ok(self.builder.build_not(eq, "str_ne")?.into()),
            };
        }

        // A string orders by its bytes, as an ordered map's key does: `a > b` is `b < a`, and
        // `a <= b` is `!(b < a)`. Normalized and released as equality's operands are.
        if matches!(
            op,
            BinaryOp::Less | BinaryOp::Greater | BinaryOp::LessEqual | BinaryOp::GreaterEqual
        ) && matches!(left_ty.referent(), Type::String)
        {
            let lhs_str = self.load_string_fatptr(lhs)?;
            let rhs_str = self.load_string_fatptr(rhs)?;
            let (first, second) = match op {
                BinaryOp::Less | BinaryOp::GreaterEqual => (lhs_str, rhs_str),
                _ => (rhs_str, lhs_str),
            };
            let less = self.emit_string_lt(first, second)?;
            self.release_string_temporary(left, lhs_str)?;
            self.release_string_temporary(right, rhs_str)?;
            return match op {
                BinaryOp::Less | BinaryOp::Greater => Ok(less.into()),
                _ => Ok(self.builder.build_not(less, "str_ge")?.into()),
            };
        }

        // `@derive(PartialEq)` equality expands over the struct's fields. Handled
        // before the numeric coercion below, which assumes a scalar left type and would
        // ask an aggregate value for its integer variant.
        if matches!(op, BinaryOp::Equal | BinaryOp::NotEqual)
            && let Type::Struct(name) = left_ty.referent()
        {
            let name = name.clone();
            let eq = self.codegen_derived_struct_eq(&name, lhs, rhs)?;
            // The comparison reads both operands and keeps neither, so one built for it
            // (`k == make()`) has no owner left once it answers.
            self.drop_unbound_temporary(left, lhs)?;
            self.drop_unbound_temporary(right, rhs)?;
            return match op {
                BinaryOp::Equal => Ok(eq.into()),
                _ => Ok(self.builder.build_not(eq, "struct_ne")?.into()),
            };
        }

        // String concatenation: `string + string` allocates a fresh heap
        // buffer and copies both operands' bytes in. Either operand may be owned or
        // a `&string` slice, so each is normalized to its fat pointer first. Handled
        // before the numeric coercion below, which assumes scalar operands.
        if matches!(op, BinaryOp::Add) && matches!(left_ty.referent(), Type::String) {
            let lhs_str = self.load_string_fatptr(lhs)?;
            let rhs_str = self.load_string_fatptr(rhs)?;
            let joined = self.codegen_string_concat(lhs_str, rhs_str)?;
            // Both operands' bytes are already copied into the fresh buffer, so an
            // operand that allocated one of its own (the left of `a + b + c`) has no
            // reader left. Releasing it here is what keeps a chain of concatenations
            // from leaking every intermediate result.
            self.release_string_temporary(left, lhs_str)?;
            self.release_string_temporary(right, rhs_str)?;
            return Ok(joined);
        }

        // Coerce both operands to the left-operand semantic type.  Literals always
        // emit at their default width (i32 / f64); when the expression context is
        // wider (e.g. `i64_var - 3000000000`) both sides must match before any
        // arithmetic or comparison instruction is emitted.  The coercion is a no-op
        // when the LLVM types already agree.
        let target_llvm = self.type_mapper.map_type(left_ty)?;
        let lhs = self.coerce_if_needed(lhs, target_llvm, left_ty)?;
        let rhs = self.coerce_if_needed(rhs, target_llvm, left_ty)?;

        // Every arm below asks its operands for an integer or float value, and asking a
        // struct, array or pointer value for one panics rather than returning an error.
        // Semantic analysis and lowering both reject an aggregate operand, so reaching
        // here means one slipped through: report it instead of aborting the compiler.
        if !is_scalar_operand(lhs) || !is_scalar_operand(rhs) {
            return Err(CodegenError::InvalidOperandType {
                op: op.to_string(),
                ty: format!("{:?}", left_ty),
            });
        }

        // FP8 has `==` and `!=` and nothing else. Both operands decode exactly to `f32`,
        // which compares them as IEEE values: NaN unequal to itself, `-0` equal to `0`.
        if let Some(format) = Fp8Format::of(left_ty) {
            let lhs = self.fp8_to_f32(lhs.into_int_value(), format)?;
            let rhs = self.fp8_to_f32(rhs.into_int_value(), format)?;
            return self.codegen_scalar_binary(op, lhs.into(), rhs.into(), &Type::F32, offset);
        }

        // A half-precision operator computes in `f32`, and arithmetic rounds its answer back
        // once. `f32` has more than twice either half format's significand bits plus two, so
        // that single rounding is the correctly rounded half result, on every target and
        // with no excess precision carried into the next operation. Widening is exact, so
        // a comparison of the widened pair is the comparison of the halves.
        if matches!(left_ty, Type::F16 | Type::BF16) {
            let f32_type = self.context.f32_type();
            let (lhs, rhs) = (lhs.into_float_value(), rhs.into_float_value());
            let narrow = lhs.get_type();
            let lhs = self.builder.build_float_ext(lhs, f32_type, "half.lhs")?;
            let rhs = self.builder.build_float_ext(rhs, f32_type, "half.rhs")?;
            let result =
                self.codegen_scalar_binary(op, lhs.into(), rhs.into(), &Type::F32, offset)?;
            if op.is_comparison() {
                return Ok(result);
            }
            return Ok(self
                .builder
                .build_float_trunc(result.into_float_value(), narrow, "half.round")?
                .into());
        }
        self.codegen_scalar_binary(op, lhs, rhs, left_ty, offset)
    }

    /// One scalar operator on two operands already coerced to `left_ty`.
    fn codegen_scalar_binary(
        &mut self,
        op: BinaryOp,
        lhs: BasicValueEnum<'ctx>,
        rhs: BasicValueEnum<'ctx>,
        left_ty: &Type,
        offset: usize,
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        match op {
            // Arithmetic operators
            BinaryOp::Add => {
                if left_ty.is_float() {
                    Ok(self
                        .builder
                        .build_float_add(lhs.into_float_value(), rhs.into_float_value(), "addtmp")?
                        .into())
                } else {
                    let unsigned = left_ty.is_unsigned_int();
                    Ok(self
                        .codegen_int_arith(
                            BinaryOp::Add,
                            lhs.into_int_value(),
                            rhs.into_int_value(),
                            unsigned,
                            offset,
                            "addtmp",
                        )?
                        .into())
                }
            }
            BinaryOp::Subtract => {
                if left_ty.is_float() {
                    Ok(self
                        .builder
                        .build_float_sub(lhs.into_float_value(), rhs.into_float_value(), "subtmp")?
                        .into())
                } else {
                    let unsigned = left_ty.is_unsigned_int();
                    Ok(self
                        .codegen_int_arith(
                            BinaryOp::Subtract,
                            lhs.into_int_value(),
                            rhs.into_int_value(),
                            unsigned,
                            offset,
                            "subtmp",
                        )?
                        .into())
                }
            }
            BinaryOp::Multiply => {
                if left_ty.is_float() {
                    Ok(self
                        .builder
                        .build_float_mul(lhs.into_float_value(), rhs.into_float_value(), "multmp")?
                        .into())
                } else {
                    let unsigned = left_ty.is_unsigned_int();
                    Ok(self
                        .codegen_int_arith(
                            BinaryOp::Multiply,
                            lhs.into_int_value(),
                            rhs.into_int_value(),
                            unsigned,
                            offset,
                            "multmp",
                        )?
                        .into())
                }
            }
            BinaryOp::Divide => {
                if left_ty.is_float() {
                    Ok(self
                        .builder
                        .build_float_div(lhs.into_float_value(), rhs.into_float_value(), "divtmp")?
                        .into())
                } else {
                    let unsigned = left_ty.is_unsigned_int();
                    Ok(self
                        .codegen_int_div_rem(
                            BinaryOp::Divide,
                            lhs.into_int_value(),
                            rhs.into_int_value(),
                            unsigned,
                            offset,
                            "divtmp",
                        )?
                        .into())
                }
            }
            BinaryOp::Modulo => {
                if left_ty.is_float() {
                    Ok(self
                        .builder
                        .build_float_rem(lhs.into_float_value(), rhs.into_float_value(), "modtmp")?
                        .into())
                } else {
                    let unsigned = left_ty.is_unsigned_int();
                    Ok(self
                        .codegen_int_div_rem(
                            BinaryOp::Modulo,
                            lhs.into_int_value(),
                            rhs.into_int_value(),
                            unsigned,
                            offset,
                            "modtmp",
                        )?
                        .into())
                }
            }

            // Comparison operators (string equality handled above the coercion)
            BinaryOp::Equal => {
                if left_ty.is_float() {
                    Ok(self
                        .builder
                        .build_float_compare(
                            FloatPredicate::OEQ,
                            lhs.into_float_value(),
                            rhs.into_float_value(),
                            "eqtmp",
                        )?
                        .into())
                } else {
                    Ok(self
                        .builder
                        .build_int_compare(
                            IntPredicate::EQ,
                            lhs.into_int_value(),
                            rhs.into_int_value(),
                            "eqtmp",
                        )?
                        .into())
                }
            }
            BinaryOp::NotEqual => {
                if left_ty.is_float() {
                    Ok(self
                        .builder
                        .build_float_compare(
                            FloatPredicate::ONE,
                            lhs.into_float_value(),
                            rhs.into_float_value(),
                            "netmp",
                        )?
                        .into())
                } else {
                    Ok(self
                        .builder
                        .build_int_compare(
                            IntPredicate::NE,
                            lhs.into_int_value(),
                            rhs.into_int_value(),
                            "netmp",
                        )?
                        .into())
                }
            }
            BinaryOp::Less => {
                if left_ty.is_float() {
                    Ok(self
                        .builder
                        .build_float_compare(
                            FloatPredicate::OLT,
                            lhs.into_float_value(),
                            rhs.into_float_value(),
                            "lttmp",
                        )?
                        .into())
                } else if left_ty.is_unsigned_int() {
                    // Unsigned less than comparison
                    Ok(self
                        .builder
                        .build_int_compare(
                            IntPredicate::ULT,
                            lhs.into_int_value(),
                            rhs.into_int_value(),
                            "lttmp",
                        )?
                        .into())
                } else {
                    // Signed less than comparison
                    Ok(self
                        .builder
                        .build_int_compare(
                            IntPredicate::SLT,
                            lhs.into_int_value(),
                            rhs.into_int_value(),
                            "lttmp",
                        )?
                        .into())
                }
            }
            BinaryOp::Greater => {
                if left_ty.is_float() {
                    Ok(self
                        .builder
                        .build_float_compare(
                            FloatPredicate::OGT,
                            lhs.into_float_value(),
                            rhs.into_float_value(),
                            "gttmp",
                        )?
                        .into())
                } else if left_ty.is_unsigned_int() {
                    // Unsigned greater than comparison
                    Ok(self
                        .builder
                        .build_int_compare(
                            IntPredicate::UGT,
                            lhs.into_int_value(),
                            rhs.into_int_value(),
                            "gttmp",
                        )?
                        .into())
                } else {
                    // Signed greater than comparison
                    Ok(self
                        .builder
                        .build_int_compare(
                            IntPredicate::SGT,
                            lhs.into_int_value(),
                            rhs.into_int_value(),
                            "gttmp",
                        )?
                        .into())
                }
            }
            BinaryOp::LessEqual => {
                if left_ty.is_float() {
                    Ok(self
                        .builder
                        .build_float_compare(
                            FloatPredicate::OLE,
                            lhs.into_float_value(),
                            rhs.into_float_value(),
                            "letmp",
                        )?
                        .into())
                } else if left_ty.is_unsigned_int() {
                    // Unsigned less than or equal comparison
                    Ok(self
                        .builder
                        .build_int_compare(
                            IntPredicate::ULE,
                            lhs.into_int_value(),
                            rhs.into_int_value(),
                            "letmp",
                        )?
                        .into())
                } else {
                    // Signed less than or equal comparison
                    Ok(self
                        .builder
                        .build_int_compare(
                            IntPredicate::SLE,
                            lhs.into_int_value(),
                            rhs.into_int_value(),
                            "letmp",
                        )?
                        .into())
                }
            }
            BinaryOp::GreaterEqual => {
                if left_ty.is_float() {
                    Ok(self
                        .builder
                        .build_float_compare(
                            FloatPredicate::OGE,
                            lhs.into_float_value(),
                            rhs.into_float_value(),
                            "getmp",
                        )?
                        .into())
                } else if left_ty.is_unsigned_int() {
                    // Unsigned greater than or equal comparison
                    Ok(self
                        .builder
                        .build_int_compare(
                            IntPredicate::UGE,
                            lhs.into_int_value(),
                            rhs.into_int_value(),
                            "getmp",
                        )?
                        .into())
                } else {
                    // Signed greater than or equal comparison
                    Ok(self
                        .builder
                        .build_int_compare(
                            IntPredicate::SGE,
                            lhs.into_int_value(),
                            rhs.into_int_value(),
                            "getmp",
                        )?
                        .into())
                }
            }

            // Logical `&&`/`||` short-circuit and are handled at the top of this
            // function before operands are evaluated; they never reach this match.
            BinaryOp::And | BinaryOp::Or => Err(CodegenError::InternalError(
                "logical operator reached eager binary match; should short-circuit".into(),
            )),

            // Bitwise operators
            BinaryOp::BitAnd => Ok(self
                .builder
                .build_and(lhs.into_int_value(), rhs.into_int_value(), "bandtmp")?
                .into()),
            BinaryOp::BitOr => Ok(self
                .builder
                .build_or(lhs.into_int_value(), rhs.into_int_value(), "bortmp")?
                .into()),
            BinaryOp::BitXor => Ok(self
                .builder
                .build_xor(lhs.into_int_value(), rhs.into_int_value(), "xortmp")?
                .into()),
            BinaryOp::Shl => {
                let amount = self.shift_amount(rhs.into_int_value(), offset)?;
                Ok(self
                    .builder
                    .build_left_shift(lhs.into_int_value(), amount, "shltmp")?
                    .into())
            }
            // `@` is defined on tensors only, and a tensor operand never reaches this
            // scalar path: the guard above rejects it before the dispatch.
            BinaryOp::MatMul => Err(CodegenError::InvalidOperandType {
                op: op.to_string(),
                ty: format!("{:?}", left_ty),
            }),
            // HIR lowering desugars `??` into a `match`, so no binary node ever carries it.
            // Reaching here means the HIR was not produced by that pass: an ICE, not a panic.
            BinaryOp::NullCoalesce => Err(CodegenError::InternalError(
                "operator '??' reached codegen; HIR lowering must desugar it to a match".into(),
            )),
        }
    }
}

/// Whether an operand is one of the scalar LLVM values the binary instructions take.
/// A struct (an aggregate or a string fat pointer), an array, or a pointer is not, and
/// inkwell's `into_int_value` / `into_float_value` panic on one rather than erroring.
fn is_scalar_operand(value: BasicValueEnum<'_>) -> bool {
    value.is_int_value() || value.is_float_value()
}
