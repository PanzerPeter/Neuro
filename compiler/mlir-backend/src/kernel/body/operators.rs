//! Operators: binary and unary arithmetic, the checked integer forms and their failure
//! branches, short-circuit logic, math intrinsics, casts and comparisons.

use super::{
    BodyEmitter, DIVIDE_BY_ZERO, Failure, INDEX_OUT_OF_BOUNDS, Lowered, OVERFLOW, RANGE_STEP,
    REMAINDER_BY_ZERO, Refused, SHIFT_OVERFLOW, STATUS, int_like_width, int_width, is_float,
    is_half, is_unsigned, scalar_type, signed_bits, value_type,
};
use crate::guards::{Guard, GuardKind, Overflow, SITE_BITS_MARK, STATUS_BITS};
use ast_types::{BinaryOp, UnaryOp};
use neuro_hir::{HirExpr, HirExprKind, HirMathOp, HirType};
use shared_types::Literal;

impl BodyEmitter<'_> {
    pub(super) fn binary(
        &mut self,
        op: BinaryOp,
        left: &HirExpr,
        right: &HirExpr,
        expr: &HirExpr,
        exit: &str,
    ) -> Lowered<String> {
        if matches!(op, BinaryOp::And | BinaryOp::Or) {
            return self.short_circuit(op, left, right, exit);
        }
        let operand_ty = &left.ty;
        let Some(mlir) = value_type(operand_ty) else {
            return Err(Refused::new(expr.span, "an operator on a non-scalar"));
        };
        let lhs = self.expr(left, exit)?;
        let rhs = self.expr(right, exit)?;
        if op.is_comparison() {
            let predicate = comparison(op, operand_ty)
                .ok_or_else(|| Refused::new(expr.span, "this comparison"))?;
            let family = if is_float(operand_ty) { "cmpf" } else { "cmpi" };
            return Ok(self.assign(&format!(
                "arith.{family} {predicate}, {lhs}, {rhs} : {mlir}"
            )));
        }
        if is_float(operand_ty) {
            let name = match op {
                BinaryOp::Add => "addf",
                BinaryOp::Subtract => "subf",
                BinaryOp::Multiply => "mulf",
                BinaryOp::Divide => "divf",
                BinaryOp::Modulo => "remf",
                _ => return Err(Refused::new(expr.span, "this operator on a float")),
            };
            return Ok(self.assign(&format!("arith.{name} {lhs}, {rhs} : {mlir}")));
        }
        if int_width(operand_ty).is_none() {
            return Err(Refused::new(expr.span, "this operator on a `bool`"));
        }
        let name = match op {
            BinaryOp::Add
            | BinaryOp::Subtract
            | BinaryOp::Multiply
            | BinaryOp::Divide
            | BinaryOp::Modulo => {
                return Ok(self.checked_int(op, (&lhs, &rhs), operand_ty, expr.span.start));
            }
            BinaryOp::BitAnd => "andi",
            BinaryOp::BitOr => "ori",
            BinaryOp::BitXor => "xori",
            BinaryOp::Shl => {
                return Ok(self.shift("shli", (&lhs, &rhs), operand_ty, expr.span.start));
            }
            _ => return Err(Refused::new(expr.span, "this operator on an integer")),
        };
        Ok(self.assign(&format!("arith.{name} {lhs}, {rhs} : {mlir}")))
    }

    /// Integer `op` as the host computes it, with its checks: an overflow on the debug tier
    /// through LLVM's `with.overflow` intrinsics, a zero divisor on every tier, `MIN / -1` on
    /// the debug tier. A divisor that failed is replaced by 1, so nothing undefined runs
    /// before the thread stops; on the release tier that is also `MIN / -1`'s wrap.
    pub(super) fn checked_int(
        &mut self,
        op: BinaryOp,
        (lhs, rhs): (&str, &str),
        ty: &HirType,
        offset: usize,
    ) -> String {
        let overflow = self.overflow;
        let mlir = scalar_type(ty).unwrap_or("i64");
        let unsigned = is_unsigned(ty);
        let intrinsic = match op {
            BinaryOp::Add => "add",
            BinaryOp::Subtract => "sub",
            BinaryOp::Multiply => "mul",
            _ => return self.checked_div_rem(op, (lhs, rhs), ty, offset),
        };
        if overflow == Overflow::Wrapping {
            return self.assign(&format!("arith.{intrinsic}i {lhs}, {rhs} : {mlir}"));
        }
        let sign = if unsigned { "u" } else { "s" };
        let pair = format!("!llvm.struct<({mlir}, i1)>");
        let both = self.assign(&format!(
            "\"llvm.intr.{sign}{intrinsic}.with.overflow\"({lhs}, {rhs}) : ({mlir}, {mlir}) -> {pair}"
        ));
        let value = self.assign(&format!("llvm.extractvalue {both}[0] : {pair}"));
        let overflowed = self.assign(&format!("llvm.extractvalue {both}[1] : {pair}"));
        self.fail_if(&overflowed, GuardKind::Overflow, offset);
        value
    }

    /// `lhs << rhs`, or `.shr` when `op` is `shrsi` / `shrui`, as the host shifts: on the
    /// debug tier an amount of at least the operand's width stops the thread, and from `-O1`
    /// up the amount is taken modulo the width.
    pub(super) fn shift(
        &mut self,
        op: &str,
        (lhs, rhs): (&str, &str),
        ty: &HirType,
        offset: usize,
    ) -> String {
        let mlir = scalar_type(ty).unwrap_or("i64");
        let width = int_width(ty).unwrap_or(64);
        let amount = if self.overflow == Overflow::Wrapping {
            let mask = self.assign(&format!("arith.constant {} : {mlir}", width - 1));
            self.assign(&format!("arith.andi {rhs}, {mask} : {mlir}"))
        } else {
            let limit = self.assign(&format!("arith.constant {width} : {mlir}"));
            let past = self.assign(&format!("arith.cmpi uge, {rhs}, {limit} : {mlir}"));
            self.fail_if(&past, GuardKind::ShiftOverflow, offset);
            rhs.to_string()
        };
        self.assign(&format!("arith.{op} {lhs}, {amount} : {mlir}"))
    }

    pub(super) fn checked_div_rem(
        &mut self,
        op: BinaryOp,
        (lhs, rhs): (&str, &str),
        ty: &HirType,
        offset: usize,
    ) -> String {
        let overflow = self.overflow;
        let mlir = scalar_type(ty).unwrap_or("i64");
        let remainder = matches!(op, BinaryOp::Modulo);
        let zero = self.assign(&format!("arith.constant 0 : {mlir}"));
        let one = self.assign(&format!("arith.constant 1 : {mlir}"));
        let by_zero = self.assign(&format!("arith.cmpi eq, {rhs}, {zero} : {mlir}"));
        let kind = match remainder {
            true => GuardKind::RemainderByZero,
            false => GuardKind::DivisionByZero,
        };
        self.fail_if(&by_zero, kind, offset);
        let divisor = self.assign(&format!("arith.select {by_zero}, {one}, {rhs} : {mlir}"));
        if is_unsigned(ty) {
            let name = if remainder { "remui" } else { "divui" };
            return self.assign(&format!("arith.{name} {lhs}, {divisor} : {mlir}"));
        }
        let width = int_width(ty).unwrap_or(64);
        let min = self.assign(&format!(
            "arith.constant {} : {mlir}",
            signed_bits(1i128 << (width - 1), width)
        ));
        let minus_one = self.assign(&format!("arith.constant -1 : {mlir}"));
        let lhs_min = self.assign(&format!("arith.cmpi eq, {lhs}, {min} : {mlir}"));
        let rhs_minus_one = self.assign(&format!("arith.cmpi eq, {divisor}, {minus_one} : {mlir}"));
        let overflows = self.assign(&format!("arith.andi {lhs_min}, {rhs_minus_one} : i1"));
        if overflow == Overflow::Checked {
            self.fail_if(&overflows, GuardKind::Overflow, offset);
        }
        let safe = self.assign(&format!(
            "arith.select {overflows}, {one}, {divisor} : {mlir}"
        ));
        let name = if remainder { "remsi" } else { "divsi" };
        self.assign(&format!("arith.{name} {lhs}, {safe} : {mlir}"))
    }

    /// Stop the thread when `failed` holds: a `@kernel`'s whole kernel, or, for an outlined
    /// body, after recording the check at `offset` and lowering [`STATUS`] to its key (an
    /// atomic unsigned min, see `crate::guards`: the element's position above the check's
    /// number, so the earliest element any thread failed at is the one reported).
    pub(super) fn fail_if(&mut self, failed: &str, kind: GuardKind, offset: usize) {
        if self.failure == Failure::Stop {
            let message = match kind {
                GuardKind::Overflow => OVERFLOW,
                GuardKind::DivisionByZero => DIVIDE_BY_ZERO,
                GuardKind::RemainderByZero => REMAINDER_BY_ZERO,
                GuardKind::ShiftOverflow => SHIFT_OVERFLOW,
                GuardKind::RangeStep => RANGE_STEP,
                GuardKind::IndexOutOfBounds => INDEX_OUT_OF_BOUNDS,
            };
            let all = self.assign("arith.constant true");
            let passed = self.assign(&format!("arith.xori {failed}, {all} : i1"));
            self.guard(&passed, message);
            return;
        }
        self.sites.push(Guard { kind, offset });
        let number = self.sites.len();
        let stop = self.stop.clone().unwrap_or_default();
        let report = self.block();
        let ok = self.block();
        self.cond_branch(failed, &report, &ok);
        self.start(&report);
        let word = format!("i{STATUS_BITS}");
        let mut key = self.assign(&format!("arith.constant {number} : {word}"));
        if let Some(element) = self.element.clone() {
            let shift = self.assign(&format!("arith.constant {SITE_BITS_MARK} : {word}"));
            let shifted = self.assign(&format!("arith.shli {element}, {shift} : {word}"));
            key = self.assign(&format!("arith.ori {shifted}, {key} : {word}"));
        }
        let first = self.assign("arith.constant 0 : index");
        self.assign(&format!(
            "memref.atomic_rmw minu {key}, {STATUS}[{first}] : ({word}, memref<1x{word}>) -> {word}"
        ));
        self.branch(&stop);
        self.start(&ok);
    }

    /// `&&` / `||`: the right operand runs only when the left one leaves the answer open,
    /// which is what lets `row < M && a[row] > 0` guard its own index.
    pub(super) fn short_circuit(
        &mut self,
        op: BinaryOp,
        left: &HirExpr,
        right: &HirExpr,
        exit: &str,
    ) -> Lowered<String> {
        let slot = self.slot("i1");
        let lhs = self.expr(left, exit)?;
        self.line(&format!("memref.store {lhs}, {slot}[] : memref<i1>"));
        let rest = self.block();
        let join = self.block();
        match op {
            BinaryOp::And => self.cond_branch(&lhs, &rest, &join),
            _ => self.cond_branch(&lhs, &join, &rest),
        }
        self.start(&rest);
        let rhs = self.expr(right, exit)?;
        self.line(&format!("memref.store {rhs}, {slot}[] : memref<i1>"));
        self.branch(&join);
        self.start(&join);
        Ok(self.assign(&format!("memref.load {slot}[] : memref<i1>")))
    }

    pub(super) fn unary(
        &mut self,
        op: UnaryOp,
        operand: &HirExpr,
        expr: &HirExpr,
        exit: &str,
    ) -> Lowered<String> {
        let Some(mlir) = scalar_type(&operand.ty) else {
            return Err(Refused::new(expr.span, "an operator on a non-scalar"));
        };
        // A negated integer literal is the constant it denotes, as on the host: `-128i8` is
        // written as a magnitude past `i8::MAX`, and `0 - MIN` would overflow.
        if let (UnaryOp::Negate, HirExprKind::Literal(Literal::Integer(magnitude, suffix))) =
            (op, &operand.kind)
            && int_width(&operand.ty).is_some()
        {
            let negated = Literal::Integer(magnitude.wrapping_neg(), *suffix);
            return self.literal(&negated, &operand.ty, expr.span);
        }
        let value = self.expr(operand, exit)?;
        let text = match (op, &operand.ty) {
            (UnaryOp::Negate, ty) if is_float(ty) => format!("arith.negf {value} : {mlir}"),
            (UnaryOp::Negate, ty) if int_width(ty).is_some() => {
                let zero = self.assign(&format!("arith.constant 0 : {mlir}"));
                // `-x` is `0 - x` on the host, so it fails where that subtraction does.
                return Ok(self.checked_int(
                    BinaryOp::Subtract,
                    (&zero, &value),
                    ty,
                    expr.span.start,
                ));
            }
            (UnaryOp::Not, HirType::Bool) => {
                let all = self.assign("arith.constant true");
                format!("arith.xori {value}, {all} : i1")
            }
            (UnaryOp::BitNot, ty) if int_width(ty).is_some() => {
                let all = self.assign(&format!("arith.constant -1 : {mlir}"));
                format!("arith.xori {value}, {all} : {mlir}")
            }
            _ => return Err(Refused::new(expr.span, "this unary operator")),
        };
        Ok(self.assign(&text))
    }

    /// A math function on one float: the `math` dialect op of its name, which the GPU
    /// conversion turns into a call into the vendor's device math library, `sign`'s two
    /// compares, as the LLVM backend writes it, `abs`'s cleared sign bit, which is `fabs`
    /// exactly, or `clamp`'s NaN-propagating `maximumf` then `minimumf`.
    /// A half-precision value computes in `f32` and rounds back once, as the host does.
    pub(super) fn math(
        &mut self,
        op: HirMathOp,
        operand: &HirExpr,
        args: &[HirExpr],
        expr: &HirExpr,
        exit: &str,
    ) -> Lowered<String> {
        let Some(own) = scalar_type(&expr.ty).filter(|_| is_float(&expr.ty)) else {
            return Err(Refused::new(expr.span, "a math function on a non-float"));
        };
        if !is_half(&expr.ty) {
            return self.math_in(op, operand, args, (own, None), expr, exit);
        }
        let value = self.math_in(op, operand, args, ("f32", Some(own)), expr, exit)?;
        Ok(self.assign(&format!("arith.truncf {value} : f32 to {own}")))
    }

    /// [`Self::math`] computed in `mlir`, each operand widened from `half` when it is one.
    fn math_in(
        &mut self,
        op: HirMathOp,
        operand: &HirExpr,
        args: &[HirExpr],
        (mlir, half): (&'static str, Option<&'static str>),
        expr: &HirExpr,
        exit: &str,
    ) -> Lowered<String> {
        let widened = |emitter: &mut Self, value: &HirExpr| -> Lowered<String> {
            let raw = emitter.expr(value, exit)?;
            Ok(match half {
                Some(half) => emitter.assign(&format!("arith.extf {raw} : {half} to f32")),
                None => raw,
            })
        };
        let value = widened(self, operand)?;
        let name = match op {
            // A tensor's NaN mask; a scalar's NaN test is a method call, not this node.
            HirMathOp::IsNan => return Err(Refused::new(expr.span, "a mask")),
            HirMathOp::Exp => "exp",
            HirMathOp::Log => "log",
            HirMathOp::Sqrt => "sqrt",
            HirMathOp::Tanh => "tanh",
            HirMathOp::Sin => "sin",
            HirMathOp::Cos => "cos",
            HirMathOp::Erf => "erf",
            HirMathOp::Abs => {
                let (bits, mask) = match mlir {
                    "f32" => ("i32", i32::MAX as i64),
                    _ => ("i64", i64::MAX),
                };
                let raw = self.assign(&format!("arith.bitcast {value} : {mlir} to {bits}"));
                let mask = self.assign(&format!("arith.constant {mask} : {bits}"));
                let magnitude = self.assign(&format!("arith.andi {raw}, {mask} : {bits}"));
                return Ok(self.assign(&format!("arith.bitcast {magnitude} : {bits} to {mlir}")));
            }
            HirMathOp::Pow => {
                let [exponent] = args else {
                    return Err(Refused::new(expr.span, "a `.pow` without one exponent"));
                };
                let power = widened(self, exponent)?;
                return Ok(self.assign(&format!("math.powf {value}, {power} : {mlir}")));
            }
            HirMathOp::Clamp => {
                let [lo, hi] = args else {
                    return Err(Refused::new(expr.span, "a `.clamp` without two bounds"));
                };
                let (lo, hi) = (widened(self, lo)?, widened(self, hi)?);
                let raised = self.assign(&format!("arith.maximumf {value}, {lo} : {mlir}"));
                return Ok(self.assign(&format!("arith.minimumf {raised}, {hi} : {mlir}")));
            }
            HirMathOp::Sign => {
                let zero = self.assign(&format!("arith.constant 0.0 : {mlir}"));
                let one = self.assign(&format!("arith.constant 1.0 : {mlir}"));
                let minus_one = self.assign(&format!("arith.constant -1.0 : {mlir}"));
                let above = self.assign(&format!("arith.cmpf ogt, {value}, {zero} : {mlir}"));
                let below = self.assign(&format!("arith.cmpf olt, {value}, {zero} : {mlir}"));
                let negative = self.assign(&format!(
                    "arith.select {below}, {minus_one}, {value} : {mlir}"
                ));
                return Ok(
                    self.assign(&format!("arith.select {above}, {one}, {negative} : {mlir}"))
                );
            }
        };
        Ok(self.assign(&format!("math.{name} {value} : {mlir}")))
    }

    pub(super) fn cast(
        &mut self,
        value: &HirExpr,
        target: &HirType,
        exit: &str,
    ) -> Lowered<String> {
        let (Some(from), Some(to)) = (value_type(&value.ty), value_type(target)) else {
            return Err(Refused::new(value.span, "a cast between non-scalars"));
        };
        let source = self.expr(value, exit)?;
        let (from_ty, from_width, to_width) =
            (&value.ty, int_like_width(&value.ty), int_like_width(target));
        let text = match (from_width, to_width) {
            _ if from == to => return Ok(source),
            // A `char` widens as the unsigned code point it is.
            (Some(a), Some(b)) if a < b => {
                let extend = if is_unsigned(from_ty) || matches!(from_ty, HirType::Char) {
                    "extui"
                } else {
                    "extsi"
                };
                format!("arith.{extend} {source} : {from} to {to}")
            }
            (Some(_), Some(_)) => format!("arith.trunci {source} : {from} to {to}"),
            (Some(_), None) if is_float(target) => {
                let convert = if is_unsigned(from_ty) {
                    "uitofp"
                } else {
                    "sitofp"
                };
                format!("arith.{convert} {source} : {from} to {to}")
            }
            // Saturating, as on the host: the plain conversion is undefined for a value
            // the integer type cannot hold.
            (None, Some(_)) if is_float(from_ty) => {
                let convert = if is_unsigned(target) {
                    "fptoui"
                } else {
                    "fptosi"
                };
                format!(
                    "llvm.call_intrinsic \"llvm.{convert}.sat.{to}.{from}\"({source}) : ({from}) -> {to}"
                )
            }
            (None, Some(_)) if matches!(from_ty, HirType::Bool) => {
                format!("arith.extui {source} : i1 to {to}")
            }
            (None, None) if is_float(from_ty) && is_float(target) => {
                let width = |ty: &str| match ty {
                    "f64" => 64,
                    "f32" => 32,
                    _ => 16,
                };
                if width(from) == width(to) {
                    // `f16` and `bf16`: widened exactly, then rounded once.
                    let wide = self.assign(&format!("arith.extf {source} : {from} to f32"));
                    format!("arith.truncf {wide} : f32 to {to}")
                } else {
                    let convert = if width(from) < width(to) {
                        "extf"
                    } else {
                        "truncf"
                    };
                    format!("arith.{convert} {source} : {from} to {to}")
                }
            }
            _ => return Err(Refused::new(value.span, "this cast")),
        };
        Ok(self.assign(&text))
    }
}

fn comparison(op: BinaryOp, ty: &HirType) -> Option<&'static str> {
    if is_float(ty) {
        return Some(match op {
            BinaryOp::Equal => "oeq",
            BinaryOp::NotEqual => "one",
            BinaryOp::Less => "olt",
            BinaryOp::Greater => "ogt",
            BinaryOp::LessEqual => "ole",
            BinaryOp::GreaterEqual => "oge",
            _ => return None,
        });
    }
    let unsigned = is_unsigned(ty) || matches!(ty, HirType::Bool | HirType::Char);
    Some(match (op, unsigned) {
        (BinaryOp::Equal, _) => "eq",
        (BinaryOp::NotEqual, _) => "ne",
        (BinaryOp::Less, false) => "slt",
        (BinaryOp::Less, true) => "ult",
        (BinaryOp::Greater, false) => "sgt",
        (BinaryOp::Greater, true) => "ugt",
        (BinaryOp::LessEqual, false) => "sle",
        (BinaryOp::LessEqual, true) => "ule",
        (BinaryOp::GreaterEqual, false) => "sge",
        (BinaryOp::GreaterEqual, true) => "uge",
        _ => return None,
    })
}
