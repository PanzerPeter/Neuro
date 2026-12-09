// Codegen for elementwise math on a scalar: `.exp()`, `.log()`, `.sqrt()`, `.tanh()`,
// `.sin()`, `.cos()`, `.erf()`, `.abs()`, `.pow(p)`, `.clamp(lo, hi)`, the `sign` the
// derivative of `.abs()` is written with, and the NaN test. On a tensor each is computed in
// MLIR.
//
// `exp`, `log`, `tanh`, `sin`, `cos`, `erf` and `pow` call Neuro's own host math library
// (`host_math`), which a host tensor body calls too, so both forms compute the same bits on
// every host. `sqrt` and `abs` are the LLVM intrinsics, each one exact instruction. `clamp` is
// the NaN-propagating `maximum` then `minimum`, and `sign` is two compares.
//
// A half-precision value is widened to `f32` for the function and narrowed back. The
// intrinsics' `half` / `bfloat` overloads are not ones every target can lower, and the
// widened computation rounds once, on the way back.

use inkwell::FloatPredicate;
use inkwell::intrinsics::Intrinsic;
use inkwell::values::{BasicMetadataValueEnum, BasicValueEnum, FloatValue};
use neuro_hir::{HirExpr, HirMathOp};

use crate::codegen::context::CodegenContext;
use crate::codegen::host_math;
use crate::errors::{CodegenError, CodegenResult};

impl<'ctx> CodegenContext<'ctx> {
    /// Lower one math call on a scalar.
    pub(crate) fn codegen_math(
        &mut self,
        op: HirMathOp,
        operand: &HirExpr,
        args: &[HirExpr],
    ) -> CodegenResult<BasicValueEnum<'ctx>> {
        let value = self.codegen_float(operand)?;
        // NaN is the one value unordered with itself, whatever the float's width.
        if op == HirMathOp::IsNan {
            return Ok(self
                .builder
                .build_float_compare(FloatPredicate::UNO, value, value, "math.is_nan")?
                .into());
        }
        let args = args
            .iter()
            .map(|arg| self.codegen_float(arg))
            .collect::<CodegenResult<Vec<_>>>()?;
        Ok(self.apply_math(op, value, &args)?.into())
    }

    fn codegen_float(&mut self, expr: &HirExpr) -> CodegenResult<FloatValue<'ctx>> {
        match self.codegen_expr(expr)? {
            BasicValueEnum::FloatValue(value) => Ok(value),
            _ => Err(CodegenError::InternalError(
                "elementwise math on a value that is not a float".to_string(),
            )),
        }
    }

    /// `op` on one float, widening a half-precision one to `f32` around it.
    fn apply_math(
        &mut self,
        op: HirMathOp,
        value: FloatValue<'ctx>,
        args: &[FloatValue<'ctx>],
    ) -> CodegenResult<FloatValue<'ctx>> {
        let narrow = value.get_type();
        let (f32_type, f64_type) = (self.context.f32_type(), self.context.f64_type());
        let half = narrow != f32_type && narrow != f64_type;
        let widen = |ctx: &Self, v: FloatValue<'ctx>| -> CodegenResult<FloatValue<'ctx>> {
            if !half {
                return Ok(v);
            }
            Ok(ctx.builder.build_float_ext(v, f32_type, "math.widen")?)
        };
        let value = widen(self, value)?;
        let args = args
            .iter()
            .map(|arg| widen(self, *arg))
            .collect::<CodegenResult<Vec<_>>>()?;

        let result = match (op, args.as_slice()) {
            (HirMathOp::Sign, _) => self.float_sign(value)?,
            (HirMathOp::Clamp, [lo, hi]) => {
                let raised = self.call_float_intrinsic("llvm.maximum", &[value, *lo])?;
                self.call_float_intrinsic("llvm.minimum", &[raised, *hi])?
            }
            _ if host_math::symbol(op, false).is_some() => self.call_host_math(op, value, &args)?,
            _ => {
                let name = intrinsic_name(op)?;
                let mut operands = vec![value];
                operands.extend(args);
                self.call_float_intrinsic(name, &operands)?
            }
        };
        if !half {
            return Ok(result);
        }
        Ok(self
            .builder
            .build_float_trunc(result, narrow, "math.narrow")?)
    }

    /// The intrinsic `name` over `operands`, overloaded on the first one's type.
    pub(super) fn call_float_intrinsic(
        &self,
        name: &str,
        operands: &[FloatValue<'ctx>],
    ) -> CodegenResult<FloatValue<'ctx>> {
        let ty = operands
            .first()
            .ok_or_else(|| CodegenError::InternalError(format!("`{name}` with no operand")))?
            .get_type();
        let intrinsic = Intrinsic::find(name)
            .ok_or_else(|| CodegenError::InternalError(format!("no `{name}` intrinsic")))?;
        let declaration = intrinsic
            .get_declaration(&self.module, &[ty.into()])
            .ok_or_else(|| CodegenError::InternalError(format!("`{name}` has no overload")))?;
        let args: Vec<_> = operands.iter().map(|operand| (*operand).into()).collect();
        self.builder
            .build_call(declaration, &args, "math")?
            .try_as_basic_value()
            .basic()
            .map(BasicValueEnum::into_float_value)
            .ok_or_else(|| CodegenError::InternalError(format!("`{name}` returned void")))
    }

    /// `op` from the host math library, on `value` and `args` of one float type.
    pub(super) fn call_host_math(
        &self,
        op: HirMathOp,
        value: FloatValue<'ctx>,
        args: &[FloatValue<'ctx>],
    ) -> CodegenResult<FloatValue<'ctx>> {
        let ty = value.get_type();
        let name = host_math::symbol(op, ty == self.context.f64_type())
            .ok_or_else(|| CodegenError::InternalError(format!("no host `{op:?}`")))?;
        let params = vec![ty.into(); 1 + args.len()];
        let function = self.extern_fn(name, ty.fn_type(&params, false));
        let operands: Vec<BasicMetadataValueEnum> = std::iter::once(value)
            .chain(args.iter().copied())
            .map(Into::into)
            .collect();
        self.builder
            .build_call(function, &operands, "math")?
            .try_as_basic_value()
            .basic()
            .map(BasicValueEnum::into_float_value)
            .ok_or_else(|| CodegenError::InternalError(format!("`{name}` returned void")))
    }

    /// `1` above zero, `-1` below, and the value itself otherwise: `0` for either zero and
    /// NaN for NaN, since both compares are ordered and fail on NaN.
    fn float_sign(&self, value: FloatValue<'ctx>) -> CodegenResult<FloatValue<'ctx>> {
        let ty = value.get_type();
        let zero = ty.const_zero();
        let above =
            self.builder
                .build_float_compare(FloatPredicate::OGT, value, zero, "sign.above")?;
        let below =
            self.builder
                .build_float_compare(FloatPredicate::OLT, value, zero, "sign.below")?;
        let negative =
            self.builder
                .build_select(below, ty.const_float(-1.0), value, "sign.below.value")?;
        Ok(self
            .builder
            .build_select(above, ty.const_float(1.0).into(), negative, "sign")?
            .into_float_value())
    }
}

/// The LLVM intrinsic that computes `op` on its own operands, for an exact function.
fn intrinsic_name(op: HirMathOp) -> CodegenResult<&'static str> {
    Ok(match op {
        HirMathOp::Sqrt => "llvm.sqrt",
        HirMathOp::Abs => "llvm.fabs",
        _ => {
            return Err(CodegenError::InternalError(format!(
                "`{op:?}` is no single intrinsic"
            )));
        }
    })
}
