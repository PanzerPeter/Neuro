// Neuro's own host math: `exp`, `log`, `tanh`, `sin`, `cos`, `erf` and `pow` on `f32` and `f64`,
// generated from `host_math.c` and linked into a module that calls one, so a program computes
// the same bits on every host OS and the scalar and tensor forms agree.
//
// A scalar call names the symbol directly. A host tensor body comes from MLIR, whose lowering
// calls LLVM intrinsics and the C library instead; `route_library_calls` points those calls at
// the same symbols before the body is optimized. Each symbol is linked internal and always
// inlined: the functions are branch-free, so an elementwise loop that calls one vectorizes.

use inkwell::attributes::{Attribute, AttributeLoc};
use inkwell::context::Context;
use inkwell::module::{Linkage, Module};
use inkwell::types::BasicTypeEnum;
use neuro_hir::HirMathOp;

use crate::errors::{CodegenError, CodegenResult};

use super::external_bodies::link_ir;

const HOST_MATH_IR: &str = include_str!("host_math.ll");

/// `(function, f32 symbol, f64 symbol)`: what the library defines.
const SYMBOLS: [(&str, &str, &str); 7] = [
    ("exp", "__neuro_exp_f32", "__neuro_exp_f64"),
    ("log", "__neuro_log_f32", "__neuro_log_f64"),
    ("tanh", "__neuro_tanh_f32", "__neuro_tanh_f64"),
    ("sin", "__neuro_sin_f32", "__neuro_sin_f64"),
    ("cos", "__neuro_cos_f32", "__neuro_cos_f64"),
    ("erf", "__neuro_erf_f32", "__neuro_erf_f64"),
    ("pow", "__neuro_pow_f32", "__neuro_pow_f64"),
];

/// The symbol computing `op` on an `f32` (`wide` false) or `f64` (`wide` true) value, or
/// `None` for a function that is exact and needs no library (`sqrt`, `abs`, `clamp`).
pub(crate) fn symbol(op: HirMathOp, wide: bool) -> Option<&'static str> {
    let name = match op {
        HirMathOp::Exp => "exp",
        HirMathOp::Log => "log",
        HirMathOp::Tanh => "tanh",
        HirMathOp::Sin => "sin",
        HirMathOp::Cos => "cos",
        HirMathOp::Erf => "erf",
        HirMathOp::Pow => "pow",
        _ => return None,
    };
    SYMBOLS
        .iter()
        .find(|(function, ..)| *function == name)
        .map(|(_, narrow, double)| if wide { *double } else { *narrow })
}

/// Point every call a host body makes to a math intrinsic (`llvm.exp.f32`) or a C library
/// function (`erff`) at the library's symbol for it, so it computes what a scalar call does.
///
/// # Errors
///
/// Fails on a call over a type the library has no form of (a vector, say): left alone it
/// would compute the platform's bits, silently.
pub(crate) fn route_library_calls(module: &Module<'_>) -> CodegenResult<()> {
    let declarations: Vec<_> = module
        .get_functions()
        .filter(|function| function.count_basic_blocks() == 0)
        .collect();
    for declaration in declarations {
        let name = declaration.get_name().to_string_lossy().into_owned();
        let Some((function, wide)) = library_function(&name) else {
            continue;
        };
        let target = SYMBOLS
            .iter()
            .find(|(candidate, ..)| *candidate == function)
            .map(|(_, narrow, double)| if wide { *double } else { *narrow })
            .ok_or_else(|| CodegenError::InternalError(format!("no host `{function}`")))?;
        let ty = declaration.get_type();
        let float = match wide {
            true => module.get_context().f64_type(),
            false => module.get_context().f32_type(),
        };
        let scalar = ty.get_return_type() == Some(BasicTypeEnum::FloatType(float))
            && ty
                .get_param_types()
                .iter()
                .all(|param| *param == float.into());
        if !scalar {
            return Err(CodegenError::InternalError(format!(
                "a host body calls `{name}` on a type the host math library lacks"
            )));
        }
        let replacement = module
            .get_function(target)
            .unwrap_or_else(|| module.add_function(target, ty, Some(Linkage::External)));
        declaration.replace_all_uses_with(replacement);
        // SAFETY: the declaration has no uses left, and nothing else holds it.
        unsafe { declaration.delete() };
    }
    Ok(())
}

/// `(function, wide)` for a math intrinsic or C library function the library replaces:
/// `llvm.exp.f32` and `expf` are `("exp", false)`, `llvm.exp.f64` and `exp` `("exp", true)`.
/// An intrinsic over any other type is reported with the width its name does not give, so the
/// caller refuses it.
fn library_function(name: &str) -> Option<(&'static str, bool)> {
    SYMBOLS.iter().find_map(|(function, ..)| {
        if let Some(overload) = name
            .strip_prefix("llvm.")
            .and_then(|rest| rest.strip_prefix(*function))
            .and_then(|rest| rest.strip_prefix('.'))
        {
            return Some((*function, overload != "f32"));
        }
        let suffix = name.strip_prefix(*function)?;
        match suffix {
            "" => Some((*function, true)),
            "f" => Some((*function, false)),
            _ => None,
        }
    })
}

/// Link the library into `module` when anything there calls it, and make each symbol internal
/// and always inlined.
pub(crate) fn link_host_math<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
) -> CodegenResult<()> {
    let called = SYMBOLS
        .iter()
        .flat_map(|(_, narrow, double)| [*narrow, *double])
        .any(|symbol| module.get_function(symbol).is_some());
    if !called {
        return Ok(());
    }
    link_ir(context, module, HOST_MATH_IR, "the host math library")?;
    let inline =
        context.create_enum_attribute(Attribute::get_named_enum_kind_id("alwaysinline"), 0);
    for symbol in SYMBOLS
        .iter()
        .flat_map(|(_, narrow, double)| [*narrow, *double])
    {
        if let Some(function) = module.get_function(symbol) {
            function.set_linkage(Linkage::Internal);
            function.add_attribute(AttributeLoc::Function, inline);
        }
    }
    Ok(())
}

/// Replace every `f32` fused multiply-add (`llvm.fma.f32`, `llvm.fma.v4f32`) with an exact
/// inline form when `cpu` has no FMA instruction, which LLVM would otherwise lower to one
/// `fmaf` library call per lane: a contraction step on baseline x86-64 then costs a call and
/// its loop no longer vectorizes. `f64` steps are left to the library's `fma`.
///
/// The form computes in `f64`. The product of two `f32` values is exact there; the sum with
/// the accumulator is rounded to odd (rounded to nearest, its exact error recovered by
/// TwoSum, and the last bit forced to 1 when inexact), and the final rounding to `f32` is
/// then correct, since `f64` carries more than two bits beyond `f32`'s significand (Boldo and
/// Melquiond, "Emulation of FMA and correctly rounded sums: proved algorithms using rounding
/// to odd", 2008). No step overflows or underflows `f64`, so the bits are the hardware's for
/// every input, NaN and infinity included. It is branch-free and vectorizes on SSE2.
///
/// The sum overshot the exact value when it and its error have opposite signs, read as
/// `s * e < 0`: SSE2 has no 64-bit integer compare to read the sign bits with. The product
/// cannot underflow, because every value here is a multiple of `2^-298` (the product of two
/// smallest `f32` subnormals), and a nonzero error makes `s` and `e` both at least that.
pub(crate) fn expand_fused_multiply_add<'ctx>(
    context: &'ctx Context,
    module: &Module<'ctx>,
    cpu: &crate::TargetCpu,
) -> CodegenResult<()> {
    if cpu.has_fma() {
        return Ok(());
    }
    let declarations: Vec<_> = module
        .get_functions()
        .filter(|function| function.count_basic_blocks() == 0)
        .filter_map(|function| {
            let name = function.get_name().to_str().ok()?;
            let lanes = fma_lanes(name)?;
            Some((function, lanes))
        })
        .collect();
    let inline =
        context.create_enum_attribute(Attribute::get_named_enum_kind_id("alwaysinline"), 0);
    for (declaration, lanes) in declarations {
        let symbol = match lanes {
            None => "__neuro_fma_f32".to_string(),
            Some(lanes) => format!("__neuro_fma_v{lanes}f32"),
        };
        if module.get_function(&symbol).is_none() {
            link_ir(
                context,
                module,
                &exact_fma_ir(&symbol, lanes),
                "the exact multiply-add",
            )?;
        }
        let function = module
            .get_function(&symbol)
            .ok_or_else(|| CodegenError::InternalError(format!("`{symbol}` did not link")))?;
        function.set_linkage(Linkage::Internal);
        function.add_attribute(AttributeLoc::Function, inline);
        declaration.replace_all_uses_with(function);
        // SAFETY: the declaration has no uses left, and nothing else holds it.
        unsafe { declaration.delete() };
    }
    Ok(())
}

/// `Some(None)` for `llvm.fma.f32`, `Some(Some(n))` for `llvm.fma.v{n}f32`, `None` otherwise.
fn fma_lanes(name: &str) -> Option<Option<u32>> {
    let overload = name.strip_prefix("llvm.fma.")?;
    if overload == "f32" {
        return Some(None);
    }
    let lanes = overload
        .strip_prefix('v')?
        .strip_suffix("f32")?
        .parse()
        .ok()?;
    Some(Some(lanes))
}

/// The exact multiply-add [`expand_fused_multiply_add`] describes, as a function `symbol`
/// over `f32` (`lanes` `None`) or a vector of `lanes` of them.
fn exact_fma_ir(symbol: &str, lanes: Option<u32>) -> String {
    let ty = |element: &str| match lanes {
        None => element.to_string(),
        Some(n) => format!("<{n} x {element}>"),
    };
    let (float, double, int, over) = (ty("float"), ty("double"), ty("i64"), ty("i1"));
    let one = if lanes.is_some() {
        "splat (i64 1)"
    } else {
        "1"
    };
    format!(
        "define {float} @{symbol}({float} %a, {float} %b, {float} %c) {{\n\
         \x20 %ad = fpext {float} %a to {double}\n\
         \x20 %bd = fpext {float} %b to {double}\n\
         \x20 %p = fmul {double} %ad, %bd\n\
         \x20 %q = fpext {float} %c to {double}\n\
         \x20 %s = fadd {double} %p, %q\n\
         \x20 %v = fsub {double} %s, %p\n\
         \x20 %sv = fsub {double} %s, %v\n\
         \x20 %ep = fsub {double} %p, %sv\n\
         \x20 %eq = fsub {double} %q, %v\n\
         \x20 %e = fadd {double} %ep, %eq\n\
         \x20 %inexact = fcmp one {double} %e, zeroinitializer\n\
         \x20 %se = fmul {double} %s, %e\n\
         \x20 %over = fcmp olt {double} %se, zeroinitializer\n\
         \x20 %sb = bitcast {double} %s to {int}\n\
         \x20 %down = zext {over} %over to {int}\n\
         \x20 %toward = sub {int} %sb, %down\n\
         \x20 %odd = or {int} %toward, {one}\n\
         \x20 %rb = select {over} %inexact, {int} %odd, {int} %sb\n\
         \x20 %r = bitcast {int} %rb to {double}\n\
         \x20 %f = fptrunc {double} %r to {float}\n\
         \x20 ret {float} %f\n\
         }}\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each function's body, as the library's text spells it.
    fn bodies() -> Vec<(String, String)> {
        let mut out = Vec::new();
        let mut lines = HOST_MATH_IR.lines();
        while let Some(line) = lines.next() {
            let Some(rest) = line.strip_prefix("define ") else {
                continue;
            };
            let name = rest
                .split('@')
                .nth(1)
                .and_then(|tail| tail.split('(').next())
                .unwrap_or_default()
                .to_string();
            let body: Vec<_> = lines.by_ref().take_while(|l| *l != "}").collect();
            out.push((name, body.join("\n")));
        }
        out
    }

    /// A branch in a function would keep an elementwise loop that calls it from running in
    /// SIMD lanes; a call into anything but an intrinsic would bring the platform's bits back.
    #[test]
    fn every_function_is_branch_free_and_self_contained() {
        let bodies = bodies();
        let names: Vec<_> = SYMBOLS
            .iter()
            .flat_map(|(_, narrow, double)| [*narrow, *double])
            .collect();
        assert_eq!(bodies.len(), names.len(), "one definition per symbol");
        for (name, body) in &bodies {
            assert!(names.contains(&name.as_str()), "`{name}` is not a symbol");
            assert!(
                !body.contains("br i1") && !body.contains("switch "),
                "`{name}` branches on its data"
            );
            for call in body.lines().filter(|line| line.contains("call ")) {
                assert!(call.contains("@llvm."), "`{name}` calls out: {call}");
            }
        }
    }

    #[test]
    fn intrinsics_and_c_functions_name_their_width() {
        assert_eq!(library_function("llvm.exp.f32"), Some(("exp", false)));
        assert_eq!(library_function("llvm.pow.f64"), Some(("pow", true)));
        assert_eq!(library_function("erff"), Some(("erf", false)));
        assert_eq!(library_function("tanh"), Some(("tanh", true)));
        assert_eq!(library_function("llvm.cos.v8f32"), Some(("cos", true)));
        assert_eq!(library_function("expm1"), None);
        assert_eq!(library_function("llvm.sqrt.f32"), None);
        assert_eq!(library_function("logf2"), None);
    }

    #[test]
    fn a_vector_intrinsic_is_refused_rather_than_left_to_the_platform() {
        let context = Context::create();
        let module = context
            .create_module_from_ir(
                inkwell::memory_buffer::MemoryBuffer::create_from_memory_range_copy(
                    b"declare <8 x float> @llvm.exp.v8f32(<8 x float>)\n\
                  define <8 x float> @f(<8 x float> %x) {\n\
                    %y = call <8 x float> @llvm.exp.v8f32(<8 x float> %x)\n\
                    ret <8 x float> %y\n\
                  }\n\0",
                    "vector",
                ),
            )
            .expect("the module parses");
        assert!(route_library_calls(&module).is_err());
    }

    #[test]
    fn a_scalar_call_is_routed_to_the_library() {
        let context = Context::create();
        let module = context
            .create_module_from_ir(
                inkwell::memory_buffer::MemoryBuffer::create_from_memory_range_copy(
                    b"declare float @llvm.exp.f32(float)\n\
                  declare double @erf(double)\n\
                  define float @f(float %x, double %d) {\n\
                    %y = call float @llvm.exp.f32(float %x)\n\
                    %e = call double @erf(double %d)\n\
                    ret float %y\n\
                  }\n\0",
                    "scalar",
                ),
            )
            .expect("the module parses");
        route_library_calls(&module).expect("both calls have a library form");
        let ir = module.print_to_string().to_string();
        assert!(ir.contains("@__neuro_exp_f32(float %x)"), "{ir}");
        assert!(ir.contains("@__neuro_erf_f64(double %d)"), "{ir}");
        assert!(!ir.contains("llvm.exp") && !ir.contains("@erf("), "{ir}");
    }

    #[test]
    fn only_f32_multiply_adds_are_expanded() {
        assert_eq!(fma_lanes("llvm.fma.f32"), Some(None));
        assert_eq!(fma_lanes("llvm.fma.v4f32"), Some(Some(4)));
        assert_eq!(fma_lanes("llvm.fma.f64"), None);
        assert_eq!(fma_lanes("llvm.fma.v2f64"), None);
        assert_eq!(fma_lanes("llvm.fmuladd.f32"), None);
    }

    #[test]
    fn the_exact_multiply_add_replaces_scalar_and_vector_calls() {
        let context = Context::create();
        let module = context
            .create_module_from_ir(
                inkwell::memory_buffer::MemoryBuffer::create_from_memory_range_copy(
                    b"declare float @llvm.fma.f32(float, float, float)\n\
                  declare <4 x float> @llvm.fma.v4f32(<4 x float>, <4 x float>, <4 x float>)\n\
                  declare double @llvm.fma.f64(double, double, double)\n\
                  define float @f(float %x, <4 x float> %v, double %d) {\n\
                    %y = call float @llvm.fma.f32(float %x, float %x, float %x)\n\
                    %w = call <4 x float> @llvm.fma.v4f32(<4 x float> %v, <4 x float> %v, <4 x float> %v)\n\
                    %e = call double @llvm.fma.f64(double %d, double %d, double %d)\n\
                    ret float %y\n\
                  }\n\0",
                    "fma",
                ),
            )
            .expect("the module parses");
        let generic = crate::TargetCpu::parse("generic").expect("generic is a CPU");
        expand_fused_multiply_add(&context, &module, &generic).expect("the calls expand");
        module.verify().expect("the expanded module verifies");
        let ir = module.print_to_string().to_string();
        if generic.has_fma() {
            assert!(ir.contains("@llvm.fma.f32"), "{ir}");
            return;
        }
        assert!(
            !ir.contains("llvm.fma.f32") && !ir.contains("llvm.fma.v4f32"),
            "{ir}"
        );
        assert!(
            ir.contains("@__neuro_fma_f32(") && ir.contains("@__neuro_fma_v4f32("),
            "{ir}"
        );
        assert!(
            ir.contains("@llvm.fma.f64"),
            "the f64 step stays the library's: {ir}"
        );
    }
}
