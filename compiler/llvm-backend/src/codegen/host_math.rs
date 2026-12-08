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
}
