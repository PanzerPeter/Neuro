use super::{function_body, lower, operation, outlined_operation};
use crate::{LoweringError, lower_program};

use neuro_hir::{AxisNames, HirExprKind, HirMathOp, HirProgram, HirStmt, HirType};

/// The node one math call lowers to: its function, its arguments' types, and its own type.
fn math_of(src: &str, binding: &str) -> (HirMathOp, Vec<HirType>, HirType) {
    let program = lower(src);
    let init = operation(&program, binding);
    let HirExprKind::Math { op, args, .. } = &init.kind else {
        panic!("'{binding}' should lower to math, got {:?}", init.kind);
    };
    (
        *op,
        args.iter().map(|arg| arg.ty.clone()).collect(),
        init.ty.clone(),
    )
}

#[test]
fn a_scalar_receiver_lowers_to_math_of_its_own_type() {
    let src = r#"
func main() -> i32 {
    val x: f64 = 2.0
    val y = x.exp()
    return 0
}
"#;
    assert_eq!(math_of(src, "y"), (HirMathOp::Exp, vec![], HirType::F64));
}

#[test]
fn each_new_function_names_its_op_and_clamp_types_both_bounds_as_the_element() {
    for (call, op) in [
        ("x.sin()", HirMathOp::Sin),
        ("x.cos()", HirMathOp::Cos),
        ("x.erf()", HirMathOp::Erf),
    ] {
        let src = format!(
            "func main() -> i32 {{\n    val x: f32 = 0.5\n    val y = {call}\n    return 0\n}}\n"
        );
        assert_eq!(math_of(&src, "y"), (op, vec![], HirType::F32), "{call}");
    }
    let src = r#"
func main() -> i32 {
    val x: f64 = 2.0
    val y = x.clamp(0.0, 1.0)
    return 0
}
"#;
    assert_eq!(
        math_of(src, "y"),
        (
            HirMathOp::Clamp,
            vec![HirType::F64, HirType::F64],
            HirType::F64
        )
    );
}

#[test]
fn a_tensor_pow_keeps_the_shape_and_types_its_exponent_as_the_element() {
    let src = r#"
func main() -> i32 {
    val t: Tensor<f32, [rows: 2]> = Tensor::<f32, [2]>::ones()
    val p = t.pow(2.0)
    return 0
}
"#;
    let tensor = HirType::Tensor {
        element: Box::new(HirType::F32),
        shape: vec![Some(2)],
        names: AxisNames(vec![Some("rows".to_string())]),
    };
    assert_eq!(
        math_of(src, "p"),
        (HirMathOp::Pow, vec![HirType::F32], tensor)
    );
}

/// The function of each top-level binding of the derivative that is math, in order, through
/// the outlined operation each binding calls. The derivative binds every value it computes,
/// so this is every math node it emits.
fn math_ops(program: &HirProgram) -> Vec<HirMathOp> {
    function_body(program, "__loss__rev")
        .iter()
        .filter_map(|stmt| match stmt {
            HirStmt::VarDecl {
                init: Some(init), ..
            } => match &outlined_operation(program, init).kind {
                HirExprKind::Math { op, .. } => Some(*op),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

#[test]
fn abs_differentiates_through_sign_and_pow_through_a_lowered_power() {
    let program = lower(
        r#"
@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val a = w.abs()
    val p = w.pow(3.0)
    return Tensor::scalar(a.sum() + p.sum())
}
"#,
    );
    let ops = math_ops(&program);
    // The forward replay, then the reverse pass's own: one `sign` and one `x^(p - 1)`.
    assert_eq!(
        ops,
        [
            HirMathOp::Abs,
            HirMathOp::Pow,
            HirMathOp::Pow,
            HirMathOp::Sign
        ]
    );
}

#[test]
fn exp_and_tanh_read_their_own_value_instead_of_recomputing_it() {
    let program = lower(
        r#"
@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val e = w.exp()
    val t = w.tanh()
    return Tensor::scalar(e.sum() + t.sum())
}
"#,
    );
    assert_eq!(math_ops(&program), [HirMathOp::Exp, HirMathOp::Tanh]);
}

#[test]
fn sin_cos_erf_and_clamp_differentiate_through_their_own_rules() {
    let program = lower(
        r#"
@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val s = w.sin()
    val c = w.cos()
    val e = w.erf()
    val k = w.clamp(-0.5f32, 0.5f32)
    return Tensor::scalar(s.sum() + c.sum() + e.sum() + k.sum())
}
"#,
    );
    // The forward replay, then the reverse pass's: `cos` for `sin`, `sin` for `cos`, the
    // bell `exp(-x^2)` for `erf`, and `sign(|y - x|)` for `clamp`.
    assert_eq!(
        math_ops(&program),
        [
            HirMathOp::Sin,
            HirMathOp::Cos,
            HirMathOp::Erf,
            HirMathOp::Clamp,
            HirMathOp::Abs,
            HirMathOp::Sign,
            HirMathOp::Exp,
            HirMathOp::Sin,
            HirMathOp::Cos
        ]
    );
}

#[test]
fn half_precision_math_is_refused_at_the_call() {
    let src = r#"
@grad(wrt: [w])
func loss(w: &mut Tensor<f32, [2]>, h: &Tensor<bf16, [2]>) -> Tensor<f32, []> {
    val r = h.sqrt()
    return Tensor::scalar(w.sum())
}
"#;
    let ast = syntax_parsing::parse(src).expect("source should parse");
    let error = lower_program(&ast).expect_err("half precision has no derivative");
    let LoweringError::NotDifferentiable { span, .. } = error else {
        panic!("expected NotDifferentiable, got {error:?}");
    };
    assert_eq!(span.start, src.find("h.sqrt()").expect("call in source"));
}
