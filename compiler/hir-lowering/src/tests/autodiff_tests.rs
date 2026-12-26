// Reverse-mode derivative generation for `@grad` functions.
//
// These pin the shape of what the transform emits. Whether the numbers it computes are
// right is `tools/grad_differential.py`'s job, against finite differences of compiled code.

use super::{function_names, lower};
use crate::{LoweringError, lower_program};
use neuro_hir::{HirExprKind, HirItem, HirProgram, HirStmt, HirType};

const WEIGHTED_LOSS: &str = r#"
@grad
func loss(w: &mut Tensor<f32, [2, 3]>, b: &mut Tensor<f32, [3]>, scale: f32) -> Tensor<f32, []> {
    val shifted = w + b
    val total = shifted.sum()
    return Tensor::scalar(total * scale)
}
"#;

fn item_struct<'a>(program: &'a HirProgram, name: &str) -> &'a neuro_hir::HirStruct {
    program
        .items
        .iter()
        .find_map(|item| match item {
            HirItem::Struct(s) if s.name == name => Some(s),
            _ => None,
        })
        .unwrap_or_else(|| panic!("struct '{name}' not found"))
}

fn item_function<'a>(program: &'a HirProgram, name: &str) -> &'a neuro_hir::HirFunction {
    program
        .items
        .iter()
        .find_map(|item| match item {
            HirItem::Function(f) if f.name == name => Some(f),
            _ => None,
        })
        .unwrap_or_else(|| panic!("function '{name}' not found"))
}

fn tensor(extents: &[usize]) -> HirType {
    HirType::Tensor {
        element: Box::new(HirType::F32),
        shape: neuro_hir::static_shape(extents),
        names: neuro_hir::AxisNames::default(),
    }
}

fn lowering_error(src: &str) -> LoweringError {
    let ast = syntax_parsing::parse(src).expect("source should parse");
    lower_program(&ast).expect_err("the transform should refuse this body")
}

#[test]
fn the_bundle_holds_one_owned_gradient_per_tensor_parameter() {
    let program = lower(WEIGHTED_LOSS);
    let bundle = item_struct(&program, "GradsOf_loss");
    let fields: Vec<_> = bundle
        .fields
        .iter()
        .map(|field| (field.name.as_str(), field.ty.clone()))
        .collect();
    // `scale` is a constant: a scalar parameter is never differentiated.
    assert_eq!(fields, vec![("w", tensor(&[2, 3])), ("b", tensor(&[3]))]);
}

#[test]
fn the_derivative_takes_the_primal_parameters_and_returns_loss_and_bundle() {
    let program = lower(WEIGHTED_LOSS);
    let primal = item_function(&program, "loss");
    let reverse = item_function(&program, "__loss__rev");
    assert_eq!(reverse.params, primal.params);
    assert_eq!(
        reverse.return_type,
        HirType::Tuple(vec![
            tensor(&[]),
            HirType::Struct("GradsOf_loss".to_string())
        ])
    );
    assert!(matches!(
        reverse.body.last(),
        Some(HirStmt::Return {
            value: Some(value),
            ..
        }) if matches!(value.kind, HirExprKind::TupleLiteral { .. })
    ));
}

#[test]
fn the_primal_survives_and_only_grad_functions_gain_a_derivative() {
    let program = lower(&format!(
        "{WEIGHTED_LOSS}\nfunc plain(x: f32) -> f32 {{\n    return x * 2.0\n}}\n"
    ));
    let names = function_names(&program);
    assert!(names.contains(&"loss".to_string()));
    assert!(names.contains(&"__loss__rev".to_string()));
    assert!(!names.iter().any(|name| name == "__plain__rev"));
}

#[test]
fn a_parameter_the_loss_never_reads_gets_a_zero_gradient() {
    let program = lower(
        r#"
@grad
func loss(w: &mut Tensor<f32, [2]>, unused: &mut Tensor<f32, [4]>) -> Tensor<f32, []> {
    return Tensor::scalar(w.sum())
}
"#,
    );
    let reverse = item_function(&program, "__loss__rev");
    let zero_fill = reverse.body.iter().any(|stmt| {
        matches!(stmt, HirStmt::VarDecl { ty, init: Some(init), .. }
            if *ty == tensor(&[4]) && matches!(init.kind, HirExprKind::TensorFill { .. }))
    });
    assert!(
        zero_fill,
        "the unread parameter's gradient should be a zero fill"
    );
}

/// Whether `expr` calls a function, a tensor operation's outlined one aside.
fn calls_in(expr: &neuro_hir::HirExpr) -> bool {
    match &expr.kind {
        HirExprKind::Call { callee, args } => match &callee.kind {
            HirExprKind::Variable(name) if name.starts_with("__tensor_op_") => {
                args.iter().any(calls_in)
            }
            _ => true,
        },
        HirExprKind::TensorIndex { object, .. } => calls_in(object),
        HirExprKind::Binary { left, right, .. } => calls_in(left) || calls_in(right),
        HirExprKind::Unary { operand, .. } | HirExprKind::Reference { operand, .. } => {
            calls_in(operand)
        }
        _ => false,
    }
}

/// The names of the generated callee functions `body` calls.
fn chained_calls(body: &[HirStmt]) -> Vec<String> {
    fn walk(expr: &neuro_hir::HirExpr, out: &mut Vec<String>) {
        if let HirExprKind::Call { callee, args } = &expr.kind {
            if let HirExprKind::Variable(name) = &callee.kind
                && name.starts_with("__ad_")
            {
                out.push(name.clone());
            }
            args.iter().for_each(|arg| walk(arg, out));
        }
    }
    let mut names = Vec::new();
    for stmt in all_stmts(body) {
        match stmt {
            HirStmt::VarDecl {
                init: Some(init), ..
            } => walk(init, &mut names),
            HirStmt::Assign { value, .. } => walk(value, &mut names),
            _ => {}
        }
    }
    names
}

#[test]
fn a_call_is_chained_to_one_derivative_per_callee() {
    // The callee is declared after the caller: derivatives are built once every function
    // is lowered.
    let program = lower(
        r#"
@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val total = w.sum()
    return Tensor::scalar(scaled(total) + scaled(w[0]))
}

func scaled(x: f32) -> f32 {
    val y = x * 2.0
    return y
}
"#,
    );
    let reverse = item_function(&program, "__loss__rev");
    let mut called = chained_calls(&reverse.body);
    called.sort();
    called.dedup();
    // Both call sites share one forward function and one reverse function of `scaled`.
    let generated: Vec<String> = function_names(&program)
        .into_iter()
        .filter(|name| name.starts_with("__ad_"))
        .collect();
    assert_eq!(called.len(), 2, "{called:?}");
    assert_eq!(generated.len(), 2, "{generated:?}");
    assert!(called.iter().all(|name| generated.contains(name)));
}

#[test]
fn a_recursive_call_is_chained_to_its_own_derivative() {
    let program = lower(
        r#"
func halve(x: f32, n: i32) -> f32 {
    if n > 0 { return halve(x * 0.5, n - 1) }
    return x
}

@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    return Tensor::scalar(halve(w.sum(), 3))
}
"#,
    );
    let reverse = item_function(&program, "__loss__rev");
    let rev = chained_calls(&reverse.body)
        .into_iter()
        .find(|name| name.starts_with("__ad_rev"))
        .expect("the derivative calls the callee's reverse function");
    // The callee's reverse function calls itself at the recursive call.
    let callee = item_function(&program, &rev);
    assert!(chained_calls(&callee.body).contains(&rev));
}

/// The callee's forward pass runs in the forward function alone: what the reverse function
/// reads of it travels in a record, and a callee it reads nothing of has none.
#[test]
fn a_callee_that_keeps_nothing_has_no_record() {
    let program = lower(
        r#"
func scaled(x: f32) -> f32 { x * 2.0 }
func curved(x: f32) -> f32 {
    val y = x.sin()
    y * y
}

@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    Tensor::scalar(scaled(w[0]) + curved(w[1]))
}
"#,
    );
    let records = program
        .items
        .iter()
        .filter(|item| {
            matches!(item, neuro_hir::HirItem::Struct(s) if s.name.starts_with("__ad_record"))
        })
        .count();
    assert_eq!(records, 1, "only `curved` has something to keep");
}

/// A loop keeps the accumulator and nothing else: the counter is the iteration's number, and
/// an element at the counter or at a fixed position is read again from the parameter.
#[test]
fn a_loop_keeps_no_counter_and_no_element_it_can_read_again() {
    let folds = [
        "for i in 0..3 { a = a * w[i] + w[1] }",
        "a = w.reduce(1.0f32, |acc: f32, x: f32| -> f32 { acc * x + w[1] })",
    ];
    for fold in folds {
        let program = lower(&format!(
            "@grad\nfunc loss(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {{\n    \
             mut a = 1.0f32\n    {fold}\n    Tensor::scalar(a)\n}}\n"
        ));
        let records: Vec<HirType> = all_stmts(&item_function(&program, "__loss__rev").body)
            .into_iter()
            .filter_map(|stmt| match stmt {
                HirStmt::VarDecl {
                    ty: HirType::Collection { args, .. },
                    ..
                } => args.first().cloned(),
                _ => None,
            })
            .collect();
        assert_eq!(records, [HirType::Tuple(vec![HirType::F32])], "{fold}");
    }
}

/// Under `order: 2` a call with two active inputs is one reverse call returning both
/// adjoints, not one sweep per input.
#[test]
fn an_order_two_call_is_swept_once_for_all_its_inputs() {
    let program = lower(
        r#"
func mix(a: f32, b: f32) -> f32 { a * a * b }

@grad(order: 2)
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    Tensor::scalar(mix(w[0], w[1]))
}
"#,
    );
    let reverse = item_function(&program, "__loss__rev");
    let called = chained_calls(&reverse.body);
    let sweeps = called.iter().filter(|name| !name.starts_with("__ad_fwd"));
    assert_eq!(sweeps.count(), 1, "{called:?}");
}

#[test]
fn a_callee_writing_through_its_mut_parameter_is_refused_there() {
    refusal_at(
        r#"
func doubled_sum(x: &mut Tensor<f32, [2]>) -> f32 {
    x *= 2.0
    return x.sum()
}

@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    return Tensor::scalar(doubled_sum(w))
}
"#,
        "x *= 2.0",
    );
}

/// Every statement of `body`, nested blocks included, in source order.
fn all_stmts(body: &[HirStmt]) -> Vec<&HirStmt> {
    let mut found = Vec::new();
    for stmt in body {
        found.push(stmt);
        match stmt {
            HirStmt::If {
                then_block,
                else_block,
                ..
            } => {
                found.extend(all_stmts(then_block));
                found.extend(all_stmts(else_block.as_deref().unwrap_or_default()));
            }
            HirStmt::While { body, .. } => found.extend(all_stmts(body)),
            HirStmt::Expr(expr) => match &expr.kind {
                HirExprKind::Loop { body, .. } => found.extend(all_stmts(body)),
                HirExprKind::Match { arms, .. } => {
                    for arm in arms {
                        if let HirExprKind::Block { stmts, .. } = &arm.body.kind {
                            found.extend(all_stmts(stmts));
                        }
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }
    found
}

fn refusal_at(src: &str, needle: &str) {
    let error = lowering_error(src);
    let LoweringError::NotDifferentiable { span, .. } = error else {
        panic!("expected NotDifferentiable, got {error:?}");
    };
    assert_eq!(span.start, src.find(needle).expect("construct in source"));
}

const LOOPED_LOSS: &str = r#"
@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut acc = w * 1.0
    mut step = 0
    while step < 3 {
        acc = &acc * w
        step += 1
    }
    return Tensor::scalar(acc.sum())
}
"#;

#[test]
fn a_while_loop_is_counted_forward_and_undone_iteration_by_iteration() {
    let program = lower(LOOPED_LOSS);
    let reverse = item_function(&program, "__loss__rev");
    let stmts = all_stmts(&reverse.body);
    let forward_loops = stmts
        .iter()
        .filter(
            |stmt| matches!(stmt, HirStmt::Expr(e) if matches!(e.kind, HirExprKind::Loop { .. })),
        )
        .count();
    let counted_loops = stmts
        .iter()
        .filter(|stmt| matches!(stmt, HirStmt::While { .. }))
        .count();
    // One forward loop and one backward walk over what it kept: no iteration is replayed.
    assert_eq!(forward_loops, 1);
    assert_eq!(counted_loops, 1);
}

#[test]
fn a_reassigned_binding_is_a_mutable_slot_of_the_derivative() {
    let program = lower(LOOPED_LOSS);
    let reverse = item_function(&program, "__loss__rev");
    let slot = reverse.body.iter().any(
        |stmt| matches!(stmt, HirStmt::VarDecl { mutable: true, ty, .. } if *ty == tensor(&[2])),
    );
    assert!(slot, "the carried tensor should live in a `mut` binding");
}

#[test]
fn a_branch_is_taken_again_in_the_reverse_pass() {
    let program = lower(
        r#"
@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val x = w[0]
    mut s = x * x
    if x > 0.0 {
        s = s * 3.0
    }
    return Tensor::scalar(s)
}
"#,
    );
    let reverse = item_function(&program, "__loss__rev");
    let branches = all_stmts(&reverse.body)
        .iter()
        .filter(|stmt| {
            matches!(
                stmt,
                HirStmt::If {
                    else_block: Some(_),
                    ..
                }
            )
        })
        .count();
    assert_eq!(branches, 2, "one forward branch and its reverse");
}

#[test]
fn an_inactive_branch_needs_no_reverse() {
    let program = lower(
        r#"
@grad
func loss(w: &mut Tensor<f32, [2]>, flag: bool) -> Tensor<f32, []> {
    mut k: f32 = 1.0
    if flag {
        k = 2.0
    }
    return Tensor::scalar(w.sum() * k)
}
"#,
    );
    let reverse = item_function(&program, "__loss__rev");
    let branches = all_stmts(&reverse.body)
        .iter()
        .filter(|stmt| matches!(stmt, HirStmt::If { .. }))
        .count();
    assert_eq!(
        branches, 1,
        "only the forward branch: nothing active leaves it"
    );
}

/// Every exit is a flag the generated loops and branches carry, so the derivative of a body
/// that leaves early leaves only where it returns its bundle.
#[test]
fn an_exit_of_a_loop_or_the_body_is_a_flag() {
    let program = lower(
        r#"
@grad
func loss(w: &mut Tensor<f32, [2]>, n: i32) -> Tensor<f32, []> {
    mut acc = w * 1.0
    mut i = 0
    loop {
        i += 1
        if i == n { continue }
        acc = &acc * w
        if acc.sum() > 100.0 { return Tensor::scalar(acc.sum()) }
        if i > 9 { break }
    }
    return Tensor::scalar(acc.sum() * 2.0)
}
"#,
    );
    let reverse = item_function(&program, "__loss__rev");
    let stmts = all_stmts(&reverse.body);
    let returns = stmts
        .iter()
        .filter(|stmt| matches!(stmt, HirStmt::Return { .. }))
        .count();
    assert!(returns <= 1, "{returns} returns");
    assert!(
        !stmts
            .iter()
            .any(|stmt| matches!(stmt, HirStmt::Continue { .. }))
    );
}

#[test]
fn a_for_over_a_range_is_the_counted_while_it_desugars_to() {
    let program = lower(
        r#"
@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut acc = w * 1.0
    for i in 0..2 {
        acc = &acc * w
    }
    return Tensor::scalar(acc.sum())
}
"#,
    );
    let reverse = item_function(&program, "__loss__rev");
    let stmts = all_stmts(&reverse.body);
    assert!(
        !stmts
            .iter()
            .any(|stmt| matches!(stmt, HirStmt::ForRange { .. })),
        "the derivative walks a range as a while, got {stmts:?}"
    );
    assert_eq!(
        stmts
            .iter()
            .filter(|stmt| matches!(stmt, HirStmt::While { .. }))
            .count(),
        1
    );
}

#[test]
fn a_for_over_a_collection_is_a_counted_loop_over_its_positions() {
    let program = lower(
        r#"
@grad
func loss(w: &mut Tensor<f32, [2]>, scales: [f32; 2]) -> Tensor<f32, []> {
    mut acc = w * 1.0
    for scale in scales {
        acc = &acc * scale
    }
    return Tensor::scalar(acc.sum())
}
"#,
    );
    let reverse = item_function(&program, "__loss__rev");
    assert!(
        !all_stmts(&reverse.body)
            .iter()
            .any(|stmt| matches!(stmt, HirStmt::ForEach { .. }))
    );
}

#[test]
fn an_assignment_to_a_parameter_is_refused() {
    refusal_at(
        r#"
@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    w *= 2.0
    return Tensor::scalar(w.sum())
}
"#,
        "w *= 2.0",
    );
}

#[test]
fn a_max_reduction_is_refused() {
    let error = lowering_error(
        r#"
@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    return Tensor::scalar(w.max())
}
"#,
    );
    assert!(
        matches!(error, LoweringError::NotDifferentiable { .. }),
        "got {error:?}"
    );
}

#[test]
fn a_slice_at_a_computed_position_is_refused_only_under_order_two() {
    let source = |order: &str| {
        format!(
            r#"
@grad{order}
func loss(w: &mut Tensor<f32, [2, 2]>, row: i64) -> Tensor<f32, []> {{
    val picked = w[row, ..]
    return Tensor::scalar(picked.sum())
}}
"#
        )
    };
    let _ = lower(&source(""));
    refusal_at(&source("(order: 2)"), "w[row, ..]");
}

#[test]
fn an_einsum_along_a_diagonal_is_refused_at_the_contraction() {
    refusal_at(
        r#"
@grad
func loss(w: &mut Tensor<f32, [2, 2]>) -> Tensor<f32, []> {
    val trace = einsum("ii->", w)
    return Tensor::scalar(trace)
}
"#,
        "einsum(",
    );
}

const TRAINING_STEP: &str = r#"
@grad
func loss(w: &mut Tensor<f32, [2, 3]>, b: &mut Tensor<f32, [3]>, scale: f32) -> Tensor<f32, []> {
    val shifted = w + b
    val total = shifted.sum()
    return Tensor::scalar(total * scale)
}

func main() -> i32 {
    mut w = Tensor::<f32, [2, 3]>::ones()
    mut b = Tensor::<f32, [3]>::ones()
    val l = loss(&mut w, &mut b, 2.0f32)
    l.backward()
    w -= 0.1f32 * w.grad()
    val evaluated = loss(&mut w, &mut b, 1.0f32)
    return 0
}
"#;

/// The name a callee lowers to, when `expr` is a call by name.
fn callee_name(expr: &neuro_hir::HirExpr) -> Option<&str> {
    match &expr.kind {
        HirExprKind::Call { callee, .. } => match &callee.kind {
            HirExprKind::Variable(name) => Some(name),
            _ => None,
        },
        _ => None,
    }
}

#[test]
fn a_backward_runs_the_derivative_where_the_call_ran() {
    let program = lower(TRAINING_STEP);
    let body = &item_function(&program, "main").body;
    let decls: Vec<(&str, Option<&str>)> = body
        .iter()
        .filter_map(|stmt| match stmt {
            HirStmt::VarDecl { name, init, .. } => {
                Some((name.as_str(), init.as_ref().and_then(callee_name)))
            }
            _ => None,
        })
        .collect();
    // The call a `.backward()` pairs with becomes the derivative, whose loss is unpacked
    // into the original binding; a call nothing backpropagates stays the primal.
    assert_eq!(
        decls[2..],
        [
            ("__backward_1", Some("__loss__rev")),
            ("l", None),
            ("evaluated", Some("loss")),
        ]
    );
}

#[test]
fn a_backward_moves_one_gradient_into_each_differentiated_argument() {
    let program = lower(TRAINING_STEP);
    let body = &item_function(&program, "main").body;
    let writes: Vec<String> = body
        .iter()
        .filter_map(|stmt| {
            let HirStmt::Expr(expr) = stmt else {
                return None;
            };
            let HirExprKind::Call { callee, args } = &expr.kind else {
                return None;
            };
            let HirExprKind::FieldAccess { field, .. } = &callee.kind else {
                return None;
            };
            let [gradient] = args.as_slice() else {
                return None;
            };
            let HirExprKind::FieldAccess { field: from, .. } = &gradient.kind else {
                return None;
            };
            Some(format!("{field}({from})"))
        })
        .collect();
    // `scale` is a plain number: nothing is written for it.
    assert_eq!(writes, ["__set_grad(w)", "__set_grad(b)"]);
}

const METHOD_LOSS: &str = r#"
struct Damping { factor: f32 }

struct Fit {
    y: Tensor<f32, [2]>,
    damping: Damping
}

impl Fit {
    @grad
    func loss(&self, w: &mut Tensor<f32, [2]>, scale: f32) -> Tensor<f32, []> {
        val damped = w * self.damping.factor
        val squares = &damped * &damped
        return Tensor::scalar(squares.sum() * scale + self.y.sum())
    }
}

func main() -> i32 {
    val fit = Fit { y: [1.0, 2.0], damping: Damping { factor: 0.5 } }
    mut w = Tensor::<f32, [2]>::ones()
    val l = fit.loss(&mut w, 2.0f32)
    l.backward()
    return 0
}
"#;

fn inherent_method<'a>(
    program: &'a HirProgram,
    type_name: &str,
    name: &str,
) -> &'a neuro_hir::HirMethod {
    program
        .items
        .iter()
        .find_map(|item| match item {
            HirItem::Impl(block) if block.type_name == type_name => {
                block.methods.iter().find(|method| method.name == name)
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("method '{type_name}.{name}' not found"))
}

/// A method's derivative is a method of the same type, so it takes the receiver the way
/// the primal does; its bundle is named for the `Type__method` key.
#[test]
fn a_grad_method_gains_a_derivative_method_beside_it() {
    let program = lower(METHOD_LOSS);
    let primal = inherent_method(&program, "Fit", "loss");
    let reverse = inherent_method(&program, "Fit", "__loss__rev");
    assert_eq!(reverse.self_param, primal.self_param);
    assert_eq!(reverse.params, primal.params);
    assert_eq!(
        reverse.return_type,
        HirType::Tuple(vec![
            tensor(&[]),
            HirType::Struct("GradsOf_Fit__loss".to_string())
        ])
    );
    let bundle = item_struct(&program, "GradsOf_Fit__loss");
    let fields: Vec<_> = bundle
        .fields
        .iter()
        .map(|field| field.name.as_str())
        .collect();
    assert_eq!(fields, ["w"]);
}

/// The receiver is a constant: a number field is read by value, and a tensor field, which
/// the primal can only read in place, is copied into a binding of the derivative's own.
#[test]
fn a_constant_receivers_fields_are_read_into_the_derivative() {
    let program = lower(METHOD_LOSS);
    let reverse = inherent_method(&program, "Fit", "__loss__rev");
    let reads: Vec<String> = reverse
        .body
        .iter()
        .filter_map(|stmt| match stmt {
            HirStmt::VarDecl {
                init: Some(init), ..
            } => match &init.kind {
                HirExprKind::FieldAccess { field, .. } => Some(field.clone()),
                HirExprKind::Reference { operand, .. } => match &operand.kind {
                    HirExprKind::FieldAccess { field, .. } => Some(format!("&{field}")),
                    _ => None,
                },
                HirExprKind::Call { callee, .. } => match &callee.kind {
                    HirExprKind::FieldAccess { object, field } => match &object.kind {
                        HirExprKind::FieldAccess { field: of, .. } => Some(format!("{of}.{field}")),
                        _ => None,
                    },
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        })
        .collect();
    // A tensor field is borrowed, never copied.
    assert_eq!(reads, ["factor", "&y"]);
}

#[test]
fn a_backward_on_a_method_call_runs_the_derivative_method() {
    let program = lower(METHOD_LOSS);
    let body = &item_function(&program, "main").body;
    let reverse = body
        .iter()
        .find_map(|stmt| match stmt {
            HirStmt::VarDecl {
                name,
                init: Some(init),
                ..
            } if name == "__backward_1" => match &init.kind {
                HirExprKind::Call { callee, .. } => match &callee.kind {
                    HirExprKind::FieldAccess { object, field } => {
                        Some((object.ty.clone(), field.clone()))
                    }
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        })
        .expect("the paired call becomes a call of the derivative method");
    assert_eq!(
        reverse,
        (
            HirType::Struct("Fit".to_string()),
            "__loss__rev".to_string()
        )
    );
}

/// A slot holds a value it owns, and a collection has none the derivative could start from.
#[test]
fn a_collection_carried_out_of_a_branch_is_refused() {
    let error = lowering_error(
        r#"
struct Named { a: Vec<f32>, b: Vec<f32>, label: string }

impl Named {
    @grad
    func loss(&self, w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
        val label = &self.label
        val held = if label.len() > 2 { &self.a } else { &self.b }
        return Tensor::scalar(w.sum() * held[0])
    }
}
"#,
    );
    assert!(
        matches!(error, LoweringError::NotDifferentiable { ref construct, .. } if construct.contains("carried out")),
        "got {error:?}"
    );
}

/// Whether any binding of `body` is initialized by a call other than a generated callee
/// function: what chaining or inlining a function value must leave none of.
fn runs_a_function_value(body: &[HirStmt]) -> bool {
    all_stmts(body).into_iter().any(|stmt| {
        matches!(stmt, HirStmt::VarDecl { init: Some(init), .. }
            if calls_in(init) && chained_calls(std::slice::from_ref(stmt)).is_empty())
    })
}

#[test]
fn a_call_through_a_closure_or_a_composition_is_resolved() {
    let program = lower(
        r#"
func square(x: f32) -> f32 { x * x }
func cube(x: f32) -> f32 { x * x * x }
func apply(f: (f32) -> f32, x: f32) -> f32 { f(x) }

@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val s = w[1] * 2.0
    val scaled = |x: f32| -> f32 { x * s }
    val both = square >> cube
    val piped = w[0] |> |v: f32| -> f32 { v * 3.0 }
    return Tensor::scalar(scaled(w[0]) + both(w[1]) + apply(scaled, w[1]) + piped)
}
"#,
    );
    let reverse = item_function(&program, "__loss__rev");
    assert!(
        !runs_a_function_value(&reverse.body),
        "the derivative should chain or inline every target, not call it"
    );
}

/// A `.map` and a `.zip` stay one traversal each in the forward pass, and are one loop in the
/// reverse pass calling the function's joint function once per element, however many inputs
/// it has. A `.reduce` is a loop in both, so its size in elements shows nowhere.
#[test]
fn a_traversal_is_undone_by_one_call_per_element() {
    let program = lower(
        r#"
@grad
func loss(w: &mut Tensor<f32, [40, 40]>, k: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val squares = w.map(|x: f32| -> f32 { x * x * k[0] })
    val products = w.zip(squares, |a: f32, b: f32| -> f32 { a * b * k[1] })
    return Tensor::scalar(products.reduce(0.0f32, |acc: f32, x: f32| -> f32 { acc + x }))
}
"#,
    );
    let reverse = item_function(&program, "__loss__rev");
    let rendered = format!("{:?}", reverse.body);
    let traversals = rendered.matches("Closure { name: \"__ad_lambda").count();
    assert_eq!(traversals, 2, "{rendered}");
    let joint = rendered.matches("Variable(\"__ad_joint").count();
    assert_eq!(joint, 2, "{rendered}");
    let counted = reverse
        .body
        .iter()
        .filter(|stmt| matches!(stmt, HirStmt::ForRange { .. }))
        .count();
    assert_eq!(counted, 2, "{rendered}");
}

#[test]
fn a_function_value_chosen_at_run_time_is_refused_at_the_choice() {
    refusal_at(
        r#"
func square(x: f32) -> f32 { x * x }
func cube(x: f32) -> f32 { x * x * x }

@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val f = if w[0] > 1.0 { square >> cube } else { cube >> square }
    return Tensor::scalar(f(w[1]))
}
"#,
        "if w[0] > 1.0",
    );
}

const PASSED_FUNCTIONS: &str = r#"
func square(x: f32) -> f32 { x * x }
func cube(x: f32) -> f32 { x * x * x }

@grad
func shaped(w: &mut Tensor<f32, [2]>, f: (f32) -> f32) -> Tensor<f32, []> {
    return Tensor::scalar(f(w[0]) + f(w[1]))
}

func main() -> i32 {
    mut w: Tensor<f32, [2]> = [1.0, 2.0]
    val k = 3.0f32
    val a = shaped(&mut w, |x: f32| -> f32 { x * k })
    a.backward()
    val composed = square >> cube
    val b = shaped(&mut w, composed)
    b.backward()
    val c = shaped(&mut w, composed)
    c.backward()
    return 0
}
"#;

#[test]
fn a_function_parameter_is_derived_once_per_target_passed_to_it() {
    let program = lower(PASSED_FUNCTIONS);
    let derivatives: Vec<String> = function_names(&program)
        .into_iter()
        .filter(|name| name.ends_with("__rev"))
        .collect();
    // Nothing derives `shaped` on its own: only a call site knows what `f` calls. The
    // composition passed twice is one derivative.
    assert_eq!(
        derivatives,
        ["__shaped__with0__rev", "__shaped__with1__rev"]
    );
    // The closure's capture `k` is one more parameter, which the call site passes.
    let captured = item_function(&program, "__shaped__with0__rev");
    let extra: Vec<&HirType> = captured.params[2..].iter().map(|p| &p.ty).collect();
    assert_eq!(extra, [&HirType::F32]);
    assert!(!runs_a_function_value(&captured.body));
}

#[test]
fn a_function_parameter_forwarded_into_a_grad_call_is_refused_there() {
    refusal_at(
        r#"
@grad
func shaped(w: &mut Tensor<f32, [2]>, f: (f32) -> f32) -> Tensor<f32, []> {
    return Tensor::scalar(f(w[0]))
}

func outer(g: (f32) -> f32) -> f32 {
    mut w: Tensor<f32, [2]> = [2.0, 3.0]
    val a = shaped(&mut w, g)
    a.backward()
    return w.grad()[0]
}
"#,
        "g)",
    );
}

const SELECTED: &str = r#"
struct Layer { export w: Tensor<f32, [2]> }

struct Net {
    export layer: Layer,
    export heads: [Tensor<f32, [2]>; 2]
}

impl Net {
    @grad(wrt: [self.layer.w, self.heads[1], k])
    func loss(&mut self, k: &mut Tensor<f32, [2]>, frozen: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
        val w = self.layer.w.clone()
        val p = w * k
        return Tensor::scalar(p.sum() + self.heads[1].sum() + frozen.sum())
    }
}

func main() -> i32 {
    mut net = Net { layer: Layer { w: [1.0, 2.0] }, heads: [[1.0, 1.0], [3.0, 4.0]] }
    mut k: Tensor<f32, [2]> = [1.0, 2.0]
    mut frozen: Tensor<f32, [2]> = [1.0, 2.0]
    val l = net.loss(&mut k, &mut frozen)
    l.backward()
    return 0
}
"#;

/// A place as the program would spell it, `net.heads[1]`, looking through `&mut`.
fn place_text(expr: &neuro_hir::HirExpr) -> String {
    match &expr.kind {
        HirExprKind::Variable(name) => name.clone(),
        HirExprKind::FieldAccess { object, field } => format!("{}.{field}", place_text(object)),
        HirExprKind::Index { object, index } => {
            format!("{}[{}]", place_text(object), place_text(index))
        }
        HirExprKind::Reference { operand, .. } => place_text(operand),
        HirExprKind::Literal(shared_types::Literal::Integer(value, _)) => value.to_string(),
        other => format!("{other:?}"),
    }
}

/// Every `target.__set_grad(bundle.field)` in `body`, as `target <- field`.
fn slot_writes(body: &[HirStmt]) -> Vec<String> {
    body.iter()
        .filter_map(|stmt| {
            let HirStmt::Expr(expr) = stmt else {
                return None;
            };
            let HirExprKind::Call { callee, args } = &expr.kind else {
                return None;
            };
            let HirExprKind::FieldAccess { object, field } = &callee.kind else {
                return None;
            };
            let [gradient] = args.as_slice() else {
                return None;
            };
            let HirExprKind::FieldAccess { field: from, .. } = &gradient.kind else {
                return None;
            };
            (field == "__set_grad").then(|| format!("{} <- {from}", place_text(object)))
        })
        .collect()
}

#[test]
fn wrt_puts_only_what_it_lists_in_the_bundle() {
    let program = lower(SELECTED);
    let bundle = item_struct(&program, "GradsOf_Net__loss");
    let fields: Vec<_> = bundle
        .fields
        .iter()
        .map(|field| (field.name.as_str(), field.ty.clone()))
        .collect();
    // `frozen` is a `&mut` tensor `wrt:` leaves out, so it is a constant. A field path's
    // gradient is named after its steps, which no declared name can spell.
    assert_eq!(
        fields,
        vec![
            ("k", tensor(&[2])),
            ("self__layer__w", tensor(&[2])),
            ("self__heads__1", tensor(&[2])),
        ]
    );
}

#[test]
fn a_backward_writes_a_field_paths_gradient_into_the_receivers_field() {
    let program = lower(SELECTED);
    let body = &item_function(&program, "main").body;
    assert_eq!(
        slot_writes(body),
        [
            "k <- k",
            "net.layer.w <- self__layer__w",
            "net.heads[1] <- self__heads__1",
        ]
    );
}

/// A listed element read at a run-time position is found by comparing the position, so its
/// gradient is not lost to a plain read of the array.
#[test]
fn a_listed_array_element_at_a_computed_position_is_a_branch() {
    let program = lower(
        r#"
struct Net { export heads: [Tensor<f32, [2]>; 2] }

impl Net {
    @grad(wrt: [self.heads[0]])
    func loss(&mut self, at: i32) -> Tensor<f32, []> {
        return Tensor::scalar(self.heads[at].sum())
    }
}
"#,
    );
    let bodies = program.items.iter().filter_map(|item| match item {
        HirItem::Impl(block) => block.methods.iter().find(|m| m.name.ends_with("rev")),
        _ => None,
    });
    assert!(
        bodies
            .flat_map(|method| all_stmts(&method.body))
            .any(|stmt| matches!(stmt, HirStmt::If { .. }))
    );
}

#[test]
fn a_write_to_an_array_element_at_a_computed_position_is_refused() {
    refusal_at(
        r#"
@grad
func loss(w: &mut Tensor<f32, [2]>, at: i32) -> Tensor<f32, []> {
    mut xs = [w[0], w[1]]
    xs[at] = 1.0
    return Tensor::scalar(xs[0])
}
"#,
        "xs[at] = 1.0",
    );
}

#[test]
fn the_rest_of_a_slice_pattern_is_refused() {
    refusal_at(
        r#"
@grad
func loss(w: &mut Tensor<f32, [2]>, xs: &[f32]) -> Tensor<f32, []> {
    return Tensor::scalar(match xs { [first, ..rest] => w[0] * first * rest[0], _ => w[1] })
}
"#,
        "match xs",
    );
}

#[test]
fn an_outside_enum_with_a_payload_is_refused_when_a_branch_carries_it() {
    refusal_at(
        r#"
enum Step { Scale(f32), Stop }

@grad
func loss(w: &mut Tensor<f32, [2]>, first: Step) -> Tensor<f32, []> {
    mut step = first
    if w[0] > 0.0 { step = Step::Stop }
    return Tensor::scalar(match step { Step::Scale(k) => w[0] * k, Step::Stop => w[1] })
}
"#,
        "if w[0]",
    );
}

const SECOND_ORDER_LOSS: &str = r#"
@grad(order: 2)
func loss(w: &mut Tensor<f32, [2, 3]>, b: &mut Tensor<f32, [3]>, scale: f32) -> Tensor<f32, []> {
    val shifted = w + b
    val squared = &shifted * &shifted
    return Tensor::scalar(squared.sum() * scale)
}

func main() -> i32 {
    mut w: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    mut b: Tensor<f32, [3]> = [1.0, 0.0, -1.0]
    val l = loss(&mut w, &mut b, 0.5f32)
    l.backward()
    return 0
}
"#;

/// `order: 2` adds each parameter's Hessian to the bundle, shaped like the parameter twice
/// over, and one Hessian-vector product per parameter taking the primal's parameters and a
/// direction shaped like that parameter.
#[test]
fn order_two_adds_a_hessian_shaped_twice_like_each_parameter() {
    let program = lower(SECOND_ORDER_LOSS);
    let bundle = item_struct(&program, "GradsOf_loss");
    let fields: Vec<_> = bundle
        .fields
        .iter()
        .map(|field| (field.name.as_str(), field.ty.clone()))
        .collect();
    assert_eq!(
        fields,
        vec![
            ("w", tensor(&[2, 3])),
            ("b", tensor(&[3])),
            ("w__hessian", tensor(&[2, 3, 2, 3])),
            ("b__hessian", tensor(&[3, 3])),
        ]
    );
    let primal = item_function(&program, "loss");
    for (name, direction) in [
        ("__loss__hvp__w", tensor(&[2, 3])),
        ("__loss__hvp__b", tensor(&[3])),
    ] {
        let hvp = item_function(&program, name);
        let mut params: Vec<HirType> = primal.params.iter().map(|p| p.ty.clone()).collect();
        params.push(HirType::Reference {
            inner: Box::new(direction.clone()),
            mutable: false,
        });
        let taken: Vec<HirType> = hvp.params.iter().map(|p| p.ty.clone()).collect();
        assert_eq!(taken, params, "{name}");
        assert_eq!(hvp.return_type, direction, "{name}");
    }
}

/// The gradient write empties the Hessian slot, so each argument's Hessian is written after
/// its gradient.
#[test]
fn an_order_two_backward_writes_the_hessian_after_the_gradient() {
    let program = lower(SECOND_ORDER_LOSS);
    let body = &item_function(&program, "main").body;
    let writes: Vec<String> = body
        .iter()
        .filter_map(|stmt| {
            let HirStmt::Expr(expr) = stmt else {
                return None;
            };
            let HirExprKind::Call { callee, args } = &expr.kind else {
                return None;
            };
            let (HirExprKind::FieldAccess { field, .. }, [derivative]) =
                (&callee.kind, args.as_slice())
            else {
                return None;
            };
            let HirExprKind::FieldAccess { field: from, .. } = &derivative.kind else {
                return None;
            };
            Some(format!("{field}({from})"))
        })
        .collect();
    assert_eq!(
        writes,
        [
            "__set_grad(w)",
            "__set_hessian(w__hessian)",
            "__set_grad(b)",
            "__set_hessian(b__hessian)"
        ]
    );
}

/// A second derivative differentiates the first derivative's own body, whose forward replay
/// turns every `while` into a `loop` exiting on the negated condition. The tape reads that
/// form back as the `while` it is, so a loop is differentiated twice.
#[test]
fn a_loop_is_differentiated_twice_under_order_two() {
    let program = lower(&LOOPED_LOSS.replace("@grad", "@grad(order: 2)"));
    let hvp = item_function(&program, "__loss__hvp__w");
    assert!(
        all_stmts(&hvp.body)
            .iter()
            .any(|stmt| matches!(stmt, HirStmt::While { .. }))
    );
}

/// A `loop` whose first exit is `if !condition { break }` is the `while` it spells, in a
/// first derivative too.
#[test]
fn a_loop_guarded_by_its_negated_condition_is_a_while() {
    let program = lower(
        r#"
@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    mut acc = w * 1.0
    mut step = 0
    loop {
        if !(step < 3) { break }
        acc = &acc * w
        step += 1
    }
    return Tensor::scalar(acc.sum())
}
"#,
    );
    let rev = item_function(&program, "__loss__rev");
    assert!(
        all_stmts(&rev.body)
            .iter()
            .any(|stmt| matches!(stmt, HirStmt::While { .. }))
    );
}

/// The adjoint of a slice at a run-time position is a loop of element stores, which the
/// second sweep would have to read back; it is refused at the slice.
#[test]
fn a_run_time_slice_is_refused_under_order_two() {
    refusal_at(
        r#"
@grad(order: 2)
func loss(w: &mut Tensor<f32, [3, 2]>) -> Tensor<f32, []> {
    mut s = 0.0f32
    for i in 0..3 {
        val x = w[i, ..]
        s = s + (&x * &x).sum()
    }
    return Tensor::scalar(s)
}
"#,
        "w[i, ..]",
    );
}

/// The Hessian calls the derivative once per element, so a value passed by value must be
/// passed again each time: a number is, a tensor is copied, anything else is refused.
#[test]
fn a_struct_passed_by_value_is_lent_to_the_hessian_vector_product() {
    let program = lower(
        r#"
struct Config { scale: f32 }

@grad(order: 2)
func loss(w: &mut Tensor<f32, [2]>, config: Config) -> Tensor<f32, []> {
    val s = w * w
    return Tensor::scalar(s.sum() * config.scale)
}
"#,
    );
    let hvp = item_function(&program, "__loss__hvp__w");
    let config = hvp.params.iter().find(|param| param.name == "config");
    assert!(
        matches!(
            config.map(|param| &param.ty),
            Some(HirType::Reference { mutable: false, .. })
        ),
        "{:?}",
        hvp.params
    );
}

fn detaches_in(expr: &neuro_hir::HirExpr) -> bool {
    matches!(expr.kind, HirExprKind::TensorDetach { .. })
}

fn calls_named(expr: &neuro_hir::HirExpr, name: &str) -> bool {
    matches!(&expr.kind, HirExprKind::Call { callee, .. }
        if matches!(&callee.kind, HirExprKind::Variable(callee) if callee == name))
}

fn initializers(body: &[HirStmt]) -> Vec<&neuro_hir::HirExpr> {
    all_stmts(body)
        .into_iter()
        .filter_map(|stmt| match stmt {
            HirStmt::VarDecl {
                init: Some(init), ..
            } => Some(init),
            _ => None,
        })
        .collect()
}

/// A `@no_grad` callee is not inlined: the derivative calls it as the primal does, and its
/// body (a `.max()`, which the transform would refuse) is never linearized.
#[test]
fn a_no_grad_call_is_run_as_written() {
    let program = lower(
        r#"
@no_grad
func peak(x: &Tensor<f32, [2]>) -> f32 {
    x.max()
}

@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val squares = w * w
    return Tensor::scalar(squares.sum() * peak(w))
}
"#,
    );
    let reverse = item_function(&program, "__loss__rev");
    assert!(
        initializers(&reverse.body)
            .into_iter()
            .any(|init| calls_named(init, "peak")),
        "the derivative should call the `@no_grad` function"
    );
}

/// The replay detaches a copy of the receiver, so a second pass over the derivative meets
/// the fence again rather than a plain copy it would differentiate through.
#[test]
fn a_detach_is_replayed_as_a_detach() {
    let program = lower(
        r#"
@grad
func loss(w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val squares = w * w
    val frozen = squares.detach()
    val mixed = &frozen * w
    return Tensor::scalar(mixed.sum())
}
"#,
    );
    let primal = item_function(&program, "loss");
    assert!(initializers(&primal.body).into_iter().any(detaches_in));
    let reverse = item_function(&program, "__loss__rev");
    let replayed = initializers(&reverse.body).into_iter().any(
        |init| matches!(&init.kind, HirExprKind::TensorDetach { receiver } if calls_in(receiver)),
    );
    assert!(
        replayed,
        "the derivative should detach a copy of the receiver"
    );
}

/// The reverse pass reads a tape value again after the call, so a `@no_grad` callee may not
/// write through its argument.
#[test]
fn a_no_grad_call_borrowing_mutably_is_refused_at_the_argument() {
    refusal_at(
        r#"
@no_grad
func bump(x: &mut Tensor<f32, [2]>) -> f32 {
    x.sum()
}

@grad
func loss(t: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
    val squares = t * t
    return Tensor::scalar(squares.sum() * bump(t) * 2.0)
}
"#,
        "t) * 2.0",
    );
}

const GPU_CALLEE: &str = r#"
@gpu
func double(x: &Tensor<f32, [2]>) -> Tensor<f32, [2]> {
    x + x
}
"#;

/// Inlining a `@gpu` callee onto the tape would run its body on the host, which a
/// fallback allows only where no GPU is usable.
#[test]
fn a_gpu_call_in_a_grad_body_is_refused_at_the_call() {
    for callee in [
        GPU_CALLEE.to_string(),
        GPU_CALLEE.replace("@gpu", "@gpu(fallback: true)"),
    ] {
        let src = format!(
            "{callee}
@grad
func loss(t: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {{
    val d = double(t)
    return Tensor::scalar(d.sum())
}}
"
        );
        refusal_at(&src, "double(t)");
    }
}

#[test]
fn a_literal_fallback_gives_the_function_a_host_target_too() {
    for (attribute, target) in [
        ("@gpu(fallback: true)", neuro_hir::HirTarget::GpuOrHost),
        ("@gpu(fallback: false)", neuro_hir::HirTarget::Gpu),
    ] {
        let program = lower(&GPU_CALLEE.replace("@gpu", attribute));
        assert_eq!(
            item_function(&program, "double").target,
            target,
            "{attribute}"
        );
    }
}

#[test]
fn a_gpu_function_marked_no_grad_is_called_as_a_constant() {
    let program = lower(&format!(
        "@no_grad{GPU_CALLEE}
@grad
func loss(t: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {{
    val d = double(t)
    val s = t * d
    return Tensor::scalar(s.sum())
}}
"
    ));
    assert_eq!(
        item_function(&program, "double").target,
        neuro_hir::HirTarget::Gpu
    );
    assert_eq!(
        item_function(&program, "__loss__rev").target,
        neuro_hir::HirTarget::Host
    );
}
