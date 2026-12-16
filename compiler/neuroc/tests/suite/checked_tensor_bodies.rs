// Checked integer tensor bodies through mlir-backend: each check is built pure, so
// element-wise fusion erases the producers it copies and every check runs once, in the fused
// loop; and the key a failed check reports sizes itself to the body, so a body carries any
// number of checks.

use crate::compile_harness::CompileTest;
use crate::mlir_routing::{emit_llvm_ir, run_built};

fn checks_in(ir: &str) -> usize {
    ir.matches("atomicrmw umin").count()
}

/// `n` terms of `&a` summed in one statement, at `-O0`: one checked add per `+`.
fn chain(terms: usize) -> String {
    let sum = vec!["&a"; terms].join(" + ");
    format!(
        r#"
func total(a: Tensor<i32, [2]>) -> Tensor<i32, [2]> {{
    return {sum}
}}

func main() -> i32 {{
    val a: Tensor<i32, [2]> = [1, 2]
    println("{{total(a)[1]}}")
    return 0
}}
"#
    )
}

/// A chain of checked operations carries one check per operation, not one per pair (BUG-165).
#[test]
fn a_checked_chain_carries_one_check_per_operation() {
    for terms in [25, 50] {
        let ir = emit_llvm_ir(&CompileTest::new(), "chain.nr", &chain(terms));
        assert_eq!(checks_in(&ir), terms - 1, "{terms} terms");
    }
}

/// A fused producer's checks run in the fused loop only: `(a + b) * c` has two checks, where
/// the producer used to stay behind to run its own again. One element, so the
/// count is not multiplied by an unrolled loop.
#[test]
fn a_fused_producer_checks_once() {
    let source = r#"
func f(a: Tensor<i32, [1]>, b: Tensor<i32, [1]>, c: Tensor<i32, [1]>) -> Tensor<i32, [1]> {
    (&a + &b) * &c
}

func main() -> i32 {
    val a: Tensor<i32, [1]> = [3]
    val b: Tensor<i32, [1]> = [6]
    val c: Tensor<i32, [1]> = [9]
    println("{f(a, b, c)[0]}")
    return 0
}
"#;
    let test = CompileTest::new();
    assert_eq!(checks_in(&emit_llvm_ir(&test, "fused.nr", source)), 2);
    let (code, stdout, _) = run_built(&test, "fused_run.nr", source);
    assert_eq!((code, stdout.as_str()), (Some(0), "81\n"));
}

/// A body with more than 4095 checks compiles, and its last check still reports its own
/// diagnostic (BUG-166). Each `val` is read twice, so nothing fuses and the body stays small.
#[test]
fn a_body_with_more_than_4095_checks_reports_its_last() {
    let divisions = 2100;
    let mut source =
        String::from("func f(a: Tensor<i32, [2]>, z: Tensor<i32, [2]>) -> Tensor<i32, [2]> {\n");
    source.push_str("    val t0 = &a / &a\n");
    for k in 1..divisions {
        source.push_str(&format!("    val t{k} = &t{} / &t{}\n", k - 1, k - 1));
    }
    source.push_str(&format!("    return &t{} / &z\n}}\n", divisions - 1));
    source.push_str(
        r#"
func main() -> i32 {
    val a: Tensor<i32, [2]> = [5, 7]
    val one: Tensor<i32, [2]> = [1, 1]
    println("{f(a.clone(), one)[1]}")
    val z: Tensor<i32, [2]> = [1, 0]
    println("{f(a, z)[1]}")
    return 0
}
"#,
    );
    let (code, stdout, stderr) = run_built(&CompileTest::new(), "many.nr", &source);
    assert_ne!(code, Some(0));
    assert_eq!(stdout, "1\n");
    let line = divisions + 2;
    assert!(
        stderr.starts_with("panic: division by zero at ")
            && stderr.ends_with(&format!("/many.nr:{line}:12\n")),
        "{stderr}"
    );
}

/// A binding nothing reads still runs its checks: fusion would erase it whole, so its checks
/// become status stores first.
#[test]
fn an_unread_binding_still_checks() {
    let source = r#"
func f(a: Tensor<i32, [2]>, z: Tensor<i32, [2]>) -> Tensor<i32, [2]> {
    val unread = (&a / &z) + &a
    return &a + &a
}

func main() -> i32 {
    val a: Tensor<i32, [2]> = [5, 7]
    val z: Tensor<i32, [2]> = [1, 0]
    println("{f(a, z)[1]}")
    return 0
}
"#;
    let (code, stdout, stderr) = run_built(&CompileTest::new(), "unread.nr", source);
    assert_ne!(code, Some(0));
    assert_eq!(stdout, "");
    assert!(
        stderr.starts_with("panic: division by zero at ") && stderr.ends_with("/unread.nr:3:19\n"),
        "{stderr}"
    );
}

/// Two divisions fused into one loop fail at different elements: the host runs the inner one
/// over every element first, so its zero divisor at element 1 is the one reported, not the
/// outer one's at element 0.
#[test]
fn a_fused_body_reports_the_failure_the_host_meets_first() {
    let source = r#"
func f(a: Tensor<i32, [2]>, z: Tensor<i32, [2]>, w: Tensor<i32, [2]>) -> Tensor<i32, [2]> {
    (&a / &z) / &w
}

func main() -> i32 {
    val a: Tensor<i32, [2]> = [5, 7]
    val z: Tensor<i32, [2]> = [1, 0]
    val w: Tensor<i32, [2]> = [0, 1]
    println("{f(a, z, w)[1]}")
    return 0
}
"#;
    let (code, _, stderr) = run_built(&CompileTest::new(), "order.nr", source);
    assert_ne!(code, Some(0));
    assert!(
        stderr.starts_with("panic: division by zero at ") && stderr.ends_with("/order.nr:3:6\n"),
        "{stderr}"
    );
}

/// One checked computation, `(a + b) * c / d` element by element, written four ways: a tail
/// expression, bound then returned, an `if` arm, and a call argument. By hand, element 2 is
/// `(3 + 30) * 2 / 4 = 16` and element 0 is `(1 + 10) * 4 / 2 = 22`.
#[test]
fn equivalent_forms_of_a_fused_checked_body_agree() {
    let source = r#"
func tail(a: Tensor<i32, [3]>, b: Tensor<i32, [3]>, c: Tensor<i32, [3]>, d: Tensor<i32, [3]>) -> Tensor<i32, [3]> {
    (&a + &b) * &c / &d
}

func bound(a: Tensor<i32, [3]>, b: Tensor<i32, [3]>, c: Tensor<i32, [3]>, d: Tensor<i32, [3]>) -> Tensor<i32, [3]> {
    val sum = &a + &b
    val product = &sum * &c
    return &product / &d
}

func arm(a: Tensor<i32, [3]>, b: Tensor<i32, [3]>, c: Tensor<i32, [3]>, d: Tensor<i32, [3]>, wide: bool) -> Tensor<i32, [3]> {
    if wide { (&a + &b) * &c / &d } else { &a + &b }
}

func pick(t: Tensor<i32, [3]>) -> i32 {
    t[0] * 100 + t[2]
}

func main() -> i32 {
    val a: Tensor<i32, [3]> = [1, 2, 3]
    val b: Tensor<i32, [3]> = [10, 20, 30]
    val c: Tensor<i32, [3]> = [4, 3, 2]
    val d: Tensor<i32, [3]> = [2, 5, 4]
    val x = tail(a.clone(), b.clone(), c.clone(), d.clone())
    val y = bound(a.clone(), b.clone(), c.clone(), d.clone())
    val z = arm(a.clone(), b.clone(), c.clone(), d.clone(), true)
    println("{x[0]} {x[2]} {y[0]} {y[2]} {z[0]} {z[2]}")
    println("{pick((&a + &b) * &c / &d)}")
    return 0
}
"#;
    let (code, stdout, stderr) = run_built(&CompileTest::new(), "forms.nr", source);
    assert_eq!(code, Some(0), "{stderr}");
    assert_eq!(stdout, "22 16 22 16 22 16\n2216\n");
}
