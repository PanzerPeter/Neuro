// A `panic(..)` or `unreachable()` where a value is expected, and a program's own function named
// like one of the compiler's. The operand never arrives, so the code around it is dead but must
// still be well formed; where only the operand could say what type is meant, it is refused.

use crate::combinations_6a::prints;
use crate::compile_harness::{CompileTest, rejected, stdout_of};

/// Each of these died in the LLVM verifier: the reader's code followed the `unreachable` in the
/// same block.
#[test]
fn regression_a_diverging_operand_compiles_in_every_typed_position() {
    let source = r##"struct P { a: string, n: i32 }
enum E { A(string), B(i32, string) }
func s(k: i32) -> string { "s{k}" + "!" }
func two(a: string, b: string) -> u64 { a.len() + b.len() }
func sl(xs: &[i32]) -> u64 { xs.len() }
func all(k: i32, c: bool) -> i32 {
    if k == 0 { val z = two(s(1), if c { panic("a") } else { unreachable() }) }
    if k == 1 { val z = P { a: panic("x"), n: 2 } }
    if k == 2 { val z = E::B(3, panic("x")) }
    if k == 3 { mut v: Vec<string> = Vec::new()
        v.push(s(1))
        v[0] = match k { 3 => panic("w"), _ => unreachable() } }
    if k == 4 { if c && panic("x") { return 7 } }
    if k == 6 { val t: (string, P) = (s(2), { panic("t") }) }
    if k == 7 { val z: &string = panic("x")
        println("{z.len()}") }
    if k == 8 { for i in 0..4 { val x: i32 = panic("loop")
            if x > 3 { break } } }
    if k == 9 { while panic("x") { continue } }
    if k == 10 { val f: (i32) -> i32 = panic("f")
        return f(3) }
    if k == 11 { val m: HashMap<string, string> = panic("x")
        return m.len() as i32 }
    if k == 12 { return -(if c { panic("a") } else { 3 }) }
    if k == 13 { val t: Tensor<f32, [2]> = panic("x")
        return t[0] as i32 }
    if k == 14 { val x: u64 = two(panic("x"), s(3))
        return x as i32 }
    k
}
func main() -> i32 {
    mut o = 0
    for i in 20..30 { o = o + all(i, true) }
    println("{o}")
    0 }
"##;
    prints("diverging_operands.nr", source, "245\n");
    // The fourth path, taken: the message is printed and the process aborts.
    let taken = source.replace("println(\"{o}\")", "all(3, true)");
    assert_ne!(taken, source);
    let test = CompileTest::new();
    let exe = test
        .compile(&test.write_source("diverging_operand_taken.nr", &taken))
        .expect("compile");
    assert_ne!(test.run_executable(&exe).expect("run"), 0);
}

/// The same in every form of store, and as an index and a range bound.
#[test]
fn regression_a_store_of_a_diverging_value_compiles() {
    prints(
        "regression_a_store_of_a_diverging_value_compiles.nr",
        r##"struct L { a: string, n: i32 }
func id(l: &mut L) -> &mut string { &mut l.a }
func f(a: &mut [string], l: &mut L, k: i32) -> i32 {
    mut v: Vec<string> = Vec::new()
    v.push("a")
    mut arr = ["a", "b"]
    mut t = ("a", 1)
    mut g = Tensor::<f32, [2]>::zeros()
    if k == 1 { a[0] = panic("x") }
    if k == 2 { *id(l) = panic("x") }
    if k == 3 { v[0] = panic("x") }
    if k == 4 { arr[k as u64] = panic("x") }
    if k == 5 { l.a = panic("x") }
    if k == 6 { t.0 = panic("x") }
    if k == 7 { g[0] = panic("x") }
    if k == 8 { arr = panic("x") }
    if k == 9 { l.n += panic("x") }
    if k == 10 { arr[panic("x")] = "c" }
    if k == 11 { for i in 0..panic("x") { l.n += 1 } }
    if k == 12 { v.push(panic("x")) }
    (v[0] + arr[1] + t.0 + a[0]).len() as i32 + g[1] as i32
}
func main() -> i32 {
    mut l = L { a: "x", n: 1 }
    mut v = ["a", "b"]
    println("{f(&mut v, &mut l, 0)}")
    0
}
"##,
        "4\n",
    );
}

/// Where the operand gives the type there is none to go by: lowering failed on these with an
/// internal error.
#[test]
fn regression_an_operand_only_it_could_type_is_refused() {
    for expression in [
        r#"panic("x") + 1"#,
        r#"panic("x").len() as i32"#,
        r#"panic("x").a"#,
        r#"panic("x").0"#,
        r#"panic("x") as i32"#,
        r#"*panic("x")"#,
        r#"panic("x")[0]"#,
        r#"pair(panic("x"), 1)"#,
        r#"{ for i in panic("x") { } 3 }"#,
        r#""{panic("x")}".len() as i32"#,
    ] {
        let source = format!(
            "func pair<T>(a: T, b: T) -> T {{ b }}\nfunc main() -> i32 {{\n    {} \n}}\n",
            expression.replace("} 3", "}\n    3")
        );
        let errors = rejected("untyped_exit.nr", &source);
        assert!(
            errors.contains("before it produces a value"),
            "{source}{errors}"
        );
    }
}

/// An operator keeps the type its other operand gives it.
#[test]
fn a_diverging_right_operand_leaves_the_operator_its_type() {
    assert_eq!(
        stdout_of(
            "right_operand.nr",
            r##"func pick(c: bool, k: i32) -> i32 {
    val sum = k + (if c { k } else { panic("no") })
    val all = c && (k > 1 || panic("none"))
    if all { sum } else { 0 }
}

func main() -> i32 {
    println("{pick(true, 4)}")
    0
}
"##
        ),
        "8\n"
    );
    let errors = rejected(
        "right_operand_type.nr",
        "func main() -> i32 { true && panic(\"x\") }\n",
    );
    assert!(errors.contains("expected i32, found bool"), "{errors}");
}

/// A program declaring its own `panic` or `assert` was refused, because the standard library
/// calls the builtins; and a call to it was taken for one that never returns.
#[test]
fn regression_a_function_named_like_a_builtin_compiles() {
    prints(
        "regression_a_function_named_like_a_builtin_compiles.nr",
        r##"func panic(m: i32) -> i32 { m + 1 }

func assert(m: i32) -> i32 { m * 2 }

func unreachable() -> i32 { 4 }

func g(c: bool) -> i32 {
    match c {
        true => panic(3),
        false => 7,
    }
}

func main() -> i32 {
    val a = panic(3) + 1
    val b = panic(4) as i64
    val x = match panic(3) {
        4 => 1,
        _ => 2,
    }
    println("{a} {b} {x} {g(true)} {assert(9)} {unreachable()}")
    0
}
"##,
        "5 5 1 4 18 4\n",
    );
}
