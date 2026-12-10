// End-to-end tests for pattern matching: enum deconstruction with payload
// binding, value/or/range/guard/wildcard patterns, `match` as a value expression,
// and combination with prior features (structs via enum struct variants, functions,
// arithmetic).

use crate::compile_harness::CompileTest;

#[test]
fn matches_all_enum_variant_forms_with_payload_binding() {
    let test = CompileTest::new();
    let source = r#"
enum Shape {
    Circle(i32),
    Rect { w: i32, h: i32 },
    Unit
}

func area(s: Shape) -> i32 {
    match s {
        Shape::Circle(r) => r * r * 3,
        Shape::Rect { w, h } => w * h,
        Shape::Unit => 0
    }
}

func main() -> i32 {
    val a = area(Shape::Circle(4))            // 48
    val b = area(Shape::Rect { w: 5, h: 6 })  // 30
    val c = area(Shape::Unit)                 // 0
    a + b + c                                 // 78
}
"#;
    let exit = test
        .compile_and_run("match_enum.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 78);
}

#[test]
fn matches_value_or_range_guard_and_wildcard() {
    let test = CompileTest::new();
    let source = r#"
func classify(n: i32) -> i32 {
    match n {
        0 => 1,
        1 | 2 => 2,
        3..=9 => 3,
        n if n < 0 => 4,
        _ => 9
    }
}

func main() -> i32 {
    mut acc = 0
    if classify(0)  == 1 { acc = acc + 1 }
    if classify(2)  == 2 { acc = acc + 1 }
    if classify(7)  == 3 { acc = acc + 1 }
    if classify(-8) == 4 { acc = acc + 1 }
    if classify(42) == 9 { acc = acc + 1 }
    acc   // 5
}
"#;
    let exit = test
        .compile_and_run("match_values.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 5);
}

#[test]
fn match_is_a_value_expression_bound_to_a_variable() {
    let test = CompileTest::new();
    let source = r#"
enum Dir { North, East, South, West }

func main() -> i32 {
    val d = Dir::South
    val turns = match d {
        Dir::North => 0,
        Dir::East => 1,
        Dir::South => 2,
        Dir::West => 3
    }
    turns * 10 + 3   // 23
}
"#;
    let exit = test
        .compile_and_run("match_value_expr.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 23);
}

#[test]
fn matches_char_and_bool_scrutinees() {
    let test = CompileTest::new();
    let source = r#"
func grade(c: char) -> i32 {
    match c {
        'a' => 4,
        'b' | 'c' => 3,
        _ => 0
    }
}

func flag(b: bool) -> i32 {
    match b {
        true => 10,
        false => 20
    }
}

func main() -> i32 {
    grade('b') + flag(false)   // 3 + 20 = 23
}
"#;
    let exit = test
        .compile_and_run("match_char_bool.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 23);
}

#[test]
fn non_exhaustive_match_fails_to_compile() {
    let test = CompileTest::new();
    let source = r#"
enum E { A, B, C }
func f(e: E) -> i32 {
    match e {
        E::A => 1,
        E::B => 2
    }
}
func main() -> i32 { f(E::A) }
"#;
    let err = test
        .compile_and_run("match_nonexhaustive.nr", source)
        .expect_err("a non-exhaustive match must fail to compile");
    assert!(
        err.contains("non-exhaustive match: unhandled variant(s): C"),
        "{err}"
    );
}

// `return` / `break` / `continue` are statements, not expressions, so an unbraced one
// in arm position used to fail with "unexpected token Return, expected expression"
// while the braced form `0 => { return 1 }` compiled and ran.

#[test]
fn regression_bare_return_as_match_arm_body_parses() {
    let test = CompileTest::new();
    let source = r#"
func f(n: i32) -> i32 {
    match n {
        0 => return 1,
        _ => 2
    }
}

func main() -> i32 { f(0) + f(9) }
"#;
    let exit = test
        .compile_and_run("match_arm_return.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 3);
}

#[test]
fn regression_bare_break_and_continue_as_match_arm_bodies_parse() {
    let test = CompileTest::new();
    let source = r#"
func first_hit(limit: i32) -> i32 {
    mut i: i32 = 0
    val found: i32 = loop {
        i = i + 1
        match i {
            7 => break i * 6,
            _ => continue
        }
    }
    if found > limit { limit } else { found }
}

func main() -> i32 { first_hit(100) }
"#;
    let exit = test
        .compile_and_run("match_arm_break.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 42);
}

#[test]
fn regression_valueless_return_as_match_arm_body_parses() {
    let test = CompileTest::new();
    let source = r#"
func note(out: &mut StringBuilder, n: i32) {
    match n {
        0 => return,
        _ => out.push_str("x")
    }
}

func main() -> i32 {
    mut s = StringBuilder::new()
    note(&mut s, 0)
    note(&mut s, 1)
    note(&mut s, 2)
    s.len() as i32
}
"#;
    let exit = test
        .compile_and_run("match_arm_bare_return.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 2);
}

#[test]
fn regression_valueless_break_as_match_arm_body_parses() {
    let test = CompileTest::new();
    let source = r#"
func main() -> i32 {
    mut total: i32 = 0
    mut i: i32 = 0
    while i < 10 {
        i = i + 1
        match i {
            5 => break,
            _ => { total = total + i }
        }
    }
    total
}
"#;
    let exit = test
        .compile_and_run("match_arm_bare_break.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 10);
}

/// A `match` on a borrowed enum tests its referent, as `match self` in a `&self` method
/// and an explicit `match *d` already did.
#[test]
fn regression_a_match_reads_through_a_borrowed_enum() {
    let test = CompileTest::new();
    let source = r#"
enum Dir { Up, Down(i32) }
func through(d: &Dir) -> i32 { match d { Dir::Up => 0, Dir::Down(n) => n } }
func deref(d: &Dir) -> i32 { match *d { Dir::Up => 0, Dir::Down(n) => n } }
func level(x: &i32) -> i32 { match x { 1 => 10, _ => 20 } }
func main() -> i32 {
    val x = Dir::Down(7)
    val one = 1
    through(&x) + deref(&x) + level(&one)
}
"#;
    let exit = test
        .compile_and_run("match_borrow.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 24);
}

/// BUG-090: a pattern that binds one name twice compiled and the arm read the last
/// payload. A destructuring `val` already refused it; a `match` arm now does too.
#[test]
fn regression_bug_090_match_arm_binding_a_name_twice_is_rejected() {
    let test = CompileTest::new();
    let source = r#"
enum E {
    P(i32, i32)
}

func main() -> i32 {
    val e = E::P(1, 2)
    match e {
        E::P(q, q) => q
    }
}
"#;
    let source_path = test.write_source("match_repeated_binding.nr", source);
    let err = test
        .compile(&source_path)
        .expect_err("a pattern binding `q` twice should be a type error");
    assert!(
        err.contains("variable 'q' already defined"),
        "expected a redefinition diagnostic, got: {err}"
    );
}

/// BUG-168: a `match` on a diverging scrutinee is one error naming the divergence. A payload
/// binding used to take the generic enum's own parameter, and its use reported `T`.
#[test]
fn regression_match_on_diverging_scrutinee_is_one_error() {
    let errors = crate::compile_harness::rejected(
        "match_diverging.nr",
        r#"
func main() -> i32 {
    match panic("x") {
        Some(a) => a + 1,
        None => 0,
    }
}
"#,
    );
    assert_eq!(errors.matches("error:").count(), 1, "{errors}");
    assert!(errors.contains("never runs an arm"), "{errors}");
}
