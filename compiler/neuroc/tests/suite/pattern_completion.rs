// End-to-end tests for the patterns that complete the `match` surface: `field: pattern` in a
// destructuring `val`, tuple, struct and string-literal patterns in `match`, `if val` and
// `val-else`, the `()` pattern, and an `if val` statement whose value is unused.

use crate::compile_harness::{CompileTest, assert_check_error, rejected, run, run_program};

#[test]
fn struct_destructuring_takes_field_patterns() {
    let source = r#"
struct Point { x: i32, y: i32 }
struct Line { a: Point, b: Point }

func main() -> i32 {
    val Point { x: px, y: _ } = Point { x: 3, y: 4 }
    val Line { a: Point { x: ax, .. }, b: Point { y: by, x } } =
        Line { a: Point { x: 10, y: 20 }, b: Point { x: 30, y: 40 } }
    val Point { .. } = Point { x: 0, y: 0 }
    px + ax + by + x
}
"#;
    assert_eq!(run("field_patterns.nr", source), 3 + 10 + 40 + 30);
}

#[test]
fn tuple_and_struct_patterns_test_and_bind_in_match() {
    let source = r#"
struct Point { x: i32, y: i32 }
enum Shape { Dot(Point), Pair(i32, i32) }

func classify(p: Point) -> i32 {
    match p {
        Point { x: 0, y: 0 } => 0,
        Point { x: 0, y } => 10 + y,
        Point { y: 0, .. } => 20,
        Point { x, y } => x * y
    }
}

func tup(t: (i32, bool)) -> i32 {
    match t {
        (0, true) => 1,
        (0, false) => 2,
        (n, _) => n
    }
}

func shape(s: Shape) -> i32 {
    match s {
        Shape::Dot(Point { x, y: 6 }) => x,
        Shape::Dot(_) => -1,
        Shape::Pair(a, b) => a + b
    }
}

func main() -> i32 {
    val a = classify(Point { x: 0, y: 0 }) + classify(Point { x: 0, y: 5 })
    val b = classify(Point { x: 3, y: 0 }) + classify(Point { x: 3, y: 4 })
    val c = tup((0, true)) + tup((0, false)) + tup((7, true))
    val d = shape(Shape::Dot(Point { x: 5, y: 6 })) + shape(Shape::Dot(Point { x: 5, y: 1 }))
    a + b + c + d
}
"#;
    // 0 + 15, 20 + 12, 1 + 2 + 7, 5 - 1
    assert_eq!(run("product_patterns.nr", source), 61);
}

#[test]
fn string_literal_patterns_compare_bytes() {
    let source = r#"
func word(s: string) -> i32 {
    match s {
        "alpha" => 1,
        "beta" => 2,
        "" => 3,
        _ => 4
    }
}

func borrowed(s: &string) -> i32 {
    match s {
        "alpha" => 10,
        _ => 0
    }
}

func main() -> i32 {
    val owned = "al" + "pha"
    val near = "alph"
    val by_ref = borrowed(&owned)
    by_ref + word("alpha") * 100 + word("beta") * 30 + word("") * 10 + word(near) + word(owned)
}
"#;
    assert_eq!(
        run("string_patterns.nr", source),
        10 + 100 + 60 + 30 + 4 + 1
    );
}

#[test]
fn unit_pattern_matches_the_unit_payload() {
    // BUG-163.
    let source = r#"
func run(fail: bool) -> Result<(), i32> {
    if fail { return Err(7) }
    Ok(())
}

func main() -> i32 {
    val a = match run(false) {
        Ok(()) => 0,
        Err(code) => code
    }
    val b = match run(true) {
        Ok(()) => 0,
        Err(code) => code
    }
    a + b
}
"#;
    assert_eq!(run("unit_pattern.nr", source), 7);
}

#[test]
fn product_and_string_patterns_work_in_if_val_and_val_else() {
    let source = r#"
struct Rec { name: string, n: i32 }

func main() -> i32 {
    mut total = 0
    if val (1, b) = (1, 9) { total += b }
    if val Rec { n: 2, .. } = (Rec { name: "x", n: 3 }) { total += 100 }
    val word = "go"
    if val "go" = word { total += 20 }
    val Rec { n: 3, name } = (Rec { name: "abc", n: 3 }) else { return 1 }
    total + name.len() as i32
}
"#;
    assert_eq!(run("if_val_products.nr", source), 32);
}

#[test]
fn non_tail_if_val_statement_may_have_branches_of_different_types() {
    // LIM-246: the value of a statement that is not its block's tail is unused, as for
    // a plain `if`, through `else if val` links and a plain `if` that ends in one.
    let source = r#"
func main() -> i32 {
    val o: Option<i32> = Some(1)
    mut seen = 0
    if val Some(x) = o { seen += x
        5 } else { "s" }
    if val None = o { 1 } else if val Some(_) = o { seen += 10
        "s" } else { 2.0 }
    if seen > 100 { 1 } else if val Some(y) = o { seen += y
        "t" } else { 'c' }
    seen
}
"#;
    assert_eq!(run("if_val_discarded.nr", source), 12);
}

#[test]
fn if_val_chain_that_is_a_value_still_needs_its_branches_to_agree() {
    assert_check_error(
        "if_val_tail.nr",
        r#"
func main() -> i32 {
    val o: Option<i32> = Some(1)
    val v = if val Some(x) = o { 5 } else { "s" }
    0
}
"#,
        "incompatible types",
    );
}

#[test]
fn equivalent_forms_agree() {
    let source = r#"
struct Pair<T> { a: T, b: T }
struct Point { x: i32, y: i32 }

func first<T>(p: Pair<T>, f: (T) -> i32) -> i32 {
    match p {
        Pair { a, .. } => f(a)
    }
}

func score(p: Point) -> i32 {
    match p {
        Point { x: 0, y: 0 } | Point { x: 1, y: 1 } => 1,
        all @ Point { x: 2, .. } => all.y,
        Point { x, y } if x == y => 3,
        _ => 4
    }
}

func main() -> i32 {
    val v1 = score(Point { x: 2, y: 9 })
    val v2 = {
        val r = match (Point { x: 2, y: 9 }) { Point { x: 2, y } => y, _ => 0 }
        r
    }
    val v3 = if v1 > 0 { match (2, 9) { (2, y) => y, _ => 0 } } else { 0 }
    val v4 = first(Pair { a: 9, b: 1 }, |n: i32| -> i32 { n })
    mut v5 = 0
    if val Point { x: 2, y } = (Point { x: 2, y: 9 }) { v5 = y }
    val Point { x: 2, y: v6 } = (Point { x: 2, y: 9 }) else { return 0 }
    val same = v1 == 9 && v2 == 9 && v3 == 9 && v4 == 9 && v5 == 9 && v6 == 9
    val others = score(Point { x: 1, y: 1 }) * 100 + score(Point { x: 5, y: 5 }) * 10
        + score(Point { x: 5, y: 6 })
    if same { others } else { 0 }
}
"#;
    assert_eq!(run("equivalent_forms.nr", source), 134);
}

#[test]
fn owned_fields_leave_the_match_once() {
    let source = r#"
struct Rec { name: string, tag: string, n: i32 }

func pick(r: Rec) -> string {
    match r {
        Rec { n: 0, name, .. } => name,
        Rec { tag: "keep", name: _, .. } => "kept",
        Rec { tag, .. } => tag
    }
}

func pair(t: (string, string)) -> string {
    match t {
        ("a", b) => b,
        (a, _) => a
    }
}

func make(n: i32) -> Rec { Rec { name: "q" + "", tag: "rr" + "", n: n } }

func main() -> i32 {
    mut total = 0
    for i in 0..10 {
        val r = Rec { name: "v" + "{i}", tag: "t" + "{i % 3}", n: i % 4 }
        total += pick(r).len() as i32
        total += pair(("a" + "", "bb" + "")).len() as i32
        total += pair(("zz" + "", "y" + "")).len() as i32
        val Rec { name: nm, tag: _, n: _ } = Rec { name: "abc" + "", tag: "d" + "", n: 1 }
        total += nm.len() as i32
        val Rec { n: 1, tag, .. } = make(1) else { return 9 }
        total += tag.len() as i32
        val Rec { n: 0, .. } = make(0) else { return 8 }
        val kept = make(2)
        val Rec { n: 2, .. } = kept else { return 7 }
    }
    total
}
"#;
    let exit = CompileTest::new().run_leak_checked("owned_fields.nr", source);
    // pick: n == 0 keeps `v{i}`, else `t{i % 3}` (2 bytes); pair: 2 + 2; then 3 + 2.
    let picked: i32 = (0..10)
        .map(|i: i32| {
            if i % 4 == 0 {
                1 + i.to_string().len() as i32
            } else {
                2
            }
        })
        .sum();
    assert_eq!(exit, picked + 10 * (2 + 2 + 3 + 2));
}

#[test]
fn val_else_releases_what_its_bindings_leave() {
    // An enum payload part the `val-else` does not bind was never released.
    let source = r#"
enum E { Two(string, string), No }

func main() -> i32 {
    mut total = 0
    for i in 0..20 {
        val E::Two(a, _) = E::Two("q" + "", "rr" + "") else { return 9 }
        total += a.len() as i32
    }
    total
}
"#;
    assert_eq!(
        CompileTest::new().run_leak_checked("val_else_rest.nr", source),
        20
    );
}

#[test]
fn struct_pattern_reads_another_modules_struct_and_respects_privacy() {
    let geo = r#"
export struct Pt {
    export x: i32,
    secret: i32
}
export func make(x: i32) -> Pt { Pt { x: x, secret: 7 } }
impl Pt {
    func doubled(&self) -> i32 { match self { Self { x: 0, .. } => -1, Self { x, .. } => x * 2 } }
}
"#;
    let main = r#"
import geo::{Pt, make}
func main() -> i32 {
    val a = match make(4) { Pt { x: 4, .. } => 1, _ => 0 }
    val Pt { x, .. } = make(5)
    val b = match make(1) { geo::Pt { x: 1, .. } => 10, _ => 0 }
    val p = make(3)
    a + x + b + p.doubled()
}
"#;
    assert_eq!(
        run_program(&[("geo.nr", geo), ("main.nr", main)], "main.nr"),
        Ok(22)
    );

    let test = CompileTest::new();
    test.write_source("geo.nr", geo);
    let root = test.write_source(
        "main.nr",
        "import geo::{Pt, make}\nfunc main() -> i32 { match make(4) { Pt { secret, .. } => secret, _ => 0 } }\n",
    );
    let err = test
        .compile(&root)
        .expect_err("a private field must not be read");
    assert!(err.contains("private"), "{err}");
}

#[test]
fn pattern_diagnostics() {
    let cases = [
        (
            "func f(t: (i32, bool)) -> i32 { match t { (_, true) => 1, (0, false) => 2 } }",
            "no arm matches `(_, false)`",
        ),
        (
            "struct P { x: i32, b: bool }\nfunc f(p: P) -> i32 { match p { P { b: true, .. } => 1 } }",
            "no arm matches `P { x: _, b: false }`",
        ),
        (
            "func f(s: string) -> i32 { match s { \"a\" => 1, \"b\" => 2 } }",
            "a `string` match requires a `_` wildcard arm",
        ),
        (
            "struct P { x: i32 }\nstruct Q { x: i32 }\nfunc f(p: P) -> i32 { match p { Q { x } => x } }",
            "this pattern matches a `Q` but the value being matched has type P",
        ),
        (
            "struct P { x: i32 }\nfunc f(p: P) -> i32 { match p { P { z } => z, _ => 0 } }",
            "struct 'P' has no field 'z'",
        ),
        (
            "func f(t: (i32, i32)) -> i32 { match t { (a, b, c) => a, _ => 0 } }",
            "matches a tuple of 3 elements",
        ),
        (
            "func f(t: (i32, i32)) -> i32 { match t { () => 0 } }",
            "matches the unit value `()`",
        ),
        (
            "func f(n: i32) -> i32 { match n { \"x\" => 1, _ => 0 } }",
            "this pattern matches a `string` but the value being matched has type i32",
        ),
        (
            "func f(x: f64) -> i32 { match x { _ => 0 } }",
            "cannot match on a value of type f64",
        ),
        (
            "struct G { name: string }\nimpl Drop for G { func drop(&mut self) { } }\nfunc f(g: G) -> i32 { match g { G { name } => 1 } }",
            "cannot move a field out of 'G', which implements Drop",
        ),
    ];
    for (i, (body, want)) in cases.iter().enumerate() {
        let source = format!("{body}\nfunc main() -> i32 {{ 0 }}\n");
        let err = rejected(&format!("pattern_diagnostic_{i}.nr"), &source);
        assert!(err.contains(want), "wanted `{want}` in: {err}");
    }
}

#[test]
fn a_parenthesized_or_one_element_pattern_is_refused() {
    assert_check_error(
        "grouped.nr",
        "func main() -> i32 { match 1 { (x) => x } }\n",
        "patterns have no parentheses",
    );
    assert_check_error(
        "one_tuple.nr",
        "func main() -> i32 { match (1, 2) { (x,) => x, _ => 0 } }\n",
        "a one-element tuple does not exist",
    );
}

#[test]
fn regression_a_match_binding_only_copy_parts_leaves_the_scrutinee_owned() {
    // Binding only `Copy` parts takes nothing, so the checker lets the scrutinee be used
    // again. The backend used to disown it anyway and release its unbound owners in the
    // arm, so the later read was a use after free and the scope end a double free.
    let source = r#"
enum E { A(string, i32), B }
struct Rec { name: string, n: i32 }

func main() -> i32 {
    val e = E::A("ab" + "", 2)
    val k = match e { E::A(_, n) => n, E::B => 0 }
    val from_enum = match e { E::A(s, _) => s.len(), E::B => 0 }

    val t = ("cd" + "e", 3)
    val m = match t { (_, n) => n }

    val r = Rec { name: "fghi" + "", n: 4 }
    val p = match r { Rec { n, .. } => n }
    mut q = 0
    if val Rec { n, .. } = r { q = n }

    // 2 + 3 + 4 + 4, then the three strings read after their matches: 2 + 3 + 4.
    (k + m + p + q) * 10 + (from_enum as i32) + (t.0.len() as i32) + (r.name.len() as i32)
}
"#;
    assert_eq!(
        CompileTest::new().run_leak_checked("copy_only_match.nr", source),
        130 + 2 + 3 + 4
    );
}

#[test]
fn regression_a_pattern_reading_copy_fields_of_a_drop_struct_runs_its_destructor() {
    // A path into a struct with its own `Drop` can only read `Copy` fields, so whoever
    // releases the rest of the value releases that struct whole, destructor first.
    let source = r#"
struct Probe { id: i32 }
impl Drop for Probe { func drop(&mut self) { println("drop {self.id}") } }
struct Pair { a: Probe, b: Probe }

func through_a_field(p: Pair) -> i32 { match p { Pair { b: Probe { id }, .. } => id } }
func through_a_payload(o: Option<Probe>) -> i32 { match o { Some(Probe { id }) => id, None => 0 } }
func through_val_else(o: Option<Probe>) -> i32 {
    val Some(Probe { id }) = o else { return 0 }
    id
}
func through_if_val(p: Pair) -> i32 { if val Pair { b: Probe { id }, .. } = p { id } else { -5 } }
func through_a_temporary() -> i32 {
    match (Pair { a: Probe { id: 7 }, b: Probe { id: 8 } }) { Pair { b: Probe { id }, .. } => id }
}

func main() -> i32 {
    println("{through_a_field(Pair { a: Probe { id: 3 }, b: Probe { id: 4 } })}")
    println("{through_a_payload(Some(Probe { id: 11 }))}")
    println("{through_val_else(Some(Probe { id: 12 }))}")
    println("{through_if_val(Pair { a: Probe { id: 1 }, b: Probe { id: 2 } })}")
    println("{through_a_temporary()}")
    0
}
"#;
    assert_eq!(
        crate::compile_harness::stdout_of("drop_struct_copy_paths.nr", source),
        "drop 3\ndrop 4\n4\ndrop 11\n11\ndrop 12\n12\ndrop 1\ndrop 2\n2\ndrop 7\ndrop 8\n8\n"
    );
}
