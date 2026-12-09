// End-to-end tests for string interpolation and its format mini-language.
//
// Every case compiles a program that compares a rendered literal against the
// expected text and reports the first mismatch as its exit code, so a failure
// names the specifier that broke rather than just "not zero".

use crate::compile_harness::CompileTest;

/// A `check` helper plus a `main` that runs `cases` and returns the tag of the
/// first mismatching one, or 0 when they all render as expected.
fn program(bindings: &str, cases: &[(&str, &str)]) -> String {
    let mut source = String::from(
        "func check(actual: string, expected: string, tag: i32) -> i32 {\n    \
         if actual == expected { return 0 }\n    return tag\n}\n\n\
         func main() -> i32 {\n",
    );
    source.push_str(bindings);
    source.push_str("    mut bad: i32 = 0\n");
    for (index, (rendered, expected)) in cases.iter().enumerate() {
        source.push_str(&format!(
            "    if bad == 0 {{ bad = check(\"{}\", \"{}\", {}) }}\n",
            rendered,
            expected,
            index + 1
        ));
    }
    source.push_str("    return bad\n}\n");
    source
}

fn run(name: &str, bindings: &str, cases: &[(&str, &str)]) {
    let test = CompileTest::new();
    let exit_code = test
        .compile_and_run(name, &program(bindings, cases))
        .expect("compilation or execution failed");
    assert_eq!(exit_code, 0, "case {} rendered unexpectedly", exit_code);
}

#[test]
fn holes_render_bindings_and_expressions() {
    run(
        "interp_basic.nr",
        "    val name = \"Neuro\"\n    val a: i32 = 2\n    val b: i32 = 5\n",
        &[
            ("Hello, {name}!", "Hello, Neuro!"),
            ("{a} + {b} = {a + b}", "2 + 5 = 7"),
            ("{a}{b}", "25"),
            ("no holes here", "no holes here"),
            ("{a * b - 1}", "9"),
        ],
    );
}

#[test]
fn escaped_braces_render_as_literal_braces() {
    run(
        "interp_escapes.nr",
        "    val n: i32 = 1\n",
        &[
            ("\\{not a hole\\}", "\\{not a hole\\}"),
            ("a\\}b", "a\\}b"),
            ("{n}\\{n\\}", "1\\{n\\}"),
        ],
    );
}

/// An unescaped `}` outside a hole is an error, not literal text: it is what catches a
/// `{` that went missing, so the two delimiters stay symmetric.
#[test]
fn regression_an_unescaped_closing_brace_outside_a_hole_is_rejected() {
    let test = CompileTest::new();
    let source = r#"
func main() -> i32 {
    println("a}b")
    return 0
}
"#;
    let error = test
        .compile_and_run("interp_bare_close.nr", source)
        .expect_err("a bare `}` outside a hole must not compile");
    assert!(
        error.contains("unescaped `}`"),
        "expected an unescaped-brace diagnostic, got: {error}"
    );
}

#[test]
fn float_specifiers_match_the_spec_table() {
    run(
        "interp_floats.nr",
        "    val pi: f64 = 3.14159\n    val whole: f64 = 2.0\n    val tiny: f64 = 0.001\n",
        &[
            ("{pi:.2}", "3.14"),
            ("{pi:.3}", "3.142"),
            ("{pi:e}", "3.14159e0"),
            ("{pi:.2e}", "3.14e0"),
            ("{tiny:e}", "1e-3"),
            ("{whole}", "2.0"),
            ("{pi}", "3.14159"),
        ],
    );
}

/// The float renderer writes these itself, or hands a fixed one to `snprintf` (precision 20,
/// a magnitude whose digits do not fit 64 bits), where the text is the C library's: exact
/// ties round to even, a negative zero keeps its sign, and the default form switches to an
/// exponent at 1e16.
#[test]
fn float_rendering_matches_the_c_library_at_the_edges() {
    run(
        "interp_float_edges.nr",
        "    val eighth: f64 = 0.125\n    val two_half: f64 = 2.5\n    \
         val quarter_tie: f64 = 2.25\n    val zero: f64 = 0.0\n    val neg_zero: f64 = -zero\n    \
         val tiny_neg: f64 = -0.0001\n    val big: f64 = 10000000000000000.0\n    \
         val third: f64 = 1.0 / 3.0\n    val small: f64 = 0.000015\n    \
         val half_past: f64 = 1000000000000000.5\n    val huge: f64 = 100000000000000000000.0\n    \
         val narrow: f32 = 0.1f32\n",
        &[
            ("{eighth:.2}", "0.12"),
            ("{two_half:.0}", "2"),
            ("{quarter_tie:+.1}", "+2.2"),
            ("{neg_zero}", "-0.0"),
            ("{neg_zero:.2}", "-0.00"),
            ("{tiny_neg:.3}", "-0.000"),
            ("{big}", "1e+16"),
            ("{third}", "0.3333333333333333"),
            ("{third:.19}", "0.3333333333333333148"),
            ("{third:.20}", "0.33333333333333331483"),
            ("{small}", "1.5e-05"),
            ("{half_past:.6}", "1000000000000000.500000"),
            ("{huge:.2}", "100000000000000000000.00"),
            ("{narrow}", "0.1"),
            ("{narrow:.9}", "0.100000001"),
        ],
    );
}

/// `{x}` of a float prints the shortest digits that read back as the same value of its own
/// type, the nearest of that length, the even one on an exact tie, with the positional and
/// scientific layout kept and every NaN printed as `NaN`.
#[test]
fn a_float_prints_the_shortest_digits_of_its_own_type() {
    run(
        "interp_float_shortest.nr",
        "    val neighbour: f64 = 0.38747432827949524\n    val sum: f64 = 0.1 + 0.2\n    \
         val narrow: f32 = 0.039999995\n    val tie: f32 = 2.00390625\n    \
         val third: f16 = 1.0f16 / 3.0\n    val brain: bf16 = 1.0078125\n    \
         val subnormal: f64 = 5e-324\n    val largest: f32 = 3.4028235e38\n    \
         val zero: f64 = 0.0\n    val nan: f64 = zero / zero\n    val inf: f64 = 1.0 / zero\n",
        &[
            ("{neighbour}", "0.38747432827949524"),
            ("{sum}", "0.30000000000000004"),
            ("{narrow}", "0.039999995"),
            ("{tie}", "2.0039062"),
            ("{third}", "0.3333"),
            ("{brain}", "1.01"),
            ("{subnormal}", "5e-324"),
            ("{largest}", "3.4028235e+38"),
            ("{nan} {-nan} {nan:+}", "NaN NaN NaN"),
            ("{inf} {-inf} {inf:+}", "inf -inf +inf"),
            (
                "{1e15} {1e16} {0.0001} {0.00001}",
                "1000000000000000.0 1e+16 0.0001 1e-05",
            ),
            ("{narrow:>12}|{third:08}", " 0.039999995|000.3333"),
        ],
    );
}

/// One rendering written seven ways (tail, bound, `if` arm, `match` arm, generic, closure, call
/// argument) at three widths must print the same digits: `0.1 + 0.2` is 0.30000000000000004
/// in `f64`, exactly the `f32` nearest 0.3, and 0.2998046875 in `f16` (the tie at
/// 1228.5 / 4096 rounds to even), whose shortest text is 0.2998.
#[test]
fn shortest_float_digits_agree_across_equivalent_forms() {
    let out = crate::compile_harness::stdout_of(
        "interp_float_forms.nr",
        r#"
func tail<T: Numeric>(x: T) -> string { "{x}" }
func bound<T: Numeric>(x: T) -> string {
    val s = "{x}"
    return s
}
func arm(x: f32, wide: bool) -> string {
    if wide { "{x as f64}" } else { match x > 0.0 { true => "{x}", false => "negative" } }
}
func take(s: string) -> string { s }
func main() -> i32 {
    val a: f64 = 0.1 + 0.2
    val b: f32 = 0.1f32 + 0.2f32
    val c: f16 = 0.1f16 + 0.2f16
    val render = |x: f32| -> string { "{x}" }
    val pa = take("{a}")
    val pb = take("{b}")
    val pc = take("{c}")
    println("{tail(a)} {bound(a)} {pa} {a}")
    println("{tail(b)} {bound(b)} {arm(b, false)} {render(b)} {pb} {b}")
    println("{tail(c)} {bound(c)} {pc} {c}")
    println("{arm(b, true)}")
    return 0
}
"#,
    );
    assert_eq!(
        out,
        "0.30000000000000004 0.30000000000000004 0.30000000000000004 0.30000000000000004\n\
         0.3 0.3 0.3 0.3 0.3 0.3\n\
         0.2998 0.2998 0.2998 0.2998\n\
         0.30000001192092896\n"
    );
}

#[test]
fn integer_radix_specifiers_match_the_spec_table() {
    run(
        "interp_radix.nr",
        "    val n: i32 = 255\n    val neg: i32 = -1\n",
        &[
            ("{n:d}", "255"),
            ("{n:x}", "ff"),
            ("{n:X}", "FF"),
            ("{n:b}", "11111111"),
            ("{n:o}", "377"),
            // Radix rendering shows the value's own bits, so a negative `i32`
            // renders as its 32-bit two's complement, not a sign-extended `i64`.
            ("{neg:x}", "ffffffff"),
            ("{neg:b}", "11111111111111111111111111111111"),
        ],
    );
}

#[test]
fn integer_rendering_holds_at_the_width_boundaries() {
    // The digit loop that replaced `snprintf` has to get right what a C library
    // handled for free: the widest magnitude of every radix, zero (which is the one
    // value whose loop body must still run once), and `i64::MIN`, whose magnitude is
    // not representable as a positive `i64` and is reached by a wrapping negation.
    run(
        "interp_int_bounds.nr",
        concat!(
            "    val zero: i32 = 0\n",
            "    mut min: i64 = -9223372036854775807i64\n",
            "    min = min - 1i64\n",
            "    val max: i64 = 9223372036854775807i64\n",
            // `u64::MAX` has no literal spelling: the lexer carries every integer
            // literal as an `i64`, so it is built from the largest one that does.
            "    mut umax: u64 = 9223372036854775807u64\n",
            "    umax = umax * 2u64 + 1u64\n",
        ),
        &[
            ("{zero}", "0"),
            ("{zero:x}", "0"),
            ("{zero:o}", "0"),
            ("{zero:+d}", "+0"),
            ("{min}", "-9223372036854775808"),
            ("{max}", "9223372036854775807"),
            ("{max:+d}", "+9223372036854775807"),
            ("{umax}", "18446744073709551615"),
            ("{umax:x}", "ffffffffffffffff"),
            // 22 octal digits is the longest text any radix can produce, and the one
            // the renderer's scratch buffer is sized for.
            ("{umax:o}", "1777777777777777777777"),
            ("{min:x}", "8000000000000000"),
        ],
    );
}

#[test]
fn width_alignment_and_flags_pad_the_field() {
    run(
        "interp_padding.nr",
        "    val n: i32 = 255\n    val neg: i32 = -42\n    val s = \"hi\"\n",
        &[
            ("{n:8d}", "     255"),
            ("{s:<6}", "hi    "),
            ("{s:>6}", "    hi"),
            ("{s:^6}", "  hi  "),
            ("{s:^5}", " hi  "),
            ("{n:08d}", "00000255"),
            ("{n:+d}", "+255"),
            ("{neg:+d}", "-42"),
            // Zero fill goes after the sign, never in front of it.
            ("{neg:06d}", "-00042"),
            // A value already wider than the field is never truncated.
            ("{n:2d}", "255"),
        ],
    );
}

#[test]
fn non_numeric_scalars_render_and_debug_quote() {
    run(
        "interp_scalars.nr",
        "    val s = \"hi\"\n    val c: char = 'A'\n    val emoji: char = '\\u{1F600}'\n    val yes = true\n    val no = false\n",
        &[
            ("{s}", "hi"),
            ("{s:?}", "\\\"hi\\\""),
            ("{c}", "A"),
            ("{c:?}", "'A'"),
            ("{emoji}", "\\u{1F600}"),
            ("{yes} {no}", "true false"),
        ],
    );
}

#[test]
fn holes_accept_calls_fields_and_nested_blocks() {
    let test = CompileTest::new();
    let source = r#"
struct Point { x: i32, y: i32 }

func double(n: i32) -> i32 {
    return n * 2
}

func main() -> i32 {
    val p = Point { x: 3, y: 4 }
    val a: i32 = 2
    // A hole re-parses as a full expression, so struct-literal colons, call
    // parentheses, and block braces all nest inside it.
    val text = "{p.x},{p.y} {double(a)} {if a < 3 { 1 } else { 0 }} {Point { x: 9, y: 0 }.x} {'}'}"
    if text == "3,4 4 1 9 \}" {
        return 0
    }
    return 1
}
"#;
    let exit_code = test
        .compile_and_run("interp_nested.nr", source)
        .expect("compilation or execution failed");
    assert_eq!(exit_code, 0);
}

#[test]
fn interpolation_result_is_a_string_value() {
    let test = CompileTest::new();
    let source = r#"
func main() -> i32 {
    val n: i32 = 7
    val label: string = "n={n}"
    val joined = label + "!"
    return joined.len() as i32
}
"#;
    let exit_code = test
        .compile_and_run("interp_value.nr", source)
        .expect("compilation or execution failed");
    assert_eq!(exit_code, 4);
}

#[test]
fn unterminated_hole_is_rejected() {
    let test = CompileTest::new();
    let source = r#"
func main() -> i32 {
    val n: i32 = 1
    val bad = "value: {n"
    return 0
}
"#;
    let error = test
        .compile_and_run("interp_unterminated.nr", source)
        .expect_err("an unterminated hole must not compile");
    assert!(
        error.contains("never closed"),
        "expected an unterminated-hole diagnostic, got: {error}"
    );
}

#[test]
fn specifier_that_no_type_can_satisfy_is_rejected() {
    let test = CompileTest::new();
    let source = r#"
func main() -> i32 {
    val s = "text"
    val bad = "{s:x}"
    return 0
}
"#;
    let error = test
        .compile_and_run("interp_bad_spec.nr", source)
        .expect_err("hex formatting of a string must not compile");
    assert!(
        error.contains("radix formatting applies to integers"),
        "expected a spec/type mismatch diagnostic, got: {error}"
    );
}

#[test]
fn precision_on_an_integer_is_rejected() {
    let test = CompileTest::new();
    let source = r#"
func main() -> i32 {
    val n: i32 = 1
    val bad = "{n:.2}"
    return 0
}
"#;
    let error = test
        .compile_and_run("interp_int_precision.nr", source)
        .expect_err("fixed-point formatting of an integer must not compile");
    assert!(
        error.contains("apply to floats"),
        "expected a spec/type mismatch diagnostic, got: {error}"
    );
}

#[test]
fn interpolation_is_rejected_in_a_pattern() {
    let test = CompileTest::new();
    let source = r#"
func main() -> i32 {
    val n: i32 = 1
    val s = "a"
    match s {
        "{n}" => return 1,
        _ => return 0,
    }
}
"#;
    let error = test
        .compile_and_run("interp_pattern.nr", source)
        .expect_err("an interpolated literal is not a constant pattern");
    assert!(
        error.contains("not allowed in a pattern"),
        "expected a pattern diagnostic, got: {error}"
    );
}
