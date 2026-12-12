// End-to-end surface gaps: a string literal inside an interpolation hole, `.step(n)` on
// every iterator and `.rev()` on container iterators and array or `Vec` heads, a builtin
// method as the first `>>` stage, assignment to a `const`, and an array literal of borrows
// coerced to an array of trait objects.

use std::process::Command;

use crate::compile_harness::{CompileTest, assert_check_error, run, stdout_of};

#[test]
fn a_string_literal_nests_inside_an_interpolation_hole() {
    let source = r#"
func pick(b: bool) -> string { if b { "T" } else { "F" } }

func main() -> i32 {
    val ok = false
    val n = 5
    println("a{if ok { "yes" } else { "n{if n > 3 { "big" } else { "small" }}o" }}z")
    println("{pick(true)}{"lit"}{"x{n}y"} {"q:r"} {n:>3}")
    println("{'}'} {"\}"}")
    val block = """
        head {if ok { "1" } else { "0" }}
        {"in"} {"x{n}"}
        """
    println(block)
    0
}
"#;
    assert_eq!(
        stdout_of("surface_gaps_nested.nr", source),
        "anbigoz\nTlitx5y q:r   5\n} }\nhead 0\nin x5\n"
    );
}

#[test]
fn assigning_to_a_constant_says_it_is_one() {
    for (name, source) in [
        (
            "surface_gaps_const_module.nr",
            "const N: i32 = 1\nfunc main() -> i32 {\n    N = 2\n    0\n}\n",
        ),
        (
            "surface_gaps_const_local.nr",
            "func main() -> i32 {\n    const M: i32 = 1\n    M += 2\n    0\n}\n",
        ),
    ] {
        assert_check_error(name, source, "it is a constant, fixed at compile time");
    }
}

#[test]
fn an_array_literal_of_borrows_coerces_to_trait_objects() {
    let source = r#"
trait Shape { func area(&self) -> i32 }
struct Sq { s: i32 }
impl Shape for Sq { func area(&self) -> i32 { self.s * self.s } }
struct Rect { w: i32, h: i32 }
impl Shape for Rect { func area(&self) -> i32 { self.w * self.h } }

func total(shapes: [&dyn Shape; 3]) -> i32 {
    mut t = 0
    for s in shapes { t += s.area() }
    t
}

func main() -> i32 {
    val a = Sq { s: 3 }
    val b = Rect { w: 2, h: 5 }
    val xs: [&dyn Shape; 3] = [&a, &b, &a]
    val first: [i32; 3] = [1, 2, 3]
    val second: [i32; 2] = [4, 5]
    val views: [&[i32]; 2] = [&first, &second]
    total(xs) + total([&b, &a, &b]) + views[1].len() as i32
}
"#;
    // 9 + 10 + 9, then 10 + 9 + 10, then the second view's length.
    assert_eq!(run("surface_gaps_dyn_array.nr", source), 59);
}

#[test]
fn a_builtin_method_types_a_composition_as_its_first_stage() {
    let source = r#"
@derive(PartialEq, Debug)
struct P { x: i32 }

func main() -> i32 {
    mut v: Vec<i32> = Vec::new()
    v.push(4)
    v.push(9)
    val got = v.get >> (|o| match o { Option::Some(x) => *x, Option::None => -1 })
    mut m: HashMap<string, i32> = HashMap::new()
    m.insert("k", 3)
    val has = m.contains_key >> (|b| if b { 1 } else { 0 })
    val p = P { x: 1 }
    val same = p.eq >> (|b| if b { 1 } else { 0 })
    val a: i32 = 7
    val wrap = a.wrapping_add >> (|r| r * 2)
    val f: f64 = 2.0
    val pw = f.pow >> (|r| r as i32)
    val k: i32 = 4
    val lt = k.lt >> (|b| if b { 1 } else { 0 })
    val q = P { x: 1 }
    println("{got(1)} {got(5)} {has("k")} {same(&q)} {wrap(1)} {pw(3.0)} {lt(&9)}")
    0
}
"#;
    assert_eq!(
        stdout_of("surface_gaps_compose.nr", source),
        "9 -1 1 1 16 8 1\n"
    );
}

/// The reversed walk of `[1, 2, 3, 4, 5]` folded as digits is 54321 and its every second
/// element 531, however the walk is spelled.
#[test]
fn reversed_and_stepped_walks_agree_across_forms() {
    let source = r#"
func fold<I: Iterator<Item = &i32>>(it: I) -> i32 {
    mut t = 0
    for x in it { t = t * 10 + *x }
    t
}

func digits(v: Vec<i32>) -> i32 {
    mut t = 0
    for x in v.rev() { t = t * 10 + x }
    t
}

func main() -> i32 {
    mut v: Vec<i32> = Vec::new()
    for k in 1..=5 { v.push(k) }
    val arr = [1, 2, 3, 4, 5]

    mut head = 0
    for x in arr.rev() { head = head * 10 + x }
    mut borrowed = 0
    for x in v.iter().rev() { borrowed = borrowed * 10 + *x }
    val stored = v.iter().rev()
    val generic = fold(stored)
    mut indexed = 0
    for k in (0..v.len()).rev() { indexed = indexed * 10 + v[k] }
    val nested = if head > 0 { match arr.len() { 5 => fold(arr.iter().rev()), _ => 0 } } else { 0 }

    mut stepped = 0
    for x in v.iter().rev().step(2) { stepped = stepped * 10 + *x }
    val stride = v.iter().rev().step(2)
    val stepped_generic = fold(stride)
    mut stepped_index = 0
    for k in (0..5).rev().step(2) { stepped_index = stepped_index * 10 + arr[k] }

    println("{head} {borrowed} {generic} {indexed} {nested} {digits(v)}")
    println("{stepped} {stepped_generic} {stepped_index}")
    0
}
"#;
    assert_eq!(
        stdout_of("surface_gaps_forms.nr", source),
        "54321 54321 54321 54321 54321 54321\n531 531 531\n"
    );
}

#[test]
fn rev_walks_what_is_left_and_twice_walks_forward() {
    let source = r#"
func main() -> i32 {
    val xs = [1, 2, 3, 4, 5]
    mut it = xs.iter()
    it.next()
    mut left = 0
    for x in it.rev() { left = left * 10 + *x }
    mut both = xs.iter()
    both.next()
    mut back = both.rev()
    back.next()
    mut again = 0
    for x in back.rev() { again = again * 10 + *x }
    println("{left} {again}")
    0
}
"#;
    assert_eq!(stdout_of("surface_gaps_rev_rest.nr", source), "5432 234\n");
}

#[test]
fn step_adapts_every_iterator() {
    let source = r#"
struct Count { n: i32 }

impl Iterator for Count {
    type Item = i32
    func next(&mut self) -> Option<i32> {
        if self.n == 0 { return Option::None }
        self.n -= 1
        Option::Some(self.n)
    }
}

func main() -> i32 {
    mut own = 0
    for x in (Count { n: 7 }).step(3) { own = own * 10 + x }
    mut mapped = 0
    for x in (0..10).map(|x| x * 2).step(3) { mapped = mapped * 100 + x }
    mut chained = 0
    for (i, x) in (Count { n: 9 }).step(2).step(2).enumerate() { chained += (i as i32 + 1) * x }
    println("{own} {mapped} {chained}")
    0
}
"#;
    // 6, 3, 0; then 0, 6, 12, 18; then 8, 4, 0 weighted 1, 2, 3.
    assert_eq!(stdout_of("surface_gaps_step.nr", source), "630 61218 16\n");
}

#[test]
fn a_rev_head_consumes_its_vec_and_releases_what_it_leaves() {
    let source = r#"
func main() -> i32 {
    mut total = 0
    for round in 0..50 {
        mut names: Vec<string> = Vec::new()
        names.push("x".clone())
        names.push("yy".clone())
        names.push("zzz".clone())
        for s in names.rev() {
            if s.len() == 2 && round % 2 == 0 { break }
            total += s.len() as i32
        }
        val strs = ["p".clone(), "qq".clone()]
        for (i, n) in strs.rev().map(|s| s.len()).enumerate() { total += (i as i32) * (n as i32) }
        mut words: Vec<string> = Vec::new()
        words.push("ab".clone())
        for w in words.iter().step(2) { total += w.len() as i32 }
    }
    total % 256
}
"#;
    // Even rounds add 3, odd rounds 3 + 2 + 1; every round adds 1 * 1 and 2.
    let exit = CompileTest::new().run_leak_checked("surface_gaps_rev_drops.nr", source);
    assert_eq!(exit, (25 * 3 + 25 * 6 + 50 * 3) % 256);
}

#[test]
fn rev_and_step_refuse_what_cannot_take_them() {
    let iterator = r#"
struct Count { n: i32 }
impl Iterator for Count {
    type Item = i32
    func next(&mut self) -> Option<i32> {
        if self.n == 0 { return Option::None }
        self.n -= 1
        Option::Some(self.n)
    }
}
"#;
    for (body, expected) in [
        (
            "for x in (Count { n: 3 }).rev() { }",
            "or `xs.iter().rev()`",
        ),
        (
            "val v: Vec<i32> = Vec::new()\n    val w = v.rev()",
            "or `xs.iter().rev()`",
        ),
        ("for x in (0..9).step(3).rev() { }", "or `xs.iter().rev()`"),
        (
            "val arr = [1, 2]\n    for x in arr.step(2) { }",
            "write `xs.iter().step(n)`",
        ),
        (
            "val e = (Count { n: 2 }).step(0)",
            "must be a positive integer, found 0",
        ),
    ] {
        assert_check_error(
            "surface_gaps_refused.nr",
            &format!("{iterator}func main() -> i32 {{\n    {body}\n    0\n}}\n"),
            expected,
        );
    }
}

#[test]
fn a_zero_stride_at_run_time_panics_at_the_call() {
    let test = CompileTest::new();
    let source = r#"
func zero() -> u64 { 0 }

func main() -> i32 {
    val xs = [1, 2, 3]
    val s = xs.iter().step(zero())
    0
}
"#;
    let exe = test
        .compile(&test.write_source("surface_gaps_zero_stride.nr", source))
        .expect("compile failed");
    let output = Command::new(&exe).output().expect("run binary");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "a zero stride should abort");
    assert!(
        stderr.contains("panic: range step must be positive at "),
        "unexpected stderr: {stderr}"
    );
}
