// End-to-end tests for named arguments on method calls, which the type checker binds once
// the receiver's type picks the method.
//
// Each program is written so that binding by the wrong declaration, or evaluating in
// declaration order, gives a different answer from the one asserted.

use crate::compile_harness::{
    CompileTest, assert_exit, compile_rejected, run, stdout_of, stdout_text,
};

/// Two types declare `get` with their parameter names in opposite orders. Each labelled call
/// binds to its own receiver's declaration, so both answer `first * 10 + second` = 12.
const TWO_GETS: &str = "struct A { v: i32 }
struct B { w: i32 }
impl A {
    func get(&self, first: i32, second: i32) -> i32 { self.v + first * 10 + second }
}
impl B {
    func get(&self, second: i32, first: i32) -> i32 { self.w + first * 10 + second }
}
func mk_a() -> A { A { v: 100 } }
";

#[test]
fn one_method_name_binds_per_receiver_type() {
    let source = format!(
        "{TWO_GETS}
func main() -> i32 {{
    val a = A {{ v: 0 }}
    val b = B {{ w: 0 }}
    val by_a = a.get(second: 2, first: 1)
    val by_b = b.get(second: 2, first: 1)
    val computed = mk_a().get(second: 2, first: 1) - 100
    val borrowed = (&b).get(first: 1, second: 2)
    if by_a != 12 {{ return 1 }}
    if by_b != 12 {{ return 2 }}
    if computed != 12 {{ return 3 }}
    if borrowed != 12 {{ return 4 }}
    0
}}
"
    );
    assert_exit("named_per_type.nr", &source, 0);
}

#[test]
fn a_bound_type_parameter_and_a_trait_object_bind_by_the_trait() {
    assert_exit(
        "named_per_trait.nr",
        "trait Scale { func scale(&self, by: i32, plus: i32) -> i32 }
struct P { x: i32 }
struct Q { y: i32 }
impl Scale for P { func scale(&self, by: i32, plus: i32) -> i32 { self.x * by + plus } }
impl Q { func scale(&self, plus: i32, by: i32) -> i32 { self.y + plus - by } }
func through<T: Scale>(t: &T) -> i32 { t.scale(plus: 1, by: 10) }
func main() -> i32 {
    val p = P { x: 4 }
    val q = Q { y: 0 }
    val d: &dyn Scale = &p
    val generic = through(&p)
    val object = d.scale(plus: 2, by: 10)
    val own = q.scale(by: 3, plus: 5)
    generic + object + own
}
",
        41 + 42 + 2,
    );
}

/// The receiver runs first, then the arguments in the order they were written: `mk b a`.
/// A method's arguments used to run in declaration order behind a computed receiver.
#[test]
fn a_computed_receiver_runs_before_its_arguments_in_source_order() {
    let out = stdout_of(
        "named_receiver_order.nr",
        "struct S { v: i32 }
impl S { func get(&self, first: i32, second: i32) -> i32 { self.v + first * 10 + second } }
func mk() -> S {
    println(\"mk\")
    S { v: 100 }
}
func a() -> i32 {
    println(\"a\")
    1
}
func b() -> i32 {
    println(\"b\")
    2
}
func main() -> i32 {
    val got = mk().get(second: b(), first: a())
    println(\"{got}\")
    0
}
",
    );
    assert_eq!(out, "mk\nb\na\n112\n");
}

/// An index receiver's bounds check runs before the arguments, as the positional call's
/// does: the out-of-bounds read panics before `b` prints.
#[test]
fn an_index_receiver_checks_its_bounds_before_the_arguments() {
    let test = CompileTest::new();
    let path = test.write_source(
        "named_index_bounds.nr",
        "struct S { v: i32 }
impl S { func get(&self, first: i32, second: i32) -> i32 { self.v + first * 10 + second } }
func a() -> i32 {
    println(\"a\")
    1
}
func b() -> i32 {
    println(\"b\")
    2
}
func main() -> i32 {
    val arr = [S { v: 1 }, S { v: 2 }]
    val i = 7
    arr[i].get(second: b(), first: a())
}
",
    );
    let exe = test.compile(&path).expect("compiles");
    let output = std::process::Command::new(&exe).output().expect("runs");
    assert!(!output.status.success(), "the index is out of bounds");
    assert_eq!(stdout_text(&output), "");
    assert!(String::from_utf8_lossy(&output.stderr).contains("out of bounds"));
}

/// An index the receiver computes runs before the arguments, and once.
#[test]
fn a_computed_receiver_index_runs_first_and_once() {
    let out = stdout_of(
        "named_receiver_index.nr",
        "struct S { v: i32 }
impl S { func add(&mut self, first: i32, second: i32) { self.v = self.v + first * 10 + second } }
func at() -> i64 {
    println(\"at\")
    1
}
func a() -> i32 {
    println(\"a\")
    1
}
func b() -> i32 {
    println(\"b\")
    2
}
func main() -> i32 {
    mut arr = [S { v: 0 }, S { v: 0 }]
    arr[at()].add(second: b(), first: a())
    println(\"{arr[1].v}\")
    0
}
",
    );
    assert_eq!(out, "at\nb\na\n12\n");
}

/// The same call written five ways agrees: a tail expression, a `val` then returned, an
/// `if` arm, through a generic, and as a closure's body passed on. `p.mix(b: 3, a: 2)` is
/// `a * 10 + b` = 23 with the receiver's `base` of 100 added.
#[test]
fn equivalent_forms_agree() {
    assert_exit(
        "named_equivalent_forms.nr",
        "trait Mix { func mix(&self, a: i32, b: i32) -> i32 }
struct P { base: i32 }
struct Q { base: i32 }
impl Mix for P { func mix(&self, a: i32, b: i32) -> i32 { self.base + a * 10 + b } }
impl Q { func mix(&self, b: i32, a: i32) -> i32 { 0 } }
func tail(p: &P) -> i32 { p.mix(b: 3, a: 2) }
func bound(p: &P) -> i32 {
    val r = p.mix(b: 3, a: 2)
    r
}
func arm(p: &P, take: bool) -> i32 { if take { p.mix(b: 3, a: 2) } else { 0 } }
func generic<T: Mix>(t: &T) -> i32 { t.mix(b: 3, a: 2) }
func apply(f: (i32) -> i32) -> i32 { f(0) }
func main() -> i32 {
    val p = P { base: 100 }
    val forms = [tail(&p), bound(&p), arm(&p, true), generic(&p), apply(|z| z + p.mix(b: 3, a: 2))]
    mut agree = 0
    for f in forms { if f == 123 { agree = agree + 1 } }
    agree
}
",
        5,
    );
}

/// A tensor builtin's labels and defaults are its own, so a program declaring a `sum` of
/// its own does not change what `.sum(keep:, axis:)` means on a tensor.
#[test]
fn a_tensor_builtin_keeps_its_labels_beside_a_program_method_of_its_name() {
    assert_exit(
        "named_tensor_beside_program.nr",
        "struct Bag { n: i32 }
impl Bag { func sum(&self, keep: i32, axis: i32) -> i32 { self.n + keep * 10 + axis } }
func main() -> i32 {
    val t: Tensor<i32, [2, 3]> = [[1, 2, 3], [4, 5, 6]]
    val rows = t.sum(keep: true, axis: 1)
    val again = (&t + &t).sum(keep: false, axis: 0)
    val bag = Bag { n: 0 }
    rows[1, 0] + again[2] + bag.sum(axis: 1, keep: 2)
}
",
        15 + 18 + 21,
    );
}

#[test]
fn a_label_the_receiver_type_does_not_declare_is_rejected() {
    let message = compile_rejected(
        "named_wrong_type.nr",
        &format!(
            "{TWO_GETS}
func main() -> i32 {{
    val a = A {{ v: 0 }}
    a.get(first: 1, third: 2)
}}
"
        ),
    );
    assert!(
        message.contains("'get' has no parameter named 'third'"),
        "unexpected diagnostic: {message}"
    );
}

#[test]
fn a_method_still_requires_its_external_labels() {
    let source = "struct R { lo: i32 }
impl R { func clamp(&self, _ v: i32, max hi: i32) -> i32 { if v > hi { hi } else { v } } }
func main() -> i32 {
    val r = R { lo: 0 }
    r.clamp(9, 4)
}
";
    let message = compile_rejected("named_method_required.nr", source);
    assert!(message.contains("must be named"), "unexpected: {message}");
    let message = compile_rejected(
        "named_method_twice.nr",
        &source.replace("r.clamp(9, 4)", "r.clamp(max: 4, max: 5)"),
    );
    assert!(message.contains("given twice"), "unexpected: {message}");
    let message = compile_rejected(
        "named_method_suppressed.nr",
        &source.replace("r.clamp(9, 4)", "r.clamp(v: 9, max: 4)"),
    );
    assert!(
        message.contains("passed positionally"),
        "unexpected: {message}"
    );
    let message = compile_rejected(
        "named_method_after.nr",
        &source.replace("r.clamp(9, 4)", "r.clamp(max: 4, 9)"),
    );
    assert!(
        message.contains("cannot follow a named one"),
        "unexpected: {message}"
    );
    assert_eq!(
        run(
            "named_method_ok.nr",
            &source.replace("r.clamp(9, 4)", "r.clamp(9, max: 4)")
        ),
        4
    );
}

#[test]
fn a_label_on_a_builtin_method_is_rejected() {
    let message = compile_rejected(
        "named_builtin_method.nr",
        "func main() -> i32 {
    val s = \"abc\"
    s.len(of: 1) as i32
}
",
    );
    assert!(
        message.contains("no declared parameter names"),
        "unexpected diagnostic: {message}"
    );
}

/// A reordered call on a computed receiver binds the receiver inside the call's own block,
/// so a method returning a borrow of it is refused rather than left dangling. In declaration
/// order the call stays in place and the borrow lives to the end of the statement.
#[test]
fn a_reordered_borrow_of_a_computed_receiver_is_refused() {
    let source = "struct B { v: [i32; 3] }
impl B {
    func pick(&self, first: i32, second: i32) -> &i32 { &self.v[first + second] }
}
func mk() -> B { B { v: [1, 2, 3] } }
func a() -> i32 { 0 }
func b() -> i32 { 1 }
func main() -> i32 {
    *mk().pick(first: a(), second: b())
}
";
    assert_exit("named_borrow_in_order.nr", source, 2);
    let message = compile_rejected(
        "named_borrow_reordered.nr",
        &source.replace("first: a(), second: b()", "second: b(), first: a()"),
    );
    assert!(
        message.contains("does not live long enough"),
        "unexpected diagnostic: {message}"
    );
}
