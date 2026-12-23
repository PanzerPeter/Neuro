// End-to-end tests for newtype declarations: `newtype Name = T` creates a
// distinct nominal type wrapping `T`. Construction is `Name(value)`, the inner
// value is read via `.0`, and (unlike a transparent `type` alias) the newtype is
// not interchangeable with its inner type. These tests exercise the full pipeline:
// parse → type-check → HIR lowering → LLVM codegen → native run.
use crate::compile_harness::{CompileTest, assert_check_error, exit_code};

#[test]
fn newtype_construction_and_inner_access_run() {
    let test = CompileTest::new();
    let source = r#"
newtype Meters = i32
func main() -> i32 {
    val m: Meters = Meters(29)
    m.0
}
"#;
    let exit = test
        .compile_and_run("newtype_basic.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 29);
}

#[test]
fn newtype_crosses_function_boundaries() {
    let test = CompileTest::new();
    let source = r#"
newtype Meters = i32
func add(a: Meters, b: Meters) -> Meters {
    Meters(a.0 + b.0)
}
func main() -> i32 {
    val total: Meters = add(Meters(17), Meters(25))
    total.0
}
"#;
    let exit = test
        .compile_and_run("newtype_boundaries.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 42);
}

#[test]
fn newtype_over_float_inner_runs() {
    // A newtype forwards Copy from its inner type; an f64 wrapper works end to end.
    let test = CompileTest::new();
    let source = r#"
newtype Celsius = f64
func main() -> i32 {
    val t: Celsius = Celsius(36.5)
    val raw: f64 = t.0
    raw as i32
}
"#;
    let exit = test
        .compile_and_run("newtype_float.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 36);
}

#[test]
fn newtype_as_struct_field_runs() {
    let test = CompileTest::new();
    let source = r#"
newtype Meters = i32
newtype Seconds = i32
struct Trip {
    distance: Meters,
    duration: Seconds
}
func score(t: &Trip) -> i32 {
    t.distance.0 + t.duration.0
}
func main() -> i32 {
    val trip = Trip { distance: Meters(30), duration: Seconds(12) }
    score(&trip)
}
"#;
    let exit = test
        .compile_and_run("newtype_field.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 42);
}

/// A newtype takes `impl` blocks and trait impls as a struct does. Every `impl` on one
/// was refused as an unknown struct, so a newtype had no methods and no operators.
#[test]
fn regression_bug_078_a_newtype_takes_an_impl() {
    let test = CompileTest::new();
    let source = r#"
newtype Meters = i32
impl Meters {
    func double(&self) -> Meters { Meters(self.0 * 2) }
    func zero() -> Meters { Meters(0) }
    func grow(&mut self, d: i32) { self = Meters(self.0 + d) }
}
// Not the inner `+`: the user's impl must be the one that runs.
impl Add for Meters {
    type Output = Meters
    func add(self, rhs: Meters) -> Meters { Meters(self.0 * 10 + rhs.0) }
}
impl PartialEq for Meters {
    func eq(&self, other: &Meters) -> bool { self.0 == other.0 }
}
trait Size { func size(&self) -> i32 }
impl Size for Meters { func size(&self) -> i32 { self.0 } }
func by_bound<T: Size>(t: &T) -> i32 { t.size() }
func by_dyn(t: &dyn Size) -> i32 { t.size() }
func bump(m: &mut Meters) { m.grow(10) }
@derive(Copy, Clone)
struct Pt { x: i32, y: i32 }
newtype Flipped = Pt
impl Flipped {
    func flip(&mut self) { self = Flipped(Pt { x: self.0.y, y: self.0.x }) }
}
func main() -> i32 {
    mut m = Meters(1) + Meters(2)
    if !(m == Meters(12)) { return 1 }
    m.grow(3)
    bump(&mut m)
    if m.double().0 != 50 { return 2 }
    if Meters::zero().0 != 0 { return 3 }
    if by_bound(&m) != 25 || by_dyn(&m) != 25 { return 4 }
    mut f = Flipped(Pt { x: 1, y: 9 })
    f.flip()
    f.0.x
}
"#;
    let exit = test
        .compile_and_run("newtype_impl.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 9);
}

/// `.0` through a borrow of a newtype reads the inner value. The operand was the
/// newtype's address, which the arithmetic after it refused.
#[test]
fn regression_newtype_inner_read_through_a_borrow() {
    let test = CompileTest::new();
    let source = r#"
newtype Meters = i32
func f(m: &Meters) -> i32 { m.0 + 1 }
func main() -> i32 {
    val m = Meters(4)
    f(&m)
}
"#;
    let exit = test
        .compile_and_run("newtype_borrow_read.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 5);
}

/// `.0` of a newtype over an owning type names the newtype's own storage. A read through
/// it was spilled into a temporary that owned the buffer too (a double free), a write
/// through it landed in that copy, and moving it out left the newtype armed.
#[test]
fn regression_bug_178_inner_access_of_an_owning_newtype_is_its_place() {
    let test = CompileTest::new();
    let source = r#"
newtype Bag = Vec<i32>
struct W { v: Vec<i32> }
newtype Wrapped = W
newtype Name = string
struct P { n: Name }

impl Bag {
    func add(&mut self, x: i32) { self.0.push(x) }
    func count(&self) -> i32 { self.0.len() as i32 }
}

func fill(v: &mut Vec<i32>) { v.push(9) }
func size(b: &Bag) -> i32 { b.0.len() as i32 + b.0[0] }
func make() -> Bag {
    mut v: Vec<i32> = Vec::new()
    v.push(3)
    Bag(v)
}

func round() -> i32 {
    mut v: Vec<i32> = Vec::new()
    v.push(1)
    val b = Bag(v)
    // 1
    mut total = b.0.len() as i32
    mut w: Vec<i32> = Vec::new()
    w.push(1)
    w.push(2)
    val wr = Wrapped(W { v: w })
    // 2
    total = total + wr.0.v.len() as i32
    mut m = Bag(Vec::new())
    m.add(4)
    m.0.push(5)
    fill(&mut m.0)
    // count 3, size 3 + 4
    total = total + m.count() + size(&m)
    mut bags: Vec<Bag> = Vec::new()
    bags.push(make())
    // 1 + 3
    total = total + bags[0].0.len() as i32 + bags[0].0[0]
    // 1
    total = total + make().0.len() as i32
    val p = P { n: Name("ab" + "cd") }
    // 4
    total = total + p.n.0.len() as i32
    mut s = 0
    for x in &m.0 { s = s + *x }
    // 4 + 5 + 9
    total = total + s
    val inner = m.0
    // 3
    total + inner.len() as i32
}

func main() -> i32 {
    mut last = 0
    for i in 0..20 { last = round() }
    last
}
"#;
    let exit = test.run_leak_checked("newtype_owning_place.nr", source);
    assert_eq!(exit, 1 + 2 + 3 + 3 + 4 + 1 + 3 + 1 + 4 + 18 + 3);
}

/// Reading `.0` out of a newtype moves the inner value, as reading a tuple element
/// does, so the newtype cannot be used again, and it cannot be taken from behind a
/// borrow or out of a collection slot.
#[test]
fn regression_bug_178_moving_the_inner_value_out_is_a_move() {
    let header = "newtype Bag = Vec<i32>\n";
    assert_check_error(
        "newtype_inner_use_after_move.nr",
        &format!(
            "{header}func main() -> i32 {{\n    val b = Bag(Vec::new())\n    val inner = b.0\n    b.0.len() as i32\n}}\n"
        ),
        "use of moved value 'b'",
    );
    assert_check_error(
        "newtype_inner_move_from_borrow.nr",
        &format!(
            "{header}func f(b: &Bag) -> i32 {{\n    val v = b.0\n    v.len() as i32\n}}\nfunc main() -> i32 {{ 0 }}\n"
        ),
        "cannot move out of 'b'",
    );
    assert_check_error(
        "newtype_inner_move_from_slot.nr",
        &format!(
            "{header}func main() -> i32 {{\n    mut bags: Vec<Bag> = Vec::new()\n    bags.push(Bag(Vec::new()))\n    val v = bags[0].0\n    v.len() as i32\n}}\n"
        ),
        "out of a `Vec` slot",
    );
}

/// The same inner reads and writes through nested newtypes, a newtype over a struct with
/// `&mut self` methods, over a tuple, an `Option` and a map, and through an `if` arm, a
/// block tail and a generic closure, all agree, and the loop leaks nothing.
#[test]
fn regression_bug_178_inner_access_agrees_across_forms() {
    let test = CompileTest::new();
    let source = r#"
newtype Inner = Vec<i32>
newtype Outer = Inner
struct C { n: i32, v: Vec<i32> }
impl C {
    func bump(&mut self) {
        self.n = self.n + 1
        self.v.push(self.n)
    }
}
newtype CW = C
newtype Pair = (Vec<i32>, string)
newtype Opt = Option<Vec<i32>>
newtype M = HashMap<i32, string>

func total<T>(x: &T, f: (&T) -> i32) -> i32 { f(x) }

func main() -> i32 {
    mut acc = 0
    for i in 0..10 {
        mut v: Vec<i32> = Vec::new()
        v.push(2)
        mut o = Outer(Inner(v))
        o.0.0.push(3)
        acc = o.0.0.len() as i32
        mut c = CW(C { n: 0, v: Vec::new() })
        c.0.bump()
        c.0.bump()
        acc = acc + c.0.n + c.0.v.len() as i32
        mut pv: Vec<i32> = Vec::new()
        pv.push(1)
        val p = Pair((pv, "x" + "yz"))
        acc = acc + p.0.0.len() as i32 + p.0.1.len() as i32
        mut ov: Vec<i32> = Vec::new()
        ov.push(5)
        val op = Opt(Some(ov))
        acc = acc + match op.0 { Some(xs) => xs.len() as i32, None => 0 }
        mut m = M(HashMap::new())
        m.0.insert(1, "a" + "b")
        m.0.insert(2, "c" + "d")
        acc = acc + m.0.len() as i32
        val k = if acc > 0 { o.0.0.len() as i32 } else { 0 }
        acc = acc + k
        val q = {
            val t = o.0.0.len() as i32
            t
        }
        acc = acc + q
        acc = acc + total(&o, |x: &Outer| x.0.0.len() as i32)
        val taken = o.0
        acc = acc + taken.0.len() as i32
    }
    acc
}
"#;
    let exit = test.run_leak_checked("newtype_inner_forms.nr", source);
    assert_eq!(exit, 2 + 2 + 2 + 1 + 3 + 1 + 2 + 2 + 2 + 2 + 2);
}

/// BUG-179: a newtype built in place, or returned by a call, and only borrowed or used as a
/// `&self` receiver is released by its statement. A tensor newtype in each of those
/// positions, and a string newtype receiver, used to leak.
#[test]
fn regression_borrowed_newtype_temporary_is_released() {
    let test = crate::compile_harness::CompileTest::new();
    let exit = test.run_leak_checked(
        "newtype_temporaries.nr",
        r#"
newtype Row = Tensor<f32, [3]>
newtype Name = string

impl Row {
    func total(&self) -> f32 { self.0.sum() }
}
impl Name {
    func size(&self) -> i32 { self.0.len() as i32 }
}

func seen(r: &Row) -> i32 { 1 }
func named(n: &Name) -> i32 { n.0.len() as i32 }
func mk() -> Row { Row([1.0, 2.0, 3.0]) }
func mkn() -> Name { Name("abc".clone()) }

func main() -> i32 {
    mut n = 0
    for _ in 0..3 {
        n += seen(&Row([1.0, 1.0, 1.0]))
        n += Row([1.0, 1.0, 1.0]).total() as i32
        n += Name("abcd".clone()).size()
        n += mk().total() as i32
        n += seen(&mk())
        n += named(&Name("ab".clone()))
        n += mkn().size()
    }
    n
}
"#,
    );
    // Per round 1 + 3 + 4 + 6 + 1 + 2 + 3.
    assert_eq!(exit, 60);
}

/// BUG-187: a reference into `self` returned by a newtype's `&self` method, or by a struct's
/// `&self` method through a tensor field, points at the caller's value, not at the callee's
/// dead copy. Each form below reads it back at `-O 2`, where the dead frame showed.
#[test]
fn regression_reference_into_self_outlives_the_call() {
    let source = r#"
newtype Row = Tensor<f32, [3]>
newtype Id = i64
struct Pair { t: Tensor<f32, [3]> }

impl Row {
    func first(&self) -> &Tensor<f32, [3]> { &self.0 }
}
impl Id {
    func inner(&self) -> &i64 { &self.0 }
}
impl Pair {
    func tensor(&self) -> &Tensor<f32, [3]> { &self.t }
}

func total(t: &Tensor<f32, [3]>) -> i32 { t.sum() as i32 }
func via(r: &Row) -> i32 { r.first().sum() as i32 }
func pick<T>(x: T) -> T { x }

func main() -> i32 {
    val r = Row([1.0, 2.0, 3.0])
    val id = Id(7)
    val p = Pair { t: [2.0, 2.0, 2.0] }
    val bound = r.first()
    val f = |q: &Row| q.first().sum() as i32
    mut n = r.first().sum() as i32
    n += bound.sum() as i32
    n += total(r.first())
    n += via(&r)
    n += if n > 0 { pick(r.first()).sum() as i32 } else { 0 }
    n += f(&r)
    n += Row([1.0, 1.0, 1.0]).first().sum() as i32
    n += *id.inner() as i32
    n += total(p.tensor())
    n
}
"#;
    // Six reads of `r` at 6 each, then 3 + 7 + 6.
    let expected = 6 * 6 + 3 + 7 + 6;
    let exe = crate::compile_harness::compile_tagged(source, "bug187_self_reference", "2");
    let status = std::process::Command::new(&exe).status().expect("run");
    assert_eq!(exit_code(status), Some(expected));
    let test = crate::compile_harness::CompileTest::new();
    assert_eq!(test.run_leak_checked("bug187.nr", source), expected);
}
