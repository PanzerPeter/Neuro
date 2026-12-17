// End-to-end tests for one impl per trait argument list: a type implements an
// operator trait once per `Rhs`, and the operator picks the impl whose `Rhs` the right
// operand's type is.
use crate::compile_harness::CompileTest;

/// Every form of the pick, in a loop so a lost buffer would show under LeakSanitizer:
/// `M` owns a `Vec`, so each operand move and each drop is exercised. By hand:
/// c = 1 + 2*10 = 21, d = 1 + 2 = 3, e = 1 + 3*100 = 301, f = 3*2.5 = 7, g = 3*2 + 1 = 7,
/// h = 1 + 4 + 21*1000 = 21005, and `m(1) + &c` = 211 as a call argument, bound, and as
/// an `if` arm.
#[test]
fn operator_picks_impl_by_right_operand_in_every_form() {
    let test = CompileTest::new();
    let source = r#"
struct M { v: Vec<i32> }

func m(x: i32) -> M {
    mut v: Vec<i32> = Vec::new()
    v.push(x)
    return M { v: v }
}

impl Add for M {
    type Output = M
    func add(self, o: M) -> M { return m(self.v[0] + o.v[0]) }
}
impl Add<&M> for M {
    type Output = M
    func add(self, o: &M) -> M { return m(self.v[0] + o.v[0] * 10) }
}
impl Add<i64> for M {
    type Output = M
    func add(self, o: i64) -> M { return m(self.v[0] + (o as i32) * 100) }
}
impl Mul<f32> for M {
    type Output = M
    func mul(self, o: f32) -> M { return m(((self.v[0] as f32) * o) as i32) }
}
impl Mul<i32> for M {
    type Output = M
    func mul(self, o: i32) -> M { return m(self.v[0] * o + 1) }
}
impl AddAssign<i32> for M {
    func add_assign(&mut self, o: i32) { self.v[0] = self.v[0] + o }
}
impl AddAssign<&M> for M {
    func add_assign(&mut self, o: &M) { self.v[0] = self.v[0] + o.v[0] * 1000 }
}
impl PartialEq for M {
    func eq(&self, o: &M) -> bool { return self.v[0] == o.v[0] }
}
impl PartialEq<i32> for M {
    func eq(&self, o: &i32) -> bool { return self.v[0] == *o }
}

func twice<T>(f: T) -> T { return f }

func main() -> i32 {
    mut total = 0
    for i in 0..1000 {
        val b = m(2)
        val c = m(1) + &b
        val d = m(1) + b
        val e = m(1) + 3i64
        val f = m(3) * 2.5
        val g = m(3) * 2
        mut h = m(1)
        h += 4
        h += &c
        total = c.v[0] + d.v[0] + e.v[0] + f.v[0] + g.v[0] + h.v[0]
        if !(h == 21005) { return 1 }
        if !(c == m(21)) { return 2 }
        if h != 21005 { return 3 }
        val k = twice(m(1) + &c)
        val bound = m(1) + &c
        val nested = if i > 0 { m(1) + &c } else { m(0) }
        if !(k == 211) || !(bound == 211) || (i > 0 && !(nested == 211)) { return 4 }
    }
    if total != 21344 { return 5 }
    return 0
}
"#;
    assert_eq!(test.run_leak_checked("trait_args_forms.nr", source), 0);
}

/// A generic impl takes the same pick per instance.
#[test]
fn generic_type_has_one_impl_per_argument_list() {
    let test = CompileTest::new();
    let source = r#"
@derive(Copy, Clone)
struct W<T> { v: i32, t: T }
impl<T: Copy> Add for W<T> {
    type Output = W<T>
    func add(self, o: W<T>) -> W<T> { return W { v: self.v + o.v, t: self.t } }
}
impl<T: Copy> Add<i32> for W<T> {
    type Output = W<T>
    func add(self, o: i32) -> W<T> { return W { v: self.v + o * 2, t: self.t } }
}
func main() -> i32 {
    val a = W { v: 1, t: true }
    val b = a + W { v: 2, t: false }
    val c = a + 5
    val d = W { v: 3, t: 1.5 } + 1
    if b.v != 3 { return 1 }
    if c.v != 11 { return 2 }
    if d.v != 5 { return 3 }
    return 0
}
"#;
    let exit = test
        .compile_and_run("trait_args_generic.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 0);
}

#[test]
fn repeated_argument_list_is_refused_at_second_impl() {
    let test = CompileTest::new();
    let source = r#"
@derive(Copy, Clone)
struct M { v: i32 }
impl Add for M {
    type Output = M
    func add(self, o: M) -> M { return M { v: self.v + o.v } }
}
impl Add<M> for M {
    type Output = M
    func add(self, o: M) -> M { return M { v: self.v } }
}
func main() -> i32 { return 0 }
"#;
    let source_path = test.write_source("trait_args_dup.nr", source);
    let err = test
        .compile(&source_path)
        .expect_err("two impls with one argument list must not compile");
    assert!(
        err.contains("'M' already implements 'Add' with right operand 'M'") && err.contains(":8:"),
        "{err}"
    );
}

#[test]
fn right_operand_no_impl_takes_is_refused() {
    let test = CompileTest::new();
    let source = r#"
@derive(Copy, Clone)
struct M { v: i32 }
impl Sub<i32> for M {
    type Output = M
    func sub(self, o: i32) -> M { return M { v: self.v - o } }
}
impl Sub<&M> for M {
    type Output = M
    func sub(self, o: &M) -> M { return M { v: self.v - o.v } }
}
func main() -> i32 {
    val a = M { v: 1 }
    val b = a - true
    return 0
}
"#;
    let source_path = test.write_source("trait_args_none.nr", source);
    let err = test
        .compile(&source_path)
        .expect_err("an operand no impl takes must not compile");
    assert!(
        err.contains("cannot apply binary operator - to types M and bool"),
        "{err}"
    );
}

/// The method-call form picks the impl as the operator does, by its argument's type, in
/// every form and in a loop for LeakSanitizer. By hand: c = 1 + 2*10 = 21, d = 1 + 2 = 3,
/// e = 1 + 3*100 = 301, h = 1 + 4 + 21*1000 = 21005, total 21330; `m(1).add(&c)` = 211
/// through a generic, bound, and as an `if` arm.
#[test]
fn method_call_picks_impl_by_argument_in_every_form() {
    let test = CompileTest::new();
    let source = r#"
struct M { v: Vec<i32> }
func m(x: i32) -> M {
    mut v: Vec<i32> = Vec::new()
    v.push(x)
    return M { v: v }
}
impl Add for M {
    type Output = M
    func add(self, o: M) -> M { return m(self.v[0] + o.v[0]) }
}
impl Add<&M> for M {
    type Output = M
    func add(self, o: &M) -> M { return m(self.v[0] + o.v[0] * 10) }
}
impl Add<i64> for M {
    type Output = M
    func add(self, o: i64) -> M { return m(self.v[0] + (o as i32) * 100) }
}
impl AddAssign<i32> for M {
    func add_assign(&mut self, o: i32) { self.v[0] = self.v[0] + o }
}
impl AddAssign<&M> for M {
    func add_assign(&mut self, o: &M) { self.v[0] = self.v[0] + o.v[0] * 1000 }
}
impl PartialEq for M {
    func eq(&self, o: &M) -> bool { return self.v[0] == o.v[0] }
}
impl PartialEq<i32> for M {
    func eq(&self, o: &i32) -> bool { return self.v[0] == *o }
}
func twice<T>(f: T) -> T { return f }
func main() -> i32 {
    mut total = 0
    for i in 0..1000 {
        val b = m(2)
        val c = m(1).add(&b)
        val d = m(1).add(m(2))
        val e = m(1).add(3i64)
        mut h = m(1)
        h.add_assign(4)
        h.add_assign(&c)
        val want = 21005
        if !h.eq(&want) { return 1 }
        val c2 = m(21)
        if !c.eq(&c2) { return 2 }
        val k = twice(m(1).add(&c))
        val bound = m(1).add(&c)
        val nested = if i > 0 { m(1).add(&c) } else { m(0) }
        val w = 211
        if !k.eq(&w) || !bound.eq(&w) || (i > 0 && !nested.eq(&w)) { return 4 }
        total = c.v[0] + d.v[0] + e.v[0] + h.v[0]
    }
    if total != 21330 { return 5 }
    return 0
}
"#;
    assert_eq!(test.run_leak_checked("trait_args_method.nr", source), 0);
}

#[test]
fn method_argument_no_impl_takes_is_refused() {
    let test = CompileTest::new();
    let source = r#"
struct M { v: i32 }
impl Add for M {
    type Output = M
    func add(self, o: M) -> M { return M { v: self.v + o.v } }
}
impl Add<&M> for M {
    type Output = M
    func add(self, o: &M) -> M { return M { v: self.v + o.v * 10 } }
}
func main() -> i32 {
    val a = M { v: 1 }
    val c = a.add(2.5)
    return 0
}
"#;
    let source_path = test.write_source("trait_args_method_none.nr", source);
    let err = test
        .compile(&source_path)
        .expect_err("an argument no impl takes must not compile");
    assert!(err.contains("expected M, found f64"), "{err}");
}

/// A borrow of a temporary is a call argument the single-impl operator already takes. With
/// two impls the right operand picks one, and `&one(2)` used to be refused there as a borrow
/// of no place. By hand: c = d = 1 + 2*10 = 21, e = 1 + 3*10 = 31, m = 5 + 4*10 = 45, 118
/// per round, in a loop so a lost temporary shows under LeakSanitizer.
#[test]
fn regression_overloaded_operator_borrows_a_temporary_operand() {
    let test = CompileTest::new();
    let source = r#"
struct M { v: Vec<i32> }
impl Add for M {
    type Output = M
    func add(self, r: M) -> M {
        mut v = self.v
        for x in r.v { v.push(x) }
        M { v: v }
    }
}
impl Add<&M> for M {
    type Output = M
    func add(self, r: &M) -> M {
        mut v = self.v
        for i in 0..r.v.len() { v.push(r.v[i] * 10) }
        M { v: v }
    }
}
impl AddAssign for M {
    func add_assign(&mut self, r: M) {
        for x in r.v { self.v.push(x) }
    }
}
impl AddAssign<&M> for M {
    func add_assign(&mut self, r: &M) {
        for i in 0..r.v.len() { self.v.push(r.v[i] * 10) }
    }
}
func one(x: i32) -> M {
    mut v: Vec<i32> = Vec::new()
    v.push(x)
    M { v: v }
}
func total(m: &M) -> i32 {
    mut t = 0
    for i in 0..m.v.len() { t += m.v[i] }
    t
}
func main() -> i32 {
    mut sum = 0
    for k in 0..10 {
        val c = one(1) + &one(2)
        val d = one(1).add(&one(2))
        val e = one(1) + &M { v: one(3).v }
        mut m = one(5)
        m += &one(4)
        sum += total(&c) + total(&d) + total(&e) + total(&m)
    }
    sum / 10
}
"#;
    assert_eq!(
        test.run_leak_checked("trait_args_temporary.nr", source),
        118
    );
}
