// Method and impl block tests (Phase 2)
// Covers AC1–AC6: &self methods, associated functions, call syntax, error cases.
use crate::compile_harness::{CompileTest, assert_check_error, assert_exit};

// ── AC1/AC2: &self method, compiles and returns correct value ───────────────

#[test]
fn self_method_returns_field_value() {
    let test = CompileTest::new();
    let source = r#"
struct Counter {
    value: i32
}

impl Counter {
    func get(&self) -> i32 {
        self.value
    }
}

func main() -> i32 {
    val c = Counter { value: 42 }
    return c.get()
}
"#;
    let exit_code = test
        .compile_and_run("method_get.nr", source)
        .expect("&self method should compile and run");
    assert_eq!(exit_code, 42, "get() should return 42");
}

#[test]
fn self_method_with_arithmetic() {
    let test = CompileTest::new();
    let source = r#"
struct Rect {
    width: i32,
    height: i32
}

impl Rect {
    func area(&self) -> i32 {
        self.width * self.height
    }
}

func main() -> i32 {
    val r = Rect { width: 6, height: 7 }
    return r.area()
}
"#;
    let exit_code = test
        .compile_and_run("method_area.nr", source)
        .expect("area() method should compile and run");
    assert_eq!(exit_code, 42, "6 * 7 should equal 42");
}

// ── AC2: method with explicit non-self parameters ────────────────────────────

#[test]
fn self_method_with_extra_param() {
    let test = CompileTest::new();
    let source = r#"
struct Adder {
    base: i32
}

impl Adder {
    func add(&self, n: i32) -> i32 {
        self.base + n
    }
}

func main() -> i32 {
    val a = Adder { base: 10 }
    return a.add(32)
}
"#;
    let exit_code = test
        .compile_and_run("method_extra_param.nr", source)
        .expect("method with extra param should compile and run");
    assert_eq!(exit_code, 42, "10 + 32 should equal 42");
}

// ── AC3: associated function (no self) called via TypeName::func ─────────────

#[test]
fn associated_function_compiles_and_runs() {
    let test = CompileTest::new();
    let source = r#"
struct Point {
    x: i32,
    y: i32
}

impl Point {
    func new(x: i32, y: i32) -> Point {
        Point { x: x, y: y }
    }
}

func main() -> i32 {
    val p = Point::new(10, 32)
    return p.x + p.y
}
"#;
    let exit_code = test
        .compile_and_run("assoc_func.nr", source)
        .expect("associated function should compile and run");
    assert_eq!(exit_code, 42, "10 + 32 should equal 42");
}

#[test]
fn associated_function_combined_with_method() {
    let test = CompileTest::new();
    let source = r#"
struct Point {
    x: i32,
    y: i32
}

impl Point {
    func new(x: i32, y: i32) -> Point {
        Point { x: x, y: y }
    }

    func sum(&self) -> i32 {
        self.x + self.y
    }
}

func main() -> i32 {
    val p = Point::new(20, 22)
    return p.sum()
}
"#;
    let exit_code = test
        .compile_and_run("assoc_and_method.nr", source)
        .expect("combined assoc func + method should compile and run");
    assert_eq!(exit_code, 42, "20 + 22 should equal 42");
}

// ── AC4: &mut self mutates in place; consuming self is still rejected ─────────

#[test]
fn mut_self_method_mutates_in_place() {
    let test = CompileTest::new();
    let source = r#"
struct Counter {
    value: i32
}

impl Counter {
    func increment(&mut self) {
        self.value = self.value + 1
    }

    func get(&self) -> i32 {
        self.value
    }
}

func main() -> i32 {
    mut c = Counter { value: 40 }
    c.increment()
    c.increment()
    return c.get()
}
"#;
    let exit_code = test
        .compile_and_run("mut_self.nr", source)
        .expect("&mut self method should compile and run");
    assert_eq!(exit_code, 42, "two increments of 40 should yield 42");
}

#[test]
fn mut_self_on_immutable_binding_is_rejected() {
    let test = CompileTest::new();
    let source = r#"
struct Counter {
    value: i32
}

impl Counter {
    func increment(&mut self) {
        self.value = self.value + 1
    }
}

func main() -> i32 {
    val c = Counter { value: 0 }
    c.increment()
    return 0
}
"#;
    let source_path = test.write_source("mut_self_immutable.nr", source);
    let result = test.compile(&source_path);
    assert!(
        result.is_err(),
        "calling &mut self on a val binding must be rejected"
    );
    let err = result.unwrap_err();
    assert!(
        err.contains("cannot mutably borrow 'c'"),
        "error should mention the receiver is not mutable, got: {}",
        err
    );
}

#[test]
fn mut_self_while_borrowed_is_rejected() {
    let test = CompileTest::new();
    // Calling a `&mut self` method takes an exclusive borrow, so it conflicts
    // with a live shared borrow of the same receiver.
    let source = r#"
struct Counter {
    value: i32
}

impl Counter {
    func increment(&mut self) {
        self.value = self.value + 1
    }
}

func main() -> i32 {
    mut c = Counter { value: 0 }
    val r = &c
    c.increment()
    return r.value
}
"#;
    let source_path = test.write_source("mut_self_borrowed.nr", source);
    let result = test.compile(&source_path);
    assert!(
        result.is_err(),
        "calling &mut self while shared-borrowed must be rejected"
    );
    let err = result.unwrap_err();
    assert!(
        err.contains("cannot borrow 'c' as mutable: it is already borrowed"),
        "error should mention the exclusivity conflict, got: {}",
        err
    );
}

#[test]
fn consuming_self_compiles_and_runs() {
    let test = CompileTest::new();
    let source = r#"
struct Wrapper {
    label: string,
    value: i32
}

impl Wrapper {
    func unwrap(self) -> i32 {
        self.value
    }
}

func main() -> i32 {
    val w = Wrapper { label: "unwrapping", value: 7 }
    return w.unwrap()
}
"#;
    let exit_code = test
        .compile_and_run("consuming_self.nr", source)
        .expect("a consuming `self` method should compile and run");
    assert_eq!(exit_code, 7);
}

#[test]
fn a_consumed_receiver_cannot_be_used_again() {
    let test = CompileTest::new();
    let source = r#"
struct Wrapper {
    label: string
}

impl Wrapper {
    func unwrap(self) -> string {
        self.label
    }
}

func main() -> i32 {
    val w = Wrapper { label: "gone" }
    val first = w.unwrap()
    val second = w.unwrap()
    return 0
}
"#;
    let err = test
        .check("consumed_twice.nr", source)
        .expect_err("a consumed receiver should not be reusable");
    assert!(
        err.contains("moved"),
        "error should report the move, got: {}",
        err
    );
}

#[test]
fn consuming_self_through_a_borrow_is_rejected() {
    let test = CompileTest::new();
    let source = r#"
struct Wrapper {
    label: string
}

impl Wrapper {
    func unwrap(self) -> string {
        self.label
    }
    func leak(&self) -> string {
        self.unwrap()
    }
}

func main() -> i32 {
    val w = Wrapper { label: "kept" }
    println(w.leak())
    return 0
}
"#;
    let err = test
        .check("consume_borrowed_self.nr", source)
        .expect_err("a borrowing method may not give its receiver away");
    assert!(
        err.contains("cannot move out of"),
        "error should name the borrow, got: {}",
        err
    );
}

#[test]
fn a_consuming_method_on_a_generic_struct_resolves() {
    let test = CompileTest::new();
    let source = r#"
struct Holder<T> {
    item: T
}

impl<T> Holder<T> {
    func into_item(self) -> T {
        self.item
    }
}

func main() -> i32 {
    val h = Holder { item: 9 }
    return h.into_item()
}
"#;
    let exit_code = test
        .compile_and_run("consuming_generic.nr", source)
        .expect("a generic struct's consuming method should monomorphize");
    assert_eq!(exit_code, 9);
}

// ── AC5: calling a non-existent method produces a clear error ────────────────

#[test]
fn method_not_found_is_rejected() {
    let test = CompileTest::new();
    let source = r#"
struct Point {
    x: i32,
    y: i32
}

impl Point {
    func sum(&self) -> i32 {
        self.x + self.y
    }
}

func main() -> i32 {
    val p = Point { x: 1, y: 2 }
    return p.nonexistent()
}
"#;
    let source_path = test.write_source("method_not_found.nr", source);
    let result = test.compile(&source_path);
    assert!(result.is_err(), "calling unknown method should fail");
    let err = result.unwrap_err();
    assert!(
        err.contains("type 'Point' has no method 'nonexistent'"),
        "error should mention the missing method, got: {}",
        err
    );
}

// ── AC6: existing struct tests are not regressed ─────────────────────────────
// (covered by the existing structs.rs test file running concurrently)

// ── impl block defined before its struct ─────────────────────────────────────

#[test]
fn impl_defined_after_struct() {
    let test = CompileTest::new();
    // Struct pre-registration ensures impl can reference it regardless of order.
    let source = r#"
impl Score {
    func doubled(&self) -> i32 {
        self.value * 2
    }
}

struct Score {
    value: i32
}

func main() -> i32 {
    val s = Score { value: 21 }
    return s.doubled()
}
"#;
    let exit_code = test
        .compile_and_run("impl_before_struct.nr", source)
        .expect("impl before struct should compile and run");
    assert_eq!(exit_code, 42, "21 * 2 should equal 42");
}

// ── a method called on a struct field ────────────────────────────────────────

/// A `&mut self` method reached through a field writes back into the field's storage.
/// Passing a copy instead would silently discard the mutation, which is what makes an
/// iterator adapter driving the iterator it wraps (`self.inner.next()`) work.
#[test]
fn a_mut_self_method_on_a_field_mutates_in_place() {
    let test = CompileTest::new();
    let source = r#"
@derive(Copy, Clone)
struct Counter {
    count: i32
}

impl Counter {
    func bump(&mut self) -> i32 {
        self.count = self.count + 1
        self.count
    }
}

@derive(Copy, Clone)
struct Machine {
    ticks: Counter
}

impl Machine {
    func step(&mut self) -> i32 {
        self.ticks.bump()
    }
}

func main() -> i32 {
    mut m = Machine { ticks: Counter { count: 0 } }
    val first = m.step()
    val second = m.step()
    val third = m.step()
    return first * 100 + second * 10 + third
}
"#;
    let exit_code = test
        .compile_and_run("field_method_receiver.nr", source)
        .expect("a method on a struct field should compile and run");
    assert_eq!(
        exit_code, 123,
        "the counter advances 1, 2, 3 across the calls"
    );
}

/// A `&mut self` method on an array, `Vec` or tuple element writes through to it, both
/// on an owned binding and through a `&mut` borrow. The checker accepted the call on an
/// owned array, then the backend refused the element as a receiver; through a borrow
/// the checker refused it, though `a[0].n += 1` was accepted.
#[test]
fn regression_a_mut_self_method_on_an_element_writes_through() {
    let test = CompileTest::new();
    let source = r#"
@derive(Copy, Clone)
struct C { n: i32 }
impl C { func inc(&mut self) { self.n = self.n + 1 } }
struct P { c: C }
func bump(a: &mut [C; 2], p: &mut P) {
    a[0].inc()
    p.c.inc()
}
func main() -> i32 {
    mut arr = [C { n: 1 }, C { n: 5 }]
    arr[1].inc()
    mut i = 0
    while i < 2 {
        arr[i].inc()
        i += 1
    }
    mut p = P { c: C { n: 10 } }
    bump(&mut arr, &mut p)
    mut v: Vec<C> = Vec::new()
    v.push(C { n: 20 })
    v[0].inc()
    mut t = (C { n: 30 }, 3)
    t.0.inc()
    (arr[0].n * 1000 + arr[1].n * 100 + p.c.n + v[0].n + t.0.n) % 256
}
"#;
    let exit = test
        .compile_and_run("element_receiver.nr", source)
        .expect("compile/run failed");
    // arr = [3, 7], p.c = 11, v[0] = 21, t.0 = 31: 3000 + 700 + 11 + 21 + 31.
    assert_eq!(exit, (3000 + 700 + 11 + 21 + 31) % 256);
}

/// A `&self` receiver is passed by address, so a reference into `self` survives the call.
/// It used to point at the callee's copy, which the next call overwrote.
#[test]
fn regression_bug_130_a_reference_into_self_outlives_the_call() {
    let source = r#"
struct Bag { xs: [i32; 3] }
struct View<'a> { xs: &'a [i32; 3] }
struct BagIter<'a> { xs: &'a [i32; 3], at: u64 }

impl Bag {
    func view(&self) -> View { View { xs: &self.xs } }
    func iter(&self) -> BagIter { BagIter { xs: &self.xs, at: 0 } }
}

impl<'a> Iterator for BagIter<'a> {
    type Item = i32
    func next(&mut self) -> Option<i32> {
        if self.at == 3 { return None }
        val v = self.xs[self.at]
        self.at += 1
        Some(v)
    }
}

func noise(a: i32, b: i32) -> i32 {
    val arr = [a, b, a, b]
    arr[0] + arr[3]
}

func main() -> i32 {
    val b = Bag { xs: [1, 2, 3] }
    val v = b.view()
    val n = noise(70, 80)
    mut total = 0
    for x in b.iter() { total += x }
    v.xs[1] * 10 + v.xs[2] + total
}
"#;
    let test = CompileTest::new();
    let exit = test
        .compile_and_run("self_reference.nr", source)
        .expect("compile/run failed");
    assert_eq!(exit, 29);
}

/// Every way of reaching a `&self` method: a place, a borrow, an element, a temporary, a
/// trait object, a bound, a function value and a closure.
#[test]
fn a_shared_receiver_is_lent_from_every_call_form() {
    let source = r#"
struct M { v: Vec<i32>, id: i32 }
enum E { A(i32), B(i32, i32) }
newtype I = i32

trait T {
    func val_of(&self) -> i32
    func twice(&self) -> i32 { self.val_of() * 2 }
}

impl T for M { func val_of(&self) -> i32 { self.id } }
impl T for E {
    func val_of(&self) -> i32 {
        match self {
            E::A(x) => x,
            E::B(a, b) => b
        }
    }
}

impl M {
    func get(&self) -> i32 { self.id }
    func add(&self, k: i32) -> i32 { self.get() + k }
}

impl I { func inc(&self) -> i32 { self.0 + 1 } }

func make(n: i32) -> M {
    mut v: Vec<i32> = Vec::new()
    v.push(1)
    M { v: v, id: n }
}

func through_dyn(d: &dyn T) -> i32 { d.twice() }
func through_bound<X: T>(x: &X) -> i32 { x.val_of() + x.twice() }

func main() -> i32 {
    val m = make(5)
    val r = &m
    val e = E::B(4, 1)
    mut acc = m.get() + r.add(1)
    acc += e.val_of() + e.twice()
    acc += through_dyn(&m) + through_dyn(&e)
    acc += through_bound(&m) + through_bound(&e)
    val f = M::get
    acc += f(&make(5))
    val g = |x: &M| x.get()
    acc += g(&m)
    val arr = [make(1), make(2)]
    acc += arr[1].get()
    val pair = (make(3), 1)
    acc += pair.0.get()
    mut list: Vec<M> = Vec::new()
    list.push(make(9))
    acc += list[0].get()
    acc + I(4).inc()
}
"#;
    let test = CompileTest::new();
    // 11 + 3 + 12 + 18 + 10 + 2 + 3 + 9 + 5.
    assert_eq!(test.run_leak_checked("shared_receiver.nr", source), 73);
}

#[test]
fn regression_bug_176_a_borrowing_method_called_by_path_takes_a_borrow() {
    let source = r#"
trait Area {
    func area(&self) -> i32
    func double(&self) -> i32 { self.area() * 2 }
    func grow(&mut self, by: i32)
}
struct Sq { s: i32 }
impl Area for Sq {
    func area(&self) -> i32 { self.s * self.s }
    func grow(&mut self, by: i32) { self.s += by }
}
struct H { name: string, tags: Vec<i32> }
impl H {
    func count(&self) -> i32 { self.tags.len() as i32 }
    func push(&mut self, t: i32) { self.tags.push(t) }
    func mix<T: Copy>(&self, a: &dyn Area, xs: &[i32], x: T) -> i32 {
        a.area() + xs[0] + self.count()
    }
}
struct W<I> { inner: I }
impl<I: Copy> W<I> {
    func get(&self) -> I { self.inner }
    func set(&mut self, v: I) { self.inner = v }
    func echo<U: Copy>(&self, u: U) -> U { u }
}
newtype Meters = i32
impl Meters { func get(&self) -> i32 { self.0 } }
newtype Row = Tensor<f32, [3]>
impl Row { func total(&self) -> f32 { self.0.sum() } }
enum E { A(i32), B }
impl E {
    func value(&self) -> i32 {
        match self {
            E::A(v) => v,
            E::B => 0
        }
    }
}

func make() -> H { H { name: "made".clone(), tags: Vec::new() } }
func apply(f: (&H) -> i32, h: &H) -> i32 { f(h) }
func through(h: &mut H) -> i32 {
    H::push(h, 7)
    H::count(h)
}

func main() -> i32 {
    mut n = 0
    for i in 0..3 {
        mut h = H { name: "h".clone(), tags: Vec::new() }
        H::push(&mut h, i)
        n += H::count(&h)
        val bound = {
            val r = &h
            H::count(r)
        }
        n += bound
        n += through(&mut h)
        n += match H::count(&h) {
            2 => H::count(&h),
            _ => 100
        }
        val count = H::count
        n += count(&h) + apply(H::count, &h)
        val push = H::push
        push(&mut h, 9)
        n += h.count() + (&h |> H::count) + H::count(&make())

        mut q = Sq { s: 2 }
        Sq::grow(&mut q, 1)
        n += Sq::area(&q) + Sq::double(&q)
        n += H::mix(&h, &q, &[5], 1)
        val mix = H::mix::<i64>
        n += mix(&h, &q, &[1], 2)
        n += H::mix::<bool>(&h, &q, &[2], true)

        mut w = W { inner: 3 }
        W::set(&mut w, 11)
        n += W::get(&w) + W::get::<i32>(&w)
        val get = W::get::<i32>
        val echo = W::echo::<i32, i32>
        n += get(&w) + echo(&w, 4)

        val m = Meters(5)
        val metres = Meters::get
        n += Meters::get(&m) + metres(&m) + m.get()

        val row = Row([1.0, 2.0, 3.0])
        val total = Row::total
        n += (Row::total(&row) + total(&row) + row.total()) as i32

        val e = E::A(5)
        val doubled = E::value >> |x: i32| x * 2
        n += E::value(&e) + doubled(&e)
    }
    n - 400
}
"#;
    let test = CompileTest::new();
    // Each pass: 1 + 1 + 2 + 2 + 4 + 6 + 27 + 17 + 13 + 14 + 22 + 15 + 15 + 18 + 15 = 172.
    assert_eq!(test.run_leak_checked("path_receiver.nr", source), 116);
}

#[test]
fn regression_bug_176_a_path_receiver_keeps_the_borrow_rules() {
    let prelude = "struct V { n: i32 }
impl V {
    func peek(&self) -> i32 { self.n }
    func put(&mut self, v: i32) { self.n = v }
    func view(&self) -> &i32 { &self.n }
    func pick<'a>(&self, a: &'a i32, b: &i32) -> &'a i32 { a }
}
";
    for (body, expected) in [
        ("val v = V { n: 1 }\n V::peek(v)", "expected &V, found V"),
        (
            "mut v = V { n: 1 }\n V::put(&v, 2)\n 0",
            "expected &mut V, found &V",
        ),
        (
            "val v = V { n: 1 }\n V::put(&mut v, 2)\n 0",
            "cannot mutably borrow 'v'",
        ),
        (
            "mut v = V { n: 1 }\n val r = V::view(&v)\n V::put(&mut v, 2)\n *r",
            "already borrowed",
        ),
        (
            "val v = V { n: 1 }\n mut x = 1\n val y = 2\n val r = V::pick(&v, &x, &y)\n x = 5\n *r",
            "cannot assign to 'x' while it is borrowed",
        ),
    ] {
        let source = format!("{prelude}func main() -> i32 {{\n {body}\n}}\n");
        assert_check_error("path_receiver_refused.nr", &source, expected);
    }

    // The result borrows from `x` alone, so `y` stays free to write.
    let source = format!(
        "{prelude}func main() -> i32 {{
    val v = V {{ n: 1 }}
    val x = 1
    mut y = 2
    val r = V::pick(&v, &x, &y)
    y = 5
    *r + y
}}
"
    );
    assert_exit("path_receiver_lifetimes.nr", &source, 6);
}

#[test]
fn regression_bug_176_a_borrowed_self_forwards_as_a_borrow() {
    let source = r#"
trait Area {
    func area(&self) -> i32
    func double(&self) -> i32 { Self::area(self) * 2 }
}
struct Sq { s: i32, name: string }
impl Area for Sq { func area(&self) -> i32 { self.s * self.s } }
func dynamic(a: &dyn Area) -> i32 { a.area() }
func bounded<T: Area>(a: &T) -> i32 { a.area() }
impl Sq {
    func side(&self, o: &Sq) -> i32 { o.s }
    func pick<U: Copy>(&self, u: U) -> i32 { self.s }
    func bump(&mut self) { self.s += 1 }
    func view(&self) -> &i32 { &self.s }
    func shown(&self) -> &i32 { Self::view(self) }
    func all(&self) -> i32 {
        val f = Self::area
        val g = |k: i32| Self::area(self) + k
        Self::double(self) + dynamic(self) + bounded(self) + self.side(self)
            + Self::side(self, self) + Self::pick(self, 1) + Self::pick::<bool>(self, true)
            + f(self) + (self |> Self::area) + g(0) + *Self::view(self)
    }
    func grow(&mut self) -> i32 {
        Self::bump(self)
        val before = { val r = Self::view(self)
            *r }
        self.bump()
        before + bounded(self) + Self::area(self)
    }
}
struct W<I> { inner: I }
impl<I: Copy> W<I> {
    func get(&self) -> I { self.inner }
    func set(&mut self, v: I) { self.inner = v }
    func echo<U: Copy>(&self, u: U) -> U { u }
    func read(&self) -> I { Self::get(self) }
    func more(&self) -> i32 { Self::echo(self, 4) }
    func put(&mut self, v: I) { Self::set(self, v) }
}
newtype Row = Tensor<f32, [3]>
impl Row {
    func total(&self) -> f32 { self.0.sum() }
    func twice(&self) -> f32 { Self::total(self) * 2.0 }
}

func main() -> i32 {
    mut n = 0
    for _ in 0..3 {
        mut q = Sq { s: 2, name: "q".clone() }
        n += q.all() + *q.shown()
        n += q.grow()
        mut w = W { inner: 3 }
        w.put(5)
        n += w.read() + w.more()
        val r = Row([1.0, 2.0, 3.0])
        n += r.twice() as i32
    }
    n - 250
}
"#;
    let test = CompileTest::new();
    // Each pass: (8 + 4 + 4 + 2 + 2 + 2 + 2 + 4 + 4 + 4 + 2) + 2 + (3 + 16 + 16) + 9 + 12 = 96.
    assert_eq!(test.run_leak_checked("forwarded_self.nr", source), 38);
}

#[test]
fn regression_bug_176_a_forwarded_self_keeps_the_borrow_rules() {
    let prelude = "struct V { n: i32 }
impl V {
    func view(&self) -> &i32 { &self.n }
    func put(&mut self) { self.n = 1 }
    func mix(&mut self, other: &V) -> i32 { other.n }
";
    let held = "cannot assign to 'self' while it is borrowed";
    for (method, expected) in [
        (
            "func go(&mut self) -> i32 { val r = Self::view(self)\n self.n = 9\n *r }",
            held,
        ),
        (
            "func go(&mut self) -> i32 { val r = self |> Self::view\n self.n = 9\n *r }",
            held,
        ),
        (
            "func go(&mut self) -> i32 { val f = Self::view\n val r = f(self)\n self.n = 9\n *r }",
            held,
        ),
        (
            "func go(&mut self) -> i32 { Self::mix(self, self) }",
            "already mutably borrowed",
        ),
        (
            "func go(&self) { Self::put(self) }",
            "cannot mutably borrow 'self'",
        ),
    ] {
        let source = format!("{prelude}    {method}\n}}\nfunc main() -> i32 {{ 0 }}\n");
        assert_check_error("forwarded_self_refused.nr", &source, expected);
    }
}

#[test]
fn regression_bug_181_a_bare_self_is_the_borrow_everywhere() {
    let source = r#"
struct D { v: Vec<f64>, n: i32 }
struct H<'a> { r: &'a D }
trait Sized2 {
    func width(&self) -> i32
    func same(&self) -> &Self { self }
}
impl Sized2 for D { func width(&self) -> i32 { self.n } }
func ident<T>(t: T) -> T { t }
func look(d: &D) -> i32 { d.n }

impl D {
    func tail(&self) -> &D { self }
    func early(&self) -> &D { return self }
    func grouped(&self) -> &D { (self) }
    func branch(&self) -> &D { if self.n > 1 { self } else { self } }
    func arm(&self) -> &D {
        match self.n {
            1 => self,
            _ => { self }
        }
    }
    func bound(&self) -> i32 {
        val a = self
        val b: &D = self
        a.v.len() as i32 + b.n
    }
    func held(&self) -> i32 {
        val h = H { r: self }
        val t = (self, 1)
        val l = [self, self]
        h.r.n + t.0.n + l[1].n
    }
    func passed(&self) -> i32 {
        val f = |k: i32| {
            val s = self
            s.n + k
        }
        val some = match Option::Some(self) {
            Option::Some(d) => d.n,
            Option::None => 0
        }
        ident(self).n + f(0) + some + look((self))
    }
    func copied(&self) -> i32 { (*self).n + "{self.n}".len() as i32 }
    func walked(&self) -> i32 {
        mut t = 0
        for _ in 0..2 {
            val s = self
            t += s.n
        }
        t
    }
    func again(&mut self) -> &mut D { self }
    func write(&mut self) {
        val w = self
        w.n = w.n + 1
        w.v.push(1.0)
    }
}

struct W<I> { inner: I }
impl<I> W<I> {
    func me(&self) -> &W<I> { self }
}

@derive(Copy, Clone, PartialEq)
struct P { x: i32 }
impl P {
    func twice(&self) -> i32 {
        mut p = *self
        p.x = p.x * 2
        p.x
    }
    func reset(&mut self) {
        *self = P { x: self.x + 1 }
        self = P { x: self.x + 1 }
    }
    func is(&self, other: &P) -> bool { self == other }
}

func main() -> i32 {
    mut total = 0
    for _ in 0..2 {
        mut v: Vec<f64> = Vec::new()
        v.push(4.0)
        mut d = D { v: v, n: 3 }
        total += d.tail().n + d.early().n + d.grouped().n + d.branch().n + d.arm().n
        total += d.bound() + d.held() + d.passed() + d.copied() + d.walked() + d.same().n
        d.again().n = 4
        d.write()
        total += d.n + d.v.len() as i32
        total += W { inner: 2 }.me().inner
        mut p = P { x: 3 }
        p.reset()
        total += p.twice()
        total += if p.is(&P { x: 5 }) { 1 } else { 0 }
    }
    total
}
"#;
    let test = CompileTest::new();
    // Each pass: 15 + (4 + 9 + 12 + 4 + 6 + 3) + (5 + 2) + 2 + 10 + 1 = 73.
    assert_eq!(test.run_leak_checked("bare_self.nr", source), 146);
}

#[test]
fn regression_bug_181_a_bare_self_is_not_the_value() {
    let prelude = "struct D { v: Vec<f64> }
struct H<'a> { r: &'a mut D }
func own(d: D) -> u64 { d.v.len() }
";
    let borrowed = "cannot move out of 'self'";
    for (method, expected) in [
        ("func go(&self) -> D { self }", "expected D, found &D"),
        (
            "func go(&self) -> u64 { own(self) }",
            "expected D, found &D",
        ),
        ("func go(&self) -> D { *self }", borrowed),
        ("func go(&self) -> u64 { own(*self) }", borrowed),
        (
            "func go(&mut self) -> u64 { val e = *self\n e.v.len() }",
            borrowed,
        ),
        (
            "func go(&mut self) -> u64 { val r = self\n val n = self.v.len()\n r.v.push(1.0)\n n }",
            "cannot use 'self' while it is mutably borrowed",
        ),
        (
            "func go(&mut self) -> u64 { val h = H { r: self }\n self.v.push(1.0)\n h.r.v.len() }",
            "mutably borrow",
        ),
    ] {
        let source = format!("{prelude}impl D {{\n    {method}\n}}\nfunc main() -> i32 {{ 0 }}\n");
        assert_check_error("bare_self_refused.nr", &source, expected);
    }
}
