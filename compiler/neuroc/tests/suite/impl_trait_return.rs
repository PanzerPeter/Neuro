// End-to-end return-position `impl Trait` over any body.
//
// The concrete type is what the body produces: a call result, a binding, an adapter
// chain, a call to another `impl Trait` function in either source order, or a generic
// instance. The caller sees that type, so the value binds, passes and iterates.

use crate::compile_harness::{CompileTest, assert_check_error, stdout_of};

/// The specification's own example: an adapter chain over a range.
#[test]
fn the_evens_adapter_chain_iterates() {
    let out = stdout_of(
        "evens.nr",
        r#"
func evens(n: u32) -> impl Iterator<Item = u32> {
    (0..n).filter(|x| x % 2 == 0)
}

func main() -> i32 {
    mut total: u32 = 0
    for x in evens(10) { total += x }
    println("{total}")
    0
}
"#,
    );
    assert_eq!(out, "20\n");
}

/// One computation, the sum of the even numbers below 10, reached five ways: a tail
/// adapter chain, a bound value returned, an `if` arm, a generic consumer and a closure.
/// Every form must print 20.
#[test]
fn equivalent_forms_agree() {
    let out = stdout_of(
        "forms.nr",
        r#"
func evens(n: u32) -> impl Iterator<Item = u32> { (0..n).filter(|x| x % 2 == 0) }

func bound(n: u32) -> impl Iterator<Item = u32> {
    val it = evens(n)
    it
}

func chosen(n: u32, odd: bool) -> impl Iterator<Item = u32> {
    if odd { (0..n).filter(|x| x % 2 == 1) } else { (0..n).filter(|x| x % 2 == 0) }
}

func sum<I: Iterator<Item = u32>>(it: I) -> u32 {
    mut t: u32 = 0
    for x in it { t += x }
    t
}

func main() -> i32 {
    val via_closure = |n: u32| sum(evens(n))
    val direct = sum(evens(10))
    val stored = evens(10)
    println("{direct} {sum(bound(10))} {sum(chosen(10, false))} {sum(stored)} {via_closure(10)}")
    0
}
"#,
    );
    assert_eq!(out, "20 20 20 20 20\n");
}

/// A call result, a binding, and a body that calls an `impl Trait` function declared
/// after it all resolve, and the adapters chain on a returned adapter.
#[test]
fn call_results_bindings_and_later_callees_resolve() {
    let out = stdout_of(
        "bodies.nr",
        r#"
trait Shape { func area(&self) -> i32 }
struct Sq { side: i32 }
impl Shape for Sq { func area(&self) -> i32 { self.side * self.side } }

func base(n: i32) -> Sq { Sq { side: n } }
func via_call(n: i32) -> impl Shape { base(n) }
func via_val(n: i32) -> impl Shape {
    val s = Sq { side: n + 1 }
    s
}
func outer(n: u32) -> impl Iterator<Item = u32> { odds(n).map(|x| x * 10) }
func odds(n: u32) -> impl Iterator<Item = u32> { (0..n).filter(|x| x % 2 == 1) }

func main() -> i32 {
    mut t: u32 = 0
    for x in outer(6) { t += x }
    println("{via_call(3).area()} {via_val(3).area()} {t}")
    0
}
"#,
    );
    assert_eq!(out, "9 16 90\n");
}

/// A generic function's `impl Trait` return is its instance's body type. This used to
/// pass the checker and then fail in lowering, which could not resolve `impl Show`.
#[test]
fn a_generic_function_returns_impl_trait() {
    let out = stdout_of(
        "generic.nr",
        r#"
trait Show { func show(&self) -> i32 }
struct S { v: i32 }
impl Show for S { func show(&self) -> i32 { self.v } }

func make<T>(x: T) -> impl Show { S { v: 7 } }

func without<I: Iterator<Item = u32>>(it: I, skip: u32) -> impl Iterator<Item = u32> {
    it.filter(move |x| *x != skip)
}

func main() -> i32 {
    mut t: u32 = 0
    for x in without(1u32..6u32, 3) { t += x }
    println("{make(1).show()} {make(true).show()} {t}")
    0
}
"#,
    );
    assert_eq!(out, "7 7 12\n");
}

/// A `move` closure owning a `string` and a `Vec` travels out inside the adapter and is
/// released once.
#[test]
fn an_adapter_owning_its_captures_is_released() {
    let exit = CompileTest::new().run_leak_checked(
        "owned.nr",
        r#"
func tagged(n: u64, tag: string) -> impl Iterator<Item = u64> {
    (0..n).filter(move |x| *x < tag.len())
}
func shifted(n: u64) -> impl Iterator<Item = u64> {
    mut v: Vec<u64> = Vec::new()
    v.push(n)
    v.push(n + 1)
    (0..n).map(move |x| x + v.len())
}
func main() -> i32 {
    mut total: u64 = 0
    mut i = 0
    while i < 20 {
        val base: string = "abcd"
        for x in tagged(10, base.clone()) { total += x }
        for x in shifted(3) { total += x }
        val unused = shifted(2)
        i += 1
    }
    (total / 20) as i32
}
"#,
    );
    // 0+1+2+3 from `tagged`, 2+3+4 from `shifted`.
    assert_eq!(exit, 15);
}

#[test]
fn a_body_depending_on_its_own_result_is_rejected() {
    assert_check_error(
        "recursive.nr",
        r#"
trait Shape { func area(&self) -> i32 }
struct Sq { side: i32 }
impl Shape for Sq { func area(&self) -> i32 { self.side } }
func f(n: i32) -> impl Shape { if n == 0 { Sq { side: 1 } } else { f(n - 1) } }
func main() -> i32 { 0 }
"#,
        "does not depend on this function's own result",
    );
}

#[test]
fn a_returned_adapter_borrowing_a_local_is_rejected() {
    assert_check_error(
        "escape.nr",
        r#"
func below(n: u64, v: Vec<u64>) -> impl Iterator<Item = u64> {
    (0..n).filter(|x| *x < v.len())
}
func main() -> i32 { 0 }
"#,
        "cannot return a reference to 'v'",
    );
}

#[test]
fn a_promised_item_type_must_match_the_body() {
    assert_check_error(
        "item.nr",
        r#"
func evens(n: u32) -> impl Iterator<Item = i32> { (0..n).filter(|x| x % 2 == 0) }
func main() -> i32 { 0 }
"#,
        "binds `Item` to u32",
    );
}

/// An inherent method returns `impl Trait` the way a function does: an associated function,
/// a `self` method, one calling a later one, and a free function calling one. A result that
/// may hold a borrow of `self` keeps the receiver borrowed.
#[test]
fn an_inherent_method_returns_impl_trait() {
    let out = stdout_of(
        "method_impl_return.nr",
        r#"
trait Shape {
    func area(&self) -> i32
}

struct Sq { s: i32 }

impl Shape for Sq {
    func area(&self) -> i32 { self.s * self.s }
}

struct Factory { base: i32, items: Vec<i32> }

impl Factory {
    func unit() -> impl Shape { Sq { s: 1 } }
    func make(&self) -> impl Shape { Sq { s: self.base } }
    func bigger(&self) -> impl Shape { self.grown(1) }
    func grown(&self, d: i32) -> impl Shape { Sq { s: self.base + d } }
    func odd(&self) -> impl Iterator<Item = &i32> { self.items.iter().filter(|x| **x % 2 == 1) }
}

func made(f: &Factory) -> impl Shape { f.make() }

func main() -> i32 {
    mut items: Vec<i32> = Vec::new()
    for i in 1..=5 { items.push(i) }
    val f = Factory { base: 3, items: items }
    mut odd = 0
    for x in f.odd() { odd += x }
    println("{Factory::unit().area()} {f.make().area()} {f.bigger().area()} {made(&f).area()} {odd}")
    0
}
"#,
    );
    assert_eq!(out, "1 9 16 9 9\n");
}

/// The borrow rules and the body checks reach a method's `impl Trait` too.
#[test]
fn an_inherent_method_impl_return_is_checked() {
    let shape = "trait Shape {\n    func area(&self) -> i32\n}\n";
    assert_check_error(
        "method_impl_return_borrow.nr",
        r#"
struct Bag { items: Vec<i32> }
impl Bag {
    func walk(&self) -> impl Iterator<Item = &i32> { self.items.iter() }
}
func main() -> i32 {
    mut b = Bag { items: Vec::new() }
    val it = b.walk()
    b.items.push(1)
    for x in it { }
    0
}
"#,
        "cannot borrow 'b' as mutable: it is already borrowed",
    );
    assert_check_error(
        "method_impl_return_wrong.nr",
        &format!(
            "{shape}struct B {{ }}\nimpl B {{\n    func bad(&self) -> impl Shape {{ 5 }}\n}}\nfunc main() -> i32 {{ 0 }}\n"
        ),
        "the `impl Shape` return type resolves to `i32`, which does not implement 'Shape'",
    );
}

/// A method of a generic `impl` and a method with type parameters of its own return the
/// body's type at each instance, an instance made by a struct field before any body is
/// read included, and a body may call an `impl Trait` function declared after it.
#[test]
fn a_generic_method_returns_impl_trait() {
    let out = stdout_of(
        "generic_method_impl_return.nr",
        r#"
trait Show { func show(&self) -> string }
trait Num { func n(&self) -> i64 }
@derive(Copy, Clone)
struct A { x: i64 }
@derive(Copy, Clone)
struct B { x: i64 }
impl Num for A { func n(&self) -> i64 { self.x } }
impl Num for B { func n(&self) -> i64 { self.x * 100 } }
struct Tag<T> { v: T }
impl<T: Num> Show for Tag<T> { func show(&self) -> string { "t{self.v.n()}" } }
struct Holder { inner: Bag<A> }
struct Bag<T> { items: Vec<T> }
impl<T: Copy + Num> Bag<T> {
    func tagged(&self, i: i64) -> impl Show { Tag { v: self.items[i] } }
    func doubled(&self) -> impl Iterator<Item = i32> { helper(self.items.len() as i32) }
    func wrap<U: Num>(&self, u: U) -> impl Show { Tag { v: u } }
}
func helper(n: i32) -> impl Iterator<Item = i32> { (0..n).map(|x| x * 2) }
func main() -> i32 {
    mut v: Vec<A> = Vec::new()
    v.push(A { x: 7 })
    v.push(A { x: 9 })
    val h = Holder { inner: Bag { items: v } }
    mut t = 0
    for x in h.inner.doubled() { t += x }
    mut w: Vec<B> = Vec::new()
    w.push(B { x: 1 })
    val b = Bag { items: w }
    println("{h.inner.tagged(1).show()} {t} {b.tagged(0).show()} {h.inner.wrap(B { x: 2 }).show()} {b.wrap(A { x: 3 }).show()}")
    0
}
"#,
    );
    assert_eq!(out, "t9 2 t100 t200 t3\n");
}

/// A trait's method returns `impl Trait`: each impl's body fixes its own hidden type, a
/// call on a concrete receiver sees it, and a call through a bound sees a type meeting the
/// named trait, `Item` binding included. A default body and a method with type parameters
/// of its own do the same.
#[test]
fn a_trait_method_returns_impl_trait() {
    let out = stdout_of(
        "trait_method_impl_return.nr",
        r#"
trait Shape { func area(&self) -> i32 }
struct Sq { side: i32 }
impl Shape for Sq { func area(&self) -> i32 { self.side * self.side } }
struct Rect { w: i32, h: i32 }
impl Shape for Rect { func area(&self) -> i32 { self.w * self.h } }
trait Maker {
    func size(&self) -> i32
    func make(&self) -> impl Shape
    func count(&self) -> impl Iterator<Item = i32>
    func plain(&self) -> impl Shape { Sq { side: self.size() } }
    func scaled<U: Shape>(&self, u: U) -> impl Shape { Sq { side: u.area() + self.size() } }
}
struct A { n: i32 }
struct B { n: i32 }
impl Maker for A {
    func size(&self) -> i32 { self.n }
    func make(&self) -> impl Shape { Sq { side: self.n } }
    func count(&self) -> impl Iterator<Item = i32> { (0..self.n).filter(|x| x % 2 == 0) }
}
impl Maker for B {
    func size(&self) -> i32 { self.n }
    func make(&self) -> impl Shape { Rect { w: self.n, h: 2 } }
    func count(&self) -> impl Iterator<Item = i32> { later(self.n) }
}
func later(n: i32) -> impl Iterator<Item = i32> { (0..n).map(|x| x + 1) }
struct G<T> { v: T, n: i32 }
impl<T> Maker for G<T> {
    func size(&self) -> i32 { self.n }
    func make(&self) -> impl Shape { Sq { side: self.n + 1 } }
    func count(&self) -> impl Iterator<Item = i32> { 0..self.n }
}
func total<M: Maker>(m: &M) -> i32 {
    mut t = m.make().area()
    for x in m.count() { t += x }
    t + m.plain().area() + m.scaled(Sq { side: 1 }).area()
}
func main() -> i32 {
    val a = A { n: 3 }
    val b = B { n: 4 }
    val g = G { v: true, n: 2 }
    println("{a.make().area()} {b.make().area()} {a.plain().area()} {a.scaled(Sq { side: 1 }).area()}")
    println("{total(&a)} {total(&b)} {total(&g)}")
    0
}
"#,
    );
    // total(a) = 9 + (0 + 2) + 9 + 16; total(b) = 8 + 10 + 16 + 25; total(g) = 9 + 1 + 4 + 9.
    assert_eq!(out, "9 8 9 16\n36 59 23\n");
}

/// One value, the area 25 of a side-5 square, reached through an `impl Trait` method four
/// ways: a trait method on a concrete receiver, through a bound, a generic impl's method,
/// and a generic method bound to a `val` and passed as an argument. All must agree.
#[test]
fn method_impl_returns_agree_across_forms() {
    let out = stdout_of(
        "method_impl_forms.nr",
        r#"
trait Shape { func area(&self) -> i32 }
struct Sq { side: i32 }
impl Shape for Sq { func area(&self) -> i32 { self.side * self.side } }
trait Maker { func make(&self) -> impl Shape }
struct M { n: i32 }
impl Maker for M { func make(&self) -> impl Shape { Sq { side: self.n } } }
struct W<T> { v: T }
impl<T> W<T> { func make(&self, n: i32) -> impl Shape { Sq { side: n } } }
struct P { }
impl P { func make<U: Shape>(&self, u: U) -> impl Shape { u } }
func through<K: Maker>(k: &K) -> i32 { k.make().area() }
func area_of<S: Shape>(s: S) -> i32 { s.area() }
func main() -> i32 {
    val m = M { n: 5 }
    val direct = m.make().area()
    val bound = through(&m)
    val generic_impl = if direct > 0 { W { v: 1.5 }.make(5).area() } else { 0 }
    val held = P { }.make(Sq { side: 5 })
    println("{direct} {bound} {generic_impl} {area_of(held)}")
    0
}
"#,
    );
    assert_eq!(out, "25 25 25 25\n");
}

/// A trait's `impl Trait` method is held to its declaration and its trait leaves dynamic
/// dispatch, and a call through a bound reaches only the named traits.
#[test]
fn a_trait_method_impl_return_is_checked() {
    let decls = "trait Shape {\n    func area(&self) -> i32\n}\nstruct Sq { side: i32 }\nimpl Shape for Sq {\n    func area(&self) -> i32 { 1 }\n}\nimpl Sq {\n    func extra(&self) -> i32 { 2 }\n}\ntrait Maker {\n    func make(&self) -> impl Shape\n}\nstruct A { }\n";
    let cases = [
        (
            "impl Maker for A {\n    func make(&self) -> Sq { Sq { side: 1 } }\n}\n",
            "the trait returns `impl Shape`, which the impl must write too",
        ),
        (
            "trait Other {\n    func o(&self) -> i32\n}\nimpl Maker for A {\n    func make(&self) -> impl Other { Sq { side: 1 } }\n}\n",
            "return type differs from the trait's `impl Shape`",
        ),
        (
            "trait Plain {\n    func p(&self) -> Sq\n}\nimpl Plain for A {\n    func p(&self) -> impl Shape { Sq { side: 1 } }\n}\n",
            "return type is `impl Shape`, which the trait does not declare",
        ),
        (
            "impl Maker for A {\n    func make(&self) -> impl Shape { 5 }\n}\n",
            "the `impl Shape` return type resolves to `i32`, which does not implement 'Shape'",
        ),
        (
            "func g(m: &dyn Maker) -> i32 { 0 }\n",
            "method 'make' returns `impl Trait`, whose type each implementor chooses",
        ),
        (
            "func f<K: Maker>(k: &K) -> i32 { k.make().extra() }\n",
            "type 'impl Shape from K::make' has no method 'extra'",
        ),
    ];
    for (i, (body, expected)) in cases.iter().enumerate() {
        assert_check_error(
            &format!("trait_impl_return_{i}.nr"),
            &format!("{decls}{body}func main() -> i32 {{ 0 }}\n"),
            expected,
        );
    }
}
