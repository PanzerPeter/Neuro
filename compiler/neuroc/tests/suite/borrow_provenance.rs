// Where a borrow comes from, followed through aliases, repointed references, closures,
// patterns, newtypes and temporaries. A program that lets one outlive its borrowee is refused,
// and one that does not runs clean under AddressSanitizer. Each test states one rule over
// several equivalent spellings, since these defects sat in the spelling and not in the rule.

use crate::compile_harness::{CompileTest, assert_check_error};

/// Every `(what, source, diagnostic)` is refused.
fn refused(prelude: &str, cases: &[(&str, &str, &str)]) {
    for (what, source, expected) in cases {
        let name = format!("{}.nr", what.replace([' ', '&', '\'', ','], "_"));
        assert_check_error(&name, &format!("{prelude}{source}"), expected);
    }
}

/// Every `(what, source, exit code)` runs, losing and freeing nothing twice.
fn runs(prelude: &str, cases: &[(&str, &str, i32)]) {
    for (what, source, exit) in cases {
        let name = format!("{}.nr", what.replace([' ', '&', '\'', ','], "_"));
        let got = CompileTest::new().run_leak_checked(&name, &format!("{prelude}{source}"));
        assert_eq!(got, *exit, "{what}");
    }
}

const PRELUDE_C2: &str = r#"
newtype M = Vec<i32>
newtype K = i32
enum E { A(i32), B }
struct D { n: i32 }
impl M {
    func add(&mut self, x: i32) -> &mut M { self.0.push(x)
        self
    }
    func sum(&self) -> i32 {
        mut t = 0
        for x in &self.0 { t += *x }
        t
    }
}
impl K {
    func inc(&mut self) -> &mut K { self = K(self.0 + 1)
        self
    }
}
impl D {
    func inc(&mut self) -> &mut D { self.n += 1
        self
    }
}
impl E {
    func inc(&mut self) -> &mut E { self = match self { E::A(n) => E::A(n + 1), E::B => E::B }
        self
    }
    func n(&self) -> i32 { match self { E::A(n) => n + 0, E::B => 0 } }
}
struct H<'a> { r: &'a mut M, k: &'a mut K, d: &'a mut D, e: &'a mut E }
func idm(m: &mut M) -> &mut M { m }
func mk() -> M { M(Vec::new()) }
"#;

const PRELUDE_C3: &str = r#"
struct N { a: i32, v: Vec<i32>, e: [i32; 2], s: string }
struct H<'a> { r: &'a N }
newtype W = [i32; 2]
func mk() -> N {
    mut v: Vec<i32> = Vec::new()
    v.push(5)
    N { a: 7, v: v, e: [1, 2], s: "ab" + "c" }
}
"#;

const PRELUDE_C4: &str = r#"
struct N { a: i32, v: Vec<i32>, e: [i32; 2], s: string }
struct H<'a> { r: &'a string, k: i32 }
func mk() -> N {
    mut v: Vec<i32> = Vec::new()
    v.push(5)
    N { a: 7, v: v, e: [1, 2], s: "ab" + "c" }
}
func id(n: &N) -> &N { n }
func set<'a>(h: &mut H<'a>, s: &'a string) { h.r = s }
func setr<'a>(r: &mut &'a string, s: &'a string) { *r = s }
func rd(n: &i32) -> &i32 { n }
impl N {
    func me(&self) -> &N { self }
    func me2(&mut self) -> &mut N { self }
}
"#;

const PRELUDE_C5: &str = r#"
struct N { a: i32, v: Vec<i32>, e: [i32; 2], s: string }
struct H<'a> { r: &'a string, k: i32 }
func mk() -> N {
    mut v: Vec<i32> = Vec::new()
    v.push(5)
    N { a: 7, v: v, e: [1, 2], s: "ab" + "c" }
}
func id(n: &N) -> &N { n }
func set<'a>(h: &mut H<'a>, s: &'a string) { h.r = s }
func setr<'a>(r: &mut &'a string, s: &'a string) { *r = s }
func rd(n: &i32) -> &i32 { n }
impl N {
    func me(&self) -> &N { self }
    func me2(&mut self) -> &mut N { self }
}
struct T { kids: Vec<T>, n: i32 }
func leaf(n: i32) -> T { T { kids: Vec::new(), n: n } }
func tree() -> T {
    mut a = leaf(1)
    mut b = leaf(2)
    b.kids.push(leaf(3))
    a.kids.push(b)
    a
}
"#;

const PRELUDE_C6: &str = r#"
struct N { a: i32, v: Vec<i32>, s: string }
struct H<'a> { r: &'a string, k: i32 }
enum Q<'a> { S(&'a N), Z }
newtype R = &N
struct C<'a> { n: &'a N, i: u64 }
impl<'a> C<'a> {
    func cur(&self) -> &i32 { &self.n.v[0] }
    func long(&self) -> &'a i32 { &self.n.v[0] }
}
impl<'a> Iterator for C<'a> {
    type Item = &'a i32
    func next(&mut self) -> Option<&'a i32> {
        if self.i >= self.n.v.len() { return Option::None }
        self.i += 1
        Option::Some(&self.n.v[self.i - 1])
    }
}
func mk() -> N {
    mut v: Vec<i32> = Vec::new()
    v.push(5)
    v.push(6)
    N { a: 7, v: v, s: "ab" + "c" }
}
func own(n: N) -> i32 { n.a }
func two(a: &i32, n: N) -> i32 { *a + n.a }
"#;

const PRELUDE_C7: &str = r#"
struct N { a: i32, v: Vec<i32>, s: string }
struct H<'a> { r: &'a string, k: i32 }
enum Q<'a> { S(&'a N), Z }
newtype R = &N
struct C<'a> { n: &'a N, i: u64 }
impl<'a> C<'a> {
    func cur(&self) -> &i32 { &self.n.v[0] }
    func long(&self) -> &'a i32 { &self.n.v[0] }
}
impl<'a> Iterator for C<'a> {
    type Item = &'a i32
    func next(&mut self) -> Option<&'a i32> {
        if self.i >= self.n.v.len() { return Option::None }
        self.i += 1
        Option::Some(&self.n.v[self.i - 1])
    }
}
func mk() -> N {
    mut v: Vec<i32> = Vec::new()
    v.push(5)
    v.push(6)
    N { a: 7, v: v, s: "ab" + "c" }
}
func own(n: N) -> i32 { n.a }
func two(a: &i32, n: N) -> i32 { *a + n.a }
struct V { s: string, n: N }
newtype W = N
newtype RM = &mut N
func main() -> i32 {
    val n = mk()
    mut ys = mk()
    f(&n)
}
"#;

const PRELUDE_C8: &str = r#"
struct N { a: i32, v: Vec<i32>, s: string }
newtype R = &N
newtype RM = &mut N
newtype RI = &i32
newtype RS = &string
newtype L = &[i32]
newtype RR = R
struct Hold { r: R, k: i32 }
enum E { A(R), B }
func mk() -> N {
    mut v: Vec<i32> = Vec::new()
    v.push(5)
    v.push(6)
    N { a: 7, v: v, s: "ab" + "c" }
}
func id(n: &N) -> &N { n }
func rd(q: R) -> i32 { q.0.a + q.0.v[1] }
func rb(q: &R) -> i32 { q.0.a + q.0.v[1] }
impl R {
    func a(&self) -> i32 { self.0.a }
    func v(&self, i: i32) -> i32 {
        val n = self.0
        n.v[i] + self.0.v[i] - n.v[i]
    }
    func len(&self) -> i32 { self.0.v.len() as i32 + self.0.s.len() as i32 }
    func me(&self) -> &R { self }
}
impl RM {
    func inc(&mut self) -> &mut RM { self.0.a += 1
        self.0.v.push(self.0.a)
        self
    }
    func a(&self) -> i32 { self.0.a }
}
"#;

const PRELUDE_C9: &str = r#"
struct N { a: i32, v: Vec<i32>, s: string }
struct H<'a> { r: &'a N, k: i32 }
newtype R = &N
enum E<'a> { A(&'a N), B }
func mk() -> N {
    mut v: Vec<i32> = Vec::new()
    v.push(5)
    v.push(6)
    N { a: 7, v: v, s: "ab" + "c" }
}
func th(n: &N) -> (&N, i32) { (n, 1) }
func hh(n: &N) -> H { H { r: n, k: 1 } }
func rr(n: &N) -> R { R(n) }
func aa(n: &N) -> [&N; 2] { [n, n] }
"#;

const PRELUDE_C10: &str = r#"
struct P { a: f64, b: f64, c: [f64; 2] }
impl P {
    func mix(&mut self, other: &mut f64) { self.a = self.a * 2.0
        *other = *other + 1.0
    }
    func look(&self, o: &f64) -> f64 { self.a + *o }
    func put(&mut self, o: &f64) { self.a = *o }
}
func g(p: &mut P, x: &mut f64) { *x = p.a }
func h(x: &f64, p: &mut P) { p.a = *x }
func two(x: &mut f64, y: &mut f64) { *x = *y }
func both(p: &P, x: &f64) -> f64 { p.a + *x }
func mk() -> P { P { a: 3.0, b: 1.0, c: [1.0, 2.0] } }
func main() -> i32 {
    mut p = mk()
    via(&mut p)
}
"#;

/// `b.push(x).push(y)`: each call after the first writes through the `&mut` the one before
/// it returned.
#[test]
fn regression_a_mutable_method_chain_did_not_compile() {
    runs(
        PRELUDE_C2,
        &[
            (
                "a struct",
                r#"
func main() -> i32 {
    mut d = D { n: 0 }
    d.inc().inc().inc()
    d.n
}
"#,
                3,
            ),
            (
                "an enum",
                r#"
func main() -> i32 {
    mut d = E::A(0)
    d.inc().inc().inc()
    d.n()
}
"#,
                3,
            ),
            (
                "a newtype of a number",
                r#"
func main() -> i32 {
    mut d = K(0)
    d.inc().inc().inc()
    d.0
}
"#,
                3,
            ),
            (
                "a newtype of a collection",
                r#"
func main() -> i32 {
    mut d = mk()
    d.add(1).add(2).add(3)
    d.sum()
}
"#,
                6,
            ),
            (
                "ending in a reader",
                r#"
func main() -> i32 {
    mut d = mk()
    d.add(1).add(2).add(3).sum()
}
"#,
                6,
            ),
            (
                "through a borrow a tuple holds",
                r#"
func main() -> i32 {
    mut m = mk()
    { val t = (&mut m, 1)
        t.0.add(4)
        t.0.add(5).add(6)
    }
    m.sum()
}
"#,
                15,
            ),
            (
                "on elements",
                r#"
func main() -> i32 {
    mut v: Vec<M> = Vec::new()
    v.push(mk())
    v[0].add(3).add(4)
    for m in &mut v {
        m.add(1)
        m.add(1).add(1)
    }
    mut a = [K(1), K(2)]
    a[1].inc()
    a[1].inc().inc()
    v[0].sum() * 10 + a[1].0
}
"#,
                105,
            ),
        ],
    );
}

/// A `&mut self` method of a newtype called through a borrow a field holds.
#[test]
fn regression_a_newtype_method_wrote_into_the_borrow_that_reached_it() {
    runs(
        PRELUDE_C2,
        &[(
            "through borrows a struct holds",
            r#"
func main() -> i32 {
    mut m = mk()
    mut k = K(0)
    mut d = D { n: 0 }
    mut e = E::A(0)
    { val h = H { r: &mut m, k: &mut k, d: &mut d, e: &mut e }
        h.r.add(4)
        h.r.add(1)
        h.k.inc()
        h.d.inc()
        h.e.inc()
    }
    m.sum() * 10 + k.0 + d.n + e.n()
}
"#,
            53,
        )],
    );
    runs(
        PRELUDE_C8,
        &[(
            "newtype over &mut",
            r#"
func main() -> i32 {
    mut n = mk()
    { mut q = RM(&mut n)
        q.inc().inc()
        q.0.v[0] = 1
        q.0.s = "abcd" + "e"
    }
    n.a + n.v[0] + n.v[3] + n.v.len() as i32 + n.s.len() as i32 + 1 - 0
}
"#,
            29,
        )],
    );
}

/// A borrow of an element points into the local that holds it, as a borrow of a field does.
#[test]
fn regression_an_element_of_a_local_left_the_function() {
    refused(
        PRELUDE_C3,
        &[
            (
                "local array element",
                r#"
func f(n: &N) -> &i32 {
    val a = [1, 2]
    &a[0]
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                "cannot return a reference to 'a'",
            ),
            (
                "local vec element",
                r#"
func f(n: &N) -> &i32 {
    val a = mk()
    &a.v[0]
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                "cannot return a reference to 'a'",
            ),
            (
                "local tuple element",
                r#"
func f(n: &N) -> &i32 {
    val a = (1, 2)
    &a.0
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                "cannot return a reference to 'a'",
            ),
            (
                "slot of a local reference leaving a block",
                r#"
func main() -> i32 {
    val n = mk()
    val r = { val m = &n
        &m
    }
    r.a
}
"#,
                "'m' does not live long enough",
            ),
            (
                "by-value parameter element",
                r#"
func f(a: [i32; 2], n: &N) -> &i32 { &a[1] }
func main() -> i32 {
    val n = mk()
    *f([1, 2], &n)
}
"#,
                "cannot return a reference to 'a'",
            ),
            (
                "storing a local element through &mut",
                r#"
struct S2<'a> { r: &'a i32 }
func f<'a>(s: &mut S2<'a>) {
    val a = [1, 2]
    s.r = &a[0]
}
func main() -> i32 {
    val k = 1
    mut s = S2 { r: &k }
    f(&mut s)
    *s.r
}
"#,
                "cannot store a borrow of 'a' through a reference",
            ),
            (
                "struct holding a local element",
                r#"
func f(n: &N) -> H {
    val a = [mk()]
    H { r: &a[0] }
}
func main() -> i32 {
    val n = mk()
    f(&n).r.a
}
"#,
                "cannot return a reference to 'a'",
            ),
        ],
    );
    refused(
        PRELUDE_C6,
        &[
            (
                "coalesce",
                r#"
func f(n: &N) -> &i32 {
    val k = mk()
    val o: Option<&i32> = Option::None
    o ?? &k.v[0]
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "dyn of a local element",
                r#"
trait T { func g(&self) -> i32 }
impl T for N { func g(&self) -> i32 { self.a } }
func f(n: &N) -> &dyn T {
    val k = [mk()]
    &k[0]
}
func main() -> i32 {
    val n = mk()
    f(&n).g()
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "generic local element",
                r#"
struct G<T> { x: T, y: i32 }
func f<T>(a: [T; 2], g: &T) -> &T { &a[0] }
func main() -> i32 {
    val g = mk()
    f([mk(), mk()], &g).a
}
"#,
                "cannot return a reference to 'a'",
            ),
        ],
    );
}

/// A borrow taken through a reference lives as long as what the reference points at, not as
/// long as the binding that holds the reference.
#[test]
fn regression_a_part_reached_through_a_reference_was_refused() {
    runs(
        PRELUDE_C3,
        &[
            (
                "through a tuple's reference",
                r#"
func main() -> i32 {
    val n = mk()
    val r = { val t = (&n, 1)
        &t.0.a
    }
    *r
}
"#,
                7,
            ),
            (
                "through a holder's reference",
                r#"
func f(n: &N) -> &i32 {
    val h = H { r: n }
    &h.r.a
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                7,
            ),
            (
                "deref",
                r#"
func f(n: &N) -> &i32 {
    val m = n
    &(*m).a
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                7,
            ),
            (
                "loop element of a parameter",
                r#"
func f(n: &[N]) -> &i32 {
    for x in n { if x.a == 7 { return &x.a } }
    &n[0].a
}
func main() -> i32 {
    val n = [mk()]
    *f(&n)
}
"#,
                7,
            ),
            (
                "&mut alias",
                r#"
func f(n: &mut N) -> &mut i32 {
    val m = n
    &mut m.a
}
func main() -> i32 {
    mut n = mk()
    { val r = f(&mut n)
        *r = 3
    }
    n.a
}
"#,
                3,
            ),
            (
                "chained method on tuple borrow as tail",
                r#"
impl N { func me(&self) -> &N { self } }
func main() -> i32 {
    val n = mk()
    val r = { val t = (&n, 1)
        t.0.me().me()
    }
    r.a
}
"#,
                7,
            ),
        ],
    );
    runs(
        PRELUDE_C4,
        &[
            (
                "alias part bound then returned",
                r#"
func f(n: &N) -> &i32 {
    val m = n
    val r = &m.a
    r
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                7,
            ),
            (
                "outer repointed to an outer part through an inner alias",
                r#"
func main() -> i32 {
    val k = mk()
    mut r = &k.e[0]
    { val m = &k
        r = &m.a
    }
    *r
}
"#,
                7,
            ),
            (
                "&mut part bound then returned",
                r#"
func f(n: &mut N) -> &mut i32 {
    val m = n
    val r = &mut m.a
    r
}
func main() -> i32 {
    mut n = mk()
    { val r = f(&mut n)
        *r = 3
    }
    n.a
}
"#,
                3,
            ),
            (
                "&mut method result bound then returned",
                r#"
func f(n: &mut N) -> &mut N {
    val m = n
    val r = m.me2()
    r
}
func main() -> i32 {
    mut n = mk()
    f(&mut n).a
}
"#,
                7,
            ),
            (
                "slice through alias of a parameter",
                r#"
func f(n: &[i32]) -> &[i32] {
    val m = n
    val r = m.slice(0..2)
    r
}
func main() -> i32 {
    val n = [1, 2, 3]
    f(&n).len() as i32
}
"#,
                2,
            ),
            (
                "loop element part",
                r#"
func f(n: &Vec<N>) -> &i32 {
    for x in n { val y = &x.v[0]
        return y
    }
    &n[0].a
}
func main() -> i32 {
    mut n: Vec<N> = Vec::new()
    n.push(mk())
    *f(&n)
}
"#,
                5,
            ),
            (
                "option of a part through an alias",
                r#"
func f(n: &N) -> Option<&i32> {
    val k = n
    val o = Option::Some(&k.v[0])
    o
}
func main() -> i32 {
    val n = mk()
    val Option::Some(x) = f(&n) else { return 0 }
    *x
}
"#,
                5,
            ),
        ],
    );
    runs(
        PRELUDE_C5,
        &[
            (
                "walking down",
                r#"
func deepest(t: &T) -> &T {
    mut c = t
    while c.kids.len() > 0 { c = &c.kids[0] }
    c
}
func main() -> i32 {
    val t = tree()
    deepest(&t).n
}
"#,
                3,
            ),
            (
                "walking down a local",
                r#"
func main() -> i32 {
    val t = tree()
    mut c = &t
    while c.kids.len() > 0 { c = &c.kids[0] }
    c = &t.kids[0].kids[0]
    c.n
}
"#,
                3,
            ),
        ],
    );
    runs(
        PRELUDE_C6,
        &[
            (
                "long method result of a local cursor over a parameter",
                r#"
func f(n: &N) -> &i32 {
    val c = C { n: n, i: 0 }
    val r = c.long()
    r
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                5,
            ),
            (
                "slice of a field through an alias",
                r#"
func f(n: &N) -> &[i32] {
    val k = n
    val s = k.v.slice(0..1)
    s
}
func main() -> i32 {
    val n = mk()
    f(&n)[0]
}
"#,
                5,
            ),
            (
                "slice of a field through a holder",
                r#"
func f(n: &N) -> &[i32] {
    val k = C { n: n, i: 0 }
    k.n.v.slice(0..1)
}
func main() -> i32 {
    val n = mk()
    f(&n)[0]
}
"#,
                5,
            ),
            (
                "generic alias",
                r#"
struct G<T> { x: T, y: i32 }
func f<T>(g: &G<T>) -> &T {
    val m = g
    val r = &m.x
    r
}
func main() -> i32 {
    val g = G { x: mk(), y: 1 }
    f(&g).a
}
"#,
                7,
            ),
        ],
    );
}

/// `r = r.next()` keeps what `r` borrowed.
#[test]
fn regression_a_reference_repointed_from_itself_forgot_its_borrow() {
    refused(
        PRELUDE_C4,
        &[
            (
                "repointed by its own method",
                r#"
func f(n: &N) -> &N {
    val k = mk()
    mut m = &k
    m = m.me()
    m
}
func main() -> i32 {
    val n = mk()
    f(&n).a
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "repointed by a call on itself",
                r#"
func f(n: &N) -> &N {
    val k = mk()
    mut m = &k
    m = id(m)
    m
}
func main() -> i32 {
    val n = mk()
    f(&n).a
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "move after self repoint",
                r#"
func main() -> i32 {
    val k = mk()
    mut m = &k
    m = m.me()
    val z = k
    m.a + z.a
}
"#,
                "cannot move out of 'k' while it is borrowed",
            ),
        ],
    );
    refused(
        PRELUDE_C5,
        &[(
            "holder rebuilt from itself keeps its borrow",
            r#"
func main() -> i32 {
    val s = "abc" + "d"
    mut h = H { r: &s, k: 1 }
    h = H { r: h.r, k: 2 }
    val z = s
    h.r.len() as i32
}
"#,
            "cannot move out of 's' while it is borrowed",
        )],
    );
}

/// What a closure returns may point into what it captured.
#[test]
fn regression_a_closure_result_forgot_what_the_closure_captured() {
    refused(
        PRELUDE_C4,
        &[(
            "closure capturing a local part returned",
            r#"
func f(n: &N) -> &i32 {
    val k = mk()
    val g = || &k.v[0]
    g()
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
            "cannot return a reference to 'k'",
        )],
    );
    refused(
        PRELUDE_C5,
        &[(
            "closure over a local, bound",
            r#"
func f(n: &N) -> &i32 {
    val k = mk()
    val g = || &k.v[0]
    val r = g()
    r
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
            "cannot return a reference to 'k'",
        )],
    );
}

/// A binding taken out of a method call result holds what the receiver lent.
#[test]
fn regression_a_pattern_binding_forgot_the_receivers_borrow() {
    refused(
        PRELUDE_C7,
        &[
            (
                "val else next",
                r#"
func f(n: &N) -> i32 { *g(n) }
func g(n: &N) -> &i32 {
    val k = mk()
    mut c = C { n: &k, i: 0 }
    val Option::Some(x) = c.next() else { return &n.a }
    x
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "if val next",
                r#"
func f(n: &N) -> i32 { *g(n) }
func g(n: &N) -> &i32 {
    val k = mk()
    mut c = C { n: &k, i: 0 }
    if val Option::Some(x) = c.next() { return x }
    &n.a
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "val else map get then insert",
                r#"
func f(n: &N) -> i32 {
    mut h: HashMap<i32, string> = HashMap::new()
    h.insert(1, "a" + "b")
    val Option::Some(x) = h.get(1) else { return 0 }
    h.insert(2, "c" + "d")
    x.len() as i32
}
"#,
                "cannot borrow 'h' as mutable",
            ),
            (
                "while val",
                r#"
func f(n: &N) -> i32 { *g(n) }
func g(n: &N) -> &i32 {
    val k = mk()
    mut c = C { n: &k, i: 0 }
    while val Option::Some(x) = c.next() { return x }
    &n.a
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "write through &mut slice while a block-made slice of it lives",
                r#"
func f(n: &N) -> i32 {
    mut k = [1, 2]
    val m: &mut [i32; 2] = &mut k
    val s = { m.slice(0..1) }
    m[0] = 4
    s[0]
}
"#,
                "cannot assign to 'm' while it is borrowed",
            ),
        ],
    );
}

/// The slot of such a newtype holds an address, and `.0` is that address.
#[test]
fn regression_a_newtype_over_a_reference_was_read_at_the_wrong_address() {
    runs(
        PRELUDE_C6,
        &[(
            "newtype part of a parameter",
            r#"
func f(n: &N) -> &i32 {
    val q = R(n)
    &q.0.a
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
            7,
        )],
    );
    runs(
        PRELUDE_C7,
        &[
            (
                "newtype references in every place form",
                r#"
func f(n: &N) -> i32 {
    val q = R(n)
    val a = &q.0.a
    val b = &q.0.v[1]
    val t = (R(n), 1)
    val c = &t.0.0.v[0]
    val d = q.0.v.len() as i32
    val e = R(n).0.v.len()
    val s = &q.0.s
    *a + *b + *c + d - (e as i32) + 0 * s.len() as i32
}
"#,
                18,
            ),
            (
                "newtype over &mut writes through",
                r#"
func f(n: &N) -> i32 {
    mut m = mk()
    { val q = RM(&mut m)
        q.0.a = 20
        q.0.v[0] = 3
        q.0.v.push(4)
        val r = &mut q.0.v[1]
        *r = 6
    }
    m.a + m.v[0] + m.v[1] + m.v[2]
}
"#,
                33,
            ),
        ],
    );
    runs(
        PRELUDE_C8,
        &[
            (
                "by value and by borrow",
                r#"
func main() -> i32 {
    val n = mk()
    val q = R(&n)
    val a = rd(R(&n))
    val b = rb(&q)
    if a == b { a } else { 99 }
}
"#,
                13,
            ),
            (
                "methods",
                r#"
func main() -> i32 {
    val n = mk()
    val q = R(&n)
    q.a() + q.v(0) + q.v(1) + q.len()
}
"#,
                23,
            ),
            (
                "method chain",
                r#"
func main() -> i32 {
    val n = mk()
    val q = R(&n)
    q.me().a() + q.me().me().0.a
}
"#,
                14,
            ),
            (
                "held in a struct, a tuple, an array and a Vec",
                r#"
func main() -> i32 {
    val n = mk()
    val h = Hold { r: R(&n), k: 1 }
    val t = (R(&n), 2)
    val a = [R(&n), R(&n)]
    h.r.0.v[0] + t.0.0.v[1] + a[1].0.a + a[0].len() - 4
}
"#,
                19,
            ),
            (
                "held in an enum",
                r#"
func main() -> i32 {
    val n = mk()
    val e = E::A(R(&n))
    val x = match e { E::A(r) => r.0.a, E::B => 0 }
    val y = match e { E::A(r) => r.a(), E::B => 0 }
    x + y
}
"#,
                14,
            ),
            (
                "borrow of a holder",
                r#"
func main() -> i32 {
    val n = mk()
    val h = Hold { r: R(&n), k: 1 }
    val b = &h
    val c = &h.r
    val d = &b.r.0.v
    b.r.0.a + c.0.a + b.r.a() + d.len() as i32 + c.v(0) - 3
}
"#,
                25,
            ),
        ],
    );
}

/// A collection or a string read through a borrow that a temporary holds stays its owner's.
#[test]
fn regression_a_read_through_a_temporary_s_borrow_freed_the_borrowee() {
    runs(
        PRELUDE_C9,
        &[
            (
                "fresh newtype",
                r#"
func main() -> i32 {
    val n = mk()
    R(&n).0.v.len() as i32
}
"#,
                2,
            ),
            (
                "fresh newtype from a call",
                r#"
func main() -> i32 {
    val n = mk()
    rr(&n).0.v.len() as i32
}
"#,
                2,
            ),
            (
                "fresh tuple",
                r#"
func main() -> i32 {
    val n = mk()
    (&n, 1).0.v.len() as i32
}
"#,
                2,
            ),
            (
                "fresh tuple from a call",
                r#"
func main() -> i32 {
    val n = mk()
    th(&n).0.v.len() as i32
}
"#,
                2,
            ),
            (
                "fresh struct",
                r#"
func main() -> i32 {
    val n = mk()
    H { r: &n, k: 1 }.r.v.len() as i32
}
"#,
                2,
            ),
            (
                "fresh struct from a call",
                r#"
func main() -> i32 {
    val n = mk()
    hh(&n).r.v.len() as i32 + hh(&n).r.s.len() as i32
}
"#,
                5,
            ),
            (
                "fresh array from a call",
                r#"
func main() -> i32 {
    val n = mk()
    mut i = 1
    aa(&n)[0].v.len() as i32 + aa(&n)[i].s.len() as i32
}
"#,
                5,
            ),
            (
                "elements",
                r#"
func main() -> i32 {
    val n = mk()
    hh(&n).r.v[0] + th(&n).0.v[1]
}
"#,
                11,
            ),
            (
                "mix of an owner beside a borrow",
                r#"
struct M<'a> { r: &'a N, o: string }
func mm(n: &N) -> M { M { r: n, o: "zz" + "z" } }
func main() -> i32 {
    val n = mk()
    mm(&n).r.v.len() as i32 + mm(&n).o.len() as i32 + mm(&n).r.s.len() as i32
}
"#,
                8,
            ),
        ],
    );
}

/// `p.mix(&mut p.a)` with `p: &mut P`.
#[test]
fn regression_bug_194_a_reference_was_lent_beside_a_part_of_it() {
    refused(
        PRELUDE_C10,
        &[
            (
                "method on &mut with its own part",
                r#"
func via(p: &mut P) -> i32 {
    p.mix(&mut p.a)
    0
}
"#,
                "cannot borrow 'p' as mutable",
            ),
            (
                "method on &mut with a shared part",
                r#"
func via(p: &mut P) -> i32 {
    p.put(&p.b)
    0
}
"#,
                "cannot borrow 'p' as mutable",
            ),
            (
                "call with the whole and a part",
                r#"
func via(p: &mut P) -> i32 {
    g(p, &mut p.a)
    0
}
"#,
                "cannot borrow 'p' as mutable",
            ),
            (
                "call with a part and the whole",
                r#"
func via(p: &mut P) -> i32 {
    h(&p.a, p)
    0
}
"#,
                "cannot borrow 'p' as mutable",
            ),
        ],
    );
}

/// A struct `T` beside the `T` of a library declaration.
#[test]
fn regression_bug_195_a_type_named_like_a_type_parameter() {
    runs(
        PRELUDE_C10,
        &[(
            "type named T, V, K and N in library generics",
            r#"
struct T { n: i32 }
struct V { n: i32 }
struct K { n: i32 }
func rt(p: &T) -> i32 { match Option::Some(p) { Option::Some(v) => v.n, Option::None => 0 } }
func rv(p: &V) -> i32 { match Option::Some(p) { Option::Some(v) => v.n, Option::None => 0 } }
func rk(p: &K) -> i32 {
    val o: Option<&K> = Option::Some(p)
    val Option::Some(v) = o else { return 0 }
    v.n
}
func pass<T>(t: &T) -> Option<&T> { Option::Some(t) }
func via(p: &mut P) -> i32 {
    val t = T { n: 1 }
    mut h: HashMap<i32, V> = HashMap::new()
    h.insert(1, V { n: 1 })
    mut xs: Vec<T> = Vec::new()
    xs.push(T { n: 1 })
    mut c = 0
    for x in xs.iter() { c += x.n }
    val r = match h.get(1) { Option::Some(v) => v.n, Option::None => 0 }
    val q = match pass(&t) { Option::Some(v) => v.n, Option::None => 0 }
    rt(&t) + rv(&V { n: 1 }) + rk(&K { n: 1 }) + c + r + q - 1
}
"#,
            5,
        )],
    );
}

/// Forms beside the regressions above that were right before them.
#[test]
fn an_alias_keeps_the_borrows_of_what_it_names() {
    refused(
        PRELUDE_C3,
        &[
            (
                "slot of a local reference",
                r#"
func f(n: &N) -> &&N {
    val m = n
    &m
}
func main() -> i32 {
    val n = mk()
    f(&n).a
}
"#,
                "cannot return a reference to 'm'",
            ),
            (
                "alias of a local",
                r#"
func f(n: &N) -> &i32 {
    val k = mk()
    val m = &k
    &m.a
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "holder of a local",
                r#"
func f(n: &N) -> &i32 {
    val k = mk()
    val h = H { r: &k }
    &h.r.a
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "loop element of a local",
                r#"
func f(n: &N) -> &i32 {
    val k = [mk()]
    for x in &k { return &x.a }
    &n.a
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "unnamed lifetime through an alias",
                r#"
func f<'a>(n: &'a N, o: &N) -> &'a i32 {
    val m = o
    &m.a
}
func main() -> i32 {
    val n = mk()
    *f(&n, &n)
}
"#,
                "cannot return a borrow carried by parameter 'o'",
            ),
            (
                "closure result of its own local",
                r#"
func main() -> i32 {
    val n = mk()
    val g = |k: i32| { val a = [k, 2]
        &a[0]
    }
    *g(1)
}
"#,
                "'a' does not live long enough",
            ),
            (
                "array element leaving a block",
                r#"
func main() -> i32 {
    val r = { val a = [1, 2]
        &a[0]
    }
    *r
}
"#,
                "'a' does not live long enough",
            ),
            (
                "chained method on block local",
                r#"
impl N { func me(&self) -> &N { self } }
func main() -> i32 {
    val r = { val n = mk()
        n.me().me()
    }
    r.a
}
"#,
                "'n' does not live long enough",
            ),
            (
                "break carries a local element",
                r#"
func main() -> i32 {
    val r = loop { val m = [3, 4]
        break &m[1]
    }
    *r + 1
}
"#,
                "'m' does not live long enough",
            ),
        ],
    );
    runs(
        PRELUDE_C3,
        &[
            (
                "vec element through a local alias",
                r#"
func f(n: &N) -> &i32 {
    val m = n
    &m.v[0]
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                5,
            ),
            (
                "match arm binding of a parameter",
                r#"
func f(n: &Option<(i32, i32)>, d: &i32) -> &i32 {
    val m = n
    match m { Option::Some(p) => d, Option::None => d }
}
func main() -> i32 {
    val n = Option::Some((7, 1))
    val k = 7
    *f(&n, &k)
}
"#,
                7,
            ),
            (
                "break carries a part through an alias",
                r#"
func main() -> i32 {
    val n = mk()
    val r = loop { val m = &n
        break &m.e[1]
    }
    *r + 1
}
"#,
                3,
            ),
        ],
    );
}

/// Forms beside the regressions above that were right before them.
#[test]
fn a_repointed_borrow_freezes_its_new_place() {
    refused(
        PRELUDE_C4,
        &[
            (
                "same over a local",
                r#"
func f(n: &N) -> &i32 {
    val k = mk()
    val m = &k
    val r = &m.a
    r
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "outer repointed to an inner part through alias",
                r#"
func main() -> i32 {
    val k = mk()
    mut r = &k.a
    { val z = mk()
        val m = &z
        r = &m.a
    }
    *r
}
"#,
                "'z' does not live long enough",
            ),
            (
                "move of the borrowee while a part through a dead alias lives",
                r#"
func main() -> i32 {
    val k = mk()
    mut r = &k.e[0]
    { val m = &k
        r = &m.a
    }
    val z = k
    *r + z.a
}
"#,
                "cannot move out of 'k' while it is borrowed",
            ),
            (
                "store through an alias of a holder of an inner string",
                r#"
func main() -> i32 {
    val s = "a" + "b"
    mut h = H { r: &s, k: 1 }
    { val t = "q" + "rs"
        val m = &mut h
        set(m, &t)
    }
    h.r.len() as i32
}
"#,
                "'t' does not live long enough",
            ),
            (
                "plain store into a part through an alias",
                r#"
func main() -> i32 {
    val s = "a" + "b"
    mut h = H { r: &s, k: 1 }
    { val t = "q" + "rs"
        val m = &mut h
        m.r = &t
    }
    h.r.len() as i32
}
"#,
                "'t' does not live long enough",
            ),
            (
                "&mut method result of a local",
                r#"
func f(n: &mut N) -> &mut N {
    mut k = mk()
    val m = &mut k
    val r = m.me2()
    r
}
func main() -> i32 {
    mut n = mk()
    f(&mut n).a
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "write through the alias while a part is lent",
                r#"
func main() -> i32 {
    mut k = mk()
    val m = &mut k
    val r = &m.v[0]
    m.v.push(4)
    *r
}
"#,
                "cannot borrow 'm' as mutable",
            ),
            (
                "slice through alias of a local",
                r#"
func f(n: &[i32]) -> &[i32] {
    val k = [1, 2, 3]
    val m: &[i32] = &k
    val r = m.slice(0..2)
    r
}
func main() -> i32 {
    val n = [1]
    f(&n).len() as i32
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "option of a local part",
                r#"
func f(n: &N) -> Option<&i32> {
    val k = mk()
    val o = Option::Some(&k.v[0])
    o
}
func main() -> i32 {
    val n = mk()
    val Option::Some(x) = f(&n) else { return 0 }
    *x
}
"#,
                "cannot return a reference to 'k'",
            ),
        ],
    );
}

/// Forms beside the regressions above that were right before them.
#[test]
fn a_walk_down_a_tree_keeps_its_root_borrowed() {
    refused(
        PRELUDE_C5,
        &[(
            "walking down a local, returned",
            r#"
func f(u: &T) -> &T {
    val t = tree()
    mut c = &t
    while c.kids.len() > 0 { c = &c.kids[0] }
    c
}
func main() -> i32 {
    val t = tree()
    f(&t).n
}
"#,
            "cannot return a reference to 't'",
        )],
    );
    runs(
        PRELUDE_C5,
        &[
            (
                "mutable walk",
                r#"
func main() -> i32 {
    mut t = tree()
    { mut c = &mut t
        for i in 0..2 { c = &mut c.kids[0] }
        c.n = 9
    }
    t.kids[0].kids[0].n
}
"#,
                9,
            ),
            (
                "repeated method repoint",
                r#"
func f(n: &N) -> &N {
    mut s = n
    for i in 0..3 { s = s.me() }
    s
}
func main() -> i32 {
    val n = mk()
    f(&n).a
}
"#,
                7,
            ),
            (
                "repoint leaves the old place free",
                r#"
func main() -> i32 {
    val a = mk()
    val b = 3
    mut r = &a.a
    r = if *r > 1 { &b } else { &b }
    val c = a
    *r
}
"#,
                3,
            ),
            (
                "closure over a reference parameter",
                r#"
func f(n: &N) -> &i32 {
    val g = || &n.a
    g()
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                7,
            ),
            (
                "closure over a reference parameter, bound",
                r#"
func f(n: &N) -> &i32 {
    val g = || &n.a
    val r = g()
    r
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                7,
            ),
            (
                "function parameter called",
                r#"
func f(n: &N, g: (&N) -> &i32) -> &i32 { g(n) }
func main() -> i32 {
    val n = mk()
    *f(&n, |x: &N| &x.v[0])
}
"#,
                5,
            ),
            (
                "holder rebuilt from itself",
                r#"
func main() -> i32 {
    val s = "abc" + "d"
    mut h = H { r: &s, k: 1 }
    for i in 0..3 { h = H { r: h.r, k: h.k + 1 } }
    h.k + h.r.len() as i32
}
"#,
                8,
            ),
            (
                "match-chosen self repoint",
                r#"
func f(a: &N, b: &N) -> &N {
    mut best = a
    for i in 0..2 { best = match i { 0 => b, _ => best } }
    best
}
func main() -> i32 {
    val n = mk()
    f(&n, &n).a
}
"#,
                7,
            ),
            (
                "closure over &mut param",
                r#"
func f(n: &mut N) -> &i32 {
    val g = || &n.a
    g()
}
func main() -> i32 {
    mut n = mk()
    *f(&mut n)
}
"#,
                7,
            ),
            (
                "closure over &mut param, bound",
                r#"
func f(n: &mut N) -> &i32 {
    val g = || &n.a
    val r = g()
    r
}
func main() -> i32 {
    mut n = mk()
    *f(&mut n)
}
"#,
                7,
            ),
        ],
    );
}

/// Forms beside the regressions above that were right before them.
#[test]
fn a_value_holding_a_borrow_carries_it_out() {
    refused(
        PRELUDE_C6,
        &[
            (
                "element borrow then move in one argument list",
                r#"
func main() -> i32 {
    val k = mk()
    two(&k.v[0], k)
}
"#,
                "cannot move out of 'k' while it is borrowed",
            ),
            (
                "alias part then move in one argument list",
                r#"
func main() -> i32 {
    val k = mk()
    val m = &k
    two(&m.v[0], k)
}
"#,
                "cannot move out of 'k' while it is borrowed",
            ),
            (
                "match payload of a local",
                r#"
func f(n: &N) -> &N {
    val k = mk()
    val q = Q::S(&k)
    match q { Q::S(r) => r, Q::Z => n }
}
func main() -> i32 {
    val n = mk()
    f(&n).a
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "part of a match payload of a local",
                r#"
func f(n: &N) -> &i32 {
    val k = mk()
    val q = Q::S(&k)
    match q { Q::S(r) => &r.a, Q::Z => &n.a }
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "part of an owned payload of a local",
                r#"
func f(n: &N) -> &i32 {
    val o = Option::Some(4)
    match o { Option::Some(r) => &r, Option::None => &n.a }
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                "'r' does not live long enough",
            ),
            (
                "iterator item of a local",
                r#"
func f(n: &N) -> &i32 {
    val k = mk()
    mut c = C { n: &k, i: 0 }
    val Option::Some(x) = c.next() else { return &n.a }
    x
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "elided method result of a local cursor",
                r#"
func f(n: &N) -> &i32 {
    val c = C { n: n, i: 0 }
    val r = c.cur()
    r
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                "cannot return a reference to 'c'",
            ),
            (
                "vec of borrows of a local",
                r#"
func f(n: &N) -> &N {
    val k = mk()
    mut v = [n, n]
    v[0] = &k
    v[0]
}
func main() -> i32 {
    val n = mk()
    f(&n).a
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "push of a local part through a parameter's vec",
                r#"
func f(v: &mut Vec<H>, n: &N) {
    val k = mk()
    v.push(H { r: &k.s, k: 1 })
}
func main() -> i32 { 0 }
"#,
                "cannot store a borrow of 'k' through a reference",
            ),
            (
                "if val binding of a local",
                r#"
func f(n: &N) -> &i32 {
    val k = mk()
    if val Option::Some(x) = Option::Some(&k.v[1]) { return x }
    &n.a
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "destructured",
                r#"
func f(n: &N) -> &i32 {
    val k = mk()
    val (x, y) = (&k.v[0], 1)
    x
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "block-made closure result bound outside",
                r#"
func main() -> i32 {
    val r = { val k = mk()
        val g = || &k.v[0]
        g()
    }
    *r
}
"#,
                "'k' does not live long enough",
            ),
            (
                "closure value called after borrowee moved",
                r#"
func main() -> i32 {
    val k = mk()
    val g = || &k.v[0]
    val r = g()
    val z = own(k)
    *r + z
}
"#,
                "cannot move out of 'k' while it is borrowed",
            ),
            (
                "break out with closure result",
                r#"
func main() -> i32 {
    val r = loop { val k = mk()
        val g = || &k.v[0]
        break g()
    }
    *r
}
"#,
                "'k' does not live long enough",
            ),
            (
                "mut repoint in a loop, then the borrowee is pushed to",
                r#"
func main() -> i32 {
    mut k = mk()
    mut r = &k.v[0]
    r = if *r > 9 { &k.a } else { r }
    k.v.push(1)
    *r
}
"#,
                "cannot borrow 'k' as mutable",
            ),
            (
                "mut repoint in a loop body to a body local through self",
                r#"
func main() -> i32 {
    val n = mk()
    mut r = &n
    for i in 0..2 {
        val k = mk()
        r = if i == 0 { r } else { &k }
    }
    r.a
}
"#,
                "'k' does not live long enough",
            ),
            (
                "slice of a local vec field",
                r#"
func f(n: &N) -> &[i32] {
    val k = mk()
    k.v.slice(0..1)
}
func main() -> i32 {
    val n = mk()
    f(&n)[0]
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "string view of a local",
                r#"
func f(n: &N) -> &string {
    val k = mk()
    val s = k.s.slice(0..1)
    s
}
func main() -> i32 {
    val n = mk()
    f(&n).len() as i32
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "generic local field",
                r#"
struct G<T> { x: T, y: i32 }
func f<T>(a: G<T>, g: &T) -> &T {
    val r = &a.x
    r
}
func main() -> i32 {
    val g = mk()
    f(G { x: mk(), y: 1 }, &g).a
}
"#,
                "cannot return a reference to 'a'",
            ),
        ],
    );
    runs(
        PRELUDE_C6,
        &[
            (
                "match payload of a parameter",
                r#"
func f(n: &N) -> &N {
    val q = Q::S(n)
    match q { Q::S(r) => r, Q::Z => n }
}
func main() -> i32 {
    val n = mk()
    f(&n).a
}
"#,
                7,
            ),
            (
                "part of a match payload of a parameter",
                r#"
func f(n: &N) -> &i32 {
    val q = Q::S(n)
    match q { Q::S(r) => &r.a, Q::Z => &n.a }
}
func main() -> i32 {
    val n = mk()
    *f(&n)
}
"#,
                7,
            ),
            (
                "generic param method, tuple of refs",
                r#"
func f(t: (&N, &N)) -> &i32 { &t.1.a }
func main() -> i32 {
    val g = mk()
    *f((&g, &g))
}
"#,
                7,
            ),
        ],
    );
}

/// Forms beside the regressions above that were right before them.
#[test]
fn a_pattern_binding_freezes_its_source() {
    refused(
        PRELUDE_C7,
        &[
            (
                "match next",
                r#"
func f(n: &N) -> i32 { *g(n) }
func g(n: &N) -> &i32 {
    val k = mk()
    mut c = C { n: &k, i: 0 }
    match c.next() { Option::Some(x) => x, Option::None => &n.a }
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "bound option next",
                r#"
func f(n: &N) -> i32 { *g(n) }
func g(n: &N) -> &i32 {
    val k = mk()
    mut c = C { n: &k, i: 0 }
    val o = c.next()
    match o { Option::Some(x) => x, Option::None => &n.a }
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "option returned directly",
                r#"
func f(n: &N) -> i32 { *(g(n) ?? &n.a) }
func g(n: &N) -> Option<&i32> {
    val k = mk()
    mut c = C { n: &k, i: 0 }
    c.next()
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "val else of a plain call",
                r#"
func op(n: &N) -> Option<&N> { Option::Some(n) }
func f(n: &N) -> i32 { g(n).a }
func g(n: &N) -> &N {
    val k = mk()
    val Option::Some(x) = op(&k) else { return n }
    x
}
"#,
                "cannot return a reference to 'k'",
            ),
            (
                "val else then move",
                r#"
func op(n: &N) -> Option<&N> { Option::Some(n) }
func f(n: &N) -> i32 {
    val k = mk()
    val Option::Some(x) = op(&k) else { return 0 }
    val z = k
    x.a
}
"#,
                "cannot move out of 'k' while it is borrowed",
            ),
            (
                "val else next then move",
                r#"
func f(n: &N) -> i32 {
    val k = mk()
    mut c = C { n: &k, i: 0 }
    val Option::Some(x) = c.next() else { return 0 }
    val z = k
    *x
}
"#,
                "cannot move out of 'k' while it is borrowed",
            ),
            (
                "write through &mut while a slice of it lives",
                r#"
func f(n: &N) -> i32 {
    mut k = mk()
    val m = &mut k
    val s = m.v.slice(0..1)
    m.v.push(4)
    s[0]
}
"#,
                "cannot borrow 'm' as mutable",
            ),
            (
                "write through &mut while an if-made part lives",
                r#"
func f(n: &N) -> i32 {
    mut k = mk()
    val m = &mut k
    val s = if m.a > 1 { &m.v[0] } else { &m.v[1] }
    m.v.push(4)
    *s
}
"#,
                "cannot borrow 'm' as mutable",
            ),
        ],
    );
    runs(
        PRELUDE_C7,
        &[
            (
                "val else over a parameter",
                r#"
func f(n: &N) -> i32 { *g(n) }
func g(n: &N) -> &i32 {
    mut c = C { n: n, i: 0 }
    val Option::Some(x) = c.next() else { return &n.a }
    x
}
"#,
                5,
            ),
            (
                "newtype of a struct",
                r#"
func f(n: &N) -> i32 {
    val q = W(mk())
    val a = &q.0.a
    val r = &q
    val b = &r.0.v[0]
    *a + *b
}
"#,
                12,
            ),
        ],
    );
}

/// Forms beside the regressions above that were right before them.
#[test]
fn a_newtype_holds_the_borrow_it_wraps() {
    refused(
        PRELUDE_C8,
        &[
            (
                "newtype outlives its borrowee",
                r#"
func main() -> i32 {
    val r = { val n = mk()
        R(&n)
    }
    r.0.a
}
"#,
                "'n' does not live long enough",
            ),
            (
                "moved while a newtype borrows it",
                r#"
func main() -> i32 {
    val n = mk()
    val r = R(&n)
    val z = n
    r.0.a
}
"#,
                "cannot move out of 'n' while it is borrowed",
            ),
            (
                "owner moved out of a newtype reference",
                r#"
func main() -> i32 {
    val n = mk()
    val r = R(&n)
    val z = r.0.v
    z.len() as i32
}
"#,
                "cannot move out of 'r'",
            ),
        ],
    );
    runs(
        PRELUDE_C8,
        &[
            (
                "scalars, strings, slices",
                r#"
func main() -> i32 {
    val n = mk()
    val i = RI(&n.a)
    val s = RS(&n.s)
    val l = L(n.v.slice(0..2))
    *i.0 + s.0.len() as i32 + l.0[0]
}
"#,
                15,
            ),
            (
                "newtype of a newtype",
                r#"
func main() -> i32 {
    val n = mk()
    val r = RR(R(&n))
    r.0.0.a
}
"#,
                7,
            ),
            (
                "captured",
                r#"
func main() -> i32 {
    val n = mk()
    val r = R(&n)
    val f = || r.0.a
    f()
}
"#,
                7,
            ),
        ],
    );
}

/// Forms beside the regressions above that were right before them.
#[test]
fn a_string_read_through_a_temporary_is_lent() {
    runs(
        PRELUDE_C9,
        &[(
            "reads",
            r#"
func main() -> i32 {
    val n = mk()
    val t = "{th(&n).0.s}{rr(&n).0.s}"
    t.len() as i32 + (if hh(&n).r.s == "abc" { 1 } else { 0 }) + (if "abc" == aa(&n)[1].s { 1 } else { 0 })
}
"#,
            8,
        )],
    );
}

/// Forms beside the regressions above that were right before them.
#[test]
fn shared_and_disjoint_parts_are_lent_together() {
    runs(
        PRELUDE_C10,
        &[
            (
                "shared and shared",
                r#"
func via(p: &mut P) -> i32 { p.look(&p.a) as i32 }
"#,
                6,
            ),
            (
                "shared whole and shared part",
                r#"
func via(p: &mut P) -> i32 { both(p, &p.a) as i32 }
"#,
                6,
            ),
            (
                "disjoint parts",
                r#"
func via(p: &mut P) -> i32 {
    two(&mut p.a, &mut p.b)
    p.a as i32
}
"#,
                1,
            ),
            (
                "another value's part",
                r#"
func via(p: &mut P) -> i32 {
    mut q = mk()
    p.mix(&mut q.a)
    q.a as i32
}
"#,
                4,
            ),
        ],
    );
}
