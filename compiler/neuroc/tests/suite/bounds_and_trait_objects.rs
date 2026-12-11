// End-to-end bounds and trait objects: an operator trait as a bound gives the body its
// operator, a shared reference meets every derivable bound its referent meets, `&dyn Sub`
// coerces to `&dyn Super`, and `dyn Trait<Assoc = T>` names a trait object with an
// associated type.

use std::process::Command;

use crate::compile_harness::{assert_check_error, compile_tagged, rejected, run, stdout_of};

#[test]
fn an_operator_bound_gives_the_body_its_operator() {
    let source = r#"
@derive(Copy, Clone, Debug, PartialEq)
struct V2 { x: f64, y: f64 }

impl Add for V2 {
    type Output = V2
    func add(self, r: V2) -> V2 { V2 { x: self.x + r.x, y: self.y + r.y } }
}

impl Neg for V2 {
    type Output = V2
    func neg(self) -> V2 { V2 { x: -self.x, y: -self.y } }
}

impl AddAssign for V2 {
    func add_assign(&mut self, r: V2) {
        self.x += r.x
        self.y += r.y
    }
}

struct Big { v: Vec<i32> }

impl Add for Big {
    type Output = Big
    func add(self, r: Big) -> Big {
        mut v = self.v
        for x in r.v { v.push(x) }
        Big { v: v }
    }
}

func sum<T: Add<Output = T>>(a: T, b: T) -> T { a + b }
func neg<T: Neg<Output = T>>(a: T) -> T { -a }
func acc<T: AddAssign + Copy>(x: T, y: T) -> T {
    mut z = x
    z += y
    z
}
func fold<T: Add<Output = T> + Copy>(xs: [T; 4], zero: T) -> T {
    mut t = zero
    for x in xs { t = t + x }
    t
}
func bits<T: BitAnd<Output = T> + BitXor<Output = T> + Shl<Output = T> + Copy>(a: T, b: T) -> T {
    (a & b) ^ (a << b)
}
func diff<T: Sub<Output = U>, U: Copy>(a: T, b: T) -> U { a - b }

func main() -> i32 {
    val v = sum(V2 { x: 1.0, y: 2.0 }, V2 { x: 3.0, y: 4.0 })
    val w = acc(v, neg(v))
    println("{v:?} {w:?} {sum(1.5, 2.25)} {neg(5i64)} {acc(2u8, 3u8)}")
    mut v1: Vec<i32> = Vec::new()
    v1.push(1)
    v1.push(2)
    mut v2: Vec<i32> = Vec::new()
    v2.push(3)
    val b = sum(Big { v: v1 }, Big { v: v2 })
    println("{b.v.len()} {fold([1, 2, 3, 4], 0)} {bits(6u32, 3u32)} {diff(10, 3)}")
    sum(3, 4) + acc(10, 20)
}
"#;
    // bits: (6 & 3) ^ (6 << 3) = 2 ^ 48 = 50.
    assert_eq!(
        stdout_of("operator_bound.nr", source),
        "V2 { x: 4.0, y: 6.0 } V2 { x: 0.0, y: 0.0 } 3.75 -5 5\n3 10 50 7\n"
    );
    assert_eq!(run("operator_bound.nr", source), 37);
}

#[test]
fn an_i32_instance_of_an_operator_bound_keeps_the_overflow_trap() {
    let source = r#"
func sum<T: Add<Output = T>>(a: T, b: T) -> T { a + b }

func main() -> i32 {
    val big = 2147483647
    sum(big, 1)
}
"#;
    let exe = compile_tagged(source, "bound_add_overflow", "0");
    let output = Command::new(&exe).output().expect("run executable");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("panic: integer overflow"),
        "expected an overflow panic, got status {:?} and stderr:\n{stderr}",
        output.status
    );
}

#[test]
fn an_operator_bound_is_checked_at_every_use() {
    let source = r#"
struct M { v: i32 }
impl Add for M {
    type Output = i32
    func add(self, r: M) -> i32 { self.v + r.v }
}
struct N { v: i32 }

func sum<T: Add<Output = T>>(a: T, b: T) -> T { a + b }
func open<T: Add>(a: T, b: T) -> T { a + b }

func main() -> i32 {
    val x = sum(M { v: 1 }, M { v: 2 })
    val z = sum(N { v: 1 }, N { v: 2 })
    0
}
"#;
    let text = rejected("operator_bound_errors.nr", source);
    for expected in [
        "return type mismatch: expected T, found T::Output",
        "bound `Add<Output = M>` is not satisfied by M, which binds `Output` to i32",
        "type argument `N` for 'T' does not implement required trait 'Add'",
    ] {
        assert!(text.contains(expected), "missing {expected:?} in: {text}");
    }
}

#[test]
fn a_shared_reference_meets_its_referents_derivable_bounds() {
    let source = r#"
@derive(Debug, PartialEq, Hashable)
struct S { a: i32, name: string }

impl Comparable for S {
    func lt(&self, rhs: &S) -> bool { self.a < rhs.a }
}

func same<T: PartialEq>(a: T, b: T) -> bool { a == b && !(a != b) && a.eq(&b) }
func show<T: Debug>(x: T) -> string { "{x:?}" }
func h<T: Hashable>(x: T) -> u64 { x.hash() }
func less<T: Comparable>(a: T, b: T) -> bool { a < b && a.lt(&b) && b > a && a <= b }
func biggest<T: Comparable + Copy>(xs: [T; 3]) -> T {
    mut m = xs[0]
    for x in xs { if x > m { m = x } }
    m
}

func main() -> i32 {
    val s = S { a: 1, name: "one" }
    val t = S { a: 1, name: "one" }
    val u = S { a: 2, name: "two" }
    println(show(&s))
    println(show(&5))
    val st = "str"
    println(show(&st))
    println("{same(&s, &t)} {same(&s, &u)} {same(&3, &3)}")
    println("{h(&s) == h(&t)}")
    val sa = "a"
    val sb = "b"
    println("{less(&s, &u)} {less(&u, &s)} {less(&sa, &sb)}")
    biggest([&s, &u, &t]).a
}
"#;
    assert_eq!(
        stdout_of("reference_bounds.nr", source),
        "S { a: 1, name: \"one\" }\n5\n\"str\"\ntrue false true\ntrue\ntrue false true\n"
    );
    assert_eq!(run("reference_bounds.nr", source), 2);
}

#[test]
fn a_derive_reads_through_reference_fields() {
    // `H` compares and hashes by `k % 10`, so `v == w` holds only if the derive reaches
    // `H`'s own impls through the borrow rather than comparing addresses.
    let source = r#"
@derive(Debug, PartialEq, Hashable)
struct S { a: i32 }

struct H { k: i32 }
impl Debug for H {
    func fmt_debug(&self, out: &mut StringBuilder) { out.push_str("H#{self.k}") }
}
impl PartialEq for H {
    func eq(&self, rhs: &H) -> bool { self.k % 10 == rhs.k % 10 }
}
impl Hashable for H {
    func hash(&self) -> u64 { (self.k % 10) as u64 }
}

@derive(Debug, PartialEq, Hashable)
struct V<'a> { r: &'a S, h: &'a H, n: &'a i32, s: &'a string }

func keyed<T: PartialEq + Hashable + Copy>(a: T, b: T) -> i32 {
    mut m: HashMap<T, i32> = HashMap::new()
    m.insert(a, 1)
    m.insert(b, 2)
    m.len() as i32
}

func main() -> i32 {
    val s = S { a: 4 }
    val t = S { a: 4 }
    val h1 = H { k: 13 }
    val h2 = H { k: 23 }
    val n1 = 5
    val n2 = 5
    val str1 = "x"
    val str2 = "x"
    val v = V { r: &s, h: &h1, n: &n1, s: &str1 }
    val w = V { r: &t, h: &h2, n: &n2, s: &str2 }
    println("{v:?}")
    println("{v == w} {v.hash() == w.hash()}")
    val u = S { a: 5 }
    keyed(&s, &t) * 10 + keyed(&s, &u)
}
"#;
    assert_eq!(
        stdout_of("reference_fields.nr", source),
        "V { r: S { a: 4 }, h: H#13, n: 5, s: \"x\" }\ntrue true\n"
    );
    assert_eq!(run("reference_fields.nr", source), 12);
}

#[test]
fn a_mutable_reference_does_not_meet_a_derivable_bound() {
    assert_check_error(
        "mut_ref_bound.nr",
        r#"
@derive(Debug)
struct S { a: i32 }

func show<T: Debug>(x: T) -> string { "{x:?}" }

func main() -> i32 {
    mut s = S { a: 4 }
    println(show(&mut s))
    0
}
"#,
        "type argument `&mut S` for 'T' does not implement required trait 'Debug'",
    );
}

#[test]
fn a_subtrait_object_coerces_to_its_supertraits() {
    let source = r#"
@derive(Debug, Hashable, PartialEq)
struct K { v: i32 }

trait Named { func name(&self) -> string }
trait Keyed: Hashable + Named { func key(&self) -> i32 }
trait A { func a(&self) -> i32 }
trait B: A { func b(&self) -> i32 }
trait C: B + Named { func c(&mut self) -> i32 }

struct X { v: i32 }
impl A for X { func a(&self) -> i32 { self.v } }
impl B for X { func b(&self) -> i32 { self.v * 2 } }
impl Named for X { func name(&self) -> string { "x{self.v}" } }
impl C for X {
    func c(&mut self) -> i32 {
        self.v += 1
        self.v * 3
    }
}
impl Named for K { func name(&self) -> string { "k" } }
impl Keyed for K { func key(&self) -> i32 { self.v } }

func use_a(x: &dyn A) -> i32 { x.a() }
func use_b(x: &dyn B) -> i32 { x.b() + use_a(x) }
func use_n(x: &dyn Named) -> string { x.name() }
func use_mb(x: &mut dyn B) -> i32 { x.a() }
func up(x: &dyn C) -> &dyn A { x }
func hk(x: &dyn Hashable) -> u64 { x.hash() }

func main() -> i32 {
    mut x = X { v: 5 }
    {
        val cc: &mut dyn C = &mut x
        val r = cc.c()
        val bb: &mut dyn B = cc
        println("{r} {use_mb(bb)}")
    }
    val c: &dyn C = &x
    val a2: &dyn A = c
    println(use_n(c))
    val k = K { v: 9 }
    val kd: &dyn Keyed = &k
    println(use_n(kd))
    println("{hk(kd) == hk(&k)}")
    use_b(c) + a2.a() + up(c).a() + kd.key()
}
"#;
    // x.v is 6 after c(): use_b 12 + 6, a2 6, up 6, key 9.
    assert_eq!(stdout_of("upcast.nr", source), "18 6\nx6\nk\ntrue\n");
    assert_eq!(run("upcast.nr", source), 39);
}

#[test]
fn a_trait_object_binds_its_associated_types() {
    let source = r#"
trait Src {
    type Item
    func get(&self) -> Self::Item
    func put(&mut self, v: Self::Item)
    func pair(&self) -> Option<Self::Item>
}
trait Peek: Src { func peek(&self) -> Self::Item }

struct C { v: i32 }
impl Src for C {
    type Item = i32
    func get(&self) -> i32 { self.v }
    func put(&mut self, v: i32) { self.v = v }
    func pair(&self) -> Option<i32> { Some(self.v * 2) }
}
impl Peek for C { func peek(&self) -> i32 { self.v + 100 } }

struct D { s: string }
impl Src for D {
    type Item = string
    func get(&self) -> string { self.s.clone() }
    func put(&mut self, v: string) { self.s = v }
    func pair(&self) -> Option<string> { None }
}

struct Holder<'a> { src: &'a dyn Src<Item = i32> }

struct Counter { n: u32 }
impl Iterator for Counter {
    type Item = u32
    func next(&mut self) -> Option<u32> {
        if self.n == 0 { None } else {
            self.n -= 1
            Some(self.n)
        }
    }
}

func f(s: &dyn Src<Item = i32>) -> i32 { s.get() }
func g(s: &mut dyn Src<Item = string>) -> string {
    s.put("new")
    s.get()
}
func viag<T: Src<Item = i32>>(t: &T) -> i32 {
    val d: &dyn Src<Item = i32> = t
    d.get()
}
func pk(p: &dyn Peek<Item = i32>) -> i32 { p.peek() + p.get() }
func drain(it: &mut dyn Iterator<Item = u32>) -> u32 {
    mut t = 0u32
    while val Some(x) = it.next() { t += x }
    t
}

func main() -> i32 {
    mut c = C { v: 7 }
    mut d = D { s: "old" }
    println(g(&mut d))
    val o: &dyn Src<Item = i32> = &c
    val p = match o.pair() { Some(x) => x, None => 0 }
    val h = Holder { src: &c }
    mut k = Counter { n: 5 }
    // 7 + 14 + 7 + 7 + (107 + 7) + (4 + 3 + 2 + 1 + 0)
    f(&c) + p + h.src.get() + viag(&c) + pk(&c) + drain(&mut k) as i32
}
"#;
    assert_eq!(stdout_of("dyn_assoc.nr", source), "new\n");
    assert_eq!(run("dyn_assoc.nr", source), 159);
}

#[test]
fn a_trait_object_must_bind_each_associated_type_it_has() {
    let source = r#"
trait Src {
    type Item
    func get(&self) -> Self::Item
}
struct C { v: i32 }
impl Src for C {
    type Item = i32
    func get(&self) -> i32 { self.v }
}
func a(s: &dyn Src) -> i32 { 0 }
func b(s: &dyn Src<Item = i32, Other = u8>) -> i32 { 0 }
func c(s: &dyn Src<Item = u32>) -> u32 { s.get() }
func main() -> i32 {
    val x = C { v: 1 }
    c(&x)
    0
}
"#;
    let text = rejected("dyn_assoc_errors.nr", source);
    for expected in [
        "`dyn Src` leaves associated type 'Item' unbound",
        "trait 'Src' declares no associated type 'Other'",
        "type mismatch: expected &dyn Src<Item = u32>, found &C",
    ] {
        assert!(text.contains(expected), "missing {expected:?} in: {text}");
    }
}

#[test]
fn a_by_value_loop_over_references_binds_each_reference() {
    // Regression: a `for` over an array or Vec of references bound the loop variable to
    // the element slot's address, so `x.a` read the reference's bytes as the struct.
    let source = r#"
struct S { a: i32, name: string }

func pick<T: Copy>(xs: [T; 3]) -> T {
    mut m = xs[0]
    for x in xs { m = x }
    m
}

func main() -> i32 {
    val s = S { a: 1, name: "one" }
    val u = S { a: 2, name: "two" }
    val xs = [&s, &u, &s]
    for x in xs { println("in {x.a}") }
    mut v: Vec<&S> = Vec::new()
    v.push(&u)
    v.push(&s)
    for y in v { println("vec {y.a}") }
    pick([&s, &u, &u]).a
}
"#;
    assert_eq!(
        stdout_of("loop_refs.nr", source),
        "in 1\nin 2\nin 1\nvec 2\nvec 1\n"
    );
    assert_eq!(run("loop_refs.nr", source), 2);
}

#[test]
fn a_reference_argument_forwards_to_the_referents_method() {
    // Regression: where `T` is `&S`, `a.lt(&b)` passed the address of `b`'s slot to
    // `S::lt`, which then read the reference as the struct.
    let source = r#"
@derive(PartialEq)
struct S { a: i32 }
impl Comparable for S {
    func lt(&self, rhs: &S) -> bool { self.a < rhs.a }
}
func both<T: Comparable>(a: T, b: T) -> bool { a < b && a.lt(&b) }
func main() -> i32 {
    val s = S { a: 1 }
    val u = S { a: 2 }
    if both(&s, &u) && !both(&u, &s) { 1 } else { 0 }
}
"#;
    assert_eq!(run("ref_forward.nr", source), 1);
}

#[test]
fn equivalent_forms_agree() {
    // P { x: 3 } + P { x: 4 } is P { x: 7 }; every form must print 7, and the referent
    // comparison must hold.
    let source = r#"
@derive(Copy, Clone, Debug, PartialEq)
struct P { x: i32 }
impl Add for P {
    type Output = P
    func add(self, r: P) -> P { P { x: self.x + r.x } }
}
trait Base { func v(&self) -> i32 }
trait Mid: Base { func m(&self) -> i32 }
impl Base for P { func v(&self) -> i32 { self.x } }
impl Mid for P { func m(&self) -> i32 { self.x * 10 } }

func sum<T: Add<Output = T>>(a: T, b: T) -> T { a + b }
func bound<T: Add<Output = T>>(a: T, b: T) -> T {
    val s = a + b
    s
}
func arm<T: Add<Output = T> + Copy>(a: T, b: T, flip: bool) -> T {
    if flip { b + a } else { match 1 { 1 => a + b, _ => a } }
}
func through(m: &dyn Mid) -> i32 {
    val b: &dyn Base = m
    b.v()
}
func base_of(b: &dyn Base) -> i32 { b.v() }
func same<T: PartialEq>(a: T, b: T) -> bool { a == b }

func main() -> i32 {
    val p = P { x: 3 }
    val q = P { x: 4 }
    val add = |a: P, b: P| sum(a, b)
    val r = sum(p, q)
    val m: &dyn Mid = &r
    val e = P { x: 7 }
    println("{sum(p, q).x} {bound(p, q).x} {arm(p, q, true).x} {arm(p, q, false).x}")
    println("{add(p, q).x} {through(&r)} {base_of(m)} {m.m() / 10} {same(&r, &e)}")
    0
}
"#;
    assert_eq!(stdout_of("forms.nr", source), "7 7 7 7\n7 7 7 7 true\n");
}
