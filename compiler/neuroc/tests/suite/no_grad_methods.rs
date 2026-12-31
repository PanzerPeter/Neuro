//! `@no_grad` on methods and associated functions, and what a `@no_grad` call may take by
//! value: the derivative passes a copy, so an enum, a collection and a `Drop` type with a
//! `Clone` all work, each value dropped once.
//!
//! Every expected value is worked out by hand in the test.
use crate::compile_harness::{compile_rejected, stdout_of};

/// At `x = 3` the constants are `score = 6`, `weight = 3 + 7`, `total = 4`, `maps = 3 + 4` and
/// `opt = 4 + 5 + 1 + 3`: `l = 6 x^2 + 34 x = 156`, `dx = 12 x + 34 = 70`. With everything empty
/// and `weight = 0.5 * 2`, `l = 6 x^2 + x = 57` and `dx = 37`.
#[test]
fn no_grad_methods_take_every_kind_of_value() {
    let source = r#"
enum Mode { Off, Scale(f64), Named(string, Vec<i32>) }

struct M { export s: f64 }
trait Score { func score(&self, x: f64) -> f64 }
impl Score for M {
    @no_grad
    func score(&self, x: f64) -> f64 { x * self.s }
}
impl M {
    @no_grad
    func weight(&self, m: Mode) -> f64 {
        match m {
            Mode::Off => 0.0,
            Mode::Scale(k) => k * self.s,
            Mode::Named(n, v) => n.len() as f64 + v[1] as f64,
        }
    }
    @no_grad
    func total(rows: Vec<Vec<f64>>) -> f64 {
        mut t = 0.0
        for row in &rows { for e in row { t += *e } }
        t
    }
}

@no_grad
func maps(h: HashMap<string, f64>, b: BTreeMap<i32, string>) -> f64 {
    mut t = 0.0
    for (_, v) in &h { t += *v }
    for (_, v) in &b { t += v.len() as f64 }
    t
}

@no_grad
func opt(o: Option<string>, p: (string, i32), b: StringBuilder) -> f64 {
    val n = match o { Option::Some(s) => s.len(), Option::None => 0 }
    n as f64 + p.1 as f64 + p.0.len() as f64 + b.len() as f64
}

@grad(wrt: [x])
func loss(
    x: f64,
    m: &M,
    a: Mode,
    rows: Vec<Vec<f64>>,
    h: HashMap<string, f64>,
    b: BTreeMap<i32, string>,
    o: Option<string>,
    p: (string, i32),
    s: StringBuilder
) -> f64 {
    val r = x * m.weight(a) + x * M::total(rows)
    x * x * m.score(x) + r + x * maps(h, b) + x * opt(o, p, s)
}

func main() -> i32 {
    val m = M { s: 2.0 }
    for i in 0..2 {
        mut v: Vec<i32> = Vec::new()
        v.push(1)
        v.push(7)
        mut row: Vec<f64> = Vec::new()
        row.push(1.5)
        row.push(2.5)
        mut rows: Vec<Vec<f64>> = Vec::new()
        rows.push(row)
        mut h: HashMap<string, f64> = HashMap::new()
        h.insert("a", 1.0)
        h.insert("bb{i}", 2.0)
        mut b: BTreeMap<i32, string> = BTreeMap::new()
        b.insert(3, "four")
        mut s = StringBuilder::new()
        s.push_str("hey")
        val held = Mode::Named("abc", v)
        val (l, g) = grad(loss(3.0, &m, held, rows, h, b, Option::Some("wxyz"), ("q", 5), s))
        println("{l} {g}")
        val (k, d) = grad(loss(3.0, &m, Mode::Scale(0.5), Vec::new(), HashMap::new(), BTreeMap::new(), Option::None, ("", 0), StringBuilder::new()))
        println("{k} {d}")
    }
    0
}
"#;
    assert_eq!(
        stdout_of("no_grad_methods_take_every_kind_of_value.nr", source),
        "156.0 70.0\n\
         57.0 37.0\n\
         156.0 70.0\n\
         57.0 37.0\n"
    );
}

/// The copies the derivative makes are dropped like any value: two `drop` lines per `Tag`, the
/// caller's own and the copy, for a derived `Clone` and for a hand-written one, which prints.
#[test]
fn a_drop_type_is_copied_by_its_clone() {
    let source = r#"
@derive(Clone)
struct Tag { name: string }
impl Drop for Tag {
    func drop(&mut self) { println("drop {self.name}") }
}

struct Own { name: string }
impl Drop for Own {
    func drop(&mut self) { println("drop {self.name}") }
}
impl Clone for Own {
    func clone(&self) -> Own {
        println("clone {self.name}")
        Own { name: self.name.clone() }
    }
}

@no_grad
func tag(t: Tag) -> f64 { t.name.len() as f64 }

@no_grad
func own(o: Own) -> f64 { o.name.len() as f64 }

@grad(wrt: [x])
func with_tag(x: f64, t: Tag) -> f64 { x * x * tag(t) }

@grad(wrt: [x])
func with_own(x: f64, o: Own) -> f64 { x * x * own(o) }

func main() -> i32 {
    val (a, g) = grad(with_tag(3.0, Tag { name: "tt" }))
    println("{a} {g}")
    val (b, h) = grad(with_own(3.0, Own { name: "own" }))
    println("{b} {h}")
    0
}
"#;
    assert_eq!(
        stdout_of("a_drop_type_is_copied_by_its_clone.nr", source),
        "drop tt\n\
         drop tt\n\
         18.0 12.0\n\
         clone own\n\
         drop own\n\
         drop own\n\
         27.0 18.0\n"
    );
}

/// `walk = x + sum(0.1 x (1 + i))` over 50 steps is `128.5 x`; `x sum` with a halved constant.
#[test]
fn a_no_grad_method_inside_a_checkpoint_and_a_map() {
    let source = r#"
struct M { export s: f64 }
impl M {
    @no_grad
    func k(&self, i: i32) -> f64 { self.s + i as f64 }
    @no_grad
    func half(v: f64) -> f64 { v * 0.5 }
}
@checkpoint
func walk(m: &M, x: f64) -> f64 { mut v = x
    for i in 0..50 { v = v + x * m.k(i) * 0.1 }
    v }
@grad(wrt: [x])
func loss(m: &M, x: f64) -> f64 { walk(m, x) * 1.0 }
@grad
func mapped(x: &Tensor<f64, [3]>) -> f64 { (x * x.map(|v: f64| M::half(v))).sum() }
func main() -> i32 {
    val m = M { s: 1.0 }
    val (a, g) = grad(loss(&m, 2.0))
    println("{a} {g}")
    val t: Tensor<f64, [3]> = Tensor::from([1.0f64, 2.0, 4.0])
    val (b, h) = grad(mapped(&t))
    println("{b} {h[0]} {h[2]}")
    0
}
"#;
    assert_eq!(
        stdout_of("a_no_grad_method_inside_a_checkpoint_and_a_map.nr", source),
        "257.0 128.5\n\
         10.5 0.5 2.0\n"
    );
}

/// Without a `Clone` there is no second value to pass.
#[test]
fn a_drop_type_without_clone_is_refused_by_value() {
    let source = r#"
struct T { name: string }
impl Drop for T { func drop(&mut self) { println("d") } }
@no_grad
func n(t: T) -> f64 { t.name.len() as f64 }
@grad(wrt: [x])
func l(x: f64, t: T) -> f64 { x * n(t) }
func main() -> i32 { val (a, b) = grad(l(1.0, T { name: "a" }))
    println("{a} {b}")
    0 }
"#;
    let error = compile_rejected("a_drop_type_without_clone_is_refused_by_value.nr", source);
    assert!(
        error.contains("a type with a `Drop` impl and no `Clone`"),
        "{error}"
    );
}

/// A mutating receiver would write what the derivative reads.
#[test]
fn a_no_grad_method_borrowing_its_receiver_mutably_is_refused() {
    let source = r#"
struct A { export s: f64 }
impl A {
    @no_grad
    func bump(&mut self) -> f64 { self.s += 1.0
        self.s } }
@grad(wrt: [x])
func l(x: f64) -> f64 { mut a = A { s: 1.0 }
    x * a.bump() }
func main() -> i32 { val (a, b) = grad(l(1.0))
    println("{a} {b}")
    0 }
"#;
    let error = compile_rejected(
        "a_no_grad_method_borrowing_its_receiver_mutably_is_refused.nr",
        source,
    );
    assert!(error.contains("borrows mutably"), "{error}");
}
