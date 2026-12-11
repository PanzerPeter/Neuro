// End-to-end tests for impl coverage: an `impl` for one instance of a generic type, for a
// subset of its instances, or with renamed or reordered parameters gives its methods to the
// instances its arguments match, and two impls an instance matches may not both supply one.
use crate::compile_harness::{CompileTest, rejected};

/// One computation through every impl form, written several ways, in a loop so a lost
/// buffer would show under LeakSanitizer. By hand: `Pair { 3, 4.5 }.score()` is
/// 3 * 10 + 4 = 34 as a direct call, through a bound, as an `if` arm, through a closure, and
/// after `flip` from `Pair<f64, i32>`; `both` of `Pair { 7, 7 }` sums to 14; the renamed
/// `Bag<U>` impl scores its two items as 2. 5 * 34 + 14 + 2 = 186.
#[test]
fn every_impl_form_agrees_in_every_position() {
    let test = CompileTest::new();
    let source = r#"
trait Score { func score(&self) -> i32 }
struct Pair<A, B> { first: A, second: B }
struct Bag<T> { items: Vec<T> }

impl Score for Pair<i32, f64> {
    func score(&self) -> i32 { self.first * 10 + self.second as i32 }
}
impl<T: Copy> Pair<T, T> {
    func both(&self) -> Vec<T> {
        mut v: Vec<T> = Vec::new()
        v.push(self.first)
        v.push(self.second)
        return v
    }
}
impl<U> Score for Bag<U> {
    func score(&self) -> i32 { self.items.len() as i32 }
}
impl<B, A> Pair<B, A> {
    func flip(self) -> Pair<A, B> { Pair { first: self.second, second: self.first } }
}

func total<X: Score>(x: &X) -> i32 { x.score() }

func main() -> i32 {
    mut sum = 0
    for i in 0..200 {
        val p = Pair { first: 3, second: 4.5 }
        val a = p.score()
        val b = total(&p)
        val c = if a > 0 { p.score() } else { 0 }
        val f = |q: &Pair<i32, f64>| q.score()
        val d = f(&p)
        val q = Pair { first: 7, second: 7 }
        val both = q.both()
        val e = both[0] + both[1]
        val bag = Bag { items: q.both() }
        val g = total(&bag)
        val h = Pair { first: 4.5, second: 3 }.flip().score()
        sum = a + b + c + d + e + g + h
    }
    return sum
}
"#;
    assert_eq!(test.run_leak_checked("impl_forms.nr", source), 186);
}

/// An enum instance, an operator trait and `Drop` each reach only the instance named.
#[test]
fn enum_operator_and_drop_impls_for_one_instance() {
    let test = CompileTest::new();
    let source = r#"
enum Opt<T> { Some(T), None }
impl Opt<i32> {
    func or0(self) -> i32 { match self { Opt::Some(v) => v, Opt::None => 0 } }
}
struct W<T> { v: T }
impl Add for W<i32> {
    type Output = W<i32>
    func add(self, o: W<i32>) -> W<i32> { W { v: self.v + o.v } }
}
impl Drop for W<f64> {
    func drop(&mut self) { println("drop {self.v}") }
}
func main() -> i32 {
    val s = W { v: 2 } + W { v: 3 }
    { val d = W { v: 1.5 } }
    println("sum {s.v}")
    Opt::Some(5).or0() + s.v
}
"#;
    let path = test.write_source("one_instance.nr", source);
    let exe = test.compile(&path).expect("compiles");
    let output = std::process::Command::new(&exe).output().expect("runs");
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n"),
        "drop 1.5\nsum 5\n"
    );
    assert_eq!(output.status.code(), Some(10));
}

#[test]
fn an_instance_the_pattern_misses_has_no_method() {
    let base = "trait Weigh { func weight(&self) -> i32 }
struct Pair<A, B> { first: A, second: B }
impl Weigh for Pair<i32, f64> { func weight(&self) -> i32 { self.first } }
impl<T: Copy> Pair<T, T> { func same(&self) -> T { self.first } }
func total<X: Weigh>(x: &X) -> i32 { x.weight() }
";
    let err = rejected(
        "miss_one.nr",
        &format!("{base}func main() -> i32 {{ Pair {{ first: 2.5, second: 3 }}.weight() }}"),
    );
    assert!(
        err.contains("'Pair<f64, i32>' has no method 'weight'"),
        "{err}"
    );
    let err = rejected(
        "miss_subset.nr",
        &format!("{base}func main() -> i32 {{ Pair {{ first: 3, second: 2.5 }}.same() }}"),
    );
    assert!(
        err.contains("'Pair<i32, f64>' has no method 'same'"),
        "{err}"
    );
    let err = rejected(
        "miss_bound.nr",
        &format!("{base}func main() -> i32 {{ total(&Pair {{ first: 2.5, second: 3 }}) }}"),
    );
    assert!(
        err.contains("does not implement required trait 'Weigh'"),
        "{err}"
    );
}

#[test]
fn overlapping_impls_are_refused_at_the_second() {
    for (impls, first, second, what) in [
        (
            "impl<T> W<T> { func id(&self) -> i32 { 1 } }\nimpl W<i32> { func id(&self) -> i32 { 2 } }",
            "W<T>",
            "W<i32>",
            "method `id`",
        ),
        (
            "impl<A> W<A> { func id(&self) -> i32 { 1 } }\nimpl<T> W<T> { func id(&self) -> i32 { 2 } }",
            "W<A>",
            "W<T>",
            "method `id`",
        ),
        (
            "impl<T> P<T, i32> { func f(&self) -> i32 { 1 } }\nimpl<U> P<f64, U> { func f(&self) -> i32 { 2 } }",
            "P<T, i32>",
            "P<f64, U>",
            "method `f`",
        ),
        (
            "impl M for W<i32> {}\nimpl<T> M for W<T> {}",
            "W<i32>",
            "W<T>",
            "trait `M`",
        ),
    ] {
        let err = rejected(
            "overlap.nr",
            &format!(
                "trait M {{}}\nstruct W<T> {{ v: T }}\nstruct P<A, B> {{ a: A, b: B }}\n{impls}\nfunc main() -> i32 {{ 0 }}"
            ),
        );
        assert!(
            err.contains(&format!(
                "this impl of `{second}` overlaps the impl of `{first}`"
            )) && err.contains(what),
            "{impls}: {err}"
        );
    }
}

/// Patterns no instance matches twice coexist, each instance taking its own.
#[test]
fn disjoint_impls_each_serve_their_instances() {
    let test = CompileTest::new();
    let source = r#"
struct P<A, B> { a: A, b: B }
impl<T> P<T, T> { func g(&self) -> i32 { 1 } }
impl P<i32, f64> { func g(&self) -> i32 { 20 } }
impl P<f64, i32> { func g(&self) -> i32 { 300 } }
func main() -> i32 {
    P { a: 1, b: 2 }.g() + P { a: 1, b: 2.5 }.g() + P { a: 1.5, b: 2 }.g() - 300
}
"#;
    assert_eq!(test.compile_and_run("disjoint.nr", source), Ok(21));
}
