// Temporaries and enum destructors: a `PoolAware` temporary joins its pool's release list,
// a field read from a temporary with a destructor runs it (BUG-170), and an enum may
// implement `Drop`.
use crate::compile_harness::{CompileTest, assert_check_error, stdout_of};

const HANDLE: &str = r#"
struct Handle { id: i32 }
impl Handle {
    func get(&self) -> i32 { self.id }
}
impl PoolAware for Handle {
    func register_with_pool(&self, arena: &PoolHandle) { println("reg {self.id}") }
    func bulk_release(&mut self) { println("rel {self.id}") }
}
func peek(h: &Handle) -> i32 { h.id }
"#;

/// Every temporary the block only reads registers where its statement leaves it, and the
/// sweep releases it with the bindings, newest first. A store into a binding declared
/// outside the block does not take the temporary its right-hand side read out of the pool.
#[test]
fn pool_aware_temporaries_join_the_release_list() {
    let source = format!(
        r#"{HANDLE}
func main() -> i32 {{
    mut t = 0
    pool {{
        val a = Handle {{ id: 1 }}
        Handle {{ id: 2 }}
        t += Handle {{ id: 3 }}.id
        t += peek(&Handle {{ id: 4 }})
        val five = Handle {{ id: 5 }}.get()
        t += five
        for i in 0..2 {{
            t += peek(&Handle {{ id: 10 + i }})
        }}
        println("end {{a.id}}")
    }}
    t
}}
"#
    );
    assert_eq!(
        stdout_of("pool_temporaries.nr", &source),
        "reg 1\nreg 2\nreg 3\nreg 4\nreg 5\nreg 10\nreg 11\nend 1\n\
         rel 11\nrel 10\nrel 5\nrel 4\nrel 3\nrel 2\nrel 1\n"
    );
}

/// A temporary handed to a callee by value is the callee's, as a moved binding is, so the
/// block neither registers nor releases it.
#[test]
fn a_pool_aware_temporary_moved_into_a_callee_is_not_registered() {
    let source = format!(
        r#"{HANDLE}
func consume(h: Handle) -> i32 {{ h.id }}
func main() -> i32 {{
    mut t = 0
    pool {{
        t += consume(Handle {{ id: 7 }})
        println("in")
    }}
    t
}}
"#
    );
    assert_eq!(stdout_of("pool_moved_temporary.nr", &source), "in\n");
}

const HOLDER: &str = r#"
struct Holder {
    v: Vec<i32>,
    s: string,
    t: Tensor<f32, [4]>,
    n: i32,
}
impl Drop for Holder {
    func drop(&mut self) { println("drop {self.n} {self.v.len()} {self.s}") }
}
struct Outer { h: Holder, k: i32 }
func make(n: i32) -> Holder {
    mut v: Vec<i32> = Vec::new()
    v.push(n)
    Holder { v: v, s: "s" + "{n}", t: Tensor::<f32, [4]>::ones(), n: n }
}
func outer(n: i32) -> Outer { Outer { h: make(n), k: n } }
func len_of(v: &Vec<i32>) -> u64 { v.len() }
"#;

/// BUG-170: a field read off a temporary whose type has a destructor holds the whole
/// temporary to the end of the statement, which runs the destructor and releases every
/// field once, whichever kind of owner the field is.
#[test]
fn regression_bug_170_a_field_read_from_a_drop_temporary_runs_its_destructor() {
    let source = format!(
        r#"{HOLDER}
func main() -> i32 {{
    mut total: u64 = 0
    for i in 0..3 {{
        total += make(i).v.len()
        total += len_of(&make(i).v)
        total += make(i).s.len()
        total += make(i).t.sum() as u64
        total += outer(i).h.v.len()
        total += outer(i).k as u64
        total += make(i).n as u64
    }}
    total as i32
}}
"#
    );
    let test = CompileTest::new();
    // Each round: 1 + 1 + 2 + 4 + 1 + i + i.
    assert_eq!(test.run_leak_checked("bug_170.nr", &source), 33);
    let out = stdout_of("bug_170_out.nr", &source);
    assert_eq!(
        out.lines().count(),
        21,
        "one destructor per temporary: {out}"
    );
    assert!(out.starts_with("drop 0 1 s0\n"), "{out}");
}

/// Taking an owning field out of a `Drop` temporary by value is the move a named value is
/// refused (§2.1), at any depth below the value with the destructor.
#[test]
fn moving_an_owning_field_out_of_a_drop_temporary_is_refused() {
    let refusal = "cannot move a field out of 'Holder', which implements Drop";
    for (name, body) in [
        ("take.nr", "val n = len_of(&take(make(1).v))"),
        ("bind.nr", "val v = make(1).v\n    val n = len_of(&v)"),
        ("nested.nr", "val v = outer(1).h.v\n    val n = len_of(&v)"),
        ("string.nr", "val s = make(1).s\n    val n = s.len()"),
    ] {
        let source = format!(
            "{HOLDER}\nfunc take(v: Vec<i32>) -> Vec<i32> {{ v }}\n\
             func main() -> i32 {{\n    {body}\n    0\n}}\n"
        );
        assert_check_error(name, &source, refusal);
    }
}

const RES: &str = r#"
enum Res {
    File(i32),
    Buf(Vec<i32>),
    Named { name: string },
    Empty,
}
impl Res {
    func tag(&self) -> i32 {
        match self {
            Res::File(n) => n,
            Res::Buf(_) => 100,
            Res::Named { .. } => 200,
            Res::Empty => 0
        }
    }
}
impl Drop for Res {
    func drop(&mut self) { println("drop {self.tag()}") }
}
"#;

/// An enum's destructor runs once per value, before its payload is released:
/// for a binding, a reassignment, a by-value argument, a temporary, a struct field and a
/// collection element.
#[test]
fn an_enum_destructor_runs_once_per_value() {
    let source = format!(
        r#"{RES}
struct Pair {{ r: Res, k: i32 }}
func take(r: Res) -> i32 {{ r.tag() }}
func mk(n: i32) -> Res {{ Res::File(n) }}
func main() -> i32 {{
    mut v: Vec<i32> = Vec::new()
    v.push(7)
    val a = Res::Buf(v)
    val b = Res::Named {{ name: "ab" + "c" }}
    mut c = Res::File(1)
    c = Res::File(2)
    val t = take(Res::File(10)) + take(mk(11))
    mk(12)
    val k = mk(13).tag()
    val p = Pair {{ r: Res::Empty, k: 5 }}
    mut list: Vec<Res> = Vec::new()
    list.push(Res::File(20))
    list.push(Res::File(21))
    println("end {{t}} {{k}} {{a.tag()}} {{p.k}} {{list.len()}}")
    0
}}
"#
    );
    let test = CompileTest::new();
    assert_eq!(test.run_leak_checked("enum_drop.nr", &source), 0);
    assert_eq!(
        stdout_of("enum_drop_out.nr", &source),
        "drop 1\ndrop 10\ndrop 11\ndrop 12\ndrop 13\nend 21 13 100 5 2\n\
         drop 20\ndrop 21\ndrop 0\ndrop 2\ndrop 200\ndrop 100\n"
    );
}

/// A destructor would run once per copy, so an enum with one moves even when every
/// payload is `Copy` (§3.5).
#[test]
fn a_drop_enum_with_copy_payloads_moves() {
    assert_check_error(
        "enum_drop_moves.nr",
        r#"
enum E { A(i32), B }
impl Drop for E { func drop(&mut self) {} }
func main() -> i32 {
    val e = E::A(1)
    val f = e
    val g = e
    0
}
"#,
        "use of moved value 'e'",
    );
}

/// A pattern may not bind an owner out of an enum with a destructor, which reads the
/// payload after the binding may have released it.
#[test]
fn binding_an_owner_out_of_a_drop_enum_is_refused() {
    assert_check_error(
        "enum_drop_pattern.nr",
        r#"
enum F { S(string), N }
impl Drop for F { func drop(&mut self) {} }
func main() -> i32 {
    val s = F::S("x")
    val n = match s { F::S(t) => t.len(), F::N => 0 }
    n as i32
}
"#,
        "cannot move a field out of 'F', which implements Drop",
    );
}

/// A `Drop`-only enum may not be owned by a pool, through a tuple variant or a unit one;
/// a `PoolAware` one is released by the sweep instead of its destructor.
#[test]
fn drop_enums_in_a_pool_follow_the_pool_rules() {
    assert_check_error(
        "enum_drop_pool.nr",
        r#"
enum E { A(i32), B }
impl Drop for E { func drop(&mut self) {} }
func main() -> i32 {
    pool {
        val f = E::B
    }
    0
}
"#,
        "'E' implements 'Drop' but not 'PoolAware'",
    );
    let source = r#"
enum E { A(i32), B }
impl Drop for E { func drop(&mut self) { println("drop") } }
impl PoolAware for E {
    func register_with_pool(&self, arena: &PoolHandle) { println("reg") }
    func bulk_release(&mut self) { println("rel") }
}
func main() -> i32 {
    pool {
        val e = E::A(1)
        E::B
    }
    val o = E::B
    0
}
"#;
    assert_eq!(
        stdout_of("enum_pool_aware.nr", source),
        "reg\nreg\nrel\nrel\ndrop\n"
    );
}

/// The feature's core computations written several equivalent ways: a field read off a
/// `Drop` temporary as a tail, after a binding, in `if` and `match` arms, in a closure,
/// through a generic and in a `while` condition, and a `Drop` enum through a generic, a
/// closure capture and an `Option` payload. Each form destroys each value exactly once.
#[test]
fn equivalent_forms_agree() {
    let source = r#"
struct Holder { v: Vec<i32> }
impl Drop for Holder { func drop(&mut self) { println("dh {self.v.len()}") } }
enum Tok { Num(i32), Word(string) }
impl Drop for Tok { func drop(&mut self) { println("dt") } }
func make(n: i32) -> Holder {
    mut v: Vec<i32> = Vec::new()
    for i in 0..n { v.push(i) }
    Holder { v: v }
}
func tail_len(n: i32) -> u64 { make(n).v.len() }
func bound_len(n: i32) -> u64 {
    val h = make(n)
    h.v.len()
}
func arm_len(n: i32, c: bool) -> u64 {
    if c { make(n).v.len() } else { match n { 0 => 0, _ => make(n).v.len() } }
}
func pass<T>(x: T) -> T { x }
func count(t: &Tok) -> i32 { match t { Tok::Num(_) => 1, Tok::Word(_) => 2 } }
func main() -> i32 {
    val f = |n: i32| make(n).v.len()
    mut total: u64 = 0
    total += tail_len(2)
    total += bound_len(2)
    total += arm_len(2, true)
    total += arm_len(2, false)
    total += f(2)
    total += pass(make(2)).v.len()
    mut k = 0
    while make(k).v.len() < 2 { k += 1 }
    val a = pass(Tok::Num(1))
    val w = Tok::Word("hi")
    val g = || count(&w)
    val c = g() + count(&a)
    val o: Option<Tok> = Option::Some(Tok::Num(3))
    println("{total} {k} {c}")
    0
}
"#;
    let test = CompileTest::new();
    assert_eq!(test.run_leak_checked("equivalent_forms.nr", source), 0);
    let out = stdout_of("equivalent_forms_out.nr", source);
    let count = |line: &str| out.lines().filter(|l| *l == line).count();
    assert_eq!(count("12 2 3"), 1, "{out}");
    assert_eq!(count("dh 2"), 7, "{out}");
    assert_eq!(count("dh 1") + count("dh 0"), 2, "{out}");
    assert_eq!(count("dt"), 3, "{out}");
}
