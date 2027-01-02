// Who owns a value between the moment it is built and the moment something takes it: an
// operand beside an early exit, the element a `.filter` head lends its predicate, the value a
// `match` guard reads, a temporary a branch yielded, and the value a store displaces. Each
// program loops, so a lost buffer is unreachable when the leak check looks.

use crate::combinations_6a::prints;
use crate::compile_harness::rejected;

/// A `.filter` head whose elements own memory handed each one to the predicate by value, so
/// the predicate freed what the body then read.
#[test]
fn regression_a_filter_head_lends_owning_elements() {
    prints(
        "regression_a_filter_head_lends_owning_elements.nr",
        r##"struct Bx { k: i32, n: string }
func s(k: i32) -> string { "s{k}" + "!" }
func vec(n: i32) -> Vec<string> { mut v: Vec<string> = Vec::new()
    for i in 0..n { v.push(s(i)) }
    v }
func bxs(n: i32) -> Vec<Bx> { mut v: Vec<Bx> = Vec::new()
    for i in 0..n { v.push(Bx { k: i, n: s(i) }) }
    v }
func keep(x: &string) -> bool { x != "s1!" }
func n(s: string) -> string { s + "-" }
func big(b: &Bx) -> bool { b.k > 1 }
func main() -> i32 { for r in 0..6 { mut o = "" + ""
        for x in vec(4).filter(|x| x != "s2!") { o = o + x }
        for x in vec(4).filter(keep).map(|x| x + "m").filter(|x: &string| x.len() > 2) { o = o + x }
        for (i, x) in vec(4).filter(keep).enumerate() { o = o + "{i}" + x }
        for x in [s(1), s(2)].filter(keep) { o = o + x }
        mut v = vec(5)
        for x in (&v).filter(|x| keep(x)) { o = o + x }
        for x in v.filter(|x| { o.len() > 3 && x != "s3!" }) { if x == "s2!" { break }
            print(x) }
        for b in bxs(4).filter(big) { o = o + b.n }
        for b in bxs(4).map(|b| b.n).filter(|n| n.len() > 1) { o = o + n(b) }
        println("{o}") }
    0 }
"##,
        "s0!s1!s0!s1!s3!s0!ms2!ms3!m0s0!1s2!2s3!s2!s0!s2!s3!s4!s2!s3!s0!-s1!-s2!-s3!-\ns0!s1!s0!s1!s3!s0!ms2!ms3!m0s0!1s2!2s3!s2!s0!s2!s3!s4!s2!s3!s0!-s1!-s2!-s3!-\ns0!s1!s0!s1!s3!s0!ms2!ms3!m0s0!1s2!2s3!s2!s0!s2!s3!s4!s2!s3!s0!-s1!-s2!-s3!-\ns0!s1!s0!s1!s3!s0!ms2!ms3!m0s0!1s2!2s3!s2!s0!s2!s3!s4!s2!s3!s0!-s1!-s2!-s3!-\ns0!s1!s0!s1!s3!s0!ms2!ms3!m0s0!1s2!2s3!s2!s0!s2!s3!s4!s2!s3!s0!-s1!-s2!-s3!-\ns0!s1!s0!s1!s3!s0!ms2!ms3!m0s0!1s2!2s3!s2!s0!s2!s3!s4!s2!s3!s0!-s1!-s2!-s3!-\n",
    );
}

/// The same head in generic bodies, over a type that moves and one that copies.
#[test]
fn regression_a_filter_head_in_a_generic_body_lends() {
    prints(
        "regression_a_filter_head_in_a_generic_body_lends.nr",
        r##"trait Sz { func sz(&self) -> i32 }
struct Bx { k: i32, n: string }
impl Sz for Bx { func sz(&self) -> i32 { self.k } }
@derive(Copy, Clone, PartialEq)
struct C { v: i32 }
impl Sz for C { func sz(&self) -> i32 { self.v } }
func s(k: i32) -> string { "s{k}" + "!" }
func bxs(n: i32) -> Vec<Bx> { mut v: Vec<Bx> = Vec::new()
    for i in 0..n { v.push(Bx { k: i, n: s(i) }) }
    v }
func big(b: &Bx) -> bool { b.k > 1 }
func any<T: Sz>(v: Vec<T>, p: (&T) -> bool) -> i32 { mut t = 0
    for x in v.filter(|x: &T| x.sz() > 0).filter(p) { t += x.sz() }
    t }
func any2<T: Sz>(v: Vec<T>, p: (&T) -> bool) -> i32 { mut t = 0
    for x in v.filter(|x: &T| p(x)) { t += x.sz() }
    t }
func any3<T: Sz + Copy>(v: Vec<T>, p: (T) -> bool) -> i32 { mut t = 0
    for x in v.filter(|x| p(x)).filter(p) { t += x.sz() }
    t }
func any4<T: Sz>(v: Vec<T>, q: &T) -> i32 { mut t = 0
    for x in v.filter(|x: &T| { val k: &T = x
            k.sz() > q.sz() }) { t += x.sz() }
    t }
func any5<T: Sz + PartialEq>(v: Vec<T>, q: &T) -> i32 { mut t = 0
    for x in v.filter(|x: &T| *x != *q) { t += x.sz() }
    t }
func ints() -> Vec<C> { mut v: Vec<C> = Vec::new()
    for i in 0..5 { v.push(C { v: i }) }
    v }
func main() -> i32 { for r in 0..6 { println("{any(bxs(4), big)} {any(ints(), |x| x.v != 2)} {any2(bxs(4), big)} {any2(ints(), |x| x.v != 2)} {any3(ints(), |x| x.v != 2)} {any4(ints(), &C { v: 2 })} {any4(bxs(4), &Bx { k: 2, n: s(1) })} {any5(ints(), &C { v: 2 })}") }
    0 }
"##,
        "5 8 5 8 8 7 3 8\n5 8 5 8 8 7 3 8\n5 8 5 8 8 7 3 8\n5 8 5 8 8 7 3 8\n5 8 5 8 8 7 3 8\n5 8 5 8 8 7 3 8\n",
    );
}

/// The same head over tensor rows, map entries and arrays.
#[test]
fn regression_a_filter_head_lends_rows_entries_and_array_elements() {
    prints(
        "regression_a_filter_head_lends_rows_entries_and_array_elements.nr",
        r##"func s(k: i32) -> string { "s{k}" + "!" }
func main() -> i32 { for r in 0..6 { mut t: Tensor<f32, [3, 2]> = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        mut a = 0.0f32
        for w in (&t).filter(|w| w.sum() > 4.0) { a += w[0] }
        for w in t.filter(|w| w.sum() > 4.0) { a += w[1] }
        mut m: HashMap<string, string> = HashMap::new()
        for i in 0..4 { m.insert(s(i), s(i + 1)) }
        mut c = 0u64
        for (k, v) in m.filter(|e| e.0 != "s1!") { c += k.len() + v.len() }
        val ar = ["a" + "b", "c" + ""]
        for x in ar.filter(|x| x.len() > 1) { c += x.len() }
        println("{a} {c}") }
    0 }
"##,
        "18.0 20\n18.0 20\n18.0 20\n18.0 20\n18.0 20\n18.0 20\n",
    );
}

/// The same head over function values and `&mut` map entries.
#[test]
fn regression_a_filter_head_lends_function_values_and_mutable_entries() {
    prints(
        "regression_a_filter_head_lends_function_values_and_mutable_entries.nr",
        r##"enum Fo { F((i32) -> i32), N }
func tw(x: i32) -> i32 { x * 2 }
func okm(e: &(&string, &mut i32)) -> bool { *e.1 > 1 }
func main() -> i32 { for r in 0..6 { mut m: HashMap<string, i32> = HashMap::new()
        for i in 0..4 { m.insert("k{i}", i) }
        mut c = 0
        for (k, v) in (&mut m).filter(|e| *e.1 > 1) { *v += 10
            c += k.len() as i32 }
        for (k, v) in (&mut m).filter(okm) { *v += 10 }
        for v in m.values() { c += v }
        val k = 3
        mut fs: Vec<(i32) -> i32> = Vec::new()
        fs.push(tw)
        fs.push(|x| x + k)
        for f in fs.filter(|f| f(5) > 9) { c += f(1) }
        mut ts: Vec<(i32, (i32) -> i32)> = Vec::new()
        ts.push((1, tw))
        ts.push((2, |x| x + k))
        for t in ts.filter(|t| (t.1)(5) < 9) { c += (t.1)(1) + t.0 }
        mut os: Vec<Fo> = Vec::new()
        os.push(Fo::F(tw))
        os.push(Fo::N)
        for t in os.filter(|t| match t { Fo::F(g) => g(1) == 2, Fo::N => false }) { c += match t { Fo::F(g) => g(50), Fo::N => 0 } }
        println("{c}") }
    0 }
"##,
        "158\n158\n158\n158\n158\n158\n",
    );
}

/// A guard that failed had already released the matched value, or armed its release twice,
/// and a `?` inside one lost what the arms had not taken.
#[test]
fn regression_a_failing_guard_leaves_the_value_to_later_arms() {
    prints(
        "regression_a_failing_guard_leaves_the_value_to_later_arms.nr",
        r##"enum Tok { W(string), T(i32, string), Num { v: i32, tag: string }, End }
func s(k: i32) -> string { "s{k}" + "!" }
func temporary(t: Tok) -> string {
    match t {
        Tok::T(n, _) if n > 50 => "big",
        Tok::T(n, w) if w.len() > 3 => w + "L",
        Tok::Num { v, .. } if v > 50 => "bignum",
        Tok::Num { tag, .. } => tag,
        Tok::T(_, w) => w,
        Tok::W(w) if w == "s1!" => "one",
        Tok::W(w) => w,
        Tok::End => "end",
    }
}
func bound(k: i32) -> string {
    val t = Tok::T(k, s(k))
    match t { Tok::T(n, _) if n > 50 => "big", Tok::T(_, w) => w, _ => "x" }
}
func opt(k: i32) -> Option<i32> { if k > 2 { Option::None } else { Option::Some(k) } }
func leaves(t: Tok, k: i32) -> Option<string> {
    match t { Tok::T(n, _) if n > opt(k)? => Option::Some("more"), Tok::T(_, w) => Option::Some(w), _ => Option::None }
}
func main() -> i32 {
    mut o: string = ""
    for r in 0..6 {
        o = temporary(Tok::T(60, s(1))) + temporary(Tok::T(6, s(22))) + temporary(Tok::T(6, s(2)))
        o = o + temporary(Tok::Num { v: 60, tag: s(3) }) + temporary(Tok::Num { v: 6, tag: s(4) })
        o = o + temporary(Tok::W(s(1))) + temporary(Tok::W(s(5))) + temporary(Tok::End)
        o = o + "|" + bound(60) + bound(7) + "|"
        o = o + (leaves(Tok::T(2, s(8)), 1) ?? "N") + (leaves(Tok::T(1, s(8)), 1) ?? "N") + (leaves(Tok::T(1, s(8)), 9) ?? "N")
    }
    println(o)
    0
}
"##,
        "bigs22!Ls2!bignums4!ones5!end|bigs7!|mores8!N\n",
    );
}

/// A temporary a guard built to read was never released, whichever way the guard turned out.
#[test]
fn regression_a_guard_releases_its_own_temporaries() {
    prints(
        "regression_a_guard_releases_its_own_temporaries.nr",
        r##"enum Tok { W(string), T(i32, string), End }
func s(k: i32) -> string { "s{k}" + "!" }
func mk(k: i32) -> Tok { Tok::T(k, s(k)) }
func size(t: &string) -> u64 { t.len() }
func pick(t: Tok, lim: u64) -> i32 {
    match t {
        Tok::T(n, _) if size(&s(1234)) > lim => 1,
        Tok::T(n, _) if size(&(s(55) + "x")) > lim => 2,
        Tok::T(n, w) if size(&w) > lim => 3,
        _ => 4,
    }
}
func main() -> i32 {
    mut out: string = ""
    for r in 0..10 {
        out = out + "{pick(mk(3), 5u64)}{pick(mk(3), 4u64)}{pick(mk(3), 2u64)}{pick(mk(1234567), 7u64)}{pick(mk(3), 9u64)} "
    }
    println(out)
    0
}
"##,
        "11134 11134 11134 11134 11134 11134 11134 11134 11134 11134 \n",
    );
}

/// A guard that moved a binding left the next arm a value already freed.
#[test]
fn regression_a_guard_cannot_move_a_binding() {
    let errors = rejected(
        "regression_a_guard_cannot_move_a_binding.nr",
        r##"enum Tok { W(string), T(i32, string), TT(string, string), End }
func s(k: i32) -> string { "s{k}" + "!" }
func len(t: &Tok) -> u64 { match t { Tok::End => 0, _ => 1 } }
func eat(s: string) -> bool { s.len() > 90 }
func f(t: Tok) -> Option<string> { Option::Some(match t { Tok::T(_, a) if eat(a) => "ate", Tok::T(n, tag) => tag, _ => "x" }) }
func main() -> i32 { for r in 0..6 { val a = f(Tok::T(7, s(1))) ?? "none"
        val b = f(Tok::T(60, s(1))) ?? "none"
        val c = f(Tok::T(6, s(1))) ?? "none"
        val d = f(Tok::TT(s(1), s(2))) ?? "none"
        if r == 5 { println("{a} {b} {c} {d}") } }
    0 }
"##,
    );
    assert!(
        errors.contains("moved out inside a `match` guard"),
        "{errors}"
    );
}

/// A guard that assigned the scrutinee freed what its own arm still read.
#[test]
fn regression_a_guard_cannot_replace_the_matched_value() {
    let errors = rejected(
        "regression_a_guard_cannot_replace_the_matched_value.nr",
        r##"enum Tok { W(string), T(i32, string), End }
func s(k: i32) -> string { "s{k}" + "!" }
func main() -> i32 { for r in 0..6 { mut t = Tok::T(3, s(1))
        val a = match t { Tok::T(n, _) if { t = Tok::End
                n > 9 } => "big", Tok::T(_, b) => b, _ => "x" }
        println(a) }
    0 }
"##,
    );
    assert!(
        errors.contains("cannot assign to 't' while it is borrowed"),
        "{errors}"
    );
}

/// A binding of the whole matched value (`y => ..`, `y @ P`) owned nothing, so the value
/// leaked and its destructor never ran.
#[test]
fn regression_a_whole_value_binding_owns_what_it_matched() {
    prints(
        "regression_a_whole_value_binding_owns_what_it_matched.nr",
        r##"enum Tok { W(string), T(i32, string), End }
struct D { id: i32 }
impl Drop for D { func drop(&mut self) { print("~{self.id} ") } }
func s(k: i32) -> string { "s{k}" + "!" }
func mk(k: i32) -> Tok { Tok::T(k, s(k)) }
func md(k: i32) -> D { D { id: k } }
func size(t: &Tok) -> i32 { match t { Tok::T(n, _) => *(&n), _ => 0 } }
func main() -> i32 {
    mut o: string = ""
    for r in 0..6 {
        val t = mk(4)
        val u = mk(5)
        val a = match mk(3) { y => size(&y) }
        val b = match t { y => size(&y) }
        val c = match u { y @ Tok::T(_, _) => size(&y), _ => 1 }
        val d = match s(3) { "a" => 4u64, x => x.len() }
        val e = match Option::Some(mk(6)) { Option::Some(y @ Tok::T(_, _)) => size(&y), _ => 1 }
        o = "{a}{b}{c}{d}{e}"
    }
    println(o)
    match md(1) { y => print("{y.id} ") }
    val d = D { id: 2 }
    match d { y => print("{y.id} ") }
    println("end")
    0
}
"##,
        "34536\n1 ~1 2 ~2 end\n",
    );
}

/// A `?` or `return` in a later operand lost the values the earlier ones had built, in every
/// form that takes more than one.
#[test]
fn regression_an_early_exit_releases_the_operands_beside_it() {
    prints(
        "regression_an_early_exit_releases_the_operands_beside_it.nr",
        r##"struct P { a: string, b: string }
enum E { Two(string, string), N }
func s(k: i32) -> string { "s{k}" + "!" }
func h(k: i32) -> Option<string> { if k == 0 { Option::None } else { Option::Some(s(k)) } }
func two(a: string, b: string) -> string { a + b }
func len3(a: &string, b: &string) -> u64 { a.len() + b.len() }
func array_form(k: i32) -> Option<string> { val a = [s(1), h(k)?]
    Option::Some(a[0] + a[1]) }
func tuple_form(k: i32) -> Option<string> { val a = (s(1), h(k)?)
    Option::Some(a.0 + a.1) }
func struct_form(k: i32) -> Option<string> { val a = P { a: s(1), b: h(k)? }
    Option::Some(a.a + a.b) }
func enum_form(k: i32) -> Option<string> { val a = E::Two(s(1), h(k)?)
    match a { E::Two(p, q) => Option::Some(p + q), _ => Option::None } }
func call_form(k: i32) -> Option<string> { Option::Some(two(s(1), h(k)?)) }
func method_form(k: i32) -> Option<string> { mut m: HashMap<string, string> = HashMap::new()
    m.insert(s(1), h(k)?)
    Option::Some(m.get(s(1))? + "") }
func closure_form(k: i32) -> Option<string> { val q = s(3)
    val g = move |z: string| z + q
    Option::Some(g(h(k)?)) }
func plus_form(k: i32) -> Option<string> { Option::Some(s(1) + h(k)?) }
func interp_form(k: i32) -> Option<string> { Option::Some("{s(1)}{h(k)?}") }
func chain_form(k: i32) -> Option<string> { Option::Some(s(1) + s(2) + h(k)? + s(4)) }
func coalesce_form(k: i32) -> Option<string> { Option::Some(two(s(1), h(k) ?? return Option::None)) }
func blockret_form(k: i32) -> Option<string> { Option::Some(two(s(1), { if k == 0 { return Option::None }
                s(2) })) }
func assign_form(k: i32) -> Option<string> { mut p = P { a: s(1), b: s(2) }
    p.a = h(k)?
    p.b = two(p.a.clone(), h(k)?)
    Option::Some(p.b) }
func borrowed_form(k: i32) -> Option<string> { val n = len3(&s(1), &h(k)?)
    Option::Some("{n}" + "") }
func main() -> i32 {
    mut o: string = ""
    for r in 0..6 {
        o = ""
        o = o + (array_form(0) ?? "N") + (array_form(3) ?? "N") + " "
        o = o + (tuple_form(0) ?? "N") + (tuple_form(3) ?? "N") + " "
        o = o + (struct_form(0) ?? "N") + (struct_form(3) ?? "N") + " "
        o = o + (enum_form(0) ?? "N") + (enum_form(3) ?? "N") + " "
        o = o + (call_form(0) ?? "N") + (call_form(3) ?? "N") + " "
        o = o + (method_form(0) ?? "N") + (method_form(3) ?? "N") + " "
        o = o + (closure_form(0) ?? "N") + (closure_form(3) ?? "N") + " "
        o = o + (plus_form(0) ?? "N") + (plus_form(3) ?? "N") + " "
        o = o + (interp_form(0) ?? "N") + (interp_form(3) ?? "N") + " "
        o = o + (chain_form(0) ?? "N") + (chain_form(3) ?? "N") + " "
        o = o + (coalesce_form(0) ?? "N") + (coalesce_form(3) ?? "N") + " "
        o = o + (blockret_form(0) ?? "N") + (blockret_form(3) ?? "N") + " "
        o = o + (assign_form(0) ?? "N") + (assign_form(3) ?? "N") + " "
        o = o + (borrowed_form(0) ?? "N") + (borrowed_form(3) ?? "N") + " "
    }
    println(o)
    0
}
"##,
        "Ns1!s3! Ns1!s3! Ns1!s3! Ns1!s3! Ns1!s3! Ns3! Ns3!s3! Ns1!s3! Ns1!s3! Ns1!s2!s3!s4! Ns1!s3! Ns1!s2! Ns3!s3! N6 \n",
    );
}

/// The same exits skipped the destructors of those values.
#[test]
fn regression_an_early_exit_runs_the_destructors_beside_it() {
    prints(
        "regression_an_early_exit_runs_the_destructors_beside_it.nr",
        r##"struct D { id: i32, s: string }
impl Drop for D { func drop(&mut self) { print("~{self.id} ") } }
func s(k: i32) -> string { "s{k}" + "!" }
func d(k: i32) -> D { D { id: k, s: s(k) } }
func hd(k: i32) -> Option<D> { if k == 0 { Option::None } else { Option::Some(d(k)) } }
func f(k: i32) -> Option<i32> { val a = [d(1), hd(k)?, d(3)]
    print("in ")
    Option::Some(a[1].id) }
func g(a: D, b: D) -> i32 { a.id + b.id }
func f2(k: i32) -> Option<i32> { Option::Some(g(d(5), hd(k)?)) }
func main() -> i32 { for r in 0..6 { val x = (f(0) ?? 0) + (f(2) ?? 0)
        print("| ")
        val y = (f2(0) ?? 0) + (f2(4) ?? 0)
        print("{x}{y}/") }
    println("")
    0 }
"##,
        "~1 in ~1 ~2 ~3 | ~5 ~4 ~5 29/~1 in ~1 ~2 ~3 | ~5 ~4 ~5 29/~1 in ~1 ~2 ~3 | ~5 ~4 ~5 29/~1 in ~1 ~2 ~3 | ~5 ~4 ~5 29/~1 in ~1 ~2 ~3 | ~5 ~4 ~5 29/~1 in ~1 ~2 ~3 | ~5 ~4 ~5 29/\n",
    );
}

/// A store into an element of a `&mut [T]` lost the value it replaced.
#[test]
fn regression_a_slice_store_releases_what_it_displaces() {
    prints(
        "regression_a_slice_store_releases_what_it_displaces.nr",
        r##"struct R { k: i32, name: string }
func s(k: i32) -> string { "s{k}" + "!" }
func setk(xs: &mut [string], k: i32) { xs[1] = s(k) }
func lit(xs: &mut [string]) { xs[0] = "lit" }
func setr(xs: &mut [R], k: i32) { xs[0] = R { k: k, name: s(k) }
    xs[1].name = s(k + 1) }
func main() -> i32 {
    mut a: [string; 2] = [s(1), s(2)]
    mut v: Vec<string> = Vec::new()
    v.push(s(3))
    v.push(s(4))
    mut r: Vec<R> = Vec::new()
    r.push(R { k: 1, name: s(7) })
    r.push(R { k: 2, name: s(8) })
    for i in 0..10 {
        setk(&mut a, 10 + i)
        setk(&mut v, 20 + i)
        lit(&mut a)
        lit(&mut v)
        setr(&mut r, 30 + i)
    }
    println("{a[0]} {a[1]} {v[0]} {v[1]} {r[0].name} {r[1].name}")
    0
}
"##,
        "lit s19! lit s29! s39! s40!\n",
    );
}

/// A slice element was addressed before the value was evaluated, unlike every other place.
#[test]
fn regression_a_store_evaluates_its_value_before_a_slice_or_borrowed_place() {
    prints(
        "regression_a_store_evaluates_its_value_before_a_slice_or_borrowed_place.nr",
        r##"func note(log: &mut Vec<i32>, k: i32, r: i32) -> i32 { log.push(k)
    r }
func inslice(xs: &mut [i32], log: &mut Vec<i32>) { xs[note(log, 1, 0) as u64] = note(log, 2, 9) }
func inarr(log: &mut Vec<i32>) -> i32 { mut xs = [1, 2]
    xs[note(log, 1, 0) as u64] = note(log, 2, 9)
    xs[0] }
func invec(log: &mut Vec<i32>) -> i32 { mut xs: Vec<i32> = Vec::new()
    xs.push(1)
    xs[note(log, 1, 0) as u64] = note(log, 2, 9)
    xs[0] }
func main() -> i32 {
    mut log: Vec<i32> = Vec::new()
    mut a = [1, 2]
    inslice(&mut a, &mut log)
    val b = inarr(&mut log)
    val c = invec(&mut log)
    println("{a[0]}{b}{c} {log[0]}{log[1]} {log[2]}{log[3]} {log[4]}{log[5]}")
    0
}
"##,
        "999 21 21 21\n",
    );
}

/// The pointer of `*f(..) = v` was evaluated before `v`.
#[test]
fn regression_a_store_through_a_call_evaluates_its_value_first() {
    prints(
        "regression_a_store_through_a_call_evaluates_its_value_first.nr",
        r##"struct L { a: string, b: string }
func s(k: i32) -> string { "s{k}" + "!" }
func pick(l: &mut L) -> &mut string { print("1")
    &mut l.a }
func put(k: i32) -> string { print("2")
    s(k) }
func main() -> i32 {
    mut l = L { a: s(1), b: s(2) }
    for i in 0..3 { *pick(&mut l) = put(i) }
    println("{l.a} {l.b}")
    0
}
"##,
        "212121s2! s2!\n",
    );
}

/// An exit in the index of a store lost the value waiting to be stored.
#[test]
fn regression_an_exit_inside_a_store_releases_the_new_value() {
    prints(
        "regression_an_exit_inside_a_store_releases_the_new_value.nr",
        r##"struct L { a: string, b: string }
func s(k: i32) -> string { "s{k}" + "!" }
func at(l: &mut L) -> &mut string { &mut l.a }
func opt(k: i32) -> Option<u64> { if k > 2 { Option::None } else { Option::Some(1u64) } }
func d(l: &mut L, k: i32) -> i32 { *at(l) = { if k == 2 { return 7 }
        s(k) }
    k }
func e(xs: &mut [string], k: i32) -> Option<i32> { xs[opt(k)?] = s(k)
    Option::Some(k) }
func gq(t: Option<string>, k: i32) -> Option<i32> {
    match t { Option::Some(w) if w.len() > s(900).len() - opt(k)? => Option::Some(1), Option::Some(w) => Option::Some(2), _ => Option::Some(3) }
}
func main() -> i32 {
    mut l = L { a: s(1), b: s(2) }
    mut v: Vec<string> = Vec::new()
    v.push(s(1))
    v.push(s(2))
    mut o: string = ""
    for i in 0..5 {
        o = o + "{d(&mut l, i)}{e(&mut v, i) ?? 9}56{gq(Option::Some(s(i)), i) ?? 8}{l.a}{v[1]} "
    }
    println(o)
    0
}
"##,
        "00562s0!s0! 11562s1!s1! 72562s1!s2! 39568s3!s2! 49568s4!s2! \n",
    );
}

/// `P { a: x, ..make() }` lost the `a` the temporary base held.
#[test]
fn regression_an_update_releases_the_fields_it_overrides() {
    prints(
        "regression_an_update_releases_the_fields_it_overrides.nr",
        r##"struct P { a: string, b: string, c: string }
func s(k: i32) -> string { "s{k}" + "!" }
func mk() -> P { P { a: s(7), b: s(8), c: s(9) } }
func main() -> i32 { for i in 0..6 { val p = P { a: s(i), ..mk() }
        print("{p.a}{p.b}") }
    for i in 0..6 { val b = mk()
        val p = P { a: s(i), ..b }
        print("{p.a}{p.b}") }
    println("")
    0 }
"##,
        "s0!s8!s1!s8!s2!s8!s3!s8!s4!s8!s5!s8!s0!s8!s1!s8!s2!s8!s3!s8!s4!s8!s5!s8!\n",
    );
}

/// The same with destructors, over a temporary base and a named one.
#[test]
fn regression_an_update_runs_the_destructors_it_overrides() {
    prints(
        "regression_an_update_runs_the_destructors_it_overrides.nr",
        r##"struct D { id: i32 }
impl Drop for D { func drop(&mut self) { print("~{self.id}") } }
struct Q { d: D, e: D, n: i32 }
func mq(k: i32) -> Q { Q { d: D { id: k }, e: D { id: k + 1 }, n: 0 } }
func main() -> i32 { { val q = Q { d: D { id: 1 }, ..mq(10) }
        print("m") }
    { val b = mq(20)
        val q = Q { e: D { id: 2 }, ..b }
        print("m") }
    println("")
    0 }
"##,
        "~10m~1~11m~20~2~21\n",
    );
}

/// A struct an `if` or `match` built for one reader was never released, and its destructors
/// never ran.
#[test]
fn regression_a_value_a_branch_yields_is_released_by_its_reader() {
    prints(
        "regression_a_value_a_branch_yields_is_released_by_its_reader.nr",
        r##"struct P { a: string, b: string }
struct D { id: i32 }
impl Drop for D { func drop(&mut self) { print("~{self.id}") } }
struct Q { d: D, e: D }
func s(k: i32) -> string { "s{k}" + "!" }
func mk(k: i32) -> P { P { a: s(k), b: s(k + 1) } }
func mq(k: i32) -> Q { Q { d: D { id: k }, e: D { id: k + 1 } } }
func main() -> i32 {
    mut o: string = ""
    for i in 0..6 {
        val c = i % 2 == 0
        val n = (if c { mk(1) } else { mk(10) }).a.len()
        val m = (match i { 0 => mk(1), _ => mk(20) }).b.len()
        val p = P { a: s(5), ..(if c { mk(1) } else { mk(10) }) }
        val q = (if c { mk(1) } else { mk(10) }).b
        val w = (if c { s(1) } else { s(10) }) == s(1)
        val u = [if c { mk(1) } else { mk(10) }, mk(3)][0].a
        o = o + "{n}{m}{p.b}{q}{w}{u} "
    }
    println(o)
    { val z = Q { d: D { id: 99 }, ..(if o.len() > 3 { mq(1) } else { mq(5) }) }
        print("m") }
    println("")
    { val k = (if o.len() > 3 { mq(1) } else { mq(5) }).d.id
        print("m{k}") }
    println("")
    0
}
"##,
        "33s2!s2!trues1! 44s11!s11!falses10! 34s2!s2!trues1! 44s11!s11!falses10! 34s2!s2!trues1! 44s11!s11!falses10! \n~1m~99~2\n~2~1m1\n",
    );
}

/// The same over tensors, tuples, `loop` results and places the branch moves out.
#[test]
fn regression_tensors_and_tuples_a_branch_yields_are_released() {
    prints(
        "regression_tensors_and_tuples_a_branch_yields_are_released.nr",
        r##"struct M { w: Tensor<f32, [2]>, n: string }
func t(k: f32) -> Tensor<f32, [2]> { Tensor::<f32, [2]>::ones() * k }
func m(k: f32) -> M { M { w: t(k), n: "m" + "{k}" } }
func pr(k: i32) -> (string, i32) { ("p{k}" + "q", k) }
func main() -> i32 {
    mut a = 0.0f32
    mut o = 0u64
    for i in 0..6 {
        val c = i % 2 == 0
        a = a + (if c { t(1.0) } else { t(2.0) }).sum()
        a = a + (match i { 0 => t(1.0), _ => t(2.0) } + t(1.0)).sum()
        a = a + (if c { m(1.0) } else { m(2.0) }).w.sum()
        val keep = m(3.0)
        val other = m(4.0)
        a = a + (if c { keep } else { other }).w.sum()
        o = o + (if c { pr(1) } else { pr(20) }).0.len()
        o = o + (loop { if c { break pr(1) }
                break pr(20) }).0.len()
        val p = pr(3)
        o = o + (match c { true => p, false => pr(200) }).0.len()
        val x = pr(4)
        o = o + (if c { &x } else { &x }).0.len()
        val f = if c { |z: i32| -> i32 { z + i } } else { |z: i32| -> i32 { z } }
        o = o + f(1) as u64
        mut v: Vec<(string, i32)> = Vec::new()
        v.push(if c { x } else { pr(6) })
        o = o + v[0].0.len()
    }
    println("{a} {o}")
    0
}
"##,
        "112.0 114\n",
    );
}
