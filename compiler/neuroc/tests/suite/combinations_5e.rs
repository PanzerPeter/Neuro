// The 5E combination sweep: each row is a small program that meets the sub-phase's pattern
// completion (tuple, struct and string-literal patterns, `field: pattern` destructuring, the
// `()` pattern, `if val` statements) and the newest 5D features (`Rng`, shortest float text)
// with each other and with older ones: a trait impl and a bound, a generic body, an imported
// module, a definition after its use, a closure, a `break` value, a held borrow, fresh owners.
// Every row's exit code was worked by hand before it first ran, and its comment names the
// equivalent forms it computes. The harness is the 5D sweep's: `-O 0` and `-O 2` must agree,
// and on Linux the `-O 0` binary runs again under AddressSanitizer.

use crate::combinations_5d::{Row, check};

#[test]
fn string_patterns_through_bound_closure_and_break() {
    check(&Row {
        name: "string_patterns_through_bound_closure_and_break",
        files: &[(
            "string_patterns_through_bound_closure_and_break.nr",
            r##"// F1 string pattern x C13 trait impl via bound, C7 closure, C6 break, equivalence 4 ways
// oracle: classify("go")=1 "stop"=2 other=3; words go,stop,x,go -> 1+2+3+1=7 per way, 4 ways=28, 10 rounds=280 -> return 280/10=28
trait Cls { func cls(&self) -> i32 }
struct W { s: string }
impl Cls for W {
    func cls(&self) -> i32 {
        match &self.s { "go" => 1, "stop" => 2, _ => 3 }
    }
}
func via<T: Cls>(t: &T) -> i32 { t.cls() }
func flat(s: &string) -> i32 { if s == "go" { 1 } else if s == "stop" { 2 } else { 3 } }
func early(s: &string) -> i32 {
    if val "go" = s { return 1 }
    if val "stop" = s { return 2 }
    return 3
}
func main() -> i32 {
    mut total = 0
    for r in 0..10 {
        mut v: Vec<W> = Vec::new()
        v.push(W { s: "g" + "o" })
        v.push(W { s: "stop".clone() })
        v.push(W { s: "x" + "" })
        v.push(W { s: "go" + "" })
        for i in 0..v.len() {
            val f = |w: &W| match &w.s { "go" => 1, "stop" => 2, _ => 3 }
            val a = via(&v[i])
            val b = f(&v[i])
            val c = flat(&v[i].s)
            val d = loop { break early(&v[i].s) }
            total += a + b + c + d
        }
    }
    total / 10
}
"##,
        )],
        exit: 28,
        device: false,
    });
}

#[test]
fn tuple_patterns_four_ways() {
    check(&Row {
        name: "tuple_patterns_four_ways",
        files: &[(
            "tuple_patterns_four_ways.nr",
            r##"// F1 tuple pattern x C5 match arm nested, C2 nested tail, C3 return, C4 val; equivalence
// oracle: sign pair (a>0, b>0): (T,T)=3 (T,F)=2 (F,T)=1 (F,F)=0
// pairs (1,1)=3 (1,-1)=2 (-1,1)=1 (-1,-1)=0 sum 6; four ways -> 24
func m(a: i32, b: i32) -> i32 {
    match (a > 0, b > 0) { (true, true) => 3, (true, false) => 2, (false, true) => 1, (false, false) => 0 }
}
func n(a: i32, b: i32) -> i32 {
    if a > 0 { if b > 0 { 3 } else { 2 } } else { if b > 0 { 1 } else { 0 } }
}
func r(a: i32, b: i32) -> i32 {
    val t = (a > 0, b > 0)
    match t {
        (true, x) => {
            if x { return 3 }
            return 2
        },
        (false, true) => return 1,
        _ => return 0,
    }
}
func w(a: i32, b: i32) -> i32 {
    val v = match (a, b) { (x, y) if x > 0 && y > 0 => 3, (x, _) if x > 0 => 2, (_, y) if y > 0 => 1, _ => 0 }
    v
}
func main() -> i32 {
    mut s = 0
    val ps = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    for i in 0..4 {
        val (a, b) = ps[i]
        s += m(a, b) + n(a, b) + r(a, b) + w(a, b)
    }
    s
}
"##,
        )],
        exit: 24,
        device: false,
    });
}

#[test]
fn struct_patterns_in_a_generic_struct_method() {
    check(&Row {
        name: "struct_patterns_in_a_generic_struct_method",
        files: &[(
            "struct_patterns_in_a_generic_struct_method.nr",
            r##"// F1 struct pattern x C9 generic struct, C13 method; owner fields under ASan
// oracle: P{x:0,y} -> y ; P{x, y:0} -> x*10 ; else x+y
// (0,5)=5, (3,0)=30, (2,2)=4 => 39
struct P<T> { x: i32, y: i32, tag: T }
impl<T> P<T> {
    func score(&self) -> i32 {
        match self { P { x: 0, y, .. } => y, P { x, y: 0, .. } => x * 10, P { x, y, .. } => x + y }
    }
}
func main() -> i32 {
    mut t = 0
    for k in 0..10 {
        val a = P { x: 0, y: 5, tag: "a" + "b" }
        val b = P { x: 3, y: 0, tag: 7 }
        mut v: Vec<i32> = Vec::new()
        v.push(1)
        val c = P { x: 2, y: 2, tag: v }
        t += a.score() + b.score() + c.score()
        println("{a.tag}")
    }
    t / 10
}
"##,
        )],
        exit: 39,
        device: false,
    });
}

#[test]
fn field_patterns_through_a_held_borrow_and_by_value() {
    check(&Row {
        name: "field_patterns_through_a_held_borrow_and_by_value",
        files: &[(
            "field_patterns_through_a_held_borrow_and_by_value.nr",
            r##"// F2 field: pattern destructuring x C12 held borrow (match through &), nested, owner field
// oracle: through borrow: q=2,m=4,b len 2 -> 2*10+4+2 = 26 ; then by-value destructure moves: 26 again; per round 52; /10 rounds -> 52
struct Inner { a: i32, b: string }
struct Outer { i: Inner, n: i32 }
func main() -> i32 {
    mut t = 0
    for k in 0..10 {
        val o = Outer { i: Inner { a: 2, b: "x" + "y" }, n: 4 }
        {
            val r = &o
            match r { Outer { i: Inner { a: q, .. }, n: m } => { t += q * 10 + m + r.i.b.len() as i32 } }
        }
        val Outer { i: Inner { a: q, b: bs }, n: m } = o
        t += q * 10 + m + bs.len() as i32
        println("{bs}")
    }
    t / 10
}
"##,
        )],
        exit: 52,
        device: false,
    });
}

#[test]
fn unit_pattern_in_results_closures_and_generics() {
    check(&Row {
        name: "unit_pattern_in_results_closures_and_generics",
        files: &[(
            "unit_pattern_in_results_closures_and_generics.nr",
            r##"// F3 () pattern x Result<(), string> in closure, generic fn, if val
// oracle: chk(5)=Ok, chk(-1)=Err("neg") -> counts: ok 1 -> +1, err len 3 -> +3; ways: match, if val, closure -> 3*(1+3)=12
func chk(x: i32) -> Result<(), string> { if x >= 0 { Ok(()) } else { Err("n" + "eg") } }
func cnt<T>(r: Result<(), T>) -> i32 { match r { Ok(()) => 1, Err(_) => 0 } }
func main() -> i32 {
    mut t = 0
    for k in 0..10 {
        t = 0
        t += match chk(5) { Ok(()) => 1, Err(e) => e.len() as i32 }
        t += match chk(-1) { Ok(()) => 1, Err(e) => e.len() as i32 }
        if val Ok(()) = chk(5) { t += 1 }
        if val Err(e) = chk(-1) { t += e.len() as i32 }
        val f = |x: i32| match chk(x) { Ok(()) => 1, Err(e) => e.len() as i32 }
        t += f(5) + f(-1)
        t += cnt(chk(3)) - 1
    }
    t
}
"##,
        )],
        exit: 12,
        device: false,
    });
}

#[test]
fn if_val_statement_and_shortest_float_text() {
    check(&Row {
        name: "if_val_statement_and_shortest_float_text",
        files: &[(
            "if_val_statement_and_shortest_float_text.nr",
            r##"// F4 if val statement non-tail different branch types; F5 float printing in match arm, generic
// oracle: prints 0.1, 0.30000000000000004, 1e+16, 0.0001, 1e-05 (two exponent digits) ; returns 5
func show<T: Float>(x: T) -> i32 {
    println("{x}")
    1
}
func main() -> i32 {
    mut n = 0
    val o: Option<f64> = Some(0.1 + 0.2)
    if val Some(v) = o {
        println("{v}")
        5
    } else { "no" }
    n += show(0.1f32)
    n += match o { Some(v) => show(v), None => 0 }
    n += show(1e16)
    n += show(0.0001)
    n += show(0.00001f32)
    n
}
"##,
        )],
        exit: 5,
        device: false,
    });
}

#[test]
fn rng_streams_through_generics_and_methods() {
    check(&Row {
        name: "rng_streams_through_generics_and_methods",
        files: &[(
            "rng_streams_through_generics_and_methods.nr",
            r##"// F6 Rng x C9 generic fn by &mut, C13 method, equivalence: split stream reproducible, from_state
// oracle: same seed draws equal; from_state(state) continues identically; permutation(5) sums to 10; 4 checks -> 4
struct Sim { r: Rng }
impl Sim { func draw(&mut self) -> f64 { self.r.uniform() } }
func take<R>(r: &mut Rng) -> f64 { r.uniform() }
func main() -> i32 {
    mut n = 0
    mut a = Rng::seed(42)
    mut b = Rng::seed(42)
    val x = a.uniform()
    val y = take::<i32>(&mut b)
    if x == y { n += 1 }
    val st = a.state()
    mut c = Rng::from_state(st)
    if a.uniform() == c.uniform() { n += 1 }
    mut s = Sim { r: Rng::seed(42) }
    if s.draw() == x { n += 1 }
    val p = a.permutation(5)
    if p.sum() == 10 { n += 1 }
    n
}
"##,
        )],
        exit: 4,
        device: false,
    });
}

#[test]
fn tuple_of_fresh_strings_as_scrutinee() {
    check(&Row {
        name: "tuple_of_fresh_strings_as_scrutinee",
        files: &[(
            "tuple_of_fresh_strings_as_scrutinee.nr",
            r##"// F1 tuple of fresh owners as scrutinee (fresh owner in read-only position), ASan
// oracle: match (mk("go"), mk("x")) { ("go", "x") => 5, ("go", _) => 3, _ => 1 } -> 5 ; second pair ("x","go") -> 1; binding arm (a, b) lens 2+2 -> 4 ; 5 + 1 + 4 = 10 per round -> /10 rounds -> 10
func mk(s: string) -> string { s + "" }
func main() -> i32 {
    mut t = 0
    for k in 0..10 {
        t += match (mk("go"), mk("x")) { ("go", "x") => 5, ("go", _) => 3, _ => 1 }
        t += match (mk("x"), mk("go")) { ("go", "x") => 5, ("go", _) => 3, _ => 1 }
        t += match (mk("ab"), mk("cd")) { ("go", _) => 0, (a, b) => (a.len() + b.len()) as i32 }
    }
    t / 10
}
"##,
        )],
        exit: 10,
        device: false,
    });
}

#[test]
fn struct_pattern_on_a_fresh_drop_value() {
    check(&Row {
        name: "struct_pattern_on_a_fresh_drop_value",
        files: &[(
            "struct_pattern_on_a_fresh_drop_value.nr",
            r##"// F1 string pattern on fresh call result and on a Vec element through index, struct with Drop scrutinee
// oracle: drops print "d" once per Holder; match make() { Holder { n: 1, .. } => 7, _ => 0 } -> 7, Drop runs -> 10 "d" lines; return 7
struct Holder { n: i32, v: Vec<i32> }
impl Drop for Holder { func drop(&mut self) { println("d") } }
func make() -> Holder {
    mut v: Vec<i32> = Vec::new()
    v.push(3)
    Holder { n: 1, v: v }
}
func main() -> i32 {
    mut t = 0
    for k in 0..10 {
        t += match make() { Holder { n: 1, .. } => 7, _ => 0 }
    }
    t / 10
}
"##,
        )],
        exit: 7,
        device: false,
    });
}

#[test]
fn imported_struct_patterns_and_late_definition() {
    check(&Row {
        name: "imported_struct_patterns_and_late_definition",
        files: &[
            (
                "imported_struct_patterns_and_late_definition.nr",
                r##"// F1 struct pattern x C11 imported module struct, C10 defined after use
// oracle: area(Shape{w:2,h:3}) -> 6 ; Shape{w:0,..} -> 0 ; via module path pattern: 6+0+6 = 12
import geo::{Shape, make}
import geo
func main() -> i32 {
    val a = make(2, 3)
    val b = make(0, 9)
    later(&a) + later(&b) + match a { geo::Shape { w: 0, .. } => 0, geo::Shape { w, h } => w * h }
}
func later(s: &Shape) -> i32 { match s { Shape { w: 0, .. } => 0, Shape { w, h } => w * h } }
"##,
            ),
            (
                "geo.nr",
                r##"export struct Shape { export w: i32, export h: i32 }
export func make(w: i32, h: i32) -> Shape { Shape { w: w, h: h } }
"##,
            ),
        ],
        exit: 12,
        device: false,
    });
}

#[test]
fn shadowing_binding_in_a_tuple_arm() {
    check(&Row {
        name: "shadowing_binding_in_a_tuple_arm",
        files: &[(
            "shadowing_binding_in_a_tuple_arm.nr",
            r##"// probe lead: name-keyed shadow in match arm tuple pattern; owner shadowed by same name; ASan
// oracle: val s = "abc"; match (s, 1) { (s, n) => s.len() + n } -> 4 ; then new s; 10 rounds -> 40/10=4
func main() -> i32 {
    mut t = 0
    for k in 0..10 {
        val s = "ab" + "c"
        val r = match (s, 1) { (s, n) => s.len() as i32 + n }
        t += r
    }
    t / 10
}
"##,
        )],
        exit: 4,
        device: false,
    });
}

#[test]
fn destructuring_shadows_and_field_patterns() {
    check(&Row {
        name: "destructuring_shadows_and_field_patterns",
        files: &[(
            "destructuring_shadows_and_field_patterns.nr",
            r##"// destructuring val shadow: val (x, y) = (x, y) with owners; val P { a: a, .. } = a
// oracle: x="ab" y="c" -> after swap destructure val (x, y) = (y, x): x="c" y="ab" -> x.len()*10+y.len() = 12
struct P { a: string, b: i32 }
func main() -> i32 {
    mut t = 0
    for k in 0..10 {
        val x = "a" + "b"
        val y = "c" + ""
        val (x, y) = (y, x)
        t += x.len() as i32 * 10 + y.len() as i32
        val a = P { a: "q" + "", b: 1 }
        val P { a: a, .. } = a
        t += a.len() as i32 - 1
    }
    t / 10
}
"##,
        )],
        exit: 12,
        device: false,
    });
}

#[test]
fn rng_fills_permutations_and_splits() {
    check(&Row {
        name: "rng_fills_permutations_and_splits",
        files: &[(
            "rng_fills_permutations_and_splits.nr",
            r##"// Rng x C7 closure capture by &mut? (closure taking &mut Rng param), C9 generic struct, C8 vec element, tensor fill under ASan
// oracle: two generators seeded 7 fill the same random_uniform tensor -> equal -> diff sum 0; permutation(6) sum 15 each round
// checks per round: fills equal (1), perm sum 15 (1), split streams differ from parent next draw (1) -> 3 per round; 10 rounds -> 30
struct Box<T> { v: T }
func main() -> i32 {
    mut n = 0
    for k in 0..10 {
        mut a = Rng::seed(7)
        mut b = Box { v: Rng::seed(7) }
        val ta = Tensor::<f32, [8]>::random_uniform(&mut a, low: 0.0, high: 1.0)
        val tb = Tensor::<f32, [8]>::random_uniform(&mut b.v, low: 0.0, high: 1.0)
        if (ta - tb).sum() == 0.0f32 { n += 1 }
        val f = |r: &mut Rng| r.permutation(6).sum()
        if f(&mut a) == 15 { n += 1 }
        mut c = a.split()
        if c.uniform() != a.uniform() { n += 1 }
    }
    n
}
"##,
        )],
        exit: 30,
        device: false,
    });
}

#[test]
fn self_struct_pattern_and_store_through_mut_self() {
    check(&Row {
        name: "self_struct_pattern_and_store_through_mut_self",
        files: &[(
            "self_struct_pattern_and_store_through_mut_self.nr",
            r##"// struct pattern through &mut borrow arm, store through matched binding (C12 store), Self { .. } in impl
// oracle: c.n starts 0; first bump takes the Self { n: 0, .. } arm -> 5; second bump -> 6
struct Cnt { n: i32, name: string }
impl Cnt {
    func bump(&mut self) {
        match self {
            Self { n: 0, .. } => { self.n = 5 },
            _ => { self.n += 1 },
        }
    }
}
func main() -> i32 {
    mut t = 0
    for k in 0..10 {
        mut c = Cnt { n: 0, name: "z" + "" }
        c.bump()
        c.bump()
        t += c.n
    }
    t / 10
}
"##,
        )],
        exit: 6,
        device: false,
    });
}

#[test]
fn field_pattern_val_else_and_map_key_strings() {
    check(&Row {
        name: "field_pattern_val_else_and_map_key_strings",
        files: &[(
            "field_pattern_val_else_and_map_key_strings.nr",
            r##"// field: pattern in val-else with else binding; string pattern on map key iteration
// oracle: val Some(P { a: x, .. }) = get(true) else { return 99 } -> x=3
// then keys loop: count keys matching "b" via match -> 1 ; total 4
struct P { a: i32, b: string }
func get(f: bool) -> Option<P> { if f { Some(P { a: 3, b: "k" + "" }) } else { None } }
func main() -> i32 {
    mut t = 0
    for k in 0..10 {
        val Some(P { a: x, .. }) = get(true) else { return 99 }
        mut m: HashMap<string, i32> = HashMap::new()
        m.insert("a" + "", 1)
        m.insert("b" + "", 2)
        mut hit = 0
        for key in m.keys() {
            hit += match key { "b" => 1, _ => 0 }
        }
        t += x + hit
    }
    t / 10
}
"##,
        )],
        exit: 4,
        device: false,
    });
}

#[test]
fn shortest_float_text_of_half_types_and_infinities() {
    check(&Row {
        name: "shortest_float_text_of_half_types_and_infinities",
        files: &[(
            "shortest_float_text_of_half_types_and_infinities.nr",
            r##"// float shortest printing of f16/bf16, tensor element, struct field through format hole, closure result; negative zero, inf
// oracle lines: 0.3333 (f16) / 0.334 (bf16 holds 0.333984375) / -0.0 / inf / -inf / 2.5 ; return 6
func main() -> i32 {
    val h = 1.0f16 / 3.0
    val b = 1.0bf16 / 3.0
    val z = -0.0
    val i = 1.0 / 0.0
    val t: Tensor<f32, [2]> = [2.5, -1.0]
    val f = || -i
    println("{h}")
    println("{b}")
    println("{z}")
    println("{i}")
    println("{f()}")
    println("{t[0]}")
    6
}
"##,
        )],
        exit: 6,
        device: false,
    });
}

#[test]
fn fresh_owners_discarded_by_patterns() {
    check(&Row {
        name: "fresh_owners_discarded_by_patterns",
        files: &[(
            "fresh_owners_discarded_by_patterns.nr",
            r##"// fresh owners discarded by patterns (lead: fresh owner in read-only position), ASan
// oracle per round: match mk() {H{n:1,..}=>1} 1; if val (1, _) = (1, s()) 1; val (a, _) = (2, s()) a=2; val H { n: q, .. } = mk() q=1; val [x, _] = [s(), s()] x.len()=2 -> 7
struct H { n: i32, v: Vec<i32>, s: string }
func s() -> string { "ab" + "" }
func mk() -> H {
    mut v: Vec<i32> = Vec::new()
    v.push(3)
    H { n: 1, v: v, s: s() }
}
func main() -> i32 {
    mut t = 0
    for k in 0..10 {
        t += match mk() { H { n: 1, .. } => 1, _ => 0 }
        if val (1, _) = (1, s()) { t += 1 }
        val (a, _) = (2, s())
        t += a
        val H { n: q, .. } = mk()
        t += q
        val [x, _] = [s(), s()]
        t += x.len() as i32
    }
    t / 10
}
"##,
        )],
        exit: 7,
        device: false,
    });
}

#[test]
fn generic_tuple_match_moves_its_owner() {
    check(&Row {
        name: "generic_tuple_match_moves_its_owner",
        files: &[(
            "generic_tuple_match_moves_its_owner.nr",
            r##"// generic fn matching tuple with generic T owner (C9), T = string and i32; ASan
// oracle: pick("ab", true) -> "ab" len 2 ; pick(5, false) -> 0 default ; pick(7, true) -> 7 ; total 9
func pick<T>(x: T, d: T, f: bool) -> T {
    match (x, f) { (v, true) => v, (_, false) => d }
}
func main() -> i32 {
    mut t = 0
    for k in 0..10 {
        val s = pick("a" + "b", "" + "", true)
        t += s.len() as i32 + pick(5, 0, false) + pick(7, 0, true)
    }
    t / 10
}
"##,
        )],
        exit: 9,
        device: false,
    });
}

#[test]
fn string_patterns_in_trait_default_and_variant_payload() {
    check(&Row {
        name: "string_patterns_in_trait_default_and_variant_payload",
        files: &[(
            "string_patterns_in_trait_default_and_variant_payload.nr",
            r##"// trait default method with string pattern (C13 default body) + enum struct-variant payload with string pattern
// oracle: Cmd::Say { word: "hi" } -> 1 ; Say {word:"yo"} -> 2 ; Quit -> 3 ; kind() and code() -> 12 per round, 10 rounds / 20 -> 6
enum Cmd { Say { word: string }, Quit }
trait Named {
    func word(&self) -> string
    func kind(&self) -> i32 { match self.word() { "hi" => 1, "yo" => 2, _ => 3 } }
}
impl Named for Cmd {
    func word(&self) -> string {
        match self { Cmd::Say { word: "hi" } => "hi" + "", Cmd::Say { .. } => "yo" + "", Cmd::Quit => "q" + "" }
    }
}
func code(c: &Cmd) -> i32 {
    match c { Cmd::Say { word: "hi" } => 1, Cmd::Say { .. } => 2, Cmd::Quit => 3 }
}
func main() -> i32 {
    mut t = 0
    for k in 0..10 {
        val a = Cmd::Say { word: "h" + "i" }
        val b = Cmd::Say { word: "y" + "o" }
        val c = Cmd::Quit
        t += a.kind() + b.kind() + c.kind() + code(&a) + code(&b) + code(&c)
    }
    t / 20
}
"##,
        )],
        exit: 6,
        device: false,
    });
}

// Rows from the debug sweep after the 5E items past pattern completion: one impl per trait
// argument list, impl coverage, `impl Trait` from trait methods, named arguments, bounds and
// trait objects, surface gaps, temporaries and enum destructors, checked integer tensor
// bodies and device code, crossed with older features.

#[test]
fn enum_drop_through_temporary_generic_and_borrowed_match() {
    check(&Row {
        name: "enum_drop_through_temporary_generic_and_borrowed_match",
        files: &[(
            "enum_drop_through_temporary_generic_and_borrowed_match.nr",
            r##"// enum Drop x temporary arg, generic fn, match on borrow. oracle exit 27
// stdout: dB dB dA1 dB dA2 dA1
enum Res { A(i32), B(string) }
impl Drop for Res {
    func drop(&mut self) {
        match self {
            Res::A(n) => println("dA{n}"),
            Res::B(_) => println("dB")
        }
    }
}
func make(k: i32) -> Res { if k > 0 { Res::A(k) } else { Res::B("neg" + "") } }
func val_of(r: &Res) -> i32 { match r { Res::A(n) => n, Res::B(_) => 3 } }
func gen<T>(x: T) -> T { x }
func main() -> i32 {
    mut t = 0
    for i in 0..3 {
        t += val_of(&make(i))
        val r = gen(make(i - 1))
        t += match &r { Res::A(n) => n, Res::B(_) => 10 }
    }
    t
}
"##,
        )],
        exit: 27,
        device: false,
    });
}

#[test]
fn operator_impl_pick_with_fresh_owners_and_a_bound() {
    check(&Row {
        name: "operator_impl_pick_with_fresh_owners_and_a_bound",
        files: &[(
            "operator_impl_pick_with_fresh_owners_and_a_bound.nr",
            r##"// one impl per trait arg list x method pick by arg x operator bound x fresh owners. oracle 51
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
func total(m: &M) -> i32 {
    mut t = 0
    for i in 0..m.v.len() { t += m.v[i] }
    t
}
func sum2<T: Add<Output = T>>(a: T, b: T) -> T { a + b }
func one(x: i32) -> M {
    mut v: Vec<i32> = Vec::new()
    v.push(x)
    M { v: v }
}
func main() -> i32 {
    mut t = 0
    for k in 0..10 {
        val a = one(1) + one(2)
        val b = one(1) + &one(2)
        val c = one(1).add(&one(2))
        val d = one(1).add(one(2))
        val e = sum2(one(1), one(2))
        t += total(&a) + total(&b) + total(&c) + total(&d) + total(&e)
    }
    t / 10
}
"##,
        )],
        exit: 51,
        device: false,
    });
}

#[test]
fn impl_trait_from_a_trait_method_and_a_generic_fn() {
    check(&Row {
        name: "impl_trait_from_a_trait_method_and_a_generic_fn",
        files: &[(
            "impl_trait_from_a_trait_method_and_a_generic_fn.nr",
            r##"// impl Trait from trait method and generic fn. oracle 20 + 12 + 20 + 12 = 64
trait Src { func items(&self) -> impl Iterator<Item = i32> }
struct S { v: Vec<i32> }
impl Src for S {
    func items(&self) -> impl Iterator<Item = i32> { self.v.iter().map(|x| x * 2) }
}
func quads<T: Src>(s: &T) -> impl Iterator<Item = i32> { s.items().filter(|x| x % 4 == 0) }
func sum<I: Iterator<Item = i32>>(it: I) -> i32 {
    mut t = 0
    for x in it { t += x }
    t
}
func main() -> i32 {
    mut v: Vec<i32> = Vec::new()
    for i in 1..5 { v.push(i) }
    val s = S { v: v }
    mut a = 0
    for x in s.items() { a += x }
    mut b = 0
    for x in quads(&s) { b += x }
    val c = sum(s.items())
    val d = sum(quads(&s))
    a + b + c + d
}
"##,
        )],
        exit: 64,
        device: false,
    });
}

#[test]
fn dyn_upcast_and_an_array_of_dyn_borrows() {
    check(&Row {
        name: "dyn_upcast_and_an_array_of_dyn_borrows",
        files: &[(
            "dyn_upcast_and_an_array_of_dyn_borrows.nr",
            r##"// &dyn Sub -> &dyn Super, array of borrows to [&dyn T; N]. oracle 89
trait Shape { func area(&self) -> i32 }
trait Solid: Shape { func vol(&self) -> i32 }
struct Cube { s: i32 }
impl Shape for Cube { func area(&self) -> i32 { 6 * self.s * self.s } }
impl Solid for Cube { func vol(&self) -> i32 { self.s * self.s * self.s } }
struct Sq { s: i32 }
impl Shape for Sq { func area(&self) -> i32 { self.s * self.s } }
func up(x: &dyn Solid) -> &dyn Shape { x }
func area_of(x: &dyn Shape) -> i32 { x.area() }
func main() -> i32 {
    val c = Cube { s: 2 }
    val q = Sq { s: 3 }
    val arr: [&dyn Shape; 2] = [&c, &q]
    mut t = 0
    for x in arr { t += x.area() }
    val s: &dyn Solid = &c
    t + area_of(s) + up(s).area() + s.vol()
}
"##,
        )],
        exit: 89,
        device: false,
    });
}

#[test]
fn named_arguments_per_receiver_in_source_order() {
    check(&Row {
        name: "named_arguments_per_receiver_in_source_order",
        files: &[(
            "named_arguments_per_receiver_in_source_order.nr",
            r##"// named args per receiver, source-order evaluation. oracle (132+14+65+2314)%256 = 221
struct Acc { k: i32 }
impl Acc { func f(&self, a: i32, b: i32) -> i32 { self.k * 100 + a * 10 + b } }
struct Other { u: i32 }
impl Other { func f(&self, b: i32, a: i32) -> i32 { a * 10 + b } }
func g(a: i32, b: i32) -> i32 { a * 10 + b }
func bump(c: &mut i32, v: i32) -> i32 {
    *c = *c * 10 + v
    v
}
func main() -> i32 {
    mut log = 0
    val x = Acc { k: 1 }.f(b: bump(&mut log, 2), a: bump(&mut log, 3))
    val y = Other { u: 0 }.f(a: bump(&mut log, 1), b: bump(&mut log, 4))
    val z = g(b: 5, a: 6)
    (x + y + z + log) % 256
}
"##,
        )],
        exit: 221,
        device: false,
    });
}

#[test]
fn rev_and_step_on_iterators_and_a_literal_hole() {
    check(&Row {
        name: "rev_and_step_on_iterators_and_a_literal_hole",
        files: &[(
            "rev_and_step_on_iterators_and_a_literal_hole.nr",
            r##"// .rev().step() on a container iterator and a range, literal in hole. oracle 18+18+4 = 40
func main() -> i32 {
    mut v: Vec<i32> = Vec::new()
    for i in 0..10 { v.push(i) }
    mut a = 0
    for x in v.iter().rev().step(3) { a += x }
    mut b = 0
    for x in (0..10).rev().step(3) { b += x }
    val s = "{"ab"}{v.len()}"
    println(s)
    a + b + s.len() as i32
}
"##,
        )],
        exit: 40,
        device: false,
    });
}

#[test]
fn field_reads_off_drop_temporaries() {
    check(&Row {
        name: "field_reads_off_drop_temporaries",
        files: &[(
            "field_reads_off_drop_temporaries.nr",
            r##"// field read off Drop temporaries in stmt, match scrutinee, closure, generic. oracle 17
// stdout: "drop 0" x4, "drop 1" x4, "drop 2" x4
struct H { v: Vec<i32>, tag: i32 }
impl Drop for H { func drop(&mut self) { println("drop {self.tag}") } }
func mk(t: i32) -> H {
    mut v: Vec<i32> = Vec::new()
    v.push(t)
    v.push(t)
    H { v: v, tag: t }
}
func id<T>(x: T) -> T { x }
func main() -> i32 {
    mut s = 0
    for i in 0..3 {
        s += mk(i).v.len() as i32
        s += match mk(i).tag { 0 => 1, _ => 2 }
        val f = |k: i32| mk(k).v[1]
        s += f(i)
        s += id(mk(i)).tag
    }
    s
}
"##,
        )],
        exit: 17,
        device: false,
    });
}

#[test]
fn checked_integer_tensor_body_in_a_generic_fn() {
    check(&Row {
        name: "checked_integer_tensor_body_in_a_generic_fn",
        files: &[(
            "checked_integer_tensor_body_in_a_generic_fn.nr",
            r##"// checked integer tensor body in a generic fn, i32 and i64. oracle 21 + 21 = 42
func f<T: Integer>(a: &Tensor<T, [4]>, b: &Tensor<T, [4]>) -> Tensor<T, [4]> { (a + b) * b - a / b }
func main() -> i32 {
    val a: Tensor<i32, [4]> = [1, 2, 3, 4]
    val b: Tensor<i32, [4]> = [1, 1, 2, 2]
    val c: Tensor<i64, [4]> = [1, 2, 3, 4]
    val d: Tensor<i64, [4]> = [1, 1, 2, 2]
    f(&a, &b).sum() + f(&c, &d).sum() as i32
}
"##,
        )],
        exit: 42,
        device: false,
    });
}

#[test]
fn kernel_device_functions_agree_with_the_host() {
    check(&Row {
        name: "kernel_device_functions_agree_with_the_host",
        files: &[(
            "kernel_device_functions_agree_with_the_host.nr",
            r##"// @kernel device fns: trait via bound, tuple match, early return, val-else; host equivalence. oracle 116
trait Score { func score(&self) -> i32 }
struct P { a: i32, b: i32 }
impl Score for P {
    func score(&self) -> i32 {
        match (self.a > 2, self.b % 2) {
            (true, 0) => self.a + self.b,
            (true, _) => self.a,
            (false, _) => self.b
        }
    }
}
func via<T: Score>(t: &T) -> i32 { t.score() }
func early(a: i32, b: i32) -> i32 {
    if a > 2 {
        if b % 2 == 0 { return a + b }
        return a
    }
    return b
}
func opt(a: i32) -> Option<i32> { if a > 4 { Some(a) } else { None } }
func bonus(a: i32) -> i32 {
    val Some(x) = opt(a) else { return 0 }
    x
}
func cell(a: i32) -> i32 {
    val p = P { a: a, b: a + 1 }
    via(&p) + early(a, a + 1) + bonus(a)
}
@kernel(threads: [8])
func k(out: KernelOut<Tensor<i32, [8]>>) {
    val i = thread_id.x
    if i < 8 {
        unsafe { out[i] = cell(i as i32) }
    }
}
func main() -> i32 {
    mut t: Tensor<i32, [8]> = Tensor::zeros()
    k(&mut t)
    mut h = 0
    for a in 0..8 { h += cell(a) }
    val ks = t.sum()
    if ks == h { ks } else { 1 }
}
"##,
        )],
        exit: 116,
        device: true,
    });
}

#[test]
fn device_traversal_forms_agree() {
    check(&Row {
        name: "device_traversal_forms_agree",
        files: &[(
            "device_traversal_forms_agree.nr",
            r##"// device traversal: named fn, fn through a local (host fallback), capturing closure, host map. oracle 120
func triple(x: f32) -> f32 { x * 3.0 }
func main() -> i32 {
    val t: Tensor<f32, [4]> = [1.0, 2.0, 3.0, 4.0]
    val g = t.clone().to(Device::GPU(0))
    val a = g.map(triple).to(Device::CPU).sum()
    val f = triple
    val b = g.map(f).to(Device::CPU).sum()
    val k = 3.0f32
    val c = g.map(|x: f32| x * k).to(Device::CPU).sum()
    val d = t.map(triple).sum()
    (a + b + c + d) as i32
}
"##,
        )],
        exit: 120,
        device: true,
    });
}

#[test]
fn instance_and_subset_impls_through_a_bound_and_dyn() {
    check(&Row {
        name: "instance_and_subset_impls_through_a_bound_and_dyn",
        files: &[(
            "instance_and_subset_impls_through_a_bound_and_dyn.nr",
            r##"// impls for one instance / subset, via bound and &dyn. oracle 23
struct W<T> { x: T }
trait Get { func get(&self) -> i32 }
impl Get for W<i32> { func get(&self) -> i32 { self.x } }
impl Get for W<string> { func get(&self) -> i32 { self.x.len() as i32 } }
impl<U> Get for W<Vec<U>> { func get(&self) -> i32 { self.x.len() as i32 } }
func via<T: Get>(t: &T) -> i32 { t.get() }
func as_dyn(w: &W<string>) -> &dyn Get { w }
func main() -> i32 {
    mut t = 0
    for r in 0..10 {
        val a = W { x: 5 }
        val b = W { x: "abc" + "" }
        mut v: Vec<string> = Vec::new()
        v.push("p" + "")
        v.push("q" + "")
        val c = W { x: v }
        t += a.get() + via(&a) + b.get() + via(&b) + as_dyn(&b).get() + c.get() + via(&c)
    }
    t / 10
}
"##,
        )],
        exit: 23,
        device: false,
    });
}

#[test]
fn named_arguments_through_a_trait_bound() {
    check(&Row {
        name: "named_arguments_through_a_trait_bound",
        files: &[(
            "named_arguments_through_a_trait_bound.nr",
            r##"// named args through a trait bound and a generic method, evaluated in source order
// oracle: each call is 2*10+1 = 21, four ways = 84; log 0 -> 1 -> 12 -> 121 -> 1212; (84+1212)%256 = 16
trait F { func f(&self, a: i32, b: i32) -> i32 }
struct S { k: i32 }
impl F for S { func f(&self, a: i32, b: i32) -> i32 { a * 10 + b + self.k } }
func via<T: F>(t: &T, log: &mut i32) -> i32 {
    t.f(b: bump(log, 1), a: bump(log, 2))
}
func bump(c: &mut i32, v: i32) -> i32 {
    *c = *c * 10 + v
    v
}
func main() -> i32 {
    mut log = 0
    val s = S { k: 0 }
    val x = s.f(b: bump(&mut log, 1), a: bump(&mut log, 2))
    val y = via(&s, &mut log)
    val z = s.f(2, 1)
    val w = s.f(a: 2, b: 1)
    (x + y + z + w + log) % 256
}
"##,
        )],
        exit: 16,
        device: false,
    });
}

#[test]
fn dyn_iterator_with_item_over_three_sources() {
    check(&Row {
        name: "dyn_iterator_with_item_over_three_sources",
        files: &[(
            "dyn_iterator_with_item_over_three_sources.nr",
            r##"// dyn Iterator<Item = u32> over impl Trait, range, map adapter. oracle 44
func drain(it: &mut dyn Iterator<Item = u32>) -> u32 {
    mut t: u32 = 0
    while val Some(x) = it.next() { t += x }
    t
}
func evens(n: u32) -> impl Iterator<Item = u32> { (0..n).filter(|x| x % 2 == 0) }
func main() -> i32 {
    mut a = evens(10)
    val x = drain(&mut a)
    mut r = 0u32..5u32
    val y = drain(&mut r)
    mut m = (0u32..4u32).map(|x| x * x)
    val z = drain(&mut m)
    (x + y + z) as i32
}
"##,
        )],
        exit: 44,
        device: false,
    });
}

#[test]
fn string_literal_holes_in_fn_closure_and_arm() {
    check(&Row {
        name: "string_literal_holes_in_fn_closure_and_arm",
        files: &[(
            "string_literal_holes_in_fn_closure_and_arm.nr",
            r##"// string literal in a hole: fn, closure, match arm. oracle 15, stdout 3-6 10-20 <3> <42>
func tag(k: i32) -> string { "{k}{"-"}{k * 2}" }
func main() -> i32 {
    val c = |k: i32| "{"<"}{k}{">"}"
    mut n = 0
    for k in [3, 10] {
        val s = match k { 3 => tag(k), _ => "{tag(k)}" }
        println(s)
        n += s.len() as i32
    }
    for k in [3, 42] {
        val s = c(k)
        println(s)
        n += s.len() as i32
    }
    n
}
"##,
        )],
        exit: 15,
        device: false,
    });
}

#[test]
fn rev_and_step_over_a_vec_of_strings() {
    check(&Row {
        name: "rev_and_step_over_a_vec_of_strings",
        files: &[(
            "rev_and_step_over_a_vec_of_strings.nr",
            r##"// .rev() / .step() on a Vec<string> iterator under ASan. oracle 20
func main() -> i32 {
    mut total = 0
    for r in 0..10 {
        mut v: Vec<string> = Vec::new()
        v.push("a" + "")
        v.push("bb" + "")
        v.push("ccc" + "")
        v.push("dddd" + "")
        mut s = "" + ""
        for x in v.iter().rev() { s = s + x }
        if r == 0 { println(s) }
        mut a = 0
        for x in v.iter().step(2) { a += x.len() as i32 }
        mut b = 0
        for x in v.iter().rev().step(2) { b += x.len() as i32 }
        total += s.len() as i32 + a + b
    }
    total / 10
}
"##,
        )],
        exit: 20,
        device: false,
    });
}

#[test]
fn enum_drop_displaced_by_slot_and_field_stores() {
    check(&Row {
        name: "enum_drop_displaced_by_slot_and_field_stores",
        files: &[(
            "enum_drop_displaced_by_slot_and_field_stores.nr",
            r##"// enum Drop displaced by stores: Vec slot at const and run-time index, struct field. oracle 3+2+9=14
// stdout per round: drop (v[1]) drop (v[i]) drop (h.e) then end: drop drop (v) drop (h) = 6 drops
enum E { X(i32), Y(Vec<i32>) }
impl Drop for E { func drop(&mut self) { println("drop") } }
struct H { e: E }
func payload(e: &E) -> i32 { match e { E::X(n) => n, E::Y(_) => 100 } }
func main() -> i32 {
    mut t = 0
    for r in 0..2 {
        mut v: Vec<E> = Vec::new()
        v.push(E::X(1))
        mut w: Vec<i32> = Vec::new()
        w.push(7)
        v.push(E::Y(w))
        v[1] = E::X(2)
        val i = r - r
        v[i] = E::X(3)
        mut h = H { e: E::X(8) }
        h.e = E::X(9)
        t = payload(&v[0]) + payload(&v[1]) + payload(&h.e)
    }
    t
}
"##,
        )],
        exit: 14,
        device: false,
    });
}

#[test]
fn fresh_owners_under_equality_and_projections() {
    check(&Row {
        name: "fresh_owners_under_equality_and_projections",
        files: &[(
            "fresh_owners_under_equality_and_projections.nr",
            r##"// fresh owners under ==, PartialEq<&M> beside PartialEq, format hole, .N, [i]. oracle 5 per round -> 5
struct M { v: Vec<i32> }
impl PartialEq for M { func eq(&self, r: &M) -> bool { self.v.len() == r.v.len() && self.v[0] == r.v[0] } }
impl PartialEq<i32> for M { func eq(&self, r: &i32) -> bool { self.v.len() as i32 == *r } }
func one(x: i32) -> M {
    mut v: Vec<i32> = Vec::new()
    v.push(x)
    M { v: v }
}
func pair(x: i32) -> (M, i32) { (one(x), x) }
func main() -> i32 {
    mut t = 0
    for r in 0..10 {
        val a = one(1)
        if one(1) == one(1) { t += 1 }
        if a == one(1) { t += 1 }
        if one(2) == 1 { t += 1 }
        t += pair(4).1 - 3
        t += [one(7), one(8)][1].v.len() as i32
        if r == 0 { println("{one(5).v.len()} {pair(6).1}") }
    }
    t / 10
}
"##,
        )],
        exit: 5,
        device: false,
    });
}

#[test]
fn drop_enum_through_option_default_and_move_closure() {
    check(&Row {
        name: "drop_enum_through_option_default_and_move_closure",
        files: &[(
            "drop_enum_through_option_default_and_move_closure.nr",
            r##"// Drop enum in Option, ??, closure capture, generic id. oracle: 1+2+3 = 6 ; three drops per round
enum E { X(i32) }
impl Drop for E { func drop(&mut self) { println("d") } }
func id<T>(x: T) -> T { x }
func get(o: Option<E>) -> i32 {
    val e = o ?? E::X(3)
    match &e { E::X(n) => n }
}
func main() -> i32 {
    mut t = 0
    for r in 0..2 {
        val a = get(Some(E::X(1)))
        val c = get(None)
        val e = id(E::X(2))
        val f = move || match &e { E::X(n) => n }
        t = a + f() + c
    }
    t
}
"##,
        )],
        exit: 6,
        device: false,
    });
}

#[test]
fn kernel_out_handed_to_a_callee_kernel() {
    check(&Row {
        name: "kernel_out_handed_to_a_callee_kernel",
        files: &[(
            "kernel_out_handed_to_a_callee_kernel.nr",
            r##"// kernel: generic fn, enum from fn, closure local, array loop, KernelOut handed to callee kernel
// oracle: w = 1+6 for i<4, 4+6 otherwise: 4*7 + 4*10 = 68, kernel equal to host
enum K { Lo(i32), Hi }
func kind<T: Integer>(x: T, lim: T) -> K { if x < lim { K::Lo(1) } else { K::Hi } }
func w(i: i32) -> i32 {
    val sq = |x: i32| x * x
    val parts = [1, 2, 3]
    mut s = 0
    for p in parts { s += p }
    match kind(i, 4) { K::Lo(n) => n + s, K::Hi => sq(2) + s }
}
@kernel(threads: [8])
func inner(out: KernelOut<Tensor<i32, [8]>>) {
    val i = thread_id.x
    if i < 8 { unsafe { out[i] = w(i as i32) } }
}
@kernel(threads: [8])
func outer(out: KernelOut<Tensor<i32, [8]>>) {
    inner(out)
}
func main() -> i32 {
    mut t: Tensor<i32, [8]> = Tensor::zeros()
    outer(&mut t)
    mut h = 0
    for i in 0..8 { h += w(i) }
    if t.sum() == h { h } else { 1 }
}
"##,
        )],
        exit: 68,
        device: true,
    });
}

#[test]
fn operator_bound_fold_over_an_owning_type() {
    check(&Row {
        name: "operator_bound_fold_over_an_owning_type",
        files: &[(
            "operator_bound_fold_over_an_owning_type.nr",
            r##"// operator bound on an owning type through a generic fold and a closure. oracle: [1..4] concatenated then len*10+sum = 4*10+10 = 50 per way, 2 ways -> 100/2 = 50
struct M { v: Vec<i32> }
impl Add for M {
    type Output = M
    func add(self, r: M) -> M {
        mut v = self.v
        for x in r.v { v.push(x) }
        M { v: v }
    }
}
func one(x: i32) -> M {
    mut v: Vec<i32> = Vec::new()
    v.push(x)
    M { v: v }
}
func fold<T: Add<Output = T>>(xs: Vec<T>, zero: T) -> T {
    mut acc = zero
    for x in xs { acc = acc + x }
    acc
}
func score(m: &M) -> i32 {
    mut s = 0
    for i in 0..m.v.len() { s += m.v[i] }
    m.v.len() as i32 * 10 + s
}
func main() -> i32 {
    mut t = 0
    for r in 0..10 {
        mut xs: Vec<M> = Vec::new()
        for i in 1..5 { xs.push(one(i)) }
        val a = fold(xs, M { v: Vec::new() })
        val add = |p: M, q: M| p + q
        val b = add(add(one(1), one(2)), add(one(3), one(4)))
        t += score(&a) + score(&b)
    }
    t / 20
}
"##,
        )],
        exit: 50,
        device: false,
    });
}
