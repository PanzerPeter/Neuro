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
