//! Control flow in a `@grad` body end to end: exits from loops and functions, `match`,
//! `val ... else`, `for` over collections and iterators, and aggregates that change in a
//! branch or a loop.
//!
//! Each program differentiates one function written several ways and prints every gradient,
//! so a form that loses a contribution differs from its neighbours. The expected numbers are
//! worked out by hand; `grad_differential` checks a sample against finite differences.
use crate::compile_harness::{CompileTest, stdout_of, stdout_text};
use std::process::Command;

fn refused(name: &str, source: &str) -> String {
    let test = CompileTest::new();
    let path = test.write_source(name, source);
    test.compile(&path)
        .expect_err("the program compiled, but it must be refused")
}

/// A `main` that prints each named loss at `w = [1, 2, 3]` with its gradient.
fn report(losses: &[&str]) -> String {
    let mut main = String::from("func main() -> i32 {\n");
    for (at, loss) in losses.iter().enumerate() {
        main.push_str(&format!(
            "    mut w{at}: Tensor<f32, [3]> = [1.0, 2.0, 3.0]
    val l{at} = {loss}(&mut w{at})
    l{at}.backward()
    val g{at} = w{at}.grad()
    println(\"{{l{at}.item()}}: {{g{at}[0]}} {{g{at}[1]}} {{g{at}[2]}}\")\n"
        ));
    }
    main.push_str("    return 0\n}\n");
    main
}

/// Every loss prints the same line.
fn agree(name: &str, functions: &str, losses: &[&str], line: &str) {
    let source = format!("{functions}\n{}", report(losses));
    let expected = format!("{line}\n").repeat(losses.len());
    assert_eq!(stdout_of(name, &source), expected);
}

/// Two bindings that hold one value before a loop part inside it. The loop once kept one
/// slot for both and gave the wrong loss as well as the wrong gradient.
#[test]
fn two_names_for_one_value_part_inside_a_loop() {
    agree(
        "parting.nr",
        r#"
@grad
func chained(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    val s = w.sum()
    mut x = s
    mut y = s
    for i in 0..3 {
        x = y
        y = y * 2.0
    }
    Tensor::scalar(x)
}

@grad
func direct(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    Tensor::scalar(w.sum() * 4.0)
}
"#,
        &["chained", "direct"],
        "24.0: 4.0 4.0 4.0",
    );
}

/// `t = w0 * w1 * w1 * w2` = 12, four ways out of a loop: the third factor is skipped.
#[test]
fn every_exit_from_a_loop_gives_one_gradient() {
    agree(
        "exits.nr",
        r#"
@grad
func by_break(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    mut t = w[0]
    mut i = 0
    while true {
        i += 1
        if i == 3 { continue }
        if i > 4 { break }
        t = t * (if i == 4 { w[2] } else { w[1] })
    }
    Tensor::scalar(t)
}

@grad
func by_loop_value(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    mut t = w[0]
    mut i = 0
    val product = loop {
        if i == 2 { break t * w[2] }
        t = t * w[1]
        i += 1
    }
    Tensor::scalar(product)
}

@grad
func by_return(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    mut t = w[0]
    for i in 0..100 {
        if i == 2 { return Tensor::scalar(t * w[2]) }
        t = t * w[1]
    }
    Tensor::scalar(t)
}

@grad
func by_label(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    mut t = w[0]
    'rows: for i in 0..3 {
        for j in 0..3 {
            if i == 2 { t = t * w[2] }
            if i == 2 { break 'rows }
            if j == 1 { continue 'rows }
            t = t * w[1]
        }
    }
    Tensor::scalar(t)
}

func walk(w: &Tensor<f32, [3]>, i: i32) -> Option<f32> {
    match i {
        0 | 1 => Option::Some(w[1]),
        2 => Option::Some(w[2]),
        _ => Option::None
    }
}

@grad
func by_val_else(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    mut t = w[0]
    mut i = 0
    loop {
        val Option::Some(factor) = walk(w, i) else { break }
        t = t * factor
        i += 1
    }
    Tensor::scalar(t)
}

func product(w: &Tensor<f32, [3]>) -> f32 {
    mut t = w[0]
    for i in 0..9 {
        val factor = match i {
            0 => w[1],
            1 => { continue },
            2 => w[1],
            3 => w[2],
            _ => { return t }
        }
        t = t * factor
    }
    panic("the loop returns")
}

@grad
func through_a_call(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    Tensor::scalar(product(w))
}
"#,
        &[
            "by_break",
            "by_loop_value",
            "by_return",
            "by_label",
            "by_val_else",
            "through_a_call",
        ],
        "12.0: 12.0 12.0 4.0",
    );
}

/// `2 w0 + 3 w1 + 4 w2` = 20 over every kind of sequence. The skipped element would add 100.
#[test]
fn every_sequence_gives_one_gradient() {
    agree(
        "sequences.nr",
        r#"
@no_grad
func ks() -> Vec<f32> {
    mut v: Vec<f32> = Vec::new()
    v.push(2.0)
    v.push(3.0)
    v.push(4.0)
    v
}

@no_grad
func table() -> HashMap<i32, f32> {
    mut m: HashMap<i32, f32> = HashMap::new()
    m.insert(0, 2.0)
    m.insert(1, 3.0)
    m.insert(2, 4.0)
    m
}

func weighted(xs: &[f32], w: &Tensor<f32, [3]>) -> f32 {
    mut t = 0.0f32
    for (i, x) in xs.enumerate() { t += w[i] * *x }
    t
}

@grad
func array(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    mut t = 0.0f32
    for (i, k) in [2.0f32, 3.0, 4.0].enumerate() { t += w[i] * k }
    Tensor::scalar(t)
}

@grad
func built(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    mut t = 0.0f32
    for x in [w[0] * 2.0, w[1] * 3.0, w[2] * 4.0] { t += x }
    Tensor::scalar(t)
}

@grad
func vector(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    val v = ks()
    mut t = 0.0f32
    for (i, k) in v.enumerate() { t += w[i] * k }
    Tensor::scalar(t)
}

@grad
func slice(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    Tensor::scalar(weighted(&[2.0f32, 3.0, 4.0], w))
}

@grad
func map(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    val m = table()
    mut t = 0.0f32
    for (i, k) in &m { t += w[*i] * *k }
    Tensor::scalar(t)
}

@grad
func tensor(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    mut t = 0.0f32
    mut k = 1.0f32
    for x in w {
        k += 1.0
        t += x * k
    }
    Tensor::scalar(t)
}

@grad
func iterator(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    val xs = [2.0f32, 100.0, 3.0, 4.0]
    mut t = 0.0f32
    mut i = 0
    for k in xs.iter().rev().rev().filter(|x: &f32| -> bool { *x < 50.0 }) {
        t += w[i] * *k
        i += 1
    }
    Tensor::scalar(t)
}

@grad
func range_value(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    val positions = 0..3
    mut t = 0.0f32
    for i in positions { t += w[i] * (i as f32 + 2.0) }
    Tensor::scalar(t)
}

@grad
func pulled(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    val m = table()
    mut keys = m.keys()
    mut t = 0.0f32
    while val Option::Some(i) = keys.next() { t += w[*i] * (*i as f32 + 2.0) }
    Tensor::scalar(t)
}
"#,
        &[
            "array",
            "built",
            "vector",
            "slice",
            "map",
            "tensor",
            "iterator",
            "range_value",
            "pulled",
        ],
        "20.0: 2.0 3.0 4.0",
    );
}

/// `sum((2 x + 1)^2)` at `x = w` = 9 + 25 + 49: 8 w + 4, the activation picked by a `match`.
#[test]
fn a_match_picks_the_layer_it_differentiates() {
    agree(
        "layers.nr",
        r#"
enum Layer { Scale(f32), Affine { k: f32, b: f32 }, Square, Skip }

impl Layer {
    func run(&self, x: &Tensor<f32, [3]>) -> Tensor<f32, [3]> {
        match self {
            Layer::Scale(k) => x * k,
            Layer::Affine { k, b } => x * k + b,
            Layer::Square => x * x,
            Layer::Skip => x * 1.0
        }
    }
}

@grad
func methods(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    mut x = w * 1.0
    for layer in [Layer::Skip, Layer::Affine { k: 2.0, b: 1.0 }, Layer::Square] {
        x = layer.run(&x)
    }
    Tensor::scalar(x.sum())
}

@grad
func inline(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    val layers = (Layer::Scale(2.0), Layer::Square)
    val scaled = match layers.0 {
        Layer::Scale(k) if k > 1.0 => w * k + 1.0,
        Layer::Affine { k, .. } => w * k,
        _ => panic("not a scale")
    }
    val y = match layers.1 { Layer::Square => &scaled * &scaled, _ => w * 0.0 }
    Tensor::scalar(y.sum())
}

struct State { x: Tensor<f32, [3]>, step: i32, name: string }

@grad
func carried(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    mut state = State { x: w * 2.0, step: 0, name: "start" }
    while state.step < 2 {
        if state.name == "start" {
            state = State { x: &state.x + 1.0, name: "shifted", ..state }
        } else {
            state.x = &state.x * &state.x
        }
        state.step += 1
    }
    Tensor::scalar(state.x.sum())
}
"#,
        &["methods", "inline", "carried"],
        "83.0: 12.0 20.0 28.0",
    );
}

/// A gradient that travels in an enum payload, a tuple and an array element that the loop
/// swaps: `w0 w1 w2` = 6 each time.
#[test]
fn a_gradient_travels_through_built_aggregates() {
    agree(
        "aggregates.nr",
        r#"
enum Held { Left(f32), Right { v: f32 } }

@grad
func payload(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    mut held = Held::Left(w[0])
    for i in 1..3 {
        held = match held {
            Held::Left(v) => Held::Right { v: v * w[i] },
            Held::Right { v } => Held::Left(v * w[i])
        }
    }
    Tensor::scalar(match held { Held::Left(v) => v, Held::Right { v } => v * 0.0 })
}

@grad
func tuple(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    mut pair = (w[0], 1.0f32)
    for i in 1..3 { pair = (pair.1, pair.0 * w[i]) }
    Tensor::scalar(pair.0 * pair.1)
}

@grad
func element(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    val xs = [w[0], w[1], w[2]]
    mut t = 1.0f32
    for i in 0..3 { t = t * xs[2 - i] }
    Tensor::scalar(t)
}

func step(t: f32, k: f32) -> Result<f32, string> {
    if k < 0.0 { return Result::Err("negative") }
    Result::Ok(t * k)
}

func chain(w: &Tensor<f32, [3]>) -> Result<f32, string> {
    val first = step(w[0], w[1])?
    Result::Ok(step(first, w[2])?)
}

@grad
func fallible(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    Tensor::scalar(chain(w) ?? 0.0)
}
"#,
        &["payload", "tuple", "element", "fallible"],
        "6.0: 6.0 3.0 2.0",
    );
}

/// Borrowed numbers and strings that a branch or a loop picks between. A slot owns what the
/// borrow names; keeping the borrow itself once read freed memory in the reverse pass.
#[test]
fn a_borrow_picked_at_run_time_is_copied_into_its_slot() {
    agree(
        "borrows.nr",
        r#"
func power(a: &f32, b: &f32, turn: i32) -> f32 {
    mut current = a
    mut t = 1.0f32
    for i in 0..3 {
        if i == turn { current = b }
        t = t * *current
    }
    t
}

@grad
func numbers(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    Tensor::scalar(power(&w[0], &w[1], 1) + 0.0 * w[2])
}

func longest(text: &string) -> u64 {
    mut best: &string = ""
    for part in text.split(",") {
        if part.len() > best.len() { best = part }
    }
    best.len()
}

@grad
func strings(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    mut t = w[0]
    mut i = 0u64
    while i < longest("a,bcd,ef") - 1 {
        t = t * w[1]
        i += 1
    }
    Tensor::scalar(t)
}
"#,
        &["numbers", "strings"],
        "4.0: 4.0 4.0 0.0",
    );
}

/// `f = w0 w1^2 w2` again, under `order: 2`, in the body and through a chained call whose
/// generated bindings the second pass reads back.
#[test]
fn the_second_derivative_reads_the_exits_back() {
    let source = r#"
enum Turn { By(i32), Never }

func product(a: f32, b: f32, c: f32, stop: i32) -> f32 {
    mut t = a
    for i in 0..9 {
        if i == 1 { continue }
        if i == stop { return t * c }
        t = t * b
    }
    t
}

@grad(order: 2)
func called(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    Tensor::scalar(product(w[0], w[1], w[2], 3))
}

@grad(order: 2)
func inline(w: &mut Tensor<f32, [3]>) -> Tensor<f32, []> {
    mut t = w[0]
    mut turn = Turn::By(2)
    loop {
        t = match turn {
            Turn::By(n) if n > 0 => { turn = Turn::By(n - 1)
                t * w[1] },
            Turn::By(_) => { turn = Turn::Never
                t * w[2] },
            Turn::Never => { break }
        }
    }
    Tensor::scalar(t)
}

func show(w: &Tensor<f32, [3]>) {
    val g = w.grad()
    val h = w.hessian()
    println("{g[0]} {g[1]} {g[2]}: {h[0, 0]} {h[0, 1]} {h[0, 2]} {h[1, 1]} {h[1, 2]} {h[2, 2]}")
}

func main() -> i32 {
    mut a: Tensor<f32, [3]> = [1.0, 2.0, 3.0]
    val l = called(&mut a)
    l.backward()
    show(&a)
    mut b: Tensor<f32, [3]> = [1.0, 2.0, 3.0]
    val m = inline(&mut b)
    m.backward()
    show(&b)
    return 0
}
"#;
    let line = "12.0 12.0 4.0: 0.0 12.0 4.0 6.0 4.0 0.0\n";
    assert_eq!(stdout_of("second.nr", source), line.repeat(2));
}

/// The `wrt:` fields are read through a borrow of the element, a run-time index and an
/// iterator, and each gradient lands in the layer it belongs to.
#[test]
fn listed_layers_in_an_array_get_their_own_gradients() {
    let method = |name: &str, head: &str| {
        format!(
            "    @grad(wrt: [self.layers[0].w, self.layers[2].w])
    func {name}(&mut self) -> Tensor<f32, []> {{
        mut t = 1.0f32
        {head}
        Tensor::scalar(t)
    }}\n"
        )
    };
    let source = format!(
        r#"
export struct Layer {{ export w: Tensor<f32, [1]> }}
export struct Net {{ export layers: [Layer; 3] }}

impl Net {{
{}{}{}}}

func net() -> Net {{
    Net {{ layers: [Layer {{ w: [2.0] }}, Layer {{ w: [3.0] }}, Layer {{ w: [5.0] }}] }}
}}

func show(net: &Net) {{
    println("{{net.layers[0].w.grad()[0]}} {{net.layers[2].w.grad()[0]}}")
}}

func main() -> i32 {{
    mut a = net()
    val l = a.borrowed()
    l.backward()
    show(&a)
    mut b = net()
    val m = b.indexed()
    m.backward()
    show(&b)
    mut c = net()
    val n = c.iterated()
    n.backward()
    show(&c)
    return 0
}}
"#,
        method(
            "borrowed",
            "for layer in &self.layers { t = t * layer.w[0] }"
        ),
        method("indexed", "for i in 0..3 { t = t * self.layers[i].w[0] }"),
        method(
            "iterated",
            "for layer in self.layers.iter() { t = t * layer.w[0] }"
        ),
    );
    assert_eq!(stdout_of("layers.nr", &source), "15.0 6.0\n".repeat(3));
}

/// A panic is still the primal's: an index past the array, and an arm that panics.
#[test]
fn a_panic_in_the_body_stops_the_program() {
    let program = |body: &str| {
        format!(
            r#"
@grad
func loss(w: &mut Tensor<f32, [2]>, n: i32) -> Tensor<f32, []> {{
    val xs = [w[0], w[1]]
    mut t = 0.0f32
    {body}
    Tensor::scalar(t)
}}

func main() -> i32 {{
    mut w: Tensor<f32, [2]> = [1.0, 2.0]
    val l = loss(&mut w, 2)
    println("{{l.item()}}")
    val m = loss(&mut w, 3)
    println("reached {{m.item()}}")
    return 0
}}
"#
        )
    };
    for (name, body, message) in [
        (
            "past_the_end.nr",
            "for i in 0..n { t += xs[i] }",
            "array index out of bounds",
        ),
        (
            "panic_arm.nr",
            r#"t = match n { 2 => xs[0] + xs[1], _ => panic("no arm for this") }"#,
            "no arm for this",
        ),
        (
            "assertion.nr",
            "assert(n < 3)
    t = xs[0] + xs[1]",
            "assert",
        ),
    ] {
        let test = CompileTest::new();
        let path = test.write_source(name, &program(body));
        let exe = test.compile(&path).expect("compile failed");
        let output = Command::new(exe).output().expect("run executable");
        assert_eq!(stdout_text(&output), "3.0\n", "{name}");
        assert!(!output.status.success(), "{name}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(message), "{name}: {stderr}");
    }
}

#[test]
fn what_a_body_cannot_do_yet_is_refused_by_name() {
    let program = |body: &str| {
        format!(
            r#"
@grad
func loss(w: &mut Tensor<f32, [2]>, stride: i32) -> Tensor<f32, []> {{
    mut xs = [w[0], w[1]]
    mut t = w[0]
    {body}
    Tensor::scalar(t)
}}

func main() -> i32 {{
    mut w: Tensor<f32, [2]> = [1.0, 2.0]
    val l = loss(&mut w, 2)
    return 0
}}
"#
        )
    };
    for (name, body, construct) in [
        (
            "borrowed_loop.nr",
            "for x in &mut xs { t += *x }",
            "a borrow of anything but a binding",
        ),
        (
            "element_write.nr",
            "xs[stride] = t",
            "an assignment to an array element at a computed position",
        ),
        (
            "stride.nr",
            "for i in (0..9).step(stride) { t = t * w[1] }",
            "a `.step(n)` whose stride is not an integer literal",
        ),
    ] {
        let error = refused(name, &program(body));
        assert!(error.contains(construct), "{name}: {error}");
    }
}
