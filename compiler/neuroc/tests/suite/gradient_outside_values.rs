//! Values from outside a `@grad` body that its control flow chooses between: enums with a
//! payload, borrows of collections and structs, and parts of a slice. Also parts of an array
//! the body built, whose elements the derivative reaches.
//!
//! Each loss is written several ways, and every way has to print one line worked out by hand.
use crate::compile_harness::{CompileTest, stdout_of};

/// The values from outside, and a `main` that prints each loss and its gradient at
/// `w = [1, 2, 3]`.
fn program(functions: &str, losses: &[&str]) -> String {
    let mut source = format!(
        r#"
enum Layer {{ Dense(Tensor<f32, [3]>), Names(Vec<f32>), Pair(f32, f32), Word(string), Nil }}
struct Row {{ k: f32, items: Vec<f32> }}
struct Data {{ a: Vec<f32>, b: Vec<f32>, rows: Vec<Row>, layers: Vec<Layer> }}

func list(first: f32, count: i32) -> Vec<f32> {{
    mut items: Vec<f32> = Vec::new()
    for i in 0..count {{ items.push(first + i as f32) }}
    items
}}

func data() -> Data {{
    mut rows: Vec<Row> = Vec::new()
    rows.push(Row {{ k: 2.0, items: list(5.0, 1) }})
    rows.push(Row {{ k: 3.0, items: list(1.0, 2) }})
    mut layers: Vec<Layer> = Vec::new()
    layers.push(Layer::Pair(2.0, 1.0))
    layers.push(Layer::Dense([1.0, 2.0, 3.0]))
    Data {{ a: list(1.0, 3), b: list(4.0, 2), rows: rows, layers: layers }}
}}
{functions}
func main() -> i32 {{
    val d = data()
    val w: Tensor<f32, [3]> = [1.0, 2.0, 3.0]
"#
    );
    for (at, loss) in losses.iter().enumerate() {
        source.push_str(&format!(
            "    val (l{at}, g{at}) = grad({loss})
    println(\"{{l{at}}}: {{g{at}[0]}} {{g{at}[1]}} {{g{at}[2]}}\")\n"
        ));
    }
    source.push_str("    return 0\n}\n");
    source
}

fn agree(name: &str, functions: &str, losses: &[&str], line: &str) {
    let source = program(functions, losses);
    let expected = format!("{line}\n").repeat(losses.len());
    assert_eq!(stdout_of(name, &source), expected);
    leak_checked(name, &source);
}

/// No buffer of `source` is lost or freed twice.
fn leak_checked(name: &str, source: &str) {
    if cfg!(target_os = "linux") {
        CompileTest::new().run_leak_checked(&format!("asan_{name}"), source);
    }
}

/// `((w0 w1 + 4) w1 + 5) w1` with the numbers of `b`: `w0 w1^3 + 4 w1^2 + 5 w1` is 34.
#[test]
fn a_collection_a_path_chose_is_read_where_it_lives() {
    agree(
        "chosen.nr",
        r#"
@grad(wrt: [w])
func by_if(w: &Tensor<f32, [3]>, d: &Data, n: i32) -> f32 {
    val xs = if n > 1 { &d.b } else { &d.a }
    mut t = w[0]
    for x in xs { t = t * w[1] + *x }
    t * w[1]
}

@grad(wrt: [w])
func by_loop(w: &Tensor<f32, [3]>, d: &Data, n: i32) -> f32 {
    mut xs = &d.a
    for i in 0..n { if i == 1 { xs = &d.b } }
    mut t = w[0]
    for i in 0..xs.len() { t = t * w[1] + xs[i] }
    t * w[1]
}

func folded(xs: &[f32], t: f32, k: f32) -> f32 {
    mut t = t
    for x in xs { t = t * k + *x }
    t
}

func picked(w: &Tensor<f32, [3]>, d: &Data, n: i32) -> f32 {
    mut held = (&d.a, w[0])
    match n { 2 => { held.0 = &d.b }, _ => { held.1 = 0.0 } }
    folded(held.0, held.1, w[1]) * w[1]
}

@grad(wrt: [w])
func by_call(w: &Tensor<f32, [3]>, d: &Data, n: i32) -> f32 { picked(w, d, n) }

@grad(wrt: [w])
@checkpoint
func by_slice(w: &Tensor<f32, [3]>, d: &Data, n: i32) -> f32 {
    val xs = if n > 1 { d.b.slice(0..2) } else { d.a.slice(1..3) }
    folded(xs, w[0], w[1]) * w[1]
}
"#,
        &[
            "by_if(&w, &d, 2)",
            "by_loop(&w, &d, 2)",
            "by_call(&w, &d, 2)",
            "by_slice(&w, &d, 2)",
        ],
        "34.0: 8.0 33.0 0.0",
    );
}

/// The row with the largest `k` holds 1 and 2: `w0 * 3 * (1 + 2 w2)` is 21.
#[test]
fn a_struct_a_path_chose_lends_its_collection() {
    agree(
        "rows.nr",
        r#"
@grad(wrt: [w])
func by_walk(w: &Tensor<f32, [3]>, d: &Data) -> f32 {
    mut best = &d.rows[0]
    for row in &d.rows { if row.k > best.k { best = row } }
    w[0] * best.k * (best.items[0] + best.items[1] * w[2])
}

@grad(wrt: [w])
func by_position(w: &Tensor<f32, [3]>, d: &Data) -> f32 {
    mut at = 0
    for i in 0..2 { if d.rows[i].k > d.rows[at].k { at = i } }
    val best = if at > 5 { &d.rows[0] } else { &d.rows[at] }
    w[0] * best.k * (best.items[0] + best.items[1] * w[2])
}

func scaled(w: &Tensor<f32, [3]>, row: &Row) -> f32 {
    if row.items.len() < 2 { return w[1] }
    w[0] * row.k * (row.items[0] + row.items[1] * w[2])
}

@grad(wrt: [w])
func by_call(w: &Tensor<f32, [3]>, d: &Data) -> f32 {
    scaled(w, if d.rows[0].k > d.rows[1].k { &d.rows[0] } else { &d.rows[1] })
}
"#,
        &["by_walk(&w, &d)", "by_position(&w, &d)", "by_call(&w, &d)"],
        "21.0: 21.0 0.0 6.0",
    );
}

/// The numbers 1, 2 and 3, one dropped per step: `w0 + 2 w1 + 3 w1` is 11.
#[test]
fn a_loop_may_drop_elements_of_a_slice() {
    agree(
        "rest.nr",
        r#"
@grad(wrt: [w])
func by_rest(w: &Tensor<f32, [3]>, d: &Data) -> f32 {
    mut left: &[f32] = &d.a
    mut t = 0.0f32
    loop {
        match left {
            [] => { break },
            [first, ..rest] => {
                t += first * (if rest.len() == 2 { w[0] } else { w[1] })
                left = rest
            }
        }
    }
    t
}

@grad(wrt: [w])
func by_slice(w: &Tensor<f32, [3]>, d: &Data) -> f32 {
    mut left = d.a.slice(0..3)
    mut t = 0.0f32
    while left.len() > 1 {
        t += left[left.len() - 1] * w[1]
        left = left.slice(0..left.len() - 1)
    }
    t + left[0] * w[0]
}

@grad(wrt: [w])
func by_pattern(w: &Tensor<f32, [3]>, xs: &[f32]) -> f32 {
    match xs { [first, ..rest] => w[0] * first + w[1] * rest[0] + w[1] * rest[1], _ => w[2] }
}
"#,
        &[
            "by_rest(&w, &d)",
            "by_slice(&w, &d)",
            "by_pattern(&w, &d.a)",
        ],
        "11.0: 1.0 5.0 0.0",
    );
}

/// The outside `Pair(2, 1)` in the first step, one the body builds in the second, none after:
/// `t = w0 * 2 * w1 + 1`, then `t * w1 + w2` is 13.
#[test]
fn an_outside_enum_is_carried_beside_one_the_body_builds() {
    agree(
        "carried.nr",
        r#"
@grad(wrt: [w])
func by_value(w: &Tensor<f32, [3]>, first: Layer) -> f32 {
    mut layer = first
    mut t = w[0]
    for i in 0..4 {
        t = match layer { Layer::Pair(a, b) => t * a * w[1] + b, Layer::Nil => t, _ => 0.0 }
        layer = if i == 0 { Layer::Pair(1.0, w[2]) } else { Layer::Nil }
    }
    t
}

@grad(wrt: [w])
func by_borrow(w: &Tensor<f32, [3]>, d: &Data) -> f32 {
    val next = Layer::Pair(1.0, w[2])
    mut layer = &d.layers[0]
    mut t = w[0]
    for i in 0..2 {
        match layer { Layer::Pair(a, b) => { t = t * a * w[1] + b }, _ => {} }
        layer = &next
    }
    t
}
"#,
        &["by_value(&w, Layer::Pair(2.0, 1.0))", "by_borrow(&w, &d)"],
        "13.0: 8.0 9.0 1.0",
    );
}

/// A payload that owns a tensor, a `Vec` or a string is read in place, and dropped once.
#[test]
fn a_payload_that_owns_its_value_is_matched_out() {
    let functions = r#"
@grad(wrt: [w])
func loss(w: &Tensor<f32, [3]>, layer: Layer) -> f32 {
    match layer {
        Layer::Dense(k) => (w * k).sum() * w[0],
        Layer::Names(v) => v[0] * w[1] + v.len() as f32,
        Layer::Word(s) => s.len() as f32 * w[2],
        _ => 0.0
    }
}

@grad(wrt: [w])
func replaced(w: &Tensor<f32, [3]>, layer: Layer, keep: bool) -> f32 {
    val held = if keep { layer } else { Layer::Word("four") }
    match held {
        Layer::Dense(k) => (w * k).sum() * w[0],
        Layer::Names(v) => v[0] * w[1] + v.len() as f32,
        Layer::Word(s) => s.len() as f32 * w[2],
        _ => 0.0
    }
}
"#;
    let losses = [
        "loss(&w, Layer::Dense([1.0, 2.0, 3.0]))",
        "replaced(&w, Layer::Dense([1.0, 2.0, 3.0]), true)",
        "loss(&w, Layer::Names(list(4.0, 2)))",
        "replaced(&w, Layer::Names(list(4.0, 2)), true)",
        "loss(&w, Layer::Word(\"four\"))",
        "replaced(&w, Layer::Names(list(4.0, 2)), false)",
    ];
    let expected = [
        "14.0: 15.0 2.0 3.0",
        "10.0: 0.0 4.0 0.0",
        "12.0: 0.0 0.0 4.0",
    ]
    .map(|line| format!("{line}\n{line}\n"))
    .concat();
    let source = program(functions, &losses);
    assert_eq!(stdout_of("payloads.nr", &source), expected);
    leak_checked("payloads.nr", &source);
}

/// Elements 1 and 2 of `[w0, w1^2, w2]`, the last one doubled twice: `4 * 3 + 2 * 4` is 20.
#[test]
fn a_part_of_an_active_array_keeps_its_gradient() {
    agree(
        "parts.nr",
        r#"
@grad(wrt: [w])
func by_slice(w: &Tensor<f32, [3]>, from: u64) -> f32 {
    val xs = [w[0], w[1] * w[1], w[2]]
    mut t = 0.0f32
    for x in xs.slice(from..3) { t = t + *x * 2.0 }
    t + xs.slice(from..3)[1] * 2.0
}

@grad(wrt: [w])
func by_iterator(w: &Tensor<f32, [3]>, from: u64) -> f32 {
    val xs = [w[0], w[1] * w[1], w[2]]
    mut t = 0.0f32
    for (i, x) in xs.iter().rev().enumerate() {
        if i as u64 == 3 - from { break }
        t += *x * (if i == 0 { 4.0 } else { 2.0 })
    }
    t
}

@grad(wrt: [w])
func by_rest(w: &Tensor<f32, [3]>, from: u64) -> f32 {
    val xs = [w[0], w[1] * w[1], w[2]]
    mut left = xs.slice(0..3)
    for i in 0..from { left = left.slice(1..left.len()) }
    match left { [a, ..rest] => a * 2.0 + rest[0] * 4.0, _ => 0.0 }
}

@grad(wrt: [w])
func by_choice(w: &Tensor<f32, [3]>, from: u64) -> f32 {
    val xs = [w[0], w[1] * w[1], w[2]]
    val short = [w[0], w[0]]
    val part = if from == 1 { xs.slice(1..3) } else { short.slice(0..2) }
    part[0] * 2.0 + part[part.len() - 1] * 4.0
}
"#,
        &[
            "by_slice(&w, 1)",
            "by_iterator(&w, 1)",
            "by_rest(&w, 1)",
            "by_choice(&w, 1)",
        ],
        "20.0: 0.0 8.0 4.0",
    );
}

/// A `wrt:` path into an array keeps its gradient through a slice and a choice of it.
#[test]
fn a_slice_over_listed_tensors_reaches_each_of_them() {
    let source = r#"
struct Net { export heads: [Tensor<f32, [2]>; 3] }

impl Net {
    @grad(wrt: [self.heads[0], self.heads[2]])
    func walked(&self, from: u64) -> f32 {
        mut t = 0.0f32
        for head in self.heads.slice(from..3) { t = t * 2.0 + (head * head).sum() }
        t
    }

    @grad(wrt: [self.heads[0], self.heads[2]])
    func chosen(&self, from: u64) -> f32 {
        mut heads = self.heads.slice(0..2)
        if from > 0 { heads = self.heads.slice(from..3) }
        (&heads[0] * &heads[0]).sum() * 2.0 + (&heads[1] * &heads[1]).sum()
    }
}

func main() -> i32 {
    val net = Net { heads: [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]] }
    for from in 0..2u64 {
        val (a, ga) = grad(net.walked(from))
        val (b, gb) = grad(net.chosen(from))
        println("{a} {ga.heads_0[0]} {ga.heads_2[0]}, {b} {gb.heads_0[0]} {gb.heads_2[0]}")
    }
    return 0
}
"#;
    assert_eq!(
        stdout_of("listed.nr", source),
        "131.0 8.0 10.0, 35.0 4.0 0.0\n111.0 0.0 10.0, 111.0 0.0 10.0\n"
    );
}

/// A slice and an element past the end stop the program with the words they have elsewhere.
#[test]
fn a_part_past_the_end_stops_the_program() {
    for (name, read, message) in [
        ("range.nr", "xs.slice(n..3)[0]", "slice range out of bounds"),
        ("back.nr", "xs.slice(n..2)[0]", "slice range out of bounds"),
        ("index.nr", "xs.slice(1..3)[n]", "slice index out of bounds"),
    ] {
        let functions = format!(
            "
@grad(wrt: [w])
func loss(w: &Tensor<f32, [3]>, n: u64) -> f32 {{
    val xs = [w[0], w[1], w[2]]
    {read}
}}
"
        );
        let test = CompileTest::new();
        let path = test.write_source(name, &program(&functions, &["loss(&w, 4)"]));
        let binary = test.compile(&path).expect("it must compile");
        let output = std::process::Command::new(&binary)
            .output()
            .expect("it must run");
        let text = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{name} must stop");
        assert!(text.contains(message), "{name}: {text}");
    }
}

/// The tensor chosen is `b = [3, 1, 2]`, and `w0 (w . b)` at `[1, 2, 3]` is 11, with the gradient
/// `[11 + 3, 1, 2]`. The last three forms have to give up the borrow: a later iteration, one arm or a
/// store puts a tensor there that the derivative reaches.
#[test]
fn a_tensor_a_path_chose_is_read_where_it_lives() {
    agree(
        "chosen_tensor.nr",
        r#"
struct Pick { t: Tensor<f32, [3]>, name: string }

func pick(a: f32, b: f32, c: f32, name: string) -> Pick { Pick { t: [a, b, c], name: name } }

@grad(wrt: [w])
func by_if(w: &Tensor<f32, [3]>, a: &Pick, b: &Pick, n: i32) -> f32 {
    val t = if n > 1 { &b.t } else { &a.t }
    (w * t).sum() * w[0]
}

func scored(w: &Tensor<f32, [3]>, t: &Tensor<f32, [3]>) -> f32 { (w * t).sum() }

@grad(wrt: [w])
func by_argument(w: &Tensor<f32, [3]>, a: &Pick, b: &Pick, n: i32) -> f32 {
    scored(w, match n { 2 => &b.t, _ => &a.t }) * w[0]
}

@grad(wrt: [w])
@checkpoint
func by_loop(w: &Tensor<f32, [3]>, a: &Pick, b: &Pick, n: i32) -> f32 {
    mut best = a
    mut t = &b.t
    for i in 0..n {
        if b.t[0] > best.t[0] { best = b }
        t = if i == 1 { &best.t } else { &a.t }
    }
    scored(w, t) * w[0] * best.name.len() as f32
}

func chosen(a: &Pick, b: &Pick, n: i32) -> Tensor<f32, [3]> {
    if n > 1 { b.t.clone() } else { a.t.clone() }
}

@grad(wrt: [w])
func by_result(w: &Tensor<f32, [3]>, a: &Pick, b: &Pick, n: i32) -> f32 {
    scored(w, &chosen(a, b, n)) * w[0]
}

@grad(wrt: [w])
func by_late_slot(w: &Tensor<f32, [3]>, a: &Pick, b: &Pick, n: i32) -> f32 {
    mut first = a.t.clone()
    mut second = a.t.clone()
    for i in 0..3 {
        second = first.clone()
        if i == 0 { first = b.t.clone() }
        if i == 1 { first = &first * w[0] }
    }
    second.sum() * 0.0 + scored(w, &first)
}

@grad(wrt: [w])
func by_one_arm(w: &Tensor<f32, [3]>, a: &Pick, b: &Pick, n: i32) -> f32 {
    val t = if n > 1 { &b.t * w[0] } else { a.t.clone() }
    scored(w, &t)
}

@grad(wrt: [w])
func by_store(w: &Tensor<f32, [3]>, a: &Pick, b: &Pick, n: i32) -> f32 {
    mut t = if n > 1 { b.t.clone() } else { a.t.clone() }
    for i in 0..3 { t[i] = t[i] * w[0] }
    scored(w, &t) * b.t[1]
}
"#,
        &[
            "by_if(&w, &pick(1.0, 1.0, 1.0, \"\"), &pick(3.0, 1.0, 2.0, \"b\"), 2)",
            "by_argument(&w, &pick(1.0, 1.0, 1.0, \"\"), &pick(3.0, 1.0, 2.0, \"b\"), 2)",
            "by_loop(&w, &pick(1.0, 1.0, 1.0, \"\"), &pick(3.0, 1.0, 2.0, \"b\"), 2)",
            "by_result(&w, &pick(1.0, 1.0, 1.0, \"\"), &pick(3.0, 1.0, 2.0, \"b\"), 2)",
            "by_late_slot(&w, &pick(1.0, 1.0, 1.0, \"\"), &pick(3.0, 1.0, 2.0, \"b\"), 2)",
            "by_one_arm(&w, &pick(1.0, 1.0, 1.0, \"\"), &pick(3.0, 1.0, 2.0, \"b\"), 2)",
            "by_store(&w, &pick(1.0, 1.0, 1.0, \"\"), &pick(3.0, 1.0, 2.0, \"b\"), 2)",
        ],
        "11.0: 14.0 1.0 2.0",
    );
}

/// In `scored`, run forward only, the tape cannot tell that one of the two tensors moves once
/// the derivative is differentiated again. `t = w` there, so the loss is `w . w`.
#[test]
fn a_chosen_tensor_may_move_under_a_second_derivative() {
    let source = r#"
func scored(w: &Tensor<f64, [2]>, a: &Tensor<f64, [2]>, t: &Tensor<f64, [2]>, n: i32) -> f64 {
    val chosen = if n == 0 { a } else { t }
    (w * chosen).sum()
}

@checkpoint
func both(w: &Tensor<f64, [2]>, a: &Tensor<f64, [2]>, n: i32) -> f64 {
    val t = w * 1.0
    mut total = 0.0
    if n < 2 { total = scored(w, a, &t, n) }
    total
}

@grad(wrt: [w], order: 2)
func loss(w: &Tensor<f64, [2]>, a: &Tensor<f64, [2]>, n: i32) -> f64 { both(w, a, n) }

func main() -> i32 {
    val w: Tensor<f64, [2]> = [1.0, 2.0]
    val a: Tensor<f64, [2]> = [3.0, 4.0]
    for n in 0..2 {
        val (l, g, h) = grad(loss(&w, &a, n))
        println("{l} {g[0]} {g[1]} {h[0, 0]} {h[0, 1]} {h[1, 1]}")
    }
    0
}
"#;
    assert_eq!(
        stdout_of("moving.nr", source),
        "11.0 3.0 4.0 0.0 0.0 0.0\n5.0 2.0 4.0 2.0 0.0 2.0\n"
    );
    leak_checked("moving.nr", source);
}

/// A tensor chosen by borrow is not copied: nothing in the derivative is as large as it.
#[test]
fn a_chosen_tensor_is_not_copied() {
    let test = CompileTest::new();
    let source = r#"
@grad(wrt: [w])
export func loss(w: &Tensor<f32, [4]>, a: &Tensor<f32, [1000, 4]>, b: &Tensor<f32, [1000, 4]>, n: i32) -> f32 {
    val t = if n % 2 == 0 { a } else { b }
    (w * t[n, ..]).sum()
}
"#;
    let path = test.write_source("uncopied.nr", source);
    let ir_path = path.with_extension("ll");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_neuroc"))
        .args(["compile", "--emit", "llvm-ir", "-o"])
        .arg(&ir_path)
        .arg(&path)
        .output()
        .expect("neuroc should start");
    assert!(output.status.success(), "{output:?}");
    let ir = std::fs::read_to_string(&ir_path).expect("the IR is written");
    assert!(ir.contains("__loss__rev"), "the derivative is emitted");
    assert!(!ir.contains("i64 16000"), "a chosen tensor was copied");
}

#[test]
fn a_borrow_no_path_can_take_again_is_refused() {
    for (name, body, construct) in [
        (
            "made.nr",
            "val xs = if n > 0 { made(1.0) } else { made(2.0) }\n    xs[0] * w[0]",
            "a collection made inside a branch or a loop",
        ),
        (
            "mixed.nr",
            "val own = [w[0], w[1]]
    val xs = if n > 0 { d.a.slice(0..2) } else { own.slice(0..2) }
    xs[0] * w[0]",
            "part of an array the body built on one path",
        ),
        (
            "deeper.nr",
            "mut at = &root.children
    while at.len() > 0 { at = &at[0].children }
    at.len() as f32 * w[0]",
            "moves deeper into what it borrowed",
        ),
    ] {
        let functions = format!(
            "
struct Node {{ children: Vec<Node> }}

@no_grad
func made(first: f32) -> Vec<f32> {{ list(first, 2) }}

@grad(wrt: [w])
func loss(w: &Tensor<f32, [3]>, d: &Data, root: &Node, n: i32) -> f32 {{
    {body}
}}
"
        );
        let call = "loss(&w, &d, &Node { children: Vec::new() }, 1)";
        let test = CompileTest::new();
        let path = test.write_source(name, &program(&functions, &[call]));
        let error = test.compile(&path).expect_err("it must be refused");
        assert!(error.contains(construct), "{name}: {error}");
    }
}
