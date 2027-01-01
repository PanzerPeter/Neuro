//! `@checkpoint`: a derivative runs the marked function's body again instead of keeping what
//! its reverse pass reads, each iteration of a loop at most once more, and gives the same
//! numbers to the bit.
use crate::compile_harness::{rejected, stdout_of};

/// `source` with each line `MARK` made `@checkpoint`, and with it left out.
fn marked_and_not(name: &str, source: &str) -> [String; 2] {
    ["@checkpoint", ""].map(|mark| stdout_of(name, &source.replace("MARK", mark)))
}

/// How often each word of `output` in front of a `|` is printed.
fn count(output: &str, word: &str) -> usize {
    let marks = output.lines().filter_map(|line| line.split_once('|'));
    marks
        .flat_map(|(marks, _)| marks.split_whitespace())
        .filter(|mark| *mark == word)
        .count()
}

/// What follows the `|` of each line.
fn results(output: &str) -> Vec<&str> {
    let lines = output.lines().filter_map(|line| line.split_once('|'));
    lines.map(|(_, result)| result).collect()
}

/// A `@no_grad` call prints once per run of the code it is in. The inner loop is short in the
/// first iterations of the outer one and long in the last, so it is recorded with its outer
/// segment and cut into segments of its own in one program.
#[test]
fn an_iteration_runs_at_most_once_more() {
    let source = r#"
@no_grad
func tick(tag: &string) -> f32 {
    print("{tag} ")
    1.0
}

MARK
func grown(x: f32, w: f32, n: i32) -> f32 {
    mut s = x * tick("body")
    for i in 0..n {
        s = s * w * tick("outer")
        for j in 0..(i * i) {
            s = s * 0.99 * tick("inner") + 0.01 * w
        }
        if s > 1.0 { s = s * 0.5 * tick("branch") }
    }
    mut left = 64.0f32
    while left > 1.0 {
        left = left * 0.5 * tick("while")
        s = s * w
    }
    s
}

@grad
func loss(p: &Tensor<f32, [2]>, n: i32) -> Tensor<f32, []> {
    Tensor::scalar(grown(p[0], p[1], n))
}

func main() -> i32 {
    for n in 0..10 {
        mut p: Tensor<f32, [2]> = [1.5, 1.1]
        val (l, g) = grad(loss(&p, n))
        println("| {l.sum()} {g[0]} {g[1]}")
    }
    0
}
"#;
    let [again, once] = marked_and_not("runs_again.nr", source);
    assert_eq!(results(&again), results(&once));
    for word in ["body", "outer", "inner", "branch", "while"] {
        let runs = count(&once, word);
        assert!(runs > 0, "'{word}' never ran");
        assert_eq!(count(&again, word), 2 * runs, "runs of '{word}'");
    }
}

/// `h = h * w` four times, from `h = 1`: the loss is `a^4 + b^4`, so at `[2, 3]` it is 97 with
/// gradient `4 w^3`. Every way of writing or reaching the loop agrees, and nothing leaks.
#[test]
fn equivalent_forms_agree() {
    let bodies = [
        ("by_for", "for i in 0..n { h = &h * w }\n    h"),
        (
            "by_while",
            "mut i = 0
    while i < n {
        val next = &h * w
        h = next
        i = i + 1
    }
    h",
        ),
        (
            "by_return",
            "mut i = 0
    loop {
        if i == n { return h }
        i = i + 1
        h = &h * w
    }",
        ),
        (
            "by_nesting",
            "for i in 0..2 { for j in 0..(n / 2) { h = &h * w } }\n    h",
        ),
        (
            "by_branch",
            "for i in 0..n {
        h = if i % 2 == 0 { &h * w } else {
            val held = h.clone()
            &held * w
        }
    }
    h",
        ),
        ("by_callee", "for i in 0..n { h = times(&h, w) }\n    h"),
        (
            "by_recursion",
            "if n == 0 { return h }\n    by_recursion(w, n - 1) * w",
        ),
    ];
    let mut functions = String::new();
    let mut calls = String::new();
    let mut expected = String::new();
    for (name, body) in bodies {
        functions.push_str(&format!(
            "@checkpoint
func {name}<S>(w: &Tensor<f32, [..S]>, n: i32) -> Tensor<f32, [..S]> {{
    mut h = w * 0.0 + 1.0
    {body}
}}

@grad
func {name}Loss(w: &Tensor<f32, [2]>, n: i32) -> Tensor<f32, []> {{
    Tensor::scalar({name}(w, n).sum())
}}
"
        ));
        calls.push_str(&format!(
            "    for round in 0..3 {{
        mut w: Tensor<f32, [2]> = [2.0, 3.0]
        val (l, g) = grad({name}Loss(&w, 4))
        if round == 2 {{ println(\"{name} {{l.sum()}} {{g[0]}} {{g[1]}}\") }}
    }}
"
        ));
        expected.push_str(&format!("{name} 97.0 32.0 108.0\n"));
    }
    let source = format!(
        "@checkpoint
func times<S>(h: &Tensor<f32, [..S]>, w: &Tensor<f32, [..S]>) -> Tensor<f32, [..S]> {{ h * w }}
{functions}
func main() -> i32 {{
{calls}    0
}}
"
    );
    assert_eq!(stdout_of("checkpoint_forms.nr", &source), expected);
}

/// A marked function is copied into its caller where a pair cannot stand for the call: a
/// receiver holding a `wrt:` field, a struct the body built, a struct returned. Marked methods
/// of a trait and with type parameters, a marked function in a traversal, taking a function,
/// returning a tuple, and the `@grad` function itself, marked too, change no result.
#[test]
fn every_way_a_function_is_reached_gives_the_same_numbers() {
    let source = r#"
struct Layer { export w: Tensor<f32, [2, 2]>, gain: f32 }
struct State { level: f32, held: Tensor<f32, [2, 2]> }
enum Mode { Plain, Scaled(f32) }
trait Forward { func forward(&self, x: &Tensor<f32, [2, 2]>, n: i32) -> Tensor<f32, [2, 2]> }

impl Layer {
    MARK
    func run(&self, x: &Tensor<f32, [2, 2]>, n: i32) -> Tensor<f32, [2, 2]> {
        mut h = x * self.gain
        for i in 0..n {
            h = (&h @ &self.w) * 0.6 + 0.05
            if i % 5 == 4 { continue }
            h = &h * 0.9
        }
        h
    }
    MARK
    func scaled<const K: i32>(&self, x: f32) -> f32 {
        mut s = x
        for i in 0..K { s = s * 0.9 + self.gain * s * 0.01 }
        s
    }
}

impl Forward for Layer {
    MARK
    func forward(&self, x: &Tensor<f32, [2, 2]>, n: i32) -> Tensor<f32, [2, 2]> {
        val h = self.run(x, n)
        self.run(&h, 2) * h
    }
}

MARK
func settle(s: State, n: i32) -> State {
    mut level = s.level
    mut held = s.held.clone()
    mut mode = Mode::Plain
    mut text = "ab"
    for i in 0..n {
        level = match mode { Mode::Plain => level * 0.9, Mode::Scaled(k) => level * k }
        level = level + held[0, 0] * (text.len() as f32) * 0.01
        held = &held * level
        mode = if i % 2 == 0 { Mode::Scaled(1.1) } else { Mode::Plain }
        text = if i % 3 == 0 { "abc" } else { "a" }
    }
    State { level: level, held: held }
}

MARK
func until(x: f32, f: (f32) -> f32) -> (f32, f32) {
    mut s = x
    loop {
        s = f(s)
        if s > 5.0 { break }
    }
    (s, x * s)
}

MARK
func cell(x: f32, w: f32) -> f32 {
    mut s = x
    for i in 0..11 { s = s * w + 0.01 }
    s
}

struct Net { export one: Layer, two: Layer }

impl Net {
    MARK
    @grad(wrt: [self.one.w, x])
    func loss(&self, x: &Tensor<f32, [2, 2]>, n: i32) -> Tensor<f32, []> {
        mut h = self.one.run(x, n)
        for i in 0..3 {
            h = (self.one.run(&h, n) + self.two.forward(&h, n)) * 0.5
        }
        val s = settle(State { level: x[0, 1], held: h.clone() }, n)
        val k = x[0, 0]
        val (u, v) = until(s.level + 1.0, |v: f32| -> f32 { v * 1.3 * k })
        val m = x.map(|v| cell(v, k))
        val t = self.two.scaled::<9>(u) + v + m.sum()
        Tensor::scalar(h.sum() + s.held.sum() + t)
    }
}

func main() -> i32 {
    for n in 0..20 {
        mut net = Net {
            one: Layer { w: [[0.7, 0.9], [0.8, 0.6]], gain: 1.1f32 },
            two: Layer { w: [[0.5, 0.4], [0.3, 0.6]], gain: 0.9f32 },
        }
        mut x: Tensor<f32, [2, 2]> = [[1.0, 0.5], [0.25, 2.0]]
        val (l, gx) = grad(net.loss(&x, n))
        val g = &gx.w
        println("|{l.sum()} {gx.x[0, 0]} {gx.x[0, 1]} {gx.x[1, 1]} {g[0, 0]} {g[1, 0]}")
    }
    0
}
"#;
    let [again, once] = marked_and_not("checkpoint_reached.nr", source);
    assert_eq!(results(&again).len(), 20);
    assert_eq!(again, once);
}

/// Under `order: 2` the attribute is accepted and changes no result. With `f = x^3 y`, at
/// `[2, 3]`: value 24, gradient `(3 x^2 y, x^3)`, Hessian `6 x y` and `3 x^2`.
#[test]
fn a_second_derivative_is_unchanged() {
    let source = r#"
@checkpoint
func cubed(x: f32) -> f32 {
    mut s = 1.0f32
    for i in 0..3 { s = s * x }
    s
}

@checkpoint
@grad(order: 2)
func loss(p: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    Tensor::scalar(cubed(p[0]) * p[1])
}

func main() -> i32 {
    mut p: Tensor<f32, [2]> = [2.0, 3.0]
    val (l, g, h) = grad(loss(&p))
    println("{l.sum()} {g[0]} {g[1]} {h[0, 0]} {h[0, 1]} {h[1, 1]}")
    0
}
"#;
    assert_eq!(
        stdout_of("checkpoint_twice.nr", source),
        "24.0 36.0 8.0 36.0 12.0 0.0\n"
    );
}

/// The peak resident memory, in megabytes, of a program that prints its `/proc/self/status`.
#[cfg(target_os = "linux")]
fn megabytes(output: &str) -> u64 {
    let peak = output.lines().find_map(|line| line.strip_prefix("VmHWM:"));
    let kilobytes = peak.and_then(|peak| peak.split_whitespace().next());
    let kilobytes = kilobytes.and_then(|kb| kb.parse::<u64>().ok());
    kilobytes.expect("a peak in kB") / 1024
}

/// The peak resident memory of a program differentiating a loop of 400,000 iterations over a
/// 64-element state, in megabytes. Its records take over 100 MB, its states and one segment's
/// records under one.
#[cfg(target_os = "linux")]
#[test]
fn a_long_loop_holds_a_root_of_its_iterations() {
    let source = r#"
MARK
func walk(w: &Tensor<f32, [64]>, n: i32, m: i32) -> f32 {
    mut h = w * 1.0
    for i in 0..n {
        for j in 0..m { h = (&h * w) * 0.5 + 0.25 }
    }
    h.sum()
}

@grad(wrt: [w])
func loss(w: &Tensor<f32, [64]>, n: i32, m: i32) -> Tensor<f32, []> {
    Tensor::scalar(walk(w, n, m))
}

func main() -> i32 {
    for (n, m) in [(400000, 1), (2, 200000), (632, 632)] {
        mut w = Tensor::<f32, [64]>::ones() * 0.9
        val (_, g) = grad(loss(&w, n, m))
        if g[3] < 0.1 { return 1 }
    }
    match std::fs::read_to_string("/proc/self/status") {
        Ok(status) => println("{status}"),
        Err(e) => println("unreadable"),
    }
    0
}
"#;
    let [again, once] = marked_and_not("checkpoint_memory.nr", source);
    let (again, once) = (megabytes(&again), megabytes(&once));
    assert!(once > 100, "the unmarked run peaks at {once} MB");
    assert!(again < 40, "the marked run peaks at {again} MB");
}

/// The same under `order: 2`, whose second pass keeps the tangents of those states too.
#[cfg(target_os = "linux")]
#[test]
fn a_second_derivative_holds_a_root_of_its_iterations() {
    let source = r#"
MARK
func walk(x: &Tensor<f64, [64]>, n: i32) -> Tensor<f64, [64]> {
    mut h = x * 1.0
    for i in 0..n { h = (&h * x) * 0.5 + 0.25 }
    h
}

@grad(wrt: [a], order: 2)
func loss(a: f64, n: i32) -> f64 { walk(&(Tensor::<f64, [64]>::ones() * a), n).sum() }

func main() -> i32 {
    val (l, g, h) = grad(loss(0.9, 200000))
    if h < 0.1 { return 1 }
    match std::fs::read_to_string("/proc/self/status") {
        Ok(status) => println("{status}"),
        Err(e) => println("unreadable"),
    }
    0
}
"#;
    let [again, once] = marked_and_not("checkpoint_twice_memory.nr", source);
    let (again, once) = (megabytes(&again), megabytes(&once));
    assert!(once > 100, "the unmarked run peaks at {once} MB");
    assert!(again < 40, "the marked run peaks at {again} MB");
}

#[test]
fn the_attribute_is_bare_and_on_a_function_with_a_derivative() {
    for (source, problem) in [
        (
            "@checkpoint(every: 4)\nfunc f(x: f32) -> f32 { x }\nfunc main() -> i32 { 0 }\n",
            "`@checkpoint` takes no arguments",
        ),
        (
            "@checkpoint\n@no_grad\nfunc f(x: f32) -> f32 { x }\nfunc main() -> i32 { 0 }\n",
            "`@checkpoint` cannot share a function with `@no_grad`",
        ),
        (
            "@checkpoint\nstruct S { x: f32 }\nfunc main() -> i32 { 0 }\n",
            "`@checkpoint` marks a function, not a struct",
        ),
    ] {
        let error = rejected("checkpoint_form.nr", source);
        assert!(error.contains(problem), "{error}");
    }
}
