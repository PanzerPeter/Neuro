//! `&mut` borrows a path chose, a function returned or a value holds, in a `@grad` body.
//!
//! Every program differentiates `w0 w1 w2` = 30, written so that one factor arrives through the
//! borrow: a write that reaches the wrong place changes the value, and one the reverse pass
//! misses changes the gradient.
use crate::compile_harness::stdout_of;
use crate::gradient_writes::agree;

const LINE: &str = "30.0: 15.0 10.0 6.0, 0.0";

const SHARED: &str = r#"
struct Cell { held: f64, other: f64 }

struct Cursor { at: &mut f64, seen: i32 }

struct Writer { to: &mut Tensor<f64, [3]>, next: i32 }

enum Side { Left, Right }

@no_grad
func ones() -> Vec<f64> {
    mut v: Vec<f64> = Vec::new()
    for i in 0..3 { v.push(1.0) }
    v
}

func pick(a: &mut f64, b: &mut f64, first: bool) -> &mut f64 {
    if first { a } else { b }
}

func early(a: &mut f64, b: &mut f64, first: bool) -> &mut f64 {
    if first { return a }
    b
}

func times(t: &mut f64, k: f64) { *t = *t * k }

func bump(c: &mut Cursor, k: f64) {
    *c.at = *c.at * k
    c.seen += 1
}

func put(to: &mut Writer, v: f64) {
    to.to[to.next] = v
    to.next += 1
}

impl Cell {
    func slot(&mut self, first: bool) -> &mut f64 {
        if first { &mut self.held } else { &mut self.other }
    }

    func grow(&mut self, k: f64) { self.held = self.held * k }
}

impl Cursor {
    func mul(&mut self, k: f64) { *self.at *= k }
}
"#;

/// Each `(name, body)` as a loss, differentiated twice where it is written and once more
/// through a `@checkpoint` function.
fn forms(name: &str, bodies: &[(&str, &str)]) {
    forms_over(SHARED, name, bodies);
}

/// [`forms`] with the program's own declarations.
pub(crate) fn forms_over(shared: &str, name: &str, bodies: &[(&str, &str)]) {
    let mut functions = shared.to_string();
    let mut losses = Vec::new();
    for (form, body) in bodies {
        functions.push_str(&format!(
            r#"
@grad(order: 2, wrt: [w])
func {form}(w: &Tensor<f64, [3]>, n: i32) -> f64 {{
{body}
}}

@checkpoint
func {form}_body(w: &Tensor<f64, [3]>, n: i32) -> f64 {{
{body}
}}

@grad(order: 2, wrt: [w])
func {form}_again(w: &Tensor<f64, [3]>, n: i32) -> f64 {{ {form}_body(w, n) }}
"#
        ));
        losses.extend([form.to_string(), format!("{form}_again")]);
    }
    let losses: Vec<&str> = losses.iter().map(String::as_str).collect();
    agree(name, &functions, &losses, LINE);
}

/// Chosen by an `if`, an `if` of three places, a `match`, a `break` value and a loop.
#[test]
fn a_borrow_a_path_chose_is_written_where_it_points() {
    forms(
        "chosen_choices.nr",
        &[
            (
                "branch",
                r#"    mut a = w[0]
    mut b = w[0]
    if true {
    val r = if n > 0 { &mut a } else { &mut b }
    *r = *r * w[1]
    *r *= w[2]
    }
    a + b - w[0]"#,
            ),
            (
                "three",
                r#"    mut a = w[0]
    mut b = w[1]
    mut c = 1.0
    if true {
    val r = if n > 5 { &mut a } else if n > 3 { &mut b } else { &mut c }
    *r = *r * w[2]
    }
    a * b * c"#,
            ),
            (
                "matched",
                r#"    mut a = w[0]
    mut b = w[1]
    val side = if n > 0 { Side::Right } else { Side::Left }
    if true {
    val r = match side { Side::Left => &mut a, Side::Right => &mut b }
    *r = *r * w[2]
    }
    a * b"#,
            ),
            (
                "breaks",
                r#"    mut a = w[0]
    mut b = w[1]
    mut i = 0
    if true {
    val r = loop { if i == n { break &mut b }
        i += 1
        if i > 3 { break &mut a } }
    *r = *r * w[2]
    }
    a * b"#,
            ),
            (
                "looped",
                r#"    mut a = 1.0
    mut b = 1.0
    for i in 0..3 {
    if true {
        val r = if i % 2 == 0 { &mut a } else { &mut b }
        *r = *r * w[i]
    }
    }
    a * b"#,
            ),
            (
                "elements",
                r#"    mut xs = [w[0], w[1]]
    mut ys = [1.0, 1.0]
    if true {
    val r = if n > 1 { &mut xs[n] } else { &mut ys[n] }
    *r = *r * w[2]
    }
    xs[0] * xs[1] * ys[1]"#,
            ),
        ],
    );
}

/// `r = &mut b`, on one path, in a loop, and swapped with another borrow.
#[test]
fn a_borrow_pointed_elsewhere_writes_the_new_place() {
    forms(
        "chosen_pointed.nr",
        &[
            (
                "repoint",
                r#"    mut a = w[0]
    mut b = w[1]
    if true {
    mut r = &mut a
    *r *= 1.0
    r = &mut b
    *r = *r * w[2]
    }
    a * b"#,
            ),
            (
                "repoint_if",
                r#"    mut a = w[0]
    mut b = w[1]
    if true {
    mut r = &mut a
    if n > 0 { r = &mut b }
    *r = *r * w[2]
    }
    a * b"#,
            ),
            (
                "loop_carried",
                r#"    mut a = 1.0
    mut b = 1.0
    if true {
    mut r = &mut a
    for i in 0..3 {
        *r = *r * w[i]
        if i == 0 { r = &mut b }
    }
    }
    a * b"#,
            ),
            (
                "loop_slots",
                r#"    mut xs = [1.0, 1.0, 1.0]
    if true {
    mut r = &mut xs[0]
    for i in 0..3 {
        r = &mut xs[i]
        *r = *r * w[i]
    }
    *r = *r * 1.0
    }
    xs[0] * xs[1] * xs[2]"#,
            ),
            (
                "swapped",
                r#"    mut a = w[0]
    mut b = w[1]
    if true {
    mut r = &mut a
    mut s = &mut b
    for i in 0..n { val t = r
        r = s
        s = t }
    *r = *r * w[2]
    *s = *s * 1.0
    }
    a * b"#,
            ),
            (
                "leaving",
                r#"    mut a = w[0]
    mut b = w[1]
    if true {
    mut r = &mut a
    for i in 0..5 {
        if i == 2 { break }
        if i < n { continue }
        r = &mut b
        *r = *r * w[2]
    }
    }
    a * b"#,
            ),
        ],
    );
}

/// Returned by a function, early or at its end, and by a method.
#[test]
fn a_borrow_a_function_returns_is_written() {
    forms(
        "chosen_returned.nr",
        &[
            (
                "returned",
                r#"    mut a = w[0]
    mut b = w[1]
    if true {
    val r = pick(&mut a, &mut b, n > 1)
    *r = *r * w[2]
    }
    a * b"#,
            ),
            (
                "returned_arg",
                r#"    mut a = w[0]
    mut b = w[1]
    if true {
    times(early(&mut a, &mut b, n > 0), w[2])
    }
    a * b"#,
            ),
            (
                "returned_store",
                r#"    mut a = w[0]
    mut b = w[1]
    if true {
    val r = pick(&mut a, &mut b, n > 0)
    *r *= w[2]
    }
    a * b"#,
            ),
            (
                "method",
                r#"    mut c = Cell { held: w[0], other: w[1] }
    if true {
    val r = c.slot(n > 1)
    *r = *r * w[2]
    }
    c.held * c.other"#,
            ),
            (
                "closure",
                r#"    mut a = w[0]
    mut b = w[1]
    if true {
    val scale = |r: &mut f64, k: f64| { *r = *r * k }
    scale(if n > 0 { &mut a } else { &mut b }, w[2])
    }
    a * b"#,
            ),
        ],
    );
}

/// Held in a struct, a tuple, an array and an `Option`.
#[test]
fn a_borrow_held_in_a_value_is_written() {
    forms(
        "chosen_held.nr",
        &[
            (
                "struct_held",
                r#"    mut a = w[0]
    { mut c = Cursor { at: &mut a, seen: 0 }
      *c.at = *c.at * w[1]
      bump(&mut c, w[2]) }
    a"#,
            ),
            (
                "struct_method",
                r#"    mut a = w[0]
    { mut c = Cursor { at: &mut a, seen: 0 }
      c.mul(w[1])
      c.mul(w[2]) }
    a"#,
            ),
            (
                "struct_chosen",
                r#"    mut a = w[0]
    mut b = w[1]
    { mut c = Cursor { at: if n > 0 { &mut a } else { &mut b }, seen: 0 }
      c.mul(w[2]) }
    a * b"#,
            ),
            (
                "struct_field",
                r#"    mut a = w[0]
    mut b = w[1]
    { mut c = Cursor { at: &mut a, seen: 0 }
      if n > 0 { c.at = &mut b }
      c.mul(w[2]) }
    a * b"#,
            ),
            (
                "writer",
                r#"    mut t: Tensor<f64, [3]> = Tensor::zeros()
    { mut to = Writer { to: &mut t, next: 0 }
      for i in 0..3 { put(&mut to, w[i]) } }
    t[0] * t[1] * t[2]"#,
            ),
            (
                "tuple",
                r#"    mut a = w[0]
    mut b = w[1]
    { val p = (&mut a, &mut b)
      *p.1 = *p.1 * w[2] }
    a * b"#,
            ),
            (
                "option",
                r#"    mut a = w[0]
    { val o: Option<&mut f64> = if n > 0 { Option::Some(&mut a) } else { Option::None }
      match o { Option::Some(x) => { *x = *x * w[1] * w[2] }, Option::None => {} } }
    a"#,
            ),
            (
                "array",
                r#"    mut a = w[0]
    mut b = w[1]
    { val rs = [&mut a, &mut b]
      *rs[n] = *rs[n] * w[2] }
    a * b"#,
            ),
        ],
    );
}

/// A later binding takes the name of the borrowed one.
#[test]
fn a_borrow_outlives_the_name_of_what_it_borrows() {
    forms(
        "chosen_hidden.nr",
        &[
            (
                "shadowed",
                r#"    mut a = w[0]
    { val r = &mut a
      val a = w[1]
      *r = *r * a * w[2] }
    a"#,
            ),
            (
                "shadowed_walk",
                r#"    mut xs = [w[0], w[1], w[2]]
    if true {
    for x in &mut xs { val xs = 1.0
        *x = *x * xs }
    }
    xs[0] * xs[1] * xs[2]"#,
            ),
            (
                "shadowed_same",
                r#"    mut a = w[0]
    { val r = &mut a
    val a = 2.0
    *r = *r * w[1] * w[2] * a * 0.5 }
    a"#,
            ),
        ],
    );
}

/// A struct, a tensor, an array and a `Vec` a path chose, written by field, element and walk.
#[test]
fn a_chosen_borrow_reaches_fields_and_elements() {
    forms(
        "chosen_parts.nr",
        &[
            (
                "part_of",
                r#"    mut a = Cell { held: w[0], other: 1.0 }
    mut b = Cell { held: w[1], other: 1.0 }
    if true {
    val c = if n > 0 { &mut a } else { &mut b }
    c.held = c.held * w[2]
    c.grow(1.0)
    times(&mut c.other, 1.0)
    }
    a.held * b.held * a.other"#,
            ),
            (
                "reborrow",
                r#"    mut a = w[0]
    mut b = w[1]
    if true {
    val r = if n > 0 { &mut a } else { &mut b }
    times(r, w[2])
    times(r, 1.0)
    }
    a * b"#,
            ),
            (
                "tensors",
                r#"    mut a = w * 1.0
    mut b = w * 1.0
    if true {
    val t = if n > 0 { &mut a } else { &mut b }
    t[0] = t[1] * t[0]
    t[n] = t[0] * t[2]
    }
    a[1] + b[1] - w[1]"#,
            ),
            (
                "tensor_whole",
                r#"    mut a = w * 1.0
    mut b = w * 1.0
    if true {
    val t = if n > 0 { &mut a } else { &mut b }
    *t *= w
    }
    a[0] * a[1] * a[2] * b[0] * 0.0 + b[0] * b[1] * b[2]"#,
            ),
            (
                "walk",
                r#"    mut a = [w[0], 1.0]
    mut b = [w[1], w[2]]
    if true {
    val r = if n > 0 { &mut a } else { &mut b }
    for (i, x) in r.enumerate() { *x = *x * 1.0 }
    }
    a[0] * a[1] * b[0] * b[1]"#,
            ),
            (
                "walk_tensors",
                r#"    mut a = w * 1.0
    mut b = w * 1.0
    if true {
    val r = if n > 0 { &mut a } else { &mut b }
    for x in r { *x *= *x }
    }
    a[0] * a[1] * a[2] * b[0] * 0.0 + b[0] * b[1] * b[2]"#,
            ),
            (
                "vectors",
                r#"    mut a = ones()
    mut b = ones()
    if true {
    val r = if n > 0 { &mut a } else { &mut b }
    for i in 0..r.len() as i32 { r[i] = r[i] * w[i] }
    }
    a[0] * a[1] * a[2] * b[0]"#,
            ),
        ],
    );
}

/// A store on a path costs one element, through a borrow or not: the branch hands the tensors
/// on instead of copying them. Copying per iteration, this would touch 160 GB.
#[test]
fn a_store_on_a_path_writes_in_place() {
    let source = r#"
func pick(
    a: &mut Tensor<f32, [100000]>, b: &mut Tensor<f32, [100000]>, first: bool,
) -> &mut Tensor<f32, [100000]> {
    if first { a } else { b }
}

@grad
func chosen(w: &Tensor<f32, [100000]>) -> f32 {
    mut m: Tensor<f32, [100000]> = Tensor::zeros()
    mut k: Tensor<f32, [100000]> = Tensor::zeros()
    for i in 0..100000 {
        val r = pick(&mut m, &mut k, i % 2 == 0)
        r[i] = w[i] * 2.0
    }
    m.sum() + k.sum() * 3.0
}

@grad
func branched(w: &Tensor<f32, [100000]>) -> f32 {
    mut m: Tensor<f32, [100000]> = Tensor::zeros()
    mut k: Tensor<f32, [100000]> = Tensor::zeros()
    for i in 0..100000 {
        if i % 2 == 0 { m[i] = w[i] * 2.0 } else if i % 2 == 1 { k[i] = w[i] * 2.0 }
    }
    m.sum() + k.sum() * 3.0
}

func main() -> i32 {
    val w = Tensor::<f32, [100000]>::ones()
    val (l, g) = grad(chosen(&w))
    val (m, h) = grad(branched(&w))
    println("{l} {g[0]} {g[1]}")
    println("{m} {h[0]} {h[1]}")
    return 0
}
"#;
    assert_eq!(
        stdout_of("chosen_in_place.nr", source),
        "400000.0 2.0 6.0\n".repeat(2)
    );
}
