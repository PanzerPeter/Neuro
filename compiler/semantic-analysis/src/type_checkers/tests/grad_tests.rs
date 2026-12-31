// `@grad` signature rules.

use super::semantic_errors;
use crate::errors::TypeError;

/// The byte offset of the first `needle` in `src`, which is where a diagnostic about it
/// must point.
fn offset_of(src: &str, needle: &str) -> usize {
    src.find(needle)
        .unwrap_or_else(|| panic!("`{needle}` not in source"))
}

fn single_error(src: &str) -> TypeError {
    let mut errors = semantic_errors(src);
    assert_eq!(
        errors.len(),
        1,
        "expected exactly one error, got {errors:?}"
    );
    errors.remove(0)
}

#[test]
fn a_function_over_borrowed_float_values_is_accepted() {
    let errors = semantic_errors(
        r#"
@grad
func loss(w: &Tensor<f32, [2]>, scale: f32) -> Tensor<f32, []> {
    val sq = w * w
    Tensor::scalar(sq.sum() * scale)
}
"#,
    );
    assert!(errors.is_empty(), "got {errors:?}");
}

#[test]
fn a_loss_is_a_float_number_or_a_rank_zero_float_tensor() {
    for loss in ["f32", "Tensor<f32, []>"] {
        let value = match loss {
            "f32" => "w.sum()",
            _ => "Tensor::scalar(w.sum())",
        };
        let errors = semantic_errors(&format!(
            "@grad\nfunc loss(w: &Tensor<f32, [2]>) -> {loss} {{ {value} }}\n"
        ));
        assert!(errors.is_empty(), "{loss}: got {errors:?}");
    }
    let src = "@grad\nfunc loss(w: &Tensor<f32, [2]>) -> Tensor<f32, [2]> { w * 2.0 }\n";
    let error = single_error(src);
    assert!(
        matches!(error, TypeError::GradSignature { .. }),
        "got {error:?}"
    );
    assert_eq!(error.span().start, offset_of(src, "Tensor<f32, [2]> {"));
}

#[test]
fn a_mutable_borrow_is_rejected_at_the_parameter_whether_or_not_wrt_lists_it() {
    for attribute in ["@grad", "@grad(wrt: [x])"] {
        let src = format!(
            "{attribute}\nfunc loss(x: &Tensor<f32, [2]>, w: &mut Tensor<f32, [2]>) -> f32 {{ x.sum() + w.sum() }}\n"
        );
        let error = single_error(&src);
        assert!(
            matches!(error, TypeError::GradSignature { .. }),
            "got {error:?}"
        );
        assert_eq!(error.span().start, offset_of(&src, "w: &mut"));
    }
}

#[test]
fn an_owned_tensor_and_a_number_are_differentiated() {
    let errors = semantic_errors(
        r#"
@grad
func loss(w: Tensor<f32, [2]>, k: f64, q: &f32) -> f32 { w.sum() * (k as f32) * *q }

func main() -> i32 {
    val q = 2.0f32
    val (_, g) = grad(loss([1.0, 2.0], 3.0, &q))
    val w: Tensor<f32, [2]> = g.w
    val k: f64 = g.k
    val r: f32 = g.q
    0
}
"#,
    );
    assert!(errors.is_empty(), "got {errors:?}");
}

#[test]
fn an_integer_tensor_parameter_is_rejected() {
    let src = r#"
@grad
func loss(w: &Tensor<i32, [2]>) -> Tensor<f32, []> {
    Tensor::scalar(1.0)
}
"#;
    assert!(matches!(single_error(src), TypeError::GradSignature { .. }));
}

#[test]
fn a_function_with_nothing_to_differentiate_is_rejected_at_its_name() {
    let src = r#"
@grad
func loss(x: i32) -> Tensor<f32, []> {
    Tensor::scalar(x as f32)
}
"#;
    let error = single_error(src);
    assert!(
        matches!(error, TypeError::GradSignature { .. }),
        "got {error:?}"
    );
    assert_eq!(error.span().start, offset_of(src, "loss("));
}

/// With no `wrt:`, a method differentiates its float parameters and reads its receiver.
#[test]
fn a_method_borrowing_its_receiver_is_accepted() {
    let errors = semantic_errors(
        r#"
struct Net { scale: f32 }
impl Net {
    @grad
    func loss(&self, w: &Tensor<f32, [2]>) -> Tensor<f32, []> {
        Tensor::scalar(w.sum() * self.scale)
    }

    @grad
    func tuned(&self, w: &Tensor<f32, [2]>, rate: f32) -> Tensor<f32, []> {
        Tensor::scalar(w.sum() * rate)
    }
}
"#,
    );
    assert!(errors.is_empty(), "got {errors:?}");
}

/// A method is held to a function's signature rules over the parameters after `self`.
#[test]
fn a_method_is_held_to_the_signature_rules() {
    let src = r#"
struct Net { scale: f32 }
impl Net {
    @grad
    func loss(&self, w: &Tensor<i32, [2]>) -> Tensor<f32, []> {
        Tensor::scalar(self.scale)
    }
}
"#;
    let error = single_error(src);
    assert!(
        matches!(error, TypeError::GradSignature { .. }),
        "got {error:?}"
    );
    assert_eq!(error.span().start, offset_of(src, "loss("));
}

#[test]
fn a_method_consuming_its_receiver_is_rejected_at_its_name() {
    let src = r#"
struct Net { scale: f32 }
impl Net {
    @grad
    func loss(self, w: &Tensor<f32, [2]>) -> Tensor<f32, []> {
        Tensor::scalar(w.sum())
    }
}
"#;
    let error = single_error(src);
    assert!(
        matches!(error, TypeError::GradSignature { .. }),
        "got {error:?}"
    );
    assert_eq!(error.span().start, offset_of(src, "loss("));
}

/// The forms a derivative is not yet derived for, each refused at the attribute.
#[test]
fn grad_on_an_associated_function_a_trait_impl_and_a_generic_impl_types_the_gradient() {
    let errors = semantic_errors(
        r#"
struct Net { scale: f32 }
trait Objective {
    func score(&self, w: &Tensor<f32, [2]>) -> f32
}
impl Net {
    @grad(order: 2)
    func loss(w: &Tensor<f32, [2]>) -> f32 { w.sum() }
}
impl Objective for Net {
    @grad
    func score(&self, w: &Tensor<f32, [2]>) -> f32 { w.sum() * self.scale }
}
struct Holder<T> { value: T }
impl<T> Holder<T> {
    @grad
    func loss(&self, w: &Tensor<f32, [2]>) -> f32 { w.sum() }
}
func f(n: &Net, h: &Holder<i32>, w: &Tensor<f32, [2]>) {
    val a: (f32, Tensor<f32, [2]>, Tensor<f32, [2, 2]>) = grad(Net::loss(w))
    val b: (f32, Tensor<f32, [2]>) = grad(n.score(w))
    val c: (f32, Tensor<f32, [2]>) = grad(Net::score(n, w))
    val d: (f32, Tensor<f32, [2]>) = grad(h.loss(w))
}
func main() -> i32 { 0 }
"#,
    );
    assert!(errors.is_empty(), "got {errors:?}");
}

#[test]
fn grad_through_a_trait_object_or_a_bound_is_refused() {
    for signature in ["f(n: &dyn Objective, ", "f<T: Objective>(n: &T, "] {
        let src = format!(
            r#"
struct Net {{ scale: f32 }}
trait Objective {{
    func score(&self, x: f32) -> f32
}}
impl Objective for Net {{
    @grad
    func score(&self, x: f32) -> f32 {{ x * self.scale }}
}}
func {signature}x: f32) -> f32 {{
    val (l, _) = grad(n.score(x))
    l
}}
func main() -> i32 {{ 0 }}
"#
        );
        let error = single_error(&src);
        assert!(
            error.to_string().contains("through a trait"),
            "got {error:?}"
        );
        assert_eq!(error.span().start, offset_of(&src, "n.score(x)"));
    }
}

#[test]
fn grad_with_an_argument_other_than_wrt_is_not_supported_yet() {
    for (src, needle) in [
        (
            "@grad(w)\nfunc loss(w: &Tensor<f32, [2]>) -> Tensor<f32, []> { Tensor::scalar(w.sum()) }\n",
            "w)",
        ),
        (
            "@grad(depth: 2)\nfunc loss(w: &Tensor<f32, [2]>) -> Tensor<f32, []> { Tensor::scalar(w.sum()) }\n",
            "depth",
        ),
        (
            "@grad(order: 2, order: 2)\nfunc loss(w: &Tensor<f32, [2]>) -> Tensor<f32, []> { Tensor::scalar(w.sum()) }\n",
            "order: 2)",
        ),
        (
            "@grad(wrt: [w], wrt: [w])\nfunc loss(w: &Tensor<f32, [2]>) -> Tensor<f32, []> { Tensor::scalar(w.sum()) }\n",
            "wrt: [w])",
        ),
    ] {
        let error = single_error(src);
        assert!(
            matches!(error, TypeError::GradFormUnsupported { .. }),
            "got {error:?}"
        );
        assert_eq!(error.span().start, offset_of(src, needle), "{src}");
    }
}

/// What `wrt:` leaves out is a constant, and a constant may be passed however the
/// function wants.
#[test]
fn wrt_differentiates_only_what_it_lists() {
    let errors = semantic_errors(
        r#"
@grad(wrt: [w])
func loss(w: &Tensor<f32, [2]>, x: &Tensor<f32, [2]>, t: Tensor<f32, [2]>, f: &Tensor<f32, [2]>, n: Tensor<i32, [2]>) -> Tensor<f32, []> {
    val p = w * x
    Tensor::scalar(p.sum() + t.sum() + f.sum())
}
"#,
    );
    assert!(errors.is_empty(), "got {errors:?}");
}

/// A `wrt:` field path runs through exported fields and literal array positions.
#[test]
fn wrt_field_paths_through_the_receiver_are_accepted() {
    let errors = semantic_errors(
        r#"
struct Layer { export w: Tensor<f32, [2]> }
struct Net { export layer: Layer, export heads: [Tensor<f32, [2]>; 2], hidden: f32 }
impl Net {
    @grad(wrt: [self.layer.w, self.heads[1], k])
    func loss(&self, k: &Tensor<f32, [2]>) -> Tensor<f32, []> {
        Tensor::scalar(self.layer.w.sum() + self.heads[1].sum() + k.sum() * self.hidden)
    }
}
"#,
    );
    assert!(errors.is_empty(), "got {errors:?}");
}

/// Each `wrt:` entry that selects nothing is reported at the entry.
#[test]
fn a_wrt_entry_that_selects_nothing_is_rejected_where_it_is_written() {
    let net = "struct Inner { export w: Tensor<f32, [2]>, hidden: Tensor<f32, [2]>, export n: f32 }\n\
               struct Net { export inner: Inner, export heads: [Tensor<f32, [2]>; 2] }\n";
    for entry in [
        "self.inner.hidden",
        "self.inner.n",
        "self.heads[2]",
        "self.nope",
        "self",
        "q",
        "s",
    ] {
        let src = format!(
            "{net}impl Net {{\n    @grad(wrt: [{entry}])\n    func loss(&self, x: &Tensor<f32, [2]>, s: i32) -> Tensor<f32, []> {{ Tensor::scalar(x.sum() * (s as f32)) }}\n}}\n"
        );
        let error = single_error(&src);
        assert!(
            matches!(error, TypeError::GradSignature { .. }),
            "{entry}: got {error:?}"
        );
        let at = offset_of(&src, &format!("[{entry}]")) + 1;
        assert_eq!(error.span().start, at, "{entry}");
    }
}

#[test]
fn a_receiver_is_borrowed_shared_and_a_field_path_needs_a_method() {
    let src = r#"
struct Net { export w: Tensor<f32, [2]> }
impl Net {
    @grad(wrt: [self.w])
    func loss(&mut self) -> Tensor<f32, []> { Tensor::scalar(self.w.sum()) }
}
"#;
    let error = single_error(src);
    assert!(
        matches!(error, TypeError::GradSignature { .. }),
        "got {error:?}"
    );
    assert_eq!(error.span().start, offset_of(src, "loss("));

    let src = r#"
@grad(wrt: [self.w, w])
func loss(w: &Tensor<f32, [2]>) -> Tensor<f32, []> { Tensor::scalar(w.sum()) }
"#;
    let error = single_error(src);
    assert!(
        matches!(error, TypeError::GradSignature { .. }),
        "got {error:?}"
    );
    assert_eq!(error.span().start, offset_of(src, "self.w"));
}

/// A gradient is named after the last field of its path, so two entries may not share one.
#[test]
fn two_wrt_entries_whose_gradients_share_a_name_are_rejected_at_the_second() {
    let src = r#"
struct Layer { export w: Tensor<f32, [2]> }
struct Net { export a: Layer, export b: Layer }
impl Net {
    @grad(wrt: [self.a.w, self.b.w])
    func loss(&self) -> f32 { self.a.w.sum() + self.b.w.sum() }
}
"#;
    let error = single_error(src);
    assert!(
        matches!(error, TypeError::GradSignature { .. }),
        "got {error:?}"
    );
    assert_eq!(error.span().start, offset_of(src, "self.b.w]"));
}

#[test]
fn a_wrt_that_is_empty_repeated_or_not_a_list_is_rejected() {
    for (wrt, at) in [("[]", "[]"), ("[w, w]", "w]"), ("w", "w)")] {
        let src = format!(
            "@grad(wrt: {wrt})\nfunc loss(w: &Tensor<f32, [2]>) -> Tensor<f32, []> {{ Tensor::scalar(w.sum()) }}\n"
        );
        let error = single_error(&src);
        assert!(
            matches!(error, TypeError::GradSignature { .. }),
            "{wrt}: got {error:?}"
        );
        assert_eq!(error.span().start, offset_of(&src, at), "{wrt}");
    }
}

/// A generic template is checked with its parameters abstract: a shape parameter is an
/// extent every instance fixes, and the derivative is derived per instance.
#[test]
fn a_shape_generic_function_is_accepted() {
    let errors = semantic_errors(
        r#"
@grad
func loss<N>(w: &Tensor<f32, [N]>, scale: f32) -> Tensor<f32, []> {
    val first = w[0]
    Tensor::scalar(first * first * scale)
}
"#,
    );
    assert!(errors.is_empty(), "got {errors:?}");
}

/// Its signature rules still hold: no parameter is borrowed `&mut`.
#[test]
fn a_generic_function_is_held_to_the_signature_rules() {
    let src = r#"
@grad
func loss<N>(w: &mut Tensor<f32, [N]>) -> Tensor<f32, []> {
    Tensor::scalar(w[0])
}
"#;
    assert!(matches!(single_error(src), TypeError::GradSignature { .. }));
}

/// One differentiated value gives its gradient bare, several a struct, `order: 2` a third
/// element shaped twice like the parameter.
#[test]
fn the_type_of_grad_follows_what_is_differentiated() {
    let errors = semantic_errors(
        r#"
struct Net { export w: Tensor<f32, [2]>, k: f32 }
impl Net {
    @grad(wrt: [self.w, x])
    func loss(&self, x: &Tensor<f32, [3]>) -> f32 { self.w.sum() * x.sum() * self.k }
}

@grad
func one<N>(w: &Tensor<f32, [N, 2]>) -> Tensor<f32, []> { Tensor::scalar(w.sum()) }

@grad(order: 2)
func twice(w: &Tensor<f32, [2, 3]>, k: f32) -> f32 { (w * w).sum() * k }

func read(g: &Net::loss::Grad, h: &twice::Hessian) -> f32 { g.x[2] + h.w[0, 0, 0, 0] }

func main() -> i32 {
    val w: Tensor<f32, [2]> = [1.0, 2.0]
    val x: Tensor<f32, [3]> = [1.0, 2.0, 3.0]
    val net = Net { w: w, k: 1.0 }
    val (l, g) = grad(net.loss(&x))
    val m: Tensor<f32, [2, 3]> = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    val (a, b, c) = grad(twice(&m, l))
    val t: Tensor<f32, [5, 2]> = Tensor::zeros()
    val pair: (Tensor<f32, []>, Tensor<f32, [5, 2]>) = grad(one(&t))
    val q: f32 = c.k + b.k + read(&g, &twice_again(&m).2)
    val h: Tensor<f32, [2, 3, 2, 3]> = c.w
    0
}

func twice_again(m: &Tensor<f32, [2, 3]>) -> (f32, twice::Grad, twice::Hessian) {
    grad(twice(m, 1.0))
}
"#,
    );
    assert!(errors.is_empty(), "got {errors:?}");
}

/// The borrow of a differentiated argument ends with the `grad` call, as any call's does.
#[test]
fn a_grad_call_borrows_its_arguments_only_while_it_runs() {
    let errors = semantic_errors(
        r#"
@grad
func loss(w: &Tensor<f32, [2]>) -> f32 { w.sum() }

func main() -> i32 {
    mut w: Tensor<f32, [2]> = [1.0, 2.0]
    val (_, g) = grad(loss(&w))
    w -= g
    w = Tensor::zeros()
    0
}
"#,
    );
    assert!(errors.is_empty(), "got {errors:?}");
}

/// A method a program calls `grad` is its own; only a tensor's removed slot method is not.
#[test]
fn a_user_method_called_grad_is_an_ordinary_method() {
    let program = |receiver: &str| {
        format!(
            r#"
struct Meter {{ level: i32 }}
impl Meter {{
    func grad(&self) -> i32 {{ self.level }}
}}

func main() -> i32 {{
    val m = Meter {{ level: 3 }}
    val t: Tensor<f32, [2]> = [1.0, 2.0]
    {receiver}.grad()
    0
}}
"#
        )
    };
    let errors = semantic_errors(&program("m"));
    assert!(errors.is_empty(), "got {errors:?}");
    let error = single_error(&program("t"));
    assert!(
        matches!(error, TypeError::SlotMethodRemoved { .. }),
        "got {error:?}"
    );
}

/// `order: 1` is the default spelled out; `order: 2` adds the Hessian, alone or
/// beside `wrt:`, and on a generic function.
#[test]
fn order_one_and_two_are_accepted_on_a_function() {
    let errors = semantic_errors(
        r#"
@grad(order: 1)
func first(w: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    Tensor::scalar(w.sum())
}

@grad(order: 2)
func second(w: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val s = w * w
    Tensor::scalar(s.sum())
}

@grad(wrt: [w], order: 2)
func selected(w: &Tensor<f32, [2]>, x: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val s = w * x
    Tensor::scalar(s.sum())
}

@grad(order: 2)
func generic<N>(w: &Tensor<f32, [N]>) -> Tensor<f32, []> {
    val first = w[0]
    Tensor::scalar(first * first)
}
"#,
    );
    assert!(errors.is_empty(), "got {errors:?}");
}

/// Only the first and second derivatives are generated, so any other order, or one the
/// compiler cannot read off the attribute, is refused at the value.
#[test]
fn an_order_beyond_two_is_rejected_at_the_value() {
    for (order, needle) in [("0", "0)"), ("3", "3)"), ("n", "n)"), ("2.0", "2.0)")] {
        let src = format!(
            "@grad(order: {order})\nfunc loss(w: &Tensor<f32, [2]>) -> Tensor<f32, []> {{ Tensor::scalar(w.sum()) }}\n"
        );
        let error = single_error(&src);
        assert!(
            matches!(error, TypeError::GradOrderUnsupported { .. }),
            "got {error:?}"
        );
        assert_eq!(error.span().start, offset_of(&src, needle), "{src}");
    }
}

/// A method's derivative takes first derivatives only; `order: 2` there is refused at the
/// argument rather than silently ignored.
#[test]
fn order_two_on_a_method_adds_the_second_derivative() {
    let errors = semantic_errors(
        r#"
struct Net { export w: Tensor<f32, [3]> }
impl Net {
    @grad(wrt: [self.w, x], order: 2)
    func loss(&self, x: &Tensor<f32, [2]>) -> f32 { self.w.sum() * x.sum() }
}
func f(n: &Net, x: &Tensor<f32, [2]>) {
    val (_, g, h) = grad(n.loss(x))
    val first: &Tensor<f32, [3]> = &g.w
    val second: &Tensor<f32, [3, 3]> = &h.w
    val other: &Tensor<f32, [2, 2]> = &h.x
}
func main() -> i32 { 0 }
"#,
    );
    assert!(errors.is_empty(), "got {errors:?}");
}

#[test]
fn a_bare_no_grad_on_a_free_function_is_accepted() {
    let errors = semantic_errors(
        r#"
@no_grad
func eval(x: &Tensor<f32, [2]>) -> f32 {
    x.max()
}
"#,
    );
    assert!(errors.is_empty(), "got {errors:?}");
}

#[test]
fn no_grad_is_refused_beside_grad_and_with_arguments() {
    for src in [
        "@grad\n@no_grad\nfunc loss(w: &Tensor<f32, [2]>) -> Tensor<f32, []> {\n    Tensor::scalar(w.sum())\n}\n",
        "@no_grad(fast)\nfunc eval(x: f32) -> f32 {\n    x\n}\n",
        "@no_grad(fast: true)\nfunc eval(x: f32) -> f32 {\n    x\n}\n",
    ] {
        let error = single_error(src);
        assert!(
            matches!(error, TypeError::NoGradForm { .. }),
            "got {error:?}"
        );
        assert_eq!(error.span().start, offset_of(src, "@no_grad"));
    }
}

#[test]
fn checkpoint_is_bare_and_marks_a_function_with_a_derivative() {
    for src in [
        "@checkpoint(fast)\nfunc f(x: f32) -> f32 {\n    x\n}\n",
        "@checkpoint(every: 2)\nfunc f(x: f32) -> f32 {\n    x\n}\n",
        "@checkpoint\n@no_grad\nfunc f(x: f32) -> f32 {\n    x\n}\n",
        "@checkpoint\n@gpu\nfunc f(x: &Tensor<f32, [2]>) -> Tensor<f32, [2]> {\n    x + 1.0\n}\n",
        "@checkpoint\n@test\nfunc f() {\n}\n",
        "@checkpoint\nstruct S { x: f32 }\n",
    ] {
        let error = single_error(src);
        assert!(
            matches!(error, TypeError::CheckpointForm { .. }),
            "got {error:?}"
        );
        assert_eq!(error.span().start, offset_of(src, "@checkpoint"));
    }
}

#[test]
fn detach_consumes_an_owned_tensor_and_keeps_its_type() {
    let errors = semantic_errors(
        r#"
func main() -> i32 {
    val t: Tensor<f32, [2]> = [1.0, 2.0]
    val d: Tensor<f32, [2]> = t.detach()
    return d[0] as i32
}
"#,
    );
    assert!(errors.is_empty(), "got {errors:?}");
    let error = single_error(
        r#"
func main() -> i32 {
    val t: Tensor<f32, [2]> = [1.0, 2.0]
    val d = t.detach()
    return (t[0] + d[0]) as i32
}
"#,
    );
    assert!(
        matches!(error, TypeError::UseOfMovedValue { .. }),
        "got {error:?}"
    );
}

#[test]
fn a_borrowed_tensor_is_detached_into_an_owned_one() {
    let errors = semantic_errors(
        r#"
func fence(t: &Tensor<f32, [2]>) -> Tensor<f32, [2]> {
    t.detach()
}

func main() -> i32 {
    val t: Tensor<f32, [2]> = [1.0, 2.0]
    val d = (&t).detach()
    return (fence(&t)[0] + t[0] + d[0]) as i32
}
"#,
    );
    assert!(errors.is_empty(), "got {errors:?}");
}
