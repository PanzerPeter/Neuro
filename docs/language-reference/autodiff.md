# Automatic Differentiation

`@grad` on a function or method asks the compiler for its derivative. The derivative is generated
at compile time as ordinary code beside the annotated function. Nothing records a graph while the
program runs, and there is no gradient tape.

```neuro
@grad(wrt: [w, b])
func squared_error(w: &Tensor<f32, [2, 1]>, b: &Tensor<f32, [1]>, scale: f32) -> Tensor<f32, []> {
    val x: Tensor<f32, [4, 2]> = [[1.0, 2.0], [2.0, 0.0], [0.0, 1.0], [3.0, 1.0]]
    val y: Tensor<f32, [4, 1]> = [[6.0], [3.0], [3.0], [6.0]]
    val prediction = x @ w
    val shifted = prediction + b
    val residual = shifted - y
    val squares = &residual * &residual
    return Tensor::scalar(squares.mean() * scale)
}
```

This function comes from [`examples/integration/training/gradient_loss.nr`](../../examples/integration/training/gradient_loss.nr),
which trains it by gradient descent.

## What `@grad` produces

The annotated function compiles as written and stays callable. Beside it the compiler generates a
derivative with the same parameters, which returns the loss together with one gradient per
differentiated parameter.

The derivative is reverse mode. It evaluates the loss once, then walks the computation backwards
from the loss, adding each value's contribution wherever that value was used. Shapes matter here: a
`[1]` bias broadcast down four rows gets its gradient summed over those rows.

## Running the derivative: `grad(...)`

`grad` takes one call to a `@grad` function, runs its derivative in place of the call, and returns a
pair: the value the call would have returned, and the gradient. A training step from
[`examples/integration/training/gradient_loss.nr`](../../examples/integration/training/gradient_loss.nr):

```neuro
        pool {
            val (loss, g) = grad(squared_error(&w, &b, 1.0f32))
            // `g` has a field per parameter, each shaped like it.
            w -= RATE * &g.w
            b -= RATE * &g.b
            measured = loss.item()
        }
```

Calling `squared_error` without `grad` computes the loss alone and runs no derivative code.

**The gradient's type** follows what is differentiated:

- With one differentiated parameter, the gradient has that parameter's own type: the gradient of a
  `&Tensor<f32, [3, 1]>` is a `Tensor<f32, [3, 1]>`, and that of an `f64` is an `f64`.
- With several, it is a struct with one field per parameter, named like the parameter. The struct's
  name is the function's followed by `::Grad`: `squared_error::Grad`, `Model::loss::Grad` for a method,
  and `loss::Grad<3>` for a generic function's instance. A method of a generic type lists the type's
  parameters, then its own: `Linear::loss::Grad<I, O, B>`. A signature may name it, as `Sgd::apply` does in
  [`examples/showcase/trainer/`](../../examples/showcase/trainer/main.nr).

**A gradient is an ordinary value.** You own it, so you can keep it past the next step, return it, or
add two of them together. Nothing is attached to the parameter, so there is nothing to clear between
steps. The arguments are borrowed only while `grad` runs, which lets the next line update them. A
gradient computed inside a `pool` is still a heap allocation, freed when its binding goes out of scope.

**`grad` needs the call itself.** `grad(loss(&w))` is accepted, and a loss computed on an earlier line
is not, because the derivative depends on the arguments. The callee must be named directly: a `@grad`
function, a method (`grad(model.loss(&x))`), a method called by path
(`grad(Model::loss(&model, &x))`) or an associated function (`grad(Model::penalty(&w))`), but not a
function value. `grad` cannot be stored or passed. If a
program declares its own function called `grad`, that one is used.

**`grad` is not differentiated itself.** Using it inside a function that a derivative goes through is a
compile error. For a second derivative, use [`order: 2`](#second-derivatives-order-2).

## Signature rules

A `@grad` function:

- returns its loss as an `f32` or `f64`, or as a rank-0 `Tensor<f32, []>` or `Tensor<f64, []>`.
- differentiates every float parameter it takes, numbers and tensors alike, unless a
  [`wrt:`](#choosing-what-is-differentiated-wrt) list says otherwise. Each has the type `f32`, `f64` or
  `Tensor<f32 | f64, [...]>` with literal extents, or shape parameters of a generic function, and is
  passed by value or by `&`.
- takes at least one parameter to differentiate. A function with none is refused.
- takes no `&mut` parameter. The derivative reads its inputs again after the forward computation, so the
  function may not have changed them.
- may take other parameters of any type. They are constants and have no gradient.
- is a free function, a method or an associated function (see [Methods](#methods)). A generic function is differentiated once
  per instance the program uses, at that instance's concrete shapes.

Breaking any of these rules is a type error at the offending parameter or return type.

## Choosing what is differentiated: `wrt:`

`@grad(wrt: [...])` lists what the derivative is taken with respect to. Everything left out is a
constant and has no gradient. `@grad(wrt: [w, b])` over `(w: &Tensor<...>, b: &Tensor<...>, rate: f32)`
differentiates `w` and `b` and reads `rate`. Listing fewer parameters also makes the derivative cheaper,
because it skips every operation the listed ones do not reach.

An entry is either a parameter's name or, on a method, a path from `self` to a tensor: through fields
(`self.head.w`) and array elements at a literal position (`self.heads[1]`). A path may pass only
through **exported** fields, because naming a private one would tie the annotation to a layout the
type does not promise. The gradient of a path is named after its last field, with an array position
appended: `g.w` for `self.head.w` and `g.heads_1` for `self.heads[1]`. Two entries whose gradients would
share a name are refused.
From [`examples/integration/training/frozen_features.nr`](../../examples/integration/training/frozen_features.nr), where only
the head of a model learns:

```neuro
impl Dense {
    func forward(&self, hidden: &Tensor<f32, [4, 2]>) -> Tensor<f32, [4, 1]> {
        hidden @ &self.w + &self.b
    }
}

impl Model {
    @grad(wrt: [self.head.w, self.head.b])
    func loss(&self, x: &Tensor<f32, [4, 2]>, y: &Tensor<f32, [4, 1]>) -> Tensor<f32, []> {
        val hidden = x @ &self.features
        val residual = self.head.forward(&hidden) - y
        val squares = &residual * &residual
        return Tensor::scalar(squares.mean())
    }
}
```

`val (l, g) = grad(model.loss(&x, &y))` gives `g.w` and `g.b`, and nothing for `model.features`. Every
read of a listed field, in a branch, a loop or a function or method the body calls, adds to that
field's one gradient.

A `wrt:` entry that is not a parameter, has no derivative, is listed twice, reaches through a private
field, indexes past an array's end, or names `self` in a function without a receiver is a type error at
that entry. An empty list is a type error too.

## Methods

`@grad` on a method differentiates the method's float parameters under the same rules as a
function's. Without a `wrt:` path, the receiver is a **constant**: the body may read its fields, and
they steer the gradient without receiving one.

```neuro
struct Penalty {
    strength: f32
}

struct Objective {
    penalty: Penalty,
    steps: i32
}

impl Objective {
    @grad
    func loss(&self, w: &Tensor<f32, [2, 1]>, b: &Tensor<f32, [1]>) -> Tensor<f32, []> {
        val x: Tensor<f32, [4, 2]> = [[1.0, 2.0], [2.0, 0.0], [0.0, 1.0], [3.0, 1.0]]
        val y: Tensor<f32, [4, 1]> = [[6.0], [3.0], [3.0], [6.0]]
        val prediction = x @ w
        val shifted = prediction + b
        val residual = shifted - y
        val squares = &residual * &residual
        val ridge = w * w
        return Tensor::scalar(squares.mean() + ridge.sum() * self.penalty.strength)
    }
}
```

This method comes from [`examples/integration/training/ridge_objective.nr`](../../examples/integration/training/ridge_objective.nr),
where an ordinary method of the same type trains it with `grad(self.loss(&w, &b))`.

- The receiver is borrowed as `&self`. A method taking `&mut self` or `self` by value is a type error.
- The body may read a field of the receiver, or of a struct parameter, through any chain of struct
  fields and literal array positions (`self.penalty.strength`, `self.heads[1]`). A number, `bool` or
  `char` is copied, a tensor is read through a borrow (`x @ &self.w`), and a struct or array field may
  be passed on or have its methods called.
- `@grad` goes on any method with a body: of a struct, an enum or a newtype, in a trait `impl` or a
  generic `impl`, with parameters of its own, and on an associated function (one without `self`), whose
  parameters follow a free function's rules. A generic one is differentiated once per instance.
- `grad(...)` needs the receiver's type. Through `&dyn Trait` or a bound (`T: Trait`) the call is refused,
  because a trait does not say which implementor's derivative to run.
- `order: 2` works on every form, and a `wrt:` path gets its Hessian like a parameter.

[`examples/tensors/gradient_generic_methods.nr`](../../examples/tensors/gradient_generic_methods.nr) trains
one generic layer at two sizes, and differentiates two trait `impl`s and an associated function.

## Second derivatives: `order: 2`

`@grad(order: 2)` also asks for each differentiated parameter's second derivative, and `grad` then
returns a third element holding it, the **Hessian**. For a parameter of shape `S` it is a
`Tensor<T, S ++ S>`: a `[2]` parameter's Hessian is `[2, 2]`, a `[2, 3]` one's is `[2, 3, 2, 3]`, and
the element at `[i..., j...]` is how gradient element `i` changes along parameter element `j`. A number's
second derivative is a number. With several differentiated parameters the Hessian is a struct like the
gradient, named `f::Hessian`. `order: 1` is the default spelled out. Any other order is a type error at
the value.

```neuro
@grad(order: 2)
func logistic_loss(theta: &Tensor<f32, [2]>) -> Tensor<f32, []> {
    val x: Tensor<f32, [6]> = [-2.0, -1.0, -0.5, 0.5, 1.0, 2.5]
    val y: Tensor<f32, [6]> = [-1.0, -1.0, 1.0, -1.0, 1.0, 1.0]
    val weight = theta[0]
    val bias = theta[1]
    val margin = (x * weight + bias) * y
    val loss = ((margin * -1.0).exp() + 1.0).log()
    val ridge = theta * theta
    return Tensor::scalar(loss.mean() + ridge.sum() * 0.05)
}
```

Its caller takes Newton steps, solving `H d = g` with the curvature in `h`:

```neuro
        pool {
            val (l, g, h) = grad(logistic_loss(&theta))
            loss = l.item()
            val (g0, g1) = (g[0], g[1])
            val (a, b) = (h[0, 0], h[0, 1])
            val (c, d) = (h[1, 0], h[1, 1])
            slope = g0.abs() + g1.abs()
            // The inverse of a 2 x 2 matrix, applied to the gradient.
            val det = a * d - b * c
            val step: Tensor<f32, [2]> = [(d * g0 - b * g1) / det, (a * g1 - c * g0) / det]
            theta -= step
        }
```

Both come from [`examples/showcase/newton_fit.nr`](../../examples/showcase/newton_fit.nr). Newton's
method reaches the minimum in about a tenth of the steps gradient descent takes.

- **Each parameter gets the Hessian with respect to itself.** With two differentiated parameters `w`
  and `b`, the result holds `h.w` and `h.b`. The mixed derivatives between `w` and `b` are not computed.
- **The cost grows with the parameter.** The Hessian of an `n`-element parameter is built one row at a
  time, and each row runs the derivative again with the change of every value along one element beside
  it. It costs about `n` times the derivative, and its buffer holds `n²` elements.
- **The body follows the same rules.** Whatever a `@grad` body may contain, it may contain under
  `order: 2`. `@checkpoint` saves memory there as it does in a first derivative.

## Stopping the gradient: `.detach()` and `@no_grad`

Two fences keep a value out of the derivative, at two granularities. `t.detach()` returns `t`'s data
as a constant to the derivative, however it was computed. `@no_grad` on a function or method makes every
call to it from a `@grad` body a constant. The call runs as written and its body is never
differentiated, so the body may use anything the language has.

Semi-gradient temporal-difference learning needs exactly this. Its target is built from the weights
being trained, and must not be trained itself. Either fence does it:

```neuro
// The bootstrapped target, in a function no derivative looks into.
@no_grad
func bootstrap(w: &Tensor<f32, [2, 1]>) -> Tensor<f32, [4, 1]> {
    return rewards() + (successors() @ w) * GAMMA
}
```

```neuro
@grad
func td_detached(w: &Tensor<f32, [2, 1]>) -> Tensor<f32, []> {
    val target = rewards() + (successors() @ w) * GAMMA
    val fixed = target.detach()
    val error = features() @ w - fixed
    val squares = &error * &error
    return Tensor::scalar(squares.mean())
}

@grad
func td_no_grad(w: &Tensor<f32, [2, 1]>) -> Tensor<f32, []> {
    val error = features() @ w - bootstrap(w)
    val squares = &error * &error
    return Tensor::scalar(squares.mean())
}
```

Both come from [`examples/integration/training/td_value_fit.nr`](../../examples/integration/training/td_value_fit.nr). There
the two train to the same weights bit for bit. The same loss without a fence (the residual gradient)
settles on a different line.

- **`.detach()` consumes an owned receiver and reads a borrowed one**, like a shape cast. An owned
  buffer is handed on, not shared; a borrowed one is copied. Outside a `@grad` body, `.detach()` only moves or copies the tensor.
- **`@no_grad` takes no arguments and annotates a function, a method or an associated function.** It
  cannot share one with `@grad`. Outside a derivative the function is an ordinary one.
- **A `@no_grad` call only reads its arguments.** The derivative reads them again after the call, so an
  argument taken by value is passed as a copy, made by the type's own `clone` when it has one and part
  by part otherwise. A type with a `Drop` impl needs a `Clone`, and a function value cannot be copied;
  pass either by reference. An argument or a receiver the function borrows `&mut` is refused. A `@no_grad` call
  may return nothing, as a statement (`log(loss)`).
- **A `@no_grad` call runs once**, whatever it returns. A borrow it returns is kept for the reverse pass
  while what it borrows stays in place, and is a copy of that otherwise. The call runs again under
  `@checkpoint`, and where such a copy is needed of a type that has a `Drop` impl and no `Clone`.
- **Both fences hold at every order.** Under `order: 2` a fenced value is a constant to the second
  derivative too. So the Hessian is the derivative of the gradient with the fenced values held fixed.

## What a `@grad` body may contain

The body is a sequence of statements that ends in the loss, either as `return` or as the tail
expression. Its values may use:

| Construct | Derivative |
|---|---|
| `+`, `-`, `*`, `/` on `f32` / `f64` values and tensors, broadcasting included | the product and quotient rules, with broadcast axes summed back |
| unary `-` on a float | sign flip |
| `a @ b` on matrices | `dA = dC @ Bᵀ`, `dB = Aᵀ @ dC` |
| `.sum()` and `.mean()`, over the whole tensor or along one `axis:` | the adjoint spread back over what was reduced |
| a tensor literal or `Tensor::scalar(v)` built from values | each element's adjoint sent back to the value it came from |
| an element read `t[i, j]`, at literal positions or ones computed at run time, or `.item()` on a rank-0 tensor | the adjoint lands on that one element |
| a slice `t[1..3, ..]`, `t[i, ..]`, `t[(0..3).rev(), 1]` or `t[(0..6).step(2)]`, a row a `for` walks, `.split_at(...)` | each element's adjoint lands where it was read from |
| `.max()` and `.min()`, over the whole tensor or along one `axis:` | the adjoint goes to the element returned. Of equal elements, that is the first |
| `.sort(...)` and `.topk(...)` | each element's adjoint goes back to where it was before the sort |
| `.gather(indices, axis:)` | each row's adjoint is added to the row it was read from, so a row read twice gets both |
| `mask.select(a, b)` | the adjoint goes to `a` where the mask is true and to `b` elsewhere |
| `Tensor::concat(...)` and `Tensor::stack(...)` | each part gets its piece of the adjoint |
| `.t()`, `.permute(...)`, `.reshape(...)`, `.flatten(...)` | the adjoint put back in the receiver's shape and axis order |
| `einsum(...)`, diagonals such as `"ii->"` included | each operand's adjoint is the contraction of the result's adjoint with the other operands |
| `as` and `.cast::<T>()` between `f32`, `f64` and integer types | the adjoint converted back; zero through an integer |
| `.exp()`, `.log()`, `.sqrt()`, `.tanh()`, `.sin()`, `.cos()`, `.erf()`, `.abs()`, `.pow(p)`, `.clamp(lo, hi)` on a float or a float tensor | `exp(x)`, `1/x`, `1/(2·sqrt(x))`, `1 - tanh(x)²`, `cos(x)`, `-sin(x)`, `2/√π·exp(-x²)`, `sign(x)` (0 at exactly 0), `p·x^(p-1)` with the exponent not differentiated, and 1 inside `[lo, hi]`, 0 outside, with the bounds not differentiated |
| `.clone()` of a tensor | the copy's adjoint goes to the original |
| `.0` of a newtype that comes from outside the body | none: a constant. A newtype value built in the body is refused |
| `.detach()`, and a call to a `@no_grad` function or method | none: the value is a constant ([Stopping the gradient](#stopping-the-gradient-detach-and-no_grad)) |
| `Tensor::zeros()`, `ones()`, `identity()`, literals | constants |
| `Tensor::random_uniform(&mut r, ...)` and `random_normal`, with `r` a `mut` binding of the body | none: a constant, drawn once |
| tensor comparisons, mask operators, `.argmax()`, `.argmin()`, `.argsort()`, integer tensors | none: they choose elements, and carry no gradient |
| comparisons, `&&`, `||`, `!`, and integer arithmetic | none: they decide which path runs, and carry no gradient |

[`examples/tensors/gradient_selection.nr`](../../examples/tensors/gradient_selection.nr) prints the
gradient of one loss for each way of picking elements. The first takes the largest:

```neuro
// The largest element. Of equal ones the first gets the gradient.
@grad
func peak(x: &Tensor<f32, [4]>) -> f32 {
    x.max() * 2.0
}
```

[`examples/integration/training/word_pooling.nr`](../../examples/integration/training/word_pooling.nr)
uses them together, in a classifier with an embedding table and dropout.

The statements may be:

- `val` and `mut` bindings, assignment (`x = ...`), and compound assignment (`x += ...`) to a binding
  the body declared, to a field of one, or to an element of an array, a tensor or a `Vec` of numbers it
  holds, at any position;
- `&mut` of such a binding or a part of one, passed to a call, walked by a `for` or bound to a name;
- `if` and `match`, as a statement or as an expression. A `match` takes every pattern the language has;
- `val PATTERN = value else { ... }`, `if val`, `while val`, `??` and `?`;
- `while` and `loop`, including loops whose trip count depends on the differentiated parameters, and a
  `loop` that gives a value with `break value`;
- `for` over a range, an array, a slice, a `Vec`, a map, a tensor or an iterator, with the adapters the
  loop takes elsewhere. The length is read once, as the loop reads it. A `.step(n)` stride may be
  computed at run time, and one that is not positive panics as it does outside a `@grad` body;
- `break` and `continue`, with or without a label, and `return` anywhere;
- `panic`, `unreachable` and `assert`, which stop the program where the function would.

[`examples/tensors/gradient_control_flow.nr`](../../examples/tensors/gradient_control_flow.nr) trains a
model kept as a list of enum layers, which the loss walks with `for` and `match`:

```neuro
func forward(w: &Tensor<f32, [2]>, layers: &[Layer], x: &Tensor<f32, [4]>) -> Tensor<f32, [4]> {
    mut h = x * 1.0
    for layer in layers {
        val Option::Some(k) = weight_of(w, layer) else {
            h = match layer {
                Layer::Shift(by) => &h + by,
                Layer::Square => &h * &h,
                Layer::End => { break },
                _ => { continue }
            }
            continue
        }
        h = &h * k
    }
    h
}
```

A branch can also pick the arithmetic:

```neuro
@grad(wrt: [w])
func robust_fit(w: &Tensor<f32, [2, 1]>, limit: f32, sweeps: i32) -> Tensor<f32, []> {
    val x: Tensor<f32, [3, 2]> = [[1.0, 2.0], [2.0, 0.0], [0.0, 1.0]]
    val y: Tensor<f32, [3, 1]> = [[5.0], [2.0], [2.0]]
    mut prediction = x @ w
    mut done = 0
    while done < sweeps {
        prediction = &prediction * 0.5
        done += 1
    }
    val residual = prediction - y
    val squares = &residual * &residual
    val error = squares.mean()
    val clipped = if error <= limit { error } else { limit + (error - limit) * 0.1 }
    return Tensor::scalar(clipped)
}
```

This function comes from [`examples/integration/training/robust_fit.nr`](../../examples/integration/training/robust_fit.nr).

### Calls

A `@grad` body may call its own functions, declared anywhere in the program, generic ones included.
The derivative goes through the callee. Each callee gets one derivative of its own, shared by every
call with the same argument types, so the callee may use exactly what a `@grad` body may use. A
construct it cannot use is reported inside the callee. The callee needs no annotation, and everything
else still compiles and calls it as usual. A callee may call itself, directly or through another
function, and the recursion runs in its derivative the way it runs in the function.

```neuro
func squared_distance(prediction: &Tensor<f32, [3, 1]>, target: &Tensor<f32, [3, 1]>) -> f32 {
    val residual = prediction - target
    val squares = &residual * &residual
    return squares.sum()
}

@grad
func fit(w: &Tensor<f32, [2, 1]>) -> Tensor<f32, []> {
    val x: Tensor<f32, [3, 2]> = [[1.0, 2.0], [2.0, 0.0], [0.0, 1.0]]
    val y: Tensor<f32, [3, 1]> = [[5.0], [2.0], [2.0]]
    val prediction = x @ w
    return Tensor::scalar(squared_distance(&prediction, &y))
}
```

These functions come from [`examples/integration/training/composed_loss.nr`](../../examples/integration/training/composed_loss.nr),
which also calls a shape-generic helper that branches.

[`examples/tensors/gradient_recursion.nr`](../../examples/tensors/gradient_recursion.nr) fits a
quadratic whose value comes from a recursive Horner evaluation.

A method is called the same way, with its receiver as the first argument: `self.layer.forward(x)`,
`m.score(&x)` and the associated function `Layer::init(x)` each get a derivative of their own. A
struct, tuple, array or enum the body builds (`Pair { a: x * 2.0, b: k }`), or a helper returns, is held
part by part, so the gradient of a tensor inside it reaches whatever that tensor was computed from.
Such a value may be read, passed, returned, changed in a branch or a loop, and changed by a `&mut self`
method. A call that passes the receiver of a method whose `wrt:` names a field, or a struct holding
such a field, is followed into the callee, so the field's reads there add to its gradient. That call
cannot be recursive. [`examples/tensors/gradient_methods.nr`](../../examples/tensors/gradient_methods.nr)
trains a linear layer through its own `forward` method and a batch struct the loss builds.

A callee may write through a `&mut` parameter, and return one. A callee with no `&mut` parameter must
return a value. A call that passes a function value gets a derivative of the callee for each function passed, the way a generic function gets one
per type argument, and a passed closure's captures get their gradients like any other input.
[`examples/tensors/gradient_function_value.nr`](../../examples/tensors/gradient_function_value.nr)
fits an affine map applied twice by a recursive helper. The same holds under `order: 2`: a recursive
callee is differentiated twice, as
[`examples/tensors/hessian_recursion.nr`](../../examples/tensors/hessian_recursion.nr) shows. A call
to a builtin such as `println` is refused. A call to a `@no_grad` function is not differentiated through at
all. It is a constant.

### Where the derivative runs

"GPU gradients" means different things, so each case is listed by what the `@grad` body does.

| In a `@grad` body | Result |
| --- | --- |
| Tensor operations on host tensors | Differentiated, on the host |
| Tensor operations on device tensors | Differentiated, with each operation on the tensor's GPU |
| A call to a `@gpu` function | Refused at compile time, unless the callee is `@no_grad`, which makes it a constant |
| A call to a `@kernel` function | Refused at compile time |
| `@grad` and `@gpu` on one function | Refused at compile time |

A loss built from `.sum()` or `.mean()` is a host tensor, since those reductions return a host scalar.
A gradient lands on its parameter's device whatever the last operation was, so a device tensor's gradient is a
device tensor. A parameter on another GPU has its gradient copied there.

### Function values

A call through a function value is differentiated too, when the compiler can tell which function it
calls. The derivative is built at compile time, and a function value carries no derivative at run time.
That covers a closure (its captures, borrowed or copied, enter the derivative like any other value the body reads), a
function named as a value (`val f = square`), a `>>` composition, a `|>` pipeline stage, a helper's
function-typed parameter, and the function given to `.map`, `.zip` and `.reduce`.

A function-typed parameter of the `@grad` function or method itself gets its function from the call
written inside `grad(...)`. Each distinct function passed there gets its own derivative, the way a generic function
gets one per type argument:

```neuro
@grad
func activated_error(w: &Tensor<f32, [2, 1]>, activate: (f32) -> f32) -> Tensor<f32, []> {
    val x: Tensor<f32, [4, 2]> = [[1.0, 2.0], [2.0, 0.0], [0.0, 1.0], [3.0, 1.0]]
    val y: Tensor<f32, [4, 1]> = [[5.0], [2.0], [2.0], [5.0]]
    val prediction = (x @ w).map(activate)
    val residual = prediction - y
    val squares = residual.map(|r: f32| -> f32 { r * r })
    return Tensor::scalar(squares.reduce(0.0f32, |acc: f32, s: f32| -> f32 { acc + s }) * 0.25)
}
```

`grad(activated_error(&w, |v: f32| -> f32 { v * gain }))` and
`grad(activated_error(&w, lift >> soften))` each run a derivative made for the function they pass. Both
calls come from [`examples/integration/training/activation_fit.nr`](../../examples/integration/training/activation_fit.nr).

The function passed there may be a function's name, a closure or a composition written at the call, or a
`val` bound to one of those. A closure bound to a `val` keeps the values it captured where it was
written. If it owns something other than a tensor (a `move` closure over a `string` or a `Vec`), write it
at the call instead. A function chosen at run time is refused. That includes a binding set by
an `if` whose arms give different functions, a function reassigned inside a branch or a loop, and a
function-typed parameter of an ordinary function passed on into a `grad` call.
Write the choice as an `if` around two direct calls instead.

`.map`, `.zip` and `.reduce` are differentiated as loops over the elements, so the tensor can be any
size and can have a dynamic axis. The function may read anything a `@grad` body may: a scalar, a
tensor being differentiated (`w.map(|x| x * w[0])`), a struct holding a field listed in `wrt:`, or
another function value. What it reads gets the sum of its partials over every element. See
[`examples/tensors/gradient_traversal.nr`](../../examples/tensors/gradient_traversal.nr) and
[`examples/tensors/gradient_fold.nr`](../../examples/tensors/gradient_fold.nr).

Some operations on a tensor with a dynamic axis are refused when it is being differentiated: an
operator or a `.select` joining it to another tensor, `Tensor::concat`, `Tensor::stack`, a slice, and
`.sum` or `.mean` along an axis. A scalar operand, a math method, a whole-tensor reduction, `.max`,
`.min` and sorts along an axis, `.gather` and `.cast` work.

A value the loss depends on cannot be cast to `f16`, `bf16` or FP8. A constant can.

Any other construct in a `@grad` body is a compile error that points at it: an assignment to a
parameter, a recursive function taking a `&mut`, a walk over the `&mut` of a map or of a matrix's rows, or
a store into a `Vec` whose elements are not numbers. A branch or a loop may change numbers, strings, tensors with literal extents, and structs,
tuples, arrays and enums of them. It may also choose what to borrow, as the next section shows.

### Choosing between values from outside

A branch or a loop may pick which tensor, collection, slice, struct or enum the rest of the body reads. The
choice carries no gradient. What the body computes from the value it chose does.

```neuro
// The most trusted station's readings, against a line with slope `w[0]` and offset `w[1]`.
@grad(wrt: [w])
func misfit(w: &Tensor<f64, [2]>, stations: &[Station]) -> f64 {
    mut best = &stations[0]
    for station in stations { if station.trust > best.trust { best = station } }
    mut total = 0.0
    for (hour, reading) in best.readings.iter().enumerate() {
        val error = w[0] * hour as f64 + w[1] - *reading
        total += error * error
    }
    total
}
```

Nothing is copied to choose it: the reverse pass borrows the chosen one again. A tensor is the exception
when another path gives one the body computed, or when only one path has it, such as the payload of an enum.
It is then copied where the paths meet, so read a large one inside the arm instead. A loop may shorten a slice as it goes (`xs = rest`, `xs = xs.slice(1..xs.len())`), and an enum that came from outside may be replaced by
one the body builds. A slice of an array the body built, and `.iter().rev()` over one, send each
element's gradient to the value it came from.
[`examples/tensors/gradient_outside_values.nr`](../../examples/tensors/gradient_outside_values.nr) shows
each of these.

Three choices are refused:

- a collection made inside the branch or the loop, by a `@no_grad` call for example, and read after it.
  Make it before the branch;
- a slice that is part of an array the body built on one path and of a collection on the other. Read the
  elements inside each arm;
- a borrow that moves one level deeper on every iteration, as a walk down a tree does
  (`node = &node.children[0]`). A recursive function can take the walk.

### Writing in place

A store replaces a value, and the gradient of what was there before ends at the store. What was stored
gets the gradient the element has from then on.

```neuro
// A cumulative sum, each element made from the one before it.
@grad
func running_total(x: &Tensor<f64, [4]>) -> f64 {
    mut total: Tensor<f64, [4]> = Tensor::zeros()
    total[0] = x[0]
    for i in 1..4 { total[i] = total[i - 1] + x[i] }
    (&total * &total).sum()
}
```

The derivative writes in place too, so filling a tensor element by element takes time in proportion to
its size. The tensor is copied only when the reverse pass still needs its old contents, as in
`(&m * &m).sum()` followed by a store into `m`. [`examples/tensors/gradient_writes.nr`](../../examples/tensors/gradient_writes.nr) also
shows a `&mut` argument and a `for` over `&mut` elements.

Which value a `&mut` borrows may be decided while the body runs. A branch or a function can choose it, a
loop can point it at something else, and a struct, a tuple or an `Option` can hold it. A write reaches the
value it borrows at that moment, and so does the gradient.

```neuro
func larger(a: &mut f64, b: &mut f64) -> &mut f64 {
    if *a > *b { a } else { b }
}

// The larger of two loads is cut by `share`, three times over.
@grad
func evened(a: f64, b: f64, share: f64) -> f64 {
    mut first = a
    mut second = b
    for round in 0..3 {
        val load = larger(&mut first, &mut second)
        *load *= share
    }
    first + second
}
```

Three uses are refused. A `&mut` cannot move one level deeper on every iteration
(`node = &mut node.children[0]`), a `@no_grad` call takes no value that holds one, and a closure cannot
write a variable it captured. Pass the closure a `&mut` instead.
[`examples/tensors/gradient_borrows.nr`](../../examples/tensors/gradient_borrows.nr) also shows a struct that
writes into a tensor it borrows.

### Control flow in the derivative

The derivative follows the path the call takes. An `if` or a `match` sends the gradient back through the
arm that ran, and a loop sends it back through exactly the iterations that ran, last one first. What a
`break`, a `continue` or a `return` skipped gets no gradient.

### What a derivative stores

The reverse pass reads values the forward pass computed, and the derivative keeps them. The compiler
works out which ones: each function called from a `@grad` body gets a generated record of what its
reverse pass reads, and a loop keeps one such record per iteration. A loop's counter is not kept, and
neither is an element of a parameter read at it, since the reverse pass can get both again. A loop body
and a called function therefore run once in a first derivative. No operation is recorded, so this is not
a gradient tape.

The memory a loop's records take grows with the number of iterations. It is released before the call
returns. [`@checkpoint`](#less-memory-checkpoint) bounds it.

Three things still run more than once without `@checkpoint`, which changes no result but shows if they
print:

- the function given to `.map` or `.zip`, in the reverse pass;
- a `@no_grad` function that returns a borrow of anything but a tensor or a string;
- under `order: 2`, the whole body, once more for each row of each Hessian.

[`examples/tensors/gradient_recurrence.nr`](../../examples/tensors/gradient_recurrence.nr) differentiates
a recurrence of 300 steps and prints a mark from inside the loop to show that the body runs once.

### Less memory: `@checkpoint`

`@checkpoint` on a function tells every derivative that goes through it to keep no records of its body.
The derivative keeps the arguments and, for each loop, the values the loop carries, about every `√n`
iterations. The reverse pass then runs the body again one stretch at a time and drops each stretch's
records before it starts the next.

```neuro
@checkpoint
func swing(p: &Tensor<f32, [2]>, verbose: bool) -> f32 {
    mut position = 1.0f32
    mut speed = 0.0f32
    for step in 0..300 {
        val pull = -p[0] * position - p[1] * speed
        speed = speed + pull * 0.05
        position = position + speed * 0.05
        if verbose { position = position * mark(step) }
    }
    position
}
```

- **Results do not change.** The loss and the gradient are the same to the bit with and without it.
- **An iteration runs at most twice**, once forward and once in the reverse pass. That holds for nested
  loops and for loops whose count is not known ahead. A checkpointed function that calls another
  checkpointed function runs the inner one again for each level.
- **It saves the most on long loops.** On a function with no loop, only the records of its own body are
  saved. On the `@grad` function itself, only its loops are run again.
- **Side effects run again too.** A `@no_grad` function called in the body may print twice.
- **It goes on a free function or a method** and takes no arguments. Beside `@no_grad`, `@gpu`, `@kernel`
  or `@test`, or on a struct, it is a compile error. Without a derivative it does nothing.

[`examples/tensors/gradient_checkpoint.nr`](../../examples/tensors/gradient_checkpoint.nr) is the
program this function comes from.

### Where the path changes

At a point where the control flow is about to change, the derivative is the derivative of the path the
call executes there. An `if x > y` evaluated at `x == y` takes its `else` arm, so the gradient there is
the `else` arm's. A `while` whose last test only just failed gives the gradient of the iterations that
ran. Neither is an average of the two sides, and neither is an error. This matches what the program
computes: the loss at that point is the executed path's loss, and its gradient is that path's gradient.

## How the derivative is checked

A derivative is trusted only once a second, independent computation agrees with it.
[`tools/grad_differential.py`](../../tools/grad_differential.py) runs each `@grad` case on real inputs
through `grad`. It then computes central finite
differences of the compiled function at the same point, and requires the two to agree componentwise.
At a point where the path changes, a central difference would straddle both paths. Those cases compare
against finite differences of the executed path alone. A case with a `.detach()` or a `@no_grad` call
is compared against finite differences of the function with the fenced values frozen at the point.

A second derivative is compared against central finite differences of
the compiled gradient, which has itself just been checked against the loss. The harness runs as
`cargo test -p neuroc --test grad_differential`, or directly with
`python tools/grad_differential.py --neuroc target/debug/neuroc`.

## See also

- [Functions](functions.md), the function forms a `@grad` function is written in
- [Tensors](tensors.md), the tensor type, its shapes and its methods
- [Ownership and Borrowing](ownership.md), the borrows a `@grad` function's parameters take
- [Structs and Enums](structs.md), the receiver fields a `@grad` method may read
