# Automatic Differentiation

`@grad` on a function or method asks the compiler for its derivative. The derivative is generated
at compile time as ordinary code beside the annotated function. Nothing records a graph while the
program runs, and there is no gradient tape.

```neuro
@grad
func squared_error(w: &mut Tensor<f32, [2, 1]>, b: &mut Tensor<f32, [1]>, scale: f32) -> Tensor<f32, []> {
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
derivative with the same parameters. The derivative returns the loss together with a bundle holding
**one gradient per differentiated parameter**. Each gradient is an owned tensor with the parameter's
element type and shape. In the example, the gradient for `w` is a `Tensor<f32, [2, 1]>` and the
gradient for `b` is a `Tensor<f32, [1]>`.

The derivative is reverse mode. It evaluates the loss once, then walks the computation backwards
from the loss, adding each value's contribution wherever that value was used. Shapes matter here: a
`[1]` bias broadcast down four rows gets its gradient summed over those rows.

## Running the derivative: `.backward()`, `.grad()`, `.zero_grad()`

> **Planned change.** `.backward()`, `.grad()`, `.zero_grad()` and the gradient slot are planned to go
> before the neural network library lands. The planned form is `val (loss, g) = grad(f(args))`, where
> a gradient is an ordinary value you own. Code written against this section will need that change.

The derivative runs when the loss returned by a `@grad` call is asked for it. `.backward()` runs it
and moves each gradient into a slot beside the tensor it belongs to. `.grad()` reads that gradient,
and `.zero_grad()` empties the slot. A training step from
[`examples/integration/training/gradient_loss.nr`](../../examples/integration/training/gradient_loss.nr):

```neuro
        pool {
            val loss = squared_error(&mut w, &mut b, 1.0f32)
            // From the call to this line `w` and `b` stay mutably borrowed, because
            // this is where their gradients are written.
            loss.backward()
            w -= RATE * w.grad()
            b -= RATE * b.grad()
            w.zero_grad()
            b.zero_grad()
            measured = loss.item()
        }
```

The spelling follows tape-based frameworks, but there is no tape. The derivative runs where the call
ran, on the arguments that call saw. A `@grad` call whose result never meets a `.backward()` runs no
derivative.

- **`.backward()`** must be called on a `val` bound directly to a `@grad` call's result, in the same
  block as that call, and only once. Anything else is a compile error: a loss computed further
  (`(loss * 2.0).backward()`), a `mut` binding, a call result used in place, a `.backward()` inside an
  `if` arm below the call, or a second `.backward()` on the same binding. A second `@grad` call
  followed by its own `.backward()` replaces a parameter's gradient. It does not add to it.
- **Differentiated arguments stay borrowed until `.backward()`.** The gradient is written after the
  call returns, so between the call and its `.backward()` nothing may read, borrow, move, assign or
  update the argument. The `.backward()` ends those borrows, which lets the update line use `w` again.
  Each differentiated argument must be `&mut name` or a `&mut` binding passed on. A call with no
  `.backward()` borrows only for the call. When a method's `wrt:` names a field of its receiver, the
  receiver is held the same way.
- **`.grad()`** borrows the gradient. `w.grad()` is a `&Tensor<T, S>` shaped like `w`, and no copy is
  made. Reading a slot that no `.backward()` has filled, or one emptied since, panics at run time. A
  live `.grad()` borrow blocks the `.zero_grad()` or `.backward()` that would release what it points
  at.
- **`.zero_grad()`** releases the gradient and empties the slot. It needs `w` mutably, like a
  `&mut self` method.
- **A gradient belongs to its tensor.** It is released with the tensor. It is never taken from a
  `pool` arena, even when `.backward()` runs inside one, because the slot's owner outlives the block.
  A shape cast (`.reshape`, `.t()`, `.permute`, `.flatten`) consumes the tensor, and its result starts
  with no gradient. `.clone()` does not copy one.

## Signature rules

A `@grad` function:

- returns its loss as a rank-0 `Tensor<f32, []>`. A bare `f32` is `Copy` and has no gradient to carry.
  The reverse pass starts from the loss with a seed of `1.0`.
- differentiates **every** tensor parameter it takes, unless a [`wrt:`](#choosing-what-is-differentiated-wrt)
  list says otherwise. Each differentiated parameter is borrowed `&mut` and has the type
  `Tensor<f32 | f64, [...]>` with literal extents, or shape parameters of a generic function. The
  borrow is mutable because `.backward()` writes the gradient into the caller's tensor.
- takes at least one tensor parameter to differentiate. A function with none is refused.
- may take other parameters of any type, passed however it likes. They are constants and have no
  gradient.
- is a free function or a method (see [Methods](#methods)). A generic function is differentiated once
  per instance the program uses, at that instance's concrete shapes.

Breaking any of these rules is a type error at the offending parameter or return type.

## Choosing what is differentiated: `wrt:`

`@grad(wrt: [...])` lists what the derivative is taken with respect to. Everything left out is a
constant: it has no gradient, `.backward()` leaves its slot alone, and it may be passed by value or
by `&`. `@grad(wrt: [w, b])` over `(w: &mut ..., b: &mut ..., data: &Tensor<...>)` differentiates `w`
and `b` and reads `data`.

An entry is either a parameter's name or, on a method, a path from `self` to a tensor: through fields
(`self.head.w`) and array elements at a literal position (`self.heads[1]`). A path may pass only
through **exported** fields, because naming a private one would tie the annotation to a layout the
type does not promise. A method whose `wrt:` names a path must take `&mut self`. `.backward()` writes
that field's gradient slot after the call returns, and the receiver stays mutably borrowed until then.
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
    func loss(&mut self, x: &Tensor<f32, [4, 2]>, y: &Tensor<f32, [4, 1]>) -> Tensor<f32, []> {
        val hidden = x @ &self.features
        val residual = self.head.forward(&hidden) - y
        val squares = &residual * &residual
        return Tensor::scalar(squares.mean())
    }
}
```

After `loss.backward()`, `model.head.w.grad()` and `model.head.b.grad()` hold the gradients, and
`model.features` has none. Every read of a listed field, in a branch, a loop or a function or method
the body calls, adds to that field's one gradient.

A `wrt:` entry that is not a parameter, is not a tensor, is listed twice, is a tensor not borrowed
`&mut`, reaches through a private field, indexes past an array's end, or names `self` in a function
without a receiver is a type error at that entry. An empty list is a type error too.

## Methods

`@grad` on a method differentiates the method's tensor parameters under the same rules as a
function's. Without a `wrt:` path, the receiver is a **constant**: the body may read its fields, and
they steer the gradient without receiving one. A constant receiver is borrowed for the call alone.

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
    func loss(&self, w: &mut Tensor<f32, [2, 1]>, b: &mut Tensor<f32, [1]>) -> Tensor<f32, []> {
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
where an ordinary method of the same type trains it with `self.loss(&mut w, &mut b)` and
`loss.backward()`.

- The receiver is borrowed, as `&self` or `&mut self`. A method taking `self` by value is a type
  error. Differentiating the receiver's fields writes their gradients into the receiver after the call
  returns, and a consumed receiver cannot hold them.
- The body may read a field of the receiver, or of a struct parameter, through any chain of struct
  fields and literal array positions (`self.penalty.strength`, `self.heads[1]`). A number, `bool` or
  `char` is copied, a tensor is read through a borrow (`x @ &self.w`), and a struct or array field may
  be passed on or have its methods called. A string or enum field, and an array element at a run-time
  position, is refused.
- `@grad` is not yet accepted on an associated function (one without `self`), on a method of a trait
  `impl`, or on a method of a generic `impl`. A `@grad` body may call any method (see
  [Calls](#calls)).
- A method takes first derivatives only. `@grad(order: 2)` on a method is refused at `order`.

## Second derivatives: `order: 2`

`@grad(order: 2)` also asks for each differentiated parameter's second derivative. After
`.backward()`, `w.hessian()` borrows it beside `w.grad()`. For a parameter of shape `S` it is a
`&Tensor<T, S ++ S>`: a `[2]` parameter's Hessian is `[2, 2]`, a `[2, 3]` one's is `[2, 3, 2, 3]`, and
the element at `[i..., j...]` is how gradient element `i` changes along parameter element `j`.
`.grad()` still means the first derivative, so adding `order: 2` never changes what existing code
reads. `order: 1` is the default spelled out. Any other order is a type error at the value.

```neuro
@grad(order: 2)
func logistic_loss(theta: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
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

Its caller takes Newton steps, solving `H d = g` with the curvature that `.hessian()` reads:

```neuro
        pool {
            val l = logistic_loss(&mut theta)
            l.backward()
            loss = l.sum()
            val (g0, g1) = (theta.grad()[0], theta.grad()[1])
            val (a, b) = (theta.hessian()[0, 0], theta.hessian()[0, 1])
            val (c, d) = (theta.hessian()[1, 0], theta.hessian()[1, 1])
            slope = g0.abs() + g1.abs()
            // The inverse of a 2 x 2 matrix, applied to the gradient.
            val det = a * d - b * c
            val step: Tensor<f32, [2]> = [(d * g0 - b * g1) / det, (a * g1 - c * g0) / det]
            theta -= step
        }
```

Both come from [`examples/showcase/newton_fit.nr`](../../examples/showcase/newton_fit.nr). Newton's
method reaches the minimum in about a tenth of the steps gradient descent takes.

- **The Hessian has a slot of its own**, beside the gradient's, with the same rules. Reading it before
  an `order: 2` `.backward()` has filled it panics. It is released with its tensor and never taken from
  a `pool` arena. `.zero_grad()` and a shape cast empty it, and so does a first-order `.backward()`,
  which replaces the gradient. A Hessian taken at an earlier point is therefore never left behind.
- **Each parameter gets the Hessian with respect to itself.** With two differentiated parameters `w`
  and `b`, `w.hessian()` and `b.hessian()` are filled. The mixed derivatives between `w` and `b` are
  not computed.
- **The cost grows with the parameter.** The Hessian of an `n`-element parameter is built one row at a
  time, each row a derivative of the derivative. It costs about `n` times the derivative, and its
  buffer holds `n²` elements.
- Under `order: 2`, a row or another slice of a differentiated tensor taken at a position computed at
  run time (`w[i]` of a matrix in a loop, or a `for` over its rows) is refused where it is taken, in the
  `@grad` function or in any function it calls. A single element can be read at any position.

## Stopping the gradient: `.detach()` and `@no_grad`

Two fences keep a value out of the derivative, at two granularities. `t.detach()` returns `t`'s data
as a constant to the derivative, however it was computed. `@no_grad` on a free function makes every
call to it from a `@grad` body a constant. The call runs as written and its body is never
differentiated, so the body may use anything, `.max()` and method calls included.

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
func td_detached(w: &mut Tensor<f32, [2, 1]>) -> Tensor<f32, []> {
    val target = rewards() + (successors() @ w) * GAMMA
    val fixed = target.detach()
    val error = features() @ w - fixed
    val squares = &error * &error
    return Tensor::scalar(squares.mean())
}

@grad
func td_no_grad(w: &mut Tensor<f32, [2, 1]>) -> Tensor<f32, []> {
    val error = features() @ w - bootstrap(w)
    val squares = &error * &error
    return Tensor::scalar(squares.mean())
}
```

Both come from [`examples/integration/training/td_value_fit.nr`](../../examples/integration/training/td_value_fit.nr). There
the two train to the same weights bit for bit. The same loss without a fence (the residual gradient)
settles on a different line.

- **`.detach()` consumes an owned receiver and reads a borrowed one**, like a shape cast. An owned
  buffer is handed on, not shared; a borrowed one is copied. Either way the result starts with an
  empty gradient slot. Outside a `@grad` body, `.detach()` only moves or copies the tensor and forgets
  its gradient.
- **`@no_grad` takes no arguments and annotates a free function.** It cannot share a function with
  `@grad`, and it is not accepted on a method yet. Outside a derivative the function is an ordinary one.
- **A `@no_grad` call only reads its arguments.** The derivative reads them again after the call, so an
  argument taken by value is passed as a copy: a tensor or string cloned, a struct or array copied
  field by field. An argument the function borrows `&mut` is refused, and so is one taken by value that
  the derivative cannot copy: an enum, a collection, or a type with a `Drop` impl. A `@no_grad` call
  may return nothing, as a statement (`log(loss)`). Inside a branch or a loop, the derivative may run
  it more than once.
- **Both fences hold at every order.** Under `order: 2` a fenced value is a constant to the second
  derivative too. So `.hessian()` is the derivative of the gradient with the fenced values held fixed.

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
| a slice `t[1..3, ..]`, `t[(0..3).rev(), 1]` or `t[(0..6).step(2)]` at literal bounds | each element's adjoint lands where it was read from |
| `.t()`, `.permute(...)`, `.reshape(...)`, `.flatten(...)` | the adjoint put back in the receiver's shape and axis order |
| `einsum(...)` | each operand's adjoint is the contraction of the result's adjoint with the other operands |
| `as` between integer and float types | the adjoint converted back; zero through an integer |
| `.exp()`, `.log()`, `.sqrt()`, `.tanh()`, `.sin()`, `.cos()`, `.erf()`, `.abs()`, `.pow(p)`, `.clamp(lo, hi)` on a float or a float tensor | `exp(x)`, `1/x`, `1/(2·sqrt(x))`, `1 - tanh(x)²`, `cos(x)`, `-sin(x)`, `2/√π·exp(-x²)`, `sign(x)` (0 at exactly 0), `p·x^(p-1)` with the exponent not differentiated, and 1 inside `[lo, hi]`, 0 outside, with the bounds not differentiated |
| `.clone()` of a tensor | the copy's adjoint goes to the original |
| `.detach()`, and a call to a `@no_grad` function | none: the value is a constant ([Stopping the gradient](#stopping-the-gradient-detach-and-no_grad)) |
| `Tensor::zeros()`, `ones()`, `identity()`, literals | constants |
| comparisons, `&&`, `||`, `!`, and integer arithmetic | none: they decide which path runs, and carry no gradient |

The statements may be:

- `val` and `mut` bindings, assignment (`x = ...`), and compound assignment (`x += ...`) to a binding
  the body declared, to a field of one, or to an array element of one at a literal position;
- `if` and `match`, as a statement or as an expression. A `match` takes every pattern the language has,
  except that the rest of a borrowed slice (`[first, ..rest]`) cannot be bound;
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
@grad
func robust_fit(w: &mut Tensor<f32, [2, 1]>, limit: f32, sweeps: i32) -> Tensor<f32, []> {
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
func fit(w: &mut Tensor<f32, [2, 1]>) -> Tensor<f32, []> {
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

A callee may read a `&mut` parameter but not write through it, unless it is a `&mut self` method called
on a struct the body holds. It must return a value. The
reverse pass of a call runs the callee's forward computation a second time before differentiating
it, so nothing the callee computes is kept between the two passes. A call that passes a function
value gets a derivative of the callee for each function passed, the way a generic function gets one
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
A gradient lands on its parameter's device whatever the last operation was, so `w.grad()` on a device
tensor is a device tensor. A parameter on another GPU has its gradient copied there by `.backward()`.

### Function values

A call through a function value is differentiated too, when the compiler can tell which function it
calls. The derivative is built at compile time, and a function value carries no derivative at run time.
That covers a closure (its captures, borrowed or copied, enter the derivative like any other value the body reads), a
function named as a value (`val f = square`), a `>>` composition, a `|>` pipeline stage, a helper's
function-typed parameter, and the function given to `.map`, `.zip` and `.reduce`.

A function-typed parameter of the `@grad` function itself gets its function from the call that runs
`.backward()`. Each distinct function passed there gets its own derivative, the way a generic function
gets one per type argument:

```neuro
@grad
func activated_error(w: &mut Tensor<f32, [2, 1]>, activate: (f32) -> f32) -> Tensor<f32, []> {
    val x: Tensor<f32, [4, 2]> = [[1.0, 2.0], [2.0, 0.0], [0.0, 1.0], [3.0, 1.0]]
    val y: Tensor<f32, [4, 1]> = [[5.0], [2.0], [2.0], [5.0]]
    val prediction = (x @ w).map(activate)
    val residual = prediction - y
    val squares = residual.map(|r: f32| -> f32 { r * r })
    return Tensor::scalar(squares.reduce(0.0f32, |acc: f32, s: f32| -> f32 { acc + s }) * 0.25)
}
```

`activated_error(&mut w, |v: f32| -> f32 { v * gain })` and
`activated_error(&mut w, lift >> soften)` each run a derivative made for the function they pass. Both
calls come from [`examples/integration/training/activation_fit.nr`](../../examples/integration/training/activation_fit.nr).

The function passed there must be written at the call: a closure or a composition, or a local bound
to one that captures nothing. A function chosen at run time is refused. That includes a binding set by
an `if` whose arms give different functions, a function reassigned inside a branch or a loop, and a
function-typed parameter of an ordinary function passed on into a `@grad` call whose `.backward()` runs.
Write the choice as an `if` around two direct calls instead.

`.map`, `.zip` and `.reduce` are differentiated as loops over the elements, so the tensor can be any
size and can have a dynamic axis. The function may read anything a `@grad` body may: a scalar, a
tensor being differentiated (`w.map(|x| x * w[0])`), a struct holding a field listed in `wrt:`, or
another function value. What it reads gets the sum of its partials over every element. See
[`examples/tensors/gradient_traversal.nr`](../../examples/tensors/gradient_traversal.nr) and
[`examples/tensors/gradient_fold.nr`](../../examples/tensors/gradient_fold.nr).

An operator that joins a tensor with a dynamic axis to a tensor of another shape is refused when
either is being differentiated, and so is a reduction along an axis of such a tensor. A scalar
operand, a math method, `.sum()` and `.mean()` work.

Any other construct in a `@grad` body is a compile error that points at it: an assignment to a
parameter, `&mut` of a local passed to a call or walked by a `for`, a store into a tensor element, a
`Vec` or an array element at a position computed at run time, `.max()` / `.min()`, and an `einsum`
operand that repeats a letter (a diagonal, as in a trace). A branch or a loop may change numbers,
strings, tensors with literal extents, and structs, tuples, arrays and enums of them. It cannot pick
between two borrowed collections, or replace an enum with a payload that came from outside the body.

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

Three things still run more than once in a function without `@checkpoint`, which changes no result but
shows if they print:

- the function given to `.map` or `.zip`, in the reverse pass;
- a `@no_grad` function that returns a borrow of anything but a tensor or a string;
- under `order: 2`, a function called from the body, once more for each level of calls it is nested in.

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
- **Under `order: 2` it is accepted but saves no memory yet.**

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
through `.backward()` and reads every gradient back with `.grad()`. It then computes central finite
differences of the compiled function at the same point, and requires the two to agree componentwise.
At a point where the path changes, a central difference would straddle both paths. Those cases compare
against finite differences of the executed path alone. A case with a `.detach()` or a `@no_grad` call
is compared against finite differences of the function with the fenced values frozen at the point.

A second derivative is read back with `.hessian()` and compared against central finite differences of
the compiled `.grad()`, which has itself just been checked against the loss. The harness runs as
`cargo test -p neuroc --test grad_differential`, or directly with
`python tools/grad_differential.py --neuroc target/debug/neuroc`.

## See also

- [Functions](functions.md), the function forms a `@grad` function is written in
- [Tensors](tensors.md), the tensor type, its shapes and its methods
- [Ownership and Borrowing](ownership.md), the `&mut` borrows a differentiated argument holds
- [Structs and Enums](structs.md), the receiver fields a `@grad` method may read
