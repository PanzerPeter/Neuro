# Changelog

All notable changes to the Neuro programming language compiler will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/). Version numbers
track the roadmap rather than Semantic Versioning, and a breaking change can land in any release
during alpha. [CONTRIBUTING.md](CONTRIBUTING.md#project-status) says what each part of the number
means.

---

## [Unreleased]

---

## [6.17.3] - 2027-01-02

### Changed

- A `match` guard that moves a value out, or assigns the value being matched when that value owns something, is
  refused. Both freed memory twice or read it after it was freed.
- The predicate of a `.filter` in a `for` head borrows an element that is not `Copy`. An unannotated closure reads
  as before. One that wrote the owned type (`|s: string|`) now writes `&string`.

### Fixed

- `for s in v.filter(|s| ...)` over strings, structs or anything else that owns memory freed every element twice.
- A `match` guard that failed could free the value before a later arm read it, and a `?` inside one leaked. What a
  guard built to compare with was never released.
- `match value { x => ... }` and `x @ P` leaked the value they bound, and its destructor never ran.
- A `?`, `return`, `break` or `continue` in a later argument, field, element or operand leaked the values built
  beside it and skipped their destructors.
- `panic("x")` and `unreachable()` compile wherever the expected type is known, as documented: an argument, a field,
  an annotated `val`, a stored value, an index. They ended in an LLVM verifier error. Where the type cannot be known,
  such as `panic("x").len()`, the error says so.
- A program may declare its own function named `assert` or `panic` again. Every such program was refused.
- A store through a `&mut [T]` released nothing, so `xs[0] = name` lost the string it replaced.
- `xs[i] = v` through a slice and `*p = v` evaluate `v` first, as every other store does.
- `P { a: x, ..make() }` lost the `a` that `make()` returned.
- A struct, tuple or tensor that an `if`, `match` or `loop` builds for one reader, as in
  `(if c { a() } else { b() }).name.len()`, is released, and its destructor runs.

---

## [6.17.2] - 2027-01-02

### Changed

- Some programs that compiled before are refused, because a borrow in them outlived its value or overlapped a
  `&mut`. The entries below name each form.

### Fixed

- A borrow of an element of a local (`&a[0]`, `&p.items[0]`, `&t.0`) could be returned, or stored through a `&mut`
  parameter. The caller then read freed memory. It is refused, as a borrow of a field already was.
- `r = r.next()`, `r = f(r)` and `h = H { r: h.r }` forgot what `r` borrowed, so the value could be moved or
  returned from under it.
- A reference returned by a closure that borrows a local (`val g = || &k.items[0]`, then `g()`) could leave the
  function.
- A name bound by `match`, `if val`, `while val` or `val ... else` out of a method's result did not hold the
  receiver's borrow: after `val Option::Some(x) = m.get(k) else { ... }`, `m.insert(..)` was accepted while `x` lived.
- Reading a collection or a string through a borrow that a temporary holds, such as `pair(&d).0.items.len()`, freed
  it twice.
- A newtype over a reference (`newtype R = &Node`) crashed when a field was read through `.0`, and a `&mut self`
  method of a newtype crashed when the newtype was reached through a borrow in a struct field.
- Chained calls of `&mut self` methods compile: `list.push(a).push(b)` where each returns `&mut` its receiver.
- A borrow of a part reached through a reference may be returned through a local name: `val m = node`, then
  `&m.left`, `m.items.slice(0..2)`, or `cur = &cur.children[0]` in a loop.
- `p.mix(&mut p.a)` with `p: &mut P` is refused, as it is when `p` is the struct itself (BUG-194).
- A borrow of a type named like a type parameter, such as `struct T`, fits an `Option` (BUG-195).

---

## [6.17.1] - 2027-01-02

### Changed

- In a `&self` or `&mut self` method, `self` no longer stands in for the value where one is expected. `take(self)`,
  `val p: P = self` and `self == other` with an owned `other` compiled before, and are now type errors, as they are
  for any other reference. Write `*self` to copy a `Copy` receiver, and compare against a borrow.

### Fixed

- `self` in a `&self` or `&mut self` method is the borrow the receiver is declared as, wherever it is written: returned,
  bound, stored in a struct, a tuple or an array, or passed to a generic function. Returning it was a type error, and
  `val d = self` freed the receiver twice when it owned memory (BUG-181).
- Moving an owning value out of a borrow that no variable holds is refused: `*&d`, `*view(&d)`, `view(&d).items`.
  The value was freed twice.
- Reading a field of a borrow that a call returned, such as `view(&d).items.len()`, no longer frees the field.
- A store into a field of a returned `&mut` compiles: `pick(&mut d).n = 4`.

---

## [6.17.0] - 2027-01-02

### Changed

- A `@grad` body that picks one of several tensors it was given no longer copies the one it picks. 1000 gradients
  of a loss that chooses between two 4 MB tensors and reads one row took 1.3 seconds and now take 2
  milliseconds. Keeping the best of 1000 rows in a loop, with a tensor of 4096 numbers in each, went from
  2.6 seconds to 14 milliseconds.
- A `@no_grad` call that returns a borrow of a struct, an array, a collection or a slice runs once in a
  derivative. It ran a second time in the reverse pass, and so did a `@no_grad` method returning a borrowed
  tensor.

### Fixed

- A `@no_grad` call given a struct the `@grad` body had put together, for example one carried through a loop,
  could return a borrow of memory already freed. The gradient was then wrong, or the program crashed.

---

## [6.16.1] - 2027-01-02

### Changed

- The compiler's production files over 1000 lines are split into child modules by concern, and their inline
  test modules moved to files beside them. Nothing a program does changes: every example and benchmark
  compiles to the same LLVM IR, byte for byte. `semantic-analysis/src/errors.rs` stays whole, because it is
  one enum.

---

## [6.16.0] - 2027-01-02

### Added

- A `@grad` body may decide at run time which value a `&mut` borrows: `if c { &mut a } else { &mut b }`,
  `r = &mut b` later or in a loop, or a function that returns one. A struct, a tuple, an array or an `Option`
  may hold a `&mut`, and writes through it are differentiated.
- A `&mut` still reaches its value after a later binding took that value's name.

### Changed

- The gradient of a loop that stores into a tensor under an `if` or a `match` takes time in proportion to the
  number of stores. It copied the tensor on every iteration: 80,000 stores into one of two tensors took 12
  seconds and now take 3 milliseconds.

---

## [6.15.0] - 2027-01-01

### Added

- A branch or a loop in a `@grad` body may choose which collection, slice or struct the rest of the body
  reads: `val xs = if small { &a } else { &b }`, or `best = row` in a loop. A collection is
  borrowed again and not copied.
- An enum with a payload that came from outside the body can be carried through a loop or a branch and
  replaced there. A payload that owns its value (a tensor, a `Vec`, a string) can be matched out of it.
- `[first, ..rest]` binds the rest of a borrowed slice in a `@grad` body, and a loop may shorten a slice.
- `.slice(..)` and `.iter().rev()` work on an array whose elements the derivative depends on, a struct's
  array with tensors listed in `wrt:` included.

---

## [6.14.0] - 2027-01-01

### Added

- A `@grad` body, and every function it calls, may change its values through `&mut`: `f(&mut t)`,
  `for x in &mut xs`, `for x in &mut it` and `val r = &mut xs[i]`.
- It may store an element at a position known only at run time, into an array, a tensor or a `Vec` of
  numbers. The derivative writes in place, so filling a tensor in a loop takes linear time.
- `val [a, b] = xs` works in a `@grad` body when `xs` is a name.
- `benchmarks/programs/grad_store`: gradients through a filter that fills its output element by element,
  beside C++.

---

## [6.13.0] - 2027-01-01

### Added

- `@checkpoint` saves memory under `@grad(order: 2)`. The second derivative of a loop of 20,000 steps over
  512 numbers peaks at 12 MB, where it took 1 GB.
- `@grad(order: 2)` accepts a constant tensor whose shape is known only at run time.
- `benchmarks/programs/grad_hessian`: the Hessian of a 2000-step recurrence, beside C++ and PyTorch.

### Changed

- A second derivative runs a called function's forward computation once per row of the Hessian, however
  deep the call is nested. It ran again for every level of calls, and a recursive function for every step
  of its recursion. The new benchmark runs 1.7 times faster. Without `@checkpoint`, the 20,000-step loop
  above peaks at 425 MB, down from 1 GB.

---

## [6.12.0] - 2026-12-31

### Added

- A `@grad` body can pick elements out of a tensor: `.max()` and `.min()`, whole or along an axis,
  `.sort`, `.topk`, `.gather`, `.select` with a mask, `.split_at`, and an `einsum` diagonal such as a
  trace. At a tie the gradient goes to the first of the equal elements.
- It can also use `Tensor::concat`, `Tensor::stack`, `.cast` between `f32`, `f64` and integers, tensor
  comparisons, `.argmax`, `.argsort`, and random tensors, which are drawn once and are constants.
- `@grad(order: 2)` takes a slice at a position computed at run time, a `for` over the rows of a matrix,
  and `.clamp` on a tensor.

### Changed

- The gradient of a slice is added in place, where each slice used to build a zero tensor of the whole
  matrix. A loss reading the 2000 rows of a `[2000, 64]` matrix one by one has its gradient about 30
  times faster.

---

## [6.11.0] - 2026-12-31

### Added

- `@grad` goes on every kind of method: an associated function, a method in a trait `impl` or a generic
  `impl`, one with generic parameters of its own, and methods of enums and newtypes. Each generic instance
  gets its own derivative, and a signature can name its gradient: `Linear::loss::Grad<I, O, B>`.
- `@grad(order: 2)` works on methods, for parameters and for `wrt:` fields.
- `@no_grad` goes on methods and associated functions. A `@no_grad` call in a `@grad` body can take an
  enum, a `Vec`, a map, a `StringBuilder`, or a type with a `Drop` and a `Clone` by value; the derivative
  passes a copy.
- A `@grad` body can read `.0` of a newtype that comes from outside it.

### Fixed

- In a program with a `@grad` function of several gradients, a closure that moved a captured `string` or
  `Vec` freed it twice, and a closure calling another captured closure could be refused inside a `@grad`
  body.
- A generic method of a generic type could not return a struct sized by both sets of parameters: a correct
  call failed with "turbofish argument has the wrong kind".
- `Net::zeros::<2, 3>()` was refused on a type whose parameters are tensor extents.

---

## [6.10.0] - 2026-12-31

### Added

- `grad(...)` around a call to a `@grad` function returns the loss and its gradient:
  `val (loss, g) = grad(squared_error(&w, &b))`. The gradient of one parameter has that parameter's type.
  Several parameters give a struct with a field for each, `g.w` and `g.b`.
- The struct has a name a signature can use: `squared_error::Grad`, `Model::loss::Grad` for a method,
  `loss::Grad<3>` for an instance of a generic function.
- A `@grad` function may return an `f32` or `f64`, and may differentiate number parameters. It may take
  its parameters by `&` or by value.
- `@grad(order: 2)` returns the Hessian as a third element: `val (loss, g, h) = grad(f(&w))`.
- `grad` works wherever an expression does: in a condition, as an argument, in a closure or in generic
  code. Gradients are ordinary values, so micro-batches accumulate with `acc += grad(loss(&w, &x)).1`.
- A closure that captures values can be bound to a `val` and passed to a `@grad` function, and a `@grad`
  method may take a function parameter.

### Changed

- **Breaking:** without `wrt:`, a `@grad` function also differentiates its number parameters. List the
  parameters in `wrt:` to leave a rate or a scale out.
- **Breaking:** a `@grad` function takes no `&mut` parameter and no `&mut self`. Pass what it
  differentiates with `&`.

### Removed

- **Breaking:** `.backward()`, `.grad()`, `.zero_grad()` and `.hessian()`. Each is an error that says what
  to write instead. `val l = loss(&mut w)`, `l.backward()` and `w.grad()` become
  `val (l, g) = grad(loss(&w))`, and there is nothing to clear between steps.

### Fixed

- A `move` closure owning a string, a `Vec` or a tensor was freed twice when it was written as the argument
  of a `@grad` call.
- Passing a closure that borrows a struct or a string to a `@grad` function failed with an LLVM error.

---

## [6.9.1] - 2026-12-26

### Added

- The VS Code extension checks open files again when `neuroc` is replaced, and each diagnostic names the
  compiler version it came from. An error from an outdated compiler used to stay in the editor after an
  upgrade.

### Fixed

- The VS Code extension reported a module error in a directory module's file that imports from the
  program's root, and hid an error with no source location when the same check printed a warning.

---

## [6.9.0] - 2026-12-26

### Added

- `.reduce` in a `@grad` body works on a tensor of any size, dynamic axes included. It used to be refused
  above 1024 elements.
- The function given to `.map` or `.zip` in a `@grad` body may read a tensor being differentiated
  (`w.map(|x| x * w[0])`), a struct holding a `wrt:` field, or another function value, at any size.
- `@grad(order: 2)` accepts an element read at a position computed at run time, such as `w[i]` in a loop.
- A `grad_traversal` benchmark: gradients through all three traversals over a million elements, against
  C++ and PyTorch.

### Changed

- The reverse pass of a `.map` or `.zip` calls the function's derivative once per element, however many
  differentiated values it reads. It used to make one pass over the tensor for each of them.
- Reading an element of a differentiated tensor in a loop adds one number per read to its gradient
  instead of building a tensor of the parameter's size.
- A loop in a derivative no longer stores its counter, or an element of a parameter read at it.
- A loop reading or writing tensor elements loads each tensor's data pointer and device once instead of
  on every iteration.

---

## [6.8.0] - 2026-12-26

### Added

- `@checkpoint` on a function or a method makes a derivative through it use less memory, for one more
  run of its body. A loop of `n` iterations holds its state about every `√n` of them instead of a record
  for each, nested loops included, and no iteration runs more than twice. The loss and the gradient are
  the same to the bit. A loop of 400,000 iterations over a 64-element state peaks at 11 MB instead of
  175 MB. Under `order: 2` the attribute is accepted and saves nothing yet.
- A `grad_checkpoint` benchmark: the gradient of a 20,000-step recurrence with checkpoints, against C++
  and PyTorch.

---

## [6.7.0] - 2026-12-26

### Added

- `.step(n)` in a `@grad` body takes any stride, a parameter or a `const` included. One that is not
  positive panics, as it does outside a `@grad` body.
- A `grad_loop` benchmark: the gradient of a recurrence, against C++ and PyTorch.

### Changed

- A derivative stores the values its reverse pass reads instead of computing them again. A loop body used
  to run about `n²/2` extra times for `n` iterations, and a called function once more per level of nesting.
  Both now run once. The `grad_loop` benchmark went from 10.9 s to 0.39 s, against 0.47 s for
  `clang++ -O3`. The records of a loop take memory that grows with its iterations and is released before
  the call returns.
- Under `order: 2`, a call with several differentiated inputs runs one reverse pass instead of one per
  input. A called function still runs again once per level of nesting there.
- A function that returns a tuple of numbers or tensors gets a derivative of its own when a `@grad` body
  calls it, instead of being copied into the caller.

---

## [6.6.0] - 2026-12-23

### Added

- Every control-flow form works in a `@grad` body and in the functions it calls: `match`, `val ... else`,
  `if val`, `while val`, `??`, `?`, `loop` with or without a `break` value, `break` and `continue` with
  labels, and `return` anywhere. `panic`, `unreachable` and `assert` work there too.
- `for` in a `@grad` body walks arrays, slices, `Vec`s, maps, tensors and iterators, adapters included.
  A gradient goes back to the element, the row or the listed layer it came from, so
  `for layer in &self.layers` trains every layer that `wrt:` names.
- A `@grad` body may build tuples, arrays, enums, strings and integer tensors, use `..base` in a struct
  literal, assign to a field, call `&mut self` methods on a local struct, and change any of these in a
  branch or a loop.
- A slice of a tensor, or an element of an array, at a position computed at run time is differentiated.
  Under `order: 2` such a read of a differentiated tensor is still refused.

### Fixed

- Two bindings that held the same value before a loop in a `@grad` body and parted inside it
  (`x = y`, then `y = y * 2.0`) shared one value, so both the loss and the gradient were wrong.

---

## [6.5.4] - 2026-12-23

### Changed

- The roadmap in the README runs interop and deployment (Python modules, `extern func`) as Phase 7,
  before parallelism and multi-GPU training, now Phase 8.

### Fixed

- The README and the CLI guide no longer imply that `@gpu` has run on AMD hardware. AMD kernels
  compile and link, and no AMD GPU has run one yet.
- A program that asks for more memory than the system grants panics with the byte count
  (`panic: out of memory: the system refused 1600000000000000 bytes`) instead of writing through a
  null pointer. This covers tensors, collections, strings, closures, `pool` blocks and the scratch
  memory of a sort. A GPU that refuses a request is reported the same way, by number (BUG-190).
- `Vec::with_capacity(n)` panics with `capacity overflows` when the byte count of `n` elements does
  not fit in 64 bits. The count used to wrap, and the program then wrote past a small buffer
  (BUG-190).

---

## [6.5.3] - 2026-12-23

### Changed

- The test suite on nightly Rust and the CodeQL scan run weekly instead of on every push. A
  nightly failure now fails its run.
- CI's Rust cache keeps every dependency again. The pinned cache action predated Cargo's current
  build directory layout and dropped most crates with a hyphen in their name.
- The Windows toolchain job looks its cached LLVM up instead of downloading it.

### Fixed

- The benchmark regression check compared against budgets about a hundred times the measured
  times, so it could not fail. The budgets now sit just above what the runners measure.
- End-to-end tests read exit codes and standard output the same way on every OS, so a program
  returning more than 255 or printing a line no longer fails on Windows alone.

---

## [6.5.2] - 2026-12-23

### Changed

- Every crate's `CONTEXT.md` is cut to what its source cannot say: invariants another slice relies
  on, orderings that break silently, traps, and designs whose obvious alternative was ruled out.
  Field lists, function walk-throughs, restated language rules and bug history are gone.

---

## [6.5.1] - 2026-12-22

### Fixed

- A `@grad` function could silently return a wrong loss and a zero gradient when a loop's
  condition is a block that writes a variable and the code after the loop reads it. Other loops of
  this kind, and a `loop` that writes or declares something before its `if !(...) { break }`,
  failed to compile with an internal `undefined variable` error.
- `.map` and `.zip` in a `@grad` body silently dropped part of the gradient when the closure
  captured a struct holding a field listed in `wrt:`. That part now reaches the field.
- A `.map` or `.zip` closure that captures a struct or array field in a `@grad` body no longer
  fails with an internal `undefined variable` error.
- A `@no_grad` function given to `.map`, `.zip` or `.reduce` is now a constant, as a call to one
  is. `.reduce` added its gradient to the result, and all three refused a body the derivative does
  not support.
- A copy of a parameter or field (`mut cur = x.clone()`) can be reassigned in a branch or a loop of
  a `@grad` body.
- A `@grad` body can borrow a temporary in a call (`f(&(x * 2.0))`).
- `.zip`, `.select`, `.gather`, `Tensor::concat` and `einsum` accept a borrowed temporary
  (`x.zip(&(&x * 2.0), f)`), as every other call does.

---

## [6.5.0] - 2026-12-22

### Added

- A `@grad` function can now call methods and associated functions (`self.layer.forward(x)`,
  `m.score(&x)`, `Layer::init(x)`). Each is differentiated through like a plain function, and the
  `wrt:` fields a called method reads still get their gradients.
- A `@grad` function can build structs, read their fields, pass them to functions and methods,
  and get them back from helpers. The gradient of a tensor stored in such a struct flows back to
  whatever it was computed from.
- A tensor field can be borrowed in a `@grad` body (`x @ &self.w`). Field reads no longer copy the
  tensor in the derivative.
- A `@no_grad` call in a `@grad` function can take a struct, an array or a string by value, and can
  return nothing when written as a statement.
- `@grad(order: 2)` accepts a parameter of any type taken by value, a struct included.
- See [`examples/tensors/gradient_methods.nr`](examples/tensors/gradient_methods.nr).

---

## [6.4.0] - 2026-12-21

### Added

- `.map` and `.zip` in a `@grad` function are now differentiated as traversals of their own:
  the reverse pass runs the function's derivative once per element instead of copying one call
  per element into the derivative. A traversal can now be any size (the old limit was 1024
  elements), a scalar the function captures gets the sum of its partials over every element, and
  `@grad(order: 2)` differentiates through it. `.reduce` and a function that reads a tensor being
  differentiated keep the old unrolled form and its limit. See
  [`examples/tensors/gradient_traversal.nr`](examples/tensors/gradient_traversal.nr).

---

## [6.3.0] - 2026-12-19

### Added

- Every call in a `@grad(order: 2)` function now goes through one derivative per callee, as calls
  at the first order already do. Recursive and mutually recursive helpers, and helpers that take a
  function value, are differentiated twice, so `.hessian()` works through recursion. Before, each
  call was copied into the derivative and a recursive call was refused. An element read at a
  position known only at run time inside a called function is refused at the read, as it is in the
  `@grad` function itself. See
  [`examples/tensors/hessian_recursion.nr`](examples/tensors/hessian_recursion.nr).

---

## [6.2.0] - 2026-12-19

### Added

- A call in a `@grad` body that passes a function value, such as `apply(square, x)` or
  `apply(|v| v * k, x)`, now goes through one derivative of the callee for each function passed,
  shared by every call passing the same function. Recursion through such a helper differentiates,
  a passed closure's captured values get their gradients, and a function value handed on to
  another helper keeps its target. Before, the callee was copied in at each call and a recursive
  call reached that way was refused. Calls in an `order: 2` function are still copied in.
  [`examples/tensors/gradient_function_value.nr`](examples/tensors/gradient_function_value.nr)
  shows it.

---

## [6.1.0] - 2026-12-18

### Added

- A `@grad` body may call a recursive function, or functions that call each other, and the
  derivative goes through the recursion. Each callee now gets one derivative of its own, shared by
  every call with the same argument types, instead of a copy at each call site, so a helper called
  from many places adds its derivative once. The reverse pass of a call replays the callee's forward
  computation before differentiating it. A call passing a function value, and every call in an
  `order: 2` function, is still copied in where it is written.
- A closure in a `@grad` body may read a capture it borrows implicitly, as in
  `|| scale.mean()` or `|| (w * scale.clone()).mean()`. It was refused as "a borrow of anything but
  a binding".
- `examples/tensors/gradient_recursion.nr` fits a quadratic evaluated by recursive Horner steps, and
  `examples/integration/training/smoothing_fit.nr` fits a forecaster through a recursive smoothing
  helper and a mutually recursive weight pair.

---

## [6.0.1] - 2026-12-17

### Changed

- CI runs the test suite with `cargo-nextest`, one process per test across every core. The suite
  is dominated by tests that compile and link a program each, so this shortens the slowest leg.
  Doctests still run under `cargo test --doc`.

### Fixed

- The Windows and macOS builds compile without warnings. GPU test helpers used only by Linux or
  Unix tests no longer show as dead code there, and `mlir-backend` drops an import only its Unix
  path needed.

---

## [6.0.0] - 2026-12-17

Phase 5, language and backend completion, is complete. MLIR is the only tensor backend, and the
language has what a library written in Neuro needs: generic methods, closure capture modes,
references in structs, tensors generic over their element type, named dynamic extents, complete
patterns, impls for one instance or a subset of a generic type, operator traits as bounds, and
`@kernel` bodies that run ordinary per-element code. A standard library written in Neuro reads
and writes files and `.safetensors`, `@test` runs a file's tests, and each release ships a
prebuilt Linux compiler. Phase 6, the neural network library, is next.

### Fixed

- A `@gpu` function whose result has a dynamic axis (`-> Tensor<f32, [?, 3]>`) stopped with an
  internal compiler error. The result is now sized from the parameter its final expression walks
  each dynamic axis with, directly or through the `val` it returns. A final expression that does
  not show where an axis comes from is a compile error at the function (BUG-182).
- `.backward()` on the loss of a `@grad` method called by path, `Obj::loss(&o, &mut w)`, was
  refused as not bound to a `@grad` call. It now runs the same derivative as `o.loss(&mut w)`,
  including the gradients a `wrt:` path writes through the receiver (BUG-180).

### Documentation

- The tensor reference no longer says compound assignment and `.map` / `.zip` / `.reduce` on a
  GPU tensor with a dynamic axis panic: they run on the host, after copying the tensor there.
- The Quick Roadmap marks Phase 5 complete and Phase 6 in progress.

## [5.84.1] - 2026-12-17

### Fixed

- `m += &make()` through a `*Assign` impl read freed memory: the temporary was released before
  the call ran, which gave an overflow panic at `-O 0` and a wrong value at `-O 2`. The method
  form `m.add_assign(&make())` was already right. The temporary now lives until the call returns.
- With two impls of one operator trait (`impl Add for M` beside `impl Add<&M> for M`), a borrowed
  temporary as the right operand (`a + &make()`, `a.add(&make())`, `a += &make()`) was refused as
  "`&` requires a place". With one impl it was accepted. It is now accepted in both cases.
- On Windows, a program with a tensor operation outlined to follow its operands failed to link
  (`dlopen` and `dlsym` unresolved): the host fallback for device operands brought in the GPU
  runtime there too. Windows builds no longer emit that fallback, since no tensor reaches a GPU
  on Windows.

## [5.84.0] - 2026-12-17

### Added

- A `@kernel` body is now ordinary per-element code. It calls free functions, methods,
  associated and generic functions and closures as device functions, each compiled into the
  calling thread's code with no call or stack frame. It keeps structs, tuples, arrays, enums and
  `f16` / `bf16` values in locals, and runs `match` on any of them, `val ... else`, `for` over an
  array, a `partition` slice or `.enumerate()`, and the checked and conversion methods. A
  recursive call is a compile error at the call, since a GPU thread's stack is too small for it.
- A kernel body may pass its `KernelOut` output to another `@kernel` function (`advance(start,
  out)`), which runs in the caller's threads and writes the caller's elements.
- `thread_id` and `block_id` read whole are `(u64, u64, u64)` values: a `mut` local, an `if`
  choosing between them and a tuple all work, and `.x` / `.y` / `.z` read them.
- A `partition` slice can be walked with `for`, narrowed with `.slice(a..b)`, bound to a local
  and passed to a device function.
- A whole-tensor operation inside a kernel body now names the rule it breaks: "a whole-tensor
  operation (every thread would run all of it)".
- `.map`, `.zip` and `.reduce` on a device tensor run on the GPU for a function passed by name,
  a closure that calls other functions, and a closure capturing a tensor or a struct, tuple or
  array of scalars.
- A `@gpu` body may compute with rank-0 tensors, each such operation launching one GPU thread,
  and may `.reshape` or `.flatten` a static shape into any grouping of its elements.
- New examples `tensors/kernel_device_functions.nr` and `integration/gpu/particle_box.nr`.

### Fixed

- A `.map`, `.zip` or `.reduce` on a device tensor whose function comes through a local no longer
  panics (BUG-173). It copies the tensor to the host, runs there and puts the result back on the
  tensor's GPU, and the compiler warns that the traversal runs on the host.
- A closure handed to a tensor traversal in a program that moves tensors to a GPU is released
  after the call instead of leaking.

## [5.83.0] - 2026-12-16

### Changed

- In a debug build, an integer tensor expression that the compiler fuses into one loop now runs
  each overflow and zero-divisor check once. Before, a fused operation's checks also ran again in
  a loop of their own. Failures report the same message at the same operator as before.
- A body's failure key sizes itself to the body's check count, so an integer tensor body can
  carry any number of checks.
- New integration example `integration/tensors/stock_ledger.nr`.

### Fixed

- A chain of checked integer tensor operations no longer carries a check per pair of operations
  (BUG-165): a 1000-term sum compiles in about 3 seconds at `-O0`, where 500 terms used to run
  out of memory.
- A tensor expression with more than 4095 checks compiles and runs instead of failing as an
  internal error (BUG-166).
- A body with exactly 4095 checks no longer reads its untouched status word as a failure of its
  last check.


## [5.82.1] - 2026-12-14

### Fixed

- `ownership/temporary_destructors.nr` returned an unreduced total (533) against an
  expected 21, which Windows saw because it keeps the full i32 exit code. The example
  now returns `total % 256`.
- Removed two internal spec markers from `temporary_and_enum_destructors.rs` comments.

## [5.82.0] - 2026-12-14

### Added

- An enum may implement `Drop`. Its `drop` runs once per value, before the active variant's
  payload is released, for a binding, a temporary, a by-value argument, a struct field and a
  collection element alike. An enum with a `Drop` impl moves even when every payload is `Copy`,
  and a pattern may not bind an owner out of one. Inside a `pool`, a `Drop`-only enum is refused
  and a `PoolAware` one is swept like a struct. Example: `examples/ownership/temporary_destructors.nr`.
- Inside a `pool`, a `PoolAware` temporary the block only reads joins the release list:
  `peek(&Handle { id: 1 })`, `Handle { id: 2 }.id`, a `&self` call on one and a discarded
  `Handle { id: 3 }` statement each call `register_with_pool` and are released by the block's
  sweep in construction order, beside its bindings. A temporary passed by value belongs to its
  callee, as a moved binding does.

### Changed

- Moving an owning field out of a temporary whose type implements `Drop` is a compile error, as it
  already was for a named value: `take(make().items)` and `val v = make().items` are refused.
  Borrow or clone the field (`make().items.clone()`).

### Fixed

- A field read off a temporary whose type implements `Drop` (`make().v.len()`, `&make().v`,
  `make().t.sum()`) skipped the destructor and leaked every field the reader did not take
  (BUG-170). The temporary now lives to the end of its statement, where its destructor and then
  its fields are released.

## [5.81.3] - 2026-12-12

### Fixed

- `a_rev_head_consumes_its_vec_and_releases_what_it_leaves` returned an
  unreduced sum, so Windows (no 8-bit exit truncation) saw 375 against 119.
  The test program now returns `total % 256`.

## [5.81.2] - 2026-12-12

### Fixed

- An `f32` contraction built for a CPU without FMA (`--target-cpu generic` on x86-64) called the
  C library's `fmaf` once per step and lost its vectorization, so `matmul` took 73 ms (BUG-189).
  Each step is now an exact inline form: the product in `f64`, the sum rounded to odd, one final
  rounding to `f32`. The bits are still the fused ones, checked against the hardware instruction
  on 400 million inputs, and the step vectorizes on SSE2. An `f64` step still calls the library.

### Changed

- The benchmark harness builds Neuro, C++ and Rust for `x86-64-v3`, the CPU `neuroc` targets by
  default, instead of the generic one, and builds C++ with `-ffp-contract=off`. The `matmul` row
  is 2.8 ms against 3.0 ms for C++ and 3.1 ms for Rust.

## [5.81.1] - 2026-12-12

### Fixed

- An `f32` `@gpu` matrix product ran about seven times slower than at v5.67 (BUG-188). The register
  block reads the left operand down a column, a one-dimensional strided transfer that the vector
  lowering turned into a loop filling a vector through a dynamic index, which lives in local
  memory. The GPU pipeline now unrolls every transfer to scalars, so the block stays in registers
  and a `[4096, 4096]` product is back to about 32 ms. A test pins that the kernel has no local
  depot.

## [5.81.0] - 2026-12-12

### Added

- A string literal inside an interpolation hole opens a string of its own, to any depth:
  `"{if ok { "yes" } else { "no" }}"` and `"{names.get("ann") ?? 0}"` work in ordinary and block
  strings. An ordinary literal and its holes still end on their line. The editor grammar highlights
  the nested string.
- `.step(n)` on any iterator value returns `StepBy<I, A>`, the first element and then every `n`th:
  `v.iter().step(2)`, `words.chars().step(3)`. `n` is a `u64`; a constant below one is a compile
  error and a zero computed at run time panics at the call.
- `v.iter().rev()` walks an array, slice or `Vec` from the last element, returning an `Iter<T>` that
  walks what is left from the other end. `for x in v.rev()` over an array or `Vec` held by value
  walks from the end and consumes it as `for x in v` does, releasing what a `break` leaves.
- A method the compiler supplies can be the first stage of `>>`: `readings.get >> first_or_zero`,
  `n.wrapping_add >> double`, `x.pow >> round`, and a derived `eq` or comparison.
- An array literal of borrows coerces to an array of trait objects: `val shapes: [&dyn Shape; 2] =
  [&square, &rect]`, and the same literal passed to a `[&dyn Shape; 2]` parameter.
  Example: `examples/control_flow/reverse_and_step.nr`.
- Benchmark `reverse_walk`: a `Vec` swept from the end with `.iter().rev()` against C++ reverse
  iterators.

### Changed

- Assigning to a `const` reports ``cannot assign to 'N': it is a constant``, with a hint to use a
  `mut` binding, instead of calling `N` an undefined variable.
- `.rev()` and `.step(n)` on a receiver that has neither name the `.iter()` spellings alongside the
  range ones.

### Fixed

- A slice taken from a reference (`xs.slice(1..n)` with `xs: &[T]` a local copy of a parameter, or a
  reference field of a by-value struct) was refused when returned, as if it borrowed the local
  holding the reference. It now borrows what the reference points at.

## [5.80.0] - 2026-12-11

### Added

- An operator trait in a bound gives a generic body its operator: `func sum<T: Add<Output = T>>(a:
  T, b: T) -> T { a + b }` adds `i32`s, `f64`s and a user type with its own `impl Add`, and
  `T: Neg<Output = T>`, `T: AddAssign` and the bitwise traits give `-a`, `x += y` and `a & b`. Every
  number implements the arithmetic and `*Assign` traits, every integer the bitwise ones, and an
  `i32` instance still traps on overflow. A type parameter named only in `Output` (`T: Sub<Output =
  U>`) is inferred from the argument.
- A shared reference meets `Debug`, `PartialEq`, `Comparable` and `Hashable` whenever its referent
  does, acting on the referent: `same(&a, &b)` under `T: PartialEq` compares the structs, `{x:?}`
  prints one, and a `&S` can key a `HashMap`. `@derive` works on structs with `&S` fields. A `&mut S`
  still meets none of them.
- A `&dyn Sub` coerces to a `&dyn Super` (and `&mut dyn` likewise) at any depth of the supertrait
  chain, in arguments, annotated bindings and returns. Each vtable stores its supertraits' tables, so
  the upcast is one load.
- `dyn Trait<Assoc = T>`: a trait with associated types can be a trait object once each one is
  bound, as `&mut dyn Iterator<Item = u32>`; calls through it take and return the bound types. A
  bare `dyn Trait` that leaves one unbound is an error.
  Example: `examples/types/bounds_and_objects.nr`.

### Fixed

- A by-value `for` over an array or `Vec` of references bound each element's slot address instead
  of the reference, so `x.a` read the reference's bytes as the struct.

## [5.79.0] - 2026-12-11

### Added

- Named arguments on a method call bind by the receiver's type, so two types may declare one
  method name with different parameter names: `rect.area(pad: 1, scale: 2)` and
  `tile.area(pad: 1, scale: 2)` each reach their own type's parameters, and a call through a
  bound `T: Trait` or a `dyn Trait` uses the trait's. Before, such a named call was rejected.
  Example: `examples/basics/named_method_arguments.nr`.

### Changed

- A method whose parameter is declared with a required external label must be called with that
  label, the prelude's method names included. A positional call to one used to slip through when
  a prelude method shared its name.

### Fixed

- A named method call runs its receiver first, then its arguments in the order they are written:
  `mk().m(second: b(), first: a())` runs `mk`, `b`, `a` (it ran `a` before `b`), and
  `items[i].m(...)` checks `i` against the bounds before any argument runs.
- CI: the Linux job drops the Microsoft apt source before `apt-get update`, which failed on its
  403 answer; a Windows test compared stdout without normalizing CRLF line endings.

## [5.78.0] - 2026-12-11

### Added

- A method call on a type that implements one operator trait several times picks the impl by its
  argument's type, as the operator does: with `impl Add for M` beside `impl Add<&M> for M`,
  `a.add(&b)` and `a.add(b)` both work, and so do `h.add_assign(4)` and `h.eq(&n)` beside their
  other impls. Before, the method call reached only the first impl and failed with
  `expected M, found &M`. Example: `examples/operators/operator_overloading.nr`.

### Fixed

- A generic method in the second impl of an operator trait is reported under its own name
  (`add`), not the internal `add#2`.

## [5.77.0] - 2026-12-11

### Added

- Methods may return `impl Trait` wherever a function can. A method of a generic `impl`, or one
  with type parameters of its own, returns the type its body produces at each instance. A trait's
  method may declare `-> impl Shape`: each impl writes the same return and its body picks its own
  type, a call on a concrete receiver sees that type, and a call through a bound `T: Factory` sees
  a value that meets only the named trait. Such a trait cannot be used as `dyn`. Examples:
  `examples/types/dispatch.nr`, `examples/integration/traits_generics/shape_factories.nr`.

## [5.76.0] - 2026-12-11

### Added

- An `impl` for a generic type may name one instance (`impl Describe for Pair<i32, f64>`), a
  subset of its instances (`impl<T> Pair<T, T>`), or the type's parameters under other names and
  in another order (`impl<R, L> Pair<L, R>`). The body is checked with those arguments in place
  of the declaration's parameters, and only the instances they match get the impl's methods and
  trait. Two impls an instance could match may not both supply a method or the same marker trait:
  the second is refused with a new overlapping-impls error. This replaces the error that refused
  every impl not written as `impl<T> W<T>`. Example: `examples/structs/impl_coverage.nr`.

## [5.75.3] - 2026-12-10

### Fixed

- The generic-impl operator test no longer depends on 8-bit exit-code truncation, which made it
  fail on Windows where the full 32-bit code comes back.

## [5.75.2] - 2026-12-10

### Changed

- The VS Code extension moved from `neuro-language-support/` to `neuro-language-toolkit/` and is listed as
  **Neuro Language Toolkit** (id `NeuroLang.neuro-language-toolkit`). Uninstall the old `neuro-language-support` extension first.

## [5.75.1] - 2026-12-10

### Added

- The VS Code extension shows `neuroc check` errors and warnings when a `.nr` file is opened or saved, including errors in imported modules and the "moved here" note of a use-after-move. It also fills the Outline view and Go to Symbol, completes keywords, types, builtins and attribute names, adds snippets, and runs or tests the active file from a lens, the title bar or `Ctrl+F5`. Settings `neuro.compilerPath`, `neuro.checkOnSave`, `neuro.runArgs` and `neuro.testArgs` control it, and a `$neuroc` problem matcher serves user tasks. The extension starts no compiler in an untrusted workspace. Its keyword and type completion is read from the grammar, so it cannot drift from the highlighting.

### Changed

- The extension README is written for the Marketplace page, with links that work outside the repository, and the extension has its own changelog, icon and `.nr` file icon.

The VS Code extension is 1.4.0.

## [5.75.0] - 2026-12-10

### Added

- A type may implement an operator trait once per right operand type: `impl Add for M` beside `impl Add<&M> for M`, or `impl Mul for Vec2` beside `impl Mul<i32> for Vec2`. Each operator, `*Assign` and `PartialEq<Rhs>` included, picks the impl whose `Rhs` its right operand's type is, so `a + b`, `a + &b` and `v * 2` all work. A bare literal takes the impl whose `Rhs` is a number of its kind. Two impls with the same `Rhs` are refused at the second with `already implements`; before, any second impl failed with `function 'M__add' already defined`.

## [5.74.4] - 2026-12-10

### Fixed

- BUG-187: a reference into `self` returned by a newtype's `&self` method (`func first(&self) -> &Tensor<f32, [3]> { &self.0 }`) now points at the caller's value. A newtype's `&self` receiver is passed by address, like a struct's, and a borrow of a tensor field or a newtype's tensor is lent through the place's own slot. The same read through a struct's tensor field (`&self.t`) dangled too and is fixed with it. Both used to return garbage at `-O 2`.

## [5.74.3] - 2026-12-10

### Removed

- The rendered benchmark images (`assets/bench-cpu.png`, `assets/bench-gpu.png`) and `tools/readme_charts.py`, which drew them. The README keeps the benchmark tables as plain text, now shown open instead of in a collapsible block, so there is one copy of the numbers to keep current.

## [5.74.2] - 2026-12-10

### Fixed

- BUG-183: a destructuring `val` or a `val-else` whose bindings take only `Copy` parts no longer moves the value, so it stays usable, as after the same pattern in a `match`. A destructuring `val` of a place now projects each binding from the place, so a binding that takes an owned part moves that part only.
- BUG-184: `Vec::new::<T>()`, `HashMap::new::<K, V>()` and `Vec::with_capacity::<T>(n)` take their element types from the turbofish, as the hint for `Vec::<T>::new()` says. They used to ask for an annotation.
- BUG-185: a call on a parameter whose only bound names an unknown trait, and a borrow of an undefined name, no longer add an error to the one already reported. The message for a dynamic name in a `@grad`, `@gpu` or `@kernel` signature now says those signatures are excluded.
- BUG-168: a `match` on a scrutinee that never produces a value (`match panic("x") { ... }`) is one error naming the divergence. A payload binding used to take the generic enum's own parameter, and its use reported `T`.
- BUG-179: a newtype built in place or returned by a call, and only borrowed or used as a `&self` receiver, is released at the end of its statement. A tensor newtype in each of those positions, and a string newtype receiver, leaked.
- An `if val ... else` chain that ends a loop body or the body of a function returning nothing may have branches of different types, as a plain `if` there may. Only a chain before the tail got the rule.
- `examples/integration/text_collections/command_router.nr` exited with 297 on Windows, where an exit code is not cut to its low byte. It now returns its total modulo 256.

### Changed

- BUG-159: a trailing comma before a closing `)`, `]` or `}` on the same line is refused in every list, with an error that names the rule. Struct fields, struct literals, enum variants, tuples, tuple and struct patterns, `match` arms and import lists accepted it; a list that spans lines still takes one. Programs that wrote one on a single line stop compiling.

### Added

- BUG-187 in `docs/BUGS.md`: a reference into `self` returned by a newtype's `&self` method dangles.

### Tests

- The 5E combination sweep (`combinations_5e.rs`): tuple, struct and string patterns, `field: pattern` destructuring, the `()` pattern and `if val` statements met with traits and bounds, generics, imports, late definitions, closures, `break` values, held borrows and fresh owners, plus `Rng` and the shortest float text, each at `-O 0` and `-O 2` and under AddressSanitizer.

## [5.74.1] - 2026-12-10

### Fixed

- A `match` or `if val` whose bindings take only `Copy` parts of an owned scrutinee released the scrutinee's owning parts in the arm, though the checker leaves the scrutinee usable after it. A later read of the value was a use after free, and its scope end a double free. An arm now takes the scrutinee over only when a binding owns something, the rule the checker applies.
- A pattern that reaches into a struct with its own `Drop` and reads only `Copy` fields skipped that struct's destructor, in `match`, `if val` and `val-else` alike. The value is now released whole, destructor first.
- A generic bound or an `impl Trait` parameter naming a trait that is not declared was ignored, so the parameter accepted any type. It is now `unknown trait`, reported once.
- An interpolation hole reading a binding an earlier error left untyped no longer reports a second error.
- A `|` inside a payload, tuple, array or field pattern now says that alternatives join whole arm patterns, and a `..` followed by more fields says that the rest closes a struct pattern. Both used to report a missing delimiter.
- The editor grammar scoped the function of a free turbofish call (`zeros::<f32, [2]>()`) as a namespace.

### Added

- `examples/integration/tensors/causal_mask.nr`: triangle masks and `.select` in generic code, combined with `keep:` reductions, `.argmax` and tuple, struct and string patterns.
- BUG-182 to BUG-185 in `docs/BUGS.md`, from the 5D audit.

### Changed

- Docs: the troubleshooting guide covers a binary built for a CPU it runs without, and the CLI guide quotes the start-up check's full message. The component pages for `mlir-backend`, `llvm-backend`, `hir-lowering` and `semantic-analysis` match their contracts again: GPU reductions follow the lane order, host elementwise math comes from the embedded library, `Rng` is described, and the entry points and diagnostics are complete.

## [5.74.0] - 2026-12-09

### Added

- Tuple, struct and string-literal patterns in `match` and `if val`. `(0, y)` matches a tuple element by element, `Point { x: 0, y }` names struct fields and may end with `..`, and `"go"` matches a `string` or `&string` by length and bytes. They nest inside enum payloads and each other. Exhaustiveness reads products field by field, so a missing case is named in the error, and a string match needs a `_` arm.
- `()` as a pattern that matches the unit value, so `Ok(())` is a valid arm. `(p)` and `(p,)` are refused as patterns.
- A destructuring `val` takes `field: pattern` and a closing `..`: `val Point { x: px, .. } = p`.
- `Self { .. }` inside an `impl` and `module::Struct { .. }` through an import name a struct in a pattern.
- An `if val` statement that is not the last one in its block may have branches of different types, as an `if` statement may: the values are discarded.

### Fixed

- BUG-163: a `()` pattern did not parse.
- A matched `val-else` that took over its value released only the parts its bindings held, leaking the rest of the value.
- A pattern that binds an owned field out of a struct with a `Drop` impl is refused, as a move out of that struct is.

## [5.73.0] - 2026-12-09

### Changed

- `{x}` of a float prints the shortest digits that read back as the same value of the float's own type, the digits Rust, Python and JavaScript print. `0.1f32` prints `0.1` instead of `0.1000000014901161`, every `f64` reads back as itself (`0.38747432827949524` used to print a neighbour), and `f16` and `bf16` print the few digits they hold (`1.0f16 / 3.0` prints `0.3333`). Of two equally near candidates, the one with the even last digit wins. The layout is unchanged: positional with at least one fractional digit from `0.0001` up to below `1e+16`, scientific outside that range. Every NaN prints `NaN`, where it printed `nan` or `-nan` before. `{x:.N}` and `{x:e}` are unchanged. Example and test pins with float output were rewritten.
- The float renderer writes two digits per division, which also speeds up `{x:.N}`.

## [5.72.0] - 2026-12-09

### Added

- `Rng`, a seeded random number generator in the prelude: `Rng::seed(s)`, `rng.uniform()` (an `f64` in `[0, 1)`), `rng.permutation(n)` (a shuffled `0..n` as `Tensor<i32, [?]>`), `rng.split()` (an independent stream), `rng.state()` and `Rng::from_state(state)`, and `.clone()`. It is Philox 4x32 with 10 rounds, a counter-based generator, so every draw is a pure function of the seed, a stream number and a position, and a run is reproducible from its seed.
- `Tensor::random_uniform(&mut rng, low:, high:)` beside `random_normal`, for `f16`, `bf16`, `f32` and `f64` elements, static or with `dims:`. Element `i` of a fill is the draw at the generator's position plus `i`, computed in a loop that vectorizes. `benchmarks/programs/rng_fill` is new.

### Changed

- `Tensor::random_normal` takes the generator it draws from as its first argument: `random_normal(&mut rng, mean:, std:)`. The hidden module-wide generator the two-argument form drew from is gone, and that form is now an error. It also accepts `f16` and `bf16` elements, and its normal draws are the Box-Muller transform of Philox output through the host math library, so the values differ from before.

## [5.71.1] - 2026-12-08

### Fixed

- BUG-186: the gradient of `.clamp(lo, hi)` is no longer NaN where an infinite input sits on an
  infinite bound. The rule now passes the adjoint where the result equals the input, through a
  mask and a select, instead of computing it from `y - x`, which is `inf - inf` there.

### Changed

- `.sin()` and `.cos()` on host `f32` values take about 15% less time: the argument reduction
  multiplies by a per-exponent table of doubles, exactly, instead of in integer pieces. Every
  `f32` input still rounds within one ulp, and two inputs now round correctly that rounded the
  other way before.

### Tests

- New rows in the 5D combination sweep: host math against constant folding, a derivative,
  a generic body, a dynamic extent and a literal receiver; contractions and reductions on the
  host and the GPU over views, runs past 4096 and NaN in every lane; half-precision and FP8
  products against their widened forms; fresh math results in read-only positions and stores
  below run-time places under AddressSanitizer.

## [5.71.0] - 2026-12-08

### Changed

- `.exp()`, `.log()`, `.tanh()`, `.sin()`, `.cos()`, `.erf()` and `.pow(p)` on host floats and host tensors no longer call the C library. The compiler links its own branch-free implementations, each within 1 ulp, so a program prints the same bits on Linux, macOS and Windows, a scalar call and a tensor element agree bit for bit, and tensor loops over them vectorize. Some printed digits of these functions move in their last place. `benchmarks/programs/host_math` is new.

## [5.70.0] - 2026-12-08

### Changed

- A float `.sum()`, `.mean()`, `.max()` or `.min()` over a run of up to 4096 elements now folds in 32 lanes and a halving tree, the order the language fixes, rather than left to right. Lane `l` adds the elements at positions `l`, `l + 32`, ..., and the lanes then combine by halving down to lane 0. A longer run still folds in 4096 lanes first, and those 4096 totals now fold the same 32-lane way. On the host the lanes fill SIMD registers; on a GPU each run gets 32 threads. A `[4096, 1024]` row sum and row max run about twelve times faster on the host (`benchmarks/programs/row_reduce`), and host and GPU results stay bit-identical. Some printed digits of `f32` and `f64` sums and means move in their last place. Integer reductions and `.reduce` still fold left to right.

## [5.69.0] - 2026-12-07

### Changed

- Every step of a float contraction is now one fused multiply-add, rounded once: `@`, `einsum` and the gradients `@grad` builds from them, on the host and on the GPU. An `f32` or `f64` product therefore has the same bits on every CPU (`--target-cpu generic` included) and every GPU, and is closer to the exact answer than the separate multiply and add it replaces. A three-operand `einsum` multiplies all but its last operand first and fuses that product with the last. `a * b + c` written with operators still rounds twice. Half-precision and FP8 products keep their bits, and integer products keep their checked multiply and add. Some printed digits of `f32` and `f64` products move in their last place.

## [5.68.3] - 2026-12-07

### Changed

- Split the production files over 1000 lines into child modules along their sub-concerns, with no change in behaviour: `semantic-analysis` call checking (`calls/generic_calls.rs`, `calls/argument_borrows.rs`) and statements (`borrow_targets.rs`, `scope_borrows.rs`); `hir-lowering` call lowering (`calls/generic_calls.rs`, `calls/method_calls.rs`, `calls/operator_calls.rs`) and tensor outlining (`tensor_ops/classify.rs`, `operands.rs`, `result_shape.rs`, `rewrite.rs`); the `mlir-backend` kernel body (`body/control.rs`, `grid.rs`, `matches.rs`, `operators.rs`) and matrix products (`tensor_arithmetic/matmul.rs`); `llvm-backend` DLPack handles (`dlpack/handle_fields.rs`, `shape_block.rs`, `derivatives.rs`) and pool registration (`arena/pools.rs`); the `neuroc` driver (`diagnostics.rs`, `gpu_bodies.rs`, `link.rs`). `semantic-analysis/src/errors.rs` stays whole: it is one error enum and its span table.
- Removed four wrapper methods that only forwarded to another function under a new name (`captured_drop_target`, `slot_needs_release`, `infer_suffixed_float_type`, `arena_offset_global`); their callers call the target directly.

## [5.68.2] - 2026-12-07

### Documentation

- README benchmark tables now open with rendered images (`assets/bench-cpu.png`, `assets/bench-gpu.png`) drawn from the tables by `tools/readme_charts.py`; the tables stay as text in a collapsible block.
- GPU benchmarks report time net of start-up: `benchmarks/run.py` first times a `gpu_startup` program per side (process start, imports, CUDA context, one tiny kernel) and prints each `gpu_*` row minus it. The README GPU table shows the net times, with start-up as its own row.
- Re-recorded `assets/demo.gif` against the current compiler: wider window, word-wrapped diagnostics, longer holds on the error and the final output.

## [5.68.1] - 2026-12-07

### Security

- `serde_json` 1.0.154 to 1.0.157, which fixes RUSTSEC-2026-0649 (`RawValue` from a `Map` skipped
  validation) and RUSTSEC-2026-0650 (stack overflow on crafted nested input).

### Changed

- `anyhow` 1.0.105 and `logos` 0.16.2, patch updates.

## [5.68.0] - 2026-12-07

### Added

- `--target-cpu <CPU>` on `compile`, `run` and `test` picks the CPU host code is built for:
  `generic`, `native`, or a CPU LLVM names, such as `x86-64-v4` or `znver4`. An unknown name is
  refused with exit status 2. On x86-64 the default is now `x86-64-v3` (AVX2, FMA) instead of the
  SSE2 baseline, and a host contraction's register block is sized from the target's vector
  registers, so `@` and `einsum` use twice the lanes by default and four times under AVX-512.
  Results do not change. A binary built past the baseline checks its CPU before `main` and stops
  with a `panic:` naming the CPU it was built for instead of crashing on an illegal instruction.
  Use `--target-cpu generic` for a binary that runs on every x86-64 CPU.

## [5.67.0] - 2026-12-06

### Added

- Every tensor operation over `f16` or `bf16` now has a GPU form, in a `@gpu` body and on
  tensors moved there with `.to`, on any NVIDIA chip. Before, a half-precision body stayed off
  the GPU and a device tensor of one aborted at its first operation. Results keep the host's bits.
- `@` on tensor cores: with `--gpu-arch sm_80` or newer, a product of `f16` or `bf16` tensors on
  a GPU runs on `mma.sync`, and from `sm_89` so does one of FP8 tensors in either format. Each
  still accumulates in `f32`, in the hardware's order within a step, so a result may differ
  from the host's in its last bits. The default `sm_60`, an AMD chip and every `f32` or `f64`
  product keep the exact `f32` loop. New examples: `tensors/tensor_half_gpu.nr` and
  `integration/gpu/mixed_precision.nr`.

### Fixed

- An operation on a device tensor with an empty run-time axis no longer aborts with
  `CUDA_ERROR_INVALID_VALUE`: the GPU runtime skips a launch whose grid has a zero extent.

## [5.66.1] - 2026-12-05

### Changed

- Comment pass over the compiler crates' sources (tests directories excluded): dropped
  comments that restated the code, fixed stale and misleading ones (among them lexer notes that
  claimed `logos` needs a declaration order, and a doc comment stranded above the wrong
  function), and rewrote vague notes to give the reason. No code changed.

## [5.66.0] - 2026-12-05

### Added

- `f8e4m3` and `f8e5m2`, the two OCP FP8 formats, as storage types. A scalar binds, copies,
  compares with `==` / `!=` and converts with `as`; a float literal takes the type from context.
  A conversion into FP8 rounds once to nearest, ties to even; `f8e4m3` saturates at 448 and
  `f8e5m2` overflows to infinity. Any other operation is refused with a hint to widen with
  `as f32` or `.cast::<f32>()`.
- FP8 tensors: literals, `zeros` / `ones`, indexing, reshapes, `.clone`, `.to` between devices,
  `.cast` both ways, `std::safetensors` (`F8_E4M3`, `F8_E5M2`) and DLPack handles with codes 10
  and 12. `@` and `einsum` take FP8 operands of either format, mixed, and return an `f32` tensor
  summed in `f32`, on the host and the GPU.
- The DLPack differential harness checks `f16`, `bf16` and FP8 results against NumPy. NumPy has
  no `bf16` or FP8 dtype, so those cases read the bytes through `ml_dtypes`, and skip without it.

### Changed

- A float literal that rounds past its type's largest finite value is reported as such ("its
  value rounds past the largest finite one"), since for `f8e4m3` that value is not infinity.

## [5.65.2] - 2026-12-04

### Fixed

- The 5D combination sweep skips its device rows off Linux, where `@gpu` does not compile (macOS) and
  host-to-GPU transfers are unsupported (Windows).

## [5.65.1] - 2026-12-04

### Fixed

- A closure that borrowed a value could ride inside an `Option` or a struct into a call whose
  later argument moved that value, and the callee could then run the closure over freed memory
  (`take(Option::Some(|| s.len()), s)`). The borrow now lasts for the whole call, so the move is
  refused, as it is when the closure is passed bare.
- A call argument built by another call whose result holds no borrow, such as `make(t.clone())`
  or `make(id(&t))`, made the outer result hold a borrow of `t`, so `t` could no longer be moved
  or assigned. The result now holds nothing of `t`, as when the argument is bound to a `val`
  first.
- `.argsort()` and `.topk()` accepted an axis longer than an `i32` position reaches (BUG-185).
  Such an axis is now refused at compile time when its extent is fixed or an extent parameter,
  and panics at the call when it is dynamic, as for `.argmax()`.

## [5.65.0] - 2026-12-04

### Added

- `.sin()`, `.cos()` and `.erf()` on every float scalar and float tensor, `f16` and `bf16`
  included, each with its derivative in a `@grad` body. `.erf()` gives GELU:
  `x * ((x * 0.7071067811865476).erf() + 1.0) * 0.5`.
- `.clamp(lo, hi)` bounds every element to `[lo, hi]`, with the bounds scalars of the element
  type. A NaN element or bound gives NaN, and `lo > hi` gives `hi`, as PyTorch's `clamp` does. Its
  gradient passes through inside the bounds and is 0 outside them.
- `neuroc` now embeds the GPU vendors' device math libraries (NVIDIA's libdevice, ROCm's ocml
  and ockl), so elementwise math and a float `%` compile for the GPU on any machine, with no CUDA
  toolkit or ROCm device libraries installed. A `CUDA_PATH` or `ROCM_PATH` no longer changes which
  library is linked. The release archive's `licenses/` carries their notices.

### Fixed

- `.sqrt()` on a GPU was libdevice's approximate square root, up to one unit in the last place
  off the host's for values that are not perfect squares. It is now correctly rounded, like the
  host's.

## [5.64.0] - 2026-12-04

### Added

- `t.gather(ids)` indexes a tensor by a tensor of `i32` indices: the rows `ids` names, laid out
  in the shape of `ids`, so a `[V, D]` embedding table gathered by `[B, S]` token ids is
  `[B, S, D]`. `.gather(ids, axis: k)` picks along any other axis, by position or by name.
  Neither operand is moved, and the result keeps both sides' dimension names.
- Each gathered index is checked on every build tier: one past the end, or a negative one, panics
  with `tensor index out of bounds` at the call. Gathers run on device tensors and inside `@gpu`
  bodies.

### Fixed

- Leaving out a positional-only argument of a builtin, as in `Tensor::concat(axis: 0)`, reported
  "the '' argument must be named". It is now reported as a call with too few arguments.

## [5.63.0] - 2026-12-03

### Added

- `Tensor::concat([parts], axis:)` joins tensors along an axis they share, and
  `Tensor::stack([parts], axis:)` along a new axis inserted at that position of the result.
  The parts are read, so they stay usable. Over extent parameters a concat's joined extent is
  the sum (`[N + M, D]`), and the axis may be a dimension name.
- `.split_at(axis:, at:)` cuts a tensor in two at a constant position and returns the halves as
  a pair; either may be empty. On a dynamic axis the position is checked when the program runs.
- Joins and splits run on device tensors and inside `@gpu` bodies.

## [5.62.0] - 2026-12-03

### Added

- `.cast::<U>()` converts every element of a tensor the way `as` converts a scalar: integers
  widen or wrap, floats become integers truncated toward zero and saturated at the type's ends
  (NaN gives 0), and a mask's `bool`s become `0` and `1`. It works on the host, on device
  tensors and inside `@gpu` bodies.
- `keep: true` on `.sum`, `.mean`, `.max` and `.min` along an axis keeps that axis at extent 1,
  with its dimension name, so `x - x.max(axis: -1, keep: true)` broadcasts back against `x`.
- `.argmax(axis:)` and `.argmin(axis:)` return the `i32` position of the largest or smallest
  element along an axis, the lowest one at a tie, with the same NaN rule as `.max()` and `.min()`.
  An axis longer than an `i32` reaches is refused at compile time, or panics when it is dynamic.

## [5.61.0] - 2026-12-02

### Added

- Tensor comparisons and masks. `a > b`, `x <= 0.0` and the other four comparisons work element
  by element under the broadcasting rules and return a `Tensor<bool, S>` mask. Masks combine
  with `&`, `|`, `^` and `~`, update in place with `&=`, `|=` and `^=`, and reduce with
  `.any()`, `.all()` and `.count()`. `mask.select(a, b)` takes `a` where the mask holds and `b`
  elsewhere, `.is_nan()` on a float tensor returns its NaN mask, and
  `Tensor::<bool, [N, N]>::lower_triangle()` / `upper_triangle()` build the triangular masks.
  `if a == b` on two tensors is a compile error whose hint names `.all()` and `.any()`.
- Masks run on the GPU: on device tensors outside `@gpu` and inside `@gpu` bodies, with the
  host's results.
- `std::testing::all_close` and `assert_all_close`, the tensor forms of `is_close` and
  `assert_close`. The assertion names how many elements failed.

### Fixed

- A `@gpu` body that used a negative scalar literal, such as `x + -1.0`, was refused as unable to
  become a GPU kernel. It now compiles.

## [5.60.2] - 2026-12-02

### Fixed

- A closure that stores a function value it is called with can no longer keep a closure that
  borrows a shorter-lived binding (BUG-184). With `mut set = |f: (i32) -> i32| { stored = f }`,
  calling `set` with a closure over an inner block's `s` compiled, and a later `stored(1)` read
  freed memory. The call now makes `stored` hold that borrow, so it is refused with "'s' does not
  live long enough". The same applies to `push`, `Some(f)` or a struct field, to a call through a
  copy of `set` or an array holding it, to a function `set` is passed to, and to a `move` closure
  that keeps the value in its own environment. Passing a plain function, or a closure over a
  binding that outlives the store, still compiles.

## [5.60.1] - 2026-12-01

### Fixed

- A closure can no longer store its reference parameter in a binding it captures (BUG-183).
  `held.push(x)`, `r = x` or `slot = Some(x)` inside `|x: &i32| { ... }` compiled and left the
  capture pointing at an argument that died after the call; each is now refused with "closure
  parameter 'x' does not live long enough". The same holds for a `for`-head adapter's closure.
  A closure may still return its parameter or hold it in a binding its body declares.

## [5.60.0] - 2026-11-30

### Added

- A tensor is a `for` head. The loop walks its leading axis: `for x in &v` over a rank-1 tensor
  binds each element, and `for row in &m` over a higher rank binds each row as a tensor of the
  remaining axes. `&t` lends each step. `&mut t` lends it mutably, and writes reach the tensor on
  every way out of the step. A bare `t` consumes the tensor and hands over each element or row as
  an owned value. `*row = u` replaces a whole row. `.enumerate()`, `.map` and `.filter` apply,
  and device tensors are walked where they live. A borrowed step cannot leave its iteration.

### Fixed

- A `&mut` reference written bare as a loop head is now borrowed for the loop. With
  `v: &mut Vec<i32>`, `for x in v { v.push(1) }` compiled and could read freed memory; the body
  can no longer use `v`. The same holds for a map reached through such a reference, where
  `m.keys()` and `m.values()` still let the body read `m`.

## [5.59.1] - 2026-11-30

### Fixed

- The scheduled run that keeps the release build's LLVM + MLIR prefix cached now runs twice a
  week. A weekly run that GitHub started late found the cache already evicted.
- Rebuilding that prefix compiles one file per core, so it no longer runs the hosted runner out
  of memory.
- Cache runs are listed as "Refresh LLVM prefix cache", not as releases.

## [5.59.0] - 2026-11-29

### Added

- `.t()`, `.reshape`, `.permute`, `.flatten` and `.detach()` take a borrowed tensor. `(&w).t()`,
  and `w.t()` on a `w: &Tensor<...>` parameter, read `w` and return a new tensor, so a weight no
  longer has to be cloned to be transposed and stays usable afterwards. `x @ w.t()` on a borrowed
  `w` reads `w` transposed in place. `.reshape`, `.flatten` and `.detach()` through a borrow copy
  the buffer, since the borrow does not own it. An owned receiver is still consumed.
- `.t()` swaps the last two axes at any rank of at least 2, so on a batch of matrices it
  transposes each one: a `[B, M, N]` tensor becomes `[B, N, M]`. A shape-generic body can write
  `x.t()` on `Tensor<T, [..S, M, N]>`, which gives `[..S, N, M]` at every rank `S` takes. On
  `[..S, N]`, or a bare `S`, `.t()` is still refused, as `.permute` is on any spliced shape.

## [5.58.17] - 2026-11-29

### Fixed

- `.0` of a newtype over an owning type now names the newtype's own storage (BUG-178). Reading
  it, as in `b.0.len()` with `newtype Bag = Vec<i32>`, used to free the buffer twice. A write
  through it (`b.0.push(x)`, `self.0.push(x)` in a `&mut self` method, `fill(&mut b.0)`) used to
  land in a copy and is now kept. Moving the inner value out with `val v = b.0` leaves `b` moved:
  using `b` again is refused, and so is the same read through a `&Bag` or out of a `Vec<Bag>`
  slot. Before, all three compiled and freed the buffer twice.
- A reference a call returns through a reference binding keeps that binding borrowed
  (BUG-182). With `v: &mut V`, `val r = v.first()`, `V::first(v)` and `view(v)` used to hold
  nothing, so `v.items.push(7)` could move the buffer `r` points into. That write is now
  refused while `r` lives, as it already was after `val r = &v.items[0]`. A `&mut` result (`V::first_mut(v)`)
  borrows `v` exclusively.
- A `&mut self` call or a bare `&mut` argument through a `&mut` binding is refused while a live
  binding holds a shared borrow through it. `val r = &v[0]` followed by `v.push(7)`, `v.grow()`
  or `touch(v)` used to compile and free what `r` reads.

## [5.58.16] - 2026-11-29

### Fixed

- A `&self` or `&mut self` method called by path takes its receiver as a borrow (BUG-176), so
  `V::peek(&v)` and `V::put(&mut v, 9)` compile and the write reaches `v`. The method used as a
  function value, its turbofish instance and a composition of it take the same signature:
  `V::peek` is a `(&V) -> i32`. Passing the receiver by value (`V::peek(v)`) is now refused;
  before, `V::put(v, 9)` was accepted, moved `v` and lost the write. Inside a borrowing method,
  `self` passed to a reference parameter borrows the receiver (`Self::peek(self)`).
- A method of a newtype over a tensor no longer panics with "this tensor lives on a GPU" when
  called on a CPU value.
- `V::pick::<i32>` on a method with its own type parameters, used as a function value, compiles
  instead of failing LLVM verification, and so does a path call that coerces an argument to
  `&dyn Trait` or a slice.
- A method called by path applies its lifetime annotations to the right arguments. Before, they
  were shifted by one, so a write to a borrowed argument was accepted.

## [5.58.15] - 2026-11-29

### Fixed

- A trait method whose signature names its own type nested in itself compiles (BUG-175), such
  as `func wrap(self) -> W<W<I>>` in `impl<I> Wrap for W<I>`, or a default method returning
  `Wrapper<Self>`. A trait method on such a type can also call a helper method on `self`,
  which used to run to the 128-instance cap even when the nesting method was inherent. Rarer
  shapes that still fail are filed as BUG-177.

## [5.58.14] - 2026-11-28

### Fixed

- A generic type's method called by path, such as `W::get(w)` on `impl<I> W<I>`, compiles and
  runs (BUG-174). The receiver argument infers the instance, with or without a turbofish
  (`W::get::<i32>(w)`). A generic method called by path, such as `V::pair(v, 5)` on
  `func pair<U>(self, other: U)`, infers its own parameters from the arguments after the
  receiver.

## [5.58.13] - 2026-11-28

### Changed

- `AGENTS.md` and `VSA.md` are shorter. Generic cargo usage, restated rules and explanatory
  padding are gone; every rule and rule ID that other files cite is kept, and section numbers
  are unchanged. Four `VSA.md` rows that only repeated another rule (AC-003, AC-007, AC-013,
  AC-014) are removed in favour of the rules they pointed to (CM-002, CM-001, CQ-001, CM-004).

## [5.58.12] - 2026-11-27

### Fixed

- A method whose signature names its own type nested in itself, such as
  `func wrap(self) -> W<W<I>>` in `impl<I> W<I>`, compiles and runs (BUG-152). Each level of the
  chain gets its inherent methods when the program first uses it, so only the levels the program
  reaches are built. A trait method of that shape still stops at the 128-instance cap (BUG-175).

## [5.58.11] - 2026-11-27

### Fixed

- The BUG-077 regression test returns its total modulo 256 inside the program. The exit status
  is truncated to a byte on Linux but not on Windows, so the test failed on Windows CI.

## [5.58.10] - 2026-11-27

### Fixed

- A store through a borrow releases the tensor it displaces: a `&mut` parameter's field, a
  `&mut self` receiver, a `*r` store, an array element, a tuple field or an enum payload. Each such
  store used to leak one buffer (BUG-077). A buffer the caller's `pool` allocated is left to the
  arena, so the store is safe whether or not the caller is inside a `pool`.

## [5.58.9] - 2026-11-27

### Documentation

- The version number rule in `CONTRIBUTING.md` matches how releases ship: PATCH covers every
  release that is not one roadmap feature, and a breaking change can land in any release, not only
  a MINOR one. The changelog header links to that rule instead of restating it.

## [5.58.8] - 2026-11-27

### Fixed

- A binding named like a size, shape or `const` parameter in scope (`val N = 100u64` in a body
  generic over `N`) is refused, naming the parameter. It used to compile, and later reads of `N`
  still gave the parameter (BUG-171). The check covers every binding form: `val`, `mut`,
  patterns, `match` arms, loops, closure and function parameters.
- The `@track_caller` diagnostic test normalizes `\r\n` in the program's stderr, so it passes on
  Windows CI.

## [5.58.7] - 2026-11-27

### Documentation

- Filed BUG-173: a `.map` / `.zip` / `.reduce` on a device tensor whose function comes through a
  local panics at run time, where the language reference has it copy the operand to the host and
  warn.

## [5.58.6] - 2026-11-26

### Added

- `@track_caller` on a free function: a `panic`, `assert` or `unreachable` in its body names the
  line of the call that reached it, passed on through any chain of `@track_caller` callers.
  `std::testing::assert_close` carries it, so a failing check names the test's line instead of
  `<std>/testing.nr`.

### Changed

- A binding that borrows a function value is called by name: `for f in &fs { total += f(1) }`
  and `f(0)` on the `&F` a `HashMap::get` hands out, each the call `(*f)(x)` already was.
- An inline `module` block reads, writes and builds the private fields of every module around
  it, at any depth, as it already called their private functions.
- A trait's default method body is checked in the trait's module wherever an impl receives it,
  so it may build or read a struct private to that module from an impl in another file.
- A tensor meets a `T: PoolAware` bound, as the language reference states, and a generic body
  may call `register_with_pool` and `bulk_release` on one; both do nothing, since the arena or
  the tensor's own deleter releases its buffer.
- A `val` a `pool` block builds from nothing of the arena's and then stores whole into a place
  outliving the block is built off the arena: `pool { val s = "a" + "b"; out = s }` compiles.
- A `pool` arena is a chain of chunks: a block whose allocations pass the first 64 MiB moves on
  to a chunk twice the size instead of falling back to the heap one allocation at a time, and the
  chunks stay reserved for the next block to reuse.
- A `Vec`, a map or a `StringBuilder` a `pool` block owns grows its buffer in the arena, the last
  allocation in place when it can. One declared before the block still grows on the heap, and a
  buffer handed to a callee or pushed to from a nested block is copied out to the heap first.
- In a program that moves a tensor to a device, a tensor operation inside a `pool` block over
  host operands allocates its result from the arena, as it does in a program with no transfer.
  The call chooses between the device and the host body where it is made.
- A `.to(Device::GPU(0))` or a device `.clone()` written in a `pool` block takes its buffer from
  the device arena, released all at once at the block's exit instead of one synchronizing free per
  tensor. A transfer stored into a place outliving the block still gets a buffer of its own.
- A host float sort, and a host integer sort over runs shorter than 256, merges each run
  sequentially in O(n log n) comparisons: a million `f32` sort about five times faster. An integer
  sort over a dynamic axis takes the radix sort when its runs are long enough, chosen at run time.
- `std::safetensors` saves a file with one copy per tensor instead of one push per byte, finds a
  tensor and a repeated name through a map, and orders the byte ranges with a merge sort: a
  64 MiB checkpoint of 20,000 tensors saves in about 30 ms and opens and reads back in about as
  long.

### Fixed

- A `mut` function value called through a shared borrow, `(*r)(1)` with `r: &F`, compiled,
  though a call may write the value's environment. It is refused, as a field call through
  `&self` already was. A `once` value called through a borrow, `(*r)()`, is refused as a move
  out of the borrow, and a parenthesized `once` call `(f)()` now uses `f` up, so a second one is
  a use of a moved value.

## [5.58.5] - 2026-11-26

### Changed

- Borrows of disjoint parts of one binding coexist: `two(&mut p.a, &mut p.b)`, a held
  `val a = &mut p.a` beside a read, a store or a borrow of `p.b`, `p.v.push(x)` while `p.n` is
  borrowed, and a lent function field beside a borrowed sibling (`run(job.step, &mut job.count)`).
  Two places meet when one contains the other, so `&mut p.a` still excludes `&p`, a move of `p`
  and a second `&mut p.a`. A run-time index borrows the whole collection it indexes.
- A non-generic signature whose return type names every lifetime it has keeps only the
  arguments whose types name one of them: `pick<'a>(a: &'a T, b: &U) -> &'a T` leaves `b` free
  while the result lives, and `return pick(param, &local)` compiles. A `&mut` parameter whose
  referent's type names every lifetime (`h: &mut H<'a>`, or `&mut self` of an `impl<'a> H<'a>`)
  likewise takes only those arguments. The body is held to the same promise: returning `b` from
  `pick` is `cannot return a borrow carried by parameter 'b'`, and storing a parameter the
  referent does not keep is `cannot store a borrow carried by parameter`.
- A closure holding a reference that came in through a parameter may be returned or built into
  a returned value: `func len_of(s: &string) -> () -> u64 { || s.len() }` compiles. Storing one
  into a `&mut` parameter's referent that holds only function values is refused, since a call
  gives such a referent none of a plain `&` argument's borrow; naming one lifetime on both
  types allows it.
- A collection element may be a reference or a function value: `Vec<&string>`,
  `HashMap<i32, &string>`, `Vec<(i32) -> i32>`. Each value a collection takes (`push`, `insert`,
  a slot store) keeps its borrows on the collection's binding. `pop` and `remove` no longer
  count as borrowing the collection.
- A `partition` closure in a `@kernel` body may write the thread's `mut` locals, a running total
  over its run included.

### Fixed

- BUG-172: a call that stored a local's borrow into what a `&mut` parameter points at
  (`set(h, &local)` in a body with `h: &mut H`) compiled, and the caller then read the local's
  freed storage. It is refused as the direct store is.
- A `move` closure whose body moves one owning part out of a capture (`val n = p.name`) leaked
  the capture's other owning parts. The environment keeps a flag per owning position.
- A `match` arm that binds some owning parts of what it matched (`A(x, _)`, `Some(E::A(x, _))`,
  `[x, _]`, either side of an alternative) leaked the parts it left unbound. It releases them once
  the arm is taken, after its guard.

## [5.58.4] - 2026-11-23

### Fixed

- The suite test for a program function named like a C library function no longer fails on
  Windows, where the program's stdout carries `\r\n`.

## [5.58.3] - 2026-11-23

### Fixed

- The safetensors suite test for a read into a bound name no longer fails on Windows, where the
  program's stdout carries `\r\n`.

## [5.58.2] - 2026-11-23

### Fixed

- A function named like a C library function stays the program's own and no longer replaces the
  C one (BUG-164). `func exp` made `y.exp()` return the program's value, `func free` or
  `func write` failed LLVM verification beside a string or a `println`, `func malloc` crashed the
  compiler, and `func abort` turned a panic into a segmentation fault. Program functions, methods
  and closures are now emitted under `neuro.fn.`-prefixed symbols, the root `main` excepted.
  `--emit obj` and `--emit llvm-ir` still export each root function under its source name, and
  refuse one whose name is a C library symbol, with an error naming it.

## [5.58.1] - 2026-11-23

### Added

- `tools/gates.sh` runs the five quality gates with one exit code; `--full` adds the release build
  and rustdoc, and `--asan` runs every example under AddressSanitizer with freed memory poisoned,
  so a leak or a bad free in generated code fails the example's exit-code pin. It exports the
  MLIR and TableGen prefixes from `LLVM_SYS_231_PREFIX` and, on a systemd machine outside CI, runs
  cargo in a memory-capped scope.

### Changed

- BUG-164 and BUG-171 carry ruled fixes. A program's own functions take symbols no C name can
  take, with bare-name aliases for root functions under `--emit obj` and an error for one named
  like a C library function there. A binding that takes the name of a size, shape or `const`
  parameter is refused instead of shadowing it.

## [5.58.0] - 2026-11-23

### Added

- `file.tensor(name)` reads into a tensor type with `?` axes, each taking the extent the file
  stores: `val x: Tensor<f32, [?, 784]> = file.tensor("images")?`. A named axis such as `?N` binds
  the stored extent for the rest of the scope, or, when already bound, is checked against it at
  run time like any annotation. The rank and every literal extent are still compared, and a
  mismatch is an `Err` whose message spells the expected shape with its `?`s.
- `out.add(name, &t)` accepts a tensor with `?` axes and saves it at the extents it has when added.

## [5.57.4] - 2026-11-21

### Fixed

- Pruning an unused standard library function no longer leaves the IR builder positioned in one
  of its freed blocks. When the last body emitted was a pruned one, the next pass read the freed
  block, which glibc's allocator happened to leave intact and macOS's did not: every macOS
  release build aborted in `neuroc compile`. The release smoke test now fills freed memory on
  Linux too, so a read of this kind fails there as well.
- The test for a dynamic math function on a GPU expected the device body on every machine. With
  no vendor math library installed (CI's runners), the device path declines the body by design
  and the host runs it, so the test now checks whichever applies.

### Changed

- `env_logger` 0.11.12. `clap` stays at 4.6.7: 4.6.9 needs `syn` 3.0.10, which `bindgen` 0.73.2 (the
  newest, behind `mlir-sys`) does not compile against.

## [5.57.3] - 2026-11-21

### Added

- `neuroc test --std` runs the standard library's own `@test` functions, which a program's
  `neuroc test` leaves out, and the suite runs it. `std::testing` carries the first of them.

### Changed

- `.mean()` on an integer tensor is `sum / count` in the element type, truncating toward zero as
  integer `/` does, with the sum under the overflow check of `+`. It was refused.
- `string` implements `Comparable` by byte order, and `<`, `>`, `<=` and `>=` compare two strings.
  A generic body bounded by `Comparable`, including one building a `BTreeMap<K, V>`, instantiates
  at `string`.
- `std::prelude::Tensor::<f32, [2]>::zeros()` parses, as the bare `Tensor::<...>::` constructor
  spelling does, including in a file that opts out of the prelude.
- An alias of `Tensor` (`import std::prelude::{Tensor as T}`) reads every shape the bare word
  does: `T<f32, S>`, `T<f32, [N]>`, `T<f32, [N + 1]>`, and the constructor spelling
  `T::<f32, [2]>::zeros()`.
- A turbofish after a type's name other than a tensor's (`Point::<i32>::new()`) is refused with a
  diagnostic that points to the function's turbofish (`Point::new::<i32>()`).
- A type's lifetime arguments are counted against its declaration: `View<'a, 'b>` for a struct
  declaring one lifetime, or `i32<'a>`, is refused, in a parameter, an annotation and an `impl`
  header. A lifetime argument after a type argument (`Pick<i32, 'a>`) is a parse error.
- A generic call's argument coerces to its parameter once the turbofish, or an earlier argument,
  has bound every type parameter the parameter names: `twice::<&dyn Named>(&thing)` and
  `twice::<&[i32]>(&array)` compile, as do the same calls to an associated function or a generic
  method.
- A trait's provided generic method may share a type-parameter name with a generic `impl` that
  inherits it (`func f<T>` into `impl<T> Tr for C<T>`): the copy in the impl renames its own
  parameter. It was refused.
- A type parameter named only in a bound's associated-type constraint is inferred from the
  argument's impl: `func hold<V, T: Src<Item = V>>(s: &T) -> V` called as `hold(&c)` reads `V`
  from `c`'s `type Item`, through a chain of bounds, a generic impl, a method, and a parameter
  passed through from an enclosing bound. It was `GenericParamNotInferable`.
- A subtrait inherits its supertraits' associated types. Its signatures and default bodies may
  write `Self::Item`, and a bound on it may constrain one (`T: Peekable<Item = u32>`), which also
  types the supertrait's methods. The subtrait's impl takes the type from the same type's
  supertrait impl, wherever that impl is written. Both forms were refused.
- `.sort`, `.argsort` and `.topk` work in a shape-generic body: over an extent parameter or a
  splice the result is typed from the shape as written, the sorted axis is a written one counted
  from its own side, and an empty axis or `k` past the extent is reported at the instance. They
  were refused.
- A program whose shape-generic instances fail several shape checks (a reshape count, an empty
  reduction or sort, `k` past an axis) reports every failing instance in one run, in source
  order, rather than the first one alone.
- A reversed or stepped range (`x[(0..2).rev()]`, `x[(0..4).step(2)]`) slices a dynamic axis:
  its constant bounds give a static extent and its end is checked at run time, as a plain range's
  is. It was refused.
- A tensor constructor with no turbofish reads a bound `?B` from the type the program writes for
  it: a `val` or `mut` annotation, the return type it returns under (by `return` or as a function's
  or method's tail), and the annotation of the binding it is assigned to.
  `val t: Tensor<f32, [?B, 2]> = Tensor::ones()` sizes `B` from its value; it was refused.
- A tensor built inside a generic body over an unbounded type parameter that an instance makes
  non-scalar (`mk("hi")`) is reported at the call that made the instance, with a note at the
  tensor. It had no file or line.
- A shared borrow of a plain string literal (`&"text"`) lives for the whole program, so it may be
  bound (`val r = &"hello"`), stored in a field, or handed back by a generic `&T`
  (`id(&"text")`). Both were refused as borrows of a temporary.
- An item an iterator hands out borrows its container, not the iterator, so two results of
  `next()` may be held at once: `val a = it.next()` then `val b = it.next()` over `.iter()`, a
  map's `.keys()` or `.values()`, `.lines()`, `.split(sep)`, and a program's iterator whose result
  names its `impl`'s lifetime. The second call was refused as a borrow of `it`. The prelude's
  borrowing iterators now declare their lifetime (`Iter<'a, T>`); a use may still leave it out.
- A method whose result names a lifetime the method declares itself (`func pick<'b>(&self, x:
  &'b T) -> &'b T`) is taken to borrow its receiver, as an elided one is.
- A `break` value may hold a function value that borrows: `val f = loop { break |x: i32| s.len() }`
  compiles, and `f` holds what the closure borrows, as the loop's binding does for any other
  `break` value. It was `BorrowingClosureInBreak`, which is removed.
- A closure literal that writes through a borrow may be written straight into a built-in's
  function argument: `v.map(|x| { count += 1; x * 2 })` in a `for` head, and a tensor's `.map`,
  `.zip` and `.reduce`. Only a write to what the built-in walks (the
  iterable, a range's bounds, a traversal's operand) is refused, as a borrow conflict. It had to
  be bound with `mut` first.
- An instantiated generic associated function is a function value, `val make = Cell::new::<i32>`
  or `val pass = Wrap::pass::<u8>`, with a generic type's parameters ahead of the function's own
  in the turbofish, and it may be the first stage of `>>`. So may an instantiated generic bound
  method (`p.convert::<u8> >> f`). Both were refused; a bound method stays a value only as an
  operand of `|>` or `>>`.
- A bound method types a composition as its first stage wherever its call would find it: through
  a `&dyn Trait`, through a type parameter's bound, and as a generic method at its instance
  (`s.pick::<i32> >> f`). Each was `ComposeParamUntyped`.
- An operation on a GPU tensor whose result has a run-time extent runs on the device: an
  operator, a slice, a contraction, elementwise math, an axis reduction, a sort and the rest of
  the `linalg` path. The body writes its result straight into the buffer the caller sized from
  the operand, where it used to allocate its own and copy it out on the host, so a device operand
  panicked with "this tensor lives on a GPU". Compound assignment and `.map` / `.zip` /
  `.reduce` over a dynamic axis still run on the host only.
- A method of a non-generic inherent `impl` may return `impl Trait`: `func make(&self) -> impl
  Shape` and `func unit() -> impl Shape` take the type their body produces, as a function does,
  in any source order. A `self` method's result keeps the receiver borrowed. It was
  `ImplTraitNotAllowedHere`, which a trait's method, a generic impl's and a generic method still
  are.

### Fixed

- A builtin mutating method on a field (`b.v.push(x)`, `b.m.insert(k, v)`) is refused while
  anything borrows `b`, including a reader on the field in the same statement
  (`match b.v.get(0) { ... b.v.push(2) ... }`), as the same calls on a binding are. They went
  through, leaving the borrow pointing at storage the mutation could reallocate.

## [5.57.2] - 2026-11-20

### Fixed

- The test for a dynamic tensor's shape block expected the over-aligned allocator's POSIX argument
  order on every platform. Windows' `_aligned_malloc` takes size before alignment, so Windows CI
  failed. The compiler was already correct.

## [5.57.1] - 2026-11-20

### Fixed

- A sort, `.argsort` or `.topk` over a dynamic axis stayed off the GPU when the CUDA toolkit was
  missing. Counting its passes uses `math.ctlz`, which was taken for a call into the device math
  library; it is an LLVM intrinsic on every target. This failed CI, which has no toolkit.
- A struct field may name a struct, or an instance of a generic struct, declared after it
  (BUG-161). A struct that holds itself inline, directly or through another struct, an array, a
  tuple or an enum, is refused with a diagnostic that names it.
- Moving a field, element or tuple position out of a value whose type implements `Drop` is a
  compile error. The destructor ran afterwards and read the part its new owner had already freed.
- A block or `unsafe` block written as a statement released nothing it yielded (BUG-167).
- A `??` over a `Result<(), E>` or `Option<()>` accepts a fallback that returns nothing, such as a
  call or a `println` (BUG-162).
- An array literal in a field like `seen: [f32; CAP]` of an inferred generic struct was typed
  `[f64; N]`: the checker refused it, and lowering stored `f64` bits into the `f32` slots
  (BUG-169).
- A borrowed array in an `&[A]` field of an inferred generic struct (`G { items: &a }`) failed LLVM
  verification; it is unsized to a slice as with an annotated binding (BUG-160).

## [5.57.0] - 2026-11-20

### Added

- Named dynamic extents. `Tensor<f32, [?B, 784]>` marks an axis whose extent is read at run time,
  so one compiled body serves every batch size, and `B` reads as a `u64` inside the scope. Every
  `?B` in a signature or body is the same value, so two tensors carrying it combine element-wise,
  under `@` and in `einsum` with no check; a bare `?` equals nothing. A name is bound at a call (a
  later argument that disagrees panics before the body runs), at a `val` / `mut` annotation, at a
  constructor, at a struct literal whose fields must agree, and at `.as_shape`. A call's result
  names the caller's extent.
- These tensor operations accept a dynamic axis: construction, `.clone()`, `.to(device)`,
  indexing and slicing with run-time bounds checks, reductions, sorting, the shape casts (a
  `.reshape` compares element counts at run time), compound assignment, `@`, `einsum`, `.map` /
  `.zip` / `.reduce` and the element-wise operators.
- `zeros`, `ones`, `identity` and `random_normal` take `dims:`, one `u64` per open axis:
  `Tensor::<f32, [?, 128]>::zeros(dims: [n])`.
- `.as_shape::<[...]>()` checks a tensor's extents against a written shape at run time and returns
  `Option`, narrowing a dynamic tensor back to a static one or binding a fresh name.
- The editor grammar colors `?` and `?B` in a shape apart from the `?` operator.

### Fixed

- A borrowing tensor method on a field of a temporary (`make().b.sum()`) leaked the field's
  buffer on every evaluation.
- `val Some(x) = opt else { ... }` over a named `opt` freed the payload twice once `x`, or the
  `else` binding, was moved on.

## [5.56.0] - 2026-11-18

### Added

- `.reshape` and `.flatten` inside a shape-generic function. A tensor extent may be a constant
  expression over size parameters, `Tensor<f32, [B, H, D / H]>`, `[N + M, D]` or
  `[S.count(), N]`, and the result of a reshape over parameters is typed with one:
  `[N, 2].flatten()` is a `Tensor<f32, [2 * N]>`, the same type as `[N * 2]`. Whether the element
  counts agree is checked at each instance and reported at the call that supplied the extents,
  with the failing operation as a note; a `where D % H == 0` moves the error to the signature. An
  extent with no value at an instance, such as `N - 1` at `N = 0`, is reported the same way.
- The reductions, `.map` / `.zip` / `.reduce` and `einsum` over extent parameters. A reduction
  over an empty run is refused at the instance that has one. On a spliced shape, a whole-tensor
  reduction, an axis reduction along a written axis (`axis: -1` of `[..S, N]`), `.reshape`, a
  whole `.flatten()` and the traversals are accepted.

## [5.55.1] - 2026-11-18

### Changed

- The compiler is now `neuroc`, not `neurc`: the binary, the Cargo package (`cargo run -p neuroc`,
  `cargo install --path compiler/neuroc`), its directory, and the release archive
  `neuroc-x86_64-unknown-linux-gnu.tar.gz`. The old name read as a misspelling of the language,
  and `neuro` alone is already a command installed by the Apolo (formerly Neu.ro) platform client.
  Scripts that call `neurc` need the new name. Entries below keep the name each release shipped.

## [5.55.0] - 2026-11-18

### Added

- Batched `@`. Axes in front of an operand's last two are batch axes: each batch element is
  multiplied on its own, and the batch axes broadcast like an element-wise operator's shapes, so
  `[B, H, L, D] @ [D, L]` gives `[B, H, L, L]`. A shape-generic `[..S, M, K] @ [..S, K, N]`
  serves every batch rank, none included. It runs through the tiled schedule and on the GPU, and
  `@grad` differentiates it: an operand stretched across the batch gets its gradient summed over it.
- `...` in `einsum` subscripts stands for an operand's leading axes:
  `einsum("...qd,...kd->...qk", q, k)` works on `[3, 4]`, `[2, 3, 4]` or `[..S, 3, 4]`. An
  operand writes it first, the result writes it where those axes go, and every operand that
  writes it covers the same axes. A result that writes `...` stays a tensor even when the
  ellipsis covers nothing.

### Changed

- The `@` shape diagnostic now names the batch rule and, for a vector operand, the
  `m @ v.reshape([-1, 1])` spelling. A rank-1 operand is still refused.

## [5.54.0] - 2026-11-17

### Added

- `print`, `println`, `Vec`, `HashMap`, `BTreeMap`, `StringBuilder`, `Tensor` and `einsum` are
  declared in `std::prelude`, marked `@intrinsic` because the compiler implements them. They are
  prelude names like `Option`: `std::prelude::Vec<i32>` and `std::prelude::println("...")` are
  paths, `import std::prelude::{println, Vec as List}` works, and `std::prelude::Tensor<f32, [2, 3]>`
  is a tensor type.

### Changed

- `@no_prelude` takes these names away too. An opted-out file imports them
  (`import std::prelude::{println}`) or writes the full path. Before, they stayed in scope because
  nothing declared them.
- A root-file declaration of one of these names (`struct Vec`, `func println`) now lives beside the
  library's, as a root `Result` already did: another module still reaches the prelude's `Vec`, and
  a diagnostic names the root's `main::Vec`.

## [5.53.3] - 2026-11-17

### Changed

- Faster compiled programs, with the same output. A float interpolation hole (`{x}`, `{x:.N}`)
  is written by a small exact renderer in 128-bit integer arithmetic instead of `snprintf`,
  about ten times faster per value; anything it does not cover (NaN, infinity, `{x:e}`, a
  magnitude whose digits do not fit) still goes to `snprintf`, so the text is the C library's
  in every case. The `format_floats` benchmark drops from 115 ms to 21 ms, ahead of C++ and
  Rust. An executable now exports `main` alone, so the optimizer inlines a function called
  once, drops the standard-library functions a program never reaches and picks its own calling
  convention for the rest; binaries are about a third smaller. Tensor elements, DLPack fields,
  collection headers and the numbers in a `Vec` carry alias classes, so a loop that writes
  `t[i, j]` or `v[i]` through a reference keeps the length, buffer and data pointer in
  registers instead of reloading them every iteration, and can vectorize. `--emit obj` keeps
  every function callable, as before.

## [5.53.2] - 2026-11-17

### Changed

- Faster compiles with byte-identical output. A program with no tensor body no longer builds
  an MLIR context, which loaded every dialect and cost more than the rest of a small
  program's compile. The checker and the HIR lowering share generic struct, enum, `impl`,
  function and method templates instead of copying their whole syntax trees each time an
  instance is created or a generic function is called. Panic locations for checked
  operations read a per-file table of line starts rather than rescanning the file from its
  first byte, which made `-O0` codegen quadratic in file size. Module resolution asks the
  filesystem once per directory and name instead of at every qualified path.

## [5.53.1] - 2026-11-16

### Changed

- `examples/showcase/` now holds only ten hand-picked flagship programs, among them a new
  multi-file one, `trainer/`, a small training project split into data, model, optimizer and
  loop modules. The other programs, which prove features work together, moved to
  `examples/integration/` in theme folders (`training`, `gpu`, `tensors`, `ownership`,
  `text_collections`, `traits_generics`, `records_numbers`, `errors_flow`, `multi_file`). Pins,
  docs links and the examples README index follow the new paths.

## [5.53.0] - 2026-11-16

### Added

- Shape parameters: a bare generic name written where a whole tensor shape goes,
  `func relu<T: Float, S>(x: Tensor<T, S>) -> Tensor<T, S>`, stands for any number of
  extents, so one function serves vectors, matrices and batches. `..S` splices one into a
  longer shape: `[..S, N]` takes the last extent as `N` and the leading ones as `S`, possibly
  none. Each distinct shape is its own specialization.
- `S.rank()` and `S.count()` read a shape parameter's axis and element counts as `u64` values.
- A shape-generic body accepts moving, borrowing, `.clone()`, element-wise arithmetic, the scalar
  broadcast, a broadcast through the same splice (`[..S, N] + [N]`), the math methods and the
  constructors (`Tensor::<f32, S>::zeros()`). An operation that needs a rank, such as an index,
  `@`, `.t()`, a reduction or `.item()`, is refused on a shape that splices a parameter.
- Structs, enums and `impl` blocks take shape parameters (`struct Layer<S> { w: Tensor<f32, S> }`,
  `impl<S> Layer<S>`), and a shape is written as a type argument or a turbofish:
  `Layer<[2, 3]>`, `zeros_of::<[4, 2]>()`.
- A parameter's shape may splice at most once, so a call can always tell which of the
  argument's axes each parameter takes. A result shape may splice as often as it needs.

### Fixed

- A size parameter can be passed on to another generic call or type: `sum_n(t)` and
  `sum_n::<N>(t)` inside `func delegate<N>(t: &Tensor<i32, [N]>)`, `func f<CAP>(r: &Ring<i32, CAP>)`
  in a signature, and `Ring<T, CAP>` written inside `impl<T, CAP> Ring<T, CAP>`. Before, each
  was refused as uninferable, of the wrong kind, or an unknown type name. Closes BUG-027.

### Changed

- The conflicting-extent error now says "extent parameter", since "shape parameter" names the
  new whole-shape kind.

### Removed

- The parse error for a `[...]` shape argument on a type other than `Tensor`: a type with a
  shape parameter takes one.

## [5.52.0] - 2026-11-16

### Added

- Structs, enums and `impl` blocks take size parameters by bare name, as functions already did:
  `struct Dense<IN, OUT> { w: Tensor<f32, [IN, OUT]> }` with `impl<IN, OUT> Dense<IN, OUT>`, or
  `struct Ring<T, CAP> { data: [T; CAP] }` with `impl<T, CAP> Ring<T, CAP>`. A name a struct's
  fields or an enum's payloads use as an array length or a tensor extent is a size, and so is a
  name an `impl` header passes to one, including for a type declared in another module.
- An array length makes a bare name a size parameter too: `func sum<N>(a: [i32; N])`.

### Changed

- A size parameter reads as a `u64` in a body, not a `u32`: `func width<N>(t: &Tensor<f32, [N]>)
  -> u64 { N }`. `thread_id` and `block_id` fields in a `@kernel` body are `u64` as well, so they
  compare with an extent directly.
- A `const NAME: T` parameter is a value that sizes nothing. Writing one as an array length, a
  tensor extent or an `impl`'s argument for a type's size is an error whose hint is the bare
  name. Programs that wrote `func f<const N: u32>(a: [i32; N])` now write `func f<N>(a: [i32; N])`.

### Fixed

- A generic struct literal with no annotation stored an unsuffixed literal in a field of a
  concrete type such as `u64` as an `i32`, so `Tagged { tag: true, count: 3 }.count` read
  garbage. BUG-160 keeps only its `&[T]` field.
- `docs/BUGS.md` gains BUG-169: in an unannotated generic struct literal, a float literal in a
  field typed `[f32; CAP]` is an `f64`.

## [5.51.0] - 2026-11-16

### Added

- A tensor's element type may be a type parameter: `func total<T: Numeric>(t: &Tensor<T, [3]>) -> T
  { t.sum() }` is one body, compiled once for each element type it is called with. Without a
  bound the body may move, index and transfer the tensor; a call that makes the element anything
  other than a scalar is refused.
- The prelude's `Numeric`, `Integer` and `Float` bounds, implemented by the compiler for the
  scalars. `T: Numeric` gives a generic body `+ - * /`, unary `-`, the comparisons, `Copy`,
  `T::zero()`, `T::one()`, `{x}`, and on tensors of `T` the arithmetic, `@`, the reductions and the
  sorts. `T: Integer` adds `%`, the bitwise operators, the `wrapping_*` / `saturating_*` /
  `checked_*` methods and `.to_checked::<T>()` as a target. `T: Float` adds the math methods,
  `.is_nan()`, `T::from_f64(x)` and `.mean()`. A literal takes the parameter's type when it fits
  every instance: `x * 2.0` under `T: Float`, `x + 1` under `T: Integer`. An `impl` of one of
  them is an error.
- `T::f(args)` calls an associated function declared by one of `T`'s bounds or their
  supertraits, user traits included: `T::make(9)` under `T: Make`.
- `.parse::<T>()` takes a `T: Numeric`, and `std::testing::is_close` / `assert_close` take any
  float type through `T: Float`.
- Example `tensors/tensor_element_generics.nr` and showcase `precision_sweep.nr`, one training
  loop run at `f64`, `f32` and `bf16`.

### Fixed

- A trait with an associated function that takes no receiver (`func make(x: i32) -> Self`)
  compiles once a type implements it. The backend built a trait-object table for it and passed
  the function a receiver it does not take, which failed LLVM's verifier.

## [5.50.3] - 2026-11-15

### Fixed

- Two test-suite checks that assumed Linux now pass on Windows. A process exit code is not cut to
  eight bits there, so the program reduces it itself, and the Windows C runtime refuses to open a
  directory (`PermissionDenied`) where glibc opens it and fails the read (`Other`).

## [5.50.2] - 2026-11-15

### Fixed

- `??` binds tighter than a range, `>>` and `|>`, as the precedence table says: `a ?? b..c` is
  `(a ?? b)..c` and `opt ?? 0 |> f` is `f(opt ?? 0)`. The fallback used to take everything to its
  right.
- A value that the last statement of a `for` body over an iterator value computes is released
  each iteration. `for line in text.lines() { m.insert(k, v) }` leaked the string each overwriting
  `insert` displaced.
- A generic struct instantiated at `()` or at a rank-0 tensor compiles once it has a method. Its
  instance name ended in `_`, so the backend split the method name in the wrong place.
- A type error no longer drags follow-on errors after it: the item of a `for` over a head that
  failed to check, a pattern over a scrutinee that failed or did not match, a `val ... else` in
  such a program, and an interpolation hole that already reported its own error each used to
  report again.
- A method call on a type with no such method says `type 'f32' has no method 'item'`; it called
  every receiver a struct, arrays and numbers included.

### Changed

- Every `#[expect(...)]` in the compiler carries a `reason`, and the workspace lints enforce it.

### Documentation

- Corrected claims that had fallen behind the code: a range is a value; a local is `val` or `mut`;
  two quoted diagnostics; `.safetensors` weights are implemented; `neurc run file.nr -- args` and
  `neurc test` in the CLI guide and the compilation overview; the owner-bit string model, the
  emission order, the run-time panic messages and the system runtime in the LLVM backend page; the
  MLIR backend's host admission rule and its 4095-check limit. Two modules may import each other,
  and the modules page now says so.
- Diagnostics tables in the module-resolution, modules and MLIR backend pages render their code
  spans correctly.
- New open bugs: BUG-165 and BUG-166 (checked integer tensor chains at `-O 0`), BUG-167 (a block
  statement whose value nothing reads leaks it) and BUG-168 (a `match` on a diverging scrutinee).

### Tests

- A directory read reports `Other` and an unreadable file `PermissionDenied`.

## [5.50.1] - 2026-11-15

### Fixed

- A method whose return type does not resolve (an unknown name, or `impl Trait`, which a method
  cannot return yet) reports that one error. It was taken to return nothing, so its own `return`
  and every caller that bound its result reported a second and third error about a `void` the
  program never wrote.

## [5.50.0] - 2026-11-15

### Added

- A first training run from a file, end to end. The new
  [Your First Training Run](docs/getting-started/first-training-run.md) tutorial has Python write a
  batch with `safetensors`, a Neuro program read it, train a linear model five steps on the CPU,
  save a checkpoint with its step count, read it back and train five more steps on the GPU, and
  NumPy repeat the ten steps. Neuro's weights match NumPy's to the bit, and the tutorial gives the
  exact output of each command. The suite runs the tutorial's program on a batch laid out byte for
  byte as Python writes it, checks every loss against NumPy, checks the program against the
  tutorial's listing, and, where a GPU is usable, trains thirty steps on the CPU and the GPU side by
  side and finds the same bits at every step.
- `examples/showcase/file_training.nr`: a batch read with `std::safetensors`, a checkpoint saved and
  resumed on the GPU, the GPU half checked step by step against the CPU, and the result scored by a
  `@gpu` function.

### Changed

- `examples/showcase/logistic_fit.nr` no longer penalizes the bias, and its perplexity comes from
  the likelihood alone rather than the penalized loss. `examples/showcase/vector_physics.nr` and
  `examples/operators/operator_overloading.nr` drop a hand-written `ne` that the provided one
  already gives, and `vector_physics.nr` adds a `SubAssign` impl.
- The examples and the standard library's sources use compound assignment, `for` over ranges and
  `.item()` where they still spelled out `x = x + 1`, a counted `while` or `.sum()` of a rank-0
  tensor. Output is unchanged.

### Fixed

- A borrowed operand of an operator now ends with the operator when the result holds no borrow, as
  a call's argument already did, so `&y * 2.0 + (1.0 - y)` compiles. It was refused with
  `cannot move out of 'y' while it is borrowed`.

## [5.49.2] - 2026-11-15

### Changed

- Building the compiler needs Rust 1.100 or later (was 1.98.1). CI lints with the latest stable
  clippy, and an older local clippy disagrees with it on which lints exist, so a gate that
  passed locally could fail in CI.

## [5.49.1] - 2026-11-15

### Fixed

- The lexer builds clean under clippy 1.100, whose `duplicated_attributes` lint reads the repeated
  callback and priority arguments of Logos token attributes as duplicates.
- The `std::env` test no longer expects a non-ASCII variable value on Windows, where the runtime
  still reads the environment through the ANSI code page.

## [5.49.0] - 2026-11-15

### Added

- `std::safetensors` reads and writes `.safetensors` weights, the format PyTorch, JAX and the
  Hugging Face tools share. `open(path)` checks the whole header first (length, JSON, dtypes, and
  byte ranges that match each tensor and cover the data exactly) and fails with `InvalidData`
  naming the first problem. `file.tensor(name)` copies one tensor out, typed by what it is bound
  to through `?`, `??` or an annotated `val ... else`; a stored dtype or shape that differs from
  that type is an `Err` naming both. `Writer::new()`, `out.add(name, &tensor)` for any element
  type and static shape (a GPU tensor is read back first), `out.add_metadata(key, value)` and
  `out.save(path)` write a file Python loads. `file.metadata(key)` reads the header's metadata.
- `val PATTERN: TYPE = value else ...`: an annotation on a `val-else` types the scrutinee, as on
  an ordinary `val`.

### Changed

- A program no longer carries prelude methods instantiated over a standard-library type it never
  calls (`Result<std::fs::..., IoError>::is_ok` and the like); they are pruned with the library's
  own unused functions.

## [5.48.0] - 2026-11-15

### Added

- `text.lines()` and `text.split(sep)` walk a string's pieces as `&string` views into it, so
  splitting a file's text copies nothing. A line ends at `\n` and takes a `\r` before it along, and
  a final newline opens no empty line. `.split` keeps every piece, empty ones included, and its
  separator is any `&string`: a literal, a borrowed owned string, longer than one byte or not
  ASCII. Both return iterator values (`Lines`, `Split`) that bind, pass, return and take the
  adapters. The text and the separator stay borrowed while one lives, so neither can move or be
  released under it. An empty separator panics.

## [5.47.0] - 2026-11-15

### Added

- A function returning `impl Trait` may end in any expression: a call result, a binding, an
  `if`/`else`, or an adapter chain such as `(0..n).filter(|x| x % 2 == 0)`. Before, the body had to
  end in a struct literal or enum value. The caller gets the concrete type the body produces, so
  the value binds, passes to a generic and drives a `for` head with no indirection. One such
  function may call another declared before or after it. A body whose type depends on its own
  result, directly or through another `impl Trait` function, is refused, as is a body that ends in
  no value. An early `return` must produce the same type as the tail.

### Fixed

- A generic function returning `impl Trait` (`func make<T>(x: T) -> impl Show`) passed type
  checking and then failed to compile with "cannot resolve type annotation 'impl Show'". Each
  instance now returns the type its body produces.

## [5.46.0] - 2026-11-14

### Added

- The standard library reaches the operating system. `std::fs` reads and writes whole files
  (`read_to_string`, `read_bytes`, `write`, `write_bytes`, `remove_file`). `std::env::args()` returns
  the command line and `std::env::var(name)` an environment variable. `std::io::read_line()` reads
  standard input a line at a time, and `std::time::Instant` / `Duration` time a run on a monotonic
  clock. Files and input fail with `IoError`, now in the prelude: an `IoErrorKind` (`NotFound`,
  `PermissionDenied`, `InvalidData`, `Other`) and a message naming the file and the system's
  reason, so `?` carries a failure from any of these calls. A program that calls none of them links
  none of the runtime behind them.
- `neurc run file.nr -- args...` passes everything after `--` to the program.

### Fixed

- `cargo clippy` on the current stable toolchain failed on an unfulfilled
  `clippy::duplicated_attributes` expectation on the lexer's token enum. The lint no longer fires
  there, so the expectation is gone.

## [5.45.0] - 2026-11-14

### Added

- A string literal is accepted where a `&string` is expected, with no `&`: `length("text")`,
  `val title: &string = "Run"`, a returned `"nats"`, a `&string` field or `Option<&string>`
  payload, and `opt ?? "unset"`. The literal is a view of read-only data, so nothing is borrowed
  or freed. A generic call passes it through a `&string` parameter, or a `&T` whose `T` the
  turbofish bound (`id::<string>("text")`). An owned `string` and an interpolated literal are still
  borrowed with `&`.

## [5.44.1] - 2026-11-14

### Fixed

- A tuple or array literal that is only read (`(make(), 1).1`, `[a(), b()][i].name`) released
  nothing it held, so every element moved into it leaked. The rest of the literal is now released
  once the element is read, and an array element read at a run-time index stays with its reader.
- A struct built only to be compared by a derived `==` or `!=`, used as a map lookup key
  (`m.get(make())`, `.contains_key`, `.remove`), or rendered by a `{x:?}` hole leaked the strings
  and collections it held. It is released once the comparison, lookup or rendering is done.

## [5.44.0] - 2026-11-14

### Changed

- A `string` records whether it owns its buffer in the top bit of its stored length, so every
  `string` position releases its buffer by the ordinary drop rules: a struct field, an enum
  payload, a by-value argument, a return value, a closure capture and a store through `&mut`. A
  literal in the same position owns nothing and is skipped. A `string` holds at most 2^63 - 1
  bytes.
- A view of a `string` nothing binds, such as `(a + b).slice(0..2)` or `(a + b).chars()`, keeps
  that string until the end of its statement, and a `for` over one keeps it for the whole loop.
  Binding, storing or returning such a view is now an error, `this borrow of a temporary may
  outlive its statement`. A view of a literal is not affected.

### Fixed

- An enum holding a `string` now releases it (BUG-082), a struct passed by value releases the
  strings it holds (BUG-085), and a store through a borrow releases the `string` it displaces
  (BUG-077, whose tensor half stays open).
- A function returning a literal on one path and an allocation on another, a `string` passed to a
  function value or captured from a parameter, a holder built by a call, a branch or a `loop`, a
  struct taken out of a collection through an `Option`, and a view of an unbound string no longer
  leak.
- A `match` on a field (`match h.opt { Some(s) => .. }`) or on an element at a run-time index
  released the payload twice, once through the arm's binding and once through the holder.
- An arm that binds nothing now releases a temporary scrutinee, so `f() ?? continue` and
  `if val None = f()` no longer leak what `f()` returned.

## [5.43.0] - 2026-11-14

### Added

- `.iter()` on an array, a slice or a `Vec<T>` returns `Iter<T>`, an iterator value yielding `&T`.
  Outside a `for` head, `m.keys()` and `m.values()` return `HashKeys<K, V>` / `HashValues<K, V>`
  for a `HashMap` and `BTreeKeys<K, V>` / `BTreeValues<K, V>` for a `BTreeMap`, yielding `&K` and
  `&V`, a `BTreeMap`'s in ascending key order. Each binds, passes to a generic
  `Iterator<Item = &T>` parameter, takes `.map`, `.filter` and `.enumerate()`, and returns from a
  function over a parameter's container. The container cannot be mutated or moved while one
  lives; one over a local cannot be returned or leave its block, and one over a temporary
  container is refused. `m.keys()` and `m.values()` outside a head were an error before.

### Fixed

- `&xs[i]` over a scalar element of a borrowed slice pointed at a copy in the borrowing frame, so
  a returned `&i32` read whatever the next call left on the stack. It now points into the slice.
- `func f(s: string) -> Chars { s.chars() }` compiled and returned an iterator over a released
  string. A `.chars()` over an owned local is now refused on return, as `.iter()` is.

## [5.42.0] - 2026-11-14

### Added

- `@test` marks a function of no parameters returning nothing as a test, and `neurc test file.nr`
  runs every test in the program's modules, each in its own process: a failing `assert` or any
  other panic fails only that test, and the rest still run. It prints `ok` or `FAILED` per test,
  the output of each failed test, and a summary, and exits 0 only when every test passed. A test
  file needs no `main`; a program's `main` stays callable from a test, and `compile`, `run` and
  `check` treat a test as an ordinary function. A test with parameters, a return value or generic
  parameters, or `@test` on a method or a struct, is a compile error.
- `std::testing::is_close(actual, expected, tolerance)` and `assert_close` compare `f64` values
  within a tolerance, absolute up to magnitude 1 and relative above it.

## [5.41.1] - 2026-11-14

### Fixed

- CI's clippy step passes again on Rust 1.100, whose `duplicated_attributes` lint now flags the
  lexer's repeated logos callbacks and priorities. The lint is expected on `TokenKind` alone, and
  an item that sat after a test module in the LLVM backend's codegen context moved above it.

## [5.41.0] - 2026-11-14

### Added

- The standard library is rooted at `std` and embedded in `neurc`, so a compiler binary needs no
  library files beside it. The prelude is the module `std::prelude`: `std::prelude::Option`,
  `import std::prelude::{Option, Some, None}` and `import std::prelude as pre` all reach the
  declarations a bare `Option` does, from every module. A `std.nr` beside the program does not
  shadow it.
- `import Device::{CPU}` imports a prelude enum's variants even when they are not bare by
  default, as an import does for any enum in scope.

### Changed

- `@no_prelude` takes the prelude's names away from the file that carries it, types and variants
  alike, and from no other file. A bare `Option` there is now an error that names the import to
  write. The standard library is still compiled with the program, so `.parse`, range values and
  `.chars()` keep working in the file that opted out, and the traits a `for` loop or `@derive`
  dispatch through (`Iterator`, `Clone`, ...) stay in scope. On the root file it used to remove
  the prelude from the whole program, and on any other file it removed only the variants.
- A root file may declare a name the prelude declares, such as its own `Result`, `Range` or
  `Map`, without taking the library's away from the rest of the program. The library's type keeps
  working everywhere (`?` in another module, `.parse`, range values, `.map` on an iterator), and
  a diagnostic names the root's with the file's name in front (`main::Result`).
- A panic inside a prelude body names `<std>/prelude.nr` instead of `<prelude>`.

## [5.40.0] - 2026-11-14

### Added

- A diagnostic in a program of several modules names the file it was raised in, with its line,
  column, source line and caret. Type, parse, lexical, named-argument and `@grad` errors in an
  imported module used to print their message with no location.
- A run-time panic, a failed `assert` or a checked-arithmetic, index or range-step trap reports
  the file, line and column of the module it is written in. One raised in an imported module
  used to report a position in the root file's coordinates, and one raised inside a prelude body
  (`OrderedF64::new` on NaN, a zero `.step(n)` on a range value) a line past the end of the
  program's file. A prelude body is now named `<prelude>` (BUG-155).

### Changed

- A lint warning is printed like an error: `warning[<lint>]: <message>`, then the file, line,
  column, source line and a caret. It used to print a byte range (`at 23..27`).
- A lexical error's message no longer repeats its byte position (`at position N`): the rendered
  location below it already gives the line and column.

## [5.39.6] - 2026-11-12

### Changed

- `async`, `await`, `parallel`, `spawn`, `defer`, `extern`, `static`, `macro` and `yield` are
  reserved words. A binding, field, function or type with one of those names is now a parse
  error, so no program can depend on a name its keyword will take (BUG-157). The editor grammar
  scopes them as keywords.

### Fixed

- A store into a field, tuple element or array element of a `Vec` element (`rows[i].name = "new"`,
  `rows[i].tag.1 = s`, `rows[i].pair[k] = s`) keeps the element's ownership intact. A string
  literal stored there was freed when the `Vec` was destroyed, which aborted the program with
  `free(): invalid pointer`, and whatever the store displaced was leaked, a `Vec` or a `Drop` value
  included.
- A store into a position below a run-time array index (`arr[k].name = "new"`,
  `arr[k].inner.name = s`, `grid[i][j].cells = v`) releases what it displaces and hands the
  position the new value's ownership. A literal stored there was freed at scope exit with the
  same abort, and the displaced value was leaked.
- A comma may follow the last element of a parameter list, a generic parameter list, a closure's
  parameters, an argument list or an array literal when the closing delimiter is on a later line
  (BUG-156). On one line it is still an error.
- `import Shape::{Circle}` inside a `module` block finds an enum the enclosing module imported.
  Before, the block had to spell the whole path, `import geometry::Shape::{Circle}`.
- A store below a place that already failed to type-check (`m[1].name = "x"` on a `HashMap`)
  reports the first error only, not a second one against `<error>`.

### Documentation

- Filed BUG-159: a trailing comma on one line is accepted in struct, enum, tuple, pattern and
  import lists, and refused in parameter lists, argument lists and array literals.

The VS Code extension is 1.3.2.

## [5.39.5] - 2026-11-12

### Documentation

- The editor guide and troubleshooting entry no longer tell readers to package and install the
  VS Code extension by hand. It is listed in the Extensions view as Neuro Language Support.

## [5.39.4] - 2026-11-12

### Documentation

- The architecture rules now say what the code does. A slice's `lib.rs` may hold its entry
  function's own body, and a slice has one public entry per driver use, each named in its
  `CONTEXT.md`. Filed BUG-158 for the slices that still break them and for the missing check.

## [5.39.3] - 2026-11-12

### Documentation

- Filed BUG-156: a trailing comma is refused after the last function parameter, call argument
  or array element, although struct fields, enum variants, tuples and `match` arms accept one.
- Filed BUG-157: `async`, `await`, `parallel`, `spawn`, `defer`, `extern`, `static`, `macro` and
  `yield` are still accepted as identifiers, so a program using one breaks when the keyword lands.

## [5.39.2] - 2026-11-12

### Fixed

- The editor grammar scopes struct fields, multi-line parameter lists and closure parameters
  (`|v: f32|`) like other parameters. Fields at the start of a line or right after `{` were left
  uncoloured while the ones after a comma were not.
- A prefix `&` or `*` (`&items`, `*at`) is scoped as a reference or dereference instead of a
  bitwise or arithmetic operator.
- An enum variant after a capitalised type (`Device::GPU(0)`, `Device::CPU`) takes the type colour
  instead of the constant colour. Module constants (`geometry::ORIGIN_SHIFT`) are unchanged.
- A lone `_` is scoped as a wildcard, and a method turbofish (`s.parse::<i64>()`) colours the
  method name like any other call.

The VS Code extension is 1.3.1.

## [5.39.1] - 2026-11-11

### Fixed

- The editor grammar scopes `once` in a closure parameter type (`f: once (T) -> U`) as a keyword
  instead of reading it as a call.
- The editor grammar scopes the prelude and compiler-known type names it missed (`StringBuilder`,
  `ParseError`, `Range`, `Rev`, `Step`, `Map`, `Filter`, `Enumerate`) as types, like `Vec`.
- The editor grammar highlights the operator traits the compiler recognises by name (`Rem`,
  `BitAnd`, `MatMul`, the `*Assign` family and the rest) with the other lang-item traits.
- A module segment before `::` (`geo::Point`, `shapes::Shape::Circle`) gets the namespace scope
  outside `import` too. A method turbofish (`s.parse::<i64>()`) is left alone.

The VS Code extension is 1.3.0.

## [5.39.0] - 2026-11-09

### Added

- Every module is a namespace, inline `module` blocks included. Two files may each declare a
  `helper`, private or exported, and each module's code reaches its own. Names only meet where one
  scope imports both, and that import is the error. An import may also not bind a name its module
  declares; rename either with `as`.
- Module paths in every position a name takes: a `match` pattern (`shapes::Shape::Circle(r)`), a
  struct literal with a base (`geo::Point { x: 2, ..base }`), an `impl` header
  (`impl geo::Drawable for Dot`), a trait bound, and `impl` / `dyn` types.
- A path written without `./` starts at the program's root directory, and `import ../shared::config`
  climbs above the importing file. The root file is reached from other modules by its name
  (`main::Config`).
- A local variable, parameter or pattern binding shadows an imported name or a module's own item,
  `as`-renamed imports included.
- `import Shape::Circle` imports a single variant.
- `export module name { }` makes an inline block reachable from outside the module that declares
  it; without `export`, only that module can reach it. A block sees the names of the modules around
  it, sibling blocks and private items included.
- A new example, `examples/modules/namespaces.nr`. The `telemetry` showcase also matches an enum and
  implements a trait through their module paths.

### Changed

- A name declared in another module is no longer in scope without an import or a path, and a root
  file's names are not in scope in the other modules. Code that relied on the old shared namespace,
  such as a `match` naming `Level::High` from another module bare, now writes the path or imports
  the name.
- A path such as `io::read` written in `utils/mod.nr` now means the root's `io.nr`, not `utils/io.nr`;
  write `./io` in an `import` for the file beside it.
- Derived `Debug` prints a type by its declared name (`Point`), wherever it is declared.

### Fixed

- A trait declared in one module now supplies its default methods to an `impl` in another module.
  Before, the impl lacked them and every call failed to type-check.
- A private function, type or constant is no longer reachable by its bare name from another module
  that imported the module declaring it (BUG-138).

## [5.38.3] - 2026-11-09

### Fixed

- Building from source against the apt.llvm.org or Homebrew LLVM failed to link with undefined
  `ffi_*` symbols since 5.38.1. Those LLVMs use libffi but leave it out of
  `llvm-config --system-libs`, and 5.38.1 had stopped inkwell from linking it. inkwell links
  libffi again. The release build instead installs libffi in its build image, where the linker
  drops it again because the release LLVM does not use it, so the prebuilt `neurc` still needs
  no libffi.

## [5.38.2] - 2026-11-09

### Fixed

- The release workflow's AlmaLinux 8 example gate reported every example with a pinned stdout as
  a mismatch. Its compare step called `cmp`, which comes with diffutils, and the bare image has
  no diffutils. It now compares SHA-256 checksums from coreutils, so the gate still needs nothing
  beyond `gcc`.

## [5.38.1] - 2026-11-09

### Fixed

- The release build of the prebuilt Linux `neurc` failed to link with `unable to find library
  -lffi`: inkwell asks for libffi on every non-Windows target, and the `manylinux_2_28` build
  image has none. The compiler never uses libffi, so inkwell's `no-libffi-linking` feature is now
  on. Tags up to 5.38.0 carry the old setting and cannot be built by the release workflow.

## [5.38.0] - 2026-11-08

### Added

- A prebuilt Linux compiler. Each GitHub Release carries `neurc-x86_64-unknown-linux-gnu.tar.gz`
  and its SHA-256 checksum: a `neurc` for x86-64 Linux with glibc 2.28 or newer that needs only a
  C compiler beside it, since LLVM, MLIR and libstdc++ are linked in. The archive also holds the
  license notices for the LLVM, MLIR and Rust code inside it. The installation guide and the
  README now start with the download.
- A release workflow that builds it in a `manylinux_2_28` container against a cached static LLVM
  and MLIR prefix (zlib, zstd and libxml2 off). It refuses a binary that needs any shared library
  beyond glibc and `libgcc_s`, a glibc symbol newer than 2.28, or any libstdc++ symbol. It
  attaches the archive only after every example compiles, runs and matches its pins in clean
  AlmaLinux 8 and Debian 13 containers that hold nothing but `gcc`, with a signed build
  provenance attestation that `gh attestation verify` checks. A manual run builds an existing
  tag and attaches to its release, or with `dry_run` only builds and checks.

## [5.37.3] - 2026-11-08

### Fixed

- A borrow held in a struct field, a tuple element or an array element now reaches the borrowed
  value for chained reads, stores and method calls. With `bag: &'a Bag` in a holder,
  `held.bag.items.len()`, `held.bag.items[0]` and `held.bag.items.push(x)` addressed the slot that
  holds the borrow instead of the `Bag`, so a read returned a stack address, and `held.bag.n = 9`
  through a `&'a mut Bag` overwrote the borrow itself and crashed. A read of a scalar field such as
  `held.bag.n` was unaffected, which hid the fault. A method returning `Held { bag: &self }` went
  through the same path.

### Changed

- Each `#[expect(clippy::too_many_arguments)]` states its reason.

### Documentation

- The llvm-backend `CONTEXT.md` states how a holder of borrow type is addressed.

## [5.37.2] - 2026-11-08

### Fixed

- A `break` value now carries its borrows to whatever holds the loop's value.
  `val r = loop { break &s }` left `r` holding nothing, so `s` could be moved while `r` still read
  it (BUG-151). A `break` that borrows a binding its own loop declares is refused as
  `'x' does not live long enough`. Such a program used to compile and read freed memory.
- A `&mut` moves instead of copying. `val b = a; val c = a` gave two live exclusive borrows of one
  value, and a `@derive(Copy)` struct holding a `&mut` copied the same way (BUG-149). A reference
  parameter reborrows a `&mut` argument for the call, so passing one binding to several calls still
  works. A `@derive(Clone)` on a struct holding a `&mut` now says the field is an exclusive borrow.
- Each iteration of a loop inside a `pool` releases its own `PoolAware` value. Every registration
  pointed at the binding's one stack slot and flag, so the sweep released only the last value
  (BUG-146). A registered binding now lives in its registration cell, one per evaluation.
- A temporary struct releases the `string` fields its construction allocated: when it is
  discarded, lent as `&self` or `&`, or read for a field, directly or through another field
  (`mk().inner.name`, `val r = mk().inner`). Only a struct holding a typed owner was released
  before, so a struct whose only owners are `string`s leaked them (BUG-150).

### Tests

- `map_iteration`'s hashed-walk test reduces its result in the program. It relied on the exit code
  being truncated to its low byte, which Windows does not do.

## [5.37.1] - 2026-11-08

### Fixed

- A `string` binding moved into an enum payload is no longer freed by the scope that declared it.
  `Option::Some(w)` returned from a function, or pushed into a `Vec` that outlives `w`, carried a
  buffer that scope had already released, so the reader printed freed memory (BUG-154). The
  payload now belongs to the enum, which does not release a `string` yet (BUG-082): the buffer
  leaks instead, including in the case that used to be right, an enum built and taken apart in
  one function.
- A generic struct literal whose type parameter no field names (`struct Tag<T> { n: i32 }`) takes
  its type arguments from the annotation or the return type it meets. It lowered the parameter to
  `void`, and code generation failed (BUG-153).
- A generic impl of a trait can name its own associated type: `type Item = T` with
  `-> Self::Item` failed to lower with `cannot resolve type annotation 'Self::Item'` (BUG-148).
- A statically shaped tensor holds at most 4294967295 elements, as an array does, and a shape past
  that is a type error naming it. The element count was an unchecked product, so
  `[4294967296, 4294967296]` wrapped to an empty tensor in a release build and panicked a debug
  one, and a shape below the wrap reached code generation (BUG-147).
- `zeros()`, `ones()` and `identity()` write their buffer with a loop at run time, as
  `random_normal` does. They built one LLVM constant per element and copied it out of `.rodata`, so
  the compiler's memory and the binary grew with the shape: a 10M-element `ones()` took 2.5 s and
  a 40 MB binary, and a large enough shape exhausted the compiler's memory (BUG-147).
- A method whose signature names its own type nested in itself (`func wrap(self) -> W<W<I>>`) now
  stops the type checker with a diagnostic at 128 nested instances, the depth lowering already
  enforced. The checker used to allocate until it was killed. The program is still refused
  (BUG-152).

## [5.37.0] - 2026-11-08

### Added

- `HashMap` and `BTreeMap` are now `for` heads, in the three receiver modes a `Vec` has.
  `for (k, v) in &m` binds `(&K, &V)`, `for (k, v) in &mut m` binds `(&K, &mut V)` so `*v += 1`
  writes the map, and `for (k, v) in m` moves each entry out and consumes the map; leaving such a
  loop early drops the entries it did not reach. A `BTreeMap` walks in ascending key order, a
  `HashMap` in no promised order. The key is never lent mutably.
- `for k in m.keys()` and `for v in m.values()` lend each key or value as `&K` / `&V` without
  copying, and take `.map`, `.filter` and `.enumerate()` like any `for` head.
- A pair head `for (a, b) in xs` now takes apart any two-element tuple item, so it works over a
  map, an array of pairs or a stored `Enumerate` value, not only over a head ending in
  `.enumerate()`. `_` skips a half.
- A type parameter can be a map key without a `Copy` bound:
  `func tally<K: Hashable + PartialEq>(keys: Vec<K>) -> HashMap<K, i32>` accepts `string` and
  struct keys, which move into the map.

### Changed

- `m.keys()` no longer builds a `Vec<K>` copy of the keys. It is a `for` head form only, as is
  `m.values()`; written anywhere else either is an error that suggests copying the keys out
  inside the loop. Code that wrote `for k in m.keys()` keeps working, with `k` now a `&K`.
- A pair head over an item that is not a two-element tuple is now reported by the type checker,
  which names the item's type, instead of by the parser.

## [5.36.0] - 2026-11-08

### Added

- A range written outside a `for` head or a slice argument is now a value. `val r = 0..n` and
  `0..=n` build the standard library's `Range<T>` over the bounds' integer type, which binds,
  passes and returns under its written type and is an iterator: a `for` loop, `for x in &mut r`,
  the adapter values and any `I: Iterator<Item = T>` parameter take it. `.rev()` returns a
  `Rev<T>` and `.step(n)` a `Step<T>`, so `func evens(n: i32) -> Step<i32> { (0..n).step(2) }`
  compiles. They walk exactly what the head forms walk, up to a type's last value and down to its
  first, and on a partly walked range they take what is left. A constant stride below one is a
  compile error; a zero stride computed at run time panics. A range value moves rather than
  copies. Written directly into a `for` head, `(a..b).rev()` and `.step(n)` are still the counted
  head forms.

### Changed

- `.rev()` and `.step(n)` on something that is not a range are now refused by the type checker
  instead of the parser, with the same message. On a range value they are its methods, so
  `for x in r.rev()` works when `r` is a `Range`.
- A labelled call of a method the standard library also declares now binds against the
  program's own method's parameter names, so a program's `step(add:, times:)` keeps working
  beside `Range::step`. An unlabelled call of such a name is left for the type checker.

### Fixed

- `OrderedF32::new` and `OrderedF64::new` now refuse `NaN`. They compared the value with itself,
  and `NaN != NaN` is `false` like every comparison with `NaN`, so a `NaN` key got in.

## [5.35.0] - 2026-11-08

### Added

- `.map(f)`, `.filter(p)` and `.enumerate()` on an iterator now return values: the standard
  library's `Map`, `Filter` and `Enumerate`. A pipeline can be bound, passed to a function and
  returned under its written type, for example
  `-> Map<Filter<Count, i32>, i32, i32>`. It is itself an iterator, so adapters chain and a `for`
  loop drives it. The function moves into the adapter: a closure that writes what it captured can
  drive one, and a closure that can run only once is refused. `.filter`'s predicate takes a borrow
  of each element. `.enumerate()` yields `(position, value)` pairs. A type parameter bounded by
  `Iterator<Item = T>` takes the adapters too. Written straight into a `for` head, the three are
  still the head forms folded into the loop, over arrays and ranges as before.

### Fixed

- A type parameter bounded by `Iterator<Item = T>` is now a `for` head inside the generic
  function, by value or through `&mut`. It used to be refused as not iterable.

## [5.34.1] - 2026-11-08

### Changed

- The license is now the Neuro Shared Source License v2.2. It says outright that source code you
  write in Neuro is yours, and it grants the runtime and standard library code the compiler puts
  in each binary for any use, with no attribution or source obligation. Examples and
  documentation samples may be copied into your own code. The compiler may be used for any
  purpose short of redistributing it or offering it as a service, so a sole developer selling
  programs needs no commercial license. Output from compiling the compiler's own source stays
  under the license, the program exemptions survive termination, and later versions of the
  license cannot narrow them. Contract claims no longer cite trade secret or breach of confidence,
  and the court and arbitration clauses no longer contradict each other.
- The editor extension is 1.2.1 and carries the new license.

## [5.34.0] - 2026-11-07

### Added

- A closure that borrows is now a value like a struct holding a reference. It can be stored in a
  field, tuple, array or enum payload, assigned to a binding its borrowee outlives, and returned,
  and whatever holds it holds its borrows.
- A function can return a closure over its function-typed parameters, so `compose(f, g)` works
  without `move`, and its result holds what its arguments borrow. A plain or `once` function-typed
  parameter can be returned and stored too. A `mut` one stays in the call, and so does a closure
  holding a reference that came in through a parameter.

### Changed

- A closure that reads an `Fn` value now copies it rather than borrowing it, so a `mut` binding of
  function type can be reassigned while such a closure lives. The closure keeps the old value.

### Fixed

- A block, a `match` arm or a closure body could yield a borrow of its own binding:
  `{ val s = make(); &s }` compiled and read freed memory, as did a struct around the borrow and a
  method's reference into a local. It is now `'s' does not live long enough`.
- A generic call did not store into its `&mut` argument: `put(&mut slot, &s)` with `slot: Slot<T>`
  left `slot` holding nothing, so `s` could die first. It now takes the borrows.

## [5.33.0] - 2026-11-07

### Added

- A closure without `move` takes a capture by value when its body moves it out: `|| consume(s)`
  moves `s` in and can be called once, while the closure's other captures keep their weakest mode.
  A closure that only moves its captures owns them and can be returned. This replaces the
  diagnostic that asked for `move`.

### Fixed

- A `once` closure could be handed to a built-in that calls per element (`.map`, `.filter`, `.zip`,
  `.reduce`), which ran its body again on every element and released a moved capture each time.
  It is now refused.
- A closure's result did not move what it named, so `|| n` borrowed `n`, and each call yielded the
  same value: a `Drop` value was released once per call and once more by its owner. A capture the
  closure ends with is now moved out, with or without `move`, and the closure can be called once.
- A function that captured a `string` parameter by value into a closure it returned left its
  caller free to release the argument on return, so the closure read freed memory. The argument
  now stays with the closure.

### Known issues

- A `string` argument captured by value, or a capture a function value hands back, leaks its
  buffer rather than being released.

## [5.32.0] - 2026-11-07

### Added

- A shared reference meets `T: Copy` and `T: Clone` bounds: `dup(&n)`, `dup::<&i32>(&n)` and a
  `Slot<&Record>` with `impl<T: Clone> Slot<T>` all compile. `.clone()` on a value declared `T`
  copies the reference, and only a receiver declared as a concrete borrow reaches the referent's
  `clone`. A `&mut T` meets neither bound.

### Fixed

- A `Vec` or map that a generic call built from a reference type did not hold the borrow, so it
  could outlive the value it pointed at. It is now tracked like any other value holding a borrow.
- A generic function with a `Vec<T>` or map parameter, `&Vec<T>` included, failed in lowering with
  `cannot resolve type annotation 'T'`.

### Known issues

- BUG-148: a generic impl cannot name its own associated type as `Self::Item`.
- BUG-149: a plain binding copies a `&mut`, so two exclusive borrows of one value can be live.
- BUG-150: a field read off a temporary struct leaks the struct's `string`.

## [5.31.3] - 2026-11-07

### Changed

- The end-to-end suite shares its helpers through `compile_harness` instead of a copy per test
  file. The two differential tests share theirs through `tests/differential_harness`.
- `neurc compile --help` now lists `--emit` before `-O`, because `compile` and `run` take their
  build flags from one shared definition. The flags themselves are unchanged.

## [5.31.2] - 2026-11-07

### Fixed

- A store to an outer binding kept the arena when an inner scope of the `pool` had declared the
  same name, so the value dangled after the block. Pool locals are now tracked by storage.
- A zero-size allocation with the arena exactly full returned the chunk's limit, which the
  release wrapper passed to libc `free`, aborting the program.
- The bump allocator now refuses a request whose `used + size` wraps, and hands it to libc.
- A format or collection helper first built inside a `pool` body no longer allocates from the
  arena for every caller in the program.

### Known issues

- BUG-146: only the last iteration's `PoolAware` value is released when a loop inside a `pool`
  registers one per iteration.
- BUG-147: `neurc` exhausts memory compiling a tensor with an enormous static shape.

## [5.31.1] - 2026-11-07

### Added

- `()` is the unit type and value, so `Result<(), E>` and `Ok(())` work, and `-> ()` means no return value (BUG-139).
- `@derive(Clone)` clones field by field: a `string`, a tensor, and a tuple, array or newtype holding them or a struct with a `clone` of its own (BUG-098).
- A borrow of an owning temporary can be passed to a call: `size(&(a + b))`, `first(&make())`. The statement releases it (BUG-132).
- A `string` binding or field coerces to `&dyn Debug` and `&dyn Hashable` through `&s` (BUG-126).
- `val [first, ..] = s else { ... }` over a slice.

### Changed

- `CPU` and `GPU` are no longer bare names: write `Device::CPU` and `Device::GPU(n)`. Only `Option`'s and `Result`'s variants are bare (BUG-140).
- `&self` on a struct or an enum passes the receiver's address.

### Fixed

- A reference into `self` returned from a `&self` method pointed at the callee's dead frame (BUG-130).
- A method's reference into an owned local receiver could be returned (BUG-128). A result that borrows a temporary receiver can no longer be bound, stored or returned, and such a receiver now lives to the end of its statement.
- `val ... else` over a call result leaked an owning payload, on a hit and on a miss (BUG-142).
- A discarded fresh value that owns something was never released (BUG-144).
- A by-value `for` over an array leaked every `string` element, and on `break` or `return` every element it had not reached (BUG-124).
- A gradient could land on the host for a device parameter. `.backward()` now puts it on the parameter's device (BUG-143).
- A `val ... else` binding could not shadow a name of its block (BUG-145).
- A `@kernel` call in a `@grad` body gets a message naming it, not `an expression statement`.

### Documentation

- The autodiff and ownership references drop their notes on these bugs, and `docs/BUGS.md` loses their entries.

## [5.31.0] - 2026-11-07

### Added

- Operator traits work on every type. A non-`Copy` struct, enum, newtype or generic instance may `impl Add` and the rest, and `a + b` moves both operands as `a.add(b)` would. `impl Mul<&M> for M` takes `a * &b`, which leaves the right operand with its owner.
- `impl PartialEq` needs only `eq`, and `impl Comparable` only `lt`: `ne`, `le`, `gt` and `ge` are inherited, and an impl may still write its own. A derived `PartialEq` and the built-in types answer `.ne()`, and the built-in orders answer `.lt()`, `.le()`, `.gt()` and `.ge()`.
- `x OP= y` updates in place through a user `*Assign` impl, on any place: `AddAssign`, `SubAssign`, `MulAssign`, `DivAssign`, `RemAssign`, `BitAndAssign`, `BitOrAssign`, `BitXorAssign` and `ShlAssign`. The impl wins over the by-value trait, and the value is evaluated before the place is borrowed.

### Changed

- The right operand of a by-value operator follows the method's signature. `a * b` is refused when the impl takes `rhs: &M`, and a literal takes the parameter's type, so `v * 2.0` reaches an `impl Mul<f32>`.
- An operator impl must have its trait's shape and write each required method. A `func add(&self, ...)`, a by-value `rhs` on `eq` and an `impl PartialEq` without `eq` were accepted before and are now rejected.
- A `T: Comparable` bound is checked at the call, so `smaller(1.5, 2.5)` is rejected: an integer or `char` meets it, and a float does not.

### Fixed

- `<`, `<=`, `>` and `>=` are accepted on a `T: Comparable` parameter, along with its `.lt()` family (BUG-141).
- `a + r` with `r: &V` on an `impl Add<V>` stopped the compiler with an LLVM verification error. It is now a type mismatch, as `a.add(r)` is.
- `a * &b` on an `impl Mul<&V>` passed a reference to the reference, so the method read the wrong memory. `a == &b` took the same path.

### Documentation

- `docs/BUGS.md` gains BUG-144 (a discarded call result that passes a parameter through is never released).

## [5.30.2] - 2026-11-07

### Changed

- The roadmap moves the standard library ahead of the remaining tensor type work, so file input, `.safetensors` reads and a first training run from a file come first. A prebuilt Linux compiler moves up with them.
- `.safetensors` reads are specified to copy into an ordinary tensor rather than map the file, and a gradient to live on its parameter's device.

### Documentation

- The autodiff reference states what `@grad` does on each device, and says the gradient slot API is planned to be replaced.
- The installation guide no longer claims CI ships release binaries. It does not yet.
- `docs/BUGS.md` gains BUG-142 (`val ... else` over a call result leaks an owning payload) and BUG-143 (a device parameter's gradient can land on the host), and BUG-082 records that `Result<string, E>` hits it.

## [5.30.1] - 2026-11-06

### Fixed

- `showcase/shape_traits` returns its total `% 256`. It returned 655 and relied on Linux keeping only the low byte of an exit code, so the example test failed on Windows, which keeps the full value.

## [5.30.0] - 2026-11-06

### Added

- **Supertraits.** `trait Priced: Named + Source<Item = u32>` requires each listed trait of every implementor. A default method calls their methods, `T: Priced` reaches them and meets a bound naming them, and `&dyn Priced` calls them through its vtable. A derive counts as an impl, and a generic impl holds per instance.
- `SupertraitCycle`: a trait that reaches itself through its supertrait list.

### Changed

- The prelude writes `trait Copy: Clone {}`, so `T: Sub` with `Sub: Copy` copies, and the checker's `Copy` / `Clone` rule is gone.
- `&dyn Copy` is refused. `Copy` now has `Clone` as a supertrait, whose `clone` returns `Self`, and a trait is object-safe only if its supertraits are.
- `showcase/shape_traits` adds a supertrait, so its exit code reads 143.

## [5.29.0] - 2026-11-06

### Added

- **Generic trait methods.** A trait method declares its own type parameters, with bounds, a `where` clause and `impl Trait` parameters: `func label<U>(&self, value: U) -> (bool, U)`. An implementor declares the same list up to renaming, a default method carries it into each implementor, and a call through `T: Trait` infers the parameters or takes a turbofish. A trait declaring one is not object-safe.

### Changed

- `GenericMethodInTraitImpl` now covers `Drop` and operator-trait impls only. On any other trait, an impl method whose parameters differ from the declaration is `TraitMethodSignatureMismatch`.
- `showcase/typed_channels` and `structs/generic_methods` call a generic trait method through a bound.

### Fixed

- A by-value `self` method called through a bound did not move the receiver, so `t.eat() + t.eat()` compiled and used a moved value.
- `T: Source<Item = U>` was compared against the name `U`, so every call with a concrete `Item` was refused. It now compares against what the call inferred for `U`.
- A `Trait<Assoc = T>` bound refused every enum and newtype implementor.
- An import rename did not reach a bound on a method's own parameter: `func g<U: Tg>` after `import lib::{Tag as Tg}` reported `struct 'U' has no method`.
- A method's own parameter now shadows a `type` alias of the same name. The alias was expanded over it, so `U` meant `i32` in the method's signature.

## [5.28.4] - 2026-11-05

### Added

- `examples/showcase/train_predict.nr`: a `@grad` fit trained on the CPU, then a `@gpu` prediction from the learned weights.

### Changed

- The README opens with a plain-language "What Neuro is" section, written for readers new to compilers and AI.
- The README demo GIF is re-recorded around `train_predict.nr`. It now shows Neuro source, a shape error caught at compile time, and a GPU prediction.

## [5.28.3] - 2026-11-05

### Fixed

- The string parse debug test failed on Windows, where text-mode stdout writes `\r\n`. It now normalizes line endings like the other output tests.

## [5.28.2] - 2026-11-05

### Added

- The docs hygiene gate fails on a quoted `inkwell` or `melior` version and on a `neuro-language-support/LICENSE` that differs from the root `LICENSE`, and it now scans `CONTRIBUTING.md`.
- `.gitattributes` stops GitHub counting `.nr` files as Noir and marks the generated `.ll` runtimes.
- `DESIGN.md` says who Neuro is for and adds reproducibility as a design principle.
- `neuro-language-support/README.md`.

### Changed

- `CONTRIBUTING.md` links to the install recipes, crate layout and PR checklist instead of copying them, and gains the versioning rule, the full gate list and a table of `tools/`.
- The claim form and `CONTRIBUTING.md` no longer ask for a roadmap line, which contributors cannot see. They name Quick Roadmap goals.
- GPU benchmark internals moved from the README to `benchmarks/README.md`, and the alpha memory note is shorter.

### Fixed

- `neuro-language-support/LICENSE` carried older text under the same version number. It is now a copy of the root `LICENSE`.
- A typo in the heading of section 16.2 of the `LICENSE`.
- This file claimed Semantic Versioning, which the roadmap-based numbers do not follow.
- `.gitignore` silently ignored any file or folder named `core`, `core.rs`, `build`, `out`, `release` or `result` anywhere in the tree. Those patterns are now anchored.
- `DESIGN.md`: the shape-mismatch example multiplied two compatible matrices, a named function's return type is not inferred, finite differences are a test-suite check rather than a compile step, and the GIL bullet now covers free-threaded CPython.
- `SECURITY.md` named `miette`, which the compiler does not use, and left out the MLIR backend.
- `CONTRIBUTING.md` and the PR template claimed a DCO check in CI, and `AGENTS.md` claimed CI enforces `cargo audit`. Neither job exists.
- The README, `AGENTS.md` and `CONTRIBUTING.md` quoted an old `inkwell` version, and the `AGENTS.md` pipeline left out three stages.
- The README's Ubuntu recipe matches what CI installs and sets, and its shell-profile advice now includes the `prefix=` line the `export` depends on.
- The `llvm-backend` docs said a tensor or collection held in a struct field is not freed. Both are.
- `docs/README.md` described GPU support as just begun, and one link in the generics reference had a dead anchor.

## [5.28.1] - 2026-11-05

### Changed

- CI jobs no longer wait on each other: tests, benchmarks, the release build and coverage all start at once. Only `windows_toolchain` still gates the jobs that need its LLVM prefix.
- The test job builds with line tables instead of full debuginfo, and the Windows leg links with `rust-lld`.
- `cargo fmt` runs before LLVM is installed, so a formatting failure reports in seconds.
- Coverage keeps its restored dependencies instead of rebuilding them, and the nightly leg no longer saves a cache it would rarely restore.
- `actions/cache` is pinned by SHA in the `setup-llvm` action, like every other action.

### Fixed

- CI now runs doctests. `--all-targets` had been skipping them, while the local gate ran them.

## [5.28.0] - 2026-11-05

### Added

- **`.parse::<T>()` on strings.** `"42".parse::<i32>()` reads text as any integer type, `f16`, `bf16`, `f32`, `f64` or `bool`, and returns `Result<T, ParseError>`. The receiver is read, not moved.
- **`ParseError`** joins the prelude, with variants `Empty`, `Invalid` and `OutOfRange` and a `Debug` impl for `{e:?}`. The variants keep their `ParseError::` prefix. A program with its own `ParseError` still compiles, and only a `.parse` call in it is refused.
- A float is rounded once, directly to `T`, by an exact conversion linked into programs that call `.parse`. Text just past a midpoint of `f16` or `bf16` lands on the right side, and every platform gives the same bits.

### Changed

- `showcase/settings_loader` uses `.parse::<i32>()` in place of its hand-written digit scanner.

### Fixed

- A `string` parameter that a function only read under a `match` or `??` leaked the caller's owned argument: `match s.len() { ... }` counted as keeping the buffer. Reading it there now counts as a read.

## [5.27.1] - 2026-11-05

### Fixed

- Two advanced pattern tests failed on Windows: their programs returned 321 and 323 from `main` and
  expected the exit status to wrap at 256, which only POSIX does. Each program now reduces its own
  result, as the rest of the suite does.

## [5.27.0] - 2026-11-04

### Added

- **Patterns nest.** A variant payload, a struct variant field (`Shape::Rect { w: 1, h }`) and an array element take any pattern, so one arm can test a value or another enum: `Ok(Some(0))`, `Wrap::Pair(Tok::End, _)`. A struct variant pattern may end in `..`.
- **Alternatives bind.** `Tok::Num(x) | Tok::Neg(x) => x` is one arm with one body, as long as every alternative binds the same names at the same types. A failed guard moves on to the next alternative.
- **`@` bindings.** `n @ 1..=9` binds the value a pattern tested, at any depth. Over a value that is not `Copy`, the pattern after `@` may not bind anything.
- **Array patterns in `match`.** `[first, second, ..rest]` matches a `[T; N]` or a borrowed `&[T]`, in `match`, `if val` and `while val`. A `&[T]` tests its length, and `..rest` is a shorter slice. Over `[T; N]`, `..rest` is a shorter array and a pattern that cannot fit is a compile error.

### Changed

- **Exhaustiveness reads inside patterns.** `Some(Some(x))`, `Some(None)` and `None` cover an `Option<Option<T>>`, and a gap is reported by the value no arm takes: ``no arm matches `Option::Some(Option::None)` ``. A match too complex to verify is an error.
- **A borrow is matched through at every level.** `Some(Kind::Num(n))` over `Option<&Kind>` tests the `Kind`, and `val Some(x) = r else { ... }` accepts a `&Option<T>`. Nothing that owns may be bound past the borrow.
- A float or `string` literal inside a payload now says to compare in a guard.

## [5.26.3] - 2026-11-04

### Changed

- inkwell comes from its crates.io 0.11 release instead of a git commit, now that a release supports
  LLVM 23, and the lockfile moves every dependency to its latest compatible version. All eleven
  benchmark programs compile to byte-identical executables before and after.
- The Neuro benchmarks use `for` over ranges, `for x in &v` in `vector_sum`, and a literal `0.5` in
  the `gpu_mlp` body in place of a `half` parameter. Timings are unchanged: a re-run of every
  benchmark stays within run-to-run noise of the published tables, which are left as they are.

## [5.26.2] - 2026-11-03

### Fixed

- A `val` or `mut` with no `= value` is a parse error at the declaration. `mut z: i32` passed
  `neurc check` and then stopped the build with an internal error (BUG-134).
- A function-body `const` ends with its block, as a `val` does. Another function or code after the
  block could name it and the build then failed with an internal error, and two functions could not
  each declare a constant of the same name (BUG-135).
- A module `const` may read one declared after it. The backend folded constants in source order and
  stopped with "undefined variable"; it now folds them in dependency order, and a constant whose
  initializer reads itself, directly or through other constants, is a type error (BUG-136).
- Struct, enum, newtype and trait names share one namespace, and a type alias may not reuse one
  declared in its file. Two declarations of one name compiled, and which one a use reached
  depended on the syntax of the use (BUG-137).
- `(k.f)(x)` calls the function stored in field `f`. It failed to build with `undefined function
  K__f`, and when `K` also had a method `f`, it called the method instead (BUG-118).
- A generic `&[T]` parameter takes an array, a `Vec` or a slice, by inference or turbofish, in a
  generic function, method or associated function, and a `&[T]` in a method of a generic `impl` is
  substituted with the instance. A generic function's `&dyn Trait` parameter takes a reference to
  an implementor, as a non-generic one does (BUG-129).
- A borrow an inner call takes ends when that call returns, if its result cannot carry the borrow.
  `take(len_of(&key), key)` was refused with "cannot move out of 'key' while it is borrowed"
  (BUG-127).
- A call inside a `pool` to a closure that captured an outer binding by `&mut` is judged like a call
  with a `&mut` argument. The closure could store an arena value into the binding, which then read
  memory a later pool reused (BUG-117).

### Documentation

- BUG-124 is restated: a `for` over an array of `string` leaks every element, not only the last.
  The root cause is confirmed in the emitted IR.

## [5.26.1] - 2026-11-03

### Fixed

- A borrowed literal passed to a reference parameter has the parameter's type. `g(&5)` against
  `&i64` stored the literal as an `i32` and lent that 4-byte slot, so a debug build read the
  other half from the stack and computed a wrong answer; `&1.5` against `&f32` and `&200`
  against `&u8` were wrong the same way. An optimized build happened to be right.
- A call through a function-typed parameter reaches the parameter when a generic function of the
  same name is declared. The checker resolved the generic function first, so declaring any
  `func f<T>` broke programs that never called it: the prelude's `Option::map` takes a parameter
  named `f`.
- BUG-092 (a struct returned from a function never released its `string` fields) no longer
  reproduces under LeakSanitizer, including a field moved out of the result and a field filled
  from a literal. An earlier ownership change fixed it; its entry is removed and a regression
  test pins it.

### Documentation

- The language reference is reorganized. Two new pages, Ownership and Borrowing and Generics and
  Traits, collect material that was split across Types, Variables, Functions and Structs. Structs
  now covers enums, and string interpolation and triple-quoted literals moved from Expressions to
  Strings.
- Every page in `docs/` is checked against the compiler. Its snippets run under `neurc`, its
  quoted diagnostics are the text `neurc` prints, and stale claims and generic advice are gone.
  The compiler component pages share one outline.
- The `examples/` header comments were checked against their programs and tightened, the
  showcase index is grouped by theme with one line per program, and the README capability table
  is back to one line per row.
- Filed BUG-134 to BUG-138: a binding with no initializer, a function-body `const` read outside
  its block, a `const` reading a later one, an enum and a struct sharing a name, and a private
  function reachable by its bare name after `import`. The first three pass `neurc check` and then
  stop the build with an internal error.
- Code comments no longer use em dashes.

## [5.26.0] - 2026-11-03

### Added

- `if val PATTERN = value { ... }` runs its block only when `value` matches, with the
  pattern's names bound inside it. With an `else` it is a value, like `if`; links chain with
  plain `else if` conditions in any order.
- `while val PATTERN = value { ... }` evaluates `value` before every pass and stops at the first
  one that does not match. It is a `while`: `break`, `continue` and labels work, and `break`
  carries no value. Both forms take any pattern a `match` arm takes.

## [5.25.0] - 2026-11-03

### Added

- `.abs()` on a signed integer returns its absolute value as the same type. `MIN.abs()` does
  not fit, so it overflows exactly as `-MIN` does: a panic in a debug build, `MIN` in a release
  one. It also works in a `@kernel` body. An unsigned integer has no `.abs()`.

### Changed

- `~a` on a user type dispatches through `impl BitNot` and its `bitnot` method, matching the
  operator table. The trait used to be `Not` with a `not` method; an `impl Not` is now
  an unknown trait, since `!` is never overloadable.
- `(x,)` is a compile error, in an expression and in a type: a tuple has zero or at least two
  elements, so one value is written as itself. The expression form used to build a tuple of one.
- A warning prints the lint's `snake_case` name, `warning[prefer_loop_over_while_true]`, the
  same name `@allow(...)` takes. It used to print a kebab-case spelling `@allow` rejected.

## [5.24.0] - 2026-11-02

### Added

- Bitwise compound assignment: `x &= m`, `x |= m`, `x ^= m` and `x <<= n` on any place
  an arithmetic compound assignment takes (a binding, a field, an element, a tuple element,
  the referent of a `&mut`). On an integer each is `x = x OP rhs`, and a user type reaches
  its `BitAnd` / `BitOr` / `BitXor` / `Shl` impl the same way. There is no `>>=`, since `>>`
  is composition and the right shift is `.shr(n)`.
  A tensor has no bitwise operators, so the four forms are a type error on a tensor target.
- The editor grammar highlights the four new operators as compound assignments.

## [5.23.1] - 2026-11-02

### Security

- The benchmark harness lock (`benchmarks/uv.lock`) moves `filelock`, a PyTorch
  dependency, from 4.0.9 to 4.2.6, past the lock-file race and symlink advisories fixed
  in 4.2.1.

## [5.23.0] - 2026-11-02

### Changed

- `@` shares a precedence row with `*`, `/` and `%`, as in Python, so a mix of them
  groups left to right. `x * 0.5 @ w` now halves `x` and then contracts, where it used to
  read `x * (0.5 @ w)` and was rejected. `a @ b * c` still scales the product, `a @ b + c`
  still adds to it, and `a @ b as T` still casts the right operand.

## [5.22.0] - 2026-11-02

### Changed

- Loop labels take the lifetime spelling: `'outer: for ...`, `break 'outer` and
  `continue 'outer`, with `break 'outer value` carrying a value out of a labeled `loop`.
  The bare form `outer: for` / `break outer` is gone, and a label written without its
  quote is rejected with a message showing the quoted spelling.
- `break name` is always a value, even inside a loop labeled `'name`: the quote is what
  marks a label, so a label and a binding may share a name without clashing.
- An undefined label is reported in its quoted form: ``use of undefined loop label `'b` ``.
- The editor grammar scopes `'outer:` and `break 'outer` as labels rather than lifetimes.

### Added

- A label on anything but `for`, `while` or `loop` is a parse error. A nested loop may
  reuse an enclosing label; `break` and `continue` then target the innermost loop carrying
  it.

## [5.21.0] - 2026-10-29

### Changed

- A `mut` or `once` function value moves instead of copying: after `val g = f`, a use of `f`
  is a use of a moved value. Only a plain `(T) -> U` value still copies. Copies of a `mut`
  closure used to share one environment, so a call through one copy could write it again,
  through another copy, while the first call was still running.
- A function value passed to a plain or `mut` function-typed parameter is lent for the call
  and the caller keeps it: `apply(f, 1); f(2); apply(f, 3)` compiles for a `mut` closure, and
  every write lands in the same environment. A `once` parameter still consumes its argument.
- Calling a `mut` function value, or lending it to a `mut` parameter, borrows it exclusively
  until the call returns. `f(|| f())` and `twice(f, f)` are refused; `f(f(1))` is accepted,
  since the inner call returns first. A closure that calls or lends a `mut` value it captured
  is `mut` itself and holds that value exclusively while it lives.
- A `mut` function value reached through a shared `&` borrow, such as a field read through
  `&self`, is refused when called or lent (`MutFunctionThroughSharedBorrow`).

## [5.20.2] - 2026-10-29

### Fixed

- A store into a moved-out field, tuple element or literal array element refills it
  (BUG-133): `val s = p.name` then `p.name = v` compiles, and `p` may be read whole again
  once every place that left is back. A store into the place of a moved holder, or below a
  moved field, is still a use of a moved value. An `if` with an `else`, or a `match`, whose
  every arm refills a place leaves it owned; one arm alone does not.
- A `string` binding stored into a field, tuple element or array element (`e.label = s`)
  hands its ownership to the position instead of leaking its buffer (BUG-131).
- A holder moved out of a field (`val inner = o.inner`) takes ownership of its `string`
  positions instead of leaking them.
- A `string` built by a branch with a literal arm (`val s = if c { a + b } else { "lit" }`)
  releases its buffer when the allocating arm ran; it used to leak it.
- A shared borrow of a `Copy` temporary may be passed to a call (`id(&1)`,
  `norm(&Point { x: 3, y: 4 })`), as the language reference allows. A call that could keep
  the borrow, in its result or through a `&mut` argument, refuses it with the new
  `TemporaryBorrowEscapes` diagnostic. BUG-132 stays open, narrowed to owning temporaries.

### Changed

- A generic enum's tuple variant is a function value wherever a function type is expected
  of it: `o.map(Option::Some)`, `apply(Wrap::Two)`,
  `val f: (i32) -> Option<i32> = Option::Some`. With no function type to name its instance,
  `val f = Option::Some` is still an error.

## [5.20.1] - 2026-10-29

### Fixed

- A chained tuple index needs no parentheses: `t.0.1` reads and writes element `1` of
  element `0`, as `(t.0).1` does. The lexer took `0.1` as a float and the parser stopped
  with "expected field name". A plain `digits.digits` float right after a `.` now lexes as
  two indices; anywhere else it is still a float.

### Changed

- `docs/BUGS.md` lists two new open defects: BUG-132, a borrow of a temporary passed to a
  call (`id(&sq(2))`) is refused, and BUG-133, a moved-out field or tuple element cannot be
  assigned back. BUG-077 also notes that a `string` stored through a `&mut` is copied and
  the copy leaks.

## [5.20.0] - 2026-10-29

### Added

- A tuple element is an assignment target: `pair.0 = 7` and `pair.1 += 1` write a `mut`
  tuple in place, at any depth (`(t.0).1 = 9`), held in a struct field, an array or a
  `Vec` (`cells[i].0 = v`), and through a `&mut (A, B)` parameter (`r.0 += 1`). A closure
  that assigns one captures the tuple like a field write does. A `string` element releases
  the value it displaces.

### Changed

- Assigning to a newtype's `.0` is now a type error that says to rebuild the whole value
  (`m = Meters(v)`). Before, it was a parse error. The parse error for a target that is not
  a place lists `pair.0` among the forms that are.
- `examples/showcase/grid_update.nr` tracks the grid's lowest and highest cell in a tuple
  field, widens a `(min, max)` tuple through a `&mut` parameter, and counts its raises in a
  tuple captured by a closure.

## [5.19.2] - 2026-10-28

### Added

- Unit tests for the shared AST and HIR helpers whose contracts are easy to break
  silently: `Place::root` through parens, tuple indices and dereferences (and `None` for
  a temporary), `Pattern::binding_names` order across nested payloads, and tensor type
  equality ignoring axis names.

## [5.19.1] - 2026-10-28

### Fixed

- The README install steps predated MLIR being built into every compiler. The Ubuntu and
  macOS recipes now install the MLIR packages and export all three prefixes, and Arch and
  Windows point to the installation guide's source build.
- Comments and docs still said a kernel needed a `neurc` built with `--features mlir`, a
  feature that no longer exists. They now say a Linux `neurc`, which is what the example
  harness checks. The MLIR backend page also dropped its "Experimental" title.
- The `ast-types` context note named a re-export module in `syntax-parsing` that does not
  exist, and the LLVM backend page pasted two function signatures instead of linking them.
- `docs/BUGS.md` listed a `Copy`-bounded generic impl that emitted nothing for a scalar or
  tuple argument. It builds and runs, so the entry is gone and a regression test pins both
  argument shapes.
- Four section-divider comments in test files are removed.

## [5.19.0] - 2026-10-28

### Added

- `for x in &xs` binds each element as a `&T`, and `for x in &mut xs` as a `&mut T` that
  writes the element in place: `*x += 1`, `x.count = 0` and a `&mut self` method call on
  `x` all reach the array, `Vec` or slice being walked. This holds for every element type.
  A slice head binds `&T` over a `&[T]` and `&mut T` over a `&mut [T]`. The head stays
  borrowed for the whole loop, so the body cannot push to the `Vec` it walks.
- `for x in &mut it` drives a protocol `Iterator` in place. A `break` leaves `it` where it
  stopped, and a later loop over it carries on from there.

### Changed

- `for x in v` consumes a `Vec` whatever its element type, so `v` cannot be used after the
  loop; write `for x in &v` to keep it. An array of `Copy` elements is itself `Copy`, so
  a by-value loop over one still leaves it usable.
- A borrowed loop variable is a reference, not a copy of the element. Operators and method
  calls read through it, but code that passes it on where a `T` is expected now needs `*x`.
  An adapter's function over a borrowed head takes `&T` (`(&v).map(|x: &i32| ..)`).
- `examples/showcase/inventory_ledger.nr` restocks its items in place through
  `&mut items` and prints the restocked weight. `examples/types/arrays.nr` doubles its
  elements through `&mut data` and exits with 11.

## [5.18.2] - 2026-10-25

### Fixed

- Two `collection_elements` tests failed on Windows CI. The drop-order test
  compared raw stdout, which carries `\r\n` line endings on Windows; it now
  normalizes them like the rest of the suite. The readers-and-takers test
  exited with 3344, which Windows reports in full; the program now reduces its
  total modulo 256 so every platform reads 16.

## [5.18.1] - 2026-10-24

### Fixed

- `showcase/incident_desk.nr` exited with 267, which Linux truncates to 11 and
  Windows reports in full, so the examples test failed on Windows CI. Its exit
  total now stays under 256 and reads 33 on every platform.

## [5.18.0] - 2026-10-24

### Added

- A `Vec`, `HashMap` or `BTreeMap` element may be any sized value: a struct, a
  `StringBuilder`, a tensor, another collection (`Vec<Task>`, `Vec<Vec<i32>>`,
  `HashMap<string, Vec<string>>`). The collection owns what its slots hold. A reference or a
  function value is still refused.
- `v[i]` names the slot in place: `v[i] = x` writes it, `v[i].field = y` and `v[i].method()`
  work on it, and `v[i][j]` reaches into a nested collection. Overwriting, removing or
  clearing a slot drops what it held.
- `&` and `&mut` accept a field or an element: `&p.name`, `&arr[i]`, `&v[i]`,
  `&mut p.scores[1]`, `&pair.1`. The borrow holds the whole binding it is rooted in, and
  `&mut` needs a `mut` binding or a `&mut` on the way there. Closes BUG-033.
- `Vec::remove(i)` and `Vec::swap_remove(i)` take an element out (out of range panics),
  `Vec::with_capacity(n)` allocates up front, and `m.get_mut(k)` lends `Option<&mut V>`.
- `opt ?? fallback` reads a borrowed `Copy` payload through when the fallback is a value:
  `m.get(k) ?? 0` is an `i32`.

### Changed

- `push` and `insert` move their arguments in, so the binding they came from cannot be used
  afterwards; `.clone()` it to keep a copy. Using a non-`Copy` `v[i]` by value is an error
  naming `&v[i]`, `v[i].clone()` and `v.remove(i)` / `v.swap_remove(i)`.
- `get` lends instead of copying: `Vec::get` and a map's `get` return `Option<&T>` and hold the
  collection borrowed while the result lives. A map's `remove` returns the removed
  `Option<V>` instead of `bool`, and `insert` returns the value it displaced as `Option<V>`.
- `for x in v` over non-`Copy` elements consumes `v`: each pass owns its element, and a
  `break` or `return` drops the ones no pass reached. `for x in &v` (and over a borrowed
  array or slice) still binds each non-`Copy` element by value but owns nothing, so it cannot
  be moved out of the loop binding.

### Fixed

- `for x in &arr` over non-`Copy` elements let the loop binding be moved, which freed the
  array's element twice.

## [5.17.0] - 2026-10-23

### Added

- Structs and enums may declare lifetime parameters for the references they hold:
  `struct View<'a> { text: &'a string }`, `enum Pick<'a, T> { Borrowed(&'a T), Owned(T) }`,
  `impl<'a> View<'a> { ... }`. A type names its lifetimes before its type arguments
  (`View<'a>`, `Pick<'a, i32>`), writes `'_`, or leaves them out. A lifetime argument must be
  declared, and like the `'a` in `&'a T` it is erased, so it costs nothing at run time.
- A struct field, an enum or `Option` payload, a newtype, and a tuple or array element that
  holds a reference is now tracked like a reference binding: the binding holding the value
  keeps its borrowee from being moved, assigned or borrowed `&mut` until that binding's scope
  ends. A value takes the borrows written into it, those of the holder it was copied from or
  is a part of (a field, an element, a `match`, `val ... else` or `for` binding), and those of
  a call's arguments and receiver when it is the call's result. `Option<&T>` returned from a
  function works end to end.
- A holder may not outlive its borrowee: storing a borrow into a binding declared outside the
  borrowee's scope is `'s' does not live long enough`, whether the store is `r = &s`,
  `h = H { r: &s }`, `h.r = &s`, or a call that takes `&mut h` beside `&s`.
- Storing a value that holds a borrow of a local through a `&mut` parameter or `self` is
  refused (`cannot store a borrow of 's' through a reference`), as returning one is.

### Changed

- Programs that relied on the old gaps are now refused. Two live values holding `&mut` to
  the same place (two guards over one counter) need separate counters or separate blocks.
  A value that was moved keeps its borrow until its scope ends. Returning a call's result now
  checks the call's arguments, so `pick(param, &local)` is refused even when the signature
  ties the result to `param` alone.

### Fixed

- A struct returned through a binding could hold a borrow of the function's locals and be read
  after they were freed (BUG-099). Now the binding's borrows are checked like a returned
  reference's.
- A reference assigned inside a block could outlive what it borrowed (BUG-109).
- Returning `s.slice(range)` of a local `s`, or a call's result built from a borrow of a local
  (`id(&s)`), compiled and read freed memory. So did copying a reference out of a `match` arm
  into an outer binding when the scrutinee borrowed a block's local.

## [5.16.0] - 2026-10-23

### Added

- `Option` and `Result` methods: `.map(f)` on both, `.map_err(f)` and `.ok()` on `Result`,
  `.ok_or(e)` on `Option`, and the `.is_some()` / `.is_none()` / `.is_ok()` / `.is_err()` tests.
  Each consumes its receiver except the tests, which borrow it. They are ordinary generic
  methods in the prelude.
- A non-generic enum's tuple variant named without arguments is its constructor, a function
  value: `read(path).map_err(AppError::Io)?` wraps an error, and `x |> Wrapped::Num` and
  `Wrapped::Num >> unwrap` pipe and compose it.
- `??` takes a fallback that diverges: `opt ?? panic("absent")` unwraps or stops the program,
  and `opt ?? return 0`, `?? break` and `?? continue` leave instead of producing a value.

### Fixed

- A closure now releases a value moved into one of its by-value parameters when the call
  returns, as a function does. A `StringBuilder`, `Vec` or `Drop` value passed to a closure
  used to leak, and its destructor never ran.

## [5.15.0] - 2026-10-20

### Added

- A generic function's instance is a function value: `val f = convert::<u8>`, passed as an
  argument, or used as a `|>` target (`x |> convert::<u8>`).
- An associated function is a function value through its path: `val s = Point::scale` binds it
  and `apply(3, Point::scale)` passes it. It used to stop the build with an internal error.
- `>>` composes any function value: a function name, an associated function, an instance
  `f::<T>`, a bound method `receiver.method`, a closure literal, or a binding of function type.
  The composition is a closure, so a binding or a bound method's receiver is borrowed while it
  lives. A later stage is typed by the stage before it, so a generic function there needs no
  turbofish and a closure literal no annotation. A composition written where a function type is
  expected takes its parameter type from there.
- A closure literal called where it is written takes its parameter types from its arguments:
  `x |> (|v| v * 2)` and `(|x| x + 1)(4)` need no annotations.

### Changed

- A `>>` chain whose stages do not fit is reported as an ordinary type or argument-count error at
  the stage that broke it. A generic first stage without a turbofish is refused with the fix
  named, as are a bound method on a temporary and a `move` closure as an operand.

## [5.14.5] - 2026-10-19

### Changed

- A host reduction along the last axis whose run spans up to 16 rows of lanes folds lane by lane
  again, so each lane's partial stays in a register: `[64, 16384].sum(axis: 1)` runs about 10%
  faster, and runs of 5 to 16 rows 25 to 40% faster. The fold order, and so every result bit, is
  unchanged.
- A `string` argument to a method called through a `&dyn Trait` is released after the call when
  every implementor only reads it, and a `.slice()` or `.char_slice()` view read where it is made
  (`s.slice(0..2).len()`) no longer keeps its receiver's buffer alive. Both used to leak.
- A struct or tuple returned by a function that stores a `string` parameter unchanged on every
  path (`func wrap(s: string) -> P { P { name: s } }`, a `P::new(s)` constructor) owns that
  position exactly when the argument was owned. It used to leak.

### Fixed

- BUG-119: a struct deriving `Debug` or `Hashable`, and a builtin scalar, could not become a
  `&dyn Debug`, `&dyn Hashable` or `&dyn Copy`, although a derive and a builtin implement the trait
  as a hand-written impl does. The compiler now emits the impl the vtable needs. A `&string` still
  cannot (BUG-126).
- BUG-120: calling `fmt_debug` on a `&dyn Debug` stopped the build with an internal error. It is
  dispatched through the vtable.
- BUG-121: a method called through a `&dyn Trait` that returned its `string` argument handed back a
  buffer the caller then freed, a use after free. A call through a trait object now moves its
  by-value arguments as a direct call does.
- BUG-122: for the same reason, a value with a `Drop` impl passed by value to a method called
  through a `&dyn Trait` was dropped twice.
- BUG-123: a generic struct instance first named by a struct field (`w: Wrap<i32>`) never received
  the template's generic impls, so `@derive(Debug)` refused the field and a `T: Debug` bound
  refused every later use of the same instance.
- BUG-125: a derive rendered, compared and hashed a newtype field by its inner value even when the
  newtype had a `Debug`, `PartialEq` or `Hashable` of its own.

## [5.14.4] - 2026-10-17

### Added

- A `@kernel` body, and a device `.map` / `.zip` / `.reduce` closure, lowers `for` over a range
  with `.rev()` and `.step(n)` (a stride that is not positive panics with the host's message on
  every tier), `loop` with a value and `break value` (labeled too), `match` on an integer, `bool`
  or `char` (literal, `|`, range, `_` and binding patterns, guards, as a statement or a value),
  `.shr(n)`, `.wrapping_*`, `.saturating_*`, `.is_nan()`, and `char` locals.
- `val t = thread_id` (or `block_id`) binds the whole grid position, and `t.x`, `t.y` and `t.z`
  read its axes.
- `@derive(Debug, PartialEq, Hashable, Clone)` accepts a struct or enum field whose trait is
  written by hand, and calls that field's own method through its trait impl. A `Copy` struct's
  `.clone()` stays a copy.
- Inside a `pool`, a store or call through `val r = &mut x` is accepted when `x` is declared in
  that pool and holds no reference, function value, trait object, type parameter or slice.

### Changed

- A `?` inside a `pool` follows the pool's jump rule, as `return` does: an `Option` `?` and a
  `Result` `?` whose error is a number, `bool` or `char` leave the pool and restore its arena; one
  carrying any other error is refused at the `?`. A `?` or `return` inside a closure written in a
  pool is judged only against the pools that closure opens.
- A host tensor reduction longer than the lane count folds row by row over every lane, so it
  vectorizes: a whole-tensor `sum()` of a million `f32` runs about 29 times faster and an outer-axis
  one up to 16 times. The fold order, and so every result bit, is unchanged.
- A function whose tail is a `loop` returns an owned `string` when every `break` aimed at that loop
  allocates, so its caller releases the result. A struct or tuple built by an `if`, a `match`, a
  block, or a call whose callee fills a position with an allocation on every path owns the
  `string`s it holds. Each of these used to leak.

### Fixed

- BUG-114: inside nested pools, a call that stores its argument into a place (`a.set(x)`,
  `put(&mut a, x)`, `v.push(x)`) judged that place against the outermost pool, so a value built in
  an inner pool's arena could be kept by a binding of an outer pool past the inner pool's exit and
  read back as another value. The call is now judged against the innermost pool, as a direct store
  is.
- BUG-115: the same rule skipped every call whose callee it could not name: an indexed or
  tuple-field receiver (`arr[0].set(x)`, `p.0.set(x)`), a `&mut dyn` or bounded type-parameter
  receiver, a closure value with a `&mut` parameter, and a closure built inside the pool and reached
  through a binding, an index, a tuple field, a deref, a branch or an immediate call. Each could hand
  out arena memory after the pool released it. A trait method is now read from its trait's
  signature, and a computed callee from what it holds.
- BUG-116: a negated minimum literal (`-128i8`) in a `@kernel` body failed the debug-tier overflow
  check in every thread. It is the constant, as on the host.

## [5.14.3] - 2026-10-17

### Fixed

- Three runtime tests compared a program's raw stdout against `\n` line endings and failed
  on Windows, where fd 1 writes `\r\n`. They normalize line endings like the rest of the suite.
- The device `.abs()` test now skips on a machine without a usable CUDA driver whichever of
  the transfer or the `@kernel` launch reports it first.

## [5.14.2] - 2026-10-17

### Added

- An `f16` or `bf16` value can be an interpolation hole: `"{h}"` prints the exact value it holds,
  as an `f32` hole does, and takes the float format specs (`:.2`, `:e`, `:+`). A half field no
  longer stops `@derive(Debug)`, and a half type meets a `T: Debug` bound.
- `impl<T: Copy> Copy for Cell<T> {}` is accepted on a generic struct. Its parameters may be
  bounded by `Copy` and nothing else.
- A `@kernel` input may be a temporary: `k(a + b, &mut r)` binds `a + b` for the call, evaluates
  the arguments left to right and drops it after the outputs are copied back.
- A `@kernel` body, and a device `.map` / `.zip` / `.reduce` closure, may shift with `<<` and read
  a local `const` or a scalar module constant. A shift by the operand's width or more panics with
  the host's `shift overflow` on the debug tier and masks the amount from `-O1` up, as on the host.

### Changed

- A generic struct's `Copy`, derived or written by hand, is decided per instance: `Cell<i32>`
  copies, and `Cell<string>`, whose field is not `Copy`, moves. Inside a generic body `Cell<T>`
  copies only when `T` carries a `Copy` bound.
- A program whose only GPU code is `@kernel` functions names `@kernel`, not `@gpu`, when it stops
  at startup for want of a GPU.
- A diagnostic prints a generic type at its own parameters in full: `expected Option<T>, found
  Option<i32>` where it used to say `expected Option`.
- An enum's payload slot is sized from the real layout of its widest field rather than from every
  field rounded up to a 64-bit word, so an enum holding a struct of four `i32` takes two words a
  field instead of four.

### Fixed

- BUG-111: a closure that read a struct with a hand-written `impl Copy` borrowed it, while the
  checker treated the capture as a copy and allowed the original to be reassigned. The closure then
  saw the new value. It copies the struct now, as it does for `@derive(Copy)`.
- BUG-112: an instance of a `@derive(Copy)` generic struct over a non-`Copy` argument
  (`Cell<string>`) was treated as `Copy`, so the value could be used after a move and its buffer
  leaked.
- BUG-113: a method of an impl bounded by `Copy`, `Clone`, `Debug`, `PartialEq` or `Hashable`
  (`impl<T: Copy> Cell<T>`) was missing at code generation for an instance over a builtin type
  such as `Cell<i32>`, so a program the checker accepted failed with "undefined function".
- Reading an owning field out of a temporary (`make().n`) destroys the temporary's other fields,
  a function value's environment included. They used to be left unreleased.
- A `string` moved out of a struct field, tuple element or array element (`val s = p.name`) takes
  that position's ownership, and a `move` closure releases the `string` fields of a struct it owns.
  Both leaked the buffer.
- A `string` parameter passed to a method that only reads it no longer counts as retained, so the
  caller of the outer function releases its argument.
- A function returning `string` through a `return` inside an expression (a `match` arm, an `if`
  used as a value, a `loop` body) is recognised as handing back an owned buffer when every exit
  allocates, so its caller releases the result.

## [5.14.1] - 2026-10-16

### Added

- `v.eq(&w)` works on anything `==` already compares (numbers, `string`, a struct deriving
  `PartialEq`) and in a generic body bounded by `T: PartialEq` or `T: Comparable`. It was
  "no method `eq`" unless the type had a hand-written `impl PartialEq`.
- A type parameter can key a `HashMap` or `BTreeMap` when its bounds supply what the map needs:
  `PartialEq`, then `Hashable` or `Comparable`, and `Copy`. `HashMap<K, V>` inside
  `func count<K: Hashable + PartialEq + Copy>` was rejected before.
- A module-level `const` takes `@allow(...)`, so `@allow(float_cast_out_of_range)` silences the
  out-of-range cast warning in its initializer. Any other attribute on a `const` is an error.

### Changed

- `return`, `break` and `continue` may leave a `pool` block. The block's `PoolAware` sweep and
  arena release run on the way out. A `return` or `break` that leaves the block may carry a number,
  `bool` or `char`, or nothing, since anything else could point into the arena it releases.
- A closure literal that only reads what it borrows can be written straight into a tensor's
  `.map` / `.zip` / `.reduce` or a `for` head's `.map` / `.filter`, without binding it first. A
  `for` head's literal keeps its borrows until the loop ends. A literal that writes through a
  borrow is still refused there.
- `.abs()` on a device tensor, in a `@gpu` body and in a `@kernel` body clears the sign bit instead
  of calling the vendor's math library, so it compiles without the CUDA toolkit and gives the
  host's result bit for bit, `-0.0` included.
- A `@kernel` whose grid needs more than 2^31 - 1 blocks along `x` or 65535 along `y` or `z` is a
  compile error naming the axis. It used to compile and fail at launch.

### Fixed

- A field can be written through nested mutable borrows: `c.n = 9` with `c: &mut &mut P`. It was
  refused, and `(*c).n = 9` was the workaround. A shared layer anywhere still refuses the write.
- One mistake reports one error. A method call on a value an earlier error left untyped no longer
  adds "cannot bind: the initializer has type void" and "undefined variable" after it, and a
  misspelled return type is no longer reported again at each call site as a `void` operand.

## [5.14.0] - 2026-10-16

### Added

- Closure parameters take their types from context. `|x| x * x` compiles wherever its function
  type is known: passed to a `(i32) -> i32` parameter, bound as `val f: (i32) -> i32 = ...`,
  stored in a function-typed field, returned from a function, or handed to a tensor's `.map`,
  `.zip` and `.reduce` or a `for` head's `.map` and `.filter`. An unannotated `.reduce`
  accumulator takes the seed's type.
- A block-bodied closure without `-> T` returns its last expression, or a trailing `if` / `else`.
  It may not use `return`.
- Closures can be passed to generic higher-order functions. In `apply(5, |x| x * x)` with
  `func apply<T, U>(value: T, f: (T) -> U) -> U`, the `5` binds `T`, the closure is typed from
  it, and its result binds `U`. The closure may come before the arguments that bind it, and a
  named function or a function-typed binding works in the same place. This covers generic
  methods and associated functions too.
- Closures can be returned, stored in struct fields, enum payloads, tuples and arrays, and
  stored through a `&mut`, as long as they borrow nothing. `func make_adder(n: i32) -> (i32) ->
  i32 { |x| x + n }` works, and so does a `move` closure that owns a `string` it captured. A
  closure's environment is shared by every copy of the closure and released with the last one,
  together with whatever a `move` closure moved into it.

### Changed

- A closure that copies a reference into its environment, a function-typed parameter, and a
  closure capturing either now stay in the scope that made them, like a closure that borrows a
  capture: they cannot be returned or stored. A function cannot return a closure over the function
  values it was handed. A `move` closure over owned values is no longer scope-bound.
- A closure binding that borrows can now be passed to a tensor's `.map` / `.zip` / `.reduce` or a
  `for`-head adapter. A borrowing closure literal written directly there is still refused.

### Fixed

- A closure body that read a `Copy` field of a value it owned through `move` (`n.id`) gave up
  the whole value, so its `Drop` never ran.

## [5.13.0] - 2026-10-16

### Added

- Closures capture any value, each variable by how the body uses it: a `Copy` value it only reads
  is copied, any other value it only reads is borrowed `&`, and a value it writes (assigns, takes
  `&mut`, calls a `&mut self` method on) is borrowed `&mut`. `|x: i32| -> void { log.push(x) }`
  and `|| -> void { count += 1 }` now compile, and the writes land in the captured binding. A
  borrowing closure holds its borrow while it lives, under the same rules as `val r = &x`.
- `move` closures take every capture by value: a non-`Copy` capture is moved out of its source and
  released when the scope that created the closure ends, and a `Copy` one is the closure's own
  copy, kept from call to call.
- Function types carry a call mode: `(T) -> U`, `mut (T) -> U` and `once (T) -> U`. A closure
  that writes a capture is `mut`; a `move` closure that moves a capture out is `once`, and calling
  a `once` value a second time is a use of a moved value. A closure fits a parameter of its own
  mode or a later one in that list.

### Changed

- A closure without `move` that moves a capture out is refused with a hint to write `move`; the
  old blanket refusal of every non-`Copy` capture is gone.
- A closure that borrows or owns a non-`Copy` capture may initialize a binding, be passed to a
  function-typed parameter, or be called, and nothing else: assigning it, storing it in another
  value, yielding it from a block or handing it to a built-in method such as `.map` is refused.

## [5.12.1] - 2026-10-13

### Fixed

- CI coverage job: stable Rust 1.99 builds against LLVM 23, and the tarpaulin 0.35.4 the job
  installed cannot parse LLVM 23 profraw files, so the merge step failed. The job now pins
  tarpaulin 0.37.5 through a current `install-action`.

## [5.12.0] - 2026-10-12

### Added

- `Copy`, `Clone`, `Debug` and `Hashable` are declared traits in the prelude, and `PartialEq`
  can now be named as a bound. Each can be implemented by hand and used as a bound. A derive, a
  hand-written impl and a builtin type all meet a bound the same way, so one generic body
  instantiates over all three.
- `T: Copy` makes `T` copy instead of move inside a generic body, so `val a = v; val b = v`
  compiles. `T: Clone` gives the body `v.clone()`, returning a `T`, and so does `T: Copy`.
- `Vec<T>` in a generic body when `T: Copy`.
- `impl Clone for S` written by hand: `s.clone()` and a `T: Clone` body call it.
- `impl Copy for S {}` written by hand. It is accepted where `@derive(Copy)` would be: on a
  struct whose fields are all `Copy`, with no `Drop`, and with `Clone` implemented.
- `impl Debug for S` with `func fmt_debug(&self, out: &mut StringBuilder)`. `{s:?}` calls it,
  and so does `{v:?}` in a body bounded by `T: Debug`.
- `@derive(Hashable)`, which hashes the fields in order. A struct deriving `PartialEq` and
  `Hashable` is a `HashMap` key without hand-written impls.
- `.hash()` on integers, `bool`, `char`, `string` and derived structs, `.fmt_debug(out)` on
  every type `{x:?}` renders, and `.clone()` on every `Copy` value. `.hash()` returns the same
  hash a `HashMap` uses for the key.
- A bound naming `PartialEq` is checked at the call. It used to be accepted for any type.

### Changed

- `impl Hashable for S` is checked against the trait like any other impl, so a wrong signature
  reports the mismatch.
- Deriving a trait and also implementing it by hand is refused for all five derivable traits.
  `@derive(Copy)` counts as deriving `Clone`.

### Fixed

- A `HashMap` or `BTreeMap` with `bool` keys compiles. The type checker accepted it, but code
  generation stopped with "Bool cannot be used as a map key".

## [5.11.1] - 2026-10-11

### Changed

- Two items on one line, as in `struct A {} struct B {}`, are a parse error. An item ends at a
  newline, a `}` or the end of the file, as a statement already did.
- A float literal that rounds to infinity in its type is an error instead of `inf`: `1e400`,
  `1e39f32` and `70000.0f16` are refused, as an integer literal too large for its type is.
- `&&` in a type or before an operand is two borrows: `x: &&i32` and `val rr = &&a` parse as
  `& &i32` and `& &a` do.
- A field read goes through any number of borrows, so `rr.x` works on `rr: & &P`. A field write
  through `&mut &mut` is still refused.
- A source file may start with a UTF-8 byte order mark, which the compiler skips.

### Fixed

- A `where` predicate whose constant arithmetic has no value (a division by zero, an overflow) is
  reported at the call instead of being skipped. A constant `<<` past its type's width is refused
  by the type checker with its location; the backend used to stop on it with none.
- The out-of-range `as` warning sees more constants: a cast inside the constant, an integer
  `const`, and `f32` arithmetic rounded at each step as the program computes it.
- A type argument that misses a generic `impl`'s bound is a type error at the method or
  associated call. It used to reach lowering and stop with an internal message (BUG-108).
- A literal passed to a generic function's concrete scalar parameter, or to a type parameter
  already bound, takes that parameter's type, as in a plain call (BUG-105).
- Two generic instances can no longer get the same symbol name. Instances that differed only in
  a function-typed argument failed LLVM verification, and a user function named like an
  instance (`size_g_i32`) silently replaced `size<i32>` (BUG-106).
- Returning a borrow of a local inside a struct, enum, tuple or array literal, or an enum variant
  constructor, is the "cannot return a reference" error. It compiled, and the caller read freed
  memory. Each arm of a tail `if` in a function returning `&T` is checked as well; those arms
  were never checked. A struct binding that holds such a borrow, returned by name, is still
  accepted (BUG-099).
- An owned `string` chosen by an `if` or `match`, or returned on one path beside a literal on
  another, is released. The literal path now returns a copy, so every path owns its result
  (BUG-103). A function returning an immutable local `val` that holds a fresh buffer no longer
  leaks it.
- A `string` a function hands back from its parameter, passed straight to a parameter that only
  reads it, is released after the call (BUG-107).
- A `string` passed by value to a closure, or returned by one, is released. This covers a
  closure called through an immutable binding, called in place or through `|>`, and a `>>`
  composition (BUG-038). A function value reached through a parameter, a field or a `mut`
  binding still leaks.

## [5.11.0] - 2026-10-11

### Added

- Generic methods. A method declares type parameters of its own after its name, in addition to
  its impl's: `func with<U>(self, other: U) -> Pair<T, U>`. A call infers them from the
  arguments, or a turbofish after the method name supplies them (`cell.with::<i64>(40i64)`).
  Bounds and `where` clauses work as on a function, and each set of type arguments a program
  uses compiles to its own copy of the method. Enums, newtypes and generic impls take them too.
- An associated function takes its own type parameters the same way. On a generic type, one
  turbofish lists the type's parameters and then the function's: `Cell::empty::<i32, f64>()`.
- An inherent method may take an `impl Trait` parameter, as a free function can.
- The compiler refuses a method type parameter that reuses its impl's parameter name, and a
  generic method in a trait `impl`, with an error naming the rule. A `<` after a trait method's
  name is a parse error that names it as well: trait methods declare no type parameters.
- Example `structs/generic_methods.nr`; `showcase/generic_toolkit.nr` adds `Cell<T>::with<U>`.

### Fixed

- A turbofish with the wrong number of arguments names the function or method it was written
  on, rather than that function's first type parameter.

## [5.10.1] - 2026-10-10

### Fixed

- The `nested_generics` string test normalizes CRLF line endings, so it passes on Windows.

## [5.10.0] - 2026-10-10

### Added

- A generic type may take a type parameter in scope as its argument: `Option<T>` and
  `Result<T, E>` in a generic function's signature and body, a `Wrapper<U>` field in a generic
  struct, and `Cell<T>` in `impl<T> Cell<T>`, where it is the type `self` has. A call infers
  through the instance it is handed, so an `Option<i32>` passed where `Option<U>` is declared
  binds `U = i32`, and `?` and `??` work on these types as on concrete ones.
- `Self` in a generic `impl` names the instance, in the impl's own signatures and in a trait's
  that it implements (`-> Self`, `-> Option<Self>`).
- An associated function of a generic type can be called: `Cell::new(42)` infers `T` from its
  arguments, and `Bag::nothing::<i32>()` supplies it with a turbofish when nothing else can.
- Example `showcase/generic_toolkit.nr` adds `Option<T>` and `Result<Cell<T>, string>` at a
  function's own parameter, propagated with `?`.

### Fixed

- A generic that calls itself with a type built from its own parameter (`grow((x, 1))` inside
  `grow<T>`) no longer hangs the compiler. It is refused once its chain of instances runs past a
  fixed depth.

## [5.9.0] - 2026-10-10

### Added

- `Self` is a type. Inside an `impl` it names the type being extended, anywhere that type's
  name goes: parameter and return types, local annotations, `Self { .. }` struct literals,
  `Self::new()` calls, and `Self::Variant` in expressions, `match` arms and `val ... else`.
  Inside a `trait` it names the implementing type: an impl may write `Self` or its own name,
  a default method naming `Self` means each implementor, and a call through a bound
  `T: Trait` returns `T`. `Self` anywhere else is an error.
- Example `showcase/shape_traits.nr` adds a trait whose methods return `Self`, called through
  a `<T: Shape + Resizable>` bound.

### Changed

- A trait whose method takes or returns `Self` outside its receiver is not object-safe, and
  `&dyn Trait` over it is refused.
- `structs/methods.nr` builds its `Rect` through `Self`.

## [5.8.0] - 2026-10-10

### Added

- `f16` and `bf16` scalars have arithmetic (`+ - * / %`, unary `-`, compound assignment), the
  six comparisons, `.exp()`, `.log()`, `.sqrt()`, `.tanh()`, `.abs()`, `.pow(p)`, `.is_nan()`
  and `.to_checked::<T>()`. Each operation computes in `f32` and rounds once to the operand
  type, which is the correctly rounded result on every target; a chain rounds after every
  step, at every optimization level. An `f16` still combines only with `f16`.
- A float literal takes `f16` or `bf16` from context, as it takes `f32`: `val h: f16 = 0.5`,
  `h * 2.0` and `0.5 * h` need no suffix.
- `.sort()`, `.argsort()` and `.topk()` order `f16` and `bf16` tensors, and `.map`, `.zip` and
  `.reduce` may answer a half type.
- Example `showcase/mixed_precision.nr`: `bf16` updates that round back to their weight beside an
  `f32` master copy that moves.

### Changed

- `types/half_precision.nr` shows half-precision arithmetic instead of the `f32` workaround.

## [5.7.2] - 2026-10-09

### Changed

- The editor TextMate grammar scopes `print` and `println` as builtins, `Tensor` and the
  prelude's `Chars`, `Device` and `PoolHandle` as library types, and the operator, `Debug`,
  iterator and `PoolAware` traits the compiler recognises by name. The extension is 1.2.0.

## [5.7.1] - 2026-10-09

### Changed

- `&`, `^` and `|` bind tighter than the comparisons, and `==`/`!=` share one level with
  `<`/`>`/`<=`/`>=`, as the precedence table specifies. `x & 3 == 2` is `(x & 3) == 2` instead
  of a type error, and `a == b < c` is refused as a comparison chain.
- A shift by an amount outside `0..bits`, or by a negative amount, follows the overflow rule: it
  panics with `shift overflow` at `-O0` and masks the amount to `amount & (bits - 1)` from `-O1`
  up. It was undefined and printed garbage. A constant shift outside the width is refused.
- An ordinary `"..."` literal ends on its line. An unclosed one is reported where it opens instead
  of running on to the next `"` in the file.
- Two statements on one line are a parse error. `val x = 5 6` used to bind `5`, and a malformed
  literal such as `0b102` silently became `2`.
- `neurc compile -o` naming a source file of the program is refused instead of overwriting it.

### Fixed

- Closure capture follows scopes. A read of an outer local before a shadowing `val`, in a sibling
  `match` arm, outside an inner closure that binds the name, or only as an assignment index, is a
  capture. Lowering used to fail with "undefined variable" or read a same-named constant, and the
  checker let a non-`Copy` value be captured that way.
- A closure or reference carried out of the block that made its borrow (through the block's value,
  an assignment, or a copy) keeps its borrowee borrowed. These programs used to double-free.
- A `pool` refuses a store or a call that reaches arena memory into a place behind a `&mut` the
  block itself declared (`r.t = ...`, `r.set(x)`, `put(r, x)`, `w.push(x)`). These used to
  segfault.
- A `pool` accepts `out = local + "x"` and `out = "row {local}"` (BUG-104), and a block, `if` or
  `match` arm that declares bindings, including a reordered named call (BUG-049).
- `match` arms no longer see each other's transient `&mut` borrows, so
  `1 => v.push(1), _ => v.push(2)` compiles.
- A local or parameter shadows a module constant of the same name; the constant was read instead.
  A `const` declared in a function body ends with its block instead of leaking into later
  functions, which also crashed the compiler on a same-named `f64` closure capture.
- An inclusive range ending at its type's maximum (`250u8..=255u8`, `..=i32::MAX`, and their
  `.rev()` forms) stops after its last value instead of looping forever.
- A checked integer tensor operation inside a loop no longer grows the stack each iteration and
  crashes after about a million passes.
- Imports: an imported name used as a path head resolves through its import, so after
  `import geometry::{Counter}` the call `Counter::make()` no longer runs a function from an
  unrelated sibling `Counter.nr`, and `import ./utils::{io}` or `import ./utils as u` reaches the
  child module. An `as` rename of a type or trait applies in struct literals, `impl` blocks, trait
  bounds and `impl Trait` / `dyn Trait`. `import Shape::{Circle}` of a local enum ignores a
  sibling `Shape.nr`.
- Named arguments: an effectful receiver index (`arr[next()].m(b: f(), a: g())`) is evaluated
  before the arguments, a labelled call inside that index is bound, and a reordered call passing
  `&mut x` to a `&T` parameter reborrows as the positional form does.
- Type aliases expand inside another alias's target, a turbofish, an impl's type arguments and
  `type Output`, a const-parameter type, and a bound's `<Assoc = T>`. A cycle through a compound
  target is refused, and a generic parameter shadows an alias of the same name.
- Deeply nested `if`/`for`/`while`, types, patterns, destructures and `module` blocks report
  "maximum nesting depth" instead of overflowing the stack, and a 5000-operand chain such as
  `1 + 1 + ...` compiles instead of crashing the compiler.
- An `if` value with no `else` no longer absorbs a following line that starts with `-`, `(` or `[`.
- A `u64` exclusive range pattern ending at 2^63 or above, and an overflowing constant tensor slice
  bound, no longer crash the compiler.
- A `\x` escape with a sign (`"\x+1"`) is an invalid escape instead of decoding to U+0001, and a
  block string ending in a lone `\` reports an invalid escape instead of an unterminated string.
- Diagnostics: a named-argument error shows its file, line, column and a caret. An end-of-input
  parse error points at the end of the last line, a lexical error inside an interpolation hole at
  its real position, and a diagnostic on an `if`, loop or function underlines through its `}`.

### Performance

- A host tensor reduction along an outer axis (`m.sum(axis: 0)`) reads its tensor row by row,
  about 15x faster on a 2048 x 2048 `f32`, with bit-identical results.
- Resolving type aliases is linear in their number; a 1000-alias chain took over a second.
- The lexer skips its per-character offset table for string literals with no escape or brace,
  and reads numeric literals without an allocation when they hold no `_`.
- The string-ownership pre-pass walks assignment places in place instead of cloning each one.
- The examples test compiles and runs the examples in parallel.

### Removed

- The unused `Token::as_str` from the lexer.

### Tests

- Several suite assertions pin the exact rejection message instead of matching any error.
- Filed BUG-105 (a literal argument to a generic call ignores its concrete parameter type),
  BUG-106 (two generic instances can receive the same symbol name) and BUG-107 (a `string` a
  function returns from its parameter leaks when passed straight to a call).

## [5.7.0] - 2026-10-08

### Added

- Built-in operators read through a borrow. With `x: &i32` or `x: &mut i32`, `x + 1`, `x > 0`,
  `-x`, `x & mask`, `flag && x > 0` and `total += x` work as they do on an `i32`, and `x` stays
  borrowed. This covers every arithmetic, comparison, bitwise, shift and logical operator on
  numbers, `bool` and `char`, through any number of `&`. A bare literal next to a borrowed
  operand takes the referent's type, so `2 * x` with `x: &i64` is `i64` arithmetic.
- A method call reads its receiver through any number of `&` and `&mut`: `r.abs()`,
  `r.to_checked::<u8>()` and `r.wrapping_add(1)` work on a borrowed number, and `c.get()` works
  on a `& &Counter`. A `&mut self` method cannot be called through a `& &mut` borrow.
- A borrow is still its own type everywhere else: `val y: i32 = r` and `r as i64` are errors.

### Fixed

- Through a nested mutable borrow (`c: &mut &mut Counter`), `(*c).n = 9` and `(*c).bump()`
  wrote into the borrow's own storage instead of the struct, so the caller saw no change. Both
  now write the struct. Reading `(*c).n` through a `& &Counter` no longer stops the compiler with
  an internal error.

## [5.6.3] - 2026-10-08

### Fixed

- A literal on the left of a scalar of another numeric type, as in `0.5 * x` with `x: f32` or
  `3 * n` with `n: i64`, was typed as `f64` or `i32` and refused, while `x * 0.5` compiled. The
  literal now takes the other operand's type, on either side of an arithmetic, bitwise or
  comparison operator. An integer literal still never becomes a float (BUG-100).
- A `pool` refused `out = b.to_string()` for a `StringBuilder` built inside the block, though
  the copy is made on the heap, as it is for `.clone()`. It is now accepted (BUG-101).
- A rejected collection annotation, such as `mut v: Vec<StringBuilder> = Vec::new()`, also
  reported "cannot infer the element type ... annotate the binding". Only the element error is
  reported now (BUG-102).

### Tests

- Filed BUG-103: a `string` chosen by an `if` or `match` with a literal arm, or bound from any
  `if` or `match`, is never released.
- Filed BUG-104: a `pool` refuses `out = local + "x"` and `out = "{local}!"` when `local`
  belongs to the block.

## [5.6.2] - 2026-10-07

### Fixed

- `.sort` and `.argsort` called with a third positional argument, as in `v.sort(0, true, 5)`,
  compiled and ignored it. That is now an argument-count error.
- `@derive(Clone)` on a struct holding another struct that has no `Clone` said the field "owns a
  buffer". It now says that struct needs `@derive(Clone)` too, as `Debug` and `PartialEq` do.
- The error for lifetime parameters on an enum said payloads are limited to scalar types, which
  has not been true for a while.

### Tests

- Rejection tests check which diagnostic they get, not only that compilation failed. One of them,
  the surplus-argument case in `argument-binding`, was passing on an unrelated error and never
  reached the code it was named for.
- Removed two tests that duplicated a neighbour line for line.
- The end-to-end helpers that compile to fixed file names write under Cargo's per-workspace test
  directory instead of the system temp directory, so two checkouts testing at once no longer
  overwrite each other's binaries and nothing piles up in `/tmp`.
- Filed BUG-099: a struct or enum returned from a function can carry a borrow of the function's
  own locals.

## [5.6.1] - 2026-10-04

### Fixed

- `@derive(Clone)` on a struct with a field that owns a buffer (a `string`, tensor, `Vec`,
  `StringBuilder`, or an array of `string`) copied the field's pointer, so the clone and the
  original shared one buffer: a tensor, `Vec` or `StringBuilder` was freed twice, and a `string`
  was read after the original released it. Such a derive is now a compile error that names the
  field. Cloning those fields one by one is tracked as BUG-098.
- `@` and `einsum` on `f16` / `bf16` tensors rounded the running sum to the element type after
  every step, so `1 + 2^-8 + 2^-8` in `bf16` gave `1.0`. A half-precision contraction now
  accumulates in `f32` and rounds each result element once (BUG-096).
- A `@gpu` body that used a scalar constant, such as `a * 2.0` or a `val` bound to a literal,
  was refused as "cannot become a GPU kernel", while the same body with the scalar passed as a
  parameter compiled. An `f32`, `f64` or integer constant now works like a parameter (BUG-097).
- A `pool` refused `out = local.clone()` when `local` belonged to the block, although that copy
  is made on the heap. A builtin `.clone()` stored past the block is now accepted. An `if` or
  `match` arm that declares a binding is still refused (BUG-049).

### Changed

- A half-precision `@` or `einsum` on the CPU now uses the register-blocked, vectorized
  schedule that `f32` products use.
- A float `%` on GPU tensors runs on the GPU and gives the same bits as on the host, through
  the GPU vendor's device math library. Without that library it stays on the host, as the
  elementwise math functions do.

## [5.6.0] - 2026-10-04

### Changed

- **Breaking:** the growable text buffer is now `StringBuilder`. Write `StringBuilder::new()`,
  `: StringBuilder` and `&mut StringBuilder` where you used to write `String`; the methods
  (`.push_str`, `.len`, `.clear`, `.to_string`) and their behavior are unchanged. `String` is no
  longer a built-in name, so `String::new()` reports an unknown type, and a program can declare
  its own `struct String`.

## [5.5.0] - 2026-10-03

### Changed

- A tensor matrix product, `@` or an `einsum` that contracts a letter, runs as a register-blocked,
  vectorized loop nest on the CPU. A `[256, 256]` `f32` product is about seven times faster at
  `-O3`, level with vectorized C++ and Rust, and four times faster at `-O0`. On a GPU each thread
  computes a block of up to 4 × 4 result elements, which makes a `[2048, 2048]` product about six
  times faster. Every result keeps its exact bits, because each element still adds its products
  one at a time, in contracted order, on the host and on the GPU. Products over `f16` / `bf16`, products
  with overflow checks (`-O0` integers), and an `einsum` that repeats a letter in one operand keep
  the plain loop.

## [5.4.0] - 2026-10-03

### Changed

- `.sort()`, `.argsort()` and `.topk()` are no longer quadratic in the length of the sorted
  axis. On the host, an integer axis of 256 or more elements uses a radix sort, so a million
  `i32` take about 20 ms where the old algorithm needed about 12 minutes. Floats, shorter
  axes, and every sort on a GPU use a parallel merge sort: a million elements now sort on the
  GPU in about 0.35 s, start-up included, instead of 7.6 s. Results are unchanged: the same order,
  equal elements in source order, and `NaN` last.

## [5.3.0] - 2026-10-03

### Changed

- The MLIR path computes every tensor operation, and the LLVM backend's own tensor loops are
  gone: operators (`%` included), `@`, compound assignment, slices, `.t()` / `.permute`,
  reductions, sorts, `einsum`, elementwise math and `.map` / `.zip` / `.reduce`. Programs give
  the same output, exit code and diagnostics as before, half-precision and integer tensors
  included. A `.map` / `.zip` / `.reduce` function still sees the elements in row-major order
  and may have side effects, `println` included.
- A tensor matrix product built at `-O0` runs about twice as fast, since the tensor bodies are
  optimized whatever `-O` the program asks for. `-O3` is unchanged.

### Added

- Integer `%` between tensors runs on the GPU a tensor lives on, with the host's
  `remainder by zero` check. A float `%` still has no device form.
- A tensor inside a struct field is computed on the GPU it lives on: `layer.w.sum()`,
  `layer.w.exp()` and `layer.w -= g` no longer abort on a device tensor.

### Fixed

- A tensor value left unused in statement position (`&a + &b` on a line of its own) leaked its
  buffer every time it ran. It is now released.

## [5.2.1] - 2026-10-03

### Fixed

- The MLIR routing panic test failed on Windows: it matched the source location with a `/`
  separator and a bare `\n`, while a Windows build names the file with `\` and writes `\r\n`.
  It, and the device check test that shares the pattern, now normalize both before comparing.

## [5.2.0] - 2026-10-02

### Added

- Integer tensor arithmetic goes through MLIR like float arithmetic: a straight-line function
  over `i8` to `u64` tensors (`+ - * /`, `@`) is computed by the MLIR path and linked in, with
  the checks the LLVM backend makes. An overflowing element still panics in a `-O0` build and a
  zero divisor in every build, with the same `panic:` line and location as before.
- Integer tensors run on the GPU. Outside `@gpu`, an operation on an integer device tensor
  (operators, `@`, `.sum()` / `.max()` / `.min()`, sorts, slices, `.t()`, `einsum`, compound
  assignment, and `.map` / `.zip` / `.reduce` with a closure doing integer arithmetic) now runs
  on its GPU instead of aborting, and a `@gpu` function may take integer tensors. A check that
  fails on the GPU aborts at the operation with the diagnostic the host prints for the same
  data.

### Changed

- A `@kernel` body's integer arithmetic follows the build's tier: in a `-O0` build an overflow,
  or `MIN / -1`, stops the kernel and the program, as an index past an extent does. From `-O1`
  up it wraps, as before.

## [5.1.2] - 2026-10-02

### Fixed

- `ci`: the Windows LLVM + MLIR source build failed at CMake configure. LLVM 23 needs the
  `libc` tree's shared headers even with the libc project off, and the CI extract left it
  out; it is extracted now. Configure also stopped on `llvm/utils/mlgo-utils`, which the
  extract skips for its symlinks, so the build passes `LLVM_INCLUDE_UTILS=OFF` (no util was
  built or installed before either).

## [5.1.1] - 2026-10-02

### Changed

- The benchmark harness builds C++ at the same `-O` levels as Neuro, so the README compares
  `neurc -O 3` with `clang++ -O3` rather than `clang -O2`, and adds a Rust row (`rustc`, same
  levels) to every CPU benchmark and a PyTorch row on the same GPU to every `gpu_*` one. The
  Python side runs from a uv project in `benchmarks/` (Python 3.14, NumPy with OpenBLAS,
  PyTorch with CUDA).
- Each implementation is now written the way that language would be written for speed: the
  C++ matrix product runs the i-k-j loop order, and the Python matrix product and `Vec` sweep
  use builtins instead of index loops. The C++ change exposes a gap the old naive loop hid: a
  host `@` is about six times slower than vectorized C++ or Rust.
- The README's performance tables are re-measured, and say how much of each GPU row is fixed
  startup: about 220 ms for Neuro and 1100 ms for PyTorch, whose kernels are faster on every
  row once warm.

### Added

- `gpu_mlp`, a fourth GPU benchmark: twenty batches through a two-layer perceptron,
  `relu(x @ w1 + b1) @ w2 + b2` in one `@gpu` function, against PyTorch and NumPy.

## [5.1.0] - 2026-10-02

### Changed

- The MLIR backend is part of every build. The `mlir` Cargo feature on `neurc` and
  `mlir-backend` is gone, so every `neurc` computes straight-line `f32` / `f64` tensor bodies
  through MLIR, and building the compiler now needs MLIR 23 in the same prefix as LLVM 23, with
  `LLVM_SYS_231_PREFIX`, `MLIR_SYS_230_PREFIX` and `TABLEGEN_230_PREFIX` all pointing at it. See
  the [installation guide](docs/getting-started/installation.md) for each platform.
- `@gpu` and `@kernel` compile on Linux only. On Windows and macOS a bare one is an error at its
  declaration and a `@gpu(fallback: true)` one builds its host copy with a warning, as the
  language reference already said. macOS builds had no MLIR before, so they never reached
  that check.
- CI builds against MLIR on every leg. The Windows legs link a static LLVM + MLIR 23 prefix built
  from source and cached, since no Windows LLVM release carries MLIR.

## [5.0.0] - 2026-10-02

Phase 4, GPU acceleration, is complete. Tensor code runs on NVIDIA and AMD GPUs through
upstream MLIR dialects: `@gpu` functions with an optional host fallback, `Device::GPU(n)`
transfers and every tensor operation on a device tensor outside `@gpu`, `@kernel` functions with
`KernelOut` and `partition`, sorting kernels, and a fixed reduction lane order that keeps host and
GPU results bit for bit equal. Phase 5, which completes the language and makes MLIR the only
tensor backend, is next.

### Fixed

- A `val` or `mut` may reuse a name its block already binds, and may change its type, as the
  language reference specifies. Both values stay owned until the block ends. It was refused as
  `variable already defined in this scope` (BUG-026).
- `val x = x` in an inner block moves the outer `x`. The move was recorded against the new inner
  binding, so the outer one stayed usable and both released the same buffer: a double free.
- A borrow held by a binding in an inner block no longer releases an outer binding of the same
  name when the block ends. The outer binding could then be reassigned while a slice of it was
  still live, and the slice read freed memory.
- A borrow handed out through a block, `if` or `match` tail, through a destructured part, or
  through a call result bound in the block, is held by the binding that receives it, the same as
  the borrow written directly. Before, the borrowee could be reassigned under it.
- A closure literal can be called where it is written, `(|x: i32| -> i32 { x + 1 })(3)`, and so
  can any other expression of function type. It was refused as a "non-function type" while the
  message printed a function type (BUG-050).
- An attribute the compiler does not know is an error at its span instead of being ignored, so a
  misspelled `@no_grad` no longer leaves a call differentiated. An attribute the reference
  specifies but nothing implements yet (`@inline`, `@test`, `@cfg`, ...) reports as not
  implemented (BUG-088).
- A traversal result stored past a `pool` is accepted when its function is a closure literal
  whose captures hold no arena memory. `out = a.map(|x: i32| -> i32 { x * 10 })` was refused
  while `out = &a + &a` was accepted (BUG-049, narrowed).
- The Windows CI legs install LLVM again: vcpkg's zlib 1.3.2 names its static archive `zs.lib`
  instead of `zlib.lib`, which the setup step did not look for.

## [4.17.1] - 2026-10-02

### Changed

- The README's Quick Roadmap follows the replanned phases: Phase 4 is complete, Phase 5
  completes the language and makes MLIR the only tensor backend, Phase 6 is the neural network
  library, and parallelism, interop, developer experience and distribution follow as Phases 7
  to 10.
- The README's demo GIF is re-recorded against the current compiler and now trains
  `examples/showcase/gradient_loss.nr` with `@grad` instead of running a scalar perceptron.
- DESIGN.md describes ownership, generics and error values as shipped rather than planned,
  names the upstream `nvvm` and `rocdl` dialects as the GPU route without Triton, and points at
  the memory model for what still leaks.
- The docs index drops the `.nrl` and `.nrm` file types; model weights are planned as
  `.safetensors`. The editor guide no longer names the phase number of the Language Server.
- Example comments no longer cite old phase numbers or describe limits that are gone: `unsafe`
  gates `KernelOut` indexing, nested control flow has no special limits, and structs pass to
  functions.

## [4.17.0] - 2026-10-02

### Changed

- A float reduction over a run longer than 4096 elements adds in a fixed lane order the language
  now defines: lane `l` folds positions `l, l + 4096, ...`, then the 4096 lanes fold in order.
  The host and the GPU both follow it, so they still agree bit for bit, and each runs the lanes
  side by side. A `.sum()` over a 16.7M-element `f32` tensor on a GPU went from about 1 s
  (one GPU thread) to about 1.5 ms a call, and on the host from 6.7 ms to 2.5 ms, since the
  independent lanes vectorize. `.mean()`, `.max()` and `.min()` take the same path. A run of up
  to 4096 elements folds left to right as before, so its result is unchanged; a longer float
  sum can differ from earlier releases in its last bits, and is usually closer to the exact
  total, since a long `f32` sum no longer stalls once new elements fall below its precision.
  Integer reductions and `.reduce` keep their left-to-right order.
- The benchmark harness gains `gpu_reduce`, whole and row sums on a device tensor against NumPy,
  and the README's GPU table includes it.

### Fixed

- The Windows CI legs build again on LLVM 23. Its Windows release links zlib and zstd, and
  `llvm-config` names zstd by a path on the machine that built the release, which `llvm-sys`
  passed to `rustc` as a library rename; CI rewrites that entry to the bare name and supplies
  static zlib and zstd.

## [4.16.2] - 2026-10-01

### Changed

- The README's performance section adds a NumPy column beside plain Python and a table for the
  `gpu_relax` and `gpu_matmul` benchmarks, and the benchmark guide explains why NumPy should run
  from its PyPI wheel, which bundles OpenBLAS.
- The MLIR backend's compiler guide covers element-wise fusion and per-rank GPU tiling.
- The 4.16.1 entry below gives the speedups measured on an idle GPU; the first figures came from
  a noisy run and overstated them.

## [4.16.1] - 2026-10-01

### Changed

- Element-wise operations on tensors fuse before they reach a loop nest: `(a + b) * c` in a
  body the MLIR backend lowers is one loop on the CPU and one kernel on the GPU, and the sum
  is never stored. The fused body runs the same operations in the same order, so results are
  bit-for-bit the same.
- `@gpu` kernels lay their threads along the innermost axis, so a warp reads contiguous
  memory, and each function's tiling now fits its rank (256 threads a block for a vector,
  `8 x 32` for a matrix, `1 x 8 x 32` for rank 3), using the `innermost-first` mapping policy
  newer MLIR offers. Together with the fusion, on an RTX 5070 with device tensors, `a * b + a`
  runs about 3.4x faster per call over `[4096, 4096]`, 4.5x over `[16777216]` and 7.7x over
  `[64, 512, 512]`, and a `[1024, 1024]` matrix product about 4x.
- The benchmark harness runs a NumPy version of a benchmark beside the plain Python one when
  `programs/<name>_numpy.py` exists, and matmul, mandelbrot and vector_sum have one. New
  `gpu_matmul` and `gpu_relax` benchmarks time `@gpu` code against NumPy and are skipped on
  a machine without a GPU or a neurc built without the MLIR backend.

### Fixed

- A `@gpu` body over a tensor with more than about a million elements along its second axis,
  such as `Tensor<f32, [4, 2000000]>`, aborted with `cuLaunchKernel failed with
  CUDA_ERROR_INVALID_VALUE`: its blocks along that axis went to grid y, which holds 65,535.
  That axis now goes to grid x, and a tensor whose outer axis is too long for grid y keeps
  the old layout, which puts it on x.

## [4.16.0] - 2026-10-01

### Changed

- The compiler builds against LLVM 23 (inkwell's `llvm23-1` feature). Export
  `LLVM_SYS_231_PREFIX` instead of `LLVM_SYS_221_PREFIX`: `/usr` with Arch's stock `llvm`,
  `/usr/lib/llvm-23` from apt.llvm.org, `$(brew --prefix llvm)` on macOS. No inkwell release on
  crates.io supports LLVM 23 yet, so the dependency is pinned to a commit of inkwell's
  repository until one does. See the [installation guide](docs/getting-started/installation.md).
- The optional MLIR backend moves to melior 0.28.2 and mlir-sys 230.0.2 (MLIR 23). Its variables
  are now `MLIR_SYS_230_PREFIX` and `TABLEGEN_230_PREFIX`, still naming the same prefix as
  `LLVM_SYS_231_PREFIX`.
- Windows builds use LLVM's official `clang+llvm-23.1.2-x86_64-pc-windows-msvc` archive.
- `--gpu-arch` accepts the AMD chips LLVM 23 adds: `gfx1154`, `gfx1170`, `gfx1171`, `gfx1172`
  and `gfx1310`.
- An AMD code object now names its target `amdgcn-amd-amdhsa-unknown-gfxNNN`, the spelling
  LLVM 23 gives a target ID, where LLVM 22 wrote `amdgcn-amd-amdhsa--gfxNNN`.

### Fixed

- `for i in 0..v.len()` and `for k in 0..=n` with `n: i64` were refused with a type mismatch:
  the literal start was typed `i32` before the end was read. An unsuffixed literal start now
  takes the end's type, so the specification's `for i in 0..slice.len()` in a `partition`
  closure compiles as written. Closes BUG-091.

## [4.15.0] - 2026-10-01

### Added

- The remaining float tensor operations on a tensor that lives on a GPU now run on that GPU
  instead of aborting, and their results stay there: compound assignment (`w -= &g`, `w *= 2.0`),
  slicing (stepped, reversed and at a run-time position), `.t()` and `.permute(...)`, `einsum`,
  the elementwise math methods, and `.map`, `.zip` and `.reduce` over a closure literal, its
  captures included. A compound assignment writes its target's own buffer where the target lives,
  so a host tensor updated with a device operand stays a host tensor. A slice position past its
  axis fails with the host's message before anything is copied. Results match the host bit for
  bit, except `.exp()`, `.log()`, `.tanh()` and `.pow(p)`, which use the GPU vendor's math library
  and may differ in the last bits. A `@gpu` function may now also use the elementwise math
  methods, slices at literal positions, `.t()` / `.permute(...)` and `einsum`, and a `@kernel` body
  may call the math methods. Needs a `neurc` built with the MLIR backend.
- Elementwise math on a GPU needs the vendor's device math library when compiling (libdevice
  from the CUDA toolkit, or ROCm's). Without it, an outlined math operation runs on the host only
  and a `@gpu` or `@kernel` body calling one is a compile error.

## [4.14.0] - 2026-10-01

### Added

- `.sort()`, `.argsort()` and `.topk()` on a float tensor that lives on a GPU now run on that GPU
  instead of aborting, and their results stay there. The order is the host's exactly, indices
  included: equal elements keep their positions and a `NaN` sorts last in either direction. A
  `@gpu` function may sort too, and may return `.topk`'s `(values, indices)` pair. A sort runs
  as a parallel rank sort, with each element counting the elements ordered before it, so the work
  is quadratic in the sorted axis's length. Sorting an integer tensor on a device still aborts at
  the operation, like other integer tensor operations. Needs a `neurc` built with the MLIR
  backend.

### Fixed

- A source comment in the HIR lowering cited an internal spec section number; it now describes
  the rule in plain terms, and the documentation hygiene check passes again.

## [4.13.0] - 2026-09-30

### Added

- Tensor operations outside `@gpu` now run on the GPU a device tensor lives on, where before they
  aborted. With `g` moved there by `.to(Device::GPU(0))`, `&g * 0.5f32`, `&a @ &g` and any tree of
  `+ - * /` and `@` on `f32` / `f64` tensors run as GPU kernels, and their result stays on that
  GPU. `.sum()`, `.mean()`, `.max()` and `.min()` work the same way, both over one axis and over
  the whole tensor. A host operand next to a device one is copied over for the operation. The
  results are the values the host computes, bit for bit: a reduction folds each result element in
  the host's order. An operation whose operands are all host tensors still runs on the host, so a
  program that only moves tensors to `Device::CPU` behaves as it did before. The operators and
  reductions need a `neurc` built with the MLIR backend. Other operations on a device tensor
  still abort at the operation, asking for `.to(Device::CPU)` first: integer tensor arithmetic,
  compound assignment, slicing, the elementwise math methods, `einsum`, `.map` / `.zip` /
  `.reduce`, sorting, and a permuting shape cast.
- Reading or writing one element of a device tensor (`g[i, j]`, `g[i] = v`, `g[i] += v`) copies
  that single element between the host and the GPU. `.clone()` of a device tensor is a second
  buffer on the same GPU. Both work in every `neurc` build.
- A `@gpu` body can use `.sum()`, `.mean()`, `.max()` and `.min()` along an axis.

## [4.12.1] - 2026-09-30

### Changed

- **Breaking:** in a `@kernel` body, reading a `KernelOut` element (`val x = out[j]`) now needs
  `unsafe { }` too, the same as a write. The read races with any other thread writing `j` in the
  same launch, and without the block that race was possible in safe code. To migrate,
  wrap the read: `val x = unsafe { out[j] }`. `out.partition(...)` still needs no `unsafe`.

## [4.12.0] - 2026-09-30

### Changed

- **Breaking:** in a `@kernel` body, writing a `KernelOut` output by index (`out[i] = v`,
  `out[i] += v`) is now a compile error outside an `unsafe { }` block. The compiler cannot prove
  that no two threads write the same element, so `unsafe { out[i] = v }` marks where you vouch
  for it. Reading an element needs no `unsafe`, and `out.partition(...)` stays the safe form.
  Wrapping an existing write in `unsafe { }` is the whole migration. This is the first thing an
  `unsafe` block means; everywhere else it still behaves like a bare block.

## [4.11.0] - 2026-09-30

### Added

- `out.partition(|base, slice| { ... })` in a `@kernel` body writes a `KernelOut` output so that
  no two threads can reach the same element. Each thread that owns an element of the
  grid tensor gets its own run of `out`: with `k` elements of `out` per grid element, thread `n`
  gets elements `n * k` up to `(n + 1) * k` in row-major order, where `n` is the row-major
  position of its grid element. `slice` is that run as a `&mut [T]`, indexed from 0 up to
  `slice.len()` and bounds-checked against the run, and `base` is the `u64` position of its
  first element. Threads in the overhang past the grid tensor's edge run nothing. The closure
  takes two parameters whose types may be left out, returns nothing, and a `return` in it ends
  only the closure. An output whose element count the grid tensor's does not divide is a
  compile error naming both counts.
- `tensor.flat(i)` reads the element at row-major position `i` (a `u64`) of a tensor of any rank
  and static shape, on the host and in a kernel, bounds-checked like any index. It is how a
  partition's `base + i` becomes an input element.

## [4.10.0] - 2026-09-30

### Changed

- A `@kernel` function now takes the tensors it reads as bare `Tensor<T, S>` and the ones it
  writes as `KernelOut<Tensor<T, S>>`. The call borrows both: an input is passed as `a` and
  stays usable afterwards, an output as `&mut r`, and one call cannot pass the same tensor as
  both. Inside the body a `KernelOut` handle is only ever indexed (`out[i, j] = v`, `out[i] += v`,
  or an element read); binding, borrowing, passing, capturing or returning it is a compile error.
  `KernelOut` is a type only in a kernel's parameter list, an input passed as `&a` is refused,
  and a kernel cannot be named as a function value. The `&Tensor` / `&mut Tensor` parameters
  4.9.0 took are now refused with a message naming the new form.

## [4.9.0] - 2026-09-30

### Added

- `@kernel(threads: [...])` runs a function's body once per GPU thread. The launch has one thread
  per element of the first `&mut Tensor` parameter, in blocks shaped `threads` (one to three
  positive integer literals, one per axis, at most 1024 threads a block), with each axis rounded
  up to whole blocks. Inside the body, `thread_id.x` / `.y` / `.z` is the thread's position in the
  grid and `block_id` its block's, as `u32`; neither name exists outside a kernel. A kernel reads
  tensors through `&Tensor`, writes them through `&mut Tensor`, takes numbers and `bool`s by
  value, and returns nothing. Its body may use locals, arithmetic, casts, `if`, `while`, `loop`,
  `for` over a range, `break`, `continue`, `return` and single tensor elements; any other
  construct is a compile error at that construct. Every index is bounds-checked on the GPU, and a
  thread that goes past an extent or divides an integer by zero aborts the program at the call.
  A call stages host tensors to the GPU and copies each `&mut` one back; a tensor already on
  the GPU is used in place. Like bare `@gpu`, a kernel needs a `neurc` built with the MLIR backend
  and a GPU at run time. A malformed `@kernel`, including one with no `threads:`, is now a type
  error; it used to compile as an ordinary function (the `@kernel` half of
  BUG-088).
- `examples/tensors/tensor_kernel.nr` and the `heat_diffusion` showcase, which steps a
  simulation with two kernels over tensors that stay on the GPU.

## [4.8.1] - 2026-09-30

### Docs

- The README's tensor row says `@gpu` functions run as NVIDIA or AMD kernels. AMD shipped in
  4.7.0, but the row still said NVIDIA only. The contributing note links to the Quick Roadmap
  instead of describing GPU lowering as open work.
- `docs/compiler/compilation.md` says an `mlir` build lowers `@gpu` bodies to NVIDIA or AMD
  kernels, and no longer lists running them as a future enhancement.
- The `hir-lowering`, `module-resolution`, `llvm-backend` and `mlir-backend` component docs end
  with `Source` and `See Also`, like the other four, instead of `Resources`. The
  `module-resolution` page also says that a compile-time error in a program of more than one
  module is printed without a location.
- The `argument-binding` and `module-resolution` `CONTEXT.md` files name their entry functions,
  `bind_arguments` and `resolve_program`.
- The comment on the prelude's `Device` enum and one in the `model_shapes` showcase no longer
  say the host is the only device the compiler can target.

## [4.8.0] - 2026-09-30

### Added

- `Device::GPU(n)` names any GPU the machine has, not only GPU 0. `.to(Device::GPU(n))` moves a
  tensor to GPU `n` from the host or from another GPU, and a `@gpu` call runs on the GPU its
  device tensors live on, leaving its result there. A call with only host tensors runs on GPU 0.
  Tensors on two different GPUs in one call abort with ``a `@gpu` call's operands live on GPU 0
  and GPU 1``, and an index the machine lacks with ``names no GPU: this machine has <count>``.
  The GPU runtime keeps a context, stream, device arena and copy of each kernel module per GPU.
  None of it has run on a machine with two GPUs yet: the suite checks it against a two-device
  fake driver.

### Changed

- The device arena that stages a `@gpu` call's buffers moved from generated LLVM IR into the GPU
  runtime, which keeps one per GPU.

## [4.7.0] - 2026-09-30

### Added

- `neurc compile` and `neurc run` take `--gpu-arch <CHIP>`. An `sm_NN` chip builds for NVIDIA, as
  before, and `sm_60` is still the default. A `gfxNNN` chip lowers `@gpu` bodies through `rocdl`
  to an AMD code object for that chip, and links a GPU runtime over HIP (`libamdhip64.so`, opened
  at run time) instead of the CUDA driver. `@gpu(fallback: true)`, device-tensor transfers with
  `.to(Device::GPU(0))` and the missing-GPU diagnostics (`needs an AMD GPU, and none is usable`)
  work the same on both. Compiling for AMD needs ROCm's `ld.lld`. An AMD build's device tensors
  report `kDLROCM` over DLPack. A chip LLVM 22 does not know is refused with a diagnostic; an
  unknown AMD chip would otherwise have crashed instruction selection.

### Changed

- The CUDA and HIP runtimes are generated from the same C source, `gpu_runtime.c`, and differ
  only in a vendor block. `tools/regen_gpu_runtime.sh` writes both.
- CI's MLIR job installs `lld`, so the suite's AMD builds run there.

## [4.6.1] - 2026-09-30

### Fixed

- A program whose `@gpu` functions all have `fallback: true` runs their host bodies when the GPU
  is present but its driver cannot load the program's kernels (a driver older than the PTX, or a
  chip too old to compile it). It aborted with `GPU error: cuModuleLoadData failed` before
  `main`. A later `.to(Device::GPU(0))` reports the refused kernels as the reason no GPU is
  usable.

### Changed

- `tools/regen_gpu_runtime.sh` regenerates the GPU runtime's IR from its C source in one step,
  and the IR no longer carries `; Function Attrs:` comments for attribute groups it does not have.

## [4.6.0] - 2026-09-30

### Added

- `.to(Device::GPU(0))` moves a tensor's elements into the memory of the first NVIDIA GPU, and
  `.to(Device::CPU)` brings them back. The tensor keeps its handle, the old buffer is freed,
  and a tensor already on the requested device is not copied. A `@gpu` call reads a device
  tensor where it is instead of copying it over, and a call given one returns its result on the
  GPU too, so a chain of `@gpu` calls keeps its data on the device until `.to(Device::CPU)`.
  Host operands next to a device one are still copied in. A call with only host tensors
  behaves as before.
- Host code refuses a device tensor. Indexing, arithmetic, reductions, `.clone()` and the other
  host operations abort with ``panic: this tensor lives on a GPU, where host code cannot read
  it: move it back with `.to(Device::CPU)` first`` at the operation, instead of dereferencing
  device memory.
- Transfers need no MLIR backend. A program whose only GPU use is `.to` looks for a GPU at its
  first transfer, and without one aborts with ``panic: `Device::GPU` needs an NVIDIA GPU, and
  none is usable: <reason>``. Only GPU 0 can hold a tensor for now: `Device::GPU(n)` for any
  other `n` aborts with a diagnostic naming it. On Windows a transfer to a GPU still aborts.
- `examples/tensors/tensor_device.nr` keeps a tensor on the GPU across ten `@gpu` calls. The
  `gpu_layer` showcase moves its weights to the GPU once, before the first batch.

### Changed

- Every Unix link passes `-ldl`, not only a program with `@gpu` functions, since any `.to`
  links the GPU runtime.

## [4.5.2] - 2026-09-30

### Fixed

- A name bound twice in one closure's parameter list, or in one `match` arm's pattern, is a
  compile error (BUG-090). `|a: i32, a: i32| a` and `E::P(q, q) => q` compiled and read the
  last value. A function's parameter list and a destructuring `val` already refused a repeated
  name.

### Changed

- `tools/clean_stale_target.py` also scans build directories nested one level inside the
  target directory, which is where a build with its own `CARGO_TARGET_DIR` (usually an MLIR
  build) keeps its profiles. It skipped them before, so their stale artifacts were never removed.

## [4.5.1] - 2026-09-30

### Changed

- Building the compiler needs Rust 1.98.1 or later (was 1.85). The workspace moves to the
  2024 edition and Cargo's version-3 resolver, which picks dependency versions that fit the
  declared minimum Rust. Code is formatted with the 2024 style edition, and nested `if let`s
  are collapsed into let chains.
- The parser no longer allocates an error message for every expression it parses. Its
  end-of-input errors were built eagerly inside `ok_or`, on the success path too.
- `neurc compile --help` and `neurc run --help` say what the optimization levels mean: `-O0`
  (the default) is a debug build where integer overflow panics; `-O1` to `-O3` wrap.
- Lint suppressions are `#[expect(...)]`, enforced by a workspace `allow_attributes` lint, so
  one that stops firing is reported. Seventeen test modules had been hiding unused imports
  behind `#[allow(unused_imports)]`; the imports are gone.
- Dependencies refreshed within their semver ranges. `tempfile` is a workspace dependency.

### Fixed

- An array length past `u32::MAX` is a type error. LLVM counts array elements in 32 bits, and
  the backend truncated a longer one: `[i32; 4294967298]` compiled as `[2 x i32]`.
- A long array type no longer aborts the compiler. Deciding whether an array binding holds a
  `string` listed every element first, so a `[i32; 4294967295]` parameter asked for 256 GiB.
  The element type answers for all of them now.

## [4.5.0] - 2026-09-30

### Added

- `@gpu(fallback: true)` gives a `@gpu` function a CPU copy. The program checks for a usable
  NVIDIA GPU once, at startup, and every call then runs the kernels if it found one and the host
  copy if not, with the same result either way. The body must still be one the GPU path can
  lower. `fallback:` takes the literal `true` or `false`. A program that also has a bare `@gpu`
  function still aborts at startup without a GPU. A `neurc` built without the MLIR backend, or
  on Windows, compiles a fallback function to its host copy only and warns that it always runs
  on the host.

## [4.4.1] - 2026-09-29

### Changed

- A `@gpu` call waits on the GPU once instead of once per kernel. The GPU runtime hands every
  launch the same stream, the kernels of one body queue on it without a host wait between them,
  and the wrapper no longer waits between copying the operands in and launching. A small
  two-kernel call costs less than half what it did. Results are unchanged.
- `neurc check` on a `neurc` built with the MLIR backend refuses a `@gpu` body that cannot
  become a kernel, as `compile` does. It used to pass it.

### Fixed

- A reference a call returns keeps its source borrowed (BUG-035). `val b = id(&s)` attached
  the borrow to nothing, so `s` could be moved into another call while `b` still read its freed
  buffer. A binding that takes a call's reference result, by declaration or assignment, now
  holds the borrows of the call's `&` / `&mut` arguments and of its borrowed receiver.
- A function that returns its own `string` parameter no longer leaks the buffer (BUG-039).
  The binding its result initializes, or a `mut` binding it is assigned to, owns the buffer
  exactly when the argument did, forwarded through any number of such functions.
- A store through a borrow destroys the value it displaces when that value's type owns what it
  holds (a user `Drop` type, a `Vec`, a map, or a holder of one). Through a `&mut` parameter, a
  `&mut self` receiver or `*r`, the destructor never ran and the collection leaked. A displaced
  `string` or tensor still leaks (BUG-077, narrowed).
- A `string` literal stored through a borrow no longer aborts the program in `free`
  (BUG-089). The owner of the place released it at scope exit as the heap buffer its flag
  promised. A store through a borrow now leaves every `string` position it writes owning heap
  bytes.

### Docs

- `docs/BUGS.md`: BUG-030 is closed as no longer reproducible (a collection read copies its
  `string`, and no other element type can be moved out of one). BUG-088 no longer lists `@gpu`,
  which is now a compile error where it cannot run. BUG-026 records why the borrow checker
  blocks the fix.

## [4.4.0] - 2026-09-29

### Added

- `@gpu` runs a function on the GPU. Put bare `@gpu` on a free function whose body is
  straight-line element-wise `+ - * /` or `@` over `f32` / `f64` tensors of static shape, and
  every call runs that body as NVIDIA kernels. Callers still pass and receive ordinary tensors.
  Generic functions qualify per instance, and a `pool` block releases the device memory its
  calls used. See `examples/tensors/tensor_gpu.nr` and `examples/showcase/gpu_layer.nr`.
- `@gpu` never falls back to the CPU. A body the GPU path cannot lower is a compile error at
  the function, and so is any `@gpu` function on a `neurc` built without the MLIR backend. A
  program run with no usable NVIDIA GPU stops before `main` with
  ``panic: `@gpu` needs an NVIDIA GPU, and none is usable: <reason>``.
- A GPU runtime for the kernels, linked into the program. It opens the CUDA driver when the
  program starts, so a binary needs only the NVIDIA driver to run, and compiling needs no CUDA
  toolkit.
- The examples harness accepts a `gpu` marker in `examples/expected.txt` for programs that need
  a GPU.

### Changed

- The checker refuses `@gpu` on a method, with arguments, or next to `@grad`.
  `@gpu(fallback: true)` is refused as not supported yet.
- A `@grad` body can no longer differentiate through a call to a `@gpu` function, which would
  have run its body on the host. Mark the callee `@no_grad` to call it as a constant.
- `llvm_backend::compile` and `compile_to_ir` take `&[ExternalBodies]`, one set per memory kind,
  instead of `Option<&ExternalBodies>`.
- `mlir_backend::lower_for_gpu` lowers only `@gpu` functions and returns
  `MlirError::GpuBodiesNotLowered` for any it cannot lower. `lower_for_link` no longer takes
  `@gpu` functions.

## [4.3.0] - 2026-09-29

### Added

- GPU tensor bodies run on device memory. When the LLVM backend links bodies marked as GPU
  launchers, the function around each one copies every tensor operand to the device, gives the
  kernels a device buffer for the result and copies the result back. Callers still pass and
  receive host tensors. A buffer a body needs between two kernels comes from the same device
  allocator. That allocator is a second linear arena: one 64 MiB chunk of device memory, one
  release per call, and a spill to the GPU runtime when a buffer does not fit. A failed device
  allocation aborts with a diagnostic rather than handing a kernel a null buffer. Nothing in
  `neurc` runs GPU bodies yet; that arrives with `@gpu`.
- `pool` blocks release device memory too. In a program with GPU bodies, a `pool` block marks
  the device arena on entry and restores it at exit after its `PoolAware` sweep: one batched
  release per device.

### Changed

- `llvm_backend::ExternalBodies` has a `memory` field, `BodyMemory::Host` or
  `BodyMemory::Device`, saying where the linked bodies' buffers must live.
- `mlir_backend::lower_for_gpu` leaves out a body with a rank-0 tensor in it. Such a body has no
  parallel axis to launch over, so it stays on the LLVM backend.

## [4.2.0] - 2026-09-29

### Added

- The MLIR backend lowers tensor bodies to GPU kernels. `lower_for_gpu` takes the same bodies
  the `mlir` build links (straight-line element-wise arithmetic and matrix products over static
  `f32` / `f64` tensors) and turns each `linalg` op into a kernel, tiled into blocks and threads.
  NVIDIA targets go through `nvvm` and embed PTX, so compiling needs no CUDA toolkit. AMD targets
  go through `rocdl` and embed a code object for the named chip; building it needs ROCm. The
  host side keeps the CPU path's calling convention and launches through MLIR's GPU runtime ABI.
  Nothing in `neurc` calls it yet: programs still run on the CPU until `@gpu` lands.

## [4.1.0] - 2026-09-29

### Added

- `neurc` built with `--features mlir` routes tensor arithmetic through the MLIR backend. A
  function whose body is straight-line element-wise arithmetic or a matrix product over `f32` /
  `f64` tensors of static shape (owned or `&`, with scalar operands broadcast) is lowered to MLIR
  `linalg`, bufferized and linked into the program, wrapped so its callers see the ordinary
  tensor ABI. Every other body, integer tensor arithmetic included, stays on the LLVM backend,
  and a program computes the same answers on either build. The default build is unchanged and
  still needs no MLIR.
- The MLIR lowering accepts borrowed tensor operands (`&Tensor` parameters, `&a + &b`) and a tail
  expression as a body's value.

### Changed

- `llvm_backend::compile` and `compile_to_ir` take a fifth argument, the bodies another backend
  computed (`None` for none).
- CI runs the `neurc` end-to-end suite and every example again with MLIR routing on.

## [4.0.0] - 2026-09-28

Phase 3, automatic differentiation, is complete. The derivative is Neuro's own reverse-mode
transform over the typed HIR, built at compile time: `@grad` with `wrt:` and `order: 2`,
`.backward()` / `.grad()` / `.hessian()` / `.zero_grad()`, differentiation through calls,
control flow and function values, elementwise math, and the `.detach()` / `@no_grad` fences.
Phase 4, GPU acceleration, is next.

### Fixed

- A generic struct literal takes its instance from the expected type. `val w: W<i64> = W { a: 5 }`,
  and the same literal as a function's tail, `return` value or `match` arm under a `W<i64>`
  return type, were refused as `W<i32>`, and a field value past the `i32` range as out of range.
  `Option::Some(5)` under `Option<i64>` already worked this way.
- Passing a function value to a generic function whose parameter is a function type naming a
  type parameter (`func apply<T>(x: T, f: (T) -> T)`) is refused with a message that says so. It
  was reported as `expected fn(i32) -> i32, found fn(i32) -> i32`.
- The hint for an uninferable `Tensor::scalar(...)` suggests `Tensor::<f32, []>::scalar(...)`.
  It suggested a `[3, 3]` turbofish, which `scalar` refuses.
- The Windows build finds the Windows SDK's system libraries. With the static CRT, `llvm-sys`
  links `psapi`, `shell32` and the rest as static libraries, which rustc looks up only on its
  own search paths, so the Windows CI leg failed with ``could not find native static library
  `psapi` ``. The CI setup adds the SDK's `um\x64` directory through Cargo's home config, and
  the installation guide gives the same step for a local build.

### Docs

- `docs/BUGS.md` records BUG-088 (an unknown attribute such as `@gpu` or a misspelled
  `@no_grad` is accepted and ignored).
- The README marks Phase 3 complete and points contributors at Phase 4.

## [3.19.4] - 2026-09-28

### Changed

- The largest compiler source files are split by concern, with no change in behaviour: the
  emitted LLVM IR of every example and benchmark is byte-identical at `-O0` and `-O3`.
  `llvm-backend`'s drop machinery becomes `codegen/drops/` (owned strings, moves, displaced
  values, `string` positions, emission) and its loop codegen `codegen/statements/loops.rs`;
  the autodiff tape becomes `autodiff/tape/` (control flow, leaves, calls, positions);
  `hir-lowering`'s items become `items/` (registration, monomorphization, lowering); the
  checker's statements become `type_checkers/statements/` (loops, places, returned
  references); the parser's expressions gain `expr_prefix.rs`, `expr_infix.rs` and
  `expr_turbofish.rs`; and the lexer's literal decoding moves to `tokens/strings.rs` and
  `tokens/numbers.rs`.

## [3.19.3] - 2026-09-28

### Fixed

- A value placed into an enum payload or a newtype is moved. `Option::Some(v)`, `Ok(v)`,
  `E::V(v)`, `E::V { f: v }` and `Name(v)` did not mark `v` as moved, so a later read or a
  second move compiled, and an owner such as a `Vec` was released twice.
- A newtype construction hands its argument's ownership to the newtype. `val h = Held(p)` left
  `p` owning the value too, so a `Drop` type's destructor ran twice and a `Vec` was freed twice,
  even in a program that never touched `p` again.
- A move inside one arm of an `if` or `match` counts after it. Reading the binding past the
  branch was accepted, and when the branch had run it read a value the callee had already
  released. An arm that ends in `return`, `break`, `continue` or a `panic` still leaves the
  binding usable past the branch. The language reference and the `move_semantics` example taught
  the old rule and now teach this one.
- A move followed by `break` counts after the loop, and a move followed by `continue` is refused
  like one at the end of the body, since the next iteration repeats it. `break v` moves `v`.
  All three compiled and freed the moved value twice.
- An owned `string` wrapped in a newtype is released: `Name("ab" + "c")`, a function returning
  such a newtype, and `Name(s)` over an owned binding each leaked the buffer (BUG-083).
- `main` must be `func main() -> i32`. Any other signature compiled and exited with whatever the
  return register held, or bound `argc` to a parameter (BUG-084).
- Arithmetic made only of literals takes the type its context expects, as a lone literal does:
  `val d: u8 = 200 + 50` and `const Z: u8 = 255 - 255` were refused as `i32`, and
  `val big: i64 = 5000000000 + 1` as out of range.
- A constant that overflows its type or divides by zero is a checked error on its initializer.
  It passed `neurc check` and failed in the backend without a location, once as an internal
  compiler error.

### Added

- A `matmul` benchmark: `@` on `[256, 256]` `f32` tensors against the same loop in C++ and
  Python. The README's performance table is re-measured on LLVM 22 and includes it.

### Docs

- `docs/BUGS.md` records BUG-085 (a struct passed by value leaks its `string` fields).

## [3.19.2] - 2026-09-28

### Fixed

- A string literal, an interpolated string's text, or a `panic` message that contains `\0`
  keeps every byte after it. The constant was built through a C string and ended at the first
  NUL, while the stored length still counted the rest, so `"a\0bc".slice(2..4)` and `println`
  read past the end of the constant.
- The Windows CI's LLVM setup finds vcpkg's static libxml2 archive by pattern. libxml2 2.15 no
  longer names it `libxml2s.lib`, which failed the Windows test leg before the build started.

### Docs

- The getting-started pages match the compiler: correct paths to `examples/basics/`, the real
  source of `hello.nr`, the `--emit` flag, and a Power exercise whose result fits in an exit
  status. The stale feature summary in the quick start is replaced by links to the README
  capability table.
- The CLI and troubleshooting guides describe what the compiler does now: division by zero and
  `-O0` overflow print a located `panic:` and abort, a binary is kilobytes rather than
  megabytes, the object file goes to a temporary directory, and the Windows linker order is
  `clang`, `lld-link`, `cl.exe`. Unplanned "future" CLI flags are gone; the planned ones link to
  the roadmap.
- The component docs for the lexer, parser, checker, backends and module resolution are cut to
  the shape of the newer ones: the lexer and parser docs link to the token and AST definitions
  instead of pasting them, the checker's pass table lists all its passes, `compile_to_ir` and
  the argument-binding stage are documented, `emit_smoke_module` (no longer public) is gone, and
  the backend's IR example is real `-O0` output.
- The strings reference documents the escape sequences. The modules reference warns that a
  local binding does not shadow an imported name. The README control-flow row says
  `else if`, not `elif`.
- `docs/BUGS.md` records BUG-084 (a `main` with the wrong signature compiles).

## [3.19.1] - 2026-09-27

### Changed

- `neurc compile` now writes the intermediate object file into a temporary directory that
  is removed once linking finishes, including when the link fails. Before, it was kept
  in the system temp directory whenever linking failed.
- The release smoke test is now an inline CI step (compile two examples with the release
  `neurc`, check their exit codes) instead of a Python script, and the per-OS artifact
  upload steps are one step.

### Removed

- The `unicode-ident` dependency and the unused `Lexer` type from `lexical-analysis`. The
  logos identifier regex already applies Unicode XID rules; `tokenize()` is the slice's
  only entry point.
- Duplicate helpers in the compiler: type predicates in `hir-lowering` and `semantic-analysis`
  that repeated ones already defined, `TypeMapper` wrappers over `Type` methods, and a
  hand-written zero constant that inkwell already provides. The constant folder's
  float-to-integer cast now uses Rust's saturating `as`, which has the same semantics as
  `llvm.fpto{s,u}i.sat`.

## [3.19.0] - 2026-09-27

### Changed

- The compiler builds against LLVM 22 (inkwell's `llvm22-1` feature). Export
  `LLVM_SYS_221_PREFIX` instead of `LLVM_SYS_201_PREFIX`: `/usr` with Arch's stock `llvm`,
  `/usr/lib/llvm-22` from apt.llvm.org, `$(brew --prefix llvm@22)` on macOS. See the
  [installation guide](docs/getting-started/installation.md).
- The optional MLIR backend moves to melior 0.27.8 and mlir-sys 220.0.2 (MLIR 22). Its variables
  are now `MLIR_SYS_220_PREFIX` and `TABLEGEN_220_PREFIX`, and they must name the same prefix as
  `LLVM_SYS_221_PREFIX`. A libclang 20 is no longer needed.
- Windows builds use LLVM's official `clang+llvm-22.1.8-x86_64-pc-windows-msvc` archive.
  `.cargo/config.toml` builds the compiler with the static CRT on that target to match it, and
  the archive's `xml2s.lib` reference is met with a static libxml2 copied into its `lib`
  directory.

### Fixed

- Four end-to-end tests failed on Windows because they expected an exit status truncated to
  one byte, which only POSIX does. The test programs now reduce the value themselves.

## [3.18.1] - 2026-09-27

### Fixed

- An enum holding an owner (a `Vec`, a tensor, a non-`Copy` struct) now moves instead of being
  copied, so using it twice is a compile error rather than a double free (BUG-082, partly: an
  enum's `string` payload still leaks). An enum of `Copy` payloads still copies.
- `??`, `?` and a `match` arm that binds an owning payload now move their operand, and a
  function's last expression moves its value exactly as `return` does, through any nesting of
  `if`, `match` and blocks. Reading an owning `Option` twice, or handing back a field of a
  `&self` receiver from a method's tail, used to free the same buffer twice. A `match` that binds
  an owning payload out of a borrowed value is now a compile error.
- An enum that holds itself inline, directly or through a struct, array, tuple or another enum,
  is a compile error. It used to overflow the compiler's stack.
- A newtype takes `impl` blocks and trait impls: methods with any receiver, associated
  functions, user traits (through a bound or `&dyn`) and operator traits (BUG-078). `.0` on a
  borrowed newtype reads the inner value instead of failing in codegen.
- A syntax or lexical error is printed with its file, line, column and a caret, the way a type
  error is (BUG-079).
- A turbofish on a method call that declares no type parameters is a compile error, as it is on
  a function (BUG-080).
- A comparison through an operator trait against a value that is not a variable, such as
  `p == P { x: 1 }` or `p == arr[0]`, compiles instead of stopping with an internal error
  (BUG-081).
- `match` on a borrowed enum or scalar (`d: &Dir`) tests the value behind the borrow, as
  `match self` in a `&self` method already did.
- A `&mut self` method called on an array, `Vec` or tuple element, or on a field reached
  through a `&mut` parameter, writes through to it. The first stopped with an internal error
  and the second was refused.
- Indexing or reducing a slice, a shape cast or a `.detach()` result that no binding holds, such
  as `t[0..2][1]` or `m.t()[0, 1]`, leaked a buffer each time. An enum method returning an owned
  `string` leaked it the same way.
- An undefined name in an initializer is reported once. Every later use of the binding used to
  add an "uninitialized", "undefined" or `bool` mismatch error.
- An `impl` for one instance of a generic type, or with renamed parameters, is reported at the
  `impl` with the form to write, instead of as a type mismatch inside its body.

## [3.18.0] - 2026-09-27

### Added

- Enums take `impl` blocks and trait impls, the same as structs. That covers `&self`,
  `&mut self` and consuming `self` methods, associated functions such as `Light::start()`, and
  user traits. Those dispatch statically through a `T: Trait` bound or dynamically through
  `&dyn Trait`, default methods included. It also covers operator traits: `impl PartialEq for
  Light` gives `==`. A `&mut self` method may assign a whole new variant to `self`. A generic
  enum's `impl<T> Tree<T>` is monomorphized per instance, and an enum can drive a `for` loop
  through `impl Iterator`. An `impl` member named like one of the enum's variants is a compile
  error, since `Shape::Circle` would name either, and so is `impl Drop` on an enum.
  Example: `examples/types/enum_methods.nr`.

## [3.17.0] - 2026-09-27

### Added

- `.item()` reads the one element of a rank-0 tensor as its element type, so
  `scores.sum(axis: 0).item()` is an `i32` for an `i32` tensor and a `@grad` loss prints as a
  plain number. It reads rather than consumes: it works through a `&Tensor<T, []>` and the
  tensor stays usable. Inside a `@grad` body the gradient flows back through it. Calling it on
  a tensor with any axis is a compile error.

### Fixed

- Indexing or slicing a tensor that no binding owns, such as `make()[1]` or
  `grid.sum(axis: 1)[0]`, leaked that tensor's buffer on every evaluation. It is now released
  once the element or the slice has been read.

## [3.16.0] - 2026-09-27

### Added

- `.to_checked::<T>()` on an `f32` or `f64` converts to the integer type `T` and returns
  `Option<T>`: `Some` of the value truncated toward zero, or `None` when it does not fit `T` or
  is NaN. These are exactly the cases where `as` saturates or maps NaN to `0`. The bounds are
  exact: `9223372036854775807.0` is `2^63` as a float, so converting it to `i64` gives `None`.
  Calling it without a type argument, with a non-integer one, or on a non-float receiver is a
  compile error.
- The warning `float-cast-out-of-range`: an `as` from a float to an integer whose operand is a
  compile-time constant (a float literal, a `const`, or arithmetic over those) that the target
  cannot hold, or NaN. The program still compiles and the cast still saturates.
  `@allow(float_cast_out_of_range)` on the enclosing function or method silences it.
- `examples/showcase/quantized_readings.nr` quantizes sensor readings to bytes with
  `.to_checked`, rejecting the ones a byte cannot hold instead of clamping them.

## [3.15.2] - 2026-09-27

### Fixed

- The gradient and DLPack differential harnesses link on Windows again. `neurc` emits
  MSVC-target objects there, which call `__chkstk` for any stack frame over a page, and the
  MinGW `cc` the harnesses link with only provides the same probe as `___chkstk_ms`. The link
  step now aliases one to the other.

## [3.15.1] - 2026-09-27

### Docs

- `DESIGN.md` explains automatic differentiation as the compile-time transform over the typed
  HIR that ships, not the Enzyme pass it once proposed, and no longer places MLIR lowering and
  DLPack interop in the wrong phases.
- The README and `CONTRIBUTING.md` link to the Quick Roadmap instead of restating phase
  progress, list all slices in their layout trees, and say that the driver does not yet route
  through `mlir-backend`. The README example now matches `examples/structs/neuron.nr` exactly.
- Stale claims corrected: nested struct fields, tensor broadcasting and by-value tensor
  arithmetic were listed as unsupported or planned; shipped items were listed as future work in
  the parser and checker component docs; the type reference showed a diagnostic format the
  compiler no longer prints; the getting-started HIR item counts were out of date; the parser
  doc showed an error location the driver never prints.
- The lexer and backend component docs link to their error enums instead of pasting stale
  copies. The `neuro-hir`, `ast-types` and `neurc` `CONTEXT.md` files list their full public
  surface and dependencies.
- Em dashes are gone from tracked docs, every code fence names its language, and the
  troubleshooting issue template no longer closes its own fence early.
- `docs/BUGS.md` records BUG-078 (a newtype cannot take an `impl` block) and BUG-079 (a syntax
  error is reported without its line and column).

## [3.15.0] - 2026-09-27

### Added

- `.step(n)` on a range keeps every `n`th value of the walk, as a `for` head
  (`for i in (0..100).step(5)`) and as a tensor index axis (`t[(0..n).step(2)]`). `.rev()` goes
  beneath it, so `(0..100).rev().step(5)` strides down from 99. It composes with
  `.enumerate()`, `.map` / `.filter`, labels and inclusive ranges, and a stepped slice's extent
  is the range's divided by `n`, rounded up.
- The stride has the range's own type and must be positive: a constant below one is a compile
  error, and a zero stride computed at run time panics with `range step must be positive`. A
  tensor slice's stride must be a constant. The loop never adds past its bound, so
  `(0u8..255).step(10)` stops at 250.
- `@grad` bodies differentiate through a stepped loop and a stepped slice; there the stride must
  be an integer literal.
- `examples/control_flow/for_range_step.nr`, and `examples/showcase/replay_buffer.nr` now skips
  frames with `.step(2)`.

### Fixed

- BUG-031: `.step(n)` was specified on ranges but did not exist, so every spelling of it failed
  to compile.

## [3.14.0] - 2026-09-27

### Added

- `t.detach()` hands back a tensor's data cut out of the gradient: inside a `@grad` body the
  result is a constant to the derivative. It consumes `t`, like a shape cast, and the result
  starts with an empty gradient slot; `t.clone().detach()` keeps `t`. A borrowed tensor cannot
  be detached.
- `@no_grad` on a free function makes every call to it from a `@grad` body a constant: the call
  runs as written and its body is never differentiated, so it may use `.max()`, method calls and
  anything else a derivative would refuse. Outside a derivative it is an ordinary function. It
  takes no arguments, cannot share a function with `@grad`, and is refused on a method. A
  `@no_grad` call inside a `@grad` body may not borrow its argument `&mut`, and may pass only
  numbers, tensors and shared borrows.
- Both fences hold under `@grad(order: 2)`: `.hessian()` differentiates the gradient with the
  fenced values held fixed.
- `examples/showcase/td_value_fit.nr`: temporal-difference value learning whose bootstrapped
  target is fenced by `.detach()` and by a `@no_grad` function, which train identically, against
  the unfenced residual gradient.

## [3.13.0] - 2026-09-26

### Added

- `@grad(order: 2)` takes second derivatives: after `.backward()`, `w.hessian()` borrows the
  Hessian of each differentiated parameter beside `w.grad()`, shaped `S ++ S` for a parameter
  of shape `S`. It is reverse mode applied to the derivative itself, so branches, loops,
  calls, function values, `@`, reductions and elementwise math are differentiated twice at
  compile time. `order: 1` is the default spelled out; any other order, and `order: 2` on a
  method, is refused at the argument.
- The Hessian has a slot of its own in each tensor's control block. Reading it empty panics;
  `.zero_grad()`, a shape cast and a first-order `.backward()` empty it; it is released with
  its tensor and never taken from a `pool` arena.
- Under `order: 2`, an element read at a run-time position and a by-value parameter that is
  neither a number nor a tensor are refused at the construct.
- A `loop` whose first way out is `if !condition { break }` is differentiated as the `while` it
  spells, in any `@grad` body.
- `examples/showcase/newton_fit.nr`: one logistic fit solved by Newton's method, its step read
  off `.hessian()`, and by gradient descent.
- `tools/grad_differential.py` gains nine Hessian cases, each compared against central finite
  differences of the compiled `.grad()` and against a Hessian written out by hand.

## [3.12.1] - 2026-09-26

### Fixed

- A store into an array element or a nested field destroys the value it displaces, as a store
  into a binding's own field already did. An element's old destructor never ran, and a
  `[string; N]` element store leaked the displaced buffer (BUG-075).
- A borrow shadowing an owner of the same name no longer lets a store through it release the
  owner's value, which was then released again at its scope exit: a double free (BUG-076).
- A `Drop` value no binding owns is destroyed once read: a discarded call result, a temporary a
  field is read from, a struct literal read the same way, and a temporary `&self` receiver
  (BUG-047).
- Array, slice and tensor indices are bounds-checked in every build. Release builds dropped the
  check and read or wrote past the storage (BUG-068).
- A line opening with `-`, `&` or `|` begins a new statement, so a tail expression may start with
  a minus. It used to continue the line above, and `x = 3` followed by `-x` assigned `3 - x`.
  Inside an unclosed `(` or `[` every line continues, which also lets a line open with `*` there
  (BUG-069).
- A store into a field, an element or a tensor coordinate is refused while the binding it belongs
  to is borrowed, as a store into the whole binding is. The borrow saw the write, and a
  displaced `string` was freed under a live `.slice` view (BUG-070).
- A function value may not be returned or stored through a reference, since a closure reads its
  captures from the frame that built it. Both were accepted and read a dead frame. A `pool` call
  may now pass a closure beside an outer `&mut` (BUG-072).
- Output printed before a panic comes before the panic's diagnostic when both streams share a
  pipe (BUG-067).
- A local shadowing a labelled function takes the call, instead of the call being checked
  against the function's labels and arity (BUG-034).
- The element-type diagnostic names the operator written, not `+=` for every `+` (BUG-074).

### Added

- A plain function name is a value of its function type: `apply(square, 3.0)`, `val f = square`,
  and `w.map(square)` in a `@grad` body. A generic function's bare name is still refused
  (BUG-071).
- Half-precision tensors compute: elementwise operators, a half scalar broadcast, compound
  assignment, `@`, `einsum` and the four reductions, each element in `f32` and rounded back once,
  and a reduction accumulating in `f32` (BUG-073).

### Docs

- `docs/BUGS.md` records BUG-077 (a store through a borrow never destroys the value it displaces)
  and drops the ten entries fixed here.

## [3.12.0] - 2026-09-26

### Added

- Elementwise math: `.exp()`, `.log()`, `.sqrt()`, `.tanh()`, `.abs()` and `.pow(p)` on `f32` /
  `f64` scalars and on float tensors of any element type, half precision included. A tensor
  receiver is read, not moved, and the result has its shape; `.pow` takes its exponent as a
  scalar of the element type. Out-of-domain inputs give IEEE 754 values (`-inf`, NaN), not
  diagnostics. Integers and half-precision scalars have none of them.
- Each is differentiated in a `@grad` body: `exp(x)`, `1/x`, `1/(2 sqrt(x))`, `1 - tanh(x)^2`,
  `p x^(p-1)` with the exponent held constant, and `sign(x)` for `.abs()`, which is 0 at
  exactly 0. Half-precision math in a `@grad` body is refused at the call.
- `examples/tensors/tensor_math.nr`, and `examples/showcase/logistic_fit.nr`: logistic
  regression with an elastic-net penalty trained by its own derivative.
- `tools/grad_differential.py` gains four cases, checked against finite differences: every
  tensor rule, the scalar forms with an argument as the exponent, `.abs()` at zero, and math
  inside a loop and a branch.

### Docs

- `docs/BUGS.md` records BUG-073 (half-precision tensors refuse arithmetic and reductions) and
  BUG-074 (that diagnostic calls `a + b` a compound assignment).

## [3.11.0] - 2026-09-26

### Added

- `@grad(wrt: [...])` picks what a derivative is taken with respect to. An entry is a
  parameter's name, or on a method a path from `self` through exported fields and literal
  array positions to a tensor (`self.head.w`, `self.heads[1]`). What the list leaves out is a
  constant with no gradient and may be passed by value or by `&`; `.backward()` fills only the
  listed slots, the receiver's fields included, and holds the receiver mutably borrowed until
  it runs when a path goes through it.
- A `wrt:` entry that selects nothing is a type error at the entry: an unknown or non-tensor
  name, a duplicate, a private field, an index past the array's end, a `self` path in a
  function or on a `&self` method, and an empty list.
- Attributes take labelled arguments, `@name(label: expression)`, beside bare identifiers.
- A `@grad` body may `.clone()` a tensor, which is how a tensor field becomes an operand of
  `@` or `*`, and may read an element of a fixed-length array field at a literal position.
- `examples/showcase/frozen_features.nr`: a model whose head is fine-tuned through a
  `wrt:`-selected `@grad` method while its feature layer stays frozen.
- `tools/grad_differential.py` gains two cases, checked against finite differences: one
  selecting parameters, one selecting receiver fields.

### Changed

- `@grad(order: ...)` and any other argument are refused by name, as not supported yet.

## [3.10.0] - 2026-09-26

### Added

- A `@grad` body may call through a function value whose target the compiler can name: a
  closure (its captures enter the derivative like any value the body reads), a `>>`
  composition, a `|>` stage into a closure, and a helper's function-typed parameter. `.map`,
  `.zip` and `.reduce` in a `@grad` body are differentiated too, unrolled one call per
  element, up to 1024 elements over a static shape.
- A `@grad` function may take a function-typed parameter. Each distinct function a
  `.backward()` call passes there, a closure or a composition written at the call, gets a
  derivative of its own; a closure's captures are read where the call is.
- A function value chosen at run time (an `if` whose arms give different functions, one
  reassigned in a branch or loop, or an ordinary function's parameter passed on into a
  `@grad` call) is refused where the choice is made, with a hint to call each function
  directly.
- `examples/showcase/activation_fit.nr`: one neuron trained under two activations passed
  into the same `@grad` loss.
- `tools/grad_differential.py` gains two cases, checked against finite differences.

### Documentation

- Recorded BUG-071 (a function name is refused as a value outside `|>` and `>>`) and BUG-072
  (a function value can be stored into a struct field or through a `&mut`, and a `pool` refuses
  every call handing one to a callee that also takes an outer `&mut`).

## [3.9.2] - 2026-09-26

### Documentation

- README roadmap table: SGD leaves Phase 3 and ships with Phase 5's optimizer trait, where
  the optimizer design already lives; Phase 3 lists elementwise math (`exp`, `log`, `sqrt`,
  `tanh`, `abs`, `pow` as methods, each with a derivative rule) in its place.

## [3.9.1] - 2026-09-26

### Documentation

- Recorded four open defects in `docs/BUGS.md`, each with a verified repro, root cause and fix
  sketch: BUG-070 (a field or element store is accepted while the binding is borrowed, which
  reaches a heap-use-after-free through a live string view), BUG-069 (a line opening with `-`,
  `&` or `|` continues the statement above it, so `x = 3` followed by `-x` assigns `3 - x`),
  BUG-068 (release builds omit the array, slice and tensor bounds checks) and BUG-067 (a panic
  diagnostic prints ahead of earlier buffered output when stdout and stderr share a pipe).
- BUG-031 (`.step(n)` on a range) is now scheduled as a roadmap item; its entry says so.

## [3.9.0] - 2026-09-26

### Added

- `@grad` on a method. The method differentiates its tensor parameters under a function's
  signature rules, and its receiver is a constant: the body may read the receiver's number,
  `bool`, `char` and tensor fields, through nested structs, and they steer the gradient without
  receiving one. `.backward()` on a `val` bound to a `@grad` method call runs the method's
  derivative, a generated method of the same type, and ends the differentiated arguments'
  borrows exactly as for a function; the receiver is borrowed for the call alone.
- A `@grad` method taking `self` by value is a type error at the method's name: differentiating
  a receiver's fields writes gradients into it after the call, which a consumed receiver could
  not hold. `@grad` on an associated function, a trait `impl` method or a generic `impl` method
  is refused at the attribute.
- `examples/showcase/ridge_objective.nr`: an objective carried as a value, its loss a `@grad`
  method reading a nested ridge penalty, trained by an ordinary method of the same type.
- `tools/grad_differential.py` gains a method case, checked against finite differences.

### Changed

- The `@grad` form diagnostic names what is accepted: a free function, or an instance method of
  a non-generic inherent `impl`.

## [3.8.0] - 2026-09-25

### Added

- `loss.backward()`, `w.grad()` and `w.zero_grad()`. `.backward()` on a `val` bound to a `@grad`
  call runs that call's derivative and moves each gradient into a slot beside the tensor it
  belongs to; `.grad()` borrows it as `&Tensor<T, S>`, shaped like the tensor, and panics on an
  empty slot; `.zero_grad()` releases it. The derivative runs where the call ran, on the same
  arguments, and a call whose result meets no `.backward()` runs none. The training loop of the
  specification, `w -= rate * w.grad()` inside a `pool`, compiles and converges.
- The gradient slot owns its gradient: a tensor's deleter releases it first, a second
  `.backward()` replaces it, and a shape cast's result starts without one. A gradient is never
  taken from a `pool` arena, even when `.backward()` runs inside one.
- Between a `@grad` call and its `.backward()`, the differentiated arguments stay mutably
  borrowed: reading, borrowing, moving, assigning or updating one is a compile error, and the
  `.backward()` ends the borrow. A live `w.grad()` borrow blocks `w.zero_grad()`.
- `.backward()` is refused, with a located diagnostic, on anything other than a `val` bound
  directly to a `@grad` call's result in the same block, and a second time.
- `tools/grad_differential.py` drives every tensor case through `.backward()` and `.grad()`, via
  a generated scalar probe, so the cases no longer depend on how `__f__rev`'s aggregate return
  crosses the C ABI: they now run on Windows, and a case may differentiate several parameters
  (`weight_and_bias` differentiates two).

### Changed

- `examples/showcase/gradient_loss.nr` trains its least-squares fit by gradient descent instead
  of evaluating three candidates.

### Fixed

- BUG-066: a tensor compound assignment (`w -= 1.0`) skipped the borrow check `=` makes, so it
  updated a tensor while a `&mut` or `&` borrow of it was live.

## [3.7.1] - 2026-09-25

### Changed

- A `&mut` binding may be passed where a `&` parameter is expected, as a shared reborrow for the
  call: `peek(w)` with `w: &mut i32` and `func peek(x: &i32)`. This is what lets a `@grad` loss
  hand a differentiated parameter to a helper that only reads it, instead of copying it first.
- A struct literal field accepts the unsizing coercions a call argument does: `Holder { d: &dog }`
  for a `&dyn Trait` field and `View { s: &arr }` for a `&[T]` field.

### Fixed

- BUG-061: reading a `Copy` value through an index the compiler cannot evaluate (`val n = hs[k].id`,
  `f(v[k])`, `s = v[k]`) disowned the whole holder, so a `Vec` was never freed and an array of
  `Drop` values never ran its destructors. A `Vec<string>` element read at a run-time index did
  the same, although the read copies. All three AD showcase programs leaked their `Vec` this way.
- BUG-062: a method or associated function returning an owned `string` (`t.render()`,
  `Tally::make(7)`) leaked its result on every call; only free functions handed the buffer to
  the caller.
- BUG-063: a function whose exit forwards another producer called with arguments
  (`func outer(n: i32) -> string { inner(n) }`) leaked its result on every call; the same
  forward without arguments did not.
- BUG-064: a map lookup (`get`, `contains_key`, `remove`) leaked a key built for the call
  (`m.get(a + b)`), where `insert` released it.
- BUG-065: one `&mut` binding passed twice to a single call (`g(w, w)`, `w.take(w)`) gave the
  callee two live mutable paths to one place, and the callee could observe the aliasing. It is
  now refused, as `g(&mut x, &mut x)` already was. Two shared reborrows, or reborrows in
  separate calls, are unaffected.
- BUG-048: a `&dyn Trait` struct field reported its trait as undeclared, because struct fields
  resolve before traits register. The trait may now be declared on either side of the struct,
  and is still held to object safety.
- BUG-037: reading a moved binding through a path (`hs[0].id`) reported the same error twice.

## [3.7.0] - 2026-09-25

### Added

- A `@grad` body may call user functions: free functions declared anywhere in the program,
  generic ones included. The derivative goes through each callee, which may itself branch, loop
  and call further helpers, and needs no annotation of its own. A recursive call, a method call,
  a builtin call and a call through a function value are refused at the call, and a construct a
  callee cannot use is reported inside the callee.
- `tools/grad_differential.py`: a `through_calls` case covering shared, mutable and by-value
  tensor helpers, a scalar helper with an early return, a looping helper called twice and a
  shape-generic helper.
- `examples/showcase/composed_loss.nr`: two `@grad` losses built from helper functions, one
  shape-generic and branching.

### Changed

- The derivative of a `@grad` function is built after every function is lowered, and its
  generated items follow the rest of the program.
- The "cannot differentiate" diagnostic names the `@grad` function the construct was reached
  from and points at the language reference instead of listing the accepted constructs.

## [3.6.1] - 2026-09-24

### Added

- `@grad` on a generic function: `@grad func loss<N>(w: &mut Tensor<f32, [N]>) -> ...` is
  differentiated once per instance the program uses, at that instance's concrete shapes. The
  template's signature is held to the same rules, with a shape parameter admitted as an extent.
- `tools/grad_differential.py`: a shape-generic case, checked through its `[3]` instance.
- A `@grad` body may now use `.t()`, `.permute(...)`, `.reshape(...)` and `.flatten(...)`,
  slices at literal bounds (reversed ranges included), `einsum`, `as` between integer and float
  types, and an element read at a position computed at run time, such as `w[i]` in a `while`
  loop. Each has a derivative rule and a case in `tools/grad_differential.py`. Still refused:
  `.max()` / `.min()`, a slice at a run-time position, and an `einsum` operand that repeats a
  letter.
- A `@grad` body may loop with `for` over a range: `a..b`, `a..=b`, `.rev()` and
  `.enumerate()`, differentiated as the counted `while` each one is.

### Fixed

- A `.reshape` extent may name a `const`, or combine constants and literals with arithmetic:
  `t.reshape([ROWS, -1])` with a module or function `const ROWS: i32 = 3`. The argument was
  already specified as a constant-expression array, but only a literal folded. A local
  binding still shadows a constant of its name and is refused as a run-time value.
- `.max()` / `.min()` on a float tensor no longer depend on where a `NaN` sits. A `NaN` in the
  first position was carried out as the answer while a `NaN` anywhere else was skipped. Both
  now fold with the sorting comparator, where `NaN` is the worst element in either direction:
  the answer is the extreme non-`NaN` element, and `NaN` only for a run with no other. This
  holds per run for the `axis:` forms too.
- BUG-060: a binding moved into an enum payload (`Some(xs)`, `Slot::Full(p)`) was released by
  the enum's drop and again by the binding's own scope: a `Vec` payload aborted in `free`, and
  a `Drop` payload ran its destructor twice. The construction now disowns what it moves in.
- A `match` arm that binds nothing (`B(_) => ...`, `_ => ...`) no longer loses the value when
  another arm of the same `match` binds a payload: the scrutinee keeps ownership in that arm
  and releases the payload at its own scope exit.
- BUG-059: a function returning `string` that could leave through a `return` written inside
  an expression (`loop { if c { return "lit" } }`, `val x = if c { return "lit" } else { 1 }`,
  a `match` arm) was read as allocating on every path, so its caller released the literal and
  the run aborted in `free`. Such a body is no longer read as allocating.
- A function returning `string` whose tail is an `if`, a `match` or a block now hands its
  buffer to the caller when every branch allocates, as one whose every `return` allocates
  already did. The caller released nothing, so each call leaked its result.
- BUG-058: a functional update `Bag { id: 2, ..a }` left `a` owning the fields it took, so a
  `Vec` field was released by both holders (a double free that aborted the run), and an update
  returned from a function pointed at a `string` its `base` released on the way out. The
  update now moves the fields it copies out of the base, which is what the checker already
  enforced.
- A `string` binding moved into a struct, tuple or array literal (`Entry { label: t }`,
  `(t, 1)`), or into a holder through a functional update's base, now belongs to the holder
  and is released with it. It was released by nobody.
- BUG-053: a store into a `Vec` element evaluated the element's address before the value, so
  a value that grew the same `Vec` (`v[0] = { v.push(..); 42 }`) wrote into the buffer the
  growth had freed and the write was lost. Every element and field store now evaluates its
  value first, as assignment already specifies; a tensor element store the same way.
- BUG-054: a field or element of an aggregate held in a `Vec` or a `&mut` slice is a place:
  `v[i].x = 9`, `v[i][j] += 1`, `v[i].1[0] = 6`. Each passed the checker and then failed in the
  backend without a source location.
- BUG-055: a `mut` binding holding a shared borrow could write through it once the place was
  more than one projection deep: `mut r: &[[i32; 2]] = &s; r[0][1] = 8` compiled and changed
  the immutable `s`. It is now refused with a diagnostic naming the shared borrow.
- BUG-056: the converse was refused: `r[0][1] = 8` through a parameter `r: &mut [[i32; 2]]`
  reported `r` as immutable. The nearest reference on the path now decides.
- A bare numeric literal left of a tensor is the scalar broadcast whatever the tensor
  expression is: `0.5 * make_matrix()` and `2 * m.clone()` now type the literal as the
  element, as `matrix * 0.5` always did. Before, only a tensor BINDING on the right was
  recognized, and anything else needed a suffix (`0.5f32 * ...`).
- BUG-057: `string.clone()` handed back the receiver's own buffer instead of a copy, so a
  clone outlived nothing: `func f() -> string { val a = x + y; a.clone() }` returned a
  pointer into memory freed when `a` was dropped. It now copies the bytes into a buffer the
  clone owns and releases, as the language specifies. A receiver built only to be cloned
  (`(a + b).clone()`, `v[0].clone()`) is released once its bytes are copied.
- An owned `string` argument is released after the call in three more shapes, where it
  leaked one buffer per call: when the callee hands the parameter on to another function
  that only reads it, when it reads the parameter through `.clone()`, and when it reads it
  under an `as` cast (`s.len() as i64`).
- A `string` buffer moved between bindings, or given to a binding that began as a literal,
  is released: `val u = t`, `s = t`, and `mut s = "x"` followed by `s = a + b` each leaked the
  buffer, because ownership was re-derived from the expression and a bare binding name proves
  nothing. The move now carries the source binding's runtime ownership flag to the target,
  and a `mut` string binding always has a flag for a later assignment to arm. A holder
  moved whole (`val q = p`, `q = p`) hands over its `string` positions the same way.
- `val Some(s) = m.get(k) else { ... }` (and `v.pop()`, `v.get(i)`) releases the `string`
  payload it binds when the enclosing block ends, as the `match` form already did. The copy
  the reader made leaked once per evaluation.
- A `pool` store into a binding that outlives the block accepts a struct, tuple or array
  literal, and an `if` / `match` whose arms are single expressions, when every leaf is
  provably off the arena: `out = Entry { label: "a" + "b", n: 1 }` and
  `s = if c { "a" } else { "b" }` compile. The backend already routed these to the heap; only
  the proof was narrower than the emission. An arm that declares a binding is still refused.
- A place rooted at a call result or another temporary (`mk()[0] = 5`) is refused by the
  checker as a write into a temporary, with a span. It was reported against a binding with an
  empty name.

## [3.6.0] - 2026-09-24

### Added

- `@grad` differentiates through control flow. A `@grad` body may now use `mut` bindings,
  assignment and compound assignment to its own bindings, `if` / `else if` / `else` as a
  statement or an expression, an early `return` ending an arm of a top-level `if`, `while`
  loops (including a trip count that depends on the parameters), comparisons, `&&` / `||` with
  their short circuit, and integer arithmetic. The derivative follows the path the call takes:
  an `if` sends the gradient through the arm that ran, and a `while` through exactly the
  iterations that ran. Nothing is recorded at run time. The backward pass recomputes each
  iteration from the loop's start, which costs about `n²/2` extra body evaluations for a loop
  of `n` iterations.
- The derivative at a kink is now specified: where the control flow is about to change (an
  `if x > y` at `x == y`, a loop whose last test only just failed), the derivative is the
  executed path's.
- `tools/grad_differential.py`: tensor cases for both arms of a branch, an early return with an
  `else if` and `&&`, a fixed and a data-dependent loop, nested loops around a branch, a loss
  carried by a loop, a loop that never runs, shadowing inside an arm, and two kinks. A kink case
  compares against finite differences of the executed path, which is smooth at the point.
- `examples/showcase/robust_fit.nr`: a `@grad` loss that damps its prediction a
  caller-chosen number of times and soft-clips its error with an `if` expression.

## [3.5.1] - 2026-09-23

### Fixed

- A runtime `panic`, `assert` or `unreachable` diagnostic counted its column in bytes, so a
  multi-byte character earlier on the line pushed `file:line:col` one column right per extra
  byte. It now counts characters, matching the compile-time diagnostics.

### Changed

- `build`: the `source-location` infrastructure crate is gone. Its one caller, the panic
  location suffix in `llvm-backend`, computes line and column from the module text directly.
- `build`: `env_logger` builds without its default features, dropping `regex` and `jiff` from
  `neurc`. `RUST_LOG` filtering is unchanged; log lines no longer carry a timestamp or color.
- `build`: the workspace manifest drops commented-out future members, profile keys that
  restated Cargo's defaults, package metadata no crate inherited, and clap features that are
  already on by default.
- `codegen`: builder errors reach `CodegenError` through its existing `From` conversion
  instead of a hand-written `map_err` at each of several hundred call sites. External libc
  declarations share one `extern_fn` helper, and `CodegenContext` no longer forwards five
  layout queries to its `TypeMapper`. The never-constructed `TypeMismatch` and `MissingReturn`
  error variants are removed.
- `semantic`, `codegen`: helpers copied between modules of one crate now have a single copy:
  the tensor constant and dimension-name helpers, integer suffix typing, the loop cursor
  helpers, and the `unsafe` block check, which was a duplicate of the bare block check.
- `tests`: tests that only exercised derived `PartialEq` on `shared-types` values are removed.

## [3.5.0] - 2026-09-22

### Added

- `@grad` compiles a reverse-mode derivative. A function marked `@grad` still compiles and runs
  as written, and gains a generated sibling, `__f__rev`, taking the same parameters and returning
  the loss with a `GradsOf_f` bundle: one owned gradient per tensor parameter, with that
  parameter's element type and shape. The derivative is built at compile time from the typed HIR,
  with no gradient tape. A `@grad` body may use `val` bindings over float and tensor `+ - * /`
  (broadcasting included), scalar unary `-`, `@`, `.sum()` / `.mean()`, tensor literals and
  element reads at literal positions. Any other construct is a located error. `.backward()`,
  which makes the gradient readable from Neuro, comes next.
- `@grad` signature checks: the loss must be a rank-0 `Tensor<f32, []>`, every tensor parameter
  must be borrowed `&mut` with an `f32` or `f64` element and literal extents, and methods,
  generic functions and attribute arguments are refused for now.
- `tools/grad_differential.py` drives the generated derivatives. Its tensor cases call
  `__f__rev` and must agree with central finite differences of the compiled function. They cover
  products, quotients, both sides of `@`, row and column broadcasting, axis means, rank-0
  tensors and a value read five times. The tensor cases skip on Windows, where the C ABI returns
  the result differently.
- `examples/showcase/gradient_loss.nr`: a least-squares loss marked `@grad`, evaluated inside a
  `pool` over three candidate weights.

### Fixed

- BUG-052: a tuple or array literal now takes ownership of the bindings written into it.
  `(weights, counts)` or `[first]` used to leave the original bindings live, so the value was
  released twice. For a `Tensor` or a `Vec` that was a double free, and returning such a tuple
  from a function aborted the program. For a `Drop` type it ran the destructor twice.

## [3.4.2] - 2026-09-22

### Fixed

- The pool `keys()` growth regression test failed on Windows, which reports the full exit
  value instead of its low byte. The test program now reduces its result to one byte itself.

## [3.4.1] - 2026-09-22

### Fixed

- A `pool` no longer lets an enum payload or a newtype carry arena memory past its closing
  brace. `o = Some(local)`, `o = Ok(local)`, `o = Msg::Text(local)` and `n = Name(local)`, with
  `local` built inside the block, compiled and read back whatever the next pool wrote over the
  buffer. An enum or newtype now counts as pointerless only when its payloads do. A unit
  variant such as `o = None` and a payload built in the store itself, `o = Some("a" + "b")`,
  still cross.
- `v.push(x)` and `m.insert(k, x)` on a collection declared before a `pool` are refused when
  `x` may be arena memory, the same as a `&mut self` method that stores its argument. The
  collection used to keep a pointer into the released arena.
- A call inside a `pool` that passes a `&mut` binding no longer refuses a pointerless argument
  because of how it was computed: `add_to(&mut total, i + 1)` is accepted, as
  `val x = i + 1` then `add_to(&mut total, x)` always was.
- A generic callee (`func put<T>(slot: &mut T, x: T)`) and a method reached through a field
  (`outer.inner.stash(x)`) are now checked for keeping a pool value, like any other callee.
  Both used to be accepted and left the store dangling.
- A `HashMap` grown inside a `pool` keeps its entries after the block. Its table used to come
  from the arena, so a map declared before the block lost everything inserted into it there.
- A `Vec` returned by `keys()` inside a `pool` can grow. Its buffer used to come from the arena,
  and growing it passed an arena pointer to the system allocator, which could crash the
  program.

## [3.4.0] - 2026-09-22

### Added

- A finite-difference differential harness, `tools/grad_differential.py`, driven
  from `cargo test -p neurc --test grad_differential`. It compiles a module of
  scalar functions with `--emit obj`, links it into a shared library, calls each
  function at perturbed points and takes its gradient by central differences.
  This is the oracle every automatic-differentiation feature will be measured
  against: a generated derivative is believed only once a second computation that
  shares none of its machinery agrees with it.
- The harness ships its own proof that it compares. `--self-test` shifts every
  expectation and requires every case to be rejected, and refuses any case
  whose true gradient is entirely zero, since such a case would pass under a
  producer that silently returns zeros instead of differentiating. Missing
  prerequisites (python3, a C compiler) skip with a printed reason rather than
  fail, so the suite stays runnable without them.

### Changed

- The syntax spec now states that a `@grad` function's derivative is defined only
  where its primal is differentiable, and that the value exactly at a kink is
  unspecified. A central difference straddles the point it is taken at, so the
  compiler's own pass condition cannot measure a derivative there; choosing a
  convention is part of differentiating through control flow.
- The README and the docs index no longer name Enzyme as the differentiation
  engine. It was dropped in 3.2.0 in favour of Neuro's own reverse-mode transform
  over typed HIR, and the public capability tables had not caught up.

## [3.3.0] - 2026-09-21

### Changed

- An allocation stored into something that outlives a `pool` block is now routed
  to the ordinary heap instead of being refused. The compiler already knew the
  owner (it is the left-hand side of the statement), so `out = "a" + "b"` inside
  a pool, with `out` declared before it, compiles and the text survives the
  arena's release. The whole statement is emitted with the arena switched off,
  which covers a field or element of an outliving binding and a write through a
  reference as well as a plain binding. A store into one of the block's own
  bindings still takes the bump path.
- What a pool still refuses is narrower and more precise: a value the block
  allocated on an earlier line (`out = local`), because no choice of allocator
  moves a buffer that already exists, and a result reached through a trait
  object, because the implementation behind the vtable is unknown. Handing a
  value to a callee that can store it past the block is unchanged: the argument
  is emitted where it stands, so `b.stash("a" + "b")` is still an error.

## [3.2.0] - 2026-09-21

### Changed

- The gradient value model is settled, which opens Phase 3's AD work. `@grad`
  lowers to a pure derivative function returning owned gradient tensors that
  carry each parameter's own element type and static shape; `.backward()`,
  `.grad()` and `.zero_grad()` are a thin layer that moves those tensors into a
  slot on the tensor's DLPack control block, reads them by reference, and
  releases them. Differentiated parameters are borrowed mutably and the borrow
  runs to the matching `.backward()`, so a deferred gradient write is visible to
  the borrow checker rather than hidden from it. Gradient buffers are never
  taken from a `pool` arena. Second derivatives are read through `.hessian()`,
  which closes the specification's open question about how a `[N, N]` result is
  retrieved.

## [3.1.2] - 2026-09-21

### Changed

- Phase 3's automatic differentiation is now specified as a reverse-mode
  transform over HIR rather than an Enzyme pass over LLVM or MLIR IR. Enzyme was
  built against LLVM 22.1.8 and measured against `neurc --emit llvm-ir` output:
  it differentiates scalar code, calls and data-dependent loops exactly, and
  fails on every value carrying a tensor shape, because a Neuro tensor is a
  DLPack managed struct whose allocator it does not model and whose metadata it
  cannot tell from data. Enzyme is not, and will not become, a build dependency.

## [3.1.1] - 2026-09-21

### Added

- neurc: `compile --emit llvm-ir` writes the textual LLVM module instead of an object or an
  executable, defaulting to the input name with `.ll`. Like `--emit obj` it requires no
  `main`, since the module may be a library. The IR carries the host data layout and triple,
  and `-O` still selects the middle-end pass pipeline, so `-O0` is the module as codegen
  built it and `-O2` is what the object path would have handed to instruction selection.
  This is the input an out-of-process IR consumer reads.

## [3.1.0] - 2026-09-21

### Added

- semantic: reject a pool value a callee stores past the block. A `pool` block's escape
  rules watched stores written in the block's own text, so a store performed by a callee
  went unseen: `pool { b.stash("a" + "b") }`, with `b` declared outside and `stash` taking
  `&mut self`, type-checked clean and left the receiver's field pointing into the arena the
  closing brace reclaimed. A call inside a pool is now refused when it hands a value the
  block may have allocated to a callee that can write back into a place outliving the
  block. The two channels for that are a `&mut self` receiver and a `&mut` parameter, both
  read from the callee's signature; a `&self` receiver, a shared `&` parameter, and a
  receiver the block itself declared are untouched, as is any argument already provable as
  heap memory. The diagnostic names the callee, the place and the pool.

## [3.0.1] - 2026-09-19

Audit pass after the v3.0.0 milestone. No language surface changed.

### Fixed

- A `?` axis in a tensor's type reached `.map`, `.zip` and `.reduce` as though it were a
  shape parameter, so the diagnostic called it one and told the reader to wait for an
  instantiation that a dynamic extent never gets. The three traversals were the only tensor
  methods that skipped the guard `.sum()`, `.sort()`, `.t()` and the rest all open with, and
  `.sum()` and `.reduce(seed, f)` are the same fold under two spellings, so the two disagreed
  on one receiver. All of them now report the dynamic extent and name the workable remedy,
  while a genuine shape parameter still reports as a shape parameter.

### Changed

- `examples/showcase/attention_head.nr` reads the rescale's effect back per score with
  `.zip`, which had shipped without appearing in any showcase program. The head's output
  gains one line and its exit code is unchanged.
- The tensor reference no longer offers a boolean mask as an available alternative to
  `.filter` without saying what is missing. A `Tensor<bool, S>` is an ordinary tensor and
  already selects as a `.zip` operand, but nothing produces a mask: a traversal may not
  answer `bool`, and `a > b` is not defined on two tensors.

## [3.0.0] - 2026-09-19

Phase 2 (Tensor Foundation & MLIR) is complete: every sub-phase 2A to 2F has shipped. Phase 3
(Automatic Differentiation) is now the open phase.

### Added

- **Functional tensor operations.** `.map(f)`, `.zip(other, f)` and `.reduce(init, f)` walk
  a tensor's elements once, in row-major order, calling a function per element. They differ
  only in what that function is handed and what becomes of its answer.
- `.map(f)` answers a tensor of the receiver's shape whose element type is the FUNCTION's
  return type, so it is also how a tensor changes dtype elementwise.
- `.zip(other, f)` walks two buffers at one index. The operand carries the receiver's
  extents, but the two need not hold the same element type: the function's parameters say
  what each one holds.
- `.reduce(init, f)` folds left over the whole buffer and answers one value of the seed's
  type, matching the whole-tensor `.sum()` rather than producing a rank-0 tensor. The
  accumulator is the first parameter, which is what `|acc, x|` means, and an untyped seed
  takes its type from that parameter: `0.0` folded over an `f32` tensor is an `f32`.
- The function is an ordinary function value, so a `>>` composition is a traversal stage
  alongside a closure literal and a closure binding: `raw.map(halve >> clamp_low)`.
- Like a reduction, all three read their operands rather than consuming them, so all three
  accept `&Tensor<T, S>` and a chain like `t.map(f).map(g)` releases its intermediate.
- Misuse is diagnosed: a non-function argument, a function of the wrong arity, a parameter
  the receiver's elements do not fit, a `.map` answering something a buffer cannot hold, a
  `.zip` over a second shape or a non-tensor, and a `.reduce` whose function does not answer
  the seed's type each have their own error.
- `examples/tensors/tensor_functional.nr` covers the three on their own, and
  `examples/showcase/attention_head.nr` now applies a `>>` composition over a whole score
  tensor with `.map` and folds the context with `.reduce`, in place of the nested
  element-by-element loop it used before.

### Known limits

- There is deliberately no `.filter` on a tensor: its output length depends on the buffer's
  values, so the result would have no shape the type system can name. The `.where(mask, a, b)`
  select named in its place is not implemented either: it needs a boolean element type
  first.
- An inline closure still needs annotated parameters and an explicit return type, so the
  stage is spelled `(|x: f32| -> f32 { x * 2.0 })`.
- Every extent must be a compile-time number, so a traversal inside a shape-generic function
  template has to wait for the instantiation that makes its extents concrete.
- The function is called indirectly once per element, so the loop is neither inlined through
  nor vectorized.

## [2.52.0] - 2026-09-19

### Added

- **Einstein notation, `einsum`.** `einsum("bij,bjk->bik", a, b)` writes a tensor
  contraction as subscripts: one per operand on the left of `->`, one letter per axis, and
  the result's axes on the right. A letter that appears in an input but not in the output
  is summed over; a letter that appears in the output takes its extent from wherever an
  input bound it. That one rule covers matrix products, traces, outer products,
  transposes, axis sums, diagonals and batched contractions.
- A letter repeated within one operand walks that operand's diagonal, so `einsum("ii->", m)`
  is the trace and `einsum("ii->i", m)` extracts the diagonal.
- An empty output subscript contracts everything away and yields one number of the element
  type, matching the whole-tensor `.sum()` rather than producing a rank-0 tensor.
- The subscripts are a string literal, read while the call is type-checked. The result
  type comes from the letters after `->`, and `einsum` is the one variadic call in the
  language because the literal fixes its arity.
- Like a reduction, `einsum` reads its operands rather than consuming them, so it accepts
  `&Tensor<T, S>` and leaves each operand usable afterwards. An operand built for the call
  is released once the contraction has read it.
- A subscript that disagrees with its operands is a compile error naming the letter: one
  bound to two different extents, an output letter no input binds, or an output letter
  written twice. Operand count, per-operand rank, a non-tensor operand, a mixed or
  non-numeric element type, and a non-literal subscript each have their own diagnostic.
- `examples/tensors/tensor_einsum.nr` covers the notation on its own, and
  `examples/showcase/attention_head.nr` combines it with `|>`, `>>`, tensor struct fields,
  named dimensions and reductions in one attention head.

### Known limits

- A result axis carries no dimension name: a subscript letter is a label for one
  contraction, not a name the type keeps.
- No ellipsis (`"...ij,...jk->...ik"`) and no implicit output subscript: the `->` is
  required.
- Every extent must be a compile-time number, so an operand with a shape parameter or a
  `?` axis is rejected. A contraction inside a shape-generic function template therefore
  has to wait for the instantiation that makes its extents concrete.
- The contraction is a flat two-loop scan with no tiling or blocking, the same
  correctness-first lowering `@` has, and it does not go through MLIR `linalg.generic`.

## [2.51.0] - 2026-09-19

### Added

- **Function composition operator `>>`.** `f >> g` is the function `|x| g(f(x))`, so a
  preparation pipeline can be named once and applied wherever it is needed instead of
  being rewritten at each call site. The result is an ordinary function value: it binds
  to a `val`, passes to a `(T) -> U` parameter, returns from a function, and sits in a
  struct field. Composition is left to right, so `f >> g >> h` applies `f` first.
- `>>` binds tighter than `|>` and looser than every other operator, which makes
  `x |> f >> g` apply the composed function to `x`. A composition called where it is
  written, `(f >> g)(x)`, needs no name at all.
- The stages need not share a type: only each stage's result and the next stage's
  parameter have to agree, so `label >> width` composes `(i32) -> string` with
  `(string) -> i32`.
- `>>` is not right shift, which stays the `.shr(n)` integer method. It is not a token
  either: the parser reads two adjacent `>`, so the closing brackets of a nested generic
  type are unaffected.

### Known limits

- Both operands of `>>` must be plain function names of one parameter. A closure literal,
  a bound method `receiver.method`, an associated function `Type::member`, a binding of
  function type and a generic function are each rejected where they are written, with a
  diagnostic naming the operator. `|>` accepts all of those, because it applies a value
  rather than building one.

## [2.50.1] - 2026-09-19

### Fixed

- An owned `string` passed by value to a parameter the callee only reads is released
  again. The argument loop cleared the caller's drop flag for every by-value argument,
  while the release after the call reached only an argument that ALLOCATED in place, so
  a named binding (`val s = a + b; show(s)`) and a field read through one
  (`show(doc.title)`) arrived at the call owned and left it owned by nobody. One buffer
  leaked per call, at every optimization level and invisibly to the exit code. A place
  now keeps its flag across such a call and its own scope is what releases it, which is
  the rule `v.push(s)` already followed.

### Known limits

- The same leak survives on two paths the call-boundary summary cannot see, each filed
  in `docs/BUGS.md`: a `string` argument to a **closure**, which has no entry in the
  summary because it is reached through the indirect call path, and a callee that
  **returns its own `string` parameter**, whose exit is not an allocating shape so the
  caller registers no owner for the result.

## [2.50.0] - 2026-09-19

### Added

- **Pipeline operator `|>`.** `x |> f` is `f(x)`, so a chain of transformations reads
  top to bottom in the order its stages run instead of inside out. The operator is
  left-associative and binds looser than every other binary operator, so the whole
  expression on its left is what gets piped, and a chain may put each `|>` at the
  start of its own line.
- The right of `|>` is a function value in any of its three spellings: a function
  name, a bound method `receiver.method` (which becomes the ordinary method call),
  or a parenthesized closure literal. A binding of function type works like a name.
  A stage takes its argument by value, so an owned `string`, a `Vec` or a tensor
  flows through a chain as readily as a scalar.
- `examples/operators/pipeline.nr`, and a `|>` finale in
  `examples/showcase/stream_pipeline.nr` combining the operator with the iterator
  protocol, a bound method, a closure and string interpolation.

### Changed

- The operator costs nothing at runtime and nothing downstream: `|>` is desugared in
  the parser into the call its target already stands for, so no AST node, type-checker
  arm, HIR node or backend arm exists for it. A closure-literal target is the one
  exception and is bound to a temporary first, because a call whose callee is a
  closure literal is not a shape later stages accept.
- A target that is not a function value (`x |> f(a)`, `x |> a + b`) is reported at the
  operator, naming the three legal spellings, rather than surfacing later as a type
  error about calling a non-callable.


## [2.49.0] - 2026-09-19

### Added

- A collection owns its `string` elements. A `Vec` element, a `HashMap` / `BTreeMap` key
  and a map value are now buffers the collection itself owns, released when it is
  destroyed, and a slot that is overwritten, removed or cleared releases what it held.
  This closes the last storing position an owned `string` could reach without an owner,
  and with it the incomplete-destruction root that produced most of sub-phase 2E.
- `collections/elements.rs` and `collections/maps/release.rs` in `llvm-backend`: the
  value helpers for the collection boundary, plus one per-instantiation release walk per
  collection shape. A collection with no `string` slot emits nothing, so a `Vec<i32>`
  costs exactly what it did before.

### Changed

- **An insertion reads its argument instead of moving it.** `v.push(s)` and
  `m.insert(k, v)` copy the bytes into the slot, so the binding the argument came from
  is still usable afterwards and is still released by its own scope. An operand the
  expression itself allocated (`v.push("item {i}")`) is adopted rather than copied, so
  the common case still allocates once. This is a relaxation: no program that compiled
  before stops compiling.
- **An element read copies out.** `v[i]`, `for x in v`, `m.get(k)` and `m.keys()` each
  hand back a buffer of the reader's own, so a value read from a collection stays valid
  after the collection is gone (`return v[0]` is now sound). `v.pop()` transfers the
  slot's buffer instead of copying it, because the slot goes with the read.
- A `match` arm that binds a `string` payload out of `v.pop()`, `v.get(i)` or `m.get(k)`
  releases it at the end of the arm, and a `for`-in binding over a collection releases
  its copy at the end of each pass.

### Documentation

- The memory model, the strings page and the types page state the collection boundary
  rule, and the alpha memory note no longer lists a collection element as leaking.
- `examples/showcase/owned_catalog.nr`: the sub-phase closer, combining the collection
  slots with the rest of 2E (a consuming `self` receiver, place expressions on fields and
  slots, non-`Copy` values in aggregates, reassignment drops and stored strings).

## [2.48.0] - 2026-09-19

### Added

- Release for an owned `string` a holder stores. A buffer that reaches a position
  outliving the expression that built it is now released by whoever stored it, in three
  of the four positions that can:
  - a **struct field, array element or tuple element**, at any nesting depth, when the
    store into that position provably allocated. `Entry { label: a + b }` releases the
    concatenation with the holder; `Entry { label: "lit" }` owns nothing. A field
    assignment releases what it displaces and takes on the replacement on the same rule.
  - a **function's return value**, when every one of the function's return paths
    allocates. `val s = joined(a, b)` now owns the buffer and releases it at scope exit.
  - a **by-value argument**, when the callee provably only reads the parameter.
    `show(a + b)` releases the buffer at the call it was built for.
- `codegen/string_ownership.rs` in `llvm-backend`: a whole-program pass, run once before
  any body is generated, that answers the two ownership questions a call site cannot.
  The return summary is a fixpoint over functions whose every exit allocates; the
  parameter summary is a whitelist of the positions that copy a `string`'s bytes out.
- `examples/showcase/stored_text.nr`: text stored into a field, an array and tuple
  element, a call's argument and a call's return value, combined with structs and
  `impl` methods, arrays and `for x in &a`, tuples, place expressions, the `String`
  builder and interpolation.

### Changed

- A `string` position inside a holder now carries its own drop flag, named
  `str.owned.flag` in the emitted IR and initialized `false`: the type of a `string`
  proves nothing about ownership, so only a store that provably allocated arms it.

### Fixed

- `s = build()` re-arms a reassigned `string` binding when `build`'s every return path
  allocates. It previously left the binding owning nothing, so the buffer was freed by
  nobody.

### Known limits

- A `string` stored as a **collection element** (`v.push(a + b)`, a map value) is still
  released by nobody. A collection copies a `string` in and out as a plain fat pointer,
  so an element read hands out an alias and releasing the element would leave it
  dangling; closing it means element reads copy, which is a separate change to the
  collection surface.
- Among the covered positions, three shapes stay unproven and leak rather than dangle: a
  holder a call built, a function with one literal-returning path, and a parameter the
  callee may store.

## [2.47.0] - 2026-09-19

### Added

- Place expressions. The left of an assignment is now a place rather than a bare name:
  a binding, a struct field at any depth, an element of an array, slice, `Vec` or nested
  array, a field of an element, a tensor coordinate naming every axis, or the referent of
  a `&mut`. Both `=` and the compound operators take all of them, so `self.x += dx`,
  `arr[i] += 5`, `grid[r][c] = v`, `cells[i].load *= 2`, `layer.weights -= grad` and
  `t[i, j] = v` are written as they read.
- `Place` in `ast-types` and `HirPlace` in `neuro-hir`, replacing the five assignment
  statement nodes each stage carried (`Assignment`, `CompoundAssignment`,
  `FieldAssignment`, `IndexAssignment`, `DerefAssignment`) with one `Assign` node over a
  resolved place.
- A tensor compound assignment now takes a place, so a weight held in a struct field is
  updated in its own buffer: `net.w -= g` allocates nothing and replaces no DLPack handle.
- `examples/showcase/grid_update.nr`: a heat grid whose every mutation names its storage,
  combining places with structs and `&mut self` methods, nested arrays, `Vec`, static
  tensors, ranges and string interpolation.

### Fixed

- A compound assignment whose target was not a bare identifier was a parse error naming
  the operator token. Fixed; the shapes now compile, and a target that genuinely is not a
  place (a call result, a literal) reports what a place is instead.
- A mutating method on a collection held in a place wrote to a copy and changed nothing:
  `registry.open.push(1)` left the field empty. The receiver now resolves to the holder's
  storage, for a struct field at any depth, a tuple element and an array element.

### Changed

- A tensor index that leaves an axis standing is rejected as an assignment target with a
  diagnostic saying so, because a slice is a fresh tensor and not storage.
- An array element assignment whose array is a temporary is now a compile error rather
  than a write into a copy that is then discarded.

### Known issues

- A `match` arm that binds an enum payload disowns the whole scrutinee, because which
  position left is a runtime fact. A variant the taken arm did not bind leaks rather than
  being destroyed twice.
- A tuple element is not yet an assignment target: `pair.0 = v` does not parse.
- `&p.field` and `&arr[i]` are still rejected as borrow operands: see BUG-033.

## [2.46.1] - 2026-09-18

### Changed

- README restructured around what a first-time reader needs, in order: why the language
  exists, a runnable example, installation and a first command, then capabilities,
  benchmarks and the roadmap. "Why Neuro" moved from second-to-last to first, and the
  manual table of contents was dropped in favour of a Documentation section that points at
  the pages that own each topic.
- The capability table is one line per row again, fourteen rows, with generics merged into
  traits and structs into enums and newtypes. The per-feature detail it used to carry lives
  in the language reference pages it links to.
- The Language Syntax section (variables, functions, control flow, structs, closures) was
  removed. Every construct it showed is documented in `docs/language-reference/`, and the
  runnable versions are in `examples/`.

### Added

- `docs/language-reference/memory-model.md`: what is reclaimed and when, what still leaks in
  alpha, and why the ownership test answers conservatively. The README keeps a four-line
  note pointing here; `strings.md` and `operators.md`, which used to cite "the alpha memory
  warning in the README", now cite this page.
- `docs/guides/editor-support.md`: VS Code packaging steps, the symlink shortcut for grammar
  work, the lexer-sync test, and loading the TextMate grammar in other editors. Moved out of
  the README.
- File extension table moved from the README to `docs/README.md`, with the three unshipped
  extensions marked as planned.

## [2.46.0] - 2026-09-18

### Added

- Release for anonymous heap strings. The owned `string` a `+`, an interpolation or
  `String::to_string` produces belongs to no binding, so no scope exit could reach it. It
  is now released at the consumer that reads and discards it: both `+` operands, both
  `==` / `!=` operands, a `.len()` receiver, a `push_str` argument, and a statement whose
  value nothing reads, alongside the `print` / `println` argument and the interpolation
  hole that already were. `a + b + c` in a loop, `(a + b).len()`, `b.push_str(a + b)` and
  `a + b == c` hold a flat heap instead of growing one buffer per iteration.
- `String::to_string` counts as a provable allocation, so a binding initialized or
  reassigned from a builder's copy-out owns that buffer and releases it at scope exit.
  A program that shadows `String` with its own type is unaffected.

### Notes

- The release goes through `__neuro_release`, so a temporary a `pool` block allocated from
  the arena is left to the arena's own sweep rather than handed to `free`.
- A `string` that reaches a position able to store it (a collection element, a struct
  field, a by-value call argument, a return value) is still released by nobody. Releasing
  where the buffer outlives the expression would dangle rather than free.

## [2.45.1] - 2026-09-18

### Fixed

- A `match` arm that bound an enum payload never destroyed it. The match disowns the
  scrutinee's held drop flags as soon as any arm binds, but the arm's binding was
  registered in the name maps only, so nothing was left to release the payload. Each arm
  now runs in its own drop scope and an owning payload binding is registered in it; an arm
  that moves the payload out still disarms first and releases nothing.
- `for x in aggregate` left the array fully owned in the type checker while codegen had
  already disowned it, so a read after the loop was accepted and saw storage nothing owned.
  A by-value `for` head over a move-tracked element type now records the move. `for x in &arr`
  is unaffected.
- The `pool` block's `Drop`-only rejection matched a bare struct annotation and nothing else,
  so a `Drop` value reached through an array, a tuple, a newtype, an enum payload or another
  struct's field entered the arena unrejected. The rule now walks the aggregate, stopping at a
  `PoolAware` type.
- A tensor reduction (`.sum()` / `.mean()` / `.max()` / `.min()`) and a sort (`.sort()` /
  `.argsort()` / `.topk()`) now release a receiver that no binding owns, once they have finished
  reading it. `(&a + &b).sum()` in a loop leaked its operand buffer on every evaluation.

### Changed

- `codegen/expressions/tensors.rs` split along its concern seams into `tensor_arith.rs` (the
  binary operators, broadcasting, the `@` contraction, the in-place compound assignment) and
  `tensor_rng.rs` (the xorshift64 generator and its float intrinsics). No behaviour change.


## [2.45.0] - 2026-09-18

### Added

- codegen: a destroyed value destroys every owner it holds. A struct field, an array or
  tuple element, an enum payload and a newtype's inner value each run their destructor when
  the holder's does (the holder's own `drop` first, then its positions in declaration
  order), so a `Vec`, a `String`, a `Tensor` or a user `Drop` type held inside another value
  no longer leaks. An enum switches on its tag and destroys only the active variant's
  payload.
- codegen: each held position carries its own drop flag, so a position given up before the
  holder is destroyed on its own path and never twice. Moving `p.field` out leaves its
  siblings owned by `p`, destructuring is a sequence of ordinary moves, assigning to
  `p.field` destroys the value it displaces there, and an index the compiler cannot evaluate
  disowns the whole binding.
- tests: holder cases in the `drop_destructors` suite (struct fields, array and tuple
  elements, enum payload, newtype, nested holder, partial move, field assignment, holder
  reassignment, a holder moved into a callee, a collection read out of a field), unit
  coverage for the place-path resolution, and `examples/showcase/held_destruction.nr`
  combining them with pattern matching, a `Vec` field, a `for` loop and a named constant.

### Changed

- codegen: `for x in arr` over an array of owners now consumes the array's elements. Each
  iteration's binding owns the element it holds and destroys it at the iteration's end,
  which is what keeps the array from destroying the same elements again at its own scope
  exit. `for x in &arr` still borrows.
- codegen: a collection read out of a value another binding holds (`bag.items.len()`) is no
  longer registered as an owner in its own right. The copy aliases the holder's buffer,
  which the holder's own drop releases.

### Known issues

- A `match` arm that binds an enum payload disowns the whole scrutinee, because which
  position left is a runtime fact. A variant the taken arm did not bind leaks rather than
  being destroyed twice.

## [2.44.0] - 2026-09-18

### Added

- codegen: reassigning a `mut` binding destroys the value it displaces. The destructor of a
  user `Drop` type, a collection's buffer, a tensor's DLPack handle and a heap `string`'s
  buffer are all released at the assignment instead of only at scope exit, so a binding
  rotated through a loop no longer leaks one value per iteration.
- codegen: the new value is built before the old one is released, so an assignment may read
  the value it replaces: `s = s + "!"` and the `s += "!"` it desugars from both concatenate
  out of the buffer the release then frees.
- tests: reassignment cases in the `drop_destructors` suite (displaced value, value already
  moved out, a loop rotating one binding, self-assignment), IR-level coverage for the heap
  `string` and collection targets, and `examples/showcase/displaced_owners.nr` combining the
  three with `Drop` destructors, a `&mut` sink, a range loop and interpolation.

### Changed

- codegen: a reassigned `string` binding's drop flag is re-derived from the assigned
  expression rather than set, so replacing an owned buffer with a `.rodata` literal releases
  the buffer and leaves the binding owning nothing. A pool-registered binding keeps the
  arena's LIFO sweep as its only release, and `p = p` releases nothing.

## [2.43.0] - 2026-09-18

### Added

- semantic: an aggregate may hold a non-`Copy` value. An array element, a tuple element,
  an enum or `Option` / `Result` payload, a newtype's inner type, and a generic struct or
  enum type argument all take an owner now, and the holder owns what it holds: it moves
  rather than copies, it gives up one element at a time, and once an element has left it
  may not be read as a whole. `[string; 3]`, `(string, i32)`, `Option<string>`,
  `newtype Name = string` and `Cell<string>` all compile and run, and `Vec<string>::pop()`
  works with them.
- semantic: move state is tracked per sub-place rather than per binding, so
  `val (a, b) = pair`, `val Point { x, y } = p` and `val [i, j] = arr` each bind every leaf
  instead of reporting the second as a use of a moved value. The same rule lets a consuming
  method hand back two owned fields at once. A move through an index the compiler cannot
  evaluate still takes the whole binding, because it cannot say which element left.
- codegen: an enum payload slot is sized to the widest payload field instead of one 64-bit
  word, and a field is written into it through a zeroed stack cell, so any sized type
  round-trips bit-exactly through construction and `match`.
- tests: `aggregate_ownership` end-to-end suite, and `examples/showcase/owned_aggregates.nr`
  combining owning aggregates with destructuring, pattern matching, generics and collections.

### Changed

- semantic: enum registration runs in two passes, names then payloads, so an enum payload
  may name a struct declared after it and a struct field may name that enum.

### Removed

- semantic: `TypeError::NonCopyArrayElement`, `NonCopyTupleElement`, `NewtypeInnerNotCopy`
  and `GenericArgumentNotCopy`. Each named a restriction that no longer exists.

## [2.42.0] - 2026-09-17

### Added

- semantic: a method may take `self` by value on any struct, not just a `Copy` one.
  A consuming call moves the receiver, so a later use of it is `use of moved value`,
  and the method owns what it was handed: it may move a non-`Copy` field straight out
  of `self`, and a `Drop` receiver runs its destructor once, inside the callee. This is
  what an `into_*` conversion needs. A receiver that owns nothing to give away (a
  `&T` / `&mut T`, or the `self` of a `&self` / `&mut self` method) is rejected with
  `cannot move out of` naming it, and a consuming method may not return a reference into
  its receiver, which is destroyed when it returns. Generic structs get the same
  treatment through monomorphization.

### Removed

- semantic: `TypeError::UnsupportedSelfParam`. It named the restriction above, which no
  longer exists.

## [2.41.0] - 2026-09-17

### Added

- semantic: a generic function's type argument may be any type. A non-`Copy` value
  (a struct holding a `string`, a `string`, a `Vec`, a tensor) now crosses a generic
  boundary by value, and a `Drop` type's destructor runs exactly once whether the
  callee consumes the value or returns it. The abstract-body soundness condition that
  the old `Copy` restriction stood in for is now discharged where the body is: inside a
  generic body a type parameter is move-tracked and treated as non-`Copy`, so
  `val a = v; val b = v` over a `T` is `use of moved value`, a closure may not capture
  a `T`-typed binding, and `[v, v]` / `(v, v)` over a `T` is rejected by the aggregate
  element rule. A `[T; N]` or `(T, U)` written in a signature is unaffected: that
  position is re-checked against the concrete type at each call.
- examples: `showcase/generic_toolkit.nr` gained a non-`Copy` pass — a struct holding a
  `string` moved through `identity<T>`, and two `Drop` guards crossing the generic
  boundary in opposite directions — alongside the const generics, enums and arrays it
  already combined. Its exit code moves from 85 to 87.

### Changed

- semantic: a generic *struct* or *enum* type argument is still restricted to `Copy`
  types, and is now the only place that restriction lives. An instance holds the value,
  and holding a non-`Copy` value in an aggregate is not built yet.

## [2.40.0] - 2026-09-17

### Added

- semantic: borrowee tracking. The aliasing rules were enforced between borrows only;
  the borrowed place itself was untracked, so a value could be moved out from under a
  live `&` and leave the borrow pointing at storage the binding had given away. Three
  new diagnostics:
  `cannot use '<name>' while it is mutably borrowed` (any access through the frozen
  name while a `&mut` is held by a live binding), `cannot move out of '<name>' while it
  is borrowed`, and `cannot assign to '<name>' while it is borrowed`. A `&mut` passed to
  a call still ends with that call, so a later operand of the same statement may name
  the place. The rules read the borrows the checker tracks, which are those a direct
  `&place` initializer creates; a borrow that reaches a binding through a call return is
  still untracked and still escapes them, now filed as BUG-035.
- examples: `showcase/borrow_discipline.nr`, combining `&mut self` methods, arrays and
  `for` loops, and string interpolation with borrows scoped and read through.

### Changed

- examples: `ownership/borrow_exclusivity.nr` now scopes its second `&mut`, which the
  new rule requires; its output and exit code are unchanged.

## [2.39.2] - 2026-09-17

### Removed

- infra: `neurc version`. The driver already declares `#[command(version)]`, so
  `neurc --version` printed the same number; the subcommand appeared in no test, no
  document and no example. Use `neurc --version`.
- semantic: the `UndefinedConst` type error variant, which no analysis ever
  constructed. A `const` referring to a name that does not resolve is reported by
  the checks that do run.
- parser: `syntax-parsing/src/ast/`, a module whose only content was a re-export of
  `ast_types`, which the parser's own modules then imported through a second
  re-export in `lib.rs`. Three hand-maintained name lists for one set of types. The
  parser now imports `ast_types` directly; `syntax_parsing`'s public re-export is
  unchanged, so no consumer moves.
- ci: the `Architecture Boundaries` job. It provisioned a runner and an LLVM 20
  install to run `cargo test -p neurc --test architecture_tests`, which the test
  matrix already runs six times over as part of `cargo test --workspace`.
- ci: the `Security Audit` job. OSV-Scanner reads the same RustSec advisory
  database over the same dependency graph, on pull requests, pushes and a weekly
  schedule. `cargo audit` remains a documented local command.

### Changed

- tests: the `neurc` end-to-end tests are one Cargo test target instead of 111.
  Every file moved to `compiler/neurc/tests/suite/` and is declared in
  `suite/main.rs`; `architecture_tests`, `examples` and `numpy_differential` stay
  separate targets because published documentation names them. Cargo links one
  executable per `tests/*.rs`, so the previous layout rebuilt and stored 111 copies
  of the same harness: 716 MB of debug test executables, now 18 MB.
- docs: the README's Windows walkthrough is replaced by a link to the installation
  guide. It described the official LLVM NSIS installer, which ships no
  `llvm-config.exe`, no headers and no static libraries, so `llvm-sys` cannot build
  against it; the guide's packaged development build is the one that works.
- docs: the README capability table's collections row is split into a collections
  row and a tensor row, each one line, both linking to their language reference
  page.

## [2.39.1] - 2026-09-17

### Added

- docs: BUG-034 — a local binding that shadows a *labelled* top-level `func` of a different
  arity is rejected before type checking. Argument binding resolves a called name in its table
  of labelled top-level declarations and does not track locals, so the call is validated against
  the function's signature. The rest of the compiler honours the shadow: drop the label, or give
  the local the function's arity, and the same program compiles and the local wins.

### Changed

- codegen: `llvm-backend`'s unit tests moved out of `lib.rs` into `src/tests.rs`, leaving the
  crate root declaring its public surface and nothing else.
- codegen: `mlir-backend` no longer exports `emit_smoke_module`. The melior wiring check it
  wrapped is compiled only under `test` now — nothing outside the crate ever called it, and the
  condition it was written for ("until real HIR lowering exists") has been met.
- infra: the architecture rules scope the no-logging rule to slices. A slice still must not log
  or write to stdout or stderr; `neurc`'s `RUST_LOG` pipeline trace is named as the driver-level
  exception it has always been in practice.
- tests: the `neurc` integration harness module is `compile_harness` rather than `common`, which
  the naming rules forbid.
- docs: the README's variables snippet is a whole program, so every code block in the file
  type-checks.

### Removed

- build: the unreferenced `release-with-debug` cargo profile.

## [2.39.0] - 2026-09-17

### Added

- semantic: a `pool` block now judges a store by the VALUE's provenance as well as the
  place's type, so a value the compiler can trace to the heap may be kept past the
  block's closing brace. A call to a function the program declares qualifies, because
  its body is emitted outside every arena — as long as its receiver and every argument
  qualify too, since otherwise the callee could hand back the pointer the block gave it.
  Literals, bindings of pointerless type, and bindings declared before the outermost open
  pool qualify as well. Everything else is arena memory by assumption: a builtin method
  is emitted inline at the call site and does take the arena, and a call through a trait
  object has no owner the compiler can name, which is the case the rule exists for.
  `total = total + 1` compiled inside a pool before this; `kept = render(step)` did not.

### Changed

- docs: `examples/ownership/pool_arena.nr` and `examples/showcase/batch_arena.nr` each
  keep a summary line built inside the arena by a declared function, and read it back
  after the release. `docs/language-reference/control-flow.md` states the provenance rule
  and the two cases it refuses.

## [2.38.0] - 2026-09-17

### Added

- codegen: a `PoolAware` value a `pool` block owns is now registered with the arena where
  it is constructed and released by the arena's own sweep at the block's closing brace,
  in reverse construction order. `register_with_pool` runs at the construction site and
  `bulk_release` during the sweep, and inside the block they replace the type's `Drop`
  rather than running alongside it; outside a `pool` the destructor runs as before. The
  reverse order is the guarantee the trait exists for: a resource is never released
  before something that was queued on it. A nested block releases only what it
  registered, a value moved between bindings is released once, and a program that
  implements the trait nowhere emits none of the registry.

### Changed

- docs: `examples/ownership/pool_arena.nr` and `examples/showcase/batch_arena.nr` now
  print from `bulk_release` rather than from `Drop`, which is what the arena calls.

## [2.37.0] - 2026-09-17

### Added

- semantic: the `PoolAware` trait, and the rule it is the opt-out from. A `pool` block
  releases its arena in a single store, so it cannot run an arbitrary destructor per
  object: a value of a type that implements `Drop` is now refused wherever the block
  would own it, whether the value is written in the block or handed back by a function
  the block calls, and the diagnostic names the pool and the constructing function.
  Implementing `PoolAware` for the type accepts it again. A type with no destructor is
  unaffected, and so is a value built before the block, which never comes from the arena.
- infra: `PoolAware` and `PoolHandle` join the prelude as ordinary declarations, so a
  program may shadow them like any other prelude name.

## [2.36.1] - 2026-09-15

### Fixed

- tests: the DLPack differential harness no longer fails on Windows while tearing down. The
  shared library it links stays mapped for the life of the process, and Windows refuses to
  unlink a mapped file, so removing the temporary directory raised after every comparison
  had already passed. The teardown now tolerates a directory that will not go.

## [2.36.0] - 2026-09-15

### Added

- codegen: `pool { }` and `pool label { }` blocks allocate from a linear arena. What the
  block itself allocates — a concatenated `string`, a rendered number, a map's table, a
  tensor buffer — comes from one contiguous bump region instead of the heap, and leaving
  the block moves the bump pointer back, releasing all of it in a single store whatever it
  held and however much of it there was. Pools nest: an inner block takes its own mark, so
  a `pool` inside a loop keeps the loop's memory use flat across iterations. The label
  names the arena in a diagnostic and nothing else; a `pool` is not a value and cannot be
  broken out of. Every release in the program now runs through a wrapper that recognizes
  arena memory and returns without calling libc, so the ordinary drop path works unchanged
  inside a block.
- semantic: two escape rules keep arena memory from outliving its block. Storing a value
  that could carry a pointer — a `string`, a collection, a tensor, a struct, a reference —
  into a binding declared before the `pool` is rejected, while scalars cross freely, which
  is what keeps a loop counter or an accumulated `f32` usable inside one. `return`, `break`
  and `continue` may not leave the block, since each would jump past the arena release; a
  `break` targeting a loop opened inside the block is fine.
- docs: `pool` blocks documented in the Control Flow reference, with
  `examples/ownership/pool_arena.nr` as a runnable walkthrough and
  `examples/showcase/batch_arena.nr` running a batched forward pass — matrix product,
  broadcast and reductions — inside nested arenas.

## [2.35.0] - 2026-09-15

### Added

- tests: a differential harness checks tensor results against NumPy through the DLPack
  handle. `tools/dlpack_differential.py` links a library of tensor-returning Neuro
  functions, imports each result with `numpy.from_dlpack` — zero-copy, NumPy reading the
  dtype, rank, extents and strides off the handle itself — and compares it against NumPy's
  own answer. Fourteen cases cover element-wise arithmetic, all three broadcast forms, the
  matrix product `@`, axis reductions, rank 0, `.t()` / `.reshape`, and five element types.
  It also asserts that the importer took ownership of the handle, so every case's `deleter`
  runs: the first coverage of the foreign side of that release path. `cargo test -p neurc
  --test numpy_differential` runs it, and skips with a printed reason where python3, NumPy
  2.1+ or a C compiler is missing. A second test perturbs every expectation and requires
  all of them to be rejected.
- neurc: `compile --emit obj` writes the object file instead of linking an executable, and
  does not require a `main` function, since an object may be a library. This is what makes
  a Neuro module callable from another language: link it with `cc -shared` and a function
  returning `Tensor<T, S>` hands a foreign consumer the DLPack handle directly. The default
  `--emit exe` is unchanged.


## [2.34.2] - 2026-09-15

### Fixed

- neurc: every type error now names a source location a reader can act on — the file,
  the line, the column, the offending line of source and a caret under the span —
  instead of a debug-printed `Span { start, end }` of byte offsets. A use-after-move
  additionally renders a `note: moved here` at the second location it carries. The
  line/column mapping the driver needed was already written and had never been called
  from this path. Diagnostics from a multi-module program print the message alone: a
  span there indexes the module that raised it, not the root file.
- semantic: a by-value tensor operator naming the same binding on both sides — `a + a`,
  `a @ a` — is rejected as a use-after-move. The operator consumes both operands, but
  both were type-checked before either move was recorded, so the second read saw a
  binding that still looked owned: the program compiled and gave two owners to one
  buffer, which was then freed twice at run time. The borrowed form `&a + &a`, which
  owns nothing to move, is unaffected.
- codegen: a function whose body ends in an `if` with a `return` in every arm no longer
  fails the LLVM verifier when it returns anything but `i32`. Such an `if` produces no
  value, but it was still read as the implicit return, yielding the placeholder that
  stands in for a void position. The same body written with tail expressions compiled;
  the two forms now agree.
- semantic: an annotation's type reaches the value of a `break`, so a tensor literal in
  a value loop coerces the way the same literal does in an `if` arm, a `match` arm or a
  block tail. The expected type stopped at the loop expression and never entered the
  loop body. Several `break`s in one loop must still agree on a type.


## [2.34.1] - 2026-09-14

### Fixed

- semantic: a `val` binding whose initializer failed to type-check is now still bound,
  at the unknown type, so a later use of the name no longer reports a phantom "undefined
  variable". One bad initializer produced one error per subsequent mention of the
  binding, burying the real diagnostic under errors chasing it. A parameter whose type
  failed to resolve already carried this rule; the binding path now matches it.
- semantic: a binding whose initializer DIVERGES — `val x = panic("boom")` — is rejected
  as a binding with no value instead of type-checking and then aborting code generation
  with an internal "void type cannot be used as a value". A diverging expression reports
  the same unknown type a reported error does, so the two are now told apart by whether
  anything was actually reported.


## [2.34.0] - 2026-09-14

### Added

- codegen: the MLIR path bufferizes, so a `linalg` body now reaches LLVM IR as a
  real loop nest instead of failing the crossing. `translate_to_llvm_ir` runs
  `one-shot-bufferize` with function-boundary conversion,
  `buffer-deallocation-pipeline` and `convert-linalg-to-loops` ahead of the
  descent through `scf` / `cf` / `memref` into the `llvm` dialect. Element-wise
  arithmetic, matrix products and a dynamic `?` extent all cross.

### Changed

- codegen: the `llvm`-dialect pipeline is named in text and parsed with melior's
  `parse_pass_pipeline` rather than assembled from typed pass constructors,
  because melior wraps no bufferization pass. The MLIR context now registers
  MLIR's pass registry once, which a textually named pass requires.


## [2.33.0] - 2026-09-14

### Added

- parser: the matrix multiplication operator `@`, at Appendix B's precedence 4 —
  tighter than `*` and `+`, looser than `as`, left-associative. `a @ b * s`
  scales the product and `a @ b + c` adds to it, matching the convention on
  paper.
- semantic: the shape rule for `@`. `[M, K] @ [K, N]` gives `[M, N]`: the two
  inner extents must agree and are contracted away, and the result keeps the
  left operand's row axis and the right operand's column axis with their
  dimension names. Shape parameters compare by name, so the repeated `K` of
  `func product<M, N, K>(...)` is checked once at the declaration rather than
  per call site. Unlike the element-wise operators `@` does not broadcast: an
  operand of any rank but 2 and a scalar operand are both compile errors, and a
  dynamic `?` extent is rejected on either operand, because the contracted axis
  bounds the sum and the result's own two size its buffer.
- codegen: the product itself. The destination is walked flat, one iteration per
  output element with the row and column recovered from the counter, and the
  contraction is an inner loop over K. Owned operands are consumed and their
  buffers released; borrowed ones are only read, so `&w @ &x` keeps the weight
  in its binding. Overflow and divide-by-zero guards are the element's, so an
  overflowing accumulation panics where an overflowing scalar `+` would.
- codegen: the MLIR form. A matrix product lowers to a `tensor.empty`, a
  `linalg.generic` that fills it with the element's zero, and a second one whose
  index space is `(row, column, contracted)` with iterators
  `parallel, parallel, reduction` and a multiply-accumulate body. The fill is
  not optional: a reduction reads its destination at every point, and
  `tensor.empty` is undefined memory.
- semantic: `impl MatMul for T` dispatches `a @ b` to `.matmul()` on a user type,
  completing the operator-to-trait mapping.

### Fixed

- parser: a line opening with `@` now always begins a new item. `@` spells both
  the matmul operator and the start of an attribute, so a module `const`'s
  initializer read the `@derive` on the following line as a matrix product.


## [2.32.0] - 2026-09-14

### Added

- codegen: by-value tensor operators and their broadcast shape rules. `+`, `-`,
  `*`, `/` and `%` now combine two tensors element by element into a freshly
  allocated result, on owned and borrowed operands alike (`a + b`, `&a + &b`).
  An owned operand is moved and its buffer released once the result is built; a
  borrowed one is only read, which is what lets a weight feed an operator
  without leaving the binding that owns it.
- semantic: NumPy-style broadcasting for those operators. Shapes align at the
  trailing axis, an extent of 1 stretches across a wider one, and a lower-rank
  operand supplies the innermost axes and repeats across the leading ones. A
  pair that does not join is a compile error naming both shapes. A shape
  parameter's extent is stretched into but never stretched, since whether it is
  1 is not known until the instantiation; a dynamic `?` axis has no by-value
  operator, because a fresh buffer needs an element count a `?` cannot give.
- semantic: scalar broadcast on either side of the operator (`matrix * 2.0`,
  `0.5 * matrix`). The scalar carries the tensor's element type, so an
  unsuffixed literal beside a tensor binding is typed by the element rather than
  the `f64` default.

### Changed

- semantic: in-place compound assignment on tensors takes the same broadcast
  rules, with the one asymmetry the in-place write forces — the result goes back
  into the target's own buffer, so an operand may be stretched up to the
  target's shape and never past it. `w *= 2.0` and `w += &row` now compile.
- codegen: the tensor compound assignment and the by-value operators share one
  broadcast-strided element loop, where a stretched axis carries stride 0 and an
  operand of the result's own shape is walked slot for slot.

## [2.31.1] - 2026-09-14

### Changed

- docs: the two open design rulings in the limitation register are decided.
  `dyn Trait<Assoc = T>` is a gap, not a language rule — the object-safety test
  is about methods, and binding the associated type in the trait-object type is
  what gives the vtable a fixed layout, so it gets a roadmap item at the head of
  Phase 5 rather than a fourth object-safety clause. The spec now states that a
  trait object over a trait with associated types must bind every one of them,
  and the language reference no longer gives the reversed rationale.
- docs: the shift asymmetry is settled as intended rather than pending. `>>` is
  function composition, so a right-shift operator was foreclosed permanently;
  demoting `<<` to a `.shl(n)` method would break a shipped operator and its
  overloadable trait for symmetry alone. The spec says so, and the limitation
  entry that tracked the open question is deleted.


## [2.31.0] - 2026-09-14

### Added

- infra: `neurc run <file.nr>` compiles into a temporary directory, runs the
  program, and exits with the program's own status. The executable is removed
  when the program exits, so running an example no longer leaves a binary beside
  its source. `-O<0-3>` is accepted and means what it means for `compile`.

### Changed

- infra: `compile_file` returns the executable path it linked instead of
  printing the success banner itself. The banner is `compile`'s, so `run` no
  longer has a compiler line in the middle of the program's own stdout.
- infra: `neurc version` no longer claims "Phase 1 - Alpha Development". The
  open phase is tracked in the roadmap and the changelog, not in a banner that
  had been wrong since Phase 1 closed.
- docs: the roadmap's Phase 2 sub-phases 2E and 2F are swapped. The value model
  and destruction work is now 2E, ahead of functional sugar at 2F: `|>` and `>>`
  pipe values by value, which is exactly what the non-`Copy` value model does not
  yet have, so the sugar had been scheduled above the floor it stands on.


## [2.30.0] - 2026-09-14

### Added

- codegen: element-wise tensor arithmetic broadcasts on the MLIR path. Each
  `linalg.generic` operand gets its own indexing map, computed from that
  operand's shape against the result's: shapes align at the trailing axis, an
  extent of 1 is stretched across a larger one and reads index 0, a lower-rank
  operand supplies the innermost axes, and a scalar operand of the element type
  is read at every point.
- codegen: a tensor with a dynamic `?` extent now carries arithmetic. The
  `tensor.empty` destination takes one size operand per dynamic axis, read back
  with `tensor.dim` from an operand that walks that axis.

### Changed

- codegen: an operand that cannot broadcast still leaves its function an
  external declaration rather than being lowered wrongly. That covers an extent
  neither equal nor 1, an operand outranking the result, a different element
  type, and a `?` extent no operand can prove equal to the result's, which is
  never stretched because nothing at compile time can show it is 1.


## [2.29.0] - 2026-09-14

### Added

- codegen: tensor arithmetic lowers to the MLIR Linalg dialect. A function whose
  body is element-wise `+ - * /` over tensors is emitted as a `func.func`
  definition built from `tensor.empty` and `linalg.generic`, with an `arith`
  body closed by `linalg.yield`. Float elements use the `arith` float
  operations, integer elements theirs, with division splitting on signedness.
- codegen: `HirType::Tensor` maps to a ranked MLIR tensor (`tensor<2x3xf32>`).
  A dynamic `?` axis becomes MLIR's dynamic-size sentinel; a non-scalar element
  is rejected, since `tensor<...>` does not accept an opaque pointer.

### Changed

- build: the `mlir` cargo feature is now permanently opt-in rather than a
  staging step. The only Windows LLVM 20 distribution carrying what `llvm-sys`
  needs ships no MLIR, so requiring it would stop `neurc.exe` being buildable.
  Scalar codegen therefore stays on the LLVM backend alone, and only tensor
  arithmetic goes through MLIR.
- codegen: `mlir-backend` depends on `ast-types` under the `mlir` feature, for
  the `BinaryOp` the HIR's binary expressions carry.

### Known limitations

- A `linalg` body does not reach LLVM IR: the conversion pipeline covers
  `func` / `arith` / `index` only. The crossing returns a typed error rather
  than a wrong module.
- No broadcasting: both operands must already have the result's tensor type.
  A `?` extent has no arithmetic either, since the destination is a
  `tensor.empty` with no dynamic sizes computed for it.


## [2.28.1] - 2026-09-13

### Fixed

- LICENSE: eleven dangling section cross-references now resolve. Grants in
  § 3 pointed one definition too far (Personal Use, Internal Business Use,
  Commercial Distribution); § 3.2 pointed at Safety-Critical Applications
  instead of Contributor License; the Alpha Notice Exemption was cited as
  § 3.3 instead of § 4.3 in three places.

### Added

- LICENSE: definitions for "Neuro Project", "Neuro Project Contributors" and
  "Written Notice" (§§ 1.13-1.15); the licensor was named as a party 23 times
  but never defined.
- LICENSE: an explicit acceptance clause opening Part III.
- LICENSE: § 18.3 NOTICES, naming the channel for commercial-licence requests,
  breach notices, and written permissions.
- LICENSE: SPDX-License-Identifier header for licence scanners.

### Changed

- LICENSE: ASCII-only apart from §; aligned alpha banner, lettered § 7.2 list,
  consistent all-caps in the title and § 15, all lines within 80 columns.


## [2.28.0] - 2026-09-13

### Added

- `codegen`: `manager_ctx` is reserved as the tensor control block (§4.14). Every DLPack
  handle now carries a compiler-private structure in that field instead of null. It trails
  the exchange structure inside the handle's own `malloc` (`dlpack_tensor_storage_type`), so
  a struct's first field being at offset 0 means the allocation's address is still the
  `DLManagedTensorVersioned*` a foreign consumer takes, and the deleter's one `free(self)`
  releases both: the reservation costs a pointer store per tensor, not an allocation and not
  a free. Its one field today is `data_bytes`, the unpadded element-buffer length. The
  per-tensor state later items need — the arena registration a `pool` block performs, the
  gradient slot `@grad` needs — is added here as a field rather than as a second layout
  change.

### Changed

- `codegen`: the release path is now barred from reading `manager_ctx`, asserted on the
  emitted deleter. A handle built by a foreign producer carries that producer's context in
  the same field, so no path that may see an imported handle may dereference it.

## [2.27.0] - 2026-09-13

### Added

- `codegen`: `mlir-backend::translate_to_llvm_ir`, the end-to-end HIR → MLIR → `llvm`
  dialect → inkwell path (feature `mlir`). An MLIR conversion pipeline (`func-to-llvm`,
  `arith-to-llvm`, `index-to-llvm`, then `reconcile-unrealized-casts`) rewrites the module
  into the `llvm` dialect, `mlirTranslateModuleToLLVMIR` builds the LLVM module *inside
  inkwell's own `LLVMContext`*, and inkwell wraps and verifies it. `melior 0.25` does not
  wrap that entry point, so the call goes through `mlir-sys` directly, pinned to the version
  melior itself depends on. Handing the module across the two bindings in one shared context
  is the point: an install where `mlir-sys` and `llvm-sys` resolve to different `libLLVM-20`
  copies now fails at this handoff instead of miscompiling downstream.
- `codegen`: `MlirError::PassPipelineFailed`, `MlirError::TranslationFailed`, and
  `MlirError::LlvmVerificationFailed`: one variant per stage of that crossing, so a failure
  names where it happened rather than collapsing into the MLIR verifier's error.

### Changed

- `examples`: `showcase/named_axes.nr` now calls `.permute(...)` and `.reshape(...)`. Its
  header comment already claimed `.permute`, but no line in the program used it, and neither
  method appeared in any showcase: both shipped in 2B's shape-manipulation item exercised
  only by their own example and test file, never in combination with other features. The
  program keeps its exit code; the two new values are asserted through its golden `.out`.

### Fixed

- `docs`: `compiler/syntax-parsing/CONTEXT.md` documented `parse()` as the slice's only
  public function. `parse_expr()` is public too and has been since the Pratt parser landed,
  so the contract file understated the public surface it exists to record. It is now listed,
  with the reason it is public (`tests/error_tests.rs` asserts on errors from bare expression
  fragments) and the note that no slice or driver calls it.


## [2.26.2] - 2026-09-13

### Fixed

- `tests`: `descending_reverses_the_order` only passed on Unix. It returned 865 from `main`
  and asserted `865 % 256`, which relied on the OS masking a wait status to one byte;
  Windows reports the full 32-bit exit code, so the assertion read 865 against 97. The
  read-back weights now keep the value under 256, the rule the rest of the file already
  follows.


## [2.26.1] - 2026-09-13

### Changed

- `docs`: `docs/README.md` is an index again. It had grown a "Current Features" section that
  re-taught types, variables, functions, control flow, operators, structs, arrays, enums,
  modules and pattern matching with code blocks, duplicating `docs/language-reference/`, plus
  a pipeline diagram, an example tour, build steps and an architecture summary duplicating the
  project README. All of it is deleted in favour of links to the page that owns each subject.
- `docs`: split the language reference's god document. `docs/language-reference/types.md` had
  accumulated primitives, both text types, structs, enums, borrows, arrays, tuples, tensors and
  collections in one file. Text types now live in `docs/language-reference/strings.md` and
  tensors in `docs/language-reference/tensors.md`, the page every Phase 2 item extends from
  here. `types.md` keeps the scalar and compound types and points at both.
- `examples`: `types/` had become the leftover bin, holding 45 of the 132 programs. Three
  topics are drained out of it into directories of their own: `tensors/`, `strings/` and
  `ownership/`. The harness discovers files recursively, so only `expected.txt` paths moved.
- `examples`: `expected.txt` is regrouped to one section per directory, sorted and aligned
  within each. Several sections were already ragged before the move.
- `examples`: renamed two programs that asserted a roadmap state in their filename rather than
  saying what they demonstrate: `basics/phase1_complete.nr` is now `basics/core_language_sweep.nr`
  and `basics/milestone.nr` is now `basics/function_call.nr`.
- `examples`: `examples/README.md` no longer carries a paragraph per showcase program. Every
  showcase file already opens with a header comment saying the same thing, so the README keeps
  a one-line index and the description stays next to the code it describes.

### Fixed

- `docs`: `docs/getting-started/quick-start.md` showed a version of `milestone.nr` without the
  `println` the file actually contains, and pointed at binary paths (`./examples/milestone`)
  that have not been correct since the examples were grouped into directories.
- `docs`: repaired broken relative links. `llvm-backend.md`, `semantic-analysis.md` and
  `syntax-parsing.md` each reached for `../../compiler/` from a directory two levels below
  `docs/`, and `control-flow.md` linked a `#tensor-slicing-and-indexing` anchor that never
  existed. `CONTRIBUTING.md` pointed at a heading anchor carrying a sub-phase number the
  heading had since dropped.

### Removed

- `examples`: the "Known language limitations" section of `examples/README.md`. Limitations are
  tracked as register entries, not as prose in a readme, and every item in it was already
  registered except right shift, which is registered now. Two of its claims were also stale:
  nested `if`/`else` with a return in every branch, and a tail-position `if`/`else` as a
  function's value, both compile and run correctly.


## [2.26.0] - 2026-09-13

### Added

- `semantic`, `codegen`: native tensor sorting and selection. `.sort()` orders one axis of
  a tensor, `.argsort()` answers the receiver positions that produce that order, and
  `.topk(k:, axis:)` hands back the `k` greatest paired with where they came from, as a
  `(values, indices)` pair whose selected axis is `k` long. `axis:` takes a position, a
  dimension name, or a negative index counting from the end, and defaults to the last axis;
  `.sort` and `.argsort` take `descending:`. This completes sub-phase 2B.
- `semantic`, `codegen`: the selections are native to the element dtype, so `f32` and `f64`
  order directly with no ordered-float wrapper and no per-element trait dispatch. The
  comparator is IEEE-754 ordered with one rule: `NaN` sorts to the end in both directions,
  which keeps the best candidates at the front where top-k expects them.
- `codegen`: equal elements keep the order they were written in, so an argsort of a tensor
  with ties is reproducible.
- `semantic`: a selection READS its receiver the way a reduction does — it allocates its own
  result and leaves the ordered buffer alone — so `&Tensor<T, S>` is an acceptable receiver
  and nothing is moved.
- `infra`: a compiler-known method's parameter may carry a default, which is what lets a
  labelled call supply only some of its labels (`.argsort(axis: -1)`, `.topk(k: 5)`). The
  omitted parameter is filled into its declaration slot before the call reaches the type
  checker, so every later stage still sees the complete positional list. Declared functions
  are unaffected: the language has no default-argument syntax.
- `tests`: end-to-end coverage for the three methods across default, positional, named and
  negative axes, both directions, `NaN` placement, stability, a borrowed receiver, and
  composition with `.t()`; plus the six rejections (non-numeric element, rank-0 receiver,
  empty axis, a `k` wider than the axis, a runtime `k` / `descending:`, an unknown dimension
  name, a dynamic extent, and an unlabelled `k`).
- `docs`: `examples/types/tensor_sorting.nr` and the cumulative
  `examples/showcase/ranked_batch.nr`, which combines the selections with named dimensions,
  reductions, slicing, `.t()`, in-place `+=`, a struct holding a tensor field, and a
  reversed range head.

### Changed

- `semantic`: `.topk`'s selected axis carries no dimension name in the result. A truncated
  axis is no longer the thing its name documented, which is the rule the shape casts already
  apply when an extent changes.


## [2.25.0] - 2026-09-12

### Added

- `parser`, `codegen`: range `.rev()` for reverse iteration. `for i in (0..5).rev()` walks
  4, 3, 2, 1, 0 and `for i in (0..=5).rev()` walks 5, 4, 3, 2, 1, 0, the two spellings
  differing exactly where they always do. An empty range is empty in either direction.
- `parser`, `codegen`: a tensor index axis takes `.rev()` too, reading that axis back to
  front (`t[(0..n).rev()]`). Only the order changes: the surviving extent is the range's
  either way, a sub-range reverses within its own bounds rather than the axis's, and each
  axis decides independently, so `m[(0..2).rev(), ..]` flips the rows and leaves each row
  alone. The slice remains a fresh owned copy, so the source keeps its own order.
- `parser`: `.rev()` composes with everything a `for` head already carries and sits
  innermost, beneath the `.map(f)` / `.filter(p)` chain and an outermost `.enumerate()`.
  An enumerated reversed head counts its position up while its value counts down.
- `infra`: `reversed: bool` on `Stmt::ForRange`, `TensorIndexArg::Range`,
  `HirStmt::ForRange`, and `HirTensorAxis::Range`. A flag rather than a `LoopAdapter`,
  which carries a callee expression a reversal has no use for.
- `codegen`: a reversed counted loop keeps its ascending induction variable and mirrors it
  onto the binding at the top of the body. Counting the binding down would have to step
  below `start` to terminate, and on an unsigned range starting at zero that step wraps to
  the top of the type, so the loop would never exit.
- `docs`: `examples/control_flow/for_range_rev.nr`, `examples/showcase/replay_buffer.nr`,
  an Iterating Backwards section in the control-flow reference, and a reversed-axis
  paragraph in the tensor slicing reference.

### Changed

- `parser`: `.rev()` applies to a range and nothing else, which is what the language
  specifies. `xs.rev()` over an array, a `Vec<T>`, a `&[T]`, or a protocol iterator is
  rejected where the head is parsed, naming the range spelling that works, rather than
  falling through to a missing-method report against a method the language never defines.
- `parser`: `EnumerateTakesNoArguments` became `AdapterTakesNoArguments`, carrying the
  adapter's name, so `.rev(2)` is not told it takes "exactly one argument: the function
  applied to each element".
- `infra`: the Shared Kernel type-change Hard Gate was dropped from `VSA.md` CTX-002. It
  fired on almost every surface feature, which is not what a gate is for; the workspace
  member, cross-slice dependency, refactoring trigger, and dependency cycle gates stand.

### Fixed

- `docs`: the tensor reference called a reversed range a compile error, which now reads as
  the range whose start is past its end that it always meant, and the troubleshooting guide
  no longer lists `.rev()` among the unimplemented range methods. `docs/BUGS.md` BUG-031
  (`.step(n)`) stays open: its reasoning is updated now that the `.rev()` item has shipped
  without widening to cover it.


## [2.24.0] - 2026-09-12

### Added

- `semantic`, `codegen`: tensor reductions. `.sum()`, `.mean()`, `.max()` and `.min()` fold
  a tensor's elements to one scalar of the element type, or fold along a single axis with
  `t.sum(axis: 1)`, which drops that axis and keeps every other extent and dimension name.
  Reducing a rank-1 tensor along its only axis yields the rank-0 `Tensor<T, []>`.
- `semantic`: the axis may be written as a position, as a dimension name the receiver's own
  type declares (`frame.mean(axis: height)`), or as a negative index counting from the end
  (`axis: -1` is the last axis at any rank). Like `.permute`'s entries it is read as syntax
  and never as a value, so a local binding of the same name neither shadows the axis nor is
  shadowed by it.
- `semantic`: a reduction READS its receiver where the shape casts consume theirs, so it is
  offered on `&Tensor<T, S>` and leaves the tensor usable afterwards: a weight can be
  summarised without being moved out of whatever owns it.
- `semantic`: reductions require an integer or `f32`/`f64` element type; `.mean()` narrows
  that to `f32`/`f64`, an integer mean having no rounding rule in the specification; and a
  reduction over no elements is refused outright rather than given an identity value, since
  `.max()` of nothing has no answer. A shape parameter or a `?` extent leaves the run length
  unknown and reports the existing diagnostic for that.
- `infra`: `HirExprKind::TensorReduce { receiver, op, axis }` with `HirReduceOp`. The four
  folds are one node because they differ only in the element operation, never in the
  traversal; `axis` is already resolved to an index, negatives counted from the end.
- `build`: `argument-binding` seeds the `axis:` label for the four reductions beside
  `flatten(dims:)`, through `record_method`, so a program declaring its own `sum` or `min`
  with different parameter names is reported as an ambiguity rather than silently bound.
- `docs`: `examples/types/tensor_reductions.nr`, a Reductions section in the type reference,
  and reductions over a borrowed table and a struct's own weight field in
  `examples/showcase/model_shapes.nr`.

### Changed

- `semantic`: the symbolic-extent diagnostic no longer says "cannot be reshaped", which was
  wrong for the reductions that now share it; it states that a shape-generic tensor's
  extents are not numbers until it is instantiated.


## [2.23.0] - 2026-09-12

### Added

- `parser`, `semantic`, `codegen`: dynamic tensor shapes. An axis of a tensor shape may be
  written `?` (`Tensor<f32, [?, 784]>`), deferring that one extent to run time while every
  other axis stays checked at compile time, so one signature accepts every extent at that
  position. A dimension name may sit on a dynamic axis (`[batch: ?, embed: 768]`) and the
  name rule is unchanged.
- `semantic`: widening is one-directional. A statically shaped tensor is accepted wherever
  a `?` axis is expected; a `?` is refused where a literal is expected, because narrowing
  would let the consumer index at strides the run-time buffer may not have and there is no
  run-time shape check yet. For the same reason a `?` binds no shape parameter, so a
  shape-generic call over a dynamic argument reports the parameter as uninferable.
- `semantic`: one diagnostic for every operation that needs an extent a `?` does not have —
  the construction helpers, tensor literals, `.clone()`, `.to(device)`, indexing and
  slicing, `.t()` / `.reshape` / `.permute` / `.flatten`, and in-place compound assignment.
  It names the operation, the type, and the way out.
- `docs`: `examples/types/tensor_dynamic_shapes.nr`, a dynamic-shape section in the type
  reference, and a `?` parameter reading two shapes in `examples/showcase/model_shapes.nr`.

### Changed

- `infra`: `HirType::Tensor.shape` is a `Vec<Option<usize>>`, `None` being a dynamic axis,
  mirroring how MLIR's own tensor type spells one. A tensor value is a DLPack handle, so
  moving, storing and releasing a dynamically shaped tensor needs no extent; the sites that
  do need one (buffer layout and size, the DLPack shape/stride globals, an index's strides,
  symbol mangling) read it through a guard that reports rather than guesses.

## [2.22.4] - 2026-09-12

### Removed

- `infra`: deleted the `diagnostics` infrastructure crate. Five crates declared it as a
  dependency and not one ever imported it: every slice reports through its own
  `thiserror` enum, and `neurc` renders them. Its `Severity` / `DiagnosticCode` /
  `DiagnosticCollector` surface, with four error codes (`E0001`–`E0003`, `E0000`) nothing
  emitted, described an error architecture the compiler never adopted. `VSA.md` `DG-001`
  mandated it as a BLOCKER rule, so the rule now states what the code actually does:
  one `thiserror` enum per slice, rendering owned by the driver.
- `infra`: deleted the `project-config` crate. It parsed a `neuro.toml` no code reads and
  was not a dependency of any crate, not even the driver. The manifest shape it guessed at
  belongs with the package manager it was written for, which is Phase 9. It was the only
  consumer of the `serde` and `toml` entries in `[workspace.dependencies]`, so both are
  gone; `toml` and its eight transitive crates leave the lockfile with it. `serde_json`
  stays for the lexer's grammar-sync test, and pulls `serde` in on its own.
- `infra`: deleted the `control-flow` slice. `build_cfg()` returned an empty graph, had no
  caller, and no roadmap item depends on a CFG. Return-path analysis already works without
  one, in `semantic-analysis`.
- `build`: dropped the `cc` dependency from `neurc`. The linker path shells out to `cc` as
  a process; the `cc` crate is a build-script library and was never referenced.

### Changed

- `codegen`: `CodegenError` now implements `From<inkwell::builder::BuilderError>`, so the
  builder calls throughout codegen use `?` directly. This replaces ten copies of a private
  `llvm_err` helper, six local closures re-declaring the same conversion, and 484
  `.map_err(llvm_err)` call sites. Rendered messages are unchanged: the conversion produces
  the same `CodegenError::LlvmError` the helpers did.
- `codegen`: `row_major_strides` was written twice in `codegen/expressions`, identical
  apart from returning `Vec<usize>` in one copy and `Vec<u64>` in the other. One copy now
  lives in `expressions/mod.rs`, the module that already declares itself the home of
  shared expression helpers, and the two `u64` uses cast at the point of use.
- `infra`: `FormatSpec` derives `Default` instead of spelling out an impl whose every
  field was already the field type's default.
- `ci`: the nightly test legs on macOS and Windows are excluded from the matrix. Nightly
  is an early warning that a future `rustc` breaks the build, that break is not
  OS-specific, and all three legs were `continue-on-error`, so none could block a merge.
  One nightly leg on Linux keeps the signal; stable still runs on all three systems.
- `build`: pruned `.gitignore` from 438 lines to 383. Removed the WebAssembly, Java/Gradle
  and Docker sections, template paths naming crates this workspace does not have
  (`parser/src/grammar.rs`, `lexer/src/generated/`, `gen/`, `site/`), and fourteen patterns
  listed twice. What git ignores is byte-for-byte unchanged, verified against
  `git status --untracked-files=all` before and after.

## [2.22.3] - 2026-09-12

### Documentation

- `docs`: rewrote `VSA.md` for the compiler domain. The previous file was a generic
  CRUD/web-service ruleset: five data-sovereignty rules governing database tables no
  crate owns, four observability rules demanding structured logs the workspace has no
  dependency for, a `Handler`/`Endpoint`/`Repository` role vocabulary no Rust file uses,
  and twelve extension points marked mandatory and left unimplemented. Three of its rules
  contradicted repository practice outright: tests were opt-in behind a `--test` flag, a
  changelog was forbidden, and the architecture test suite was declared unnecessary below
  forty-one slices when it is in fact the gate this workspace runs on every commit.
  Replaced with rules stated against this pipeline: a slice is a compiler stage, contract
  types are owned by the shared kernel and moving one is a hard gate, diagnostics replace
  logging, refactoring triggers are thresholded on Rust file size rather than on injected
  dependency counts, and a closing table names which rules are machine-checked and by
  which test.
- `docs`: dropped the `Data Ownership` section from the `CONTEXT.md` contract. Every
  crate carried it declaring none of the four things it tracked, and
  `test_all_slices_have_context_md` asserted its presence. The section, the assertion, and
  the line in `CONTRIBUTING.md` describing it are gone; the two crates whose entries also
  stated a real side effect keep that line under `Notes`.


## [2.22.2] - 2026-09-11

### Documentation

- `docs`: recorded **BUG-031** in `docs/BUGS.md`, `.step(n)` on a range is specified as a
  `for`-head adapter, as a range adapter alongside `.enumerate()` / `.map()` / `.filter()`,
  and as a tensor index, but no such method exists in the compiler, so every one of those
  spellings is rejected. Found by a combination sweep over the tensor sub-phase; no code
  changed, because implementing it is feature-sized and wants a checkbox first.


## [2.22.1] - 2026-09-11

### Fixed

- `semantic`: **a value moved out of a struct field is now tracked**. Move analysis
  recognised only a whole binding as a place, so consuming a field — `layer.weights.t()`,
  `take(layer.weights)`, `val w = layer.weights` — recorded nothing. The field could then be
  read again, or consumed a second time, and both released the same buffer: a tensor field
  consumed twice aborted the process with a double free, and a field read after being passed
  by value returned whatever the freed buffer held. The straight-line form on a plain binding
  was rejected all along, which is what made the field form a hole rather than a choice.

  A field place is now reported against its **root binding**, because a struct with a field
  moved out is partially moved and unusable as a whole (§3.3): `layer.weights.t()` followed by
  any use of `layer` names `layer`, not the field. A `Copy` field still moves nothing, and
  `layer.weights.clone().t()` is the documented way to keep the original.

- `semantic`: **a field reached through a borrow can no longer be moved out.** A `&self`
  method that consumed `self.weights` released a buffer its caller still owned, once per
  call, so calling it twice double-freed. Moving out of a dereferenced borrow (`val x = *r`)
  had the same shape. Both now report that the place is reached through a borrow, which owns
  nothing to give away.

- `semantic`: **a struct literal's field values are moved into it.** The non-generic literal
  path recorded no move, so one tensor could fill two fields of the same struct and both
  owned it; the generic path had always recorded it. `..base` now moves its base too when it
  supplies any non-`Copy` field, as §3.3 states.


## [2.22.0] - 2026-09-11

### Added

- `semantic`: **tensor shape manipulation** — `.t()`, `.reshape(...)`, `.permute(...)` and
  `.flatten(...)`. Each builds a tensor of a new shape from the receiver's elements, and each
  computes that shape at compile time, so what comes back is as statically shaped as what went
  in. `.t()` is the matrix transpose; `.reshape([2, -1])` re-extents the same elements, with
  `-1` in at most one position taking whatever extent the others leave over; `.permute([...])`
  reorders the axes; `.flatten()` merges them all and `.flatten(dims: [...])` merges an
  adjacent run.

  `.permute` and `.flatten` take **dimension names** as well as positions, which is what the
  names in a shape were always for: `image.permute([height, width, channels])` resolves those
  three identifiers against the receiver's own shape, never against the surrounding scope, so a
  local called `height` neither shadows the axis nor is shadowed by it, and naming a dimension
  the shape does not declare is an error listing the ones it does. `.t()` and `.permute` carry
  each axis's name into the result, so a transposed `[height: H, width: W]` is still rejected
  where the original was expected.

  All four **consume** the receiver: a tensor owns its buffer, so the buffer moves into the
  result rather than being duplicated, and `t.clone().t()` is the way to keep the original.
  A reshape that does not change the element order allocates nothing at all — the receiver's
  DLPack handle is re-described in place, three stores and no copy — while a transpose or a
  permute builds the result's buffer and releases the receiver's through its own deleter.

  Compile-time errors cover the rest: a `.reshape` that would change the element count names
  both counts, a second `-1` is rejected, a `.permute` that repeats or omits an axis is
  rejected, `.flatten` requires its axes to be adjacent, and `.t()` on any rank but 2 points
  at `.permute`.


## [2.21.1] - 2026-09-11

### Fixed

- `semantic`: **a move inside a loop body is no longer accepted silently** when the binding
  it consumes is declared outside the loop. The checker snapshotted the move state before a
  `while` / `for` / `loop` body and restored it afterwards, which is right for the path past
  the loop (it may run zero times) but erased the move within it. The second iteration then
  moved a binding that no longer owned anything, and the value was released once per
  iteration: a tensor or a `String` aborted the process with a double free, and a value with
  a `Drop` impl ran its destructor once per iteration without any diagnostic at all. The
  same program written straight-line was rejected, which is what made the loop form a hole
  rather than a choice.

  A body that still has a move outstanding when it ends now reports the binding by name.
  Three shapes stay accepted, because none of them repeats the move: a body that gives the
  binding a fresh value before the iteration ends, a binding declared inside the body, and a
  body that always leaves the loop through `break` or `return`. Borrowing (`&x`) and
  `.clone()` inside a loop were never affected.


## [2.21.0] - 2026-09-11

### Added

- `semantic`: **named tensor dimensions** (§4.6). An axis may carry a name before its extent,
  so a shape documents itself: `Tensor<f32, [batch: 32, seq_len: 128, embed: 768]>` says which
  axis is which, and the compiler holds the signature to it.

  A name is part of the type but not of type identity. Two tensor types agree when their
  element types agree, their ranks agree, and each pair of extents agrees; a name is compared
  only where **both** sides write one. `Tensor<f32, [3, 224, 224]>` and
  `Tensor<f32, [channels: 3, height: 224, width: 224]>` are therefore interchangeable, and
  every function written against a bare shape still takes a named tensor. What is rejected is
  the transposition the feature exists to catch: passing a `[width: 4, height: 4]` where a
  `[height: 4, width: 4]` is expected reports `tensor axis 0 is named 'height' here but
  'width'`, naming the axis and both names — the extents are identical, so nothing else would
  have caught it. The same check runs against a shape parameter's axis, so
  `func project<H, W>(x: Tensor<f32, [height: H, width: W]>)` rejects a transposed argument
  even though `H` and `W` both bind.

  Names live in the tensor type's own namespace, not the surrounding scope: a local called
  `height` neither shadows an axis nor collides with one. Each axis of a shape needs its own
  name (`[side: 4, side: 4]` is rejected), and a name is not a generic parameter — in
  `[batch: N]`, `batch` names the axis and `N` is the shape parameter the call infers. An axis
  keeps its name through an index at whatever extent survives, so a row of
  `[height: 2, width: 3]` annotates as `[width: 3]`. Names are checked and then erased: a
  named tensor compiles to exactly the code the unnamed one does.

  The name-driven operations §4.6 also describes, `.permute([height, width])` and
  `.flatten(dims: [...])`, are not part of this: they need tensor shape manipulation, which
  has its own roadmap item.

## [2.20.0] - 2026-09-10

### Added

- `semantic`: **tensor shape generics and constraints** (§4.5). A tensor extent may now be a
  generic parameter rather than a literal, so one function serves every shape it is written
  for: `func corner<M, K>(t: &Tensor<i32, [M, K]>) -> i32` is instantiated at `M = 2, K = 3`
  by a `[2, 3]` argument and again at `M = 4, K = 2` by a `[4, 2]` one. A bare name in a
  shape position is sugar for a `const NAME: u32` parameter, so a shape parameter is an
  ordinary const generic: it is readable as a value in the body (`t[N - 1]`), it may be
  spelled out as `const K: u32` where that reads better, and it is monomorphized per distinct
  set of extents with nothing left to check at run time.

  An extent flows into the return type, so a function may hand back a shape derived from its
  argument's: `func top_row<M, K>(t: &Tensor<i32, [M, K]>) -> Tensor<i32, [K]>` returns the
  `[K]` row `t[0, ..]` reads. A parameter written more than once must be the same extent in
  every position: a contradiction is reported as `shape parameter 'K' is already 3 here, but
  this argument makes it 5`, naming the parameter and both extents rather than printing an
  expected type that was itself inferred. A `where` predicate over a shape parameter
  (`where N > 0`) is checked at the call that supplies the offending extent.

  Two positions have no number to check against inside a template and say so. A tensor
  *literal* against a symbolic extent is rejected (one literal serves every instantiation);
  build one with a constructor instead. Indexing a symbolic axis keeps its rank check and
  leaves the bounds check to the debug tier a run-time index already sits on, while a range
  slice still folds to constants, which is what makes the `[K]` row above a static type. A
  name no signature declares is an error naming the dimension, not a silently inferred
  extent. Shape parameters are a function's to declare: a shape-generic `struct`, `enum`, or
  `impl` is later work, and a tensor's element type still may not be generic.

## [2.19.1] - 2026-09-10

### Fixed

- `semantic`: **a `for` head over a borrow of a type implementing the iterator protocol is now
  diagnosed by the type checker.** `for v in &c` and `for v in &mut c`, where `c`'s type
  implements `IntoIterator` or `Iterator`, passed type checking and failed later in HIR
  lowering with `malformed expression reached lowering: for-each over non-iterable type`, an
  internal-invariant message carrying no source span. The head resolution peels a reference
  before asking whether the type is iterable (the same peel that auto-derefs a `&T` method
  receiver), so a borrow looked resolvable against an impl that is declared on the owned type,
  and nothing rejected it until lowering, which has no path for that head.

  The protocol is still only reachable through the owned value; what changed is where saying
  so happens. The checker reports `cannot iterate over a value of type &mut Counter ...: the
  `IntoIterator` / `Iterator` protocol is implemented on the owned type, and a borrow of it is
  not a `for` head; iterate the value itself`, with the head's span. Arrays, `Vec`s and
  borrowed slices are matched before this arm is reached and are unaffected: `for x in &xs`
  over an array keeps working exactly as before.

## [2.19.0] - 2026-09-10

### Added

- `codegen`: **tensor slicing and indexing** (§4.4). A tensor index gives one argument per axis,
  and each argument is a position, a range, or the whole axis `..`. An axis given a position is
  dropped from the result and an axis given a range or `..` survives at its new extent, so
  `m[1, 2]` reads an element, `m[0, ..]` and `m[.., 1]` are a row and a column, and
  `m[1..3, 2..5]` / `m[0..=2, 0..=2]` are sub-matrices. This is the first way to read a value
  back out of a tensor: until now a tensor could be built, moved, cloned, and updated in place,
  but only asserted on through its shape.

  A position may be any integer expression, including one only known at run time, so a loop can
  walk a tensor. A range bound must fold to a compile-time constant, because the extent it
  produces is part of the result's type — `t[0..k]` over a `mut k` reports exactly that. A
  constant position outside its axis, a reversed range, and a range past the extent are compile
  errors; a run-time position is bounds-checked on the debug tier, where an array index's check
  already lives.

  A slice is a fresh owned tensor holding a copy, not a view. A tensor owns its buffer and
  releases it through its own DLPack deleter, so two tensors sharing one buffer would be a
  double free; copying also keeps §4.14's contiguous row-major `strides` and zero `byte_offset`
  true of every value. Indexing reads its receiver rather than consuming it, and reads through a
  borrow, so `t[i, j]` on a `&Tensor<T, S>` parameter is how a borrowed weight is inspected.

  The parser tells the two index forms apart with no types at all: a bracket holding one plain
  expression stays the array / `Vec` / `HashMap` index it always was, and a list, a range, or a
  bare `..` becomes the tensor form, because no other indexable type accepts any of the three.
  `xs[0..2]` over an array now reports that and names `.slice(a..b)`.

  Not covered, and tracked elsewhere: writing through an index (`t[i, j] = v`, which §4.4 does
  not specify), and the step and reverse index forms `t[(0..n).step(2)]` / `t[(0..n).rev()]`,
  which wait on `.step(n)` and `.rev()` existing on ranges at all — their own roadmap item.


## [2.18.3] - 2026-09-07

### Fixed

- `codegen`: **a binding declared inside a block no longer outlives that block.** A `val` or
  `mut` in a nested scope overwrote the enclosing binding of the same name and nothing put the
  outer one back on the way out, so every mention of the name after the block resolved to the
  inner binding's slot. An ordinary shadowing program returned the wrong value, and for a type
  that owns heap storage it was worse than wrong: the block had already released the inner
  binding, so pushing to a shadowed `Vec` after its block wrote through a freed buffer.

  Nothing upstream could catch it. The type checker scopes these correctly and rejects the name
  after the block; the leak was only in the backend's name maps, which are flat per function.
  Where both bindings had the same type the emitted IR was well formed, so the LLVM verifier
  passed it too. It was reachable from every block form: a bare block, a block expression, an
  `if` or `else` branch, a `for` or `while` body, and a `match` arm.

  The backend now keeps a stack of name scopes alongside the drop scopes it already kept, and
  the two are pushed and popped together, because they delimit the same `{ }`: a binding whose
  owner is released on the way out of a scope has to stop being resolvable on the way out too.
  Match-arm and `val`-else bindings were already saved and restored this way and are unchanged.


## [2.18.2] - 2026-09-07

### Added

- `docs`: GitHub issue forms and a pull request template. The issue chooser now offers a bug
  report, a language or compiler feature proposal, a claim on a `BUG-NNN` id or an open
  roadmap line, and a documentation problem, and it routes security reports to the private
  advisory form instead of a public issue. Blank issues are off. The PR template carries the
  quality gates, the `CONTEXT.md` and slice-boundary rules, and the DCO sign-off requirement
  that `CONTRIBUTING.md` already spelled out in prose.


## [2.18.1] - 2026-09-07

### Fixed

- `tests`: the tensor compound-assignment tests asserted an abort by comparing the exit code
  against `-1`, which is only what a Unix abort looks like through the harness: the process is
  killed by `SIGABRT`, has no exit code at all, and `run_executable` reports the missing code as
  `-1`. Windows has no signals, so the panic runtime's `abort` arrives as the NTSTATUS exception
  code `0xC000_0409` and the three guard tests failed there while the compiler behaved
  identically on both. They now test the property that actually distinguishes an abort from a
  return on either platform: a negative exit code.


## [2.18.0] - 2026-09-07

### Added

- `codegen`: **in-place compound assignment on tensors** (Phase 2B, §4.3). `w += g`, `w -= g`,
  `w *= g`, `w /= g` and `w %= g` update the buffer a `mut` tensor already owns, element by
  element. Nothing is allocated: the tensor's DLPack handle and its `data` pointer are the same
  values after the statement as before, so a pointer held by an optimizer's state, by the
  runtime, or by a foreign DLPack consumer stays valid across the update. That is the point of
  the operator rather than an optimization of it — the by-value desugaring `w = w - g` builds a
  fresh weight buffer per training step and rebinds the name to it, invalidating both.

  The operand is a tensor of the target's own element type and shape, owned or borrowed.
  `w += g` consumes `g`; `w += &g` reads it, so one gradient serves every iteration of a loop.
  A different shape is a compile error naming both types. The operand is evaluated **first**,
  before the target is borrowed for the update, which is what makes the canonical
  `w -= lr * w.grad()` writable at all: the shared read of the weight finishes before the
  exclusive update begins. The element type must have arithmetic — any integer, `f32`, or
  `f64`; `bool` and the half-precision types are rejected with a new diagnostic, matching the
  scalar contract. Element arithmetic reuses the scalar guards rather than reimplementing them,
  so an overflowing element panics in debug builds and a zero divisor panics in every build.

### Changed

- `parser`: **compound assignment is no longer desugared at parse time.** The operator-trait
  dispatch rule is type-directed — a type implementing the matching `*Assign` trait updates in
  place, everything else becomes `x = x OP rhs` — and the parser has no types, so
  `target OP= rhs` now reaches the frontend as its own AST statement. The type checker and HIR
  lowering re-form the desugar themselves for the types that take it, at the AST level, so a
  user type's operator-trait impl is still reached through `+=`. Scalar and user-type compound
  assignment are unchanged.

## [2.17.2] - 2026-09-07

### Fixed

- **A tensor program now links on Windows** (BUG-023). Every tensor buffer was allocated with C11
  `aligned_alloc`, which Microsoft's UCRT does not implement: their `free` cannot release
  an over-aligned block. The symbol resolved nowhere, so any program constructing a tensor
  failed to link on Windows while every other program linked normally. The over-aligned
  allocator is now chosen per platform, `_aligned_malloc` on Windows (taking the same pair
  of arguments the other way round), and the buffer is released through the allocator that
  produced it, `_aligned_free`, while the handle keeps going back to `free`. Sending an
  over-aligned block to plain `free` corrupts the heap on Windows rather than leaking, so
  the pairing is now asserted on the emitted IR.

- **A failed Windows link reports the driver that actually failed** (BUG-024). clang, lld-link and
  cl.exe are tried in turn; each failure was logged at `debug` level and only the last was
  raised. An unresolved symbol was therefore reported as "ensure Visual Studio is
  installed", the cl.exe fallback's message, hiding the two drivers that had already named
  the real cause. All three diagnoses are now carried in the error.


## [2.17.1] - 2026-09-06

### Fixed

- **An overflowing `const` initializer is now rejected instead of silently wrapping**
  (BUG-022). `const C: u8 = 200u8 + 100u8` folded to `44`, while the same arithmetic in a
  function body aborted on the debug tier. A `const` is evaluated by the compiler, so it
  never reaches the tier that would choose between panicking and wrapping, and no single
  folded value can satisfy both rules at once. Rejecting the initializer is the only answer
  that keeps the tier from being observable in a value:

  ```
  error: constant expression overflows u8: `+` produces a value outside the range of u8
  ```

  Every arithmetic operator moved together, because fixing one alone would recreate the
  asymmetry BUG-021 closed. `+`, `-`, `*`, `/`, `%` and unary `-` are all range-checked
  against the node's own resolved type, and `MIN / -1` and `MIN % -1` are recognised
  against the operand type's minimum, which the range check alone does not catch: the
  remainder is `0`, a value every type holds. Folding still happens in `i128`, so nothing
  in range lost precision before or after.

  Operators with no run-time overflow rule keep their run-time meaning. `&`, `|`, `^`, `~`
  and `<<` truncate to the node's type, which also fixed a second-order defect: `~0u8`
  used to fold to the `i128` value `-1` and only came out as `255` because emission
  truncated it, so `~0u8 - 100u8` computed from the wrong operand. An explicit `as` cast
  still narrows, in a `const` exactly as in a function body.

  `docs/language-reference/types.md` documented the old wrapping behaviour and now
  documents this one. The same paragraph claimed division and modulo were exempt from the
  run-time overflow check, which they are not.

### Changed

- **The type-inference tests no longer shell out to Cargo.** `compiler/neurc/tests/type_inference.rs`
  ran `cargo run -p neurc` from inside a test and read its source from a `tests/` directory
  at the repository root, the only test in the workspace to do either. A test that invokes
  Cargo contends with the build lock of the run that started it and depends on the working
  directory it was launched from. The eight fixtures are now inline sources checked through
  a new `CompileTest::check` helper, which runs the `neurc` binary Cargo already built for
  the test. The root `tests/` directory is gone; every test is now a Cargo target inside
  its own crate.

- **`.cargo/config.toml` names both vcpkg triplets.** The MSVC link search path pointed
  only at `x64-windows-static`, which builds against the static CRT (`/MT`), while Rust's
  `x86_64-pc-windows-msvc` target uses the dynamic CRT (`/MD`) that the documentation
  elsewhere requires. `x64-windows-static-md` is listed first; a directory that does not
  exist is ignored by the linker, so the setting stays free on a machine without vcpkg.
  The installation, troubleshooting and CLI guides name the `-md` triplet to match, and
  state that libxml2 is needed only if a particular LLVM package links against it.

- **Prose across the repository drops the em dash.** Every one of the roughly 2,200
  occurrences outside the two `LICENSE` files was rewritten: source comments in all nine
  slices, the slice `CONTEXT.md` files, the language reference and guides, the root
  documents, the examples, the CI workflow, and this changelog's own history. Each was
  replaced with a period, a comma, a colon or parentheses, never with another dash, and
  the spaced double hyphens that a few entries used the same way went with them. Where
  the character appeared in a user-facing diagnostic string it was rewritten there too,
  so the compiler's own output is consistent with its prose. The `LICENSE` files keep
  theirs, being verbatim legal text.

### Documentation

- `tools/clean_stale_target.py` is listed in `CONTRIBUTING.md` and `AGENTS.md`. It has
  worked since it was added and was mentioned only in this changelog, so nobody looking
  for a way to reclaim the tens of gigabytes Cargo leaves in `target/` would have found it.

- `CONTRIBUTING.md` no longer promises that `docs/BUGS.md` always has entries in it. The
  register lists open defects only, so it is empty whenever every confirmed defect is
  fixed, and it points at the Phase 2 items when it is.


## [2.17.0] - 2026-09-06

### Changed

- **A tensor value is a DLPack handle.** `Tensor<T, S>` now lowers to a pointer to a
  `DLManagedTensorVersioned` (the exchange structure DLPack 1.1 defines), whose `data`
  field addresses the element buffer the tensor owns. The pointer a Neuro program passes
  around is the pointer a foreign consumer such as NumPy or PyTorch reads: there is no wrap
  step waiting at an FFI boundary, and no conversion to get wrong. The versioned structure
  is what new exchanges are meant to use; the unversioned `DLManagedTensor` it replaced is
  deprecated.

  Every field is filled at construction: `version` `{1, 1}`, `manager_ctx` null, `flags` 0
  (the buffer is writable), `device` `{kDLCPU, 0}`, `ndim` the rank, `dtype` from a table
  covering every legal element type (the four signed and four unsigned integer widths,
  `f16`, `f32`, `f64`, `bf16`, and `bool`), with `lanes` 1, `byte_offset` 0, and `shape` /
  `strides` pointing at private constants shared by every value of that tensor type.
  Strides count elements rather than bytes, as DLPack specifies. A rank-0 tensor has no
  axis to describe, so both pointers are null, which is DLPack's own spelling for a scalar.

- **Tensor buffers are allocated at DLPack's 64-byte alignment**, through `aligned_alloc`
  rather than `malloc`, which guarantees only `max_align_t`. The allocation is rounded up
  to the alignment; only the unpadded element run is ever copied. The structure and the
  buffer are two allocations rather than one fused block, because fusing needs the
  structure's size rounded up to 64 as an IR constant expression and LLVM 20 has been
  withdrawing constant-expression arithmetic: the element buffer's size is computable in
  Rust, the structure's is not.

- **Release runs through the handle's own `deleter`.** A tensor leaving scope loads the
  field and calls it rather than calling `free` directly, so the release a scope exit
  performs is provably the release a foreign owner of the handle performs; there is no
  second, private free path for a consumer to race with. The single emitted
  `__neuro_dlpack_deleter` frees the element buffer and then the structure, in that order.

  What did NOT change: the drop machinery itself. A tensor binding and a by-value tensor
  parameter still register `DropTarget::TensorBuffer`, every existing move site still
  clears the flag, and a tensor held in a struct field is still not freed when the struct
  goes out of scope, one gap shared with collection fields, not a tensor-specific one.

  Why this lands here rather than later: in-place compound assignment, the next tensor
  item, promises that a handle held by an optimizer or a Python consumer survives
  `w -= lr * w.grad()`. The handle is now the value, so it does by construction. The pool
  allocator registers a tensor's handle on construction and batches release per device;
  both the handle and the `device` field now exist to register and to group by. Dynamic
  shapes swap the shape and stride constants for a per-value vector without touching the
  layout, since both are already pointer fields, and the Python export hands the pointer
  straight out.


## [2.16.3] - 2026-09-06

### Added

- **Brand assets.** `assets/icon.svg` is the project mark: an N whose diagonal is a weighted
  edge: it tapers from thin at the input node to thick at the output, the two nodes carry
  activation halos, and the free stem ends are terminals, so the letter reads as a small
  directed network rather than a glyph. `assets/icon-light.svg` is the same mark for light
  backgrounds, with the deepest node darkened to hold contrast on white. Raster exports and a
  multi-size `favicon.ico` are in `assets/logo/`.

- **GitHub social preview cards** at `assets/social-preview.png` and
  `assets/social-preview-light.png` (1280x640), with their `.svg` sources next to them. The
  mark and wordmark sit over a node-and-edge field kept out of the centre so nothing collides
  with the lockup. Upload one under Settings -> General -> Social preview.

  The `.svg` sources set type in Fira Sans and fall back to DejaVu Sans; re-rendering them
  without either installed will shift the metrics. Regenerate the PNGs with
  `rsvg-convert -w 1280 -h 640 -o <name>.png <name>.svg`.


## [2.16.2] - 2026-09-06

### Changed

- **`logos` 0.14 -> 0.16, taking the rewritten matcher.** 0.16 replaced the matching engine to
  get exact regex semantics and fix long-standing backtracking bugs, which is precisely the
  machinery the lexer's eight `priority` annotations and its longest-match tie-breaks are
  written against: `<<` over `<`, `+=` over `+` then `=`, `??` over two `?`, `42i64` and
  `1.5f32` as one token rather than a literal plus an identifier, `'a'` a char where `'a` is a
  lifetime, `"""` over the two-quote empty string, and every keyword outranking the identifier
  pattern it shadows. All of them resolve unchanged: a token-stream dump over the full example
  corpus plus a stress corpus built to separate exactly those pairs is byte-identical before
  and after, across 34,440 tokens.

  One source change was required. The new matcher rejects unbounded greedy repetition over a
  dot-equivalent class, which the line-comment rule `//[^\n]*` trips. That class excludes `\n`,
  so the run is bounded by the line rather than the file, and the rule now carries
  `allow_greedy = true` to say so. Nothing else in the lexer moved, and no public API changed.

  The perf regression the 0.16 notes warn about does not appear on this grammar: over four
  release runs each on a 9.8 MiB corpus, 0.14 averaged 234.4 MiB/s and 0.16 averaged
  234.5 MiB/s.

  Also recorded, because it is the obvious thing to reach for and it does not work: 0.16
  parses a lazy `*?` instead of rejecting it, but still matches greedily. The hand-written
  scanners for triple-quoted strings and nested block comments remain necessary.


## [2.16.1] - 2026-09-06

### Changed

- **Dependencies refreshed to their latest compatible releases, and `inkwell` moved to
  0.10.0.** The lockfile refresh is semver-compatible throughout (`thiserror`, `anyhow`,
  `serde`, `serde_json`, `toml`, `clap`, `log`, and the `llvm-sys` 201.x binding), so no
  manifest requirement moved for those. The `inkwell` bump is the one deliberate change: it
  drops the pre-LLVM-12 releases and replaces the crate's internal raw pointers with
  `NonNull`, neither of which reaches the safe wrapper API the backend is written against.
  LLVM 20 stays the target through the unchanged `llvm20-1` feature. Keeping current here is
  what leaves a future LLVM 22 move a feature-flag change rather than a crate migration.

  `logos` and `melior` were deliberately left where they are. `logos` 0.16 rewrote the
  matcher for exact regex semantics, which is precisely what the lexer's explicit
  `priority` annotations and longest-match tie-breaks depend on, so that upgrade belongs in
  its own change with the lexer suite as its gate. `melior` 0.26+ requires MLIR 21/22 and
  would drag the whole toolchain off LLVM 20.


## [2.16.0] - 2026-09-06

### Changed

- **A tensor's buffer moved out of line: the value is now an owning pointer to a heap
  allocation rather than a first-class LLVM aggregate.** A tensor is specified to *own* its
  underlying buffer and to keep that buffer's address stable across an in-place update.
  Neither is expressible for an SSA value, which has no address at all, so both the DLPack
  descriptor's `data` pointer and the in-place compound-assignment guarantee were unbuildable
  on the old representation. Construction allocates, `.clone()` allocates a second buffer and
  `memcpy`s into it, a binding releases its buffer when its scope ends, and every move site
  (binding, call argument, `return`, struct-field store, `.to(device)`) hands the buffer on
  under the drop flag rather than duplicating it. A constant fill or literal still lands in
  `.rodata` and reaches the buffer as one `memcpy`, so a `zeros()` of any size costs one call
  rather than an instruction per element.

  No syntax changed and no program's meaning changed. What changed is that tensors of any
  size now compile.

### Fixed

- **BUG-018: a tensor of more than 32768 elements can now be compiled at `-O 0`.** Copying a
  first-class aggregate is a whole-buffer `load`/`store` pair that only `-O 1`'s SROA rewrites
  into a `memcpy`; at `-O 0` nothing did, and SelectionDAG crashed legalizing the monolithic
  value somewhere above 50k elements, so the backend capped a tensor's size there and reported
  the limit. The cap was a symptom of the representation and is deleted with it. There is no
  size limit at any optimization level. Returning a large tensor by value was the half that no
  shortcut reached: running the middle-end `sroa` pass at `-O 0` had let one be built and
  cloned inside a single function, but a value still had to cross the call boundary whole. It
  no longer does; what crosses is the pointer. `examples/showcase/model_shapes.nr` now builds a
  100352-parameter weight matrix in one function and returns it to another.


## [2.15.2] - 2026-09-05

### Fixed

- **Unary `-` now obeys the integer overflow rule, so every spelling of a negation agrees.**
  A negation was emitted as a bare wrapping instruction while the subtraction it is equivalent
  to went through the overflow guard, so one quantity had two answers depending on how it was
  written: `val x: u8 = -1` compiled and produced `255`, and so did `-y` on a `u8` variable and
  `-ONE` over a `const`, while the identical `0u8 - 1u8` aborted on the debug tier. The same
  gap hid a defect on the signed side that nothing reported: `-a` where `a` held `i32::MIN`
  wrapped silently at `-O 0`, while `a - 1` at the same value panicked. Integer negation is
  `0 - x` and now lowers through the same guard, so it panics on the debug tier and wraps in
  release exactly where the subtraction does. A negation written directly over a literal stays
  a compile-time constant and is materialized rather than computed: it has already been
  range-checked, and computing it would overflow at precisely the most negative value that
  literals are able to spell.
- **A negative literal written for an unsigned type is rejected instead of wrapping.** A
  literal is checked against the value it denotes, and `-1` denotes `-1` however small its
  magnitude, so `val x: u8 = -1` is now a compile error rather than a silent `255`. The
  diagnostic names the type's signedness and the spelling that does produce the wrap
  (`0u8.wrapping_sub(1u8)`). `val x: u8 = -0` still compiles, since `-0` denotes zero, and an
  out-of-range negation for a *signed* type is unchanged: `val x: i8 = -200` remains an
  ordinary range error, not a signedness one.

  This turns programs that compiled before into compile errors. Both halves are spec
  conformance rather than a new rule: a literal that does not fit its type has always been an
  error, and debug-build integer overflow has always been a panic; neither carried an
  exception for unary minus.

## [2.15.1] - 2026-09-05

### Fixed

- **An out-of-range float-to-integer cast no longer produces an arbitrary value.** `as`
  from a float to an integer lowered to LLVM's `fptosi` / `fptoui`, which are defined only
  when the truncated value fits the target and yield `poison` otherwise. Poison is not a
  wrong number but the absence of one, so the program's output stopped being a function of
  its source: `1e300 as i32` printed `-2147483648` at `-O 0` and, at `-O 3`, the enclosing
  `println` disappeared and printed nothing at all; a NaN cast printed stack garbage; and
  the constant folder computed a third answer again for the same expression written as a
  `const`. The cast now lowers to `llvm.fptosi.sat` / `llvm.fptoui.sat`, which are total:
  an in-range value still truncates toward zero, an out-of-range one clamps to the target
  type's bound, and NaN maps to zero. The constant folder computes the same function,
  so a folded cast and a run-time one agree at every optimization level.
- **The most negative value of every signed integer type can now be written as a literal.**
  `val b: i32 = -2147483648` was rejected as out of range, because a negation is an
  operator over a literal rather than part of it and the checker range-checked the positive
  magnitude, which is one past the type's maximum. `i64` and `u64` failed a stage earlier
  still: the lexer carried every integer literal in an `i64`, so `-9223372036854775808i64`
  and `18446744073709551615u64` were not tokenizable at all. Integer tokens now carry an
  unsigned magnitude, `Literal::Integer` carries an `i128` (the narrowest type that spans
  every integer the language can spell), and a negation directly over an integer literal
  is range-checked against the negated value. Values one step outside a type are still
  rejected, in both directions and in every literal base.

### Changed

- Four sign guards in the parser (tuple index, array length, and two const-generic
  argument sites) are gone as unreachable code. No integer regex admits a sign, so an
  integer token never carried a negative value and the guards could never fire; making the
  token's payload unsigned only exposed that.


## [2.15.0] - 2026-09-05

### Added

- **Tensor ownership and move semantics (Phase 2B, §4.1).** A tensor already moved rather
  than copied; what it lacked was any way to opt out of that or to say where its buffer
  should live. Both now exist.
  - `tensor.clone()` yields an independent tensor of the same type and leaves the receiver
    usable. It auto-derefs a borrow, so `t.clone()` on a `&Tensor<T, S>` hands back an
    *owned* tensor: the copy path for a tensor someone else holds. Until now the
    use-after-move diagnostic advised a `.clone()` that tensors did not have.
  - `tensor.to(device)` consumes the tensor and returns it on the requested device. Its
    argument is `Device`, a new prelude enum (`CPU`, `GPU(i32)`). Calling it on a
    `&Tensor<T, S>` is rejected: a borrow cannot be consumed.
  - The host is the only device this compiler lowers to, so `.to(Device::CPU)` is the move
    itself and copies nothing. A transfer to any other device aborts at run time with a
    diagnostic rather than silently leaving the buffer on the host: the device is an
    ordinary runtime value, so that is where the mismatch can be caught.

### Note

- BUG-018 (a tensor over 32768 elements cannot be compiled at `-O 0`) stays open. Its fix
  sketch attributed the underlying representation change (an owning heap or arena buffer,
  `llvm.memcpy` copies, a drop with move-out suppression, and `sret` returns) jointly to
  this item and the pool allocator. That work is about how a tensor buffer is *stored*, not
  about who owns it, and none of it shipped here; `docs/BUGS.md` now attributes it to the
  pool-allocator item alone.


## [2.14.1] - 2026-09-05

### Fixed

- **Integer `/` and `%` no longer compile to undefined behaviour.** A zero divisor and
  `MIN / -1` are both undefined for LLVM's division instructions, and neither was guarded.
  Both builds went wrong quietly, in different ways. At `-O 0` the process died of
  `SIGFPE` with nothing printed. At `-O 1` and above the optimizer treated the operation
  as unreachable, folded the surrounding code around a poison value, and the program
  printed a garbage answer and carried on: `10 / 0` reported `93935416918016` and exited
  `0`.

  A zero divisor now panics in every build:

  ```
  panic: division by zero at program.nr:4:13
  panic: remainder by zero at program.nr:4:13
  ```

  Unlike overflow it has no two's-complement answer to wrap to, so a release build has
  nothing to do instead of checking. The guard folds away wherever the divisor is a
  constant or its range is known, and where it survives it is a never-taken branch in
  front of an instruction that already costs tens of cycles.

  `MIN / -1` is an integer overflow and follows the same rule the other arithmetic
  operators do: a panic in debug builds, the two's-complement wrap in release.
  `i32::MIN / -1` is `i32::MIN` and `i32::MIN % -1` is `0`, produced by dividing by `1`
  so that `-1` never reaches the instruction.

- **A debug-build integer overflow now says what failed and where.** `+` / `-` / `*`
  overflow at `-O 0` executed a bare `llvm.trap`. That reaches the programmer as
  `Illegal instruction (core dumped)`, naming neither the operation nor its line, and it
  was the only panic in the language that printed nothing. It now reports through the
  same outlined machinery every other guard uses:

  ```
  panic: integer overflow at program.nr:5:13
  ```

  Buffered standard output is drained ahead of it, as it already was for every other
  panic, so the output that led up to the overflow survives. With the trap gone, the
  language stops in exactly two ways: `main` returns, or the panic runtime aborts.

### Changed

- **Integer interpolation holes render about 3.7x faster.** A hole called `snprintf`
  twice: once against `(NULL, 0)` to measure the result, once to produce it. That is two
  traversals of a printf format string and two variadic calls to turn an integer into at
  most twenty digits. Integers now go through a digit loop emitted once per radix, with
  the radix a compile-time constant so instruction selection turns the division into a
  multiply-and-shift. The `print_lines` benchmark went from 36.4 ms to 9.8 ms, which is
  ahead of the `printf` loop it is measured against.

- **Float interpolation holes render about 2x faster.** The probe call is gone there too.
  `snprintf` renders once into a stack buffer sized for the widest conversion the format
  mini-language admits, and its return value is the length. A render that does not fit
  falls back to allocating what `snprintf` asked for and rendering again, so correctness
  does not depend on that size being right. The new `format_floats` benchmark went from
  217.5 ms to 109.8 ms.

  Rendered output is byte-identical to what the `snprintf` path produced, at every
  optimization level, for every conversion, width, sign flag and precision the format
  mini-language admits.

### Added

- **Two benchmarks.** `format_floats` covers the float-to-text path a training loop
  exercises every time it reports a loss, which `print_lines` (integer holes) did not
  reach. `int_divide` covers guarded `/` and `%` with a divisor no range analysis can pin
  down: the worst case for the new division guards, and the one place this release costs
  rather than saves: about a tenth of that loop.

- **`docs/BUGS.md`: BUG-019 and BUG-020**, both found by this pass and both reported
  rather than fixed, because each needs a decision before it needs a patch. BUG-019: the
  most negative value of every signed type has no literal spelling (`val x: i32 =
  -2147483648` is rejected), and `i64` / `u64` fail one stage earlier in the lexer.
  BUG-020: an out-of-range float-to-integer cast yields poison, so its value depends on
  the optimization level rather than on the program.

## [2.14.0] - 2026-09-05

### Added

- **Tensor values: literal coercion and the construction helpers (Phase 2B).** Tensors
  stop being type-level. A nested array literal becomes a `Tensor<T, [d0, ...]>` wherever
  an explicit tensor annotation is in scope, and six constructors build one where no
  annotation reaches:

  ```neuro
  val m: Tensor<f32, [2, 3]> = [
      [1.0, 2.0, 3.0],
      [4.0, 5.0, 6.0]
  ]

  val zeros = Tensor::<f32, [3, 3]>::zeros()
  val ones  = Tensor::<f32, [3, 3]>::ones()
  val eye   = Tensor::<f32, [4, 4]>::identity()
  val w     = Tensor::<f32, [128, 64]>::random_normal(mean: 0.0f32, std: 0.02f32)
  val v     = Tensor::<f32, [3]>::from([1.0, 2.0, 3.0])
  val loss: Tensor<f32, []> = Tensor::scalar(0.5)
  ```

  The annotation supplies the element type *and* every extent, and it types the literal's
  leaves: `1.0` under a `Tensor<f32, ...>` annotation is an `f32` literal, not an `f64`
  one being narrowed: the same rule `val x: f32 = 0.01` follows. A value that already has
  a type is not converted for the annotation's benefit. With no annotation in scope,
  `[1.0, 2.0, 3.0]` is still a plain `[f64; 3]`.

  A nested literal must be rectangular and as deep as the shape is long; a ragged literal,
  a wrong extent, and a shallow literal are separate diagnostics naming both shapes. A
  rank-0 tensor has no array-literal form and says so, pointing at `Tensor::scalar(value)`.
  `identity()` applies only to a square rank-2 shape, `random_normal` draws only into
  `f32` / `f64`, and a constructor written where nothing supplies its type asks for an
  annotation or a turbofish rather than guessing.

- **A runtime representation for tensors.** `Tensor<T, [d0, ...]>` maps to a flat,
  row-major `[d0*d1*... x T]` LLVM aggregate, passed and returned by value like `[T; N]`.
  A statically shaped tensor carries its whole shape in its type, so the value is exactly
  its buffer; the rank-0 tensor is a one-element buffer, the empty product. Tensors are
  not `Copy`, so building one and storing it *moves* it. A fill, an identity matrix, and a
  constant literal fold to an LLVM constant in `.rodata`; only `random_normal` costs
  anything at run time: a counted loop over an `xorshift64` + Box–Muller generator
  emitted once per module and seeded from a fixed constant, so a compiled program draws
  the same weights on every run.

### Changed

- **The Unix link passes `-lm`.** `Tensor::random_normal` emits `log` and `cos`, and the C
  math library is a separate archive on the older glibc still in wide use. It is a no-op
  where the platform has folded libm into libc.

### Known limitation

- A tensor is a first-class LLVM value, so copying one is a whole-buffer `load` and
  `store`. `-O 1` and above rewrite that into a `memcpy` and any size works; `-O 0` (the
  default) cannot, so a tensor of more than 32768 elements is **rejected there** with a
  diagnostic naming the limit and the `-O 1` workaround, rather than crashing the backend.
  Filed as `BUG-018`; it goes away when a tensor's buffer stops being a value.

### Notes

- A tensor still cannot be **read back**. Indexing and slicing, tensor arithmetic and the
  `@` operator, in-place compound assignment, `.t()` / `.reshape()` / `.clone()` /
  `.to(device)`, and the reductions are the remaining 2B items. The MLIR path has no
  tensor mapping either: that is 2C.


## [2.13.0] - 2026-09-04

### Added

- **Static tensor type syntax `Tensor<T, [d0, ...]>` (Phase 2B).** The first tensor
  construct in the language, and a **type-level** one: the annotation parses, resolves,
  and type-checks anywhere a type may be written (`val` bindings, parameters, return
  types, struct fields, and type aliases) for rank 0 (`Tensor<f32, []>`) through
  rank-N. Rank and every extent are part of the type, so `Tensor<f32, [2, 2]>` and
  `Tensor<f32, [3, 3]>` are distinct and a mismatch is reported with both spelled out.
  A tensor owns its buffer, so it is not `Copy`: passing one moves it, and passing it
  twice is a use-after-move. The element type is restricted to a fixed-width scalar:
  any integer, `f16` / `bf16` / `f32` / `f64`, or `bool`.

  `Tensor` remains a prelude *name* rather than a keyword: the parser claims it only
  once a bracketed shape appears, so a module declaring its own generic `Tensor<T>`
  still shadows it. That also lets `Box<[T; N]>` keep parsing as an array type argument:
  a shape is recognised by the token after `[`, which for a type can never be an
  integer or a closing bracket.

  **Not yet:** there is no way to construct a tensor value. Literals, the
  `Tensor::<T, [...]>::zeros()` family, arithmetic, slicing, and reductions are all
  later 2B items. A program that annotates a tensor passes `neurc check` but cannot be
  compiled to a binary; the backend reports that a tensor has no runtime representation
  yet. Symbolic extents, named dimensions, and dynamic `?` axes are parse errors until
  their own roadmap items land.


## [2.12.5] - 2026-09-04

### Added

- **`tools/clean_stale_target.py` garbage-collects stale Cargo artifacts.** Cargo never
  removes the output of previous builds: every code change mints a new metadata hash and
  leaves the old `deps/<crate>-<hash>.*` files behind forever. Because a test binary here
  statically links LLVM, a few months of iteration had grown `target/` past 100 GB across
  tens of thousands of dead files. The script groups files into `<crate>-<hash>` build
  units, keeps the newest per crate, and deletes the rest together with their matching
  `.fingerprint/` and `build/` entries. Deleting a live artifact is not a hazard: Cargo
  rebuilds whatever is missing.


## [2.12.4] - 2026-09-04

### Fixed

- **A `match` on an unmatchable type no longer emits a second, self-contradicting error.**
  `match` accepts enums, integers, `char` and `bool`; anything else is rejected once at the
  scrutinee. The arms were then still checked against the scrutinee's real type, so a `string`
  scrutinee with string-literal arms also produced "this pattern matches a `string` but the
  value being matched has type string": a mismatch report between a type and itself. The arms
  now see `Unknown`, which every pattern accepts, leaving only the one accurate diagnostic.

### Documentation

- **`docs/guides/troubleshooting.md` covers building the opt-in `mlir` feature.** Two gaps sink
  it on a stock toolchain: most distro LLVM 20 packages ship no MLIR at all, and a libclang
  newer than 20 misparses LLVM 20's `DEFINE_C_API_STRUCT`, failing the build with a
  `0_usize - 8_usize` const-eval underflow rather than anything that names the cause. Both are
  now written down with the prefixes to set.

## [2.12.3] - 2026-09-04

### Fixed

- **Documentation corrected against the compiler where the two had drifted.** An audit pass
  found five claims in `docs/` that the compiler contradicts. `troubleshooting.md` listed named
  arguments as unimplemented, though they have shipped and `examples/basics/named_arguments.nr`
  compiles; it also gave the string method set without the codepoint APIs. `types.md` still
  carried a "Remaining Phase 1 work" entry for the growable `String` buffer that shipped in
  v1.80.0, while listing the same feature as landed twelve lines above it. `operators.md` said a
  concatenated heap string is never freed "until `Drop` lands (1C)": 1C landed, and the buffer
  is freed wherever ownership is provable. `docs/README.md` pointed contributors at Phase 1
  priorities. A stale `(Phase 1)` label on a binary-size answer is gone too.

- **`project-config`'s `CONTEXT.md` no longer claims a consumer it does not have.** It stated
  the crate is "read by `neurc` at startup to discover workspace settings". Nothing in the
  workspace depends on it and no Rust file outside it names `project_config`; `neurc` takes its
  input from the command line and never looks for a `neuro.toml`. The file now says so, and says
  what shape the crate is reserving.

- **The one allowlisted cross-slice dependency is documented where the rule is stated.**
  `AGENTS.md` gave `@architect` the no-cross-slice rule with no exceptions, while
  `syntax-parsing` depends on `lexical-analysis` by design, recorded in that slice's
  `CONTEXT.md` and allowlisted by name in the architecture test. Stating the rule without its
  single exception invites either a spurious violation report or a second exception added
  without touching the test that gates them.

- **A comment in the type checker named the wrong phase for tensors.** The `Type::Tensor`
  rejection arm read "Phase 3, not supported in Phase 1"; tensors are Phase 2B and Phase 1 is
  closed.


## [2.12.2] - 2026-09-04

### Fixed

- **A block string no longer keeps the newline before its closing delimiter.** The
  specification says both newlines that touch a delimiter are punctuation (the one right
  after the opening `"""` and the one separating the last content line from the closing
  line), so a block is its content lines "with no leading or trailing blank". Only the
  first was dropped, and every block string in the language was one byte long. The value
  of a block written on one content line is now that line and nothing else.

  The rule was settled in favour of the specification rather than the implementation
  because the two are not symmetric: under the old behaviour a value *without* a trailing
  newline could not be written at all short of slicing the result, whereas under the
  specified rule a trailing newline is still written by leaving a blank line before the
  closing delimiter: that blank line's own terminator becomes the surviving one. The
  dedent rule already came from the same design, which strips against the closing
  delimiter's column.

  One example and two showcase programs assembled documents by leaning on the retained
  newline and now write the separator themselves; `showcase/config_manifest.nr` prints the
  same document and returns 80 rather than 81.

- **`\}` is no longer flagged as an unknown escape by the editor grammar.** The TextMate
  grammar's escape set was not updated when the string decoder gained the `\}` escape, so
  a correctly written literal closing brace was coloured as an illegal escape. The other
  half of the same rule is now carried too: a bare `}` outside an interpolation hole is a
  lex error, and reads as one in the editor rather than as string text.


## [2.12.1] - 2026-09-04

### Fixed

- **`break` / `continue` inside a closure body no longer escapes the loop check.** A
  closure written inside a loop inherited that loop as a `break` target, so
  `for i in 0..3 { val f = || -> i32 { break } }` type-checked and then aborted in code
  generation with an internal compiler error. A closure body is a separate control-flow
  body (the checker already redirects `return` to it for exactly that reason), so the
  enclosing loops are now hidden while the body is checked and restored afterwards. The
  program is rejected with `'break' used outside of a loop`, and a loop written *inside*
  the closure still accepts its own `break`.

- **A literal closing brace in a string is writable, and a stray one is caught.** The
  interpolation escape table implemented `\{` but not `\}`, and took an unescaped `}`
  outside a hole as literal text. Both halves of the specified rule now hold: `\}` decodes
  to `}`, and an unescaped `}` outside a hole is `LexError::UnescapedClosingBrace`, which
  is what catches a `{` that went missing instead of rendering the rest of the intended
  hole as content. The rule reaches block strings too, since they share the content
  decoder. Four example programs wrote `\{ … }` and now write `\{ … \}`; their rendered
  output is byte-for-byte unchanged.

- **Two diagnostics no longer suggest a fix the compiler rejects.** Using a function as a
  value suggested wrapping it as `|x| f(x)`, which fails on the same checker's rule that a
  closure parameter needs a type annotation; it now shows the annotated form. A field that
  blocks `@derive(Debug)` / `@derive(PartialEq)` was always told to derive the trait "too",
  which is impossible when the field is an array, a collection, or a reference: the
  remedy is now offered only when the offending field is itself a struct.


## [2.12.0] - 2026-09-04

### Added

- **`@derive(Debug)` and `@derive(PartialEq)`, and every `@derive` argument is now
  validated.** `@derive(Debug)` gives a struct its `{p:?}` rendering (the struct's name
  followed by each field in declaration order, `Point { x: 1, y: 2 }`), recursing into a
  nested struct and quoting a `string` or `char` field; a field-less struct renders as its
  bare name, and a monomorphized generic instance renders under the name the programmer
  wrote rather than its mangled key. `@derive(PartialEq)` gives a struct field-wise `==`
  and `!=`, recursing the same way and comparing through a borrow. Both are generated
  inline over the fields rather than through a method, which is what lets them work on a
  struct that does not derive `Copy`: the operator-trait `impl` route requires a `Copy`
  receiver, and the specification's own example derives `PartialEq` without one.

  Every name in a `@derive` list is now checked. The derivable-and-implemented set is
  `Copy`, `Clone`, `Debug`, `PartialEq`; `Hashable` is specified but not generated yet and
  says so, and anything else is rejected outright. Previously an unrecognized argument
  (`Debug`, `PartialEq`, and `Bogus` alike) was silently ignored, so a program could
  compile against behavior it did not have.

### Changed

- **A struct in an interpolation hole gets its own diagnostic.** A struct has no display
  form, so `"{p}"` is an error even with `@derive(Debug)`: write `"{p:?}"`. The message
  distinguishes a missing derive from a missing specifier, because the general
  "interpolation renders integers, floats, `bool`, `char`, and `string`" list answers
  neither question for a struct.
- **A field a derive cannot reach is a diagnostic naming the field.** Both derives are
  emitted straight over the fields, so each field must itself be renderable / comparable
  by the same rules: a scalar, `string`, `char`, `bool`, or another struct carrying the
  same derive. A nested struct with a hand-written `impl PartialEq` does not qualify: the
  generated comparison calls nothing. For the same reason, deriving `PartialEq` *and*
  declaring `impl PartialEq for` the same struct is rejected rather than silently letting
  the `impl` outrank the derive.
- **`HirStruct` carries the name its struct was written under.** A monomorphized generic
  instance is keyed by a mangled name and its template is never emitted, so the backend
  cannot recover the source spelling; the derived debug rendering needs it.

### Known limitations

- A derived `PartialEq` does not satisfy the `impl PartialEq` a `HashMap` / `BTreeMap`
  struct key requires. A collection key calls the trait method, and a derive provides
  none: such a key still needs the hand-written `impl`.

This completes sub-phase **2A: Standard I/O & Spec Stragglers**. Sub-phase 2B (Tensor
Core) is next.

## [2.11.1] - 2026-09-04

### Changed

- **Terminal demo re-recorded against the current compiler.** The recorded session had
  the program's whole result riding in the process exit code, so the demo padded it with
  an `echo "exit=$?"` and a `time` run to have something to show. `perceptron` now prints
  its per-input forward pass and the summed output itself, so the tape drops both filler
  commands and records the three real steps (check, compile, run) with the window sized
  to the output it actually produces.


## [2.11.0] - 2026-09-03

### Added

- **Codepoint iterators: `.chars()` and `.char_indices()`.** A `string` is UTF-8, and every
  API on it counted bytes: `.len()` is a byte length and `.slice(range)` takes byte offsets.
  Walking text one character at a time had no answer at all short of `.char_slice(i..i+1)`
  per character, which rescans from the start on every step. `.chars()` now hands out an
  iterator over Unicode scalar values whose every step is O(1): it decodes the code point
  standing at its byte offset and advances by that code point's own width, so no part of the
  text is read twice.

  ```neuro
  val text = "héllo"

  for c in text.chars() {
      println("{c}")                      // 5 scalars, though text.len() is 6 bytes
  }

  for (position, c) in text.chars().enumerate() { }   // position counts code points
  ```

  It is an ordinary iterator from the prelude, not a special form: `.enumerate()` numbers
  the scalars, `.map(f)` / `.filter(p)` decorate them, and the iterator itself is a value
  that can be held and stepped by hand. `walk.next()` answers `Option<char>`. The receiver
  is borrowed rather than consumed, so the text stays usable, and a `&string` walks exactly
  as an owned `string` does.

- **`for (offset, c) in text.char_indices()`** binds the **byte offset** of each scalar
  beside it. Those are the offsets `.slice(range)` takes, which is the pairing the method
  exists for: find a position by reading characters, then cut by bytes.

  ```neuro
  mut cut: u64 = 0
  for (offset, c) in "aé漢".char_indices() {
      if c == '漢' { cut = offset }       // 3: 'a' is one byte, 'é' two
  }
  ```

  An offset always names the code point its own step yields, never the one after it, and a
  `continue` cannot knock the two out of step. Unlike `.chars()`, `.char_indices()` is a
  `for`-head form rather than a method: it binds a pair, and a pair cannot travel through
  `Iterator::next`, whose `Option` payload is restricted to scalar primitives in this phase.
  So it appears only in a `for` head, binds a pair there, and takes no `.enumerate()` and no
  adapters. It already carries a position of its own. Reach for `.chars()` when a chain is
  what you want.

### Fixed

- A program that declared its own `Option` dropped the prelude's, which had always been the
  rule, but nothing in the prelude used to depend on another prelude declaration, and now
  `Chars` does. Shadowing a prelude name now also withdraws the prelude declarations written
  against it, along with any `impl` block extending a type the program displaced, instead of
  leaving them to be compiled against a replacement they were never written for.


## [2.10.0] - 2026-09-03

### Added

- **`.map(f)` and `.filter(p)` adapters on a `for` head.** The iteration protocol landed in
  2.9.0 with composable adapter *types*, but building one still meant declaring a struct and
  an `impl Iterator` for it. A head may now end in a chain of `.map(f)` / `.filter(p)` calls
  instead: `.map` replaces each element with `f(element)`, `.filter` drops each element its
  predicate rejects, and the chain runs left to right to any depth, pulling one element
  through the whole thing at a time with nothing in between materialized.

  ```neuro
  for value in [1, 2, 3, 4, 5]
      .map(|x: i32| -> i32 { x * x })
      .filter(|x: i32| -> bool { x > 4 }) {
      println("{value}")        // 9, 16, 25
  }
  ```

  They apply to every head shape: a range (parenthesised, since `..` binds looser than a
  call), a fixed-size array, a `Vec<T>`, a borrowed slice, and any type implementing
  `IntoIterator` or `Iterator`, because they are part of the head's grammar rather than
  methods resolved against a receiver, exactly as `.enumerate()` has always been. That is
  what reaches the arrays and ranges the specification's own examples use: neither is an
  `Iterator` impl, so neither has a method to call.

  `.map` may change the element type, so the loop binding is whatever the function returns.
  The function is an ordinary expression of function type, evaluated once *before* the loop:
  it cannot name the binding it feeds, and a closure binding used by a head is still usable
  afterwards. `.enumerate()` stays outermost and now counts what the chain **yielded**, so a
  filtered head's positions stay dense. A `.filter` predicate that does not answer `bool`, a
  `.map` that returns `void`, a function that does not accept the element type, and an
  adapter without exactly one argument are each rejected where the head is written.

  An adapter chain is a head form, not a value: `val m = xs.map(f)` does not resolve. Write
  the adapter type for a pipeline that has to be stored or returned.

## [2.9.0] - 2026-09-03

### Added

- **The `IntoIterator` / `Iterator` iteration protocol.** `for` worked over ranges, arrays,
  `Vec`s, and slices and over nothing else, so a type of your own could not be iterated at
  all. `for x in e` is now defined as the spec states it: call `e.into_iter()` once, then
  `.next()` until it answers `None`, binding each `Some` payload to the loop variable. The two
  traits it dispatches against ship in the prelude, so a type stands in a `for` head after one
  `impl Iterator for MyCursor { type Item = i32; func next(&mut self) -> Option<i32> { … } }`
  and nothing else, no import, and no second impl: a type implementing `Iterator` is its own
  iterator. Implement `IntoIterator` when the container and the cursor are different types,
  which is what lets a container be walked more than once.

  Adapters compose. An iterator that wraps another one (a transform, a filter that pulls
  several elements per step) is an iterator itself, so it stands in a `for` head exactly like
  the source it wraps, and several stack over one source with nothing between them
  materialized. The `Iterator<Item = T>` bound added in 2.8.0 is what types the wrapped
  `self.inner.next()` call.

  The built-in heads are unchanged: a range, an array, a `Vec<T>`, and a `&[T]` still compile
  to counted loops, which is a lowering choice rather than a difference in meaning, and their
  generated code is byte-for-byte what it was. `break`, `continue`, labels, and `.enumerate()`
  all work on a protocol head, the last counting the loop's own steps. A head implementing
  neither trait now says so: the diagnostic names the protocol instead of reporting that the
  value cannot be indexed.

  Not shipped: adapter *methods* on an arbitrary iterator (`.map(f)`, `.filter(p)`). The
  adapter types are writable and compose today; a method usable on any iterator needs a
  return type naming a wrapper over `Self`, which is not yet expressible.

### Fixed

- A method could not be called on a struct field: `self.inner.next()`, the shape every
  iterator adapter has, type-checked and then aborted code generation with "chained field
  access is not yet supported". A receiver reached through a field is now addressed by
  indexing into its parent's storage, so a `&mut self` method called that way writes through
  to the field rather than mutating a discarded copy.


## [2.8.0] - 2026-09-02

### Added

- **`Trait<Assoc = T>` bounds.** A trait could declare an associated type, but a bound could
  not say what it was: `T: Channel` erases the implementor, and with it the only thing that
  answers `Self::Sample`, so a generic body could not call a method whose signature names
  one. A bound now constrains it: `func scaled<T: Channel<Sample = i32>>(source: &T)` types
  `source.sample()` as `i32`, including where the associated type sits nested inside another
  type. The constraint is written in every place a bound is: the parameter list, a `where`
  clause, argument-position `impl Channel<Sample = i32>`, and return position, where it
  states what the caller gets.

  The constraint is checked, not assumed. Passing a `Channel` implementor whose
  `type Sample = f64` to a `Sample = i32` bound is an error naming both types, and a bound may
  only constrain an associated type its trait declares. A type parameter passed through from
  an enclosing generic has no impl to read, so its own bound has to answer for it.

  A signature naming an associated type is typed by re-resolving the trait's declaration
  under the bound's constraints (the same per-impl re-resolution conformance already does),
  which is why a nested position needs no special case. A bare `T: Trait` bound still cannot
  type such a call, and its diagnostic now names the form that fixes it. `dyn Trait<Assoc = T>`
  remains unsupported: a trait declaring an associated type is not object-safe.


## [2.7.0] - 2026-09-02

### Added

- **Associated types in trait declarations, and `Self::Assoc` paths.** A trait could declare
  methods but not the types they work over, so a `Channel` trait had to pick one sample type
  for every implementor: a thermocouple reporting `f64`, a tally reporting `i32`, and an
  interlock reporting `bool` could not share a trait at all. A trait now declares a member
  type with `type Item`, each impl answers with `type Item = u32`, and both sides name it as
  `Self::Item`: in a parameter, in a return type, in a method body, and nested inside another
  type, which is what the spec's `func next(&mut self) -> Option<Self::Item>` needs. An impl may
  spell such a position concretely instead; the two mean the same thing. Conformance requires
  every declared associated type to be bound and rejects a binding the trait never declared,
  and each impl's binding is what its trait's signature is compared against.

  A declaration is not a type: the trait says which member exists, and only an implementor
  says what it is. Two positions erase the implementor and are therefore rejected rather than
  guessed: a trait declaring an associated type is not object-safe, and a method whose
  signature names one cannot be called through a bare `T: Trait` bound. Both diagnostics name
  the `Trait<Assoc = T>` bound form.

  A trait may not write `type Item = i32`: a default binding would let an impl skip the
  binding conformance exists to demand, so the parse error names the declaration and the
  binding forms separately. Bare `Self` remains a parse error in a type annotation.


## [2.6.1] - 2026-09-01

### Fixed

- The MLIR scaffold backend did not know about the borrowed slice type added in 2.6.0, so
  the `--all-features` build stopped compiling: `map_type` matches `HirType` with no
  wildcard by design, and `HirType::Slice` had no arm. `[T]` is unsized, so it takes the
  same answer as `dyn Trait`: rejected in value position, since it reaches one only behind
  a reference, which already maps to an opaque pointer.

## [2.6.0] - 2026-09-01

### Added

- **Borrowed slices `&[T]` / `&mut [T]`: one signature over an array, a sub-range, and a
  `Vec`.** A function that only reads or writes elements had to pick a container and commit
  to it: `[i32; 4]` and `Vec<i32>` are different types, and `[i32; 4]` and `[i32; 5]` are two
  more, so a `sum` worth writing once had to be written four times or made generic over
  something it does not actually care about. A slice is the shape it does care about (a
  pointer and a length), and it is the array-and-`Vec` analogue of the `&string` that has
  served text since 1C.

  ```neuro
  func sum(xs: &[i32]) -> i32 {
      mut total = 0
      for x in xs { total = total + x }
      total
  }

  val a = sum(&fixed)                // whole array
  val b = sum(fixed.slice(1..3))     // sub-range, zero copy
  val c = sum(&grown)                // Vec, same signature
  ```

  `&[T; N]`, `&Vec<T>`, and `&[T]` all satisfy a `&[T]` parameter, and the `&mut` forms a
  `&mut [T]` one. Mutability matches exactly: there is no weakening in either direction.
  Nothing is copied at the boundary: the conversion reads the container's buffer address and
  its element count, which the container was already holding.

  `.slice(a..b)` and `.slice(a..=b)` take a sub-range of an array, a `Vec`, or another slice,
  again with no copy. `.len()` is O(1) over the borrowed run rather than the container.
  Indexing is bounds-checked exactly as on the owner, and `xs[i] = v` through a `&mut [T]`
  writes into the owner's buffer, so an in-place pass over an array is a function that takes
  a slice and returns nothing. `for x in xs` and `.enumerate()` work as they do on an array.

  The range check runs in **every** build, debug and release alike, unlike the index check,
  which stays debug-only. The asymmetry is the point: a bad index is one bad read, while a
  bad range hands back a *view* that outlives the check and misreads on every later access,
  so there is no later moment at which a release build could still catch it.

  A slice is a borrow and the borrow checker treats it as one. A live view counts as a shared
  borrow of the place it came from, so taking a `&mut` of that place while the view is alive
  is rejected, and returning a view of a function-local buffer is the same dangling-reference
  error as returning `&local`.

  `[T]` on its own is unsized and never appears outside a reference; writing it as a bare
  parameter type is a diagnostic that shows the two spellings that do work. The owned forms
  remain `[T; N]` and `Vec<T>`.

### Fixed

- Arguments to struct methods, associated functions, and trait-dispatched methods were
  checked for exact type compatibility rather than assignability, so the `&T` → `&dyn Trait`
  unsizing that a plain function call has always accepted was silently refused at those three
  call sites. All four paths now agree.

## [2.5.0] - 2026-08-31

### Added

- **`.enumerate()` in a `for` head: iterating a sequence and its position at once.**
  `for (place, score) in scores.enumerate()` binds the position alongside the element.
  Until now the only way to know where you were in a sequence was to keep a counter by
  hand next to the loop, which is both noise and a place to get the increment wrong; the
  counted loop the compiler already emits was keeping that number in a register the whole
  time and simply had no name for it.

  The position is a `u64` counting from zero. That is the type `.len()` returns and the
  type an index expression takes, so it reads back into the sequence it walks without a
  cast: `scores[place] == score` holds every iteration, which is what makes the loop
  able to compare an element with its neighbour rather than only look at it.

  It applies to a fixed-size array, a `Vec<T>`, a borrow of either, and a range. A range
  must be parenthesised, because `..` binds looser than a method call: `(10..13)` gives
  positions 0, 1, 2 for values 10, 11, 12: the position is a count of iterations, never a
  value the sequence holds. `for i in (0..n)` now compiles for the same reason.

  The pair head and `.enumerate()` imply each other, and either one alone is a parse error
  rather than a surprise: a pair over a plain iterable says to add the adapter, and
  `.enumerate()` under a single-variable head says to bind the pair. Both bindings are
  loop-local, shadowing an outer name for the loop's duration and restoring it at the
  exit, and naming them alike is a redefinition error rather than a silent shadow.

  There is still no iterator protocol behind this. Like plain `for x in arr`, an
  enumerated loop is lowered directly as a counted loop, so the position costs nothing
  beyond a stack slot that `mem2reg` erases.

## [2.4.0] - 2026-08-30

### Added

- **`.char_slice(range)` on strings: slicing by character instead of by byte.**
  `.slice(0..3)` on `"héllo"` returns `"hé"`, because `é` costs two bytes and the range
  counts bytes. That is the right answer when the offsets came from a byte position and the
  wrong one whenever they came from counting characters, which is most of the time in
  tokenizer and text-processing code, where the same range is just as likely to land in the
  middle of a code point and panic. `.char_slice(0..3)` returns `"hél"`.

  It is otherwise the method it sits beside: a borrowed, zero-copy `&string` view under the
  same borrow rules, exclusive (`a..b`) or inclusive (`a..=b`), chainable, comparable, and
  usable anywhere a `&string` is. It costs a walk of the string's bytes to find each
  endpoint, where `.slice` is a pointer addition. Pay it when the indices are characters,
  keep `.slice` when they are bytes or the text is ASCII.

  Only one runtime rule applies instead of `.slice`'s two: the range must stay within the
  string's character count and must not run backwards, and violating that panics with
  `string char slice out of bounds`. There is no code-point-boundary rule to break, because
  a character index cannot name a position inside a character, which is the reason to use
  the method at all. The character count itself is a legal upper bound, so the empty slice at
  the end of a string is addressable rather than an error.

## [2.3.0] - 2026-08-30

### Added

- **Standard output is buffered.** `print` / `println` handed every call straight to the
  `write` syscall (two of them for a `println`, one for the text and one for the newline),
  so a printing loop spent essentially all of its time entering the kernel. 600,000
  `println`s through a pipe took 157 ms; they now take 2 ms, and the `print_lines`
  benchmark moves from 10.6x `clang -O2` to 2.0x. What is left of that gap is string
  interpolation, not output: the same loop printing a constant line matches C.

  Bytes are copied into a page-sized module-private buffer and drained when it fills. A
  string too large for the buffer bypasses it and goes out in a single write rather than
  being chopped into pages.

  The buffer is drained on every path out of the program, so nothing is ever traded away
  for the speed: when `main` returns, when the panic runtime aborts, and when debug-build
  arithmetic overflows and traps. Draining ahead of a panic also fixes an ordering the
  unbuffered version got for free: the diagnostic on standard error now follows the
  output that led up to it instead of racing ahead of it.

  When standard output is a terminal, the buffer is drained at the end of every `println`
  instead of only when it fills, so a program's progress stays visible while it runs. Even
  there it is an improvement: the text and its newline now leave in one write rather than
  two. A program that prints nothing reserves no buffer and keeps its exit paths untouched.

## [2.2.1] - 2026-08-30

### Fixed

- **`-O1`/`-O2`/`-O3` now run an LLVM optimization pipeline.** The backend set the
  optimization level on the `TargetMachine` and nothing else. That level governs only
  instruction selection, scheduling, and register allocation (it runs no IR passes), so
  every local stayed in the `alloca` codegen gave it, no call was inlined, and no
  loop-invariant work was hoisted. A `-O3` binary was within a few percent of a `-O0` one.
  The module is now run through `default<O1|O2|O3>` before instruction selection. On the
  new floating-point benchmark this halves runtime and brings Neuro level with
  `clang -O2` on the same program. `-O0` still runs no passes, so its trapping arithmetic
  and bounds guards stay exactly where codegen put them.

### Added

- **Cross-language benchmark harness** (`benchmarks/`). Each benchmark is a Neuro / C++ /
  Python triple computing the same result; the harness builds them, refuses to report
  timings if their output disagrees, and prints wall time relative to the fastest. Four
  benchmarks cover scalar float loops, `Vec` throughput, call overhead, and formatted
  standard output.

- **A heap `string` is released when its owner is known.** `+` concatenation and string
  interpolation allocate, and nothing ever freed the result, so a loop that formatted
  output grew without bound: 3.2 million interpolated lines held roughly 200 MB. Peak
  memory is now flat across that range.

  The fat pointer describes a `.rodata` literal and a `malloc`'d buffer identically, so
  ownership is decided at compile time instead: an expression owns its buffer only if it
  is an interpolation or a `+` yielding `string`, the two producers that always allocate.
  A binding initialized by one is registered with the existing scope-exit drop machinery,
  flag-guarded against a move exactly as a collection binding is; an argument to
  `print` / `println` is released after the write, which retains none of the bytes it
  copies. Interpolation also frees the scratch buffer behind each rendered hole once the
  concatenation has copied it out, and because `__neuro_pad`, `__neuro_point`, and
  `__neuro_exp` hand their input straight back when the text already has the requested
  shape, a result that may alias its source is released under a pointer comparison rather
  than outright.

  The test answers conservatively: a value returned by a function may have been either a
  literal or a heap buffer, so it is never freed. A heap string that escapes into a
  collection, a struct field, or a return value therefore still leaks, as does the prior
  value of a reassigned binding: the same limit the Drop ABI already carries.

### Changed

- **The emitted module carries its target triple and data layout.** Without a data layout
  the optimizer cannot reason about the size, alignment, or pointer width of the types it
  transforms, and would be outright wrong for any target whose layout differs from LLVM's
  default guess.

- **`README.md` gained a Performance section.** The "true native performance" claim now
  points at measured ratios against C++ and Python and at the harness that reproduces
  them, and the alpha memory warning describes what actually leaks.

## [2.2.0] - 2026-08-30

### Added

- **`.is_nan()` on `f32` and `f64`** (roadmap 2A). IEEE-754 makes every comparison against
  NaN false (`NaN == NaN` included), so no operator can detect it; `.is_nan()` is the
  documented test and is now implemented. A nullary builtin method returning `bool`, taking
  a value receiver like the integer intrinsics, and lowering to `fcmp uno x, x`: the
  self-comparison is the whole check, since NaN is the only value unordered with itself.
  `f16` / `bf16` are excluded: their scalar contract is storage and casts only, with no
  arithmetic that could produce a NaN, so `h.is_nan()` stays a `MethodNotFound` diagnostic.

## [2.1.4] - 2026-08-30

### Changed

- **Every slice's `CONTEXT.md` compacted and de-rotted.** The files had accumulated an
  append-only, dated "Recent Updates" log beside their contract sections: a changelog in a
  file that VSA defines as a contract, duplicating what `CHANGELOG.md` and git history already
  hold. Each file is now organized by subject and states current behaviour with the design
  rationale that the source cannot; the dates, the "added field X" announcements, and the
  historical narration are gone. 27% smaller in total.

### Fixed

- **Stale claims in `llvm-backend/CONTEXT.md`.** Roughly a hundred lines described machinery
  the move to HIR deleted: a backend type-collection pass (`type_pass.rs`, `expr_types`), the
  span-keyed side tables that fed it (`builtin_methods`, `fa_struct_names`, `binary_left_types`,
  `index_object_types`), and `global_const_types`, while the file's own header already said no
  such pass exists. The Struct ABI section still said a struct was unusable as a function
  parameter or return type, which the by-value struct work had made false.
- **`ast-types/CONTEXT.md` misreported method receiver support**, claiming `&self` was the only
  variant working end to end and that `&mut self` and `self` were rejected. All three reach
  codegen; owned `self` is accepted on a `Copy` receiver.
- **`module-resolution/CONTEXT.md`** said per-module private namespaces would arrive with the
  `export` rules. Those rules shipped; the merge is still flat, so a name collision between two
  modules is a hard error regardless of visibility.
- **`project-config/CONTEXT.md`** attributed dependency resolution to a phase number that is not
  in the roadmap. The field parses and nothing reads it.

## [2.1.3] - 2026-08-30

### Fixed

- **Binding a `void` initializer is a type error now, not an internal compiler error.**
  `val x = println("hi")` (and `val x = nothing()` for any user function with no return
  type) passed `neurc check` and then aborted code generation with `function call returned
  void when value expected`. A combination sweep found the same class reachable through six
  more spellings that BUG-016's report did not cover and its fix sketch would have missed:
  a `mut` binding, an `if` whose branches are both `void`, a `match` whose arms are, a bare
  block with a `void` tail, `loop { break }`, and an explicit `: void` annotation. The last
  four produce a different backend message (`void type cannot be used as a value`), which is
  why they read as a separate defect and were not.

  The check is on the binding's **type**, not on whether its initializer is a call (only two
  of the eight spellings have a callee at all), so one guard in `semantic-analysis`
  (`type_checkers/statements.rs`, the `Stmt::VarDecl` arm, beside the existing `Type::Unknown`
  guard) covers every one of them with the new `TypeError::VoidBinding`. The backend is
  unchanged: its two errors were the right last line of defence in the wrong place, and are now
  genuinely unreachable. Statement position never had the problem and still does not, so
  `println("hi")` on its own line, a `void` call on its own line, and a `void` `if` used as a
  statement all compile exactly as before.

## [2.1.2] - 2026-08-30

### Fixed

- **Windows CI: the `print` / `println` tests no longer fail on line endings.** On Windows
  fd 1 is a CRT text-mode descriptor, so the one `\n` byte the builtin writes leaves the
  process as `\r\n`: the same translation a C `printf` gets there. The builtins keep that
  platform convention; the `print_builtins` and `examples` harnesses now compare stdout
  with line endings normalized, which also stops the example golden files from depending
  on how git was configured to check them out.

### Changed

- **README roadmap collapses Phase 1 and opens Phase 2's sub-phases.** Phase 1 is one
  Complete row now that it has shipped; Phase 2 lists 2A–2E the way Phase 1 listed its own
  sub-phases while it was open.

### Documentation

- Corrected a false limitation in the struct reference: a *free* function may return a
  struct, and does: the by-value ABI covers free functions, associated functions, and
  methods alike. Consuming `self` methods remain unsupported.
- Retired stale "Phase 1" framing across `docs/` where it described the project's current
  state rather than a design decision.

## [2.1.1] - 2026-08-29

### Changed

- **The example harness now checks standard output, not just the exit code.** An example's
  expected stdout lives beside it in a sibling `.out` file, asserted byte for byte;
  `examples/expected.txt` keeps owning the exit code. An example with no `.out` file must
  print nothing, so the absence is itself an assertion and a silent program that starts
  printing fails rather than passing unnoticed. A `.out` file whose `.nr` has been deleted
  fails too, the same way a stale `expected.txt` entry already did. A mismatch reports the
  first differing line and then both texts with every line quoted, so trailing whitespace
  is visible.
- **Every example program now prints what it computes**, across `basics/`, `types/`,
  `operators/`, `control_flow/`, `structs/`, `modules/`, and `showcase/`. Not one exit code changed and `expected.txt` is untouched: the printing is
  added on top of the assertion that was already there, so an example is now readable by
  running it rather than by reading `echo $?`. Recursive ones print their own unwinding
  (`factorial.nr` each multiplication, `fibonacci.nr` every term); the self-checking ones
  print a labelled line per check plus a verdict, so a failure names itself instead of
  collapsing into a bare exit `1`; and the examples that previously computed values and
  discarded them (`extended_types.nr`, `float_suffixes.nr`, `strings.nr`) now report
  them, which is the only thing that ever made those files worth running.
- `types/string_interpolation.nr` and `types/triple_quoted.nr` print every rendering they
  check, so their golden files are now readable tables of the format mini-language and of
  block-string dedenting.
- `showcase/status_report.nr` gained the golden file its `println` output had always
  lacked.

### Fixed

- `.gitignore`: `examples/**` is an ignore-everything-then-allow list, so the new `.out`
  golden files would have been invisible to `git add`. Added `!examples/**/*.out`.
- `README.md`'s closures block is labelled "verbatim from
  `examples/showcase/closures.nr`" and had drifted from it; it is verbatim again. The
  quick-example perceptron block, which had never matched `examples/structs/neuron.nr`
  (it returned `0` where the file returns `4`), now does, and both blocks show the output
  the programs produce.

## [2.1.0] - 2026-08-29

### Added

- **`print` / `println`: standard output.** A compiled program can now say something to a
  terminal without dying: both builtins take one `string` and write it to stdout (fd 1),
  `println` appending a newline, and both return `void`. The exit code is no longer a
  program's only result channel. They mirror the panic family: resolved by name in
  semantic analysis with a hard-coded twin in the backend, so a user function of the same
  name shadows one, and neither is a prelude declaration, so `@no_prelude` does not remove
  them.
  - Nothing new was needed for formatting: string interpolation already renders every hole,
    format mini-language and all, into one ordinary `string` before the call is reached, so
    `println("x = {x:.2}")` is a plain one-argument call. There is no variadic form, no
    call-site format string, and no `Display` trait.
  - The argument is an owned `string` or an immutable `&string` sub-slice (what
    `.slice(range)` returns). A non-string argument is a type error rather than an implicit
    interpolation, and `&mut string` (a pointer to the fat pointer rather than the fat
    pointer itself) is rejected with it.
  - The text is **read, not consumed**: no move is recorded, so a value stays usable after
    being printed.
  - Output is **unbuffered**; a buffered standard-output type remains later work. Both
    builtins route through one module-private helper carrying a short-write retry loop, so a
    large buffer written to a pipe (where `write` routinely consumes less than it is
    offered) is not silently truncated.
- `examples/basics/greeting.nr`, a runnable tour of both builtins including an interpolated
  line and a printed `&string` slice.
- `docs/BUGS.md`: **BUG-016**: binding a `void`-returning call (`val x = println("hi")`, or
  any user function with no return type) passes the type checker and then aborts code
  generation with `function call returned void when value expected`. Pre-existing for user
  `void` functions; the new builtins make the shape easier to write by accident. Statement
  position is unaffected.

### Changed

- `examples/showcase/status_report.nr` now prints the report it builds, so the showcase
  exercises `println` alongside structs with `impl` methods, an enum matched by `match`, a
  fixed-size array walked by `for`-in, string concatenation, and the interpolation format
  mini-language. Its exit code is unchanged; each line is printed and then checked against
  the exact text it should produce.
- The quick start, the functions reference, the modules reference, and both capability
  tables describe standard output. The quick start no longer says a program has no way to
  print.

## [2.0.3] - 2026-08-29

### Fixed

- **BUG-015: `==` on a type with no equality passed the type checker and crashed the
  backend.** `a == b` was accepted for any two operands of compatible type, so a struct
  with no `impl PartialEq` (and equally an array, a tuple, an enum, a collection, or a
  non-string reference) reached codegen, which asked the aggregate value for its integer
  variant and aborted the compiler with `Found StructValue ... but expected the IntValue
  variant`. Equality is now checked against the types that have it: the scalars, `string`
  (and a `&string` slice), and a newtype forwarding one of those. A struct without the
  impl is named along with the trait it is missing; every other operand is reported as the
  operator error the ordering comparisons already gave. The supported path (a `Copy`
  struct with an explicit `impl PartialEq`) is unchanged, and so is `==` on a newtype
  over a scalar.
- A generic body types `a == b` as its type parameter and is checked once as a template,
  so an instantiation whose argument is an aggregate could still reach the backend. HIR
  lowering now refuses a binary operator whose operand type has no instruction sequence
  and no operator-trait impl, and the LLVM backend answers an operand that is neither an
  integer nor a float with an error rather than panicking: the whole family of
  `into_int_value` aborts on this path is closed.
- **BUG-014: a named argument was evaluated in declaration order, not source order.**
  Binding permuted the arguments into the callee's declaration order, which is also the
  order every later stage evaluates them in, so `combine(second: b(), first: a())` ran
  `a()` first: the positional form `combine(b(), a())` ran `b()` first, and the two call
  forms the specification calls equivalent could compute different answers. A call whose
  permutation would reorder arguments that carry (or can observe) an effect is now
  rewritten into a block that binds each of them to a temporary in the order it was
  written and passes the temporaries in declaration order; each temporary carries its
  parameter's declared type, so an argument is still typed by the parameter it binds to.
  A call whose arguments are literals, or whose permutation moves nothing observable, is
  still permuted in place and still compiles to the same IR as the positional call.
- A bare block whose last statement calls a unit function aborted code generation with
  `function call returned void when value expected`: the block's tail was read as its
  value regardless of type. A `void` tail is now emitted as an ordinary statement, and the
  block yields unit.

## [2.0.2] - 2026-08-29

### Fixed

- **Documentation: `print` / `println` were documented as available and do not exist.**
  Three documents stated that the implicit prelude puts `println` and `print` in scope in
  every module. No such builtin is implemented in any slice: `neurc check` on a call to
  either reports `undefined function 'println'`. The prelude claim is corrected in the
  documentation index, the quick-start feature list, and the modules reference, and the
  quick-start now says plainly that a program's exit code is currently its only result
  channel, since the sole text a compiled binary writes is a panic diagnostic on stderr.
  Printing to stdout is now the first tracked item of Phase 2.
- Corrected the spread operator's spelling in the planning documents from `...expr` to
  `..expr`, matching the specification and the struct-update form that already parses.

### Added

- `docs/BUGS.md`: **BUG-015**: `==` on a struct that implements no `PartialEq` passes the
  type checker and then crashes the backend with an internal `Found StructValue ... but
  expected the IntValue variant` error. The supported path (`@derive(Copy, Clone)` plus an
  explicit `impl PartialEq`) compiles and runs correctly; what is missing is the rejection
  of the unimplemented one. Also records that `@derive(PartialEq)` (and any unknown
  derive) is currently accepted and silently ignored.

### Changed

- A sub-feature audit of the language specification against the roadmap found six
  constructs that are specified but were never given a roadmap item, and are not
  implemented: `print` / `println`, `.is_nan()`, the codepoint-aware string APIs
  (`.chars()`, `.char_indices()`, `.char_slice(range)`), `.enumerate()`, the
  `IntoIterator` / `Iterator` protocol with its adapters, and `if val` / `while val`.
  All six are now tracked. The audit's own coverage rule was tightened at the same time:
  checking that each specification section maps to some roadmap item read 100% clean while
  every one of these was missing, so coverage is now defined over the constructs a section
  names, and a deferral written into the prose of a completed item no longer counts as
  tracking it.
- The specification's syntax-summary table used a phase numbering of its own that no
  longer matched the roadmap's (it listed tensors as phase 3, autodiff as 4, and so on).
  Its phase column is now the roadmap's numbering, with a note saying so.

## [2.0.1] - 2026-08-29

A stabilisation pass: a combination sweep over the most recently landed features, the two
fixes it and the open bug register called for, and one new register entry.

### Fixed

- `parser`: `return`, `break`, and `continue` are accepted as an unbraced `match` arm body
  (BUG-012). `0 => return 1,` failed with `unexpected token Return, expected expression`
  while `0 => { return 1 }` compiled and ran, so the braces carried no information. The arm
  body now wraps such a statement in the single-statement block the braced form already
  produced: the arm-divergence rule types it unchanged, and no existing program changes
  meaning. A comma additionally terminates a valueless `return` / `break`, which is what a
  comma-separated arm needs and which no expression can begin with.
- `semantic`: a function name in value position reports that it is a function (BUG-013).
  `apply_twice(inc, 10)` claimed `undefined variable 'inc'` (denying a name the program
  declares) because functions live in their own namespace and resolution fell through to
  the variable lookup. The new `TypeError::FunctionUsedAsValue` names the function and
  suggests the closure wrapper. There is still no fn-item-to-fn-pointer coercion; only the
  diagnostic changed.

### Added

- `tests`: regression coverage for both fixes: four `match` arm bodies in
  `pattern_matching.rs` (valued and valueless `return`, `break` with a value, `continue`,
  valueless `break`) and three diagnostics in `functions.rs`, including one asserting that
  a genuinely undeclared name still reports `undefined variable`.
- `docs`: BUG-014 filed in `docs/BUGS.md`: a named call evaluates its arguments in the
  callee's declaration order while the positional form evaluates them in source order,
  because argument binding permutes the argument expressions themselves. The specification
  calls the two forms equivalent and does not define evaluation order, so the entry asks
  for a ruling rather than proposing a patch.

## [2.0.0] - 2026-08-29

**Phase 1: Core Language is complete.** Every sub-phase 1A–1H has shipped, so this is the
milestone release that closes the phase and opens Phase 2 (Tensors). The language surface a
general-purpose program needs is in: primitives and casts, ownership with a borrow checker,
arrays, tuples, structs, enums and pattern matching, generics, traits with static and dynamic
dispatch, closures, `Option` / `Result` with `?` and `??`, the standard collections, multi-file
modules with an implicit prelude, string interpolation, and named arguments. No language feature
is added here: the version number is the deliverable, alongside the cleanup below.

### Removed

- `build`: twenty dependencies that no crate referenced. `shared-types` and `source-location`
  dropped `serde`, `shared-types` also `thiserror`; `diagnostics` dropped `miette` and
  `source-location`; `project-config` and `semantic-analysis` dropped `anyhow`, as did
  `llvm-backend`; `lexical-analysis` dropped `unicode-segmentation` and `source-location`;
  `syntax-parsing` and `semantic-analysis` dropped `source-location`; `control-flow` dropped
  `shared-types` and `diagnostics`; `neurc` dropped `shared-types`, `source-location`,
  `project-config`, `lexical-analysis`, `control-flow`, and `clap_complete`. `neurc` reaches the
  lexer through `syntax-parsing::parse`, which is why it never named the lexer itself.
- `build`: eleven `[workspace.dependencies]` declarations no member ever claimed: `miette`,
  `unicode-segmentation`, `clap_complete`, `proptest`, and the whole Concurrency (`rayon`,
  `crossbeam`), Utilities (`itertools`, `once_cell`, `parking_lot`), and LSP (`tower-lsp`,
  `lsp-types`) blocks. A phase that needs one declares it then.

### Changed

- `docs`: `compiler/control-flow/CONTEXT.md` now states what the slice is. It claimed to enable
  unreachable-code detection and return-path analysis; both actually live in `semantic-analysis`
  and neither waits on it. The slice has no caller, `build_cfg()` returns an empty graph, and the
  file says so.
- `docs`: `compiler/neurc/CONTEXT.md` Shared Kernel matches its manifest again after the
  dependency removals.
- `docs`: `docs/compiler/components/lexical-analysis.md` dropped two claims the slice does not
  make good on: a `unicode-segmentation` dependency it no longer has, and string interning for
  identifiers, which it has never done.

## [1.80.0] - 2026-08-29

### Added
- `semantic`: **growable strings** (§2.8). `String` is the mutable, heap-backed counterpart
  to the immutable `string` (the same pair `[T; N]` / `Vec<T>` already is), for text that is
  assembled rather than passed around. Surface: `String::new()`, `.push_str(text)`, `.len()`,
  `.clear()`, and `.to_string()`. Building an n-piece string with `+` copies everything
  accumulated so far on every step; a `String` appends in amortized O(1) into one buffer.
- `semantic`: `String` needs no type annotation. It takes no type arguments, so
  `mut s = String::new()` infers, unlike `Vec::new()`, and its bare name is a complete type
  in an annotation. A program that declares its own `String` still shadows the built-in one.
- `codegen`: new `codegen/collections/strings.rs` and the shared
  `__neuro_string_reserve(header, extra)` helper, which grows capacity to
  `max(cap * 2, len + extra, 8)`, so appending one large string is a single `realloc`
  rather than a chain of doublings, while repeated small appends stay amortized O(1).
- `tests`: `compiler/neurc/tests/string_builder.rs` covers construction, owned and borrowed
  appends, byte length, buffer-retaining `clear`, the copy back out, `&mut String`
  parameters, move-on-assign, use-after-move rejection, growth past the initial capacity,
  and 2000 builders in a loop completing without unbounded heap growth.
- `docs`: `examples/types/string_builder.nr` and the `examples/showcase/log_builder.nr`
  showcase, which assembles a run transcript in one buffer while combining `Vec<T>` + `for`-in,
  a `@derive(Copy, Clone)` struct with `&self` methods, an enum with a payload + `match`,
  string interpolation with the format mini-language, and `&mut String` parameters.

### Changed
- `infra`: `HirCollectionKind` gains a `String` variant plus `arity()` and `mangle_tag()`.
  `String` is the one **nullary** collection kind, so it reuses the entire standard-collection
  machine (the shared `{ buffer, len, cap, used }` header, `realloc` growth, move-on-assign,
  never `Copy`, and the `DropTarget::Collection` scope-exit `free`) and needs no new
  `Type` / `HirType` variant in any slice. Its buffer is a byte run, so `len` and `clear` fall
  out of the existing kind-agnostic entries and only appending is new. `String` mangles as
  `strbuf`, which cannot collide with the primitive `string`.
- `semantic`: the "a collection's bare name is not a type" rule now applies only to kinds that
  actually take arguments (`Vec`, `HashMap`, `BTreeMap`); a nullary kind resolves directly.
  `Type`'s `Display` omits `<>` for a nullary collection, so diagnostics read `String`.
- `docs`: the README alpha memory warning is narrowed. A `String` builder's buffer is freed at
  scope exit like any other collection; what still leaks is the *anonymous* heap `string` that
  `+`, interpolation, and `String::to_string` produce, which no tracked binding owns.

### Notes
- `.push_str` accepts a `string` or an immutable `&string` and **reads** it rather than moving
  it, the same latitude `+` gives its operands.
- `.to_string()` copies. A borrowed view into the builder's buffer would be free, but a later
  `push_str` may reallocate and leave it dangling, and the borrow checker does not yet track a
  builder's outstanding views: undefined behavior is not a valid outcome for well-formed input.
- Deferred and documented in §2.8: `.push(char)`, `String::with_capacity`, `String::from`,
  `.is_empty()`, a borrowed `.as_str()`, `String` as a collection element or map key, and
  `String` in an interpolation hole or as a `+` operand (each gives a clean diagnostic today).

## [1.79.0] - 2026-08-29

### Added
- `parser`: **named arguments** (§3.13). An argument may be passed by name
  (`connect("localhost", port: 8080)`) in any order, after any number of positional ones.
  A parameter may be declared with two names, `external internal: T`: the caller writes the
  external label, the body uses the internal name, and the label is **required** at every
  call site. An external label of `_` (`_ value: f32`) is the opposite: the argument is
  positional and naming it is an error. Free functions, associated functions, and instance
  methods all accept named arguments; closures, the panic builtins, enum variants, and
  newtype constructors declare no parameter names, so a label on one is rejected.
- `infra`: new slice `compiler/argument-binding`. It builds a callee → parameter-names table
  from the whole program, then permutes every call's arguments into the callee's declaration
  order and drops the labels. It runs after module resolution has merged every file and the
  prelude is in place (a callee may be declared anywhere in that list) and before type
  checking (which would otherwise pair the wrong argument with the wrong parameter), so
  semantic analysis, HIR lowering, and both backends are unchanged: a named argument
  produces exactly the IR the positional call produces. A call that named nothing, and whose
  callee requires no label, is left byte-identical.
- `docs`: `docs/compiler/components/argument-binding.md`; a Named Arguments section in
  `docs/language-reference/functions.md` replacing its stale "Not Yet Implemented" entry;
  `examples/basics/named_arguments.nr` and the 1H showcase
  `examples/showcase/render_settings.nr`, which combines named arguments with string
  interpolation, a triple-quoted block, a nested block comment, `&self` / `&mut self`
  methods, an enum + `match`, an array + `for`-in loop, and `??`.

### Changed
- `parser`: the three duplicated parameter-list loops (free function, method, trait method)
  collapsed into one `parse_parameter_list`. Methods and trait methods consequently gained
  the duplicate-parameter-name check that only free functions had. Two parameters answering
  to one call-site name is a new `DuplicateParameterLabel` error: a named argument must
  identify exactly one parameter.
- `infra`: `ast_types::Parameter` gains `label: ParamLabel`; `Expr::Call` gains
  `arg_labels: Vec<Option<Identifier>>` beside `args`, empty when the call named nothing.
  The labels sit beside the arguments rather than wrapping each one because they are
  parse-only surface that `argument-binding` erases before type checking, so every pass
  downstream keeps reading `args` as the positional list it always was.
- `codegen`: HIR lowering refuses a call whose `arg_labels` survived. A label reaching
  lowering would mean the binding pass never visited that call, and the arguments would then
  lower in the order they were written rather than the callee's: a wrong program instead of
  a failed build.
- `infra`: the editor TextMate grammar gained a `parameter_labels` rule so the
  `external internal: T` form is coloured. The existing `#parameters` rule keys on a name
  sitting directly before the `:` and matched neither half of it. The packaged `.vsix` is
  still 1.1.0 and does not carry the new rule.

## [1.78.2] - 2026-08-27

### Fixed
- `lexer`: triple-quoted block strings leaked the `\r` of a CRLF source into their value,
  and read the CRLF trailing the opening delimiter as content rather than punctuation, so
  a block string gained a leading blank line and a `\r` on every line. Windows checkouts
  get CRLF from git's `core.autocrlf`, which made every block-string comparison fail there
  while passing on Linux and macOS. `dedent_block_body` now drops a line's trailing `\r`
  with its newline, so a block string's value is identical under either line ending.

## [1.78.1] - 2026-08-27

### Fixed
- `infra`: seven rules in the editor TextMate grammar were unreachable. TextMate breaks a
  tie between two rules matching at the same offset by their position in the top-level
  `patterns` array, never by match length, so `#keywords` (listed ahead of every
  declaration rule) claimed the leading `func` / `struct` / `enum` / `trait` / `impl` /
  `type` / `newtype` and the rule naming the declared symbol never ran. Declared type
  names were left unscoped entirely; a declared function name was picked up by the
  call rule and coloured as a call. The declaration rules now precede `#keywords`.
- `infra`: character literals had no rule at all, so `#lifetimes` claimed the opening
  quote of `'a'` and left the closing quote stranded. Added `#chars`, ordered ahead of
  `#lifetimes`, matching the one-scalar forms the lexer accepts.
- `infra`: the grammar's `\\.` escape rule matched `\u` and left `{1F600}` to the
  interpolation rule, which scoped a Unicode escape as a `{expr}` hole. Escapes are now
  matched whole (`\u{...}`, `\xNN`, and the single-character forms), and an escape the
  lexer rejects scopes as `invalid.illegal` instead of as a valid one.
- `infra`: exponent-only float literals (`1e10`, `2e3f32`) matched no numeric rule and
  went unhighlighted; the grammar required a decimal point. Integer literals no longer
  accept float suffixes, and floats no longer accept integer suffixes, matching the lexer.
- `infra`: `#attributes` began on a bare `@`, so it claimed every `@` in the file and the
  matmul operator rule behind it could never run. It now requires an identifier after the
  `@`. The `&mut` and dereference rules were likewise unreachable behind the bitwise and
  arithmetic rules.
- `infra`: interpolation holes included `$self`, which admitted a `"` string literal the
  lexer rejects: a quote ends the enclosing token. Holes now use a restricted rule set,
  balance nested braces, and scope a `{value:>8.2}` format specifier as one, rather than
  as a comparison operator followed by a float.
- `infra`: the grammar matched ASCII identifiers only, while the lexer accepts
  `XID_Start`/`XID_Continue`. A function named `számol` went unscoped. All identifier
  patterns are now Unicode.
- `infra`: `=>` scoped as an assignment followed by a comparison; `void` was missing from
  the primitive types; a loop label's scope covered the trailing colon and whitespace.

### Added
- `infra`: the editor grammar now scopes user-defined types at their *use* sites, not just
  their declarations, along with `SCREAMING_SNAKE` constants, function parameters, import
  path segments, the prelude's types and variants, the compiler-known collections, and the
  `panic` / `assert` / `unreachable` builtins.
- `tests`: `tmlanguage_sync.rs` grew from one test to three. Beyond asserting every lexer
  keyword appears in the grammar, it now asserts the grammar's keyword rule contains *only*
  words the lexer tokenizes, and that the declaration rules stay ordered ahead of
  `#keywords`. Both new tests were confirmed to fail when their bug is reintroduced.
- `infra`: `tools/tmlanguage_scopes.mjs` prints the scopes the grammar assigns to a source
  file, driving the same tokenizer VS Code runs. Outside CI, so the workspace keeps no
  Node dependency.
- `infra`: the extension's `language-configuration.json` gained a Unicode-aware
  `wordPattern`, block-comment continuation on Enter, and `//#region` folding markers.
  `'` was removed from `autoClosingPairs`: it opens a lifetime far more often than a
  character literal, and auto-closing turned every `<'a>` into `<'a'>`.

### Removed
- `infra`: vocabulary the compiler does not accept is no longer highlighted as though it
  did: the keywords `async`, `await`, `spawn`, `defer` and `pool`, the operators `>>`
  (compose), `|>` (pipeline) and `@` (matmul), the type names `Tensor`, `Future`,
  `ParameterList`, `KernelOut` and `Device`, and the constants `NaN` and `Inf`. None of
  them is a token the lexer produces. `Option`, `Result`, `Some`, `None`, `Ok` and `Err`
  stay: the prelude declares them in every program.

## [1.78.0] - 2026-08-27

### Added
- `lexer`: block comments now **nest** (roadmap 1H, spec §1.1). `/* outer /* inner */
  still outer */` is one comment: the first `*/` closes only the inner one, so a block
  that already contains a comment can be commented out wholesale. Each `/*` needs its
  own `*/`, and a file that ends while a comment is still open is
  `LexError::UnterminatedBlockComment` spanning from the opening delimiter to EOF.
  A comment body is scanned as raw text: `/*` and `*/` inside a string or char literal
  within a comment still count toward depth, matching how `//` already swallows a quote
  to end of line.

### Changed
- `lexer`: `_BlockComment` is no longer a regex. Nesting is not a regular language, and
  logos matches the longest run its DFA accepts, so the old pattern closed at the first
  `*/` and left the remaining body to lex as garbage. It is now a bare `#[token("/*")]`
  whose callback counts depth over the remainder and returns `FilterResult::Skip` or
  `FilterResult::Error`: the same "match the opener, hand the body to a scanner" shape
  triple-quoted strings use. Comments still produce no tokens, so no parser, semantic,
  or codegen behavior changed.
- `lexer`: `Lexer::classify_error` no longer rewrites a lex failure sitting on `/*` into
  `UnterminatedBlockComment`. The scanner raises that error itself with a precise span,
  making the reclassification branch unreachable; it was removed.
- `infra`: the editor TextMate grammar's block-comment rule became its own
  `#block_comment` repository entry that recurses only into itself. Recursing through
  `#comments` let the line-comment rule consume a `*/` inside a block comment, which the
  lexer does not do.

### Fixed
- `codegen`: `format_float` tripped clippy's `byte_char_slices` lint on
  `[b'.', b'e', b'n', b'i']`, failing the `-D warnings` CI gate. Written as `*b".eni"`.

## [1.77.0] - 2026-08-27

### Added
- `lexer`: triple-quoted (block) string literals `"""…"""` (roadmap 1H, spec §1.7).
  A block spans lines and is dedented to the column its closing `"""` sits at, so a
  literal can be indented with the code around it without that indentation reaching
  the value. The newline after the opening delimiter is punctuation and is dropped;
  text trailing the opening delimiter on the same line is content and is exempt from
  the dedent rule; blank lines normalize to empty without an indent check;
  indentation deeper than the closing prefix survives. A single `"` or `""` inside
  the block needs no escape, and escapes plus `{...}` interpolation holes behave
  exactly as in a `"…"` literal.

  Implemented as a bare `"""` token whose callback scans and bumps the body itself:
  logos has no non-greedy repetition, so a regex ending in `"""` would run to the
  last one in the file. `decode_string_literal` now delegates to a shared
  `decode_chunks` over `(absolute_offset, char)` pairs, which lets dedent work by
  omitting characters rather than rebuilding text, so interpolation holes inside a
  block string still report at real source columns. The token payload is an ordinary
  `StringValue`, so the parser, type checker, and backend are unchanged.

  Three new `LexError` variants carry the failures: `UnterminatedTripleQuotedString`,
  `TripleQuoteClosingNotOnOwnLine`, and `TripleQuoteUnderIndented`.

  New examples: [`examples/strings/triple_quoted.nr`](examples/strings/triple_quoted.nr)
  checks each rule against its expected text, and
  [`examples/showcase/config_manifest.nr`](examples/showcase/config_manifest.nr)
  renders a config manifest combining block strings with a `@derive(Copy)` struct +
  `impl` methods, an enum + `match`, a fixed-size array + `for`-in, `+` concatenation,
  and interpolation format specs.

## [1.76.1] - 2026-08-26

### Fixed
- `docs`: full documentation audit against the compiler. Corrected the operator
  precedence tables in [operators.md](docs/language-reference/operators.md) and
  [expressions.md](docs/language-reference/expressions.md) to match the parser's
  ladder (comparison binds tighter than equality; ranges loosest; no merged level),
  removed a duplicated Operator Overloading section, and replaced stale pasted
  definitions (lexer error variants, type-error list, checker state) with prose and
  source links. Captured real CLI output for check/compile/error examples, documented
  the actual `prefer-loop-over-while-true` lint in place of an unreachable-code warning
  that never existed, rewrote the docs index example programs to quote runnable
  `examples/` files verbatim, and fixed broken anchors plus sweep punctuation.

## [1.76.0] - 2026-08-25

### Added
- `lexer`, `parser`, `semantic`, `codegen`: string interpolation with the format
  mini-language: sub-phase 1H, item 1. A string literal may embed expressions in `{...}`
  holes and render each through an optional `:spec`:

  ```neuro
  val message = "Welcome to {name} v{version}"
  val report  = "pi to 2dp is {pi:.2}, flags are {n:08b}"
  ```

  The whole specifier table is supported: `?` debug, `.N` fixed-point, `e` / `.Ne`
  scientific, `d` / `x` / `X` / `b` / `o` radix, `W` field width with `<` / `>` / `^`
  alignment, `0W` zero fill, and the `+` sign flag. Interpolation renders integers,
  floats, `bool`, `char`, and `string`.

  A hole holds any expression (a call, a field access, a struct literal, an `if`, a
  nested block) because the lexer only locates the hole's bounds by brace matching and
  the parser re-parses its text as ordinary code, with spans shifted onto real file
  coordinates so diagnostics inside a hole point at the right column. Write a literal `{`
  as `\{`; an unpaired `}` needs no escape.

  Which specifiers a value accepts is checked against its type, so a mismatch is a
  compile error rather than a surprising rendering: radix kinds require an integer,
  fixed-point and scientific require a float, `+` requires a signed integer or a float,
  and zero fill does not combine with `<` or `^`. Field width and precision are bounded.

  Runtime rendering is emitted once per module as internal helper functions rather than
  inlined at every hole: `snprintf`-backed integer and float conversion, hand-written
  binary digits, sign-aware field padding (`-42` to width 6 is `-00042`), UTF-8 encoding
  of a `char`, and the two fix-ups that reconcile C's float output with the specifier
  table: restoring the point `%g` drops (`2.0`, not `2`) and normalizing `e+00` to `e0`.

  Two limits, both documented and diagnosed: a hole may not contain a `"` string literal,
  because the quote ends the enclosing token (reported as an unterminated hole); and an
  interpolated literal is not a constant, so it cannot appear in a pattern.

- `tests`: `compiler/neurc/tests/string_interpolation.rs` covers every specifier
  end-to-end plus the rejection paths; `examples/types/string_interpolation.nr` checks
  each row of the table against its exact output, and `examples/showcase/status_report.nr`
  combines interpolation with a `@derive(Copy)` struct, `impl` methods, an enum matched by
  `match`, a fixed-size array walked by `for`-in, and `+` concatenation.

### Fixed
- `lexer`: brace-depth scanning inside an interpolation hole advanced twice past a nested
  char literal, so `"{'\u{7D}'} tail}"` ran the hole on to the final `}`. The escape
  payload's brace no longer closes the hole it sits in.

## [1.75.6] - 2026-08-25

### Changed
- `docs`: the open-defect register is now public and tracked at `docs/BUGS.md` instead of
  living in internal notes. Each entry is a self-contained task (minimal reproduction,
  known root cause, workaround, fix sketch), so contributors can pick up bug fixes
  without reading compiler internals first. Entries are removed once fixed; ids are never
  reused.
- `docs`: CONTRIBUTING.md now leads its contribution priorities with "fix a known bug"
  and points at `docs/BUGS.md`, ahead of the roadmap features section; README.md links
  the register from its Contributing line.

### Added
- `docs`: BUG-013 filed in `docs/BUGS.md`: using a named function as a value where a
  closure-typed parameter is expected fails with a misleading `undefined variable`
  diagnostic (no fn-item-to-fn-pointer coercion exists, and nothing says so). Workaround:
  wrap it in a closure literal.

## [1.75.5] - 2026-08-24

### Changed
- `docs`: the README demo GIF is re-recorded against the current compiler. The old
  recording compiled `examples/neuron.nr`, a path that no longer exists, and showed only
  compile-and-run. The new one type-checks (`neurc check`, reporting modules and lowered
  HIR items), compiles with `-O2`, runs the binary, and times it, on
  `examples/showcase/perceptron.nr`.
- `docs`: the README badge row links the documentation site.

### Added
- `docs`: `assets/demo.tape`: the VHS script the demo GIF is recorded from, so the
  recording is reproducible instead of hand-made. Regenerate with `vhs assets/demo.tape`
  from the repository root after `cargo build --release -p neurc`.

## [1.75.4] - 2026-08-24

### Fixed
- `semantic`: an `if` or `match` arm that leaves the scope no longer forces its type on the
  arms that stay. `if n > 0 { return 1 } else { 2 }` was rejected as `expected void, found
  i32`: the returning arm typed as `void`, so the arm carrying the actual value became the
  error, and the diagnostic named the diverging arm as what was expected. A `return`,
  `break`, or `continue` never reaches the point where the expression has a value, so it
  describes nothing about it: such an arm now contributes no type at all, which is the
  contract `panic` and `unreachable` already had. The rule reuses the existing divergence
  analysis and applies to `match` arms and to expression position (`val v = if c { return 1 }
  else { 2 }`) alike; a body whose every arm returns is still a statement, and a non-void
  function that can fall off the end is still an error.
- `parser`: a newline before a line beginning with `(` or `[` ends the statement. The
  expression parser skipped newlines before consulting the next token's precedence, so the
  *following* line decided whether the expression continued, inverting the documented rule
  that the line which just *ended* decides: by ending with an operator, a comma, or an
  opening delimiter. `val a = f()` followed by a line `(2 + 3)` therefore parsed as
  `f()(2 + 3)`, and a following `[1, 2]` as an index into it. When the value on the left was
  callable (a closure binding), the misparse type-checked, and the program silently computed
  something its source never asked for. A leading `.` still continues a method chain, and a
  leading `*` was already handled.
- `semantic`: a parameter whose type failed to resolve is still bound, so its uses in the
  body no longer produce a second round of "undefined variable" errors chasing the one that
  was already reported.

### Changed
- `docs`: the compiler-architecture documents now describe the pipeline that exists: module
  resolution has its own component document and appears in the compilation pipeline, the
  parser and semantic-analysis documents no longer reproduce AST and type definitions that
  had drifted from the source, the operator-precedence table covers the whole ladder, and the
  backend's type table covers the aggregates, references, and trait objects it lowers.
  Statement boundaries and arm divergence are documented in the language reference.
- `docs`: `CONTRIBUTING.md` states the active sub-phase's four tasks as the contribution
  priorities instead of restating the changelog; per-sub-phase status now has one home.
- `build`: `tools/check_docs_hygiene.py` rejects any written-down test total, not only the
  three phrasings it recognised before.

## [1.75.3] - 2026-08-24

### Fixed
- `semantic`: a non-void function or method that falls off the end of its body is now a
  compile error instead of undefined behaviour. The checker recognised only a trailing
  bare expression as the implicit return, so a body ending in anything else: a trailing
  `if` (which the parser always shapes as a statement), a loop, a binding, or nothing at all,
  was neither checked against the declared return type nor checked for producing a
  value. The backend left the exit block without a return, LLVM terminated it with
  `unreachable`, and the verifier stayed silent because `unreachable` is a legal
  terminator; the compiled program then ran off the end of the function and crashed. The
  same body checked out and ran correctly whenever the input happened to take a path that
  did return, so the crash depended on the argument, not the program. Inherent methods and
  trait default methods had the same hole.
- `semantic`: a trailing `if`/`else` is now checked against the declared return type. It is
  the function's implicit return and always was (lowering has treated it as one all along),
  but nothing type-checked it, so `func f(n: i32) -> i32 { if n > 0 { true } else { false } }`
  reached the LLVM verifier and failed there as an internal error. Mixing a `return` and a
  value across the arms (`if n > 0 { return 1 } else { 2 }`) silently evaluated to `0` on
  the else path; it is now the same type error the identical expression already was when
  bound to a `val`.
- `semantic`, `codegen`: a divergent arm no longer decides an `if`'s or a `match`'s type.
  `panic` and `unreachable` never return, so they adopt whatever type their context
  demands and describe nothing about the expression around them, yet both the checker and
  HIR lowering took the first arm's type unconditionally. With the divergent arm written
  first, `val v = if c { panic("x") } else { 2 }` was rejected as an undefined variable,
  while the same two arms in the other order compiled. Both now take the type from the
  first arm that carries one.
- `parser`: the span of a generic type application covers its closing `>`. It ended at the
  last type argument, so every diagnostic pointing at one underlined a byte short:
  `Box<i32, i32` for `Box<i32, i32>`.
- `lexer`: `/*` with no closing `*/` reports an unterminated block comment. The comment
  regex consumes to end-of-file without completing, so logos failed sitting on the opening
  slash and the reader was told a `/` was unexpected. `LexError::UnterminatedBlockComment`
  already existed; nothing constructed it.
- `infra`: compiling a program with no `main` reports a missing entry point instead of
  reaching the system linker, which answered with `undefined reference to 'main'` naming
  the C runtime's startup object rather than the user's program. `check` is unaffected:
  type-checking a module with no `main` is legitimate.

## [1.75.2] - 2026-08-23

### Fixed
- `codegen`: a `&string` returned from a function no longer points into the dead
  callee frame. `&string` is now the `{ ptr, i64 }` fat pointer **by value** (the
  representation the string ABI already documented) rather than a pointer to one.
  A borrow of a live binding was always fine, but `s.slice(a..b)` computes a fat
  pointer with no home, so it was spilled to a function-local stack slot whose
  address was handed back; the value survived only until the next call reused that
  region, making the result pure frame-layout luck. By value there is no slot: a
  slice is returned like any other aggregate and `.len()` is an `extractvalue`.
  `&mut string` keeps the referent's address, since a store through it has to reach
  the caller's binding, so the backend's reference type now carries its mutability.
  This also removes the last stack slot allocated outside the entry block, so a
  `.slice()` inside a loop stops growing the stack.
- `parser`: `val Some(v) = f() else { ... }` parses. The `val-else` marker was
  `val Name::`, so only the qualified spelling reached it, while the implicit
  prelude had made the unqualified variant idiomatic in value position, in `match`
  arms, and in every other pattern. `val Name(` is now a second marker (a binding
  name is never followed by `(`), and a `val-else` missing its `else` reports the
  missing `else` instead of an unexpected `=`. `val Name { ... }` remains a struct
  destructure and a payload-less `val None = ...` remains a binding, both because
  they cannot be told from the alternative without an import table.
- `infra`: an `import` whose path names no module is no longer read as an enum
  regardless of whether one exists. The single-segment fallback is what lets
  `import Option::{Some}` resolve before the prelude is prepended; it now requires
  the head to be a declared `enum` or a prelude enum, so `import Nothing::{AtAll}`
  is reported rather than silently bound to nothing. A path naming a sibling inline
  `module { }` block (which a block cannot see) says exactly that, instead of
  claiming the imported name is an enum variant. Under `export import` that claim
  was doubly wrong: it named a `const` or a `func` as a variant, and advised
  dropping the `export`, which only exchanged the error for the silence.

## [1.75.1] - 2026-08-23

### Fixed
- `semantic`, `codegen`: an `if`/`else` in value position now carries its context
  into its arms, the way a `match` always has. The arms were typed against
  nothing, so an arm naming no type of its own (a bare `None`, an untyped
  integer literal) had nothing to resolve against even when the `val` it
  initialized was annotated or the parameter it was passed to was typed. The two
  spellings of one computation disagreed: `match n { 0 => None, _ => Some(4) }`
  compiled where `if n > 0 { Some(4) } else { None }` did not, and the diagnostic
  advised annotating the target, which did not help. The type checker and HIR
  lowering both mirror `match` now: the arm hint is the caller's expected type
  if there is one, else the first arm's type once known.

## [1.75.0] - 2026-08-23

### Added
- `semantic`: the implicit prelude. Every module now begins with `Option`,
  `Result`, their variants `Some` / `None` / `Ok` / `Err`, and `println` / `print`
  in scope with no `import` of any kind, so `Some(n)` and `Err(e)` read bare in
  value and pattern position alike. Module resolution seeds each module's import
  scope with the prelude's variants (the same table an explicit
  `import Option::{Some}` fills), so nothing after that pass learns a new concept.
- `parser`: `@no_prelude`, written on a file's first line, opts that file out of
  the prelude. It is rejected after a declaration and inside a `module { }` block,
  which is not a file (`ParseError::MisplacedNoPrelude`). On a non-root file it
  drops that file's bindings; on the root it also drops the prelude's declarations
  from the whole program, since the merged namespace is flat.
- `infra`: `ast-types` gains `Item::NoPrelude`, a parse-only marker consumed by
  module resolution like `Item::Import` and `Item::Module`.
- `semantic`: `module-resolution` gains the public `PreludeVariant` input and
  reports the root file's opt-out as `ResolvedProgram.no_prelude`. The prelude's
  contents are injected by the driver for the same reason the parser is: a
  feature slice may not reach into another one.

### Changed
- `infra`: `neurc`'s prelude module became a `Prelude` value: one parse supplies
  both the declarations it prepends and the variant names it hands to module
  resolution, so `prelude.nr` stays the single place the prelude's contents are
  stated.
- `docs`: a variant import of a prelude name is now redundant rather than
  required. An explicit import of one still wins over the implicit binding, as
  does a local declaration of the same name: neither is a collision.

## [1.74.0] - 2026-08-23

### Added
- `parser`: inline `module Name { ... }` blocks. A block groups items inside one
  file and is a module in every sense a `.nr` file is one: its items are private
  unless written with `export`, a qualified path reaches into it, an `import` binds
  from it, and blocks nest. `parse_program` now delegates to a shared item-list
  parse that runs to end of input at file level and to the closing brace inside a
  block, so a block's body is parsed by exactly the code the file around it is.
- `parser`: `export import` re-exports. `export` before an `import` marks the
  declaration as a re-export instead of being rejected, and is now rejected on a
  `module` block instead: an inline module's name is reached only from the file
  that declares it.
- `infra`: `ast-types` gains `ModuleDef` / `Item::Module` and `ImportDef.exported`.
  Both are consumed by module resolution, so no pass after it sees either.
- `semantic`: a re-exported name is reachable *through* the module that re-exported
  it. A facade may re-export what another facade re-exported, and an `as` rename is
  undone on the way through: the program is built with the declaration's own name.

### Changed
- `semantic`: module resolution registers each inline block as a module of its own
  rather than special-casing it, so the visibility rule, the flat merge, the
  collision check, and the `ModuleId` stamp reach a block unchanged. A block
  resolves paths against the containing file's directory, holds no file children,
  and wins over a same-named file beside it, the rule a locally declared type
  already follows.

### Fixed
- `parser`: a `type` alias declared beside an inline block is expanded inside it,
  and a trait's default methods are injected into impls written inside one. Both
  are parse-time erasures, so they stay file-scoped rather than stopping at a brace.

### Known limitations
- An inline block buys a private *surface*, not a private namespace: its items
  still collide with same-named declarations elsewhere in the program, because the
  merge is still flat.
- Only an item can be re-exported. `export import` naming a module or an enum
  variant is an error rather than a silent no-op.
- A nested block reaches its own children and the declaring file's siblings, not
  its parent's other blocks: there is no `super`.

## [1.73.0] - 2026-08-22

### Added
- `parser`: `export` visibility markers. A `func`, `struct`, `enum`, `trait`,
  `const`, or `newtype` declaration is private to its own module unless written
  with `export`, and each struct field carries the marker independently. An
  exported struct may still keep a field to itself. `export` goes between any
  `@derive(...)` attributes and the item keyword. It is rejected on an `impl`
  block (which declares no name of its own), on a `type` alias (expanded at parse
  time, so nothing of it survives to be reached), and on an `import`
  (`export import` re-export is a later item).
- `semantic`: struct field visibility. From another module a private field can be
  neither read nor assigned, listed in a struct literal, bound by destructuring,
  nor copied through the `..base` update form, which supplies every field the
  literal did not list. A monomorphized generic instance inherits its template's
  field visibility. New `PrivateField` diagnostic.
- `infra`: `module-resolution` enforces item visibility. It is the last pass that
  knows both which file declared a name and which file reaches for it, so the
  qualified-path and import routes are gated through one check; a module naming
  itself always passes, and `mod::Type::member` gates the type, since a method or
  a variant carries the visibility of the type it belongs to. New `PrivateItem`
  diagnostic.
- `infra`: `ast_types::ModuleId`. The merge is flat, so the file a declaration
  came from is otherwise unrecoverable downstream, and field visibility needs
  both it and the receiver's type. Module resolution stamps each `FunctionDef`,
  `StructDef`, `ImplDef`, and `ConstDef`; the parser alone leaves 0, so a
  single-file program is one module and the rule is inert there. HIR lowering and
  both backends still see nothing of modules.

## [1.72.1] - 2026-08-18

### Fixed
- `ci`: bounded the Linux LLVM install. GitHub's Ubuntu runners reach
  `archive.ubuntu.com` through an Azure mirror list that intermittently
  blackholes connections, and apt applies no network timeout by default, so
  `apt-get update` could wait indefinitely, so the Benchmark Regression and Test
  Suite jobs sat in "Setup LLVM 20" for over an hour without failing. The
  composite action now writes an apt config with fetch retries and 20s
  transport timeouts, waits up to five minutes for the dpkg lock instead of
  aborting on it, and runs each apt invocation through a bounded three-attempt
  retry that repairs a half-unpacked dpkg state between tries. `wget` of the
  LLVM signing key is bounded the same way.
- `ci`: every job now carries a `timeout-minutes` cap. The GitHub default is six
  hours, so a stalled step previously burned the whole budget before anyone saw
  a red X.

## [1.72.0] - 2026-08-18

### Added
- `parser`: `import` declarations, in every form the module system specifies:
  `import math`, the explicitly relative `import ./utils::io`, the name list
  `import math::{sqrt, sin}`, the renames `import math::sin as sine` and
  `import math::sqrt as root`, the module alias `import math::matrix as mat`, and
  variant imports `import Option::{Some, None}`. New `Item::Import(ImportDef)`
  carries the written syntax and nothing more: whether a path segment names a
  module file, an item inside one, or an enum is a question about the file system,
  so module resolution answers it.
- `infra`: import binding in `module-resolution`. The new `imports.rs` walks each
  import's path greedily as modules and binds its selection against however far
  that reached, producing one `ImportScope` per file: module aliases, item
  renames, and variant bindings. An import's path is a discovery chain like any
  other, and each `{...}` entry extends it, so an import pulls its module into the
  build when no qualified path reaches it and a listed name may be a child module
  (`import ./utils::{io}`) as easily as an item. The rewriting pass consults the
  scope of the module it is walking, which is the one place the slice is not flat:
  two modules may bind one name differently, while one module may not bind one name
  twice.
- `parser`: unqualified variant patterns. A bare `Some(n)` parses as the new
  `Pattern::UnqualifiedEnum`, which module resolution rewrites into `Pattern::Enum`
  against the importing file's table; a payload-less `None` is written exactly like
  a catch-all binding, so it arrives as `Pattern::Binding` and is rewritten by the
  same table. A variant pattern no import accounts for is reported rather than
  silently read as a binding.
- `docs`: `examples/modules/imports.nr` demonstrates every import form over the
  existing `geometry` / `shapes` modules (exit code `40`), and the
  `examples/showcase/telemetry/` program now names its three modules through a name
  list, a rename, a module alias, and a variant import alongside structs, generics,
  arrays, `Vec<T>`, `Option`, and enums (exit code `75`, unchanged).

### Changed
- `docs`: the modules language reference gains an "Importing" section and the
  import diagnostics; the README, `docs/README.md`, and CONTRIBUTING no longer say
  there is no `import`.

## [1.71.0] - 2026-08-16

### Added
- `infra`: multi-file compilation. Every `.nr` file is a module and a directory
  holding a `mod.nr` is a module with children, so a program can span files and
  directories. The new `compiler/module-resolution` slice expands the root file
  into one item list: `resolve_program(root, parse)` loads each reachable module,
  verifies every qualified path against the module that owns the name, and strips
  the qualifier. Semantic analysis, HIR lowering, and both backends are unchanged
  and they still see a single-file program.
- `infra`: reference-driven module discovery. There is no `import` yet, so
  writing a qualified path is what pulls a module into the build:
  `math::sqrt`, `utils::io::read`, `geometry::Point` in value and type position
  alike. A directory of unrelated single-file programs therefore still compiles
  one program at a time. A leaf `math.nr` has no children; only a `mod.nr`
  directory opens a level, and a directory named in a path but missing its
  `mod.nr` is an error rather than a silent miss. A locally declared type wins
  over a same-named file, so `Point::new` keeps meaning the associated function.
- `parser`: paths accept more than two segments (`utils::io::read`) and type
  annotations accept a module qualifier (`geometry::Point`). No AST node changed
  The qualifier rides inside the identifier until module resolution splits and
  erases it, and the `::<` turbofish check still wins at every step.
- `tests`: `compiler/neurc/tests/modules.rs` compiles and runs multi-file
  programs end to end: a sibling module supplying functions, structs, methods
  and constants; a directory module and its child; two modules referencing each
  other; a module enum matched from the root, plus the three module
  diagnostics. The slice carries its own unit tests against a stub parser.
- `docs`: `docs/language-reference/modules.md`, the `examples/modules/` teaching
  program (exit `40`), and the `examples/showcase/telemetry/` cumulative
  showcase (exit `75`) combining modules with structs, methods, a generic
  function, arrays, `Vec<T>`, an enum, `match`, and `??`.

### Changed
- `neurc`: `check` and `compile` no longer parse the input themselves; both call
  `resolve_modules`, which hands `syntax_parsing::parse` to the resolver. The
  parser is injected rather than imported because a feature slice may not depend
  on another, and neurc is the one place the two meet. `check` now reports how many
  modules were loaded.
- `tests`: the example manifest accepts `module` in place of an exit code,
  marking a non-root module that is compiled as part of its root rather than on
  its own.

### Known limitations
- Modules share one flat namespace: a name declared by two loaded modules is a
  reported collision naming both files, not a silent winner. Per-module privacy
  needs `export`, which lands with the visibility item, as do `import`, inline
  `module { }` blocks, and re-exports.
- A `match` pattern takes the bare enum name (the flat namespace makes it reach);
  a module-qualified trait in `impl` / `dyn` position and the functional-update
  form `mod::Point { x: 1.0, ..base }` do not parse.
- Merged modules share one span space, so a panic diagnostic from a non-root
  module reports a position in the root file's coordinates, the same
  approximation the implicit prelude already carries.

## [1.70.0] - 2026-08-13

### Added
- `codegen`: error-path outlining. Every panic-family failure path (`panic`,
  `assert`, `unreachable`, and the array / `Vec` bounds, string-slice bounds, and
  UTF-8 codepoint-boundary guards) is emitted into a module-private cold
  function (`cold noreturn noinline minsize`), leaving a single call behind at
  the failure site. The diagnostic machinery is several `write(2, …)` calls plus
  `abort()` plus the string globals they reference, and it previously sat inline
  between the guard branch and the code that follows it, at every check. Thunks
  are deduplicated by their rendered diagnostic text, so the copies
  monomorphization makes of one generic body share a single thunk.
- `codegen`: `!prof` branch weights on every guard branch and on the `-O0`
  integer-overflow check, marking the failure edge as the improbable one so block
  placement keeps it off the fall-through path. The overflow check is weighted
  but not outlined: its trap block is a single `llvm.trap`, so a call would
  trade one instruction for another.
- `tests`: `compiler/neurc/tests/cold_outlining.rs` drives a failure through an
  outlined thunk at both `-O0` and `-O2` in programs combining collections,
  structs, methods, enums, and `match`, asserting the diagnostic text and the
  abort are unchanged, and that a runtime `panic` message, which travels to its
  thunk as a `(ptr, len)` pair rather than being baked in, still prints in full.

### Changed
- `codegen`: `abort` is declared `cold` alongside `noreturn`. A block whose
  terminator is `unreachable` is only treated as unlikely-executed by LLVM's
  placement heuristics when the call preceding it is itself marked cold.

## [1.69.0] - 2026-08-03

### Added
- `parser`: the error-propagation operator `?`. `expr?` unwraps an `Option<T>` /
  `Result<T, E>` to its success payload, or leaves the enclosing function
  immediately carrying the failure variant (`None` / `Err(e)`) on. It is postfix
  and binds as tightly as a call, so `f(x)? + 1` adds to the unwrapped payload
  and `parse(s)?.field` reads a field of it. New `TokenKind::Question`, and logos'
  longest-match rule keeps `??` a single coalescing token.
- `semantic`: `?` requires the enclosing function to return the same fallible
  enum the operand is (`TryOutsideFallibleFunction`), and the operand itself to
  be an `Option` / `Result` (`TryOnNonFallible`). A `Result`'s error must already
  be the function's error type. The error is propagated as-is, with no implicit
  conversion, so a mismatch is an ordinary type error, resolved explicitly.
  Success payloads are unconstrained: `?` on a `Result<bool, E>` inside a
  `-> Result<i32, E>` function is fine.
- `docs`: `examples/operators/error_propagation.nr` and
  `examples/showcase/sample_audit.nr`, which propagates a validation error with
  `?` out of a `for`-in loop body alongside a `@derive(Copy)` struct with a
  `&self` method, arrays, `match`, `val-else`, and `??`.

### Changed
- `codegen`: unchanged. `?` desugars during HIR lowering into a two-arm `match`
  whose failure arm is a block terminating in a `return`, so both backends stay
  unaware of the operator, the same treatment `??` received.

## [1.68.3] - 2026-07-31

### Removed
- `ci`: the Dependabot configuration. It proposed bumps to the newest release of
  every dependency regardless of what the pinned toolchain supports, so
  dependency updates are made by hand from now on.

## [1.68.2] - 2026-07-31

### Fixed
- `tests`: the integration suite located the `neurc` binary by walking two
  directories up from the test executable, which hard-codes Cargo's legacy
  `target/<profile>/deps/` layout. Under Cargo's build-dir layout test binaries
  live elsewhere, so every compile-and-run test aborted with
  `Failed to execute neurc: NotFound` on Linux, macOS, and Windows alike. All
  fifteen lookups now use `env!("CARGO_BIN_EXE_neurc")`, Cargo's documented,
  layout- and platform-independent path to the built binary.
- `tests`: added an architecture test that fails if any `neurc` integration test
  reintroduces a `current_exe()`-derived compiler path.

### Documentation
- Added a Windows (MSVC) installation section to the getting-started guide,
  covering the LLVM 20 development-build requirement, the `/MD` CRT variant, the
  x86-only target set, and the matching troubleshooting entries. The guide now
  covers every platform CI builds and releases for.

## [1.68.1] - 2026-07-31

### Fixed
- `semantic`, `codegen`: a **nested** trailing `if`/`else` is now the value of the
  block that contains it. Only the function-body tail recognised a trailing `if` as
  value-producing, so an `if` written as the last thing inside another block (an
  if-branch, a bare block, a block with statements before it) lowered as a plain
  statement and whatever it evaluated to was discarded:

  ```neuro
  func classify(c: i32) -> i32 {
      if c <= 0 { 7 } else { if c > 50 { 3 } else { c } }   // returned garbage
  }
  ```

  The same shape returning a generic enum constructed the right variant with a
  **zeroed payload**, because a branch that is not a value position never inherits
  the enclosing function's return instance and so lowered against the erased
  template. Both are the one defect. The checker also typed such an `if` as `void`,
  making `val r = if a { x } else { if b { y } else { z } }` a spurious type error.

  The promotion now lives in exactly one place: hir-lowering, for the function-body
  tail and for every nested block alike, and the backend's separate copy of the rule
  is gone.

- `semantic`: a function may now be **called before it is defined**. Free-function
  signatures were registered by the body-checking pass itself, which runs in source
  order, so any forward reference was `undefined function` and mutual recursion could
  not be written at all:

  ```neuro
  func is_even(n: i32) -> bool { if n == 0 { true } else { is_odd(n - 1) } }
  func is_odd(n: i32) -> bool { if n == 0 { false } else { is_even(n - 1) } }
  ```

  Every other item kind (structs, enums, traits, constants) was already
  order-independent, and the LLVM backend already pre-declared every signature; only
  the type checker insisted on definition-before-use. Signatures are now registered in
  their own pass ahead of any body check.

- `codegen`: a loop no longer grows the stack once per iteration. Every local binding and
  every result or scratch slot was `alloca`'d at the current builder position, so a slot
  inside a loop body was allocated again on each pass and an ordinary counted loop
  segfaulted once it ran long enough:

  ```neuro
  mut i = 0
  while i < 2000000 {
      val v = i % 2      // one fresh stack slot per iteration
      i = i + 1
  }
  ```

  `mem2reg` could not rescue it, because the pass only promotes allocas already in the entry
  block, so the crash reproduced at every optimization level, `-O0` through `-O3`. All
  such slots now go through a new `entry_alloca`, which allocates in the function's entry
  block and leaves the initializing store where it was. Recursion is unaffected (each call
  gets its own frame), and the loops become promotable, so they optimize as well.

- `codegen`: every `unsafe` block in the LLVM backend carries a `// SAFETY:` rationale
  naming the bound that makes its pointer arithmetic in-range.

### Known Issues
- `codegen`: a `&string` produced by `.slice(range)` and **returned from a function**
  points into the callee's dead frame, so a later call can clobber it. Pre-existing at
  v1.68.0 (verified against a clean tree). Consuming a slice in the function that produced
  it is correct; only returning one across a call boundary is affected. The real fix is to
  give `&string` the by-value `{ ptr, i64 }` representation the string ABI already
  documents, which is an ABI change and gets its own pass. This is also why the one
  `slice.slot` allocation is deliberately left out of the entry-block hoisting above. The
  code comment there explains it.

- `tests`: dropped an internal spec-section marker from a parser test comment, which
  the documentation hygiene check rejects.

## [1.68.0] - 2026-07-31

### Added
- `semantic`: `val-else` binding: `val PATTERN = value else |binding| { ... }`
  unwraps a refutable pattern or leaves the enclosing scope.

  ```neuro
  func doubled_or_error(raw: i32) -> i32 {
      val Result::Ok(value) = parse(raw) else |err| { return err }
      value + 1        // `value` is in scope for the rest of the block
  }
  ```

  The pattern's bindings live for the **rest of the enclosing block**, not just one
  arm, the difference from a one-armed `match`, and the reason the construct exists.
  The `else` branch must **exit the scope** (`return`, `break`, `continue`,
  `panic(...)`, `unreachable()`); one that can fall through is rejected with
  `ValElseMustDiverge`, which is what guarantees the binding is initialized on the
  path that continues.

  The optional `else |name|` is a dedicated production, **not** a closure literal, and
  what it names is decided by the scrutinee's type: a `Result<T, E>` binds the `Err`
  payload, an `Option<T>` binds nothing (only `|_|` or a bare `else` is accepted,
  `None` is empty, so a named binding is `ValElseBindingOnOption`), and any other enum
  binds the whole scrutinee, unmodified, for the else branch to discriminate with a
  nested `match`. Because `break` counts as leaving the scope, `val-else` is also the
  natural drain loop:

  ```neuro
  loop {
      val Option::Some(v) = next(i) else { break }
      total = total + v
      i = i + 1
  }
  ```

  Parsing keys off the two-token marker `val Name::`. A binding name is always
  followed by `:`, `=`, or a newline, so `val Point { x, y } = p` still desugars as a
  struct destructure. The pattern, its success test, and its bindings reuse the `match`
  machinery unchanged (`Pattern`, `HirMatchTest`, `HirMatchBinding`); the one new node
  is `Stmt::ValElse` / `HirStmt::ValElse`, a *statement* rather than a `Match` variant
  precisely because its bindings outlive it.

### Known Issues
- `docs`: a function returning a generic enum from a *nested* `if`/`else` tail
  constructs the right variant with a zeroed payload. Pre-existing at v1.67.0 (verified
  against a clean tree) and independent of this release; the examples use the
  early-`return` form as the workaround. Fixed in 1.68.1.

## [1.67.0] - 2026-07-28

### Added
- `semantic`: `??` full implementation: the operator unwraps an `Option<T>` or
  `Result<T, E>` to its payload and otherwise evaluates a fallback.

  ```neuro
  val present = lookup(1) ?? 0        // the Some payload
  val absent  = lookup(7) ?? 5        // 5, the fallback
  val failed  = divide(1, 0) ?? 4     // 4, the Err payload is discarded
  val chained = lookup(7) ?? lookup(1) ?? 99
  ```

  The expression's type is the unwrapped payload `T`, and the fallback must produce
  that `T`. For a `Result` the error payload is discarded: `??` says "I do not care
  why it failed, use this instead"; `match` remains the way to inspect it. The
  fallback is **lazy**: it is only evaluated when the left operand is absent or
  failed. `a ?? b ?? c` associates right-to-left, so every operand but the last must
  itself be fallible.

  `??` had been tokenized and parsed since v1.19.0 purely to pin its associativity;
  it is now type-checked and executable.

### Changed
- `semantic`: `check_binary_expr` routes `??` to `check_null_coalesce` before the
  shared operand check. `??` is the one binary operator whose operands are not
  symmetric: the right side is typed by the left's *payload*, not by the left, so
  the general path would have typed a bare fallback literal as an `Option`.
- `parser`/`codegen`: no change. HIR lowering desugars `lhs ?? fallback` into a
  two-arm `match` (success-tag test binding payload slot 0; wildcard → fallback), so
  no HIR node was added and neither backend learned anything about `??`. The
  fallback's laziness comes free from the per-arm basic-block chain the backend
  already emits for `match`.

### Removed
- `semantic`: the `OperatorNotYetSupported` diagnostic. `??` was its only user.

## [1.66.1] - 2026-07-28

### Fixed
- `codegen`: a `loop` in tail position (the function's implicit return) spun forever
  instead of exiting on `break`. Binding the same loop to a `val` and returning that
  worked, so the defect was in the tail path.

  ```neuro
  func count_to(n: i32) -> i32 {
      mut i: i32 = 0
      loop {
          if i == n { break i }
          i += 1
      }
  }
  ```

  Root cause: `loop` had two AST shapes, `Stmt::Loop` in statement position and
  `Expr::Loop` in value position, while every "is the trailing statement
  value-producing?" test in the pipeline keys on `Stmt::Expr`. A trailing `loop` was
  therefore lowered as a discard-value statement, and the backend terminated its exit
  block with `unreachable`, which emits no instruction at `-O0` and leaves the `break`
  target as a jump to itself.

  `Stmt::Loop` and `HirStmt::Loop` are removed. `Expr::Loop` is the sole loop node and
  carries the label; a statement-position `loop` parses to `Stmt::Expr(Expr::Loop)`, so
  every tail-value site sees it with no special case.

### Changed
- `semantic`: a `loop` that no `break` targets now takes its context's expected type.
  Such a loop never reaches its exit block, since it runs forever or leaves via `return`, so
  it satisfies any declared return type, the same divergent contract the panic-family
  builtins carry. This keeps `func f() -> i32 { loop { ... return x } }` valid now that a
  trailing `loop` is checked as the implicit return.
- `parser`/`semantic`/`codegen`: split the nine largest modules along the seams they
  already had, with no behaviour change. `type_checkers/expressions.rs` and
  `declarations.rs`, `hir-lowering/expressions.rs`, `codegen/collections/maps.rs`, and
  the parser's `items.rs` and `statements.rs` each become a directory (or a set of
  siblings) holding one module per category, with the dispatch left in place. The three
  largest test modules are split by subject the same way.

## [1.66.0] - 2026-07-28

### Added
- `semantic`/`codegen`: `checked_add`, `checked_sub`, and `checked_mul` on every integer
  type. Each takes one same-typed argument and returns `Option<T>` over the receiver's
  own type: `Option::Some(result)` when the arithmetic fits, `Option::None` when it
  would overflow, so an overflow is reported to the caller instead of wrapping,
  clamping, or trapping.

  ```neuro
  val a: u8 = 200
  val total: u8 = match a.checked_add(100u8) {
      Option::Some(v) => v,
      Option::None => 0u8          // 300 does not fit in a u8
  }
  ```

  The result is the ordinary monomorphized prelude `Option<T>`, built through the same
  helper the fallible collection readers use, so it deconstructs with `match` and passes
  to any function taking that instance. Codegen is branchless: the LLVM
  `{s,u}{add,sub,mul}.with.overflow` intrinsic's overflow bit selects between the two
  variants, with signedness taken from the receiver type.

### Fixed
- `codegen`: the `mlir-backend` slice builds again under `--all-features`. Its HIR type
  mapping did not cover the `Collection` variant added with the standard collections, and
  because the crate compiles only behind the off-by-default `mlir` feature, the breakage
  surfaced on CI rather than in a default build. Collections now map to `!llvm.ptr` like
  every other aggregate, with a regression test pinning it.

## [1.65.1] - 2026-07-27

### Fixed
- `codegen`: an unsuffixed literal is emitted at the type the frontend resolved for it
  instead of the suffix default. `take(0.75)` where `take` wants `f32` no longer emits a
  `double` the LLVM verifier rejects, and the same applies in return position
  (`func half() -> f32 { 0.5 }`) and to integers reaching an `i64`/`u8` parameter.
- `parser`: a struct literal is accepted inside a delimiter pair in a guarded header,
  `match grid.get(Point { x: 3, y: 4 }) { ... }`, and the same in `if`, `while`, and both
  `for` forms. The guard that keeps `if x {` from reading `x {` as a struct literal is now
  lifted inside `( ... )` and `[ ... ]`, where a `{` is unambiguous, and restored on the
  way out: it is scoped rather than assigned, so nesting no longer drops it.
- `codegen`: a struct can be a free function's parameter and return type. The type mapper
  holds a struct-layout table, so a struct also works as a *field* of another struct, and
  a return-position `impl Trait` yielding a struct now compiles. A by-value `Drop`
  parameter of a free function is destroyed at function exit, as it already was for
  methods.
- `codegen`: chained field reads (`o.inner.v`): an intermediate struct value is read
  with `extractvalue` rather than requiring a named binding to address.
- `semantic`: a move in a tail (implicit-return) expression is no longer reported as a use
  of the value it moved itself. The trailing expression was type-checked twice; it is now
  checked once, against the declared return type, which also stops tail-expression
  diagnostics from being emitted twice.

## [1.65.0] - 2026-07-27

### Added
- `semantic`, `codegen`: standard collections: `Vec<T>`, `HashMap<K, V>`, and
  `BTreeMap<K, V>`. They are specified as library types, but the language exposes no
  allocator and no raw pointers, so nothing in `.nr` source could implement them: all
  three are compiler-known, with a new `Type::Collection { kind, args }` in semantic
  analysis, `HirType::Collection` + `HirExprKind::CollectionNew` in the HIR, and a
  `codegen/collections/` module in the backend. None is `Copy`: assignment moves them,
  and each frees its buffer at scope exit.
  - `Vec<T>`: `Vec::new()`, `push`, `pop`, `get`, `len`, `clear`, `v[i]` read and write,
    and `for x in v`. Indexing is bounds-checked in *every* build, unlike `[T; N]`, whose
    length is a compile-time constant the optimizer can fold.
  - `HashMap<K, V>`: open-addressed with linear probing over `{ state, key, value }`
    slots, a power-of-two capacity, tombstoned removal, and a rehash at a 3/4 load factor
    measured on occupied slots, so a table churned by insert/remove reclaims its
    tombstones instead of growing its probe runs without bound.
  - `BTreeMap<K, V>`: key-sorted slots with binary-search lookup, so its entries are
    ordered. `keys()` returns a `Vec<K>`, ascending for the ordered map, which is how
    both maps are iterated.
  - Elements and values may be any `Copy` type or `string`. Keys are int-like or `string`
    (the compiler supplies equality, order, and hash), or a struct that supplies them
    itself via `impl PartialEq` plus `impl Hashable` or `impl Comparable`.
- `semantic`: `Hashable`, a compiler-known lang-item trait like `Drop` and the operator
  traits, holding exactly `func hash(&self) -> u64`. Write the `impl`, never a `trait`
  declaration.
- `semantic`: `OrderedF32` / `OrderedF64` in the prelude: validating wrapper structs whose
  `new` panics on NaN. A raw float key is now rejected with a diagnostic naming them:
  IEEE-754 comparison is a partial order, so a map keyed on a raw float could hold a key it
  could never find again.
- `tests`: `compiler/neurc/tests/collections.rs`, with 18 end-to-end tests covering the method
  surface, `Option`-returning readers, growth and tombstone churn, ordered iteration, struct
  keys, `OrderedF32` keys, the move rule, and the bounds panic.
- `docs`: `examples/types/collections.nr` (exit 101) and
  `examples/showcase/inventory_ledger.nr` (exit 179), the latter combining all three
  collections with `impl` methods, an enum + `match`, `Option` matching, and arrays.

### Changed
- `codegen`: the drop machinery is no longer struct-only. `DropEntry` carries a
  `DropTarget` (a user `impl Drop for T`, or a collection whose buffer is `free`d) so a
  collection binding is destroyed through the same flag-guarded, move-aware path.
- `codegen`: `codegen_enum_construct` was split so `codegen_enum_value` can build a tagged
  union from already-evaluated values, which is how a fallible collection reader returns
  its `Option<T>`. The codegen context gained an enum variant-order table so a synthesized
  construction resolves `Some` / `None` by name rather than assuming a declaration order.

## [1.64.1] - 2026-07-26

### Changed
- `docs`: README trimmed to a shop window. The "Current Capabilities" table went from
  30 rows, several of them paragraph-length, to 14 one-line rows grouped by area; per-feature
  detail now lives in `docs/` and this changelog. The alpha memory-model warning was cut
  to three lines and given an explicit removal trigger. The status line no longer
  enumerates sub-phases: the Quick Roadmap table is the single public statement of
  progress, and the table of contents anchor that pointed at it was broken and is fixed.
- `docs`: the speculative `Tensor<f32, [784, 128]>` / `@grad(model)` snippet was replaced
  with `examples/showcase/closures.nr`, which compiles, links, and exits 90. README code
  blocks are now sourced from runnable example files only; unimplemented features are
  described in prose pointing at the roadmap.
- `ci`: `tools/check_docs_consistency.py` replaced by `tools/check_docs_hygiene.py`. The
  old gate existed only to keep three hand-written copies of the test total in agreement
  with each other. The new gate scans every tracked text file and fails on a hard-coded
  test count, a hard-coded workspace version in prose, a reference to a gitignored
  local-only path, or an internal spec-section marker.
- `docs`: the README test-count badge became a CI status badge. The workflow result is
  the only test claim that cannot go stale. Counts removed from `docs/README.md` and
  `docs/getting-started/installation.md` (which still said 806).

### Fixed
- `infra`: stripped internal spec-section markers that the closures work reintroduced
  into six tracked files. They resolve only against a document that is not published.

## [1.64.0] - 2026-07-26

### Added
- `parser`, `semantic`, `codegen`: **`Option<T>` and `Result<T, E>`.** The standard
  library's absence and failure types are now available in **every program without a
  declaration**: the compiler prepends an implicit prelude holding
  `enum Option<T> { Some(T), None }` and `enum Result<T, E> { Ok(T), Err(E) }`. A program
  that declares its own `Option` or `Result` shadows the prelude entry. Construct with
  `Option::Some(3)` / `Option::None` / `Result::Ok(v)` / `Result::Err(e)`, deconstruct with
  `match`, and pass or return them across functions and struct fields.
- `parser`, `semantic`, `codegen`: **Generic enums.** An enum may take type parameters
  (`enum Slot<T> { Filled(T), Vacant }`, `enum Tagged<T, U> { Left(T), Right(U) }`). The
  machinery `Option` and `Result` are built from. Each distinct set of type arguments is
  monomorphized into its own nominal tagged union, so `Slot<i32>` and `Slot<i64>` are
  different types with their own payload widths and no runtime cost. Type arguments come
  from the expected type, from the payload (`Slot::Filled(4)` gives `T = i32`), or from the
  enclosing function's declared return type, the last of which is what makes the common
  fallible shape work, where a tail `if` branch has no other context:
  `func divide(a: i32, b: i32) -> Result<i32, i32> { if b == 0 { Result::Err(1) } else { Result::Ok(a / b) } }`.
  A `match` pattern names the base enum and binds payloads at the scrutinee instance's
  concrete types.
  - Diagnostics: a construction no context can complete, a generic enum's bare name used as
    a type, a wrong type-argument count, and a payload that is not a scalar (e.g.
    `Option<string>`) each report a clear, located error.
  - Not yet supported (planned): unqualified variant names (`Some(x)`), which arrive with
    the module system's prelude imports; the `?` and `??` operators; `impl` blocks on enums,
    and therefore helper methods such as `.map_err`; non-scalar payloads
    (`Option<string>`, `Option<Point>`); and lifetime parameters on an enum.
- `tests`: `examples/types/option_result.nr` (focused walkthrough of both types plus a
  user-declared generic enum) and `examples/showcase/sensor_pipeline.nr`, a lookup that may
  find nothing and a validation that may fail, combined with structs + `impl` methods, a
  borrowed struct parameter, arrays + `for`-in, a generic function used at two type
  arguments, and a guarded `match` arm.

### Fixed
- `codegen`: a `return` operand inside a function body was lowered to HIR without its
  contextual type (the lowering never recorded the body's declared return type), so an
  unsuffixed integer literal in `return 1` was typed `i32` regardless of the declared
  return type.

### Added (previously unreleased)
- `tests`: `examples/showcase/scan_guard.nr`, covering deterministic `Drop` and labeled loop breaks
  had showcase coverage nowhere, so both were only ever exercised in isolation. The new
  program runs two `Drop` guards over a shared `&mut i32` while a labeled `break` exits two
  nested loops at once, asserting the destructors still fire on that path, and combines it
  with a `Copy` struct + `&self` method, array indexing, and `match` range patterns.
- `tests`: the architecture tests now cover `mlir-backend` and `neuro-hir`, which were
  absent from every slice list and so were never checked for cross-slice imports or a
  present `CONTEXT.md`.

### Fixed (previously unreleased)
- `docs`: corrected claims that no longer matched the compiler. Operator overloading was
  documented as unsupported, trait bounds as unenforced, turbofish as unavailable, and
  generics/higher-order functions as unimplemented. All have shipped. Struct return types
  are now described accurately (rejected for free functions, allowed for associated
  functions and methods), as is consuming `self` (rejected only on non-`Copy` structs).
- `docs`: the quick-start feature summary was frozen at sub-phase 1D and omitted the type
  system, generics, traits, dispatch, closures and ownership; the README binary path in the
  usage example pointed at the wrong directory.

## [1.63.1] - 2026-07-25

### Fixed
- `codegen`: The MLIR scaffold (`mlir-backend`, feature `mlir`) failed to compile after
  closures landed: `lower_program`'s `HirItem` match did not cover the new
  `HirItem::Closure` variant. Lifted closures now emit a `func.func` declaration whose
  implicit first parameter is the captured-environment pointer, matching the LLVM
  backend's calling convention for `__closure_N`.

---

## [1.63.0] - 2026-07-24

### Added
- `parser`, `semantic`, `codegen`: **Closures and lambdas.** Anonymous callable values with
  the `|params| body` syntax: `|x: i32| x * x` (single-expression), `|x: i32| -> i32 { ... }`
  (block body with an explicit return type), the zero-parameter `|| expr`, and the `move`
  capture prefix. A closure captures the free variables its body reads from the enclosing
  scope **by value** (they must be `Copy` this phase); the captured variable stays usable
  afterwards because it is copied, not moved. Closure and function values have the type
  `(T1, ...) -> R`, so a **higher-order function** can take one as a parameter and call it:
  `func apply(v: i32, f: (i32) -> i32) -> i32 { f(v) }`. Each closure compiles to a
  `{ function pointer, environment pointer }` value with no heap allocation.
  - Diagnostics: capturing a non-`Copy` value, assigning to a captured variable, an
    unannotated parameter, and a block body without a return type each report a clear,
    located error.
  - Not yet supported (planned): closure parameter-type inference (`|x| x*x` without an
    annotation), passing a closure to a *generic* higher-order function `f<T, U>(.. : (T)->U)`,
    the `Fn`/`FnMut`/`FnOnce` distinction with by-reference/mutable/`move`-of-owned capture,
    and returning or storing a closure so it escapes its defining scope.

---

## [1.62.3] - 2026-07-19

### Fixed
- `semantic`: `__` is now reserved for compiler-generated symbols. Methods live in the flat
  function table as `Receiver__method` and the backend recovers a method's receiver by
  splitting that symbol on `__`, so the separator has to appear exactly once. Two things
  could break the property: a monomorphized *function* instance carried its own `__` marker
  (`identity__g_i32`), and a user-declared name was free to contain one. The instance marker
  is now the single-underscore `_g_` already used for generic-struct instances
  (`identity_g_i32`), and any declared name containing `__` is rejected with
  `ReservedNameSeparator`. Without this, a generic method on a generic struct, the next
  combination on the way, could have minted a symbol already spoken for.
- `tests`: `type_checkers/tests/{decl,expr,stmt}_tests.rs` were never declared as modules, so
  ~40 type-checker tests had not run since they were written. Declared them (all pass) and
  deleted the empty `stmt_tests.rs` stub.
- `lexer`: added `dyn` to the editor grammar's keyword pattern, and `f16`/`bf16` to its
  primitive-type and numeric-suffix patterns. All three were in the lexer but unhighlighted.

### Added
- `tests`: `lexical-analysis/tests/tmlanguage_sync.rs` links the lexer to the editor's
  TextMate grammar, which nothing in the build referenced before. It scans `tokens.rs` for
  `#[token("…")]` literals and fails when a keyword is absent from the grammar, so a new
  keyword can no longer land silently unhighlighted. Keyword words only: string-body and
  escape rules still need hand-updating, which is what the coming stateful-lexer rewrite for
  string interpolation will touch.

### Changed
- `docs`: `docs/compiler/components/semantic-analysis.md` described a three-pass type checker
  and separately claimed single-pass checking; `check_program` has run many more passes than
  that for several sub-phases. Replaced with the real pass table (including the lettered
  sub-passes) plus a section on method-name mangling. `docs/README.md` gave three different
  answers about the active sub-phase; all now read 1F.

---

## [1.62.2] - 2026-07-19

### Changed
- `docs`: removed the internal spec section markers (`(§3.17)` and friends) from every
  tracked file outside the private notes directory. The references pointed at a document
  that ships with neither the repository nor the docs site, so in code comments,
  diagnostics, `CONTEXT.md` files, examples, and the changelog they carried no meaning for
  a reader. Prose was rewrapped at the removal sites only; wording, diagnostics text
  (beyond the dropped marker), and behavior are unchanged. License section references
  (`§ 12.3`), which point at real clauses in `LICENSE`, are untouched.

---

## [1.62.1] - 2026-07-19

### Fixed
- `codegen`: the MLIR scaffold lowering handled neither the `HirItem::Trait` item nor the
  `HirType::DynObject` type introduced with trait dispatch, so `mlir-backend` failed to
  compile under `--all-features`. Trait items now lower to nothing (their methods reach
  the module through implementors' `impl` blocks), and an unsized `dyn Trait` in value
  position reports `UnsupportedType`: it is only ever the referent of a reference.

---

## [1.62.0] - 2026-07-19

### Added
- `parser`: static and dynamic dispatch. A trait bound can now be satisfied two ways, and
  the keyword chooses. `impl Trait` works in argument position
  (`func train(m: &impl Model)`) and return position (`func make() -> impl Shape`); the
  new `dyn` keyword introduces a trait object, written `&dyn Trait` or `&mut dyn Trait`.
- `parser`: each `impl Trait` parameter is its own anonymous type parameter, so a single
  call may bind two different concrete types, unlike one shared `<T>`.
- `semantic`: `impl Trait` is static dispatch and costs nothing at runtime. In argument
  position it is shorthand for a trait-bounded type parameter and is monomorphized like
  one. In return position it resolves to the single concrete type the body constructs,
  which is checked to implement the trait, so the caller receives that type directly.
- `semantic`: object safety is enforced for trait objects. Every method of a trait used
  as `dyn` must take `&self` or `&mut self`, so the method table has a fixed layout; a
  method that consumes `self` or takes no receiver is reported with the offending method
  named. A bare `dyn Trait` is rejected as unsized, with the `&dyn Trait` form suggested.
- `codegen`: dynamic dispatch through a method table. `&dyn Trait` is a two-word value
  carrying a pointer to the data and a pointer to the implementing type's method table,
  so one function body can serve values of different concrete types, including reaching
  an inherited default method on one type and an override on another. Passing `&T` where
  `&dyn Trait` is expected converts automatically.
- `docs`: new `types/dispatch.nr` example contrasting the two dispatch forms, an extended
  `showcase/shape_traits.nr` combining both with traits, generics, structs, and arrays,
  and a "Static and Dynamic Dispatch" section in the function reference.

---

## [1.61.0] - 2026-07-18

### Added
- `parser`: operator overloading. Operators on a custom type are now sugar for method
  calls. A `Copy` struct can implement `Add`, `Sub`, `Mul`, `Div`, `Rem`, `Neg`, `Not`,
  `BitAnd`, `BitOr`, `BitXor`, `Shl`, `PartialEq`, and `Comparable` to get `+`, `-`, `*`,
  `/`, `%`, unary `-`, `~`, `&`, `|`, `^`, `<<`, `==`/`!=`, and `<`/`<=`/`>`/`>=`. The impl
  declares its result with `type Output = T`; the user writes only the `impl` (these are
  built-in traits, no declaration needed).
- `semantic`: operator-trait checking. The receiver must be `Copy`; a `type Output` must
  match the method's return type; and `Comparable` requires `PartialEq` on the same type.
  Using an operator on a type without the matching impl is still a clear error.
- `codegen`: operator overloading carries no runtime cost. Each operator lowers to the
  ordinary method call it stands for and is monomorphized to a plain call, with no vtable.
- `docs`: new `operators/operator_overloading.nr` example and `showcase/vector_physics.nr`
  showcase (a `Vec2` with `+`/`-`/unary `-`/`==` driving a small physics step loop).

### Notes
- Compound assignment on a custom type (`v += w`) works through the by-value operator (it
  desugars to `v = v + w`). The dedicated in-place `*Assign` traits, matrix-multiply `@`,
  and auto-derived comparison default methods are tracked for later phases.

---

## [1.60.0] - 2026-07-16

### Added
- `parser`: trait declarations. A `trait` groups method signatures that types can
  implement, either **required** methods (a signature with no body) or **default**
  methods (a signature with a body that implementors inherit). Implement one with
  `impl Trait for Type`. An omitted default method is inherited automatically; writing it
  explicitly overrides the default.
- `semantic`: trait-impl conformance checking. A trait implementation must provide every
  required method, may only contain methods the trait declares, and each method's
  signature must match the trait's; otherwise the compiler reports a precise error
  (missing method, non-member method, signature mismatch, or unknown trait).
- `semantic`: trait bounds on generics are now enforced. A generic parameter bounded by a
  trait (`func f<T: Shape>(x: &T)`) may call the trait's methods on the parameter, and the
  call site is checked to ensure the concrete type argument implements the trait.
- `codegen`: traits carry no runtime cost. Each implementation lowers to ordinary methods
  and each trait-bounded generic is specialized per concrete type, so there is no vtable and
  no pointer indirection. (Supertraits, associated types, dynamic dispatch, and the
  operator traits are planned follow-ups.)

---

## [1.59.0] - 2026-07-13

### Added
- `parser`: explicit lifetime annotations. A lifetime parameter is declared in the
  generic-parameter list as `'a` and used on reference types as `&'a T` / `&'a mut T`,
  as in the canonical `func longest<'a>(a: &'a string, b: &'a string) -> &'a string`.
  Lifetimes may be mixed with type and const parameters (`func f<'a, T>(...)`); only the
  type/const parameters drive monomorphization.
- `semantic`: lifetime well-formedness checking. Every lifetime used on a reference must
  be declared in the enclosing generic-parameter list; an undeclared lifetime is a compile
  error. Annotations are then erased: `&'a T` and `&T` are the same type, so a lifetime
  carries zero runtime cost and never changes which values a signature accepts. The
  existing returned-reference outlives analysis does the real borrow checking.

---

## [1.58.1] - 2026-07-10

### Changed
- `build`: bump patch-level dependencies `log` 0.4.32→0.4.33,
  `env_logger` 0.11.10→0.11.11, `clap_complete` 4.6.5→4.6.7, and
  `cc` 1.2.63→1.2.66 (lockfile only; all within existing version requirements).
- `ci`: pin Dependabot away from auto-bumping `logos` and `melior`, which are
  held back deliberately (logos 0.16 is a breaking lexer-engine rewrite; melior
  0.26+ targets MLIR 21/22 while the compiler is built against LLVM/MLIR 20).

---

## [1.58.0] - 2026-07-10

### Added
- `parser`/`semantic`/`codegen`: **const generic parameters, `where` clauses, and
  turbofish**. A generic parameter list may now declare a compile-time *value*
  parameter: `func sum<const N: u32>(a: [i32; N]) -> i32` and
  `struct Buffer<T, const CAP: u32> { data: [T; CAP] }`, usable as an array length and
  as a value in the body. Each distinct value is monomorphized into its own specialized
  code, so a const parameter carries zero runtime cost. Const parameters are inferred
  from array-argument lengths (or a struct literal's field values) and may also be
  supplied explicitly by a **turbofish**, `identity::<i32>(x)` or `zeros::<4>()`, and the
  only call-site form for explicit generic arguments, useful when inference cannot reach
  a parameter. A **`where` clause** keeps complex signatures readable: it carries trait
  bounds (parsed, still unenforced until traits land) and **value predicates** over const
  parameters (`where N > 0`), which are checked at every instantiation and reported at the
  offending call. Const parameter types must be an integer type; type arguments remain
  restricted to `Copy` this phase.

### Changed
- `semantic`: a generic type parameter that cannot be inferred from a call's arguments is
  now reported at the **call site** (supply it with a turbofish) rather than at the
  function declaration.

---

## [1.57.0] - 2026-07-06

### Added
- `parser`/`semantic`/`codegen`: **generic structs and generic impls** with
  monomorphization. A struct may declare type parameters,
  `struct Pair<T, U> { first: T, second: U }`, and an inherent `impl` block may be
  generic, `impl<T> Wrapper<T> { func get(&self) -> T { self.value } }`. Each distinct
  set of concrete type arguments produces its own specialized struct and methods, so
  type parameters carry zero runtime cost. Type arguments are inferred from the field
  values at a struct literal (`Pair { first: 1, second: 2.0 }`) or written explicitly
  in a type annotation (`Pair<i32, f64>`). A generic struct is usable only with type
  arguments; its bare name is rejected. Type arguments are restricted to `Copy` types
  this phase, matching generic functions.

---

## [1.56.0] - 2026-07-03

### Added
- `parser`/`semantic`/`codegen`: **generic functions** with monomorphization.
  A function may declare type parameters in angle brackets,
  `func identity<T>(x: T) -> T { x }`, `func choose<T>(c: bool, a: T, b: T) -> T`,
  multiple parameters `<T, U>`, and the compiler emits one specialized copy per
  distinct set of concrete type arguments, so a type parameter carries zero
  runtime cost. Type arguments are inferred from the call's value arguments (for
  example `identity(5)` selects the `i32` instance and `identity(2.0)` the `f64`
  instance). Trait bounds (`<T: Bound>`) parse but are not yet enforced (the trait
  system is a separate, later feature), so a generic body may use only operations
  valid for any type: binding, returning, passing to another function, and
  building/observing tuples. Type arguments are restricted to `Copy` types this
  phase. Generic structs, generic `impl` blocks, const (value) parameters, `where`
  clauses, and explicit turbofish type arguments are tracked as follow-on work.
- New showcase example `showcase/generic_toolkit.nr` combining generic functions
  with enums, pattern matching, and tuples.

### Changed
- `codegen`: the LLVM backend now declares every function/method signature in a
  pre-pass before emitting any body, so a call resolves regardless of definition
  order, required so a monomorphized generic instance can be called by, or call,
  items that appear before it.

---

## [1.55.1] - 2026-07-03

Documentation-accuracy audit follow-up. No code or behavior change.

### Fixed
- `docs`: resolved three `cargo doc` intra-doc-link warnings so the workspace
  documentation builds cleanly. The `mlir-backend` crate-level docs referenced
  `lower_program` / `emit_smoke_module` (both `#[cfg(feature = "mlir")]`-gated, so
  unresolvable in the default doc build) and `semantic-analysis`'s public
  `Type::is_float` linked to the `pub(crate)` `Type::is_half_float`; all three are
  now plain code spans.
- `docs`: refreshed the `README.md` **Workspace Layout** diagram, which had gone
  stale. It now lists every workspace member, including the `neuro-hir`,
  `source-location`, and `project-config` infrastructure crates and the
  `hir-lowering` and `mlir-backend` slices added in sub-phase 1D.
- `docs`: corrected the `README.md` compilation-pipeline diagram to show HIR
  lowering (`neuro-hir`) in the **current** Phase-1 path (the LLVM backend has
  consumed typed HIR since v1.49.0) instead of listing HIR only under the
  Phase-2+ planned extension.
- `docs`: updated `AGENTS.md` (the `@compiler-dev` scope and `@architect`
  infrastructure-crate list now include `hir-lowering`, `mlir-backend`, and
  `neuro-hir`) and `DESIGN.md` (the memory-model paragraph now reflects landed
  move/borrow/`Drop` semantics rather than a blanket "heap is leaked").
- `docs`: refreshed stale test-count references (746 / 727 → **806**) in
  `docs/compiler/compilation.md` and `docs/getting-started/installation.md`.

---

## [1.55.0] - 2026-07-02

### Added
- Newtype declarations. `newtype Name = T` creates a **distinct nominal type**
  that wraps an inner type. Unlike a transparent `type` alias, the newtype and its inner
  type are not interchangeable, so `Meters` and `Seconds` over `i32` are different types.
  Construct a value with `Name(value)` and read the wrapped value back with `.0`. A newtype
  forwards `Copy`/`Clone` from its inner type and may be a binding, a function parameter or
  return type, and a struct field. New `newtype` keyword, `Item::Newtype` AST, semantic
  `Type::Newtype` (name→inner table with builtin/nominal collision, cycle, and non-Copy-inner
  rejection), typed-HIR `HirType::Newtype { name, inner }` plus transparent
  `NewtypeConstruct` / `NewtypeAccess` nodes, and full backend erasure (a newtype lowers to
  its inner type at zero runtime cost). **Completes sub-phase 1E (Type System Expansion).**
  Phase-1E limit: the inner type must be `Copy` (non-Copy wrappers, and operator/trait impls
  on a newtype, await 1F+).

---

## [1.54.0] - 2026-07-02

### Added
- Pattern matching. `match` is an exhaustive expression that deconstructs a
  value. Patterns cover the `_` wildcard, a bare binding, literals, inclusive/exclusive
  ranges (`a..=b` / `a..b`) over ordered scalars, `|` or-patterns, and enum variant
  patterns (`E::Unit`, `E::Tuple(a, b)`, `E::Struct { field }`) that bind their payload.
  Arms may carry an `if` guard; all arm bodies unify to one type and a `match` is usable
  as a value or in statement position. Exhaustiveness is enforced: an enum match must
  cover every variant or add `_`; an integer/`char` match needs `_`; a `bool` match needs
  both `true` and `false` (or `_`); guarded arms do not count. New `=>` (`FatArrow`) token;
  new `Expr::Match` / `Pattern` AST, `HirExprKind::Match` typed-HIR node, and a
  test-block-chain codegen with enum-payload decode. Phase-1E limits: the scrutinee must be
  an enum / integer / `char` / `bool`; enum-payload sub-patterns must be a binding or `_`
  (match a payload value with a guard); `|`-alternatives may not bind.

---

## [1.53.1] - 2026-06-30

### Security
- Bump `anyhow` 1.0.102 → 1.0.103 to resolve RUSTSEC-2026-0190
  (unsoundness in `Error::downcast_mut()`). Clears the OSV-Scanner CI
  failure on `--fail-on-vuln`.

---

## [1.53.0] - 2026-06-30

### Added
- Enums with associated data. `enum Foo { Bar, Baz(i32), Qux { x: f64 } }`
  declares a tagged union of unit, tuple, and struct-field variants. Construction
  uses `Foo::Bar` (unit), `Foo::Baz(1)` (tuple), and `Foo::Qux { x: 1.0 }` (struct).
  Enum values bind to `val`/`mut`, cross function boundaries (parameter and return),
  and live in struct fields; an enum is `Copy`. Backends lower each enum to a tagged
  union `{ i32 tag, [W x i64] payload }`, packing each scalar payload field into its
  own 64-bit slot. New `Item::Enum` / `EnumDef` / `VariantPayload` AST nodes,
  `Expr::EnumStructLiteral` for the brace form, nominal `Type::Enum` / `HirType::Enum`,
  and the single `HirExprKind::EnumConstruct` node all three forms normalize to.
  Limitations (Phase 1E): variant payloads are restricted to scalar `Copy` primitives,
  enums are non-generic, and deconstruction (reading a variant) awaits pattern
  matching (the next 1E item).

---

## [1.52.0] - 2026-06-29

### Added
- Struct and array destructuring patterns. `val Point { x, y } = p` binds
  each named struct field; `val [a, b, c] = arr` binds array elements positionally;
  `val [first, second, ..rest] = arr` captures the remainder as a fresh
  `[T; N - k]` array, and a bare `..` ignores it. A rest-less array pattern must
  match the array's length exactly (`ArrayPatternLengthMismatch` otherwise).
  Patterns nest and `mut` makes the bindings mutable. Like tuple destructuring,
  these are parse-time desugars; the only new node is the internal `ArrayRest`
  remainder, threaded through HIR and lowered to a sub-array copy in the backend.

---

## [1.51.2] - 2026-06-29

### Changed
- Cleaned up comments across the compiler: removed repeated file-header banners
  and VSA boilerplate, trimmed verbose crate/function doc blocks to their useful
  core, and dropped inline comments that merely restated the code. Substantive
  "why" comments and spec references were preserved. No behavioral change.

---

## [1.51.1] - 2026-06-29

### Changed
- `ci`: include the mlir-backend `mlir` feature in the coverage job. The `coverage` job now provisions MLIR 20 (`setup-llvm` with `mlir: "true"`) and runs `cargo tarpaulin --workspace --features mlir`, so the Phase 1.8 HIR→MLIR lowering is measured instead of reporting as 0% covered.

---

## [1.51.0] - 2026-06-28

### Added
- `parser`: tuples and destructuring (Phase 2A). Adds the anonymous tuple type `(T1, T2, ...)`, tuple literals `(e0, e1, ...)` (a single `(x)` stays grouping), constant element access `t.0` / `t.1`, and destructuring binds `val (a, b) = e`, with `_` wildcards and arbitrary nesting (`val ((a, b), c) = ...`). Tuples cross function boundaries, so a function may take and return them (`func swap(a, b) -> (i32, i32)`). The feature spans the pipeline: new `Type::Tuple` / `Expr::TupleLiteral` / `Expr::TupleIndex` AST nodes, the `HirType::Tuple` / `HirExprKind::TupleLiteral` / `HirExprKind::TupleIndex` typed-HIR mirror, and an LLVM lowering to an anonymous struct (`insert_value` for a literal, `extract_value` for an index). Destructuring needs no new node downstream: the parser desugars it to a fresh temp binding plus one projection per leaf, so semantic analysis, HIR, and codegen see ordinary bindings. Tuple elements are restricted to `Copy` types for now (so a tuple is itself `Copy`), mirroring the array element rule; non-Copy element tuples (e.g. `(i32, string)`) are a documented follow-on, as are struct/array destructuring patterns. New diagnostics: `NonCopyTupleElement`, `NotATuple`, `TupleIndexOutOfBounds`. 762 tests pass (+16); new example `examples/types/tuples.nr` (exit 62).

---

## [1.50.1] - 2026-06-28

### Changed
- `docs`: sync the user-facing `docs/` tree with the Phase 1.8 backend pipeline. Rewrote `docs/compiler/compilation.md`, which had drifted to LLVM 18.1.8 / `LLVM_SYS_181_PREFIX` / inkwell 0.6.0 and a four-stage pipeline: it now documents the real **AST → typed HIR → LLVM** flow (the `hir_lowering::lower_program` stage, the `check` vs `compile` split, the actual `compile(&hir, …, source, source_path)` signature), replaces the "tests (planned)" / "known bug" sections with the real 746-test suite, and points toolchain setup at the installation guide instead of duplicating a stale LLVM 18 walkthrough. Updated `docs/README.md` (main pipeline diagram now shows the HIR lowering stage; component index gains HIR Lowering / MLIR Backend) and `docs/compiler/components/llvm-backend.md` (input is the typed HIR, not the AST; corrected entry-point signature, dependency list, and example). Added two new component docs: `docs/compiler/components/hir-lowering.md` and `docs/compiler/components/mlir-backend.md`. Also corrected the lingering LLVM 18.1.8 / `LLVM_SYS_181_PREFIX` references in `docs/guides/cli-usage.md` and `docs/guides/troubleshooting.md` to LLVM 20 / `LLVM_SYS_201_PREFIX`. No compiler code changed.

---

## [1.50.0] - 2026-06-28

### Added
- `infra`: scaffold the `mlir-backend` HIR lowering path (Phase 1.8, final item). The `mlir`-gated slice gains `lower_program(&HirProgram) -> Result<String, MlirError>`: it walks the typed HIR and emits a trivial, verifier-clean MLIR module: one `func.func` *declaration* (empty region, private visibility) per free function and per `impl` method, proving the HIR → `melior` → verified MLIR pipeline end-to-end. HIR types map to their MLIR scalars (`i8`–`i64`, `i1` for `bool`, `i32` for `char`, `f16`/`bf16`/`f32`/`f64`); every aggregate / reference / string type maps to an opaque `!llvm.ptr` until real tensor and struct lowering arrives (Phase 3+). A method receiver lowers to a pointer parameter; `void` is the empty result list in return position and a new `MlirError::UnsupportedType` anywhere else. Function bodies are intentionally **not** lowered yet; that is the Phase 3 linalg/tensor work. The slice gains an `mlir`-gated infrastructure dependency on `neuro-hir` (the typed HIR contract it consumes), keeping the default placeholder build free of both MLIR and `neuro-hir`. The pre-existing HIR-independent `emit_smoke_module` wiring check is retained. CI now runs `cargo test -p mlir-backend --features mlir` on the MLIR-provisioned Linux job, so the scaffold is exercised, not just clippy-checked. Three new unit tests cover free-function lowering, method-with-receiver / `void`-return lowering, and scalar type mapping. **This completes Phase 1.8** (HIR & MLIR backend plumbing); the default `cargo test --workspace` stays at 746 (the `mlir` tests are feature-gated).

---

## [1.49.0] - 2026-06-28

### Changed
- `codegen`: migrate the LLVM backend off the AST onto the typed HIR (Phase 1.8 item 4). The `compile` entry point now takes `&neuro_hir::HirProgram` instead of `&[ast_types::Item]`; `neurc` passes the lowered HIR straight to the backend. Because every HIR node carries its resolved type (`HirExpr::ty`), the backend reads types inline instead of re-deriving them, so the entire codegen-side type-collection pass is **deleted**: `codegen/type_pass.rs` (≈880 lines) and the span-keyed side tables it populated (`expr_types`, `binary_left_types`, `builtin_methods`, `index_object_types`, `fa_struct_names`, `tp_loop_*`, `global_const_types`) are gone. `CodegenContext` keeps a single `type_env` (name → resolved type), now populated as bindings are lowered, solely so the place statements `obj.field = …` and `arr[i] = …` can recover a binding's nominal struct/array type. Value-producing `if`/`loop` and array/index nodes take their result type from the HIR node (a tail `if` used as an implicit return takes the function's return type); builtin-method dispatch resolves from the receiver's `object.ty` at the call site, mirroring the former type pass. The backend gains an infrastructure dependency on `neuro-hir` and a dev-dependency on `hir-lowering` (tests/benches lower before compiling, mirroring the existing `syntax-parsing` dev setup). No language-surface or behavioral change: all 746 workspace tests pass against the HIR-routed backend, and the example binaries are byte-for-byte equivalent. Acceptance for the roadmap item ("full test suite passes against the HIR-routed backend") is met. The remaining Phase 1.8 item is the `mlir-backend` HIR scaffold.

---

## [1.48.0] - 2026-06-27

### Added
- `infra`: implement the AST → HIR lowering strategy (Phase 1.8 item 3). New `compiler/hir-lowering` feature slice with the entry point `lower_program(items: &[Item]) -> Result<HirProgram, LoweringError>`: it consumes the type-checked surface AST and produces the typed HIR (`neuro-hir`) every backend will lower from. Because the HIR's defining property is that **every expression carries its resolved type** and the frontend type checker does not expose those types, the slice **re-derives** each expression's type from the AST rather than importing `semantic_analysis::Type`, since importing it would couple two feature slices, which VSA forbids (duplication over coupling). Lowering assumes well-typedness (it computes types, not validates them) and a shape the checker should have rejected surfaces as a `LoweringError` instead of a panic. It faithfully mirrors the checker's contextual rules: literal inference (suffix → expected-type → `i32`/`f64` default), a body's trailing expression typed against the declared return type, builtin-method dispatch (`string`/array `.len()`, `.clone()`, `.slice(range)`, integer `wrapping_*`/`saturating_*`/`.shr`), struct/associated-method signatures via mangled keys, and `loop`-as-value typing via a loop-context stack. Three nodes carry a deliberately-chosen type the source has no first-class form for (a `loop` value-expression takes its `break v` type; a method-name callee carries the call's result type; a `Range` carries `void`), and divergent panic-family calls adopt their context's expected type. `neurc` runs the lowering after type-check in both `check` and `compile`; the LLVM backend still consumes the AST, and the backend migration onto HIR is the next roadmap item. New slice `CONTEXT.md`, 11 slice unit tests, and `neurc/tests/hir_lowering.rs` end-to-end coverage; the architecture test enforces the slice's infrastructure-only dependencies.

---

## [1.47.0] - 2026-06-26

### Added
- `infra`: introduce the `neuro-hir` typed HIR infrastructure crate (Phase 1.8 item 2). New `compiler/infrastructure/neuro-hir` defines the typed High-Level IR, the stable, backend-agnostic contract between the frontend (parser + type checker) and all backends (`llvm-backend`, `mlir-backend`). The HIR mirrors the surface AST (`ast-types`) one-to-one with two defining differences: every expression node carries its resolved type (`HirExpr { kind, ty, span }`, with a `HirType` that has **no `Unknown` variant**, since reaching the HIR implies the program type-checked), and syntactic noise is normalized away (the `Expr::Paren` grouping node is dropped). `HirType`'s variant set mirrors the resolved types the semantic analyzer produces today; no tensor/generic variants are added ahead of those language features. The crate is pure data (like `ast-types`), depending only on `shared-types` (`Span`, `Literal`) and `ast-types` (the `BinaryOp` / `UnaryOp` operator enums, reused unchanged). The AST → HIR lowering (item 3) and the backend migration onto HIR (item 4) are separate, later pipeline steps and are intentionally not part of this crate.

---

## [1.46.0] - 2026-06-19

### Added
- `infra`: integrate `melior` (Rust MLIR bindings) alongside inkwell (Phase 1.8). New `compiler/mlir-backend` slice hosts `melior 0.25.1`, the newest release targeting MLIR 20 (via `mlir-sys 0.5.0`; melior 0.26+ moved to MLIR 21/22), behind an off-by-default `mlir` feature. With the feature disabled the crate is an empty placeholder, so the default `cargo build/test --workspace` still works on a stock LLVM 20 install with no MLIR toolchain; enabling `mlir` pulls in melior and exposes `emit_smoke_module`, which builds and verifies `func.func @neuro_smoke(index, index) -> index` (func/arith dialects) as the integration smoke test. `mlir-sys` carries no `llvm-sys` dependency and links its own `MLIR` key, so it coexists with inkwell's `llvm-20` link without a Cargo `links` conflict; pointing `MLIR_SYS_200_PREFIX` / `TABLEGEN_200_PREFIX` at the same LLVM 20 build as `LLVM_SYS_201_PREFIX` makes both bindings share one `libLLVM-20` dylib. CI gains an opt-in MLIR + matching libclang 20 install on Linux (`setup-llvm` `mlir` input) for the `--all-features` lint job; the Windows/macOS test legs build the placeholder. The HIR-consuming lowering entry point and a dedicated CI smoke job remain open (pending typed HIR, Phase 1.8 items 2–5).

---

## [1.45.0] - 2026-06-19

### Added
- `codegen`: fixed-size arrays `[T; N]` (Phase 2A). Array types `[T; N]`, array literals `[e0, e1, ...]` (with element-type inference and length from the element count), index read `arr[i]` and element assignment `arr[i] = v`, the `arr.len()` builtin (compile-time `u64` length), and direct array iteration `for x in arr` / `for x in &arr` (lowered as a counted loop over the storage, with no iterator protocol). Element types are restricted to `Copy` scalar primitives (i8–u64, f16/bf16/f32/f64, bool, char), so an array is itself `Copy` and needs no move/Drop tracking. Out-of-bounds index access panics with a located diagnostic in debug builds (`-O0`); release builds omit the check, matching the integer-overflow policy. New diagnostics: `NonCopyArrayElement`, `NotIndexable`, `IndexNotInteger`, `ArrayLengthMismatch`, `CannotInferEmptyArray`. New AST nodes (`Type::Array`, `Expr::ArrayLiteral`, `Expr::Index`, `Stmt::ForEach`, `Stmt::IndexAssignment`), semantic and backend `Type::Array`, `BuiltinMethod::ArrayLen`, `examples/types/arrays.nr`, end-to-end coverage in `neurc/tests/arrays.rs`, and semantic unit tests. Deferred: arrays of non-`Copy` elements (strings, structs), `.enumerate()` indexed iteration (needs tuples), and a compile-time bounds-elision pass.

---

## [1.44.0] - 2026-06-18

### Added
- `codegen`: `Drop` trait + deterministic destruction (Phase 1.7). `impl Drop for T { func drop(&mut self) { ... } }` defines a destructor that runs automatically when an owned binding of `T` leaves its lexical scope, in reverse declaration order, on **normal** exit only: fall-through, `return`, `break`, and `continue`. A panic aborts without running destructors (no stack unwinding, no landing pads). `Drop` is recognized as a compiler-known lang-item (like `Copy`/`Clone`), without the general trait system: the parser accepts `impl TraitName for Type` (`ImplDef::trait_name`); semantic analysis validates the destructor shape (`drop(&mut self)`, no params, no return → `InvalidDropImpl`) and rejects a `Copy` type that implements `Drop` (`DropTypeCannotBeCopy`). The backend (`llvm-backend/src/codegen/drops.rs`) tracks a lexical drop-scope stack and inserts flag-guarded `{struct}__drop` calls at scope exit; each owned binding carries an `i1` drop flag, cleared at every move site, so a value moved out (rebind, return, `break` value, by-value call argument, struct-field store) is dropped exactly once, never double-dropped. All drop machinery is inert for programs that declare no `Drop` types. New `examples/types/drop.nr`, `neurc/tests/drop_destructors.rs`, and semantic/parser unit tests. Known limitations (deferred): reassigning a `Drop` binding does not drop its prior value, and a struct's `Drop`-typed fields are not auto-dropped (no recursive drop glue).

---

## [1.43.0] - 2026-06-18

### Added
- `codegen`: string `.slice(range)` (Phase 1.7). `s.slice(a..b)` (exclusive) and `s.slice(a..=b)` (inclusive) return a borrowed `&string` view into the receiver's UTF-8 data, zero copy, since strings are immutable; the slice is just `(ptr + start, len)`. Indices are byte offsets. Both build modes run a runtime check that panics (abort, no unwinding) on an out-of-bounds range (`start > end`, `end > len`, negative `start`) or a range endpoint that splits a multi-byte UTF-8 code point. A `&string` receiver auto-derefs, and the result is itself a `&string` (so `.slice(...).len()` and `==` work). Range expressions `a..b` / `a..=b` are now a parse node (precedence below `??`), accepted by semantic analysis **only** as a `.slice` argument. Used anywhere else they are a `RangeNotAllowed` error; `for`-range loops are unchanged. New `BuiltinMethod::StringSlice`, a `codegen_guard_or_panic` panic-runtime helper, `examples/types/string_slice_method.nr`, and end-to-end coverage in `neurc/tests/string_slice.rs`.

---

## [1.42.1] - 2026-06-18

### Changed
- `docs`: reorganized the private roadmap and synced `CONTRIBUTING.md` so each phase is implementable strictly in order: every open item's prerequisites land in an earlier or the same phase. Resolved `Drop` as a **Phase 1.7 compiler-known lang-item** (recognized specially like `Copy`/`Clone`, reusing impl-blocks + scope/move tracking) rather than gating it on the Phase 2B trait system, making it the keystone next item. Relocated three misplaced items to where their prerequisites live: explicit lifetime annotations `<'a>` → Phase 2B (after Generics, which provides the parse surface); `String.slice(range)` → Phase 1.7 (a string op depending only on `&string` + the panic runtime, both landed); `Layer::require_grad(bool)` → Phase 6 (depends on the Layer trait + `.parameters()`, not the GPU backend). Demoted the duplicate `await`-in-`pool` checkbox in Phase 3 to a forward-dependency note (it is implemented in Phase 7, where `await` exists). No compiler code changed.

---

## [1.42.0] - 2026-06-18

### Added
- `codegen`: string concatenation with `+` (Phase 1.7). `a + b` on two strings allocates a fresh heap buffer via libc `malloc`, copies both operands' bytes in with `memcpy`, and returns a new owned, immutable `string` `{ ptr, len }` (no NUL terminator, consistent with the `len` contract). A `&string` slice may stand in for either operand; the result is always an owned `string`, never a reference. Operands are read, not consumed. Like `==`, `+` borrows-to-read and never moves, so both stay usable afterward. Semantic analysis peels a single string reference in the arithmetic arm (`string + string -> string`); any other arithmetic operator on a string, or mixing a string with a non-string, is `InvalidBinaryOperator`. `malloc`/`memcpy` join the existing first-use libc externs (`memcmp`/`write`/`abort`). New `neurc/tests/string_concat.rs` end-to-end coverage and `examples/types/string_concat.nr`.

### Notes
- Concatenated buffers are heap-allocated and **not yet freed**: runtime heap strings leak until `Drop` / deterministic destruction lands (Phase 1.7). The growable-builder half of "Runtime string ops" (`String::new` / `.push_str` / `.clear`) stays open: it needs a mutable growable string type, which contradicts the current immutable-`string` spec and depends on `Drop`.

---

## [1.41.6] - 2026-06-18

### Changed
- `docs`: closed the Phase 1.7 "Remove ARC" roadmap item as an audit. A whole-repo scan (`Arc`/`Rc<`/`Arc::new`/`Rc::new`, the `refcount`/`strong_count`/`retain`/`release_ref` vocabulary, and arc-like crate dependencies) returns zero hits, so no reference-counting plumbing was ever introduced. The alpha memory model has always been owned-or-borrowed (move-by-default plus `&T`/`&mut T`), so there is nothing to strip. Marked complete in the roadmap and CONTRIBUTING priorities; the `Drop` half is tracked separately and lands with the trait system (Phase 2B).

---

## [1.41.5] - 2026-06-18

### Changed
- `docs`: documentation sweep for accuracy and concision. Corrected the test count (`677` → `679`) in the README badge/capabilities header and `docs/README.md`. Compacted the README "Current Capabilities" table from ~30 exhaustive rows to a curated mix of core and advanced features ending in a "…and many more" pointer to the changelog/docs. Condensed the CONTRIBUTING Phase 1.7 checklist's landed items to one line each (full behavior stays in the changelog).

### Fixed
- `docs`: corrected the license name in `CODE_OF_CONDUCT.md` ("Neuro Source-Available License" → "Neuro Shared Source License v2.1") and in `docs/README.md` ("GPL v3.0 with Neuro Exceptions" → "Neuro Shared Source License v2.1"). Added a missing **Reporting** section to `CODE_OF_CONDUCT.md` (the enforcement ladder had no reporting channel). Refreshed the stale version/date footer in `docs/README.md` (`v1.31.1`/`2026-06-08` → `v1.41.4`/`2026-06-17`).

---

## [1.41.4] - 2026-06-17

### Fixed
- `ci`: the Scorecard workflow's `github/codeql-action/upload-sarif` step was pinned to SHA `b0c4fd77…`, which does not exist in the `github/codeql-action` repo. Scorecard's webapp verification rejected it as an imposter commit (`http response 400 … imposter commit`), failing the "Scorecard supply-chain security" job on every push to `main`. Repinned to the real v3.30.5 commit `3599b3baa15b485a2e49ef411a7a4bb2452e7f93`.

---

## [1.41.3] - 2026-06-17

### Fixed
- `build`: `compiler/llvm-backend/src/softfloat/builtins.ll`, baked into the build via `include_str!`, was silently excluded from git by the broad `*.ll` ignore rule, so it existed locally but was missing on every CI runner. This broke the build (`couldn't read builtins.ll`), failing Clippy, Architecture Boundaries, the test matrix, and the dependabot PRs. The file is now committed and `.gitignore` carries a negation (`!.../builtins.ll`) so the source IR is tracked while generated `.ll` artifacts stay ignored.

### Changed
- `ci`: dropped dead `develop` branch triggers (only `main` exists) and merged the duplicate `release_smoke` and `build_artifacts` jobs, each of which rebuilt the release binary on all three OSes, into a single `release` job that builds once, runs smoke tests, then uploads artifacts.

---

## [1.41.2] - 2026-06-17

### Fixed
- `codegen`: `examples/types/half_precision.nr` failed to link on Windows CI with `Failed to execute MSVC cl.exe`. Root cause: LLVM lowers `fpext`/`fptrunc` on `half`/`bfloat` (and f16/bf16 comparisons, which widen to f32 first) to soft-float runtime calls (`__extendhfsf2`, `__truncsfhf2`, `__truncdfhf2`, `__truncsfbf2`, `__truncdfbf2`). Linux/macOS resolve these from libgcc/compiler-rt via the `cc` driver; the Windows linkers (clang → lld-link → MSVC) link no such runtime, so the symbols were undefined and linking fell through to a `cl.exe` that is not on `PATH`. The backend now ships its own definitions: `src/softfloat/` (`builtins.ll`, generated from `reference.c`) is linked into any module that uses `half`/`bfloat`, making the emitted object self-contained on every target. Definitions are `weak_odr` (a platform runtime may still override) and integer-only (they never recursively re-emit these libcalls), and were exhaustively verified against clang's native `_Float16`/`__bf16`: f32↔f16 and f32→bf16 over all 2³² inputs, f16→f32 over all 2¹⁶, and the f64 paths over 200M random inputs, with zero mismatches.

### Security
- `ci`: hardened the GitHub Actions workflows against the OpenSSF Scorecard findings. All third-party actions in `ci.yml` and `scorecard.yml` are now pinned by commit SHA (Pinned-Dependencies); `osv-scanner.yml` drops its workflow-wide `security-events: write` to `permissions: read-all` and grants the write scope per-job (Token-Permissions); and a new `.github/dependabot.yml` keeps the pinned actions and Cargo crates updated weekly (Dependency-Update-Tool).

---

## [1.41.1] - 2026-06-17

### Fixed
- `build`: workspace manifest declared `license = "GPL-3.0"`, which both misidentified the project (it ships under the custom **Neuro Shared Source License v2.1**, per `LICENSE`, README, and `CONTRIBUTING.md`) and used a now-deprecated SPDX form. Switched to `license-file = "LICENSE"` in `[workspace.package]`; all member crates now inherit `license-file.workspace = true`.
- `docs`: corrected the LLVM dependency comment in `Cargo.toml` that claimed LLVM must be built "with MLIR enabled". The current backend emits LLVM IR via inkwell and needs no MLIR, which only arrives with the Phase 3 tensor dialects.

---

## [1.41.0] - 2026-06-17

### Added
- `semantic` + `codegen`: `&mut self` instance methods, the Phase 1.7 ownership-gated receiver that was previously rejected. A method may now take `&mut self` and assign to `self.field`; the receiver is passed **by pointer** so the write propagates to the caller's value (a `&self` method stays by-value/read-only, and consuming `self` is still rejected pending the by-value struct ABI). Semantic: `register_impl` no longer rejects `&mut self` and records its mangled key in the new `mut_self_methods` set; `check_impl` binds `self` as a *mutable* variable for `&mut self`; the method-call site runs `check_mut_self_receiver`, which enforces the borrow: the receiver must be a `mut` place (or reached through `&mut T`) and must not already be borrowed (`CannotBorrowMutably` / `CannotMutablyBorrowWhileBorrowed`), registering a transient exclusive borrow that clears at statement end. Codegen: `codegen_method` lowers a `&mut self` method's first LLVM parameter as `ptr`, binds `self` directly to it without a copy (recorded type still the struct, so field reads/writes pass through), and seeds `type_env["self"]`; `codegen_method_call` detects a by-pointer callee from its first param type and passes the receiver place's address via `get_struct_ptr_and_type`. Tests: 5 semantic unit (`moves.rs`), 3 `neurc` integration (`methods.rs`), example `structs/mut_self_accumulator.nr`. 677 tests pass.

---

## [1.40.0] - 2026-06-17

### Added
- `semantic`: returned-reference outlives / lifetime elision: the borrow checker now verifies that a function or method whose declared return type is a reference does not return a reference borrowing a place that dies with the call. Under lifetime elision a single input reference lifetime is applied to the output, and the `&self` lifetime is applied to method outputs, so returning one of the reference parameters (or a borrow of `&self`) is sound; borrowing a body-local or a by-value parameter and returning it, directly (`return &local`) or through a local reference binding (`val r = &local; r`), is rejected with the new `ReturnsReferenceToLocal` diagnostic. New surface: `current_fn_outliving: HashSet<String>` on the type checker (reference-typed parameters plus `self`, rebuilt per function/method and cleared on exit), `SymbolTable::borrow_provenance` (the place a `val r = &x` binding recorded), and `check_returned_reference` (with helpers `tail_expr` / `root_place_name` / `is_local_to_function`) invoked from `Stmt::Return` and both trailing implicit-return sites when the return type is a `Type::Reference`. The walk follows `if`/`else` arms and bare/`unsafe` blocks into their tail expressions. Elision-only, with no annotation syntax; ambiguous multi-reference signatures are accepted as long as the borrowee is a parameter (explicit `<'a>` lands with generics, Phase 2B). Conservative: a name absent from the symbol table is treated as non-local, so a valid program is never rejected. Tests: 6 semantic unit, 5 `neurc` integration (`returned_reference.rs`), example `types/returned_reference.nr`. 668 tests pass.

---

## [1.39.0] - 2026-06-16

### Added
- `semantic`: flow-sensitive borrow exclusivity, the aliasing rule split out of the lifetime-inference roadmap item because it needs only borrow-region tracking, not full lifetime inference. The borrow checker now enforces that **at most one `&mut` borrow** of a place may be live at a time and that **no `&` borrow coexists with a live `&mut`**; any number of shared `&` borrows may coexist. Borrow regions are lexical: a borrow held by a binding (`val r = &x`) lives until that binding leaves scope; a borrow passed to a call, used in a condition, or returned ends with the statement that took it. New surface: per-binding persistent/transient borrow counters and a borrow-provenance field on `SymbolInfo`; `SymbolTable` methods `borrow_counts` / `add_transient_borrow` / `attach_borrow` / `release_borrow_of` / `clear_transient_borrows`, with `pop_scope` now releasing a dying reference binding's borrow. The `Expr::Reference` arm checks coexistence and registers each borrow; `check_stmt` clears transient borrows at statement end; `VarDecl` / `Assignment` promote a direct `&place` initializer to a persistent borrow (reassigning a `mut` reference releases its old borrow first). New diagnostics `CannotMutablyBorrowWhileBorrowed` / `CannotBorrowWhileMutablyBorrowed`. Lexical, not NLL: only direct-borrow initializers create tracked persistent borrows, so the analysis never rejects a valid program; read/move-while-borrowed and returned-reference outlives are deferred to lifetime inference. Tests: 8 semantic unit, 5 `neurc` integration (`borrow_exclusivity.rs`), example `types/borrow_exclusivity.nr`. 657 tests pass.

---

## [1.38.0] - 2026-06-16

### Added
- `lexer`/`semantic`/`codegen`: `f16` / `bf16` half-precision scalar primitives, the final Phase 1.5 item. `f16` is the IEEE-754 half float; `bf16` is bfloat16 (`f32`-sized exponent range, fewer mantissa bits). Both are first-class scalar primitives with a deliberately **narrow contract**: binding, move/copy (`Copy`), equality (`==` / `!=`), and `as`-cast to/from any numeric type and to/from each other, but **no scalar arithmetic** (`a + b` on a half operand is a compile error directing you to compute in `f32`: `(a as f32 + b as f32)`) and no ordering. Half-precision literals always carry a suffix (`1.5f16`, `0.02bf16`); there is no contextual default. Full support as tensor element dtypes is separate and lands with the tensor type system (Phase 3A). New surface: lexer `FloatSuffix::F16`/`BF16` (the two float-suffix regexes now match `(bf16|f16|f32|f64)`, split via `split_float_suffix`), semantic `Type::F16`/`BF16` (`is_half_float()`; new `HalfFloatArithmetic` diagnostic), and backend `Type::F16`/`BF16` lowered to LLVM `half` / `bfloat` (float→float casts and `coerce_if_needed` now pick `fpext`/`fptrunc` by bit width; an `f16`↔`bf16` cast routes through `f32`). Tests: 1 lexer unit, 1 semantic unit, 7 `neurc` integration (`half_precision.rs`), example `types/half_precision.nr`. 644 tests pass. **Phase 1.5 (Syntax & Semantics Stabilization) is now complete.**

---

## [1.37.0] - 2026-06-15

### Added
- `lexer`/`parser`/`semantic`/`codegen`: `char` primitive type. A `char` is a single 32-bit Unicode scalar value. Char literals are written with single quotes and support escapes: `'a'`, `'\n'`, `'\t'`, `'\\'`, `'\''`, `'\0'`, the `\xNN` byte escape, and the `\u{...}` unicode escape (`'\u{1F44D}'`). `char` is `Copy` (binding it does not move the source), has a built-in total order so all six comparison operators work directly (`'a' < 'b'`), and `as`-casts to and from integer types in both directions (`'A' as i32` → 65, `97 as char` → `'a'`); it is **not** castable to/from `float` or `bool` and has **no** arithmetic (`'a' + 1` is a compile error; compute on the integer code point instead). New surface: lexer `TokenKind::Char(char)` (single-scalar regex; `''`/`'ab'`/unterminated `'a` are lex errors via the new `LexError::InvalidCharLiteral`), `Literal::Char(char)`, semantic `Type::Char`, and backend `Type::Char` lowered to LLVM `i32`. Tests: 3 lexer unit, 1 semantic unit, 6 `neurc` integration (`char_type.rs`), example `types/char.nr`. 635 tests pass.

---

## [1.36.0] - 2026-06-15

### Added
- `parser`/`semantic`/`codegen`: `loop` as a value expression, via `break value`. A `loop` used in expression position evaluates to the value carried out by its `break`: `val first = loop { ... break v }`. All value-carrying `break`s for one loop must agree on type; `break value` targeting a `while`/`for` is rejected, since those always yield unit (only `loop` is guaranteed to leave solely via a `break`). `break label value` carries a value out of a labeled outer loop, and a labeled loop may itself appear in expression position (`val x = outer: loop { ... }`). New surface: `Expr::Loop { label, body, span }` (distinct from the statement `Stmt::Loop`, whose value is discarded) and a `value: Option<Expr>` field on `Stmt::Break`. The parser disambiguates `break ident`: an identifier is read as a label only when it names an in-scope loop (tracked in a new parser label stack), otherwise it begins the value expression. Semantic analysis replaces the `loop_labels` stack with a `loop_stack` of per-loop contexts that accumulate the agreed value-break type (new `BreakValueInUnitLoop` error; type disagreement reuses `Mismatch`). Codegen allocates a result slot per value loop; a value `break` stores into it before branching and the loop expression loads it at exit. Tests: 2 parser unit, 3 semantic unit, 4 `neurc` integration (`loop_value.rs`), example `control_flow/loop_value.nr`. 626 tests pass.

---

## [1.35.0] - 2026-06-15

### Added
- `parser`/`semantic`/`codegen`: loop labels with `break label` / `continue label`. A `for`, `while`, or `loop` may be prefixed with a label, an identifier followed by a colon (`outer:`), and a nested `break outer` / `continue outer` then targets the labeled loop rather than the innermost one. This is the construct that lets an inner loop exit or re-enter an enclosing loop directly. New surface: an `Option<Identifier>` `label` field on `Stmt::While` / `ForRange` / `Loop` and on `Stmt::Break` / `Continue` (labels reuse the existing `Identifier` + `Colon` tokens, so the lexer is unchanged). The parser dispatches `ident : <loop-keyword>` to the matching loop parser and reads an optional same-line label after `break` / `continue`. Semantic analysis replaces the `loop_depth` counter with a `loop_labels` stack: an unlabeled `break`/`continue` still requires an enclosing loop, and a labeled one requires a matching active label (else the new `UndefinedLabel` error). Codegen adds a `label` to `LoopTargets` and resolves a labeled jump by scanning the loop-target stack from innermost outward. Tests: 3 parser unit, 3 semantic unit, 4 `neurc` integration (`labeled_breaks.rs`), example `control_flow/labeled_breaks.nr`. 617 tests pass.

---

## [1.34.0] - 2026-06-09

### Added
- `lexer`/`parser`/`semantic`/`codegen`: `loop { ... }` infinite-loop statement. `loop` is the canonical infinite loop, the form the `prefer-loop-over-while-true` lint already recommended in place of `while true { ... }`, but which previously did not exist, so following the compiler's own advice produced broken code. `loop` has no condition: the only exit is `break`, and `continue` re-enters the body from the top. New surface: the `loop` keyword (`TokenKind::Loop`) and the `Stmt::Loop { body, span }` AST node. Semantic analysis increments `loop_depth` for the body (so `break`/`continue` inside are in-loop) and the lint walker recurses into `loop` bodies; codegen lowers it to an unconditional back-edge (`loop.body` branches to itself), mirroring `while` minus the condition block. A `loop` statement evaluates to unit; the value-producing `break value` form is not yet modelled (tracked on the roadmap). Tests: 1 lexer unit, 1 parser unit, 2 semantic integration, 2 `neurc` integration (`control_flow.rs`), example `control_flow/loop_statement.nr`. 607 tests pass.

---

## [1.33.0] - 2026-06-09

### Added
- `parser`/`semantic`/`codegen`: mutable borrows `&mut T` and the dereference operator `*` (Phase 1.7). A `&mut T` reference grants write access to a `mut` binding without taking ownership; values are read and written through the new prefix `*` operator. New surface: the `&mut place` borrow expression, the `&mut T` type annotation (params/returns/locals), the `*expr` dereference expression, and the `*place = value` assignment-through-a-reference statement. Borrow rules enforced in semantic analysis: `&mut` requires a `mut` binding (`CannotBorrowMutably`); `*` applies only to a reference (`CannotDereference`); writing through `*` requires a `&mut` (`CannotAssignThroughRef`). `&mut T` and `&T` are distinct types with no implicit coercion (explicit over implicit). Codegen lowers a borrow to the place's storage pointer (mutability is a compile-time-only distinction) and a deref to a load/store through that pointer. Side fix needed by the canonical example: unit-returning function calls in statement position no longer error (`codegen_call`/`codegen_method_call` now return `Option`, discarded in statement position); and a new line beginning with `*` is parsed as a dereference statement rather than glued to the previous expression as a continued multiplication. **Deferred** (mirrors how `&T` shipped without lifetime checking): flow-sensitive aliasing exclusivity, the "at most one `&mut` at a time, no `&` may coexist" rule, lands with lifetime inference, which shares the same borrow-region analysis. Tests: 4 semantic unit, 1 type-system unit, 8 integration (`neurc/tests/mutable_borrows.rs`), example `showcase/mutable_borrows.nr`. 601 tests pass.

---

## [1.32.0] - 2026-06-09

### Added
- `semantic`/`codegen`: `&string` slice equality (Phase 1.7). `&string` is now usable as a borrowed string slice: the equality operators `==` / `!=` compare the underlying UTF-8 bytes for any combination of an owned `string` and a `&string` slice (`&a == &b`, `&a == "lit"`, `"lit" == &a`). Semantic analysis normalizes a single string reference via `Type::peel_string_ref` in the `Equal`/`NotEqual` arm, so a slice and an owned string are equality-compatible; peeling is limited to `string`, so `i32 == &string` and `&i32 == i32` stay type errors (reading other `&T` through `==` needs the deref operator, which lands with `&mut T`). Codegen handles string equality before the numeric coercion: each operand is normalized to its `{ ptr, len }` fat pointer by the new `load_string_fatptr` helper (a borrow is loaded through its pointer; an owned struct value passes through) and compared with the existing `codegen_string_eq`. The ABI is unchanged, only the borrowed operand is auto-dereferenced. Borrowing for a comparison never moves, so both operands stay usable afterward. Tests: 1 semantic-type unit, 7 integration (`neurc/tests/string_slice.rs`), example `types/string_slice.nr`. 588 tests pass.

---

## [1.31.1] - 2026-06-08

### Changed
- `codegen`: audit cleanup, replacing the banned `unimplemented!()` stub on the tensor arm of `Type::from_ast` (`llvm-backend`) with a documented `unreachable!()` invariant. Tensor annotations are rejected by semantic analysis before codegen, so the arm asserts an invariant rather than stubbing a missing feature (AC-004 compliance). No behavioral change; 580 tests pass.

---

## [1.31.0] - 2026-06-08

### Added
- `semantic`/`codegen`: immutable borrows `&T` (Phase 1.7). A new reference type `&T` is accepted in any type-annotation position (parameters, returns, locals), and a prefix `&place` borrow expression takes a non-owning reference to a variable. Borrowing **does not move** the borrowed value (`length(&msg); msg.len()` compiles) and `&T` is itself `Copy`, so a reference can be passed and re-borrowed freely. Method and field access auto-deref through a borrow: `s.len()` / `s.clone()` work on `&string`, and `r.field` / `r.method()` work on `&Struct`. Borrowing a temporary (a literal, a call result) or a `const` (an inlined value, not a place) is a new `CannotBorrowValue` error. References lower to opaque LLVM 20 pointers; a borrow of a place is its alloca pointer, and consuming sites load through the pointer when the receiver is a borrow (value-driven, so owned and borrowed receivers share one path). Integer intrinsics (`wrapping_*`, `.shr`) intentionally still require a value receiver: reading a scalar through `&T` needs the deref operator, which lands with `&mut T`. Implementation spans `ast-types` (`Type::Reference`, `Expr::Reference`), `syntax-parsing` (`&T` type + prefix `&` borrow), `semantic-analysis` (`Type::Reference`, no-move/Copy rules, auto-deref, `CannotBorrowValue`), and `llvm-backend` (`Type::Reference` → `ptr`, borrow + auto-deref codegen). Tests: 1 semantic-type unit, 3 move-checker unit, 6 integration (`neurc/tests/immutable_borrows.rs`), example `types/immutable_borrows.nr`. 580 tests pass.

---

## [1.30.0] - 2026-06-07

### Added
- `semantic`: `Copy` trait + `@derive(Copy, Clone)` for structs (Phase 1.7). A struct that derives `Copy` is duplicated on assignment instead of moved, so `val b = a` leaves `a` usable; a struct that does *not* derive `Copy` is now move-tracked like `string`: binding, assigning, returning or passing it by value moves the source, and reading it afterward is a `UseOfMovedValue` error. Deriving `Copy` requires every field to be `Copy` (primitive scalars are `Copy`, `string` is not, a struct field is `Copy` only when it derives `Copy`); a violation is a new `CopyDeriveNonCopyField` error. `Copy` implies `Clone`. `@derive(Clone)` (or `Copy`) enables `struct.clone()` as a compiler-known builtin deep copy; a user-defined `clone` method shadows it. Unknown derive arguments (e.g. `Debug`) are accepted and ignored for forward compatibility. Move-tracking is now context-aware (`TypeChecker::is_type_move_tracked` / `is_type_copy`) rather than a property of the type alone. `@derive(...)` attributes now attach to struct definitions (parser + `StructDef.attributes`). Implementation spans `ast-types` (`StructDef.attributes`), `syntax-parsing` (struct attribute parsing), `semantic-analysis` (`copy_structs`/`clone_structs` registries, Copy-field validation pass, struct `.clone()` resolution), and `llvm-backend` (`BuiltinMethod::StructClone`, which loads the aggregate value, a faithful copy while structs are stack-allocated). Tests: 3 parser unit, 5 semantic unit, 5 integration (`neurc/tests/copy_clone.rs`), example `types/copy_clone.nr`. 570 tests pass.

---

## [1.29.0] - 2026-06-07

### Added
- `semantic`: move semantics by default (Phase 1.7). Non-`Copy` owned values are *moved* out of their source binding when bound (`val s2 = s1`), assigned, returned, passed by value to a call, or stored into a struct field; reading the source afterward is a new `UseOfMovedValue` error pointing at where the move happened. `.clone()` (already a builtin) borrows its receiver and is the canonical opt-out. Move tracking is limited to `string`, the only non-`Copy` type the language can construct today; structs stay freely duplicable until `Copy`/`@derive(Copy)` lands (the next Phase 1.7 item). The checker is conservative: it flags only direct place expressions in a consuming position, and `if`/`while`/`for` bodies and `if`-expression arms snapshot/restore move state so a conditional move never leaks onto a path that did not execute it (no false positives; may miss e.g. second-iteration loop moves). Implementation: new `type_checkers/moves.rs` (`record_move`), `SymbolInfo.moved_at` plus `mark_moved`/`clear_moved`/`snapshot_moves`/`restore_moves` on `SymbolTable`, `Type::is_move_tracked()`. Tests: 6 unit (`semantic-analysis`), 5 integration (`neurc/tests/move_semantics.rs`), example `types/move_semantics.nr`. 557 tests pass.

---

## [1.28.1] - 2026-06-05

### Fixed
- `docs`: corrected a pervasive, user-facing error: the getting-started tutorial, troubleshooting guide, and language reference all claimed semicolons were *required* to terminate statements (`val x: i32 = 10  // Semicolon required`). Neuro has **no semicolons**: statements are newline-terminated and a trailing `;` is an `unexpected token Semicolon` parse error. A beginner following `first-program.md` verbatim would hit an immediate parse failure. Rewrote the statement/implicit-return explanation in `docs/getting-started/first-program.md`, `docs/guides/troubleshooting.md`, `docs/language-reference/expressions.md`, and `docs/language-reference/functions.md` to describe newline termination and positional implicit return.
- `docs`: fixed stale example paths left over from the v1.23.1 `examples/` reorg into topic subdirectories. README, CONTRIBUTING, and the getting-started/CLI/compilation guides told users to run `cargo run -p neurc -- compile examples/hello.nr`, which no longer exists (now `examples/basics/hello.nr`); the README "compiles and runs today" link pointed at `examples/neuron.nr` instead of `examples/structs/neuron.nr`. Historical CHANGELOG entries and illustrative `bad.nr`/`mismatch.nr` error-output paths left untouched.
- `docs`: refreshed `docs/README.md` version/footer metadata: version 1.27.0 → 1.28.0, last-updated date, and inkwell 0.8.0 → 0.9.0 (two spots) to match the v1.26.2 bump.

### Added
- `tests`: 3 parser regression tests (`syntax-parsing/tests/error_tests.rs`) asserting that a trailing semicolon after a binding, an expression, or a `return` is a parse error, locking in the no-semicolon language decision so it cannot silently drift from the docs. 546 tests pass.

---

## [1.28.0] - 2026-06-05

### Added
- `parser`: struct field-init shorthand and functional-update syntax (Phase 2A). `Point { x, y }` desugars each bare field to `x: x` at parse time (a `FieldInit` whose value is `Expr::Identifier(field_name)`), so no AST node is added and semantic analysis and codegen are unchanged for shorthand; an undefined name surfaces as the ordinary undefined-variable error). `Point { x: 1.0, ..p }` adds a functional-update base: `Expr::StructLiteral` gained `base: Option<Box<Expr>>`, and the parser stops the field scan at a trailing `..expr`. Semantic analysis checks the base against `Type::Struct(name)` (wrong struct → `Mismatch`) and, when a base is present, skips the missing-field scan since `..base` supplies every unlisted field; a base-less literal still requires all fields (`MissingStructField`). Codegen seeds the LLVM aggregate from the base struct value instead of `undef`, then `insert_value` overwrites each explicit field, so unlisted fields keep the base's values with no reallocation. The type-alias rewrite pass recurses into `base`. Tests: 5 parser unit (`syntax-parsing/tests/expression_tests.rs`), 8 integration (`neurc/tests/struct_shorthand_update.rs`), example `structs/struct_update.nr`. 543 tests pass.

---

## [1.27.0] - 2026-06-05

### Added
- `codegen`: `string.clone()` builtin method (Phase 1.7). Returns a fresh `string` equal to its receiver, the canonical opt-out of move-by-default for non-`Copy` types. Resolved on a `string` receiver in both `semantic-analysis` (`resolve_builtin_method` → `Type::String`) and `llvm-backend` (`BuiltinMethod::StringClone`), duplicated per VSA so neither slice depends on the other. Lowering copies the `{ ptr, len }` fat-pointer value: today strings are immutable and `.rodata`-backed (no heap string type yet), so a value copy is observationally a deep copy; when runtime heap strings land this must duplicate the underlying buffer. Takes no arguments (`ArgumentCountMismatch` otherwise); `.clone()` on a non-`string` receiver remains `MethodNotFound` (`Copy` scalars take the assignment path). Also fixed a latent `span.start` collision: chaining two builtin calls (`s.clone().len()`) nests two `Call` nodes sharing `span.start`, so the `builtin_methods` dispatch map is now keyed by the full span `(start, end)`, unique per node, matching the existing `binary_left_types` workaround. Tests: 2 semantic unit, 1 backend unit, 3 integration (`neurc/tests/builtin_methods.rs`), example `types/string_clone.nr` (exit 5). 530 tests pass.

---

## [1.26.2] - 2026-06-04

### Changed
- `build`: dependency maintenance pass. Removed three dead dependencies from `syntax-parsing` (`lalrpop`, `lalrpop-util`, and `chumsky`) which were declared but never imported (the parser is hand-written Pratt; there was no `.lalrpop` grammar or `build.rs`). This drops their transitive build-time tree (`petgraph`, `regex`, `string_cache`, `bit-set`, `term`, …), trimming the dependency surface and build time. Upgraded `inkwell` 0.8.0 → 0.9.0 (still LLVM 20 via `llvm20-1`; 0.9 adds LLVM 21/22 support and ports to Rust edition 2024, with no backend code changes required), `thiserror` 1 → 2, `toml` 0.8 → 1.1, and `criterion` 0.5 → 0.8 (dev/bench only). `cargo update` swept caret-range drift (unicode-segmentation 1.13, unicode-ident 1.0.24, tempfile 3.27, etc.). `logos` deliberately held at 0.14: the 0.16 engine rewrite trades a slight lexer perf regression for regex correctness we do not currently need. All 526 tests pass; clippy clean.

---

## [1.26.1] - 2026-06-04

### Fixed
- `codegen`: short-circuit `&&` / `||` with a comparison as the **left** operand miscompiled. The type pass stored each binary node's left-operand type at `expr_types[span.start + 1]`, but a binary node and its leftmost descendant share the same `span.start`; the parent's write (e.g. `&&`, left type `Bool`) clobbered the left child comparison's entry (e.g. `i32`). The leftmost comparison was then generated with `left_ty = Bool`, truncating its i32 operands to i1, so `c >= 48 && c <= 57` with `c = 51` wrongly evaluated to `false` (the i1 `-1 >= 0` is false), while `c == 51 && …` and parenthesized `(c >= 48) && …` happened to work. Left-operand types now live in a dedicated `binary_left_types` map keyed by the full span `(start, end)`, which is unique per node and immune to the `span.start` collision. Regression test: `compiler/neurc/tests/short_circuit_runtime.rs`.

---

## [1.26.0] - 2026-06-04

### Added
- `codegen`: panic runtime, covering `panic` / `assert` / `unreachable` (Phase 1.7, syntax). The three panic-family builtins now lower end-to-end with the **abort, no unwinding** contract: `panic(msg: string)` and `unreachable()` print a diagnostic to stderr and terminate via libc `abort()` (SIGABRT); `assert(cond: bool)` branches and aborts only when the condition is false. Diagnostics carry the source location (`message at file:line:col`), threaded into `llvm_backend::compile` via two new `source` / `source_path` parameters and rendered through `source_location::SourceFile`. The diagnostic is written with the POSIX `write` syscall to stderr (fd 2) so it reaches the terminal before the process dies; no unwinding landing pads are emitted, so `Drop`/`defer` (future) will fire only on normal scope exit. The builtins are recognized in both `semantic-analysis` (`resolve_panic_builtin`, returning the divergent `Unknown` type so a panic satisfies any return/binding context, e.g. `func f() -> i32 { panic("x") }`) and `llvm-backend` (`is_panic_builtin` + `panic.rs`); a user function of the same name shadows the builtin. Statements after a divergent call are dropped via new terminated-block guards in `codegen_stmt`/`codegen_return`/`codegen_body`. `checked_*`-style value-position panics and rerouting integer-overflow/bounds checks through this runtime remain follow-ups.

---

## [1.25.0] - 2026-06-04

### Added
- `parser`: `unsafe { }` block infrastructure (Phase 1.7 groundwork, syntax). `unsafe` is now a reserved keyword (`TokenKind::Unsafe`) and `unsafe { … }` parses to a dedicated `Expr::Unsafe { stmts, span }` AST node. The block is an ordinary statement block: it introduces a scope and evaluates to its trailing expression, so it works as an implicit return, a `val` initializer, or a void statement. `unsafe` is deliberately **inert**: it carries no special semantics yet and lowers to identical IR as a bare block (`codegen_block_expr`). The distinct node exists so the Phase 5 GPU-kernel aliasing model can later gate raw `KernelOut` index writes behind `unsafe { }` without re-shaping the grammar. Reserving the keyword means it can no longer be used as an identifier.

---

## [1.24.1] - 2026-06-03

### Changed
- `docs`: synced phase status across all Markdown docs to reflect Phase 1.5 (syntax & semantics stabilization) as complete and Phase 1.7 (ownership & borrow checker) as the active phase. Removed the now-complete Phase 1.5 checklist from `CONTRIBUTING.md`; updated status/roadmap lines in `README.md`, `docs/README.md`, `docs/getting-started/quick-start.md`; corrected "not yet implemented" lists (if/block expressions are implemented; ownership → 1.7, string interpolation → Phase 2); retargeted stale `Phase 1.5` references in `docs/language-reference/{operators,control-flow}.md` and `compiler/semantic-analysis/CONTEXT.md`.

---

## [1.24.0] - 2026-06-03

### Added
- `parser`: type aliases. `type Name = TargetType` introduces a transparent alias: the alias and its target are interchangeable and no new nominal type is created. Aliases resolve in every type-annotation position (variable/const annotations, function parameters and return types, struct fields, and `as` cast targets) and collapse through chains (`type A = B; type B = i32`). Resolution happens entirely at parse time by substituting each aliased annotation with its target type (the same desugaring strategy used for compound assignment), so semantic analysis and codegen are unchanged and never observe an alias. New `TokenKind::Type` keyword and `ParseError::{DuplicateTypeAlias, TypeAliasShadowsBuiltin, CyclicTypeAlias}` diagnostics reject duplicate aliases, aliases that shadow a built-in type, and cyclic alias chains; an unknown target type is still reported by the existing semantic `UnknownTypeName` check against the resolved type, with the span anchored at the alias use site. Scope note: alias substitution applies to type positions only. Using an alias as a value-position constructor or path name is not part of this feature.

---

## [1.23.4] - 2026-06-03

### Fixed
- `build`: release smoke-test harness (`tools/run_release_smoke_tests.py`) referenced `examples/milestone.nr` and `examples/factorial.nr`, which moved to `examples/basics/` when the examples were reorganized. The hard-coded list now points at `basics/milestone.nr` and `basics/factorial.nr`, so the Windows/Linux/macOS release CI jobs find and compile them again (exit codes 8 and 120 unchanged).
- `docs`: updated stale `examples/milestone.nr` / `examples/factorial.nr` paths across `README.md` and `docs/` to the current `examples/basics/` locations.
- `ci`: the Test Suite matrix installed Rust via `dtolnay/rust-toolchain@stable` while overriding `toolchain: ${{ matrix.rust_version }}`. The `@stable` tag hardcodes the channel in the action ref (input `toolchain` is `required: false, default: stable`), so the dynamic override is unsupported and the `nightly` leg bailed out in the action's parse step with `'toolchain' is a required input`. The matrix step now uses `@master` (where `toolchain` is `required: true`), the documented pattern for channels that vary by matrix value. The six fixed-stable `@stable` uses elsewhere are unchanged.

---

## [1.23.3] - 2026-06-02

### Fixed
- `codegen`: logical `&&` and `||` now short-circuit, as the language spec and `docs/language-reference/operators.md` have always promised. The backend previously evaluated **both** operands eagerly and combined them with a plain `and`/`or` on the two `i1` values, so the right-hand side always ran, meaning a guard like `if x != 0 && 10 / x > 0` still executed the division when `x == 0` (SIGFPE), and any RHS side effect fired unconditionally. `codegen_binary` now intercepts `&&`/`||` before operand evaluation and lowers them through `codegen_short_circuit`, which branches on the LHS and only evaluates the RHS on the deciding edge, merging the two results with a phi node (`&&` → `if lhs { rhs } else { false }`, `||` → `if lhs { true } else { rhs }`). The phi captures the true predecessor blocks after each side is emitted, so a RHS that itself appends blocks (e.g. a nested `if`-expression) is handled correctly.
- `codegen`: a `bool`-typed constant whose initializer is a binary expression, such as `const FLAG: bool = true && false`, `const OK: bool = (1 < 2) && (3 < 4)`, `const E: bool = true == true`, including function-scope `const`, no longer aborts compilation with an `internal compiler error: type mismatch in const binary expression`. The const folder (`fold_const`) only had arms for two-integer and two-float operands; bool operands fell through to the catch-all error even though semantic analysis accepted the program. Added a `(Bool, Bool)` arm handling `&&`, `||`, `==`, and `!=`.

---

## [1.23.2] - 2026-06-02

### Fixed
- `codegen`: a tail-position `if`/`else` used as a function's or method's implicit return value is now lowered correctly. A statement-position `if` parses to `Stmt::If`, so the backend's implicit-return detection, which only recognised `Stmt::Expr`, fell through to a void `if` statement and emitted `unreachable` for the non-void return, producing no instruction at `-O0` and letting execution run off the end of the function (segfault or garbage). `codegen_body` now treats a trailing `Stmt::If { else_block: Some(..), .. }` as a value-producing if-expression, and the type pass records its result type at the `if` span so the result slot is allocated. Restores the idiomatic `func f() -> T { if c { a } else { b } }` form, including recursion (`gcd`) and `&self` methods. `examples/structs/neuron.nr` reverts to the idiomatic tail if-expr.

---

## [1.23.1] - 2026-06-02

### Changed
- `tests`/`docs`: reorganized the `examples/` directory into topic subdirectories (`basics/`, `types/`, `operators/`, `control_flow/`, `structs/`, `showcase/`) and made the example test harness self-expanding. `compiler/neurc/tests/examples.rs` now discovers every `.nr` file recursively and checks its exit code against a single manifest, `examples/expected.txt`; adding an example is one new file plus one manifest line, with no Rust edits. The harness fails loudly on an unregistered file, a stale manifest entry, or any exit-code mismatch, so `cargo test --workspace` exercises all examples automatically.

### Added
- `tests`: four "showcase" examples that exercise multiple features together: `showcase/perceptron.nr` (structs + methods + `f64` + branches + loop), `showcase/num_algorithms.nr` (recursion + loops + modulo + saturating arithmetic), `showcase/running_stats.nr` (struct state + field mutation + `&self` method + `f64` division), and `showcase/simulation.nr` (bitwise flags + struct state + `.shr` + `break`).

### Fixed
- `examples`: rewrote example functions that relied on a tail-position `if`/`else` *expression* as the implicit return value to use explicit `return` instead, since that codegen path is currently miscompiled (segfault / wrong value when the result is consumed). `structs/neuron.nr` previously masked the issue by discarding the result; it now observes its activation in the exit code. Removed stray compiled binaries from `examples/` (including a tracked one) and tightened the `.gitignore` rules to cover the new subdirectories.

---

## [1.23.0] - 2026-06-02

### Changed
- `codegen`/`docs`: formalized the string literal vs runtime string distinction (Phase 1.5). String literals are emitted to `.rodata` (never heap-allocated); the trailing NUL is now the named `STRING_NULL_TERMINATOR` constant in `literals.rs`, documented as a C-string/FFI convenience that the fat-pointer `len` deliberately excludes. `len` is the authoritative UTF-8 byte count: interior NUL bytes are legal content and are counted, so consumers must not treat string data as NUL-terminated. Behaviour is unchanged (codegen already computed `len` this way); this item formalizes, documents, and tests the guarantee. New end-to-end tests cover multibyte UTF-8 (`"héllo".len() == 6`) and an interior NUL (`"a\0b".len() == 3`). 506 tests passing.

---

## [1.22.1] - 2026-05-31

### Changed
- `build`/`tests`: refactored the three largest source files into focused modules with no behaviour change (504 tests still pass). `llvm-backend/src/codegen/expressions.rs` (1609 lines) split into an `expressions/` submodule of `mod.rs` (dispatch + shared helpers), `literals.rs`, `binary.rs`, `unary.rs`, `methods.rs`, `control_flow.rs`, each adding to the same `impl CodegenContext` block. `semantic-analysis/tests/integration_tests.rs` (980 lines) split into seven feature suites (`semantics_{functions,control_flow,integers,errors,expression_returns,strings,lints}.rs`). The lexer's `lib.rs` test module (≈540 lines) moved to `lexical-analysis/src/tests.rs`, leaving the slice entry point at 137 lines.

---

## [1.22.0] - 2026-05-31

### Added
- `semantic`/`codegen`: integer primitive methods `wrapping_{add,sub,mul}`, `saturating_{add,sub,mul}`, and the right-shift method `.shr(n)` (Phase 1.5). Each resolves on any integer receiver, takes one same-typed argument, and returns the receiver's type. Wrapping ops emit plain non-trapping two's-complement arithmetic (they never panic, even in debug builds). `.shr(n)` lowers to `ashr` for signed receivers and `lshr` for unsigned. Saturating add/sub use the `llvm.{s,u}{add,sub}.sat` intrinsics; saturating mul uses `{s,u}mul.with.overflow` and selects the saturation bound (unsigned → MAX; signed → MIN/MAX by product sign). Non-integer receivers report `MethodNotFound`; wrong arity reports `ArgumentCountMismatch`; a mismatched argument type reports a type `Mismatch`. `checked_*` (returns `Option<T>`) stays deferred to Phase 2C.

---

## [1.21.0] - 2026-05-31

### Added
- `semantic`/`codegen`: builtin method dispatch on primitive & string types (Phase 1.5). Method-call syntax `receiver.method(args)` now resolves a fixed, compiler-known set of intrinsic methods when the receiver is a non-struct (primitive or string) type, in addition to user-defined `impl` methods. The first intrinsic is `string.len() -> u64`, which lowers to a single `extractvalue` of the fat pointer's stored byte length (O(1), no scan, excludes the null terminator). Unknown builtin methods still report `MethodNotFound`; wrong arity reports `ArgumentCountMismatch`. This unblocks the integer `wrapping_*` / `saturating_*` / `.shr(n)` methods tracked as a separate roadmap item.

---

## [1.20.1] - 2026-05-30

### Fixed
- `build`: disable inkwell's `target-all` default feature so only the x86 target is compiled in. The previous config additively enabled all 17 LLVM target initializers, which failed to link on Windows CI (whose prebuilt LLVM only ships the x86 target libs) with ~79 unresolved `LLVMInitialize*` symbols.
- `tests`: make the integer-overflow end-to-end tests cross-platform. `llvm.trap` is delivered as a signal on Unix (no exit code) but as a negative NTSTATUS exit code on Windows; wrapped-result exit codes are 8-bit on Unix but full-width on Windows. Trap detection and wrap-value checks now handle both.

---

## [1.20.0] - 2026-05-30

### Added
- `codegen`: integer overflow semantics. Runtime `+`, `-`, and `*` on integer types now trap at runtime in debug builds (`-O0`) via the LLVM `{s,u}{add,sub,mul}.with.overflow` intrinsics + `llvm.trap`, and wrap (two's complement) in release builds (`-O1..-O3`). Division, modulo, bitwise ops, and floats are unaffected; compile-time constant folding continues to wrap.
- `tests`: 2 backend unit tests (valid IR at `-O0` and `-O2`) and 4 end-to-end tests (signed/unsigned overflow traps in debug, wraps in release).
- `docs`: `examples/integer_overflow.nr` plus an "Integer Overflow" section in the type-system reference.

---

## [1.19.3] - 2026-05-29

### Changed
- `docs`: reorganized the roadmap by dependency order. Three Phase 1.5 tail items had forward dependencies on later phases and were relocated: `*Assign` traits → Phase 2B (need the trait system), `&string` slice type → Phase 1.7 (needs the `&T` reference type), and `checked_*` integer methods → Phase 2C (need `Option`). Added an explicit "builtin method dispatch on primitive & string types" prerequisite that gates the integer methods and the `.shr(n)` shift method.
- `docs`: corrected the bitwise-operators note: `.shr(n)` is specified as a method but is **not yet implemented** (it needs builtin-method dispatch); the roadmap and CONTRIBUTING.md previously implied it had shipped.
- `docs`: CONTRIBUTING.md now lists only the active phase (Phase 1.5) and links to the README Quick Roadmap for the full multi-phase plan, instead of duplicating phases 1.7/1.8/2.

---

## [1.19.2] - 2026-05-29

### Added
- `tests`: dedicated coverage for underscore digit separators in numeric literals: 5 lexer unit tests (decimal, hex/binary/octal, float fractional + exponent, suffixed int/float, leading-underscore boundary) and 4 end-to-end compile-and-run integration tests.
- `docs`: `examples/underscore_separators.nr` plus a "Digit Separators" note in the type-system reference.

### Notes
- Lexer support for `_` separators already shipped incidentally with the literal-suffix regexes (every numeric pattern carries `_` in its character class and each parser strips it). This release formally validates, documents, and closes out the Phase 1.5 roadmap item. No production code changed.

---

## [1.19.1] - 2026-05-27

### Fixed
- `build`: Windows CI link failure: 79 unresolved LLVM symbols (`LLVMInitializeARMTarget`, `LLVMInitializeAArch64Target`, etc.). Root cause: `inkwell` was built with `target-all` which compiles init stubs for every LLVM backend, but `vovkos/llvm-package-windows` ships only `X86;NVPTX;AMDGPU` targets. Fix: `target-all` → `target-x86`; Neuro calls only `initialize_native()` so this is sufficient on all CI platforms.

### Changed
- `ci`: `security_audit` job now uses `taiki-e/install-action` (prebuilt `cargo-audit` binary, ~2 min faster) instead of `cargo install cargo-audit` from source.
- `ci`: `coverage` job uses `taiki-e/install-action` for `cargo-tarpaulin` (prebuilt binary) and fixes deprecated `--all` flag → `--workspace`. Updates `codecov/codecov-action` v4 → v5.
- `ci`: `test` job toolchain action pinned to `@stable` (was `@master`).
- `ci`: Removed dead `allow_failure: true` matrix label and empty `exclude: []` array from `test` matrix.
- `ci`: `lint` job, removing the redundant `cargo check --workspace` (already covered by clippy).
- `ci`: `build_artifacts` matrix now has `fail-fast: false` so one OS failure doesn't cancel the others.
- `ci`: Windows LLVM install now cached via `actions/cache@v4` keyed on the pinned version string, saving ~5 min per Windows job on cache hit. Install/configure steps separated for clarity.

---

## [1.19.0] - 2026-05-27

### Added
- `semantic`: comparison chain rejection: `a < b < c` is now a compile error with an actionable "use `&&` to combine separate comparisons" suggestion. Covers all six comparison operators (`<`, `>`, `<=`, `>=`, `==`, `!=`). Detection fires in semantic analysis when a comparison operator's LHS is itself a comparison expression.
- `infra`: `BinaryOp::is_comparison()` helper on the AST `BinaryOp` enum.
- `tests`: 5 unit tests in semantic-analysis and 6 integration tests in neurc validating rejection of chained comparisons and acceptance of valid patterns (`a < b`, `a < b && b < c`).

---

## [1.18.2] - 2026-05-25

### Changed
- `docs`: `docs/README.md` "Current Features" section rewritten. It now covers all Phase 1.5 and Phase 2 features (const, compound assignment, `as` casts, inclusive range `..=`, bitwise ops, integer/float literal suffixes, if/block expressions, attribute system, `??` operator, string equality, structs, methods); stale "Phase 1 Complete" heading removed; example programs section expanded with a Neuron (struct + method + if-expression) snippet; Last Updated date corrected to 2026-05-25.
- `docs`: `docs/language-reference/operators.md` Common Patterns section updated, removing three stale "if-as-expression not yet implemented" notes from the Clamping, Sign Determination, and Absolute Value examples; each now shows the idiomatic if-expression form (landed in v1.13.0).
- `docs`: `examples/README.md` updated, adding entries for `structs.nr`, `methods.nr`, `neuron.nr`, and `compound_assignment.nr`; fixed Windows `.exe` paths to Unix paths; updated Known Limitations (borrow checker phase 1.7, `&mut self` deferred); Exit Codes table extended with all missing examples.

---

## [1.18.1] - 2026-05-25

### Changed
- `docs`: `CONTRIBUTING.md` now carries the detailed Phase 1.5 Syntax & Semantics Stabilization checklist (Parser & Syntax Fixes, Language Semantics, String Memory Model) so contributors can see at a glance which items have landed and which are open. Replaces the brief three-bullet Phase 1.5 summary.
- `docs`: `docs/README.md` roadmap table removed; replaced with a pointer to `README.md#quick-roadmap` (public quick view) and `CONTRIBUTING.md` (detailed checklists). Roadmap content now lives in exactly three places: `README.md`, `CONTRIBUTING.md`, `.idea/roadmap.md`.

---

## [1.18.0] - 2026-05-25

### Added
- `lexer`: float literal type suffixes `f32` / `f64`: `1.5f32`, `2.0f64`, `1e10f32`, `1.5e-5f64` now tokenize to a dedicated `TokenKind::FloatSuffix(FloatSuffixToken { value, suffix })` token, mirroring the existing integer-suffix encoding. Two new `priority = 3` regexes (fractional and exponent-only forms) sit above the bare-float patterns so logos longest-match always picks the suffixed token.
- `parser`: `parse_prefix` handles `TokenKind::FloatSuffix(tok)` → `Literal::Float(tok.value, Some(tok.suffix))`; plain `TokenKind::Float(f)` now produces `Literal::Float(f, None)`.
- `semantic`: `infer_suffixed_float_type` short-circuits contextual inference when a suffix is present and pins the literal to `Type::F32` / `Type::F64` via `float_suffix_to_type`. Annotation mismatches (e.g. `val x: f32 = 1.5f64`) surface through the existing assignment type-check path.
- `codegen`: `codegen_literal` and the type pass route `Literal::Float(_, Some(F32))` to `f32_type().const_float(_)` and the `None`/`Some(F64)` paths to `f64_type().const_float(_)`.
- `infra`: new `FloatSuffix` enum in `shared-types`; `Literal::Float(f64)` → `Literal::Float(f64, Option<FloatSuffix>)` to carry the explicit type suffix from the lexer through to codegen.
- `tests`: new lexer, parser, and `neurc` integration tests covering `f32` / `f64` suffixes, the exponent form, annotation consistency, the f32/f64 mismatch error path, and the unchanged default-`f64` behavior for unsuffixed literals.
- `docs`: language reference updated to document float literal type suffixes; new `examples/float_suffixes.nr` runnable example.

---

## [1.17.8] - 2026-05-24

### Changed
- `docs`: README "Current Memory Model" warning rewritten for accuracy, having verified that the compiler currently emits zero heap allocations (string literals land in `.rodata` via `build_global_string_ptr`; no `malloc`/`build_malloc`/`build_free` call sites anywhere in `compiler/`), so the previous "every string value is currently leaked" wording overstated the present-day risk. The new wording explains that no leak exists today because no heap ops exist, but every future heap value will leak until ownership semantics (Phase 1.7) ship.
- `docs`: README roadmap table rebalanced to match the new `.idea/roadmap.md` structure: Phase 1.5 narrowed to syntax/semantics stabilization; new Phase 1.7 (ownership & borrow checker) and Phase 1.8 (HIR + `melior` plumbing) extracted from the old Phase 1.5 mega-bucket; async runtime split out of Phase 6 into Phase 7; Python FFI / advanced syntax bundled as Phase 8; developer experience (LSP, formatter) promoted to its own Phase 9; package manager + opt passes as Phase 10.

### Changed (private, not in git)
- `.idea/roadmap.md` rewritten and rebalanced against `.idea/syntax.md` v4.5
  - All previously-checked items preserved verbatim (parser fixes, `const`, compound assignment, `as` casts, `..=`, bitwise ops, integer suffixes, if/block expressions, IEEE-754, integer magnitude rule, `while true` lint, `??` associativity, string fat pointers, string equality, LLVM 20 upgrade)
  - Phase 1.5 scope reduced to frontend / type-checker / scalar-codegen work; added missing items (float literal suffixes, comparison chain rejection, digit separators, integer overflow semantics, `&string` slice type)
  - Phase 1.7 (ownership + borrow checker) extracted as its own multi-month milestone: move semantics, `Copy`, `.clone()`, `&T` / `&mut T`, lifetimes, `Drop`, ARC removal, `unsafe { }` infra, runtime string ops
  - Phase 1.8 (HIR + `melior` plumbing) extracted: `neuro-hir` crate, `mlir-backend` scaffold, HIR-routed lowering
  - Phase 2 subdivided into 2A (arrays, tuples, enums, pattern matching, type aliases, newtypes, struct shorthand/update), 2B (generics, traits, operator traits, closures), 2C (Option/Result, `??`, `?`, `val-else`, modules, `import`/`export`, prelude), 2D (string interpolation, triple-quoted strings, nested comments, named arguments)
  - Phase 3 subdivided into 3A (tensor core + ownership + DLPack + reductions + sort/argsort/topk), 3B (MLIR linalg lowering + matmul), 3C (pool allocator, `PoolAware`, LIFO, await-in-pool diagnostic), 3D (pipeline `|>`, composition `>>`, einsum, functional ops)
  - Phase 4 picked up higher-order derivatives and `@no_grad` / `@detach`, previously missing
  - Phase 5 picked up device management primitives
  - Phase 7 created from the async/concurrency cluster previously buried in Phase 6: `async func`, `Future<T>`, `spawn`, `JoinHandle`, `join`/`race`, executor
  - Phase 8 created: Python FFI + DLPack + spread + advanced pattern matching + custom attributes + `defer`, all previously absent
  - Phase 9 created: LSP + diagnostic polish + `neuro-fmt`
  - Phase 10: `neurpm` + optimization passes
  - Cross-cutting tracks documented at top: diagnostics, tests/benchmarks, docs

---

## [1.17.7] - 2026-05-24

### Fixed
- `docs`: README license references updated from NSSL v2.0 to v2.1 (badge, License section heading, and license link). The actual `LICENSE` file is v2.1 since 1.17.5 but README was not updated at the time
- `docs`: README Current Capabilities table, adding missing rows for compound assignment operators (`+=`, `-=`, `*=`, `/=`, `%=`, implemented in v1.11.7) and the attribute/lint system (`@allow(...)` + `while true` lint, implemented in v1.17.0)

---

## [1.17.6] - 2026-05-24

### Added
- Demo GIF (`assets/demo.gif`) showing `neurc compile examples/neuron.nr` and instant execution of the resulting native binary, embedded near the top of `README.md`

---

## [1.17.5] - 2026-05-24

### Changed (License v2.0 → v2.1)
- Removed `Non-Public Proprietary Elements` concept (§ 1.7, § 9.3, § 13.1(g), checklist line) and the dependency on a non-existent `PROPRIETARY.md` file. License scope is now fully self-contained and no longer expandable via an external mutable file
- Tightened § 12.3 contributor relicensing: dropped GPL v3 from the enumerated future-license list (semantic mismatch with a source-available project); kept future NSSL versions, Apache 2.0, and mutually agreed licenses; any other relicensing now requires explicit per-contributor written consent
- Added explicit acceptance mechanism for § 12.3 via DCO sign-off: contributors must use `git commit -s`, and unsigned contributions are not accepted
- Added § 12.5 **Patent Grant**: Apache-2.0-style perpetual, worldwide, royalty-free patent license from each Contributor, with defensive patent-retaliation termination, closing a material gap as the project matures
- Added § 1.12 `Patent Claims` definition to support § 12.5
- Softened § 4.3(c) alpha-notice exemption: distributors now assume liability only for their own certification statement and user-facing warranties, not for the upstream Software (which remains governed by §§ 14–15), making the exemption practically usable
- Added § 16.5 mandatory-law / consumer-protection carveout: forum, choice-of-law, and arbitration provisions of § 16 do not override non-waivable mandatory rules in a natural-person Recipient's habitual residence
- § 16.2 arbitration default is now fully remote (written submission + video conference) unless a party demonstrates a specific need for in-person proceedings
- Rewrote § 17.3 severability fallback to use breach-of-confidence / unfair-competition framing instead of trade-secret + proprietary-elements

### Changed (CONTRIBUTING.md)
- New **Developer Certificate of Origin** section documenting the DCO text, the `git commit -s` workflow, the relationship to § 12.3 relicensing acceptance, and the CI enforcement rule
- Pre-submission checklist now requires `Signed-off-by:` on every commit
- License section rewritten to reference NSSL v2.1, § 12.3 acceptance, and the § 12.5 patent grant

---

## [1.17.4] - 2026-05-24

### Changed
- `docs`: replaced factorial Quick Example in README with a compilable `Neuron` perceptron example (`examples/neuron.nr`) that demonstrates structs, `impl` blocks, associated functions, instance methods, if-expressions, and implicit returns, verified to compile and run
- `docs`: elevated memory leak warning from buried table paragraph to a prominent blockquote with contributor call-to-action
- `docs`: rewrote License section with plain-language summary, explicit "what you can do" / "what requires a license" breakdown, and Apache 2.0 transition commitment
- `docs`: updated license badge to reflect "Neuro Shared Source → Apache 2.0" framing

### Changed (License)
- Renamed license from "Neuro Source-Available License v1.0" to "Neuro Shared Source License v2.0"
- Added unconditional **Compiled Program Exemption** (§ 2): programs compiled by Neuro are fully exempt from the license and may be used/sold under any terms
- Added **OSI Transition Commitment**: all code merged before Phase 2 milestone will be concurrently published under Apache 2.0 upon that milestone's announcement
- Added **Tooling and Integration** exemption (§ 3.5): tools, plugins, and editor extensions that invoke the compiler are not subject to the Commercial Distribution restriction
- Contributors explicitly consent to the Apache 2.0 transition via § 12.3

---

## [1.17.3] - 2026-05-24

### Fixed
- `ci`: Windows LLVM setup, replacing the official LLVM NSIS installer (which omits `llvm-config.exe`, headers, and static `.lib` files, making it unusable for `llvm-sys`) with the full MSVC dev build from `vovkos/llvm-package-windows` 20.1.8 (`msvcrt`/`/MD` variant matching Rust's default CRT linkage); fixes "llvm-config.exe not found at C:\\LLVM\\bin\\llvm-config.exe" on `windows-latest` runners

---

## [1.17.2] - 2026-05-20

### Fixed
- `ci`: Windows LLVM setup, detecting an existing LLVM 20.x dev install before attempting installation; fall back to official NSIS installer (20.1.8) instead of Chocolatey, which fails when a newer runtime-only version is already present on the runner
- `docs`: updated Windows installation guide to LLVM 20.1.8 and clarified install path constraint

---

## [1.17.1] - 2026-05-20

### Added
- `docs`: `SECURITY.md`, covering vulnerability reporting via GitHub private advisory, response timeline, security surface definition
- `docs`: `CODE_OF_CONDUCT.md`, Contributor Covenant v2.1
- `docs`: `DESIGN.md`, covering language design principles, non-goals, and AI-first rationale
- `docs`: `DESIGN.md` linked from `README.md` ToC and `CONTRIBUTING.md` codebase reading list

### Fixed
- `docs`: license name in `CONTRIBUTING.md` corrected from "GNU GPL v3.0 with Neuro Exceptions" to "Neuro Source-Available License"

---

## [1.17.0] - 2026-05-20

### Added
- `infra`: `Attribute { name, args, span }` AST node; `FunctionDef` and `MethodDef` now carry `attributes: Vec<Attribute>` (Phase 1.5)
- `parser`: `parse_attributes` consumes `@name` / `@name(arg, ...)` prefixes before any `func` definition, including methods in `impl` blocks
- `semantic`: lint infrastructure: `Warning` / `WarningCode` public types; `type_check` now returns `Result<Vec<Warning>, Vec<TypeError>>`
- `semantic`: `prefer-loop-over-while-true` lint, which fires on bare `while true { ... }`; suppressed by `@allow(prefer_loop_over_while_true)` on the enclosing function/method
- `codegen`: lint warnings forwarded to stderr by `neurc check` and `neurc compile`; never block compilation
- `tests`: attribute parsing coverage (free functions, methods, multi-arg, bare, struct-rejection) and lint emission/suppression coverage in semantic-analysis and neurc integration tests
- `docs`: lint section in `docs/language-reference/control-flow.md`; `examples/while_true_lint.nr` runnable demo

---

## [1.16.0] - 2026-05-18

### Added
- `lexer`: `??` token (`TokenKind::QuestionQuestion`) for null/error coalescing
- `parser`: `BinaryOp::NullCoalesce` with R-to-L associativity per Appendix B row 14 (Phase 1.5)
- `tests`: parser tests pinning `a ?? b ?? c` to `a ?? (b ?? c)` and `a ?? b || c` to `a ?? (b || c)`

### Changed
- `semantic`: `??` rejected via new `OperatorNotYetSupported` diagnostic until Option/Result land in Phase 2

---

## [1.15.0] - 2026-05-13

### Changed
- `semantic`: restrict inequality operators `<, >, <=, >=` to numeric types (ints and floats)
- `tests`: add IEEE-754 testing for native float comparisons testing NaN semantics

---

## [1.14.0] - 2026-05-13

### Changed
- `semantic`: unannotated integer literals out of i32 range yield error rather than promote to i64 (Phase 1.5)
- VSA_4_3.xml changed to VSA.md, saving around 2500 tokens in size

---

## [1.13.0] - 2026-04-28

### Added
- **If-expressions and block expressions as values** (Phase 1.5)
  - `if`/`else` chains now produce values when used in expression position:
    `val abs = if x >= 0 { x } else { 0 - x }`
  - `else if` chains work in expression position:
    `val s = if n < 0 { -1 } else if n == 0 { 0 } else { 1 }`
  - Bare block expressions produce the value of their trailing expression:
    `val r = { val a = 3; val b = 4; a + b }`
  - Both forms are fully type-checked: all arms must produce the same type;
    if-without-else has type `Void` and cannot be used as a value.
  - All four compiler stages updated: AST (`Expr::If`, `Expr::Block`),
    parser, type checker, LLVM backend (alloca-based lowering; mem2reg promotes
    to SSA registers in optimised builds).

### Internal
- `codegen_expr` and all callee helpers upgraded from `&self` to `&mut self`
  (required because `Expr::If` codegen appends basic blocks and calls
  `codegen_stmt`).

### Tests
- Added `compiler/neurc/tests/if_block_expressions.rs`, with 7 integration tests.
- Added `examples/if_block_expressions.nr` example; wired into `examples.rs` test suite.
  Total test count raised from 428 to 436.

---

## [1.12.3] - 2026-04-27

### Fixed
- **Codegen bug:** `const` declarations with non-i32 types (e.g. `i64`, `u8`) were
  silently emitted as i32 LLVM constants, truncating values > 2 147 483 647.
  Both module-level (`const X: i64 = …`) and function-body (`const X: i64 = …`)
  constants are now emitted at the correct declared bit-width.

### Tests
- Added `compiler/neurc/tests/examples.rs`, with 22 integration tests that compile and
  execute every `.nr` file in `examples/` and assert the expected exit code.
  Total test count raised from 406 to 428.

### Documentation
- `docs/getting-started/first-program.md`: fixed f32/f64 code sample (`pi: f32 * 2.0`
  was a type error); updated stale note about float literal inference.
- `docs/language-reference/operators.md`: marked clamping / sign / abs examples that
  use `if`-as-expression as not yet implemented (Phase 1.5); added working workarounds.

---

## [1.12.2] - 2026-04-18

### Documentation
- Added complete Windows 10/11 installation guide to README (MSVC Build Tools,
  rustup, LLVM 20 installer, env var setup, PATH, troubleshooting).
- Aligned Linux/macOS installation sections: added Rust install step and
  `cargo install` step to Ubuntu/Debian and macOS sections.
- Replaced hardcoded Linux-only `LLVM_SYS_201_PREFIX=…` prefix in the
  Development section with a platform-neutral note and a Windows PowerShell
  snippet.

---

## [1.12.1] - 2026-04-18

### Fixed
- Windows CI: NSIS installer called with single-string `/S /D=C:\LLVM` argument
  (array form caused silent misparse, leaving llvm-config in the default path).
- Windows CI: upgraded pinned LLVM from 20.1.2 → 20.1.4; switched download
  from `Invoke-WebRequest` to `curl.exe` for reliability on large binaries.
- Windows CI: added fallback path search (`C:\Program Files\LLVM`) and PATH
  scan so the step self-heals if the custom install dir is ignored.
- Verify step: replaced `"$LLVM_SYS_201_PREFIX/bin/llvm-config"` with plain
  `llvm-config` (from PATH) to avoid Git Bash backslash path failures on
  Windows runners.

---

## [1.12.0] - 2026-04-18

### Added

- **lexer**: Integer literal type suffixes: `42i64`, `255u8`, `0xFFu8`, `0b1010i32`
  - All eight suffix variants: `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`
  - New `TokenKind::IntegerSuffix(IntegerSuffixToken)` emitted by four new regexes (decimal,
    binary, octal, hex) at `priority = 2`; logos maximal munch picks `42i64` as one token
  - `IntegerSuffixToken { value: i64, suffix: IntSuffix }` exported from `lexical-analysis`
  - `IntSuffix` enum added to `shared-types`; `Literal::Integer` now carries `Option<IntSuffix>`
- **parser**: `parse_prefix` maps `IntegerSuffix` tokens to `Literal::Integer(v, Some(s))`
- **semantic**: Suffix present → `infer_suffixed_integer_type` bypasses contextual inference,
  range-checks value, returns the suffix type; `300u8` is a compile error
- **codegen**: `codegen_literal` emits correct LLVM integer width (i8/i16/i32/i64) for suffix;
  `type_pass` infers correct expression type for binary ops on suffixed literals
- **tests**: 6 new integration tests; total 406 passing (was 397)

---

## [1.11.9] - 2026-04-18

### Fixed

- **codegen**: Integer and float variable declarations with explicit type annotations
  now emit the correct LLVM alloca width and coerce the initialiser to match
  - Previously `val x: i64 = 255` emitted an `i32` alloca; passing two such
    variables to an `i64`-typed function caused an LLVM verifier type mismatch
  - Fix: `codegen_var_decl` uses the declared annotation type for the alloca;
    `coerce_if_needed` handles `sext`/`zext`/`trunc`/`fpext`/`fptrunc` as needed
  - Binary expressions (`a + literal`) also coerce the right-hand literal to
    match the left-hand operand's semantic type, eliminating IR type mismatches
  - `type_pass.rs` `type_env` now records the declared annotation type (not the
    literal's default type) so downstream codegen lookups agree
  - Three regression tests added in `type_inference::codegen_regressions`:
    `regression_i64_annotation_creates_i64_alloca`,
    `regression_f32_annotation_truncates_f64_literal`,
    `regression_i64_literal_in_binary_expression`

---

## [1.11.8] - 2026-04-18

### Fixed

- **codegen**: `if`/`else` where all branches return explicitly now compiles correctly
  - Previously emitted a false "missing return" error because the dead merge block
    after all-returning branches had no LLVM terminator
  - Fix: emit `unreachable` for dead merge blocks; LLVM eliminates them during
    optimisation. Applies to both free functions and `impl` methods.
  - Two regression tests added: `regression_if_else_all_branches_return_no_missing_return_error`
    and `regression_else_if_all_branches_return`

---

## [1.11.7] - 2026-04-18

### Added

- **lexer/parser/semantic/codegen**: Bitwise operators `&`, `|`, `^`, `~`, `<<`
  - New tokens: `Pipe` (`|`), `Caret` (`^`), `Tilde` (`~`), `LeftShift` (`<<`); `Amp` wired as binary op
  - New AST variants: `BinaryOp::{BitAnd, BitOr, BitXor, Shl}`, `UnaryOp::BitNot`
  - New precedence levels (Appendix B): `Shift` (7), `BitwiseAnd` (8), `BitwiseXor` (9), `BitwiseOr` (10)
  - Type checker enforces integer-only operands; floats and bools are rejected
  - LLVM codegen: `build_and`/`build_or`/`build_xor`/`build_left_shift`/`build_not`; const folding included
  - 10 integration tests covering all operators, precedence, i64, and type-error rejection

- **lexer/parser/semantic/codegen**: `const` declarations
  - `const NAME: Type = expr` at module scope and inside function bodies
  - Module-level consts emitted as `@NAME = internal constant` LLVM globals; visible
    to all functions via a pre-registration pass (forward references work regardless
    of source order)
  - Function-body consts folded in Rust (`FoldedConst`) and stored as compile-time
    values, with no `alloca` emitted
  - RHS must be a constant expression (literals, arithmetic/unary/cast on literals,
    or identifiers of previously declared consts); function calls and runtime values
    are rejected with `InvalidConstExpr`
  - Duplicate const names are rejected at both module and function scope
  - 9 integration tests covering: module const, multiple consts, body const,
    arithmetic folding, forward references, and rejection of non-const/duplicate RHS

- **semantic**: add support for explicit numeric type casts
  - `as` type cast expressions now parsed via Pratt precedence `Cast` level
  - Supports numeric width conversions, signed/unsigned matching, float to int, and bool to int casts
  - Lowered natively into LLVM type conversions (`zext`, `sext`, `trunc`, `fpext`, `fptrunc`, `fptosi`, `fptoui`, `sitofp`, `uitofp`, etc)

- **ast-types/parser/codegen**: Inclusive range `..=` in `for` loops
  - `ForRange` AST node now handles an `inclusive: bool` flag.
  - `for i in 0..=10` emits an inclusive upper bound (`<=`) instead of exclusive (`<`).
- **lexer/parser**: Compound assignment operators `+=`, `-=`, `*=`, `/=`, `%=`
  - Five new token variants in `lexical-analysis`; logos longest-match ensures `+=` etc. are consumed as single tokens
  - `parse_compound_assignment_stmt` desugars `target OP= rhs` → `Stmt::Assignment { value: Expr::Binary }` at parse time
  - No new AST nodes; semantic analysis and codegen unchanged
  - 8 integration tests covering all operators, loop accumulator patterns, and desugar equivalence

### Fixed

- **parser**: `else if` condition: `no_struct_lit` guard missing
  - Setting `no_struct_lit = true` around each `else if` condition prevents a bare
    identifier (e.g. `else if isValid {`) from having its block-opening `{` consumed
    as a struct literal opener, corrupting the parse tree
- **codegen**: `else if … else` chain: final `else` body executed unconditionally
  - Replaced the flat loop over `else_if_blocks` with a recursive `split_first` call
    that passes the remaining arms and the `else_block` down, keeping each arm
    mutually exclusive with all subsequent arms

---

## [0.1.1] - 2026-03-28

### Added

- **parser/semantic/codegen**: `impl` blocks: methods and associated functions on structs
  - `impl TypeName { func method(&self) ... func assoc(args) ... }` parsed as `Item::Impl`
  - `&self` instance methods lowered to LLVM free functions under mangled names `StructName__methodName`; struct passed by value as first parameter
  - Associated functions (no `self`) called via `TypeName::func(args)` path syntax; `Expr::Path` AST node added
  - Method calls `instance.method(args)` recognised in semantic analysis and codegen via `Call { func: FieldAccess }` shape
  - `&mut self` and consuming `self` rejected at semantic analysis with actionable error until ownership semantics land
  - Three-pass `check_program`: struct pre-registration → impl signature registration → body checking
  - `Amp` (`&`) token added to lexer; logos longest-match keeps `&&` as `AmpAmp`
  - 8 new integration tests covering all acceptance criteria

- **parser/semantic/codegen**: Struct types: definition, instantiation, field access, and field mutation
  - `struct Name { field: Type, ... }` declarations parsed as `Item::Struct`
  - Struct literal expressions `Name { field: value, ... }` with full type checking
  - Field read via `.field` infix (`Expr::FieldAccess`), codegen via LLVM `build_struct_gep` + `build_load`
  - Field write `obj.field = value` on `mut` bindings (`Stmt::FieldAssignment`), codegen via `build_struct_gep` + `build_store`
  - Two-pass semantic analysis: structs pre-registered before function bodies are checked, so definition order doesn't matter
  - Nominal typing: `Type::Struct(name)` matched by name; struct-literal fields validated for presence, uniqueness, and type
  - Immutability enforced: mutating a field of a `val` binding is a compile error (`AssignToImmutableField`)
  - `no_struct_lit` parser flag prevents `{ }` after bare identifiers from being parsed as struct literals inside `if`/`while`/`for` conditions
  - 10 integration tests in `compiler/neurc/tests/structs.rs` covering all acceptance criteria
  - `examples/structs.nr` runnable example

- **codegen**: String equality operators `==` and `!=`
  - Lowered to length check (fast path) + `memcmp` call via external libc symbol
  - `select` keeps `memcmp` safe when lengths differ (passes `n=0`)
  - 4 integration tests added to `neurc/tests/string_type.rs`
  - `docs/language-reference/operators.md` and `README.md` updated

- **control-flow**: Exclusive range `for` loops (`for i in 0..n`) end-to-end
  - `Stmt::ForRange` AST node in `ast-types`
  - Parser support for `for <ident> in <expr>..<expr> { ... }`
  - Semantic validation for integer range bounds and loop-scoped iterator binding
  - LLVM codegen with dedicated step block so `continue` advances the iterator correctly
  - Parser, semantic, and neurc integration tests

- **control-flow**: `break` and `continue` for `while` loops
  - `Stmt::Break` and `Stmt::Continue` AST nodes in `ast-types`
  - Semantic validation: `BreakOutsideLoop` / `ContinueOutsideLoop` errors
  - LLVM codegen loop-target stack for `break`/`continue` control transfer

- **control-flow**: `while` loops end-to-end
  - `Stmt::While` AST node; `while <condition> { ... }` syntax
  - Boolean loop condition enforcement in type checker
  - LLVM IR: `while.cond` / `while.body` / `while.exit` basic blocks

- **neurc**: `neurc compile <file.nr>` produces executables on Linux, macOS, Windows
  - Multi-stage linker fallback: clang → lld-link → MSVC/cc
  - Platform-specific object file handling
  - 16 end-to-end integration tests

- **neurc**: CLI contract integration test suite (`tests/cli_contract.rs`)
  - `neurc check` success path writes to stdout, empty stderr
  - `neurc check` type errors return non-zero exit and print diagnostics to stderr
  - `neurc compile` type errors return non-zero exit with failure diagnostics

- **semantic-analysis**: Contextual type inference for numeric literals
  - Integers and floats infer type from declaration/parameter/return context
  - Range validation: `300` cannot be assigned to `i8`
  - Defaults: integers → `i32`, floats → `f64`; large integers auto-promote to `i64`
  - `IntegerLiteralOutOfRange` error type

- **semantic-analysis**: Full type checking
  - Types: i32, i64, f32, f64, bool
  - Function signature validation and lexical scoping with variable shadowing
  - Multiple-error collection (fail-slow strategy)
  - 24 tests

- **semantic-analysis / lexical-analysis / llvm-backend**: String type (Phase 1)
  - `Type::String` in the type system; string literal checking and propagation
  - LLVM IR: string literals as global constants, opaque pointer mapping (LLVM 15+ style)
  - C-style null-terminated implementation (fat-pointer refactor planned for Phase 1.5)
  - Full escape sequence support: `\n`, `\r`, `\t`, `\\`, `\"`, `\0`, `\xNN`, `\u{NNNN}`

- **syntax-parsing / semantic-analysis / llvm-backend**: Mutable variable reassignment
  - `Stmt::Assign` AST node; `mut x: i32 = 0; x = 10` syntax
  - `SymbolInfo` tracks mutability; `AssignToImmutable` error for `val` targets
  - LLVM `store` instruction for assignment codegen

- **semantic-analysis / llvm-backend**: Extended primitive types
  - Signed: i8, i16 (complementing i32, i64)
  - Unsigned: u8, u16, u32, u64
  - Signedness-aware codegen: `sdiv`/`udiv`, `srem`/`urem`, `icmp s*/u*`

- **llvm-backend**: Complete LLVM code generation
  - Function codegen with parameters and return values
  - Expression codegen (arithmetic, comparison, logical)
  - Statement codegen (variables, return, if/else)
  - Object code emission for the native target
  - 4 tests

- **syntax-parsing**: Statement and function parsing
  - Variable declarations, return statements, expression statements
  - Function definitions with parameters and return types
  - If/else with multiple else-if clauses
  - 39 additional tests (65 total)

- **syntax-parsing**: Comprehensive test suite (117 tests)
  - `expression_tests.rs` (34), `statement_tests.rs` (20), `function_tests.rs` (16),
    `error_tests.rs` (31), `integration_tests.rs` (16)

### Fixed

- **codegen**: `codegen_if` branch check used the stale `then_bb`/`else_bb` reference
  after nested control flow moved the builder to an inner merge block, replaced with
  `builder.get_insert_block()` check (mirrors the existing pattern in `codegen_while`)
- **codegen**: `codegen_binary` read `span.start` (result type, e.g. `Bool`) instead of
  `span.start + 1` (left-operand type). This silently broke float comparisons and
  prevented string equality dispatch

### Changed

- **codegen**: String type now uses fat pointer `{ ptr, i64 }` ABI instead of bare `ptr`
  - `type_mapping.rs`: `Type::String` maps to anonymous LLVM struct `{ ptr, i64 }`
  - `codegen.rs`: string literals built via `insertvalue` instructions; field 0 = pointer to
    null-terminated UTF-8 bytes in `.rodata`, field 1 = byte count excluding null terminator
  - `lib.rs`: target machine relocation model changed from `RelocMode::Default` to
    `RelocMode::PIC` so emitted object files are linkable into PIE executables on modern Linux
  - `llvm-backend/CONTEXT.md`: String ABI section added documenting the fat pointer layout
- **infra**: `OptimizationLevel` default impl replaced with `#[derive(Default)]` + `#[default]`
  on `O0` (clippy `derivable_impls`)
- **llvm-backend**: Upgraded inkwell `0.6.0` (LLVM 18) → `0.8.0` (LLVM 20)
  - Updated `[workspace.dependencies]` inkwell feature flag to `llvm20-1`
  - Raised minimum Rust version (`rust-version`) from `1.70` to `1.85`
  - `LLVM_SYS_201_PREFIX` is now the required build-time env var (e.g. `/usr/lib/llvm20`)
  - Fixed `codegen.rs`: `try_as_basic_value().left()` → `.basic()` (inkwell 0.8 `ValueKind` API)
  - Updated `compiler/llvm-backend/CONTEXT.md` with LLVM 20 reference and future MLIR plan
  - Updated `.idea/roadmap.md` (v4.1) and `.idea/idea.md` with accurate backend stack,
    MLIR lowering strategy, Enzyme MLIR dialect plan, and GPU dialect paths
- **architecture-tests**: Renamed `test_all_slices_have_readme` → `test_all_slices_have_context_md`
  README.md files replaced by CONTEXT.md across all slices; required sections updated to
  `Purpose`, `Entry Point`, `Data Ownership`, `Shared Kernel`
- **workspace**: Repository and homepage URLs updated to `github.com/PanzerPeter/Neuro`
- **workspace**: `Cargo.lock` format upgraded to version 4 (Cargo 1.85+)
- **neurc**: Improved linker detection with detailed error messages

### Fixed

- **neurc**: Object file linking race condition with tempfile cleanup
- **llvm-backend**: Type inference for identifiers and function calls
- **lexical-analysis**: `InvalidEscape` and `UnterminatedString` no longer masked as `UnexpectedChar`
- **syntax-parsing**: Hardcoded `Span::new(0, 0)` in `token_to_binary_op` error path replaced with the token's actual span
- **syntax-parsing**: Added maximum expression nesting depth (256) to prevent stack overflow
- **syntax-parsing**: Duplicate parameter names in function definitions now produce a compile error
- **semantic-analysis**: Symbol table correctly tracks mutability for all declaration forms

### Architecture

- Extracted AST types from `syntax-parsing` into new `compiler/infrastructure/ast-types` crate
  - `semantic-analysis` and `llvm-backend` now depend on `ast-types`, not `syntax-parsing`
  - VSA cross-slice dependency eliminated; `syntax-parsing` maintains backward-compatible re-exports
- Replaced per-slice `README.md` with `CONTEXT.md` (AI-contract files) across all feature slices
  - Sections: Purpose, Entry Point, Data Ownership, Shared Kernel, Notes
  - Architecture test `test_all_slices_have_context_md` enforces compliance
- Removed direct `llvm-backend` → `semantic-analysis` production dependency
  - `neurc` remains the single orchestration boundary for parse → type-check → codegen
  - `llvm-backend` uses a backend-local type model for codegen decisions

### Infrastructure

- CI: dedicated `Architecture` gate runs `cargo test -p neurc --test architecture_tests`
- CI: docs-consistency gate (`tools/check_docs_consistency.py`) on every push/PR
- CI: benchmark regression gate (`tools/check_benchmark_regression.py`) for `llvm-backend`
- CI: cross-platform release smoke gate, building `neurc` on Linux, macOS, Windows
  and executes representative examples via `tools/run_release_smoke_tests.py`

---

## [0.1.0] - 2025-01-21

### Initial Release: Lexer and Expression Parser

### Added

- **lexical-analysis**: Complete tokenizer
  - Phase 1 keywords, number literals (binary/octal/hex/decimal/float), string literals,
    line and block comments, source span tracking
  - 28 tests

- **syntax-parsing**: Expression parser with Pratt precedence climbing
  - Literals, identifiers, function calls, binary and unary operators, parenthesized expressions
  - 26 tests

- **infrastructure**: Workspace setup with Vertical Slice Architecture (VSA)
  - inkwell 0.6.0 (LLVM 18 bindings), replaced by LLVM 20 in Unreleased

### Fixed

- String error reporting (unterminated strings, invalid escapes)
- Redundant closure warnings in Unicode validation
