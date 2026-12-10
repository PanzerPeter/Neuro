# Known Bugs

Open defects only, newest first. Every confirmed bug that is not yet fixed has a numbered
`BUG-NNN` entry here; when a bug is fixed its entry is **deleted**, the fix lives in
`CHANGELOG.md`, in the affected slice's `CONTEXT.md`, and in its regression test. IDs are
never reused, so numbering stays stable as entries are removed.

## BUG-185: three diagnostics cascade from an earlier error or misname their rule

- **Status**: open, confirmed
- **Area**: `semantic-analysis` (borrow-target check, method lookup on a bounded parameter,
  the `DynamicNameNotAllowed` message in `errors.rs`)
- **Severity**: minor. Each program is rightly refused; the extra or misleading error costs the
  reader time

**Minimal repro**

```neuro
func total(a: &impl Shape) -> f64 { a.area() }

func main() -> i32 {
    val x = &mut nope
    0
}
```

Expected: `unknown trait 'Shape'` and `undefined variable 'nope'`, one error each. Observed: a
third error, `type '__impl0' has no method 'area'`, which names a compiler-made parameter, and a
fourth, "cannot borrow this expression: `&` requires a place", reported before the undefined
variable. With a method named `step` the cascade is the range stride error instead.

A third shape misleads on its own: a `?B` in a `@gpu`, `@grad` or `@kernel` signature (refused
by design) is told that a dynamic name may be written "at the top of a parameter's ... tensor
type ... in a return type", which are the positions it was written in.

**Workaround**: read the first error only.

**Fix sketch**: skip the place check when the operand's type is already the error type; type a
parameter whose only bound is unknown as the error type so its method calls stay silent; add
"outside `@grad`, `@gpu` and `@kernel` signatures" to the dynamic-name message.

## BUG-184: `Vec::new::<T>()` ignores its type argument

- **Status**: open, confirmed
- **Area**: `semantic-analysis` (the standard `Vec` constructor call; the `Vec::<...>::` hint)
- **Severity**: minor. A well-typed program fails to compile, and the compiler's own hint leads
  to it

**Minimal repro**

```neuro
func main() -> i32 {
    mut v = Vec::new::<bool>()
    v.push(true)
    v.len() as i32
}
```

Expected: exit code 1. The turbofish after the function name lists a generic type's parameters
first, and `Vec::<bool>::new()` is refused with a hint to write exactly this form. Observed:
"cannot infer the element type of `Vec::new()`; annotate the binding".

**Workaround**: annotate the binding, `mut v: Vec<bool> = Vec::new()`.

**Fix sketch**: bind the element type from the call's turbofish before falling back to the
binding's annotation, as an associated function of a user generic type does.

## BUG-183: a destructuring `val` that binds only `Copy` parts moves the whole value

- **Status**: open, confirmed
- **Area**: `semantic-analysis` (destructuring `val` and `val-else` move tracking);
  `llvm-backend` (`taken_ownership` in `codegen/val_else.rs`)
- **Severity**: minor. A well-typed program fails to compile

**Minimal repro**

```neuro
struct Rec { name: string, n: i32 }

func main() -> i32 {
    val r = Rec { name: "ab" + "", n: 2 }
    val Rec { n, .. } = r
    println(r.name)
    n
}
```

Expected: `ab` and exit code 2. Destructuring is a sequence of ordinary binds, and reading the
`Copy` field `n` moves nothing, as the same pattern in a `match` or `if val` leaves `r` usable.
Observed: `use of moved value 'r'`.

**Workaround**: read the field instead, `val n = r.n`.

**Fix sketch**: in the checker, move the value only when a binding owns something, as `match`
does; in the backend, pass that same predicate to `taken_ownership` in place of "binds anything".
The two halves must land together, or the statement releases a value its owner still holds.

## BUG-182: a `@gpu` function with a dynamic-extent result is an internal compiler error

- **Status**: open, confirmed
- **Area**: `hir-lowering` (`items/mod.rs`, `result_extents` of a user function); `llvm-backend`
  (`codegen/external_bodies.rs`); `mlir-backend` (`launches_every_op` in `gpu.rs` admits it)
- **Severity**: moderate. Valid source stops with an internal error instead of compiling or
  giving a diagnostic

**Minimal repro**

```neuro
@gpu
func twice(a: &Tensor<f32, [?, 3]>) -> Tensor<f32, [?, 3]> {
    a * 2.0f32
}

func main() -> i32 {
    val x = Tensor::<f32, [?, 3]>::ones(dims: [5u64]).to(Device::GPU(0))
    val y = twice(&x).to(Device::CPU)
    println("{y[4, 2]}")
    return 0
}
```

Expected: `2.0`, as the same function without `@gpu` prints. Observed: "internal compiler
error: `twice` sizes its result from fewer extents than its dynamic axes need", with or
without `fallback: true`.

**Root cause**: `hir-lowering` fills a function's result extents only for outlined tensor
operations, so a user `@gpu` function gets none. The GPU path admits the dynamic result, and the
LLVM wrapper cannot size its out-parameter.

**Workaround**: give the function a static shape, or drop `@gpu` and move the operand to the
device (a device tensor's operations run on its GPU).

**Fix sketch**: compute the result extents of a `@gpu` function from its tail expression as an
outlined operation's are; where they cannot be computed, refuse the function with a located
diagnostic.

## BUG-181: a bare `self` outside a call argument is typed as the value

- **Status**: open, confirmed
- **Area**: `semantic-analysis` (`type_checkers/declarations/impls.rs`, `enter_method_body`)
- **Severity**: minor. A well-typed program fails to compile

**Minimal repro**

```neuro
struct V { n: i32 }

impl V {
    func me(&self) -> &V { self }
}

func main() -> i32 {
    val v = V { n: 3 }
    v.me().n
}
```

Expected: exit code 3, since `&self` is `self: &Self`. Observed: `return type mismatch: expected
&V, found V`. A binding (`val r: &V = self`) and a struct field (`H { r: self }`) are refused the
same way. Only an argument that a reference parameter takes is read as the borrow.

**Workaround**: write `&self`.

**Fix sketch**: type `self` as the reference in a borrowing method's body, or reborrow it wherever
a reference is expected, with the holder walk counting each such borrow.

## BUG-180: `.backward()` is refused on a `@grad` method called by path

- **Status**: open, confirmed
- **Area**: `semantic-analysis` (`type_checkers/backward.rs`, `grad_call_selection`);
  `hir-lowering` (receiver position of the derivative call)
- **Severity**: minor. A well-typed program fails to compile

**Minimal repro**

```neuro
struct Obj { k: f32 }

impl Obj {
    @grad
    func loss(&self, w: &mut Tensor<f32, [2]>) -> Tensor<f32, []> {
        return Tensor::scalar((w * w).sum() * self.k)
    }
}

func main() -> i32 {
    val o = Obj { k: 1.0 }
    mut w: Tensor<f32, [2]> = [1.0, 2.0]
    val l = Obj::loss(&o, &mut w)
    l.backward()
    val g = w.grad()
    g[1] as i32
}
```

Expected: exit code 4, which `o.loss(&mut w)` gives. Observed: `.backward()` needs `l` to be a
`val` bound directly to the result of a `@grad` function call.

**Workaround**: call it as a method.

**Fix sketch**: give `grad_call_selection` a path-callee arm, and offset the parameter positions
by the receiver in lowering.

## BUG-179: a temporary newtype that is only borrowed leaks

- **Status**: open, confirmed
- **Area**: `llvm-backend` (statement temporaries, `codegen/drops/`)
- **Severity**: moderate. Memory is leaked on every evaluation

**Minimal repro**

```neuro
newtype Row = Tensor<f32, [3]>

func seen(r: &Row) -> i32 { 1 }

func main() -> i32 {
    mut n = 0
    for _ in 0..3 { n += seen(&Row([1.0, 1.0, 1.0])) }
    n
}
```

Expected: exit code 3 and no leak. Observed: exit code 3, and LeakSanitizer reports the three
tensors. Three more shapes leak: a method on a newtype built in place, over a tensor
(`Row([1.0, 1.0, 1.0]).total()`) or a string (`Name("abcd".clone()).size()`), and a method on a
call that returns a tensor newtype (`mk().total()`). Borrowing such a call's result
(`seen(&mk())`), borrowing a string newtype built in place, and a method on a call that returns a
string newtype do not leak.

**Root cause**: not yet confirmed in the code. Two leads in `codegen/drops/mod.rs`: `is_fresh_value`
has no arm for a newtype construction, and the backend reads a newtype as its inner type, so a
tensor newtype also meets the rule that leaves a bare tensor temporary to its consumers, which
match the HIR tensor type and not the newtype.

**Workaround**: bind the value to a `val` before borrowing it.

**Fix sketch**: treat a newtype construction as fresh when its inner value is, and give a tensor
newtype temporary the release a bare tensor temporary gets, at each of the four shapes above.

## BUG-177: some uses inside a self-nesting type's own methods still do not compile

- **Status**: open, confirmed
- **Area**: `hir-lowering` (`items/mono.rs`)
- **Severity**: minor. A well-typed program of a rare shape fails to compile

**Minimal repro**

```neuro
struct W<I> { inner: I }

impl<I> W<I> {
    func wrap(self) -> W<W<I>> { W { inner: self } }
}

trait Show {
    func show(self) -> i32
}

impl<I> Show for W<I> {
    func show(self) -> i32 {
        val deeper = self.wrap()
        1
    }
}

func main() -> i32 { W { inner: 3 }.wrap().show() }
```

Expected: exit code 1. Observed: `instantiating 'W' nests generic instances more than 128
deep`. A trait method whose signature names no larger instance is compiled at every level the
program builds. Here its body calls `wrap`, which builds the next level, where the same method is
compiled again.

A related shape fails differently. If an operator or iterator impl names a larger instance
(`type Output = W<W<I>>`) and a method of `W` uses it on a deeper level, lowering reports
`no operator-trait impl providing it` or `unresolved call target`.

**Workaround**: call `wrap` from code outside the trait impl. Apply a growing operator in a free
function that takes both values.

**Fix sketch**: compile a nested level's trait method bodies only when a call, a drop, an
operator, a protocol or a vtable reaches them.

## BUG-173: a device traversal whose function comes through a local panics

- **Status**: open, confirmed
- **Area**: `mlir-backend` (device traversals, `kernel/body/traversal.rs`)
- **Severity**: moderate. Valid source compiles, then panics at run time where the spec gives an
  answer

**Minimal repro**

```neuro
func main() -> i32 {
    val h: Tensor<f32, [4]> = [1.0, 2.0, 3.0, 4.0]
    val g = h.to(Device::GPU(0))
    val f = |x: f32| x * 2.0
    val r = g.map(f)
    val back = r.to(Device::CPU)
    println("{back[3]}")
    0
}
```

Expected: `8.0`, with a compile warning that the traversal runs on the host. The language
reference says a function passed through a local is a value only the run time knows, so its
traversal copies the operand to the host, runs there, and the compiler warns. Observed: no warning, and the run panics at the `.map`
with "this tensor lives on a GPU, where host code cannot read it".

**Root cause**: the outlined traversal has its host body alone, and nothing copies a device operand
to the host before calling it.

**Workaround**: pass the closure literal directly (`g.map(|x: f32| x * 2.0)`), or move the tensor to
the host first.

**Fix sketch**: copy a device operand to the host before the outlined traversal's host body runs, and
emit the warning the language reference names at compile time.

## BUG-170: reading a field of a temporary with a `Drop` impl skips its destructor

- **Status**: open, confirmed
- **Area**: `llvm-backend` (`drop_temporary_except` in `codegen/drops/mod.rs`)
- **Severity**: moderate. Valid source compiles and runs, but the destructor never runs
  and every field the reader did not take leaks

**Minimal repro**

```neuro
struct Holder {
    v: Vec<i32>,
    w: Vec<i32>,
}

impl Drop for Holder {
    func drop(&mut self) {
        println("drop")
    }
}

func make() -> Holder {
    mut v: Vec<i32> = Vec::new()
    v.push(1)
    mut w: Vec<i32> = Vec::new()
    w.push(2)
    Holder { v: v, w: w }
}

func main() -> i32 {
    mut total: u64 = 0
    for i in 0..3 {
        total += make().v.len()
    }
    return total as i32
}
```

Expected: `drop` is printed three times. Observed: nothing is printed, and LeakSanitizer
reports the lost `Vec` buffers. A tensor field (`make().b.sum()`) behaves the same way.

**Root cause**: a field read out of a fresh temporary moves the field out and releases the
rest. When the struct has its own `drop`, that release is skipped so the destructor never
reads a moved field, and nothing else ever releases the temporary. Moving a field out of a named
`Drop` value is a compile error; a fresh temporary has no binding, so the checker's move rule does
not reach it, and `take(make().v)` still compiles and leaks.

**Workaround**: bind the value first (`val h = make()`), so its scope runs the destructor.

**Fix sketch**: refuse a by-value read of an owning field of a `Drop` temporary in the checker,
as for a named value. Then every remaining reader only borrows the field (a method receiver, a
`&` operand), so codegen can hold the whole temporary to the end of the statement
(`hold_to_statement_end`) instead of moving the field out, and the destructor and the field
drops run there.

## BUG-168: a `match` on a diverging scrutinee reports a template parameter

- **Status**: open, confirmed
- **Area**: `semantic-analysis` (`check_enum_pattern` in `type_checkers/matches.rs`)
- **Severity**: minor. Only dead code reaches it, and the error names a type the program never
  wrote

**Minimal repro**

```neuro
func main() -> i32 {
    match panic("x") {
        Some(a) => a + 1,
        None => 0,
    }
}
```

Expected: the program compiles, since no arm can run, or one error saying the scrutinee never
produces a value. Observed: `cannot apply binary operator + to types T and i32`.

**Root cause**: the scrutinee's type is the diverging one, so `Some(a)` binds `a` at the generic
enum's own parameter `T` instead of at a concrete type. The recovery that binds such a payload at
the unknown type is limited to programs already refused, so that a clean program never lowers an
unknown binding.

**Workaround**: none needed; the `match` is dead code.

**Fix sketch**: give a diverging scrutinee its own rule: accept the `match` with every arm
unreachable, or refuse it with one error that names the divergence.

## BUG-166: a tensor expression with more than 4095 checks is an internal error

- **Status**: open, confirmed
- **Area**: `mlir-backend` (the `MAX_SITES` cap in `tensor_arithmetic.rs`, `tensor_compound.rs` and
  `kernel/mod.rs`)
- **Severity**: minor. Only a pathological expression reaches it, and only at `-O 0`

**Minimal repro**: at `-O 0`, one statement summing 4200 `i32` tensor terms
(`val r = &a + &a + ...` with `a: Tensor<i32, [2]>`).

Expected: the program compiles. Observed: `a tensor operation has no MLIR lowering`.

**Root cause**: a check site is numbered in 12 bits, so a body that would need more than 4095 sites
returns `None`. That used to leave the operation to the inkwell tensor lowering, which 5A deleted, so
nothing computes it now.

**Workaround**: split the expression into `val` bindings, or build at `-O 1` or above.

**Fix sketch**: have `hir-lowering` split an outlined expression whose check count would pass the
cap, or give every site past it one shared key that reports the statement without a column.

## BUG-165: a chain of checked integer tensor operations carries a check per pair of operations

- **Status**: open, confirmed
- **Area**: `mlir-backend` (`linalg-fuse-elementwise-ops` in the CPU and GPU pipelines of
  `bridge.rs`)
- **Severity**: minor. Debug builds only; compile time, memory and run time grow with the square
  of the chain's length

**Minimal repro**: at `-O 0`, `val r = &a + &a + ...` with `a: Tensor<i32, [2]>`. `--emit llvm-ir`
holds 345 `atomicrmw` check stores for 25 terms and 1270 for 50, where about one per term is
expected. 250 terms take about 14 s to compile (0.2 s at `-O 2`), and 500 terms run LLVM out of
memory under a 3 GB cap.

**Root cause**: each checked operation's `linalg.generic` writes its status in an `scf.if`, a side
effect, so fusion copies a producer into its consumer without erasing it. Every later operation
re-fuses the whole chain before it: n operations carry n(n+1)/2 checks.

**Workaround**: split long integer tensor expressions into `val` bindings, or build at `-O 1` or
above.

**Fix sketch**: build a straight element-wise chain as one `linalg.generic` in
`build_expression`, so fusion has nothing to do; or leave `linalg-fuse-elementwise-ops` out of the
pipeline for checked bodies, which costs a buffer per operation but stays linear.

## BUG-159: a trailing comma on one line is accepted in some lists and refused in others

- **Status**: open, confirmed
- **Area**: `syntax-parsing` (the struct, enum, tuple, pattern and import list loops)
- **Severity**: minor. Nothing miscompiles; a form the language forbids parses

**Minimal repro**

```neuro
struct C { a: i32, b: i32, }

func main() -> i32 {
    val c = C { a: 1, b: 2, }
    val (x, y,) = (c.a, c.b,)
    x + y
}
```

Expected: each comma that sits before a closing delimiter on the same line refused, as
`[1, 2,]` and `f(1, 2,)` are. A trailing comma belongs to a list that spans lines. Observed: exit
code 3. Struct fields, struct literals, enum variants, tuple literals, tuple and struct patterns,
`match` arms and import lists take the comma on one line. Parameter lists, argument lists and array
literals refuse it there.

**Workaround**: none needed. Leave the comma out of a one-line list.

**Fix sketch**: route the remaining list loops through `trailing_comma_before`, which the
parameter, argument and array loops already use, and give the refusal a diagnostic of its own that
names the rule. Programs that compile today stop compiling, so it wants a changelog entry.

## BUG-158: four slices put logic in `lib.rs` and three expose test-only entry points

- **Status**: open, confirmed
- **Area**: `hir-lowering`, `llvm-backend`, `module-resolution`, `argument-binding` (`lib.rs`);
  `mlir-backend` and `syntax-parsing` (public entries); `neuroc` (`architecture_tests.rs`)
- **Severity**: minor. Nothing misbehaves, but a rule in `VSA.md` is unchecked and broken

`VSA.md` lets a slice's `lib.rs` hold the entry function's own body and nothing else. `lib.rs`
holds the `Lowerer` and name mangling in `hir-lowering`, `build_module` and the option types in
`llvm-backend`, and more than its entry in `module-resolution` and `argument-binding`.
`lexical-analysis` conforms. It also makes an entry that only a slice's own tests call `pub(crate)`.
`mlir-backend::lower_program` and `translate_to_llvm_ir`, and `syntax-parsing::parse_expr`, are
`pub` and called from tests. The architecture test checks neither rule.

**Workaround**: none needed.

**Fix sketch**: move each `lib.rs` body into a module per slice, make the three test entries
`pub(crate)` and reach them from unit tests, and add a check for both rules to
`architecture_tests.rs`. The driver-facing pairs (`compile` and `compile_to_ir`, `lower_for_link`
and `lower_for_gpu`) stay public and are already named in their slices' CONTEXT.md.

## Taking one of these on

An entry here is a self-contained task: repro, root cause where known, and a fix
sketch. If you want to work on one:

1. Open (or claim) an issue naming the `BUG-NNN` id so work isn't duplicated.
2. Follow the normal [contribution workflow](../CONTRIBUTING.md), branch, tests,
   quality gates, DCO sign-off.
3. A bug fix **must** ship with a regression test that fails without the fix. Name it
   after the defect so its purpose is obvious.
4. If an entry turns out to be a language-design decision rather than a patch, say so in
   the issue, some of these need a maintainer ruling before code changes.
