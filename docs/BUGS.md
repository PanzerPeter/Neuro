# Known Bugs

Open defects only, newest first. Every confirmed bug that is not yet fixed has a numbered
`BUG-NNN` entry here; when a bug is fixed its entry is **deleted**, the fix lives in
`CHANGELOG.md`, in the affected slice's `CONTEXT.md`, and in its regression test. IDs are
never reused, so numbering stays stable as entries are removed.

## BUG-195: a borrow of a type named like a type parameter does not fit an `Option`

- **Status**: open, confirmed
- **Area**: `semantic-analysis` (`type_checkers/generics`, enum construction)
- **Severity**: minor. A well-typed program is refused, and the message names one type twice

**Minimal repro**

```neuro
struct T { n: i32 }

func read(p: &T) -> i32 {
    match Option::Some(p) {
        Option::Some(v) => v.n,
        Option::None => 0
    }
}

func main() -> i32 {
    val t = T { n: 3 }
    read(&t)
}
```

Expected: exit code 3. Observed: `type mismatch: expected &T, found &T`. A struct named `V` fails the same
way, and one named `Pt` or `E` compiles. Passing the value instead of a borrow compiles too.

**Workaround**: give the type a longer name.

**Fix sketch**: root cause not yet confirmed. The name probably resolves to a type parameter of a
prelude declaration in one of the two types compared. Resolve it in the scope it was written in.

## BUG-194: a part of a `&mut` borrow can be lent while the whole is

- **Status**: open, confirmed
- **Area**: `semantic-analysis` (the borrow checks of method calls)
- **Severity**: minor. A program the rules refuse is accepted, and its two exclusive borrows overlap

**Minimal repro**

```neuro
struct P { a: f64, b: f64 }

impl P {
    func mix(&mut self, other: &mut f64) {
        self.a = self.a * 2.0
        *other = *other + 1.0
    }
}

func via(p: &mut P) { p.mix(&mut p.a) }

func main() -> i32 {
    mut p = P { a: 3.0, b: 1.0 }
    via(&mut p)
    p.a as i32
}
```

Expected: `p.mix(&mut p.a)` is refused, as it is when `p` is the struct itself: `cannot borrow 'p' as
mutable: it is already borrowed`. Observed: the program compiles and `self.a` and `other` name one number.

**Workaround**: copy the field to a local, pass `&mut` of the local and store it back.

**Fix sketch**: borrowing through a name that is a `&mut` has to record a borrow of that name, as
borrowing a local records one of the local.

## BUG-193: a static tensor read as a dynamic one fails to compile in a `@grad` body

- **Status**: open, confirmed
- **Area**: `hir-lowering` (`autodiff/tape/`)
- **Severity**: minor. A well-typed program fails to compile

**Minimal repro**

```neuro
func total(x: &Tensor<f32, [?, 2]>) -> f32 {
    val y = x * 2.0
    y.sum()
}

@grad
func loss(x: &Tensor<f32, [2, 2]>) -> f32 { total(x) }

func main() -> i32 {
    val x: Tensor<f32, [2, 2]> = [[1.0, 4.0], [2.0, 4.0]]
    val (l, g) = grad(loss(&x))
    l as i32
}
```

Expected: exit code 22. Observed: `internal error: no MLIR body computes the tensor operation`. A
`val d: Tensor<f32, [?, 2]> = x * 1.0` in the body does the same, or fails with `'tensor.empty' op
incorrect number of dynamic sizes`. Without `grad` the program is right.

**Workaround**: write the literal extents in the callee's parameter or the annotation, or make the
callee generic over them.

**Fix sketch**: the tape keeps the operand's static type while the expressions after it keep `?`.
Either give an entry the type its reader declares, or carry the static shape into those expressions.

## BUG-192: a traversal of a tensor just moved to the CPU warns about the GPU

- **Status**: open, confirmed
- **Area**: `neuroc` (`gpu_bodies.rs`)
- **Severity**: minor. The program is right and the warning is noise

**Minimal repro**

```neuro
@gpu
func dbl(a: &Tensor<f32, [4]>) -> Tensor<f32, [4]> { a + a }

func main() -> i32 {
    val g = Tensor::<f32, [4]>::zeros().to(Device::GPU(0))
    val f = |x: f32| x + 1.0
    dbl(&g).to(Device::CPU).map(f).sum() as i32
}
```

Expected: no warning, since the receiver is on the host whatever happens. Observed: `warning: this
traversal's function has no GPU form, so on a device tensor it runs on the host, after copying the
tensor there`.

**Workaround**: write the closure in the call, or pass a function by name.

**Fix sketch**: the warning looks at the traversal's function alone. Look at its call sites too, and
stay quiet when every tensor operand of each one is a `.to(Device::CPU)` result.

## BUG-191: an out-of-memory panic names no source location

- **Status**: open, confirmed
- **Area**: `llvm-backend` (`codegen/allocation.rs`, `codegen/gpu_runtime.c`)
- **Severity**: minor. The program stops as it should, with a message that does not say where

**Minimal repro**

```neuro
func main() -> i32 {
    val n: u64 = 400000000000000
    val t = Tensor::<f32, [?]>::zeros(dims: [n])
    t[0] as i32
}
```

Expected: `panic: out of memory: the system refused 1600000000000000 bytes at main.nr:3:13`, since a
panic prints its source location. Observed: the same line without the location. Every panic the GPU
runtime raises lacks one too.

**Workaround**: run the program under a debugger and read the backtrace of the abort.

**Fix sketch**: hand the rendered location to the allocators as a pointer and a length, as a
`@track_caller` function receives its own. The helpers that grow a collection need the same two
arguments. Check on the benchmarks that the two extra arguments cost nothing once inlined.

## BUG-177: some uses inside a self-nesting type's own methods still do not compile

- **Status**: open, confirmed
- **Area**: `hir-lowering` (`items/mono.rs`, `items/mono/impls.rs`)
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
