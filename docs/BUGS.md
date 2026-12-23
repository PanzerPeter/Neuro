# Known Bugs

Open defects only, newest first. Every confirmed bug that is not yet fixed has a numbered
`BUG-NNN` entry here; when a bug is fixed its entry is **deleted**, the fix lives in
`CHANGELOG.md`, in the affected slice's `CONTEXT.md`, and in its regression test. IDs are
never reused, so numbering stays stable as entries are removed.

## BUG-190: an allocation the system refuses crashes the program

- **Status**: open, confirmed
- **Area**: `llvm-backend` (`codegen/dlpack.rs`, `expressions/format_helpers.rs`, `collections/`, `arena.rs`)
- **Severity**: critical. Safe code writes through a null pointer

**Minimal repro**

```neuro
func main() -> i32 {
    val n: u64 = 400000000000000
    mut t = Tensor::<f32, [?]>::zeros(dims: [n])
    t[0] = 1.0
    0
}
```

Expected: a panic naming the refused size. Observed: `Segmentation fault`, exit status 139. A
`Vec::with_capacity` of a size the system refuses, followed by a `push`, does the same. Generated code
uses the pointer `malloc` or `aligned_alloc` returns without testing it.

**Workaround**: none in the language.

**Fix sketch**: route every host allocation through one helper that tests for null and calls the
panic runtime with the byte count. Zero-byte requests may return null and must not panic. Check the
size computations for overflow on the way, and check that the GPU runtime reports a refused device
allocation the same way.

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
