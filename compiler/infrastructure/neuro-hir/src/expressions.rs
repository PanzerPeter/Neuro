use shared_types::{FormatSpec, Literal, Span};

use ast_types::{BinaryOp, UnaryOp};

use crate::statements::HirStmt;
use crate::types::HirType;

/// A typed HIR expression.
///
/// Every expression carries its resolved `ty`: the defining difference from
/// the surface [`ast_types::Expr`], whose types are still unresolved name
/// annotations. Backends read `ty` directly instead of re-deriving it.
#[derive(Debug, Clone, PartialEq)]
pub struct HirExpr {
    pub kind: HirExprKind,
    pub ty: HirType,
    pub span: Span,
}

impl HirExpr {
    /// Construct an expression node from its kind, resolved type, and span.
    pub fn new(kind: HirExprKind, ty: HirType, span: Span) -> Self {
        Self { kind, ty, span }
    }
}

/// A single field initializer in a struct literal: `field_name: value`.
#[derive(Debug, Clone, PartialEq)]
pub struct HirFieldInit {
    pub name: String,
    pub value: Box<HirExpr>,
    pub span: Span,
}

/// The shape of a HIR expression.
///
/// The variant set mirrors [`ast_types::Expr`] one-to-one, with two
/// normalizations the HIR performs over the AST:
/// - `Paren` is dropped: grouping is already encoded by the tree structure, so
///   a typed IR has no need for an explicit parenthesis node.
/// - Identifiers are resolved to their `String` name; the binding's source span
///   lives on the enclosing [`HirExpr`].
#[derive(Debug, Clone, PartialEq)]
pub enum HirExprKind {
    Literal(Literal),
    /// A resolved reference to a binding, parameter, or constant by name.
    Variable(String),
    Binary {
        op: BinaryOp,
        left: Box<HirExpr>,
        right: Box<HirExpr>,
    },
    Unary {
        op: UnaryOp,
        operand: Box<HirExpr>,
    },
    Call {
        callee: Box<HirExpr>,
        args: Vec<HirExpr>,
    },
    /// Struct literal `Name { field: value, ..base }`. `base` carries the
    /// functional-update source when present.
    StructLiteral {
        name: String,
        fields: Vec<HirFieldInit>,
        base: Option<Box<HirExpr>>,
    },
    FieldAccess {
        object: Box<HirExpr>,
        field: String,
    },
    /// `TypeName::member` path, the callee of an associated-function call.
    Path {
        type_name: String,
        member: String,
    },
    /// `value as T` cast. The target type is the expression's `ty`.
    ///
    /// One node for a scalar and a tensor, as [`HirExprKind::Math`] is: `tensor.cast::<U>()`
    /// is this node with tensor types on both sides, converting each element as `as` does.
    /// A tensor `value` is taken as an operator takes its operands: an owned one is
    /// consumed and a borrowed one read.
    Cast {
        value: Box<HirExpr>,
    },
    If {
        condition: Box<HirExpr>,
        then_block: Vec<HirStmt>,
        else_if_blocks: Vec<(HirExpr, Vec<HirStmt>)>,
        else_block: Option<Vec<HirStmt>>,
    },
    Block {
        stmts: Vec<HirStmt>,
    },
    /// Infinite loop `loop { ... }`. The sole loop node: a statement-position
    /// `loop` is a `HirStmt::Expr` wrapping this, so every tail-value site sees
    /// it without a special case. Evaluates to the value carried by its
    /// `break v`s, or unit when it has none.
    Loop {
        label: Option<String>,
        body: Vec<HirStmt>,
    },
    /// `unsafe { ... }` block. Lowers exactly like [`HirExprKind::Block`]: the one rule
    /// it carries (raw element access to a `@kernel` output) is enforced before
    /// lowering, so no backend reads the boundary.
    Unsafe {
        stmts: Vec<HirStmt>,
    },
    /// `thread_id.x` / `block_id.z` in a `@kernel` body: the running thread's position
    /// along grid axis `axis` (0 for `x`), a `u64`. Nothing outside a kernel body has one.
    GridPosition {
        of: HirGridIndex,
        axis: u8,
    },
    /// `out.partition(|base, slice| { ... })` in a `@kernel` body, where `out` is a
    /// `&mut Tensor` parameter. `body` runs once in each thread that owns an element of
    /// the grid tensor, with `base` a `u64` local and `slice` a `&mut [T]` local over
    /// that thread's run of `out`'s row-major elements. The runs are the backend's to
    /// compute from the grid: disjoint, equal, and in thread order. The closure is
    /// inlined, so a `return` in `body` ends the partition, not the kernel. Unit-typed.
    KernelPartition {
        out: Box<HirExpr>,
        base: String,
        slice: String,
        body: Vec<HirStmt>,
    },
    /// `pool { ... }` block: an arena region. Allocations emitted inside the body
    /// are taken from a bump arena the block releases in one step at its exit;
    /// allocations a callee makes are not the block's and stay on the heap. Always
    /// evaluates to unit. `label` names the arena in diagnostics only.
    Pool {
        label: Option<String>,
        stmts: Vec<HirStmt>,
        /// The bindings a store in the body moves whole into a place (`out = name`). A
        /// `val` of one of these names the block declares is built with the arena off, so
        /// it may leave the block; the checker accepts that store only for such a `val`.
        routed: Vec<String>,
    },
    /// Borrow `&place` / `&mut place`.
    Reference {
        operand: Box<HirExpr>,
        mutable: bool,
    },
    /// Dereference `*operand`.
    Deref {
        operand: Box<HirExpr>,
    },
    /// Unsizing coercion `&T` → `&dyn Trait`: builds a trait object from a
    /// concrete reference. `value` is the `&T` (its `ty` names the concrete type, which
    /// selects the vtable); this expression's `ty` is the `&dyn Trait` being produced.
    /// Backends lower it to a `(data pointer, vtable pointer)` fat pointer.
    DynCoerce {
        value: Box<HirExpr>,
    },
    /// Unsizing coercion `&[T; N]` / `&Vec<T>` → `&[T]`: builds a borrowed slice
    /// from a reference to a sized container. `value` is that reference (its `ty`
    /// names the container, which supplies the length); this expression's `ty` is the
    /// `&[T]` being produced. Backends lower it to a `(buffer pointer, length)` fat
    /// pointer, mirroring [`HirExprKind::DynCoerce`].
    SliceCoerce {
        value: Box<HirExpr>,
    },
    /// Range `start..end` / `start..=end`. Only valid as a `.slice` / `.char_slice`
    /// argument; never produced for `for`-range loops.
    Range {
        start: Box<HirExpr>,
        end: Box<HirExpr>,
        inclusive: bool,
    },
    ArrayLiteral {
        elements: Vec<HirExpr>,
    },
    /// A tensor built element by element: a coerced nested array literal,
    /// `Tensor::<T, [...]>::from(...)`, or `Tensor::scalar(v)`.
    ///
    /// `elements` is the buffer in row-major order, already flattened: the nesting
    /// carried the shape and the shape is in the expression's [`HirType::Tensor`], so
    /// no backend has to re-derive it. Its length is the product of the extents.
    TensorLiteral {
        elements: Vec<HirExpr>,
    },
    /// A tensor whose every element is `value`: `zeros()` and `ones()`. Distinct from
    /// [`HirExprKind::TensorLiteral`] so a large fill stays one node and one loop
    /// instead of one HIR node per element.
    ///
    /// `dims` holds one `u64` expression per dynamic (`None`) axis of the expression's
    /// type, in axis order: the run-time extents the buffer is sized from. It is empty
    /// for a static shape. The same holds for the other two constructors.
    TensorFill {
        value: Box<HirExpr>,
        dims: Vec<HirExpr>,
    },
    /// A square rank-2 tensor whose element at row `i`, column `j` is decided by `i` and `j`
    /// alone: the identity matrix `Tensor::<T, [N, N]>::identity()` and the masks
    /// `lower_triangle()` / `upper_triangle()`, which `kind` tells apart. Squareness was
    /// checked before lowering, so the extents in the expression's type are equal, and a
    /// dynamic square's two `dims` entries carry the same value.
    TensorSquare {
        kind: HirSquareKind,
        dims: Vec<HirExpr>,
    },
    /// A tensor filled with draws from the generator `rng`, a `&mut Rng`: element `i` takes
    /// the Philox block at the generator's position plus `i`, and the position advances past
    /// the last one. `first` and `second` are the mean and standard deviation of a normal
    /// fill, the low and high end of a uniform one, both of the floating-point element type.
    TensorRandom {
        rng: Box<HirExpr>,
        distribution: HirDistribution,
        first: Box<HirExpr>,
        second: Box<HirExpr>,
        dims: Vec<HirExpr>,
    },
    /// The run-time extent of one axis of a tensor, as a `u64`. `tensor` is a borrow
    /// (`&Tensor` or `&mut Tensor`), so reading the extent consumes nothing. On a static
    /// axis the value is the type's own extent.
    TensorExtent {
        tensor: Box<HirExpr>,
        axis: usize,
    },
    Index {
        object: Box<HirExpr>,
        index: Box<HirExpr>,
    },
    /// Tensor indexing and slicing `t[a0, a1, ...]`, one axis per entry of `axes` and
    /// always as many entries as the receiver's rank.
    ///
    /// The expression's `ty` says which of the two things this is: an element type
    /// means every axis was given a position and one element is read; an
    /// [`HirType::Tensor`] means at least one axis survived and a fresh tensor of the
    /// surviving extents is built. A slice is a COPY, not a view: a tensor owns its
    /// buffer and releases it through its own DLPack deleter, so two values
    /// cannot share one.
    TensorIndex {
        object: Box<HirExpr>,
        axes: Vec<HirTensorAxis>,
    },
    /// A tensor of a different shape built from `receiver`'s elements: `.t()`,
    /// `.reshape(...)`, `.permute(...)`, and `.flatten(...)`. The result shape is the
    /// expression's own [`HirType::Tensor`]; the receiver's is on `receiver.ty`.
    ///
    /// The call CONSUMES the receiver, so the one buffer moves into the result rather
    /// than being duplicated: a transpose of a weight matrix must not silently leave a
    /// second copy of it alive.
    ///
    /// `permutation` is `Some` only when the element order changes, and then
    /// `permutation[d]` is the receiver axis that result axis `d` came from. `None` is
    /// the order-preserving case (`.reshape`, `.flatten`), which is pure metadata: the
    /// same buffer, re-described.
    ///
    /// `dims` gives the run-time extent of each dynamic (`None`) axis of the result, in
    /// axis order, with operand 0 being the receiver. It is empty for a static result.
    TensorShapeCast {
        receiver: Box<HirExpr>,
        permutation: Option<Vec<usize>>,
        dims: Vec<HirExtent>,
    },
    /// `.detach()`: the receiver's buffer, handed on with empty derivative slots. It
    /// CONSUMES the receiver like an order-preserving shape cast, since two tensors owning
    /// one buffer would release it twice. It is its own node rather than a shape cast to
    /// the same type because the derivative transform must tell the two apart: a gradient
    /// flows back through a reshape and never through a detach.
    TensorDetach {
        receiver: Box<HirExpr>,
    },
    /// A reduction over a tensor's elements: `.sum()`, `.mean()`, `.max()`, `.min()`, and the
    /// positions `.argmax()` / `.argmin()`, whose element type is `i32`.
    ///
    /// `axis` is `None` for a whole-tensor reduction, whose type is the element type,
    /// and `Some(k)` for a reduction along one axis, whose type is an
    /// [`HirType::Tensor`] carrying the receiver's other axes in order.
    ///
    /// The receiver is READ, not consumed: a reduction allocates its own result (or
    /// none at all), so the tensor it summarises stays alive and usable afterwards.
    TensorReduce {
        receiver: Box<HirExpr>,
        op: HirReduceOp,
        axis: Option<usize>,
    },
    /// An order-based selection over one tensor axis: `.sort()`, `.argsort()`, `.topk()`.
    ///
    /// The three are one node because they differ only in what they write out of the
    /// same per-axis ordering: the reordered elements, the ordering itself, or the
    /// leading `k` of both. `axis` is always resolved to a concrete axis (the last one
    /// when the call names none) and `descending` is a compile-time choice, because the
    /// comparator a backend emits has to be picked before any element is read.
    ///
    /// The receiver is READ, not consumed: the result is freshly allocated, so the
    /// tensor whose order is being taken stays alive and usable.
    TensorSort {
        receiver: Box<HirExpr>,
        kind: HirSortKind,
        axis: usize,
        descending: bool,
    },
    /// An Einstein-notation contraction `einsum("bij,bjk->bik", a, b)`.
    ///
    /// The subscript string is gone by this point: each letter has been interned to an
    /// index into `extents`, which holds the one extent that letter is bound to (`None`
    /// for a letter bound to a dynamic axis, whose extent is read from an operand). So
    /// `inputs[n][d]` is the letter of operand `n`'s axis `d`, and `output[k]` the letter
    /// of result axis `k`. A backend needs no knowledge of the notation, only the three
    /// index tables.
    ///
    /// A letter absent from `output` is contracted over. A letter repeated WITHIN one
    /// operand walks that operand's diagonal, which is what makes `"ii->"` a trace.
    ///
    /// The expression's own `ty` is the element type when `output` is empty, and an
    /// [`HirType::Tensor`] of the output letters' extents otherwise.
    ///
    /// Every operand is READ, not consumed: the result is freshly allocated, so the
    /// tensors being contracted stay alive and usable.
    TensorEinsum {
        operands: Vec<HirExpr>,
        inputs: Vec<Vec<usize>>,
        output: Vec<usize>,
        extents: Vec<Option<usize>>,
    },
    /// A functional traversal of a tensor's elements: `.map(f)`, `.zip(other, f)`,
    /// `.reduce(init, f)`.
    ///
    /// The three are one node because they are one walk: a single counted pass over the
    /// flat, row-major buffer, calling `callee` once per element. They differ only in
    /// what the call is given and where its answer goes, which `kind` selects.
    ///
    /// `operand` carries the second tensor of a `.zip` and the seed of a `.reduce`, and
    /// is `None` for a `.map`. A `.zip`'s operand has the receiver's shape, checked
    /// before lowering, so one index walks both buffers.
    ///
    /// The expression's own `ty` is an [`HirType::Tensor`] of the receiver's shape for
    /// `.map` and `.zip`, and the seed's type for `.reduce`, which is a scalar: a fold
    /// over a whole buffer yields one number, the way the whole-tensor reductions do.
    ///
    /// The receiver is READ, not consumed: `.map` and `.zip` allocate their own result
    /// and `.reduce` allocates nothing, so the source tensors stay alive and usable.
    TensorApply {
        kind: HirTensorApply,
        receiver: Box<HirExpr>,
        operand: Option<Box<HirExpr>>,
        callee: Box<HirExpr>,
    },
    /// `Tensor::concat(parts, axis:)` and `Tensor::stack(parts, axis:)`: the parts laid end
    /// to end along `axis` of the result. A concat joins along an existing axis, so every
    /// part has the result's rank; a stack (`new_axis`) joins along a new one, each part
    /// filling one position of it, so every part has the shape of the result without
    /// `axis`. Parts share the element type, and every axis but the joined one agrees.
    ///
    /// Every part is READ, not consumed: the result is a fresh buffer, so the tensors it
    /// was built from stay alive and usable.
    TensorJoin {
        parts: Vec<HirExpr>,
        axis: usize,
        new_axis: bool,
    },
    /// `object.gather(indices, axis:)`: the elements of `object` at the `i32` positions
    /// `indices` names along `axis`. The result's shape is `object`'s with `axis` replaced
    /// by `indices`' whole shape. Every index is checked against the axis's extent where
    /// the element is read, on every build tier.
    ///
    /// Both operands are READ, not consumed: the result is a fresh buffer.
    TensorGather {
        object: Box<HirExpr>,
        indices: Box<HirExpr>,
        axis: usize,
    },
    /// `mask.select(on_true, on_false)`: each element is `on_true`'s where the mask holds
    /// and `on_false`'s where it does not. The mask is a `bool` tensor; the other two are
    /// tensors or scalars of one element type, and all three broadcast together to the
    /// expression's own [`HirType::Tensor`]. Each operand is taken as an operator takes it:
    /// an owned tensor is consumed and a borrowed one read.
    TensorSelect {
        mask: Box<HirExpr>,
        on_true: Box<HirExpr>,
        on_false: Box<HirExpr>,
    },
    /// Elementwise math: `.exp()`, `.log()`, `.sqrt()`, `.tanh()`, `.sin()`, `.cos()`, `.erf()`,
    /// `.abs()`, `.pow(p)`, `.clamp(lo, hi)`, and a tensor's `.is_nan()`.
    ///
    /// One node for a scalar and a tensor `operand`: the expression's own `ty` is the
    /// operand's value type either way (a `bool` one for [`HirMathOp::IsNan`]), so a
    /// backend picks the scalar or the per-element form from it. `args` are scalars of the
    /// operand's element type: the exponent of [`HirMathOp::Pow`], the bounds `lo, hi` of
    /// [`HirMathOp::Clamp`], and nothing for every other function.
    ///
    /// A tensor operand is READ, not consumed: the result is a fresh buffer of the
    /// operand's shape, so the tensor it was computed from stays alive and usable.
    Math {
        op: HirMathOp,
        operand: Box<HirExpr>,
        args: Vec<HirExpr>,
    },
    /// Tuple literal `(e0, e1, ...)`. The element types live on the elements;
    /// this expression's `ty` is the [`HirType::Tuple`] of them.
    TupleLiteral {
        elements: Vec<HirExpr>,
    },
    /// Tuple element access `object.N` by constant index.
    TupleIndex {
        object: Box<HirExpr>,
        index: usize,
    },
    /// Enum construction: builds the `variant`-th value of `enum_name` from
    /// the lowered `payload`, which is in the variant's declared field order (the
    /// three surface forms (unit `E::V`, tuple `E::V(..)`, and struct `E::V { .. }`)
    /// all normalize to this single node). `tag` is the variant's discriminant
    /// (its declaration index). The expression's `ty` is [`HirType::Enum`].
    EnumConstruct {
        enum_name: String,
        variant: String,
        tag: u32,
        payload: Vec<HirExpr>,
    },
    /// Newtype construction `Name(value)`. The wrapper is transparent at
    /// runtime, so backends lower this to `value` unchanged; the expression's `ty` is
    /// the [`HirType::Newtype`].
    NewtypeConstruct {
        name: String,
        value: Box<HirExpr>,
    },
    /// Newtype inner access `object.0`. A newtype is representationally
    /// identical to its inner type, so backends lower this to `object` unchanged; the
    /// expression's `ty` is the inner type.
    NewtypeAccess {
        object: Box<HirExpr>,
    },
    /// Trailing remainder of an array destructuring pattern: a fresh
    /// `[T; N - start]` array copying elements `start..N` of `array` (a `[T; N]`).
    /// The arity rules are validated before lowering; this node's `ty` carries
    /// the resulting array type.
    ArrayRest {
        array: Box<HirExpr>,
        start: usize,
    },
    /// Pattern-matching expression `match scrutinee { ... }`, fully resolved.
    ///
    /// Each arm carries its refutable tests (already keyed to variant tags / literal
    /// values / ranges), the payload/scrutinee bindings it introduces, an optional
    /// guard, and a body. The frontend has verified exhaustiveness, so a value with no
    /// matching arm cannot occur at runtime.
    Match {
        scrutinee: Box<HirExpr>,
        arms: Vec<HirMatchArm>,
    },
    /// Construction of an empty standard collection: `Vec::new()`,
    /// `HashMap::new()`, `BTreeMap::new()`, `StringBuilder::new()`, and
    /// `Vec::with_capacity(n)`. The expression's `ty` is the [`HirType::Collection`]
    /// being built. Without a `capacity` backends emit a zero-capacity header with no
    /// allocation (the first insertion allocates); with one, the buffer is allocated for
    /// that many elements up front.
    CollectionNew {
        capacity: Option<Box<HirExpr>>,
    },
    /// A closure value: a reference to a lifted [`crate::HirClosure`] item by
    /// `name`, plus the enclosing variables to snapshot into its environment (in the
    /// closure item's capture-layout order). The expression's type is the
    /// corresponding [`HirType::Function`]; codegen builds a `{ fn_ptr, env_ptr }`
    /// value.
    Closure {
        name: String,
        captures: Vec<crate::HirCapture>,
    },
    /// Interpolated string literal `"Sum: {a + b}"`. Backends render each
    /// [`HirInterpPart::Formatted`] hole per its spec and concatenate the parts
    /// into one fresh owned string; the expression's `ty` is [`HirType::String`].
    InterpString {
        parts: Vec<HirInterpPart>,
    },
}

/// One segment of a lowered interpolated string literal.
#[derive(Debug, Clone, PartialEq)]
pub enum HirInterpPart {
    /// Literal text, escapes already decoded.
    Text(String),
    /// A hole and the specifier that renders it. A hole written without a spec
    /// carries [`FormatSpec::default`], so backends have one uniform shape.
    Formatted { expr: HirExpr, spec: FormatSpec },
}

/// One resolved arm of a [`HirExprKind::Match`].
#[derive(Debug, Clone, PartialEq)]
pub struct HirMatchArm {
    /// OR-alternatives, tried in order. A catch-all (`_` / bare binding) is a single
    /// [`HirMatchTest::Wildcard`].
    pub tests: Vec<HirMatchTest>,
    /// Bindings the arm introduces, in scope for its guard and body.
    pub bindings: Vec<HirMatchBinding>,
    pub guard: Option<HirExpr>,
    pub body: HirExpr,
}

/// A refutable test of a value.
#[derive(Debug, Clone, PartialEq)]
pub enum HirMatchTest {
    /// Matches unconditionally (`_` or a bare binding).
    Wildcard,
    /// Never matches: an array pattern of a length this instance's `[T; N]` does not have.
    Never,
    /// Enum-variant tag equals `tag`.
    Tag { tag: u32 },
    /// Scalar (integer / `char` / `bool`) equals `value` (encoded as the low bits of
    /// an `i64`).
    IntEq { value: i64 },
    /// Ordered scalar lies in `lo..=hi` (an exclusive `..` is normalized to `hi - 1`).
    IntRange { lo: i64, hi: i64 },
    /// A slice has exactly `len` elements, or at least that many when not `exact`.
    SliceLen { len: u64, exact: bool },
    /// A `string` holds exactly the bytes of `value`.
    StrEq { value: String },
    /// Every test holds. Backends stop at the first failure: a later test reads a part
    /// an earlier one proved exists, and any other variant's payload bytes are undefined.
    All(Vec<HirMatchTest>),
    /// `test` holds of the part of the value `step` reaches.
    Part {
        step: HirPatternStep,
        test: Box<HirMatchTest>,
    },
}

/// A binding introduced by a match arm, in scope for its guard and body.
#[derive(Debug, Clone, PartialEq)]
pub struct HirMatchBinding {
    pub name: String,
    pub ty: HirType,
    /// Where the value sits, one path per alternative of the arm, in test order. An
    /// empty path is the whole scrutinee.
    pub paths: Vec<Vec<HirPatternStep>>,
}

impl HirMatchBinding {
    /// A binding of payload slot `slot` of the scrutinee, in an arm of one alternative.
    pub fn of_payload_slot(name: String, ty: HirType, slot: usize) -> Self {
        let step = HirPatternStep::EnumPayload {
            slot,
            ty: ty.clone(),
        };
        Self {
            name,
            ty,
            paths: vec![vec![step]],
        }
    }
}

/// One step from a matched value to a part of it. `ty` is the part's type.
#[derive(Debug, Clone, PartialEq)]
pub enum HirPatternStep {
    /// Payload slot `slot` of an enum value.
    EnumPayload { slot: usize, ty: HirType },
    /// Element `index` of an array or a borrowed slice.
    Element { index: u64, ty: HirType },
    /// The elements from `start` on: a shorter array, or a shorter slice borrow.
    Rest { start: u64, ty: HirType },
    /// The referent of a borrow.
    Deref { ty: HirType },
    /// Field `index`, in declaration order, of a tuple or struct value.
    Field { index: usize, ty: HirType },
}

/// One axis of a tensor index, resolved against the receiver's shape.
///
/// A `..` full axis is not a form of its own here: the checker has already turned it
/// into the range covering the whole extent, and the backend has no reason to tell the
/// two apart.
#[derive(Debug, Clone, PartialEq)]
pub enum HirTensorAxis {
    /// A position along the axis; the axis is dropped from the result. The expression
    /// is any integer value, so it may only be known at run time.
    Position(HirExpr),
    /// The half-open sub-range `[start, end)` of the axis that survives. `reversed`
    /// reads it back to front, which changes the element order and not the extent.
    /// `step` keeps every `step`th element of that walk (at least 1), so the surviving
    /// extent is `(end - start).div_ceil(step)`.
    Range {
        start: usize,
        end: usize,
        reversed: bool,
        step: usize,
    },
    /// The elements of a dynamic axis from `start` on, in order: the axis survives at its
    /// run-time extent less `start`. `start` 0 is the whole axis; a whole static axis is
    /// the `Range` covering it instead.
    From { start: usize },
    /// One element at its row-major offset in the whole tensor, the only entry of its index
    /// whatever the rank. Only a derivative writes one, for a loop over every element, so the
    /// offset is in range and no backend checks it.
    Flat(HirExpr),
}

/// A run-time extent computed from an operation's operands: one dynamic axis of a
/// result, which a backend must size before the operation runs.
///
/// Operands are numbered as the parameters of the function the operation was outlined
/// into, or, for a [`HirExprKind::TensorShapeCast`] left in place, operand 0 is its
/// receiver.
#[derive(Debug, Clone, PartialEq)]
pub enum HirExtent {
    /// The run-time extent of axis `axis` of the tensor operand `operand`, owned or
    /// borrowed.
    Axis {
        operand: usize,
        axis: usize,
    },
    /// The value of the integer operand `operand`, read as a `u64`.
    Scalar(usize),
    Constant(u64),
    Add(Box<HirExtent>, Box<HirExtent>),
    Sub(Box<HirExtent>, Box<HirExtent>),
    Mul(Box<HirExtent>, Box<HirExtent>),
    /// Floored quotient. The divisor is never zero: lowering checked it, or it is a
    /// nonzero constant.
    Div(Box<HirExtent>, Box<HirExtent>),
}

/// Which position a [`HirExprKind::GridPosition`] reads: the thread's across the whole
/// grid (`thread_id`), or its block's (`block_id`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirGridIndex {
    Thread,
    Block,
}

/// How many lanes a float reduction folds a long run in: the language's summation order.
///
/// A run of at most this many elements folds in [`SHORT_LANES`] lanes. A longer one folds
/// lane `l` over the run positions `l, l + REDUCE_LANES, l + 2 * REDUCE_LANES, ...` in order,
/// and the lane totals are then a run of `REDUCE_LANES`, folded in [`SHORT_LANES`] lanes.
/// Every backend folds in exactly this order, so a float reduction gives the same bits on the
/// host and on a GPU, and a backend may run the lanes in parallel (SIMD, threads, GPU threads)
/// without changing the answer. Integer runs fold left to right at any length: their sum is
/// exact, and the order only decides where a checked build traps.
pub const REDUCE_LANES: usize = 4096;

/// How many lanes a run of at most [`REDUCE_LANES`] elements folds in. Lane `l` starts at the
/// fold's identity and folds run positions `l, l + SHORT_LANES, ...` in order; then the lanes
/// combine by halving, `s = SHORT_LANES / 2, ..., 2, 1` in turn, lane `l` taking in lane
/// `l + s` for every `l < s`, and lane 0 is the result.
pub const SHORT_LANES: usize = 32;

/// Which reduction a [`HirExprKind::TensorReduce`] performs.
///
/// They are one node because they differ only in the element operation a backend folds
/// with; the traversal, the axis arithmetic, and the result shape are identical.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirReduceOp {
    Sum,
    /// The arithmetic mean. An integer one is `sum / count` in the element type, truncating
    /// toward zero as integer `/` does.
    Mean,
    Max,
    Min,
    /// A `bool` tensor's `.any()`: whether some element holds. Whole-tensor only, `bool`.
    Any,
    /// A `bool` tensor's `.all()`: whether every element holds. Whole-tensor only, `bool`.
    All,
    /// A `bool` tensor's `.count()`: how many elements hold. Whole-tensor only, `u64`.
    Count,
    /// `.argmax(axis:)`: the position along the axis of the element `.max()` picks, the lowest
    /// at a tie, as an `i32`. Along an axis only.
    ArgMax,
    /// `.argmin(axis:)`: the position of the element `.min()` picks, as [`HirReduceOp::ArgMax`].
    ArgMin,
}

/// Which square a [`HirExprKind::TensorSquare`] builds: the element at row `i`, column `j`
/// is one where the kind's test holds and zero (`false`) elsewhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirSquareKind {
    /// `identity()`: `i == j`.
    Identity,
    /// `lower_triangle()`: `i >= j`, the diagonal included.
    LowerTriangle,
    /// `upper_triangle()`: `i <= j`, the diagonal included.
    UpperTriangle,
}

/// Which distribution a [`HirExprKind::TensorRandom`] draws from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirDistribution {
    /// `random_normal(rng, mean:, std:)`.
    Normal,
    /// `random_uniform(rng, low:, high:)`.
    Uniform,
}

/// Which functional traversal a [`HirExprKind::TensorApply`] performs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirTensorApply {
    /// `.map(f)`: one argument per call, one result element written per call.
    Map,
    /// `.zip(other, f)`: two arguments per call, read at the same index of each buffer.
    Zip,
    /// `.reduce(init, f)`: the carried accumulator and the element, answering the next
    /// accumulator. Nothing is written to a buffer.
    Reduce,
}

/// Which function a [`HirExprKind::Math`] applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirMathOp {
    Exp,
    /// The natural logarithm.
    Log,
    Sqrt,
    Tanh,
    Sin,
    Cos,
    /// The error function.
    Erf,
    Abs,
    Pow,
    /// `min(max(x, lo), hi)`, NaN in any operand giving NaN, and `hi` where `lo > hi`.
    Clamp,
    /// `1` above zero, `-1` below, `0` at either zero, and NaN for NaN. No method spells
    /// it: it is the derivative of [`HirMathOp::Abs`], which the derivative transform
    /// emits, and zero at zero is the language's rule for that derivative.
    Sign,
    /// Whether the element is NaN, as a `bool`. Lowered to this node from a tensor's
    /// `.is_nan()` only; a scalar's is a method call.
    IsNan,
}

/// What a [`HirExprKind::TensorSort`] writes out of the ordering it computes.
///
/// The expression's own `ty` carries the result shape, which is the receiver's for the
/// first two and the receiver's with the sorted axis cut to `k` for the third.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirSortKind {
    /// `.sort()`: the elements in order.
    Values,
    /// `.argsort()`: the receiver indices that put the elements in order, as `i32`.
    Indices,
    /// `.topk(k:)`: the leading `k` elements and their indices, as a two-element tuple.
    TopK(usize),
}
