// Type checking error definitions

use shared_types::Span;
use thiserror::Error;

use crate::types::Type;

/// Type checking errors with source location information
#[derive(Debug, Error, Clone, PartialEq)]
pub enum TypeError {
    #[error("type mismatch: expected {expected}, found {found}")]
    Mismatch {
        expected: Type,
        found: Type,
        span: Span,
    },

    #[error("undefined variable '{name}'")]
    UndefinedVariable { name: String, span: Span },

    #[error("undefined function '{name}'")]
    UndefinedFunction { name: String, span: Span },

    #[error("`main` must be declared `func main() -> i32`: {problem}")]
    InvalidMainSignature { problem: String, span: Span },

    #[error(
        "'{name}' is a generic function, and a bare name picks no instance to be a value of; name one with a turbofish, `{name}::<T>`"
    )]
    FunctionUsedAsValue { name: String, span: Span },

    #[error("generic type parameter '{name}' shadows a built-in type name")]
    GenericParamShadowsBuiltin { name: String, span: Span },

    #[error(
        "method type parameter '{name}' reuses a name its `impl` already declares; give the method's parameter a name of its own"
    )]
    MethodGenericShadowsImpl { name: String, span: Span },

    #[error(
        "`{name}` is a generic parameter here and cannot also name a binding: it is a value and a type-level extent at once, and a local of the same name would split the two; give the binding another name"
    )]
    BindingShadowsGenericParam { name: String, span: Span },

    #[error(
        "method '{method}' of the `impl {trait_name}` declares type parameters of its own; `{trait_name}` is compiler-known and its methods take none"
    )]
    GenericMethodInTraitImpl {
        trait_name: String,
        method: String,
        span: Span,
    },

    #[error(
        "generic parameter '{name}' cannot be inferred from the call arguments; supply it explicitly with a turbofish, e.g. `f::<...>(...)`"
    )]
    GenericParamNotInferable { name: String, span: Span },

    #[error(
        "instantiating '{name}' nests generic instances more than {limit} deep: registering its impls keeps naming a larger instance, which needs a new one at every level"
    )]
    InstantiationTooDeep {
        name: String,
        limit: u32,
        span: Span,
    },

    #[error(
        "array length '{name}' is not a known constant; use an integer literal or a size parameter declared in the enclosing generic list, e.g. `func f<{name}>(a: [i32; {name}])`"
    )]
    UnknownArrayLength { name: String, span: Span },

    #[error(
        "const parameter '{name}' sizes {what}, but a `const` parameter is a value that sizes nothing; declare a size parameter by its bare name instead: `<{name}>`"
    )]
    ConstParamSizes {
        name: String,
        what: &'static str,
        span: Span,
    },

    #[error("array length {length} is too large; an array holds at most {max} elements")]
    ArrayLengthTooLarge { length: u64, max: u32, span: Span },

    #[error(
        "tensor shape {shape} holds too many elements; a statically shaped tensor holds at most {max}"
    )]
    TensorTooLarge { shape: String, max: u32, span: Span },

    #[error(
        "undeclared lifetime `'{name}`; declare it in the generic parameter list, e.g. `func f<'{name}>(...)`"
    )]
    UndeclaredLifetime { name: String, span: Span },

    #[error(
        "const generic parameter '{name}' has non-integer type '{ty}'; const parameters must be an integer type"
    )]
    ConstParamNotInteger { name: String, ty: Type, span: Span },

    #[error("`where` predicate is not satisfied for this instantiation")]
    ConstPredicateViolated { span: Span },

    #[error("turbofish supplies {found} generic argument(s), but '{name}' declares {expected}")]
    TurbofishCountMismatch {
        name: String,
        expected: usize,
        found: usize,
        span: Span,
    },

    #[error("`.to_checked::<{ty}>()` converts a float to an integer type, and `{ty}` is not one")]
    ToCheckedTargetNotInteger { ty: Type, span: Span },

    #[error("`.parse::<{ty}>()` reads an integer, a float or a `bool`, and `{ty}` is not one")]
    ParseTargetUnsupported { ty: Type, span: Span },

    #[error(
        "`.parse` answers with the standard library's `Result<T, ParseError>`, and `{name}` is missing from this program or has another shape"
    )]
    ParseNeedsPrelude { name: String, span: Span },

    #[error(
        "turbofish argument for parameter '{param}' has the wrong kind: a {expected} argument was expected"
    )]
    TurbofishKindMismatch {
        param: String,
        expected: String,
        span: Span,
    },

    #[error("generic struct '{name}' requires type arguments, e.g. `{name}<...>`")]
    GenericStructNeedsArgs { name: String, span: Span },

    #[error("generic enum '{name}' requires type arguments, e.g. `{name}<...>`")]
    GenericEnumNeedsArgs { name: String, span: Span },

    #[error(
        "cannot infer the type arguments of generic enum '{name}'; annotate the target, e.g. `val x: {name}<...> = ...`, or construct a variant that carries them"
    )]
    GenericEnumNotInferable { name: String, span: Span },

    #[error("generic type '{name}' expects {expected} type argument(s), found {found}")]
    GenericArgCountMismatch {
        name: String,
        expected: usize,
        found: usize,
        span: Span,
    },

    #[error("type argument list applied to non-generic type '{name}'")]
    NotAGenericType { name: String, span: Span },

    #[error(
        "`{name}` declares {declared} lifetime parameter(s), but {written} lifetime argument(s) are written; name every one of them or none"
    )]
    LifetimeArgumentCount {
        name: String,
        declared: usize,
        written: usize,
        span: Span,
    },

    #[error("`{name}` declares no lifetime parameter, so it takes no lifetime argument")]
    LifetimeArgumentsUndeclared { name: String, span: Span },

    #[error("variable '{name}' already defined in this scope")]
    VariableAlreadyDefined { name: String, span: Span },

    #[error("function '{name}' already defined")]
    FunctionAlreadyDefined { name: String, span: Span },

    #[error("incorrect number of arguments: expected {expected}, found {found}")]
    ArgumentCountMismatch {
        expected: usize,
        found: usize,
        span: Span,
    },

    #[error("cannot apply operator {op} to type {ty}")]
    InvalidOperator { op: String, ty: Type, span: Span },

    #[error(
        "struct '{struct_name}' cannot be `Copy`: field '{field_name}' has type {field_type}, which is not Copy"
    )]
    CopyDeriveNonCopyField {
        struct_name: String,
        field_name: String,
        field_type: Type,
        span: Span,
    },

    #[error("`@derive({name})` names no derivable trait: the derivable set is {derivable}")]
    UnknownDerive {
        name: String,
        derivable: String,
        span: Span,
    },

    #[error("`@{name}` is not an attribute: the attributes are {known}")]
    UnknownAttribute {
        name: String,
        known: String,
        span: Span,
    },

    #[error("`@{name}` is specified but not implemented yet, so it would have no effect")]
    UnimplementedAttribute { name: String, span: Span },

    #[error("`@{name}` cannot be written on a `const`: a constant takes `@allow` only")]
    AttributeOnConst { name: String, span: Span },

    #[error(
        "'{type_name}' already implements '{trait_name}' with right operand '{rhs}': a type implements a trait once per trait argument list"
    )]
    DuplicateOperatorImpl {
        trait_name: String,
        type_name: String,
        rhs: Type,
        span: Span,
    },

    #[error("`@derive({name})` is listed twice on struct '{struct_name}'")]
    DuplicateDerive {
        struct_name: String,
        name: String,
        span: Span,
    },

    #[error(
        "struct '{struct_name}' both derives `{trait_name}` and declares `impl {trait_name} for {struct_name}`: keep one of them"
    )]
    DeriveConflictsWithImpl {
        struct_name: String,
        trait_name: String,
        span: Span,
    },

    #[error(
        "struct '{struct_name}' cannot derive `{trait_name}`: field '{field_name}' has type {field_type}, which {reason}"
    )]
    DeriveFieldUnsupported {
        struct_name: String,
        trait_name: String,
        field_name: String,
        field_type: Type,
        reason: String,
        span: Span,
    },

    #[error(
        "type '{type_name}' implements Drop and so cannot be Copy: a type with a destructor must be moved, not duplicated"
    )]
    DropTypeCannotBeCopy { type_name: String, span: Span },

    #[error(
        "`{name}` is both a variant of enum '{enum_name}' and a method in its `impl`; `{enum_name}::{name}` would name either, so rename the method"
    )]
    ImplMemberNamesVariant {
        enum_name: String,
        name: String,
        span: Span,
    },

    #[error("invalid `impl Drop for {type_name}`: {reason}")]
    InvalidDropImpl {
        type_name: String,
        reason: String,
        span: Span,
    },

    #[error("unknown trait '{trait_name}': no `trait {trait_name}` is declared")]
    UnknownTrait { trait_name: String, span: Span },

    #[error("trait '{trait_name}' is already defined")]
    TraitAlreadyDefined { trait_name: String, span: Span },

    #[error(
        "`dyn {trait_name}` is unsized and must appear behind a reference: write `&dyn {trait_name}` or `&mut dyn {trait_name}`"
    )]
    DynTraitNotBehindReference { trait_name: String, span: Span },

    #[error(
        "`[{element}]` is unsized and must appear behind a reference: write `&[{element}]` or `&mut [{element}]`"
    )]
    SliceNotBehindReference { element: String, span: Span },

    #[error(
        "tensor element type {ty} is not a numeric scalar; a tensor's element must be an integer, a floating-point type, or `bool`"
    )]
    NonScalarTensorElement { ty: Type, span: Span },

    #[error(
        "`Tensor` needs a shape: write `Tensor<{element}, [3, 3]>`, or `Tensor<{element}, []>` for a rank-0 scalar tensor"
    )]
    TensorShapeRequired { element: String, span: Span },

    #[error("this literal has {found} element(s) where the tensor's shape declares {expected}")]
    TensorExtentMismatch {
        expected: usize,
        found: usize,
        span: Span,
    },

    #[error(
        "this literal is nested {found} deep, but the tensor has rank {expected}; a nested tensor literal must be rectangular and as deep as the shape is long"
    )]
    TensorRankMismatch {
        expected: usize,
        found: usize,
        span: Span,
    },

    #[error(
        "a rank-0 tensor has no elements to write; build it with `Tensor::scalar(value)` instead of an array literal"
    )]
    TensorScalarNeedsConstructor { span: Span },

    #[error(
        "the tensor type of `Tensor::{ctor}` cannot be inferred here; annotate the binding with `Tensor<T, [...]>`, or name it with a turbofish: `Tensor::<f32, {shape}>::{ctor}(...)`"
    )]
    TensorTypeNotInferable {
        ctor: String,
        /// An example shape the constructor accepts, so the suggested turbofish compiles.
        shape: &'static str,
        span: Span,
    },

    #[error(
        "`Tensor` has no constructor named '{ctor}'; it provides `zeros`, `ones`, `identity`, `lower_triangle`, `upper_triangle`, `random_normal`, `random_uniform`, `scalar`, and `from`"
    )]
    UnknownTensorConstructor { ctor: String, span: Span },

    #[error(
        "the tensor type `file.tensor(...)` reads cannot be inferred here; annotate what it is bound to: `val w: Tensor<f32, [2, 3]> = file.tensor(\"w\")?`"
    )]
    TensorReadNeedsType { span: Span },

    #[error("`add` takes a borrowed tensor, `&t`; found {found}")]
    TensorWriteNeedsBorrow { found: Type, span: Span },

    #[error(
        "`{op}` is not defined on a tensor of {element}: it requires an element type with arithmetic, so use an integer or a float tensor"
    )]
    TensorElementNotArithmetic {
        op: String,
        element: Type,
        span: Span,
    },

    #[error(
        "`{op}` is not defined on a tensor of {element}: an ordering compares numbers, `==` and `!=` compare numbers or masks, and `&`, `|`, `^` and `~` join `bool` masks"
    )]
    TensorMaskOperand {
        op: String,
        element: Type,
        span: Span,
    },

    #[error(
        "a condition must be a `bool`, found the mask {found}: a tensor comparison answers one `bool` per element, so reduce it with `.all()` or `.any()`"
    )]
    TensorMaskCondition { found: Type, span: Span },

    #[error(
        "`.select` takes a number or a `bool`, or a tensor of them, for each value; found {found}"
    )]
    TensorSelectValue { found: Type, span: Span },

    #[error(
        "the operands of `{op}` do not broadcast: {left} against {right}; shapes align at the trailing axis, and an axis stretches only where its extent is 1"
    )]
    TensorBroadcastMismatch {
        op: String,
        left: Type,
        right: Type,
        span: Span,
    },

    #[error(
        "the operands of `@` do not multiply: {left} against {right}; matrix multiplication takes two tensors of rank 2 or more whose inner axes agree, `[M, K] @ [K, N]` giving `[M, N]`, and broadcasts any leading batch axes; a vector is reshaped to a matrix first, e.g. `m @ v.reshape([-1, 1])`"
    )]
    TensorMatMulMismatch { left: Type, right: Type, span: Span },

    #[error(
        "this index names {found} axis/axes, but the tensor has rank {expected}; a tensor index gives one argument per axis"
    )]
    TensorIndexRankMismatch {
        expected: usize,
        found: usize,
        span: Span,
    },

    #[error("index {index} is outside axis {axis}, whose extent is {extent}")]
    TensorIndexOutOfBounds {
        index: i128,
        axis: usize,
        extent: usize,
        span: Span,
    },

    #[error(
        "the bounds of a tensor slice must be compile-time constants, because the sliced shape is part of the result's type; write literal bounds, or index one position with a runtime value"
    )]
    TensorSliceBoundNotConstant { span: Span },

    #[error(
        "the stride of a tensor slice's `.step(n)` must be a compile-time constant, because the sliced extent is part of the result's type; write a literal stride"
    )]
    TensorSliceStepNotConstant { span: Span },

    #[error(
        "`.step(n)` must be a positive integer, found {step}; to walk a range downward, reverse it first, as in `(0..n).rev().step(2)`"
    )]
    RangeStepNotPositive { step: i128, span: Span },

    #[error(
        "the slice `{start}..{end}` does not name a sub-range of axis {axis}, whose extent is {extent}; a slice runs forward and stops at the extent"
    )]
    TensorSliceOutOfRange {
        start: i128,
        end: i128,
        axis: usize,
        /// The axis's extent as written: a number, or a shape parameter's name.
        extent: String,
        span: Span,
    },

    #[error(
        "{found} is not a tensor, so it takes one index and no range: index an array or a `Vec` with `xs[i]`, and take a sub-range of one with `xs.slice(a..b)`"
    )]
    TensorIndexOnNonTensor { found: Type, span: Span },

    #[error(
        "cannot assign to a tensor slice: an index that leaves an axis standing produces a fresh tensor, not storage; name every axis to write one element"
    )]
    AssignToTensorSlice { span: Span },

    #[error(
        "cannot assign to the inner value of newtype '{name}': `.0` reads it but is not a place; rebuild the whole value instead, e.g. `x = {name}(v)`"
    )]
    AssignToNewtypeInner { name: String, span: Span },

    #[error(
        "tensor dimension '{name}' is not a known extent; use a non-negative integer, or declare it as a shape parameter of the enclosing function, e.g. `func f<{name}>(t: Tensor<f32, [{name}]>)`"
    )]
    UnknownTensorDimension { name: String, span: Span },

    #[error(
        "shape parameter '{name}' is not declared; declare it in the generic list of the enclosing function, type or `impl`, e.g. `func f<{name}>(t: Tensor<f32, {name}>)`"
    )]
    UnknownShapeParam { name: String, span: Span },

    #[error(
        "'{name}' is {declared} parameter, so a shape writes it as `{hint}`: an extent is one axis, and a shape parameter splices in any number of them"
    )]
    SizeParamKind {
        name: String,
        declared: &'static str,
        hint: String,
        span: Span,
    },

    #[error(
        "this parameter's shape splices {count} shape parameters; a parameter may splice at most one, so a call can always tell which of the argument's axes each one takes. A result shape may splice as often as it needs"
    )]
    ShapeSplicedTwice { count: usize, span: Span },

    #[error(
        "{operation} needs the rank of `{ty}`, which the shape parameter '{param}' leaves open; write the axes it reads in the shape (`[..{param}, M, N]`) or call it on a concrete shape"
    )]
    TensorSpliceRank {
        operation: String,
        ty: Type,
        param: String,
        span: Span,
    },

    #[error(
        "shape parameter '{name}' is not a value; read it through `{name}.rank()` or `{name}.count()`"
    )]
    ShapeParamAsValue { name: String, span: Span },

    #[error(
        "extent parameter '{name}' is already {expected} here, but this argument makes it {found}; one extent parameter names one extent, so every position that writes it must agree"
    )]
    TensorShapeParamConflict {
        name: String,
        expected: u64,
        found: u64,
        span: Span,
    },

    #[error(
        "tensor dimension name '{name}' is used twice in one shape; each axis of a tensor needs its own name"
    )]
    DuplicateTensorAxisName { name: String, span: Span },

    #[error(
        "tensor axis {axis} is named '{expected}' here but '{found}'; the two shapes name the same axis differently, which is the transposition named dimensions exist to catch"
    )]
    TensorAxisNameMismatch {
        axis: usize,
        expected: String,
        found: String,
        span: Span,
    },

    #[error(
        "this literal is written against a shape whose extent '{name}' is a shape parameter, so its length cannot be checked here; build the tensor with a constructor instead, e.g. `Tensor::<f32, [{name}]>::zeros()`"
    )]
    TensorLiteralSymbolicExtent { name: String, span: Span },

    #[error(
        "`.t()` swaps the last two axes, but this tensor has rank {rank}; it needs at least two"
    )]
    TensorTransposeRank { rank: usize, span: Span },

    #[error(
        "`.{method}` needs its axes written as an array literal, e.g. `.{method}([{example}])`"
    )]
    TensorShapeArgNotLiteral {
        method: String,
        example: String,
        span: Span,
    },

    #[error(
        "this extent is not a constant; `.reshape` takes an array of integer literals or `const` names, with `-1` in at most one position to infer that extent"
    )]
    TensorReshapeExtentNotConstant { span: Span },

    #[error(
        "`.reshape` writes `-1` more than once; only one extent can be inferred, because the rest have to determine it"
    )]
    TensorReshapeRepeatedInference { span: Span },

    #[error(
        "`.reshape` would hold {found} elements but the receiver holds {expected}; a reshape rearranges a tensor's extents and cannot change how many elements it has"
    )]
    TensorReshapeElementCount {
        expected: usize,
        found: usize,
        span: Span,
    },

    #[error(
        "`-1` cannot be inferred: the other extents multiply to {known}, which does not divide the receiver's {total} elements"
    )]
    TensorReshapeIndivisible {
        known: String,
        total: String,
        span: Span,
    },

    #[error("this tensor has no dimension named '{name}'; its shape declares {declared}")]
    UnknownTensorAxisName {
        name: String,
        declared: String,
        span: Span,
    },

    #[error("axis {axis} is out of range for a rank-{rank} tensor; axes are numbered 0 to {}", rank.saturating_sub(1))]
    TensorAxisOutOfRange {
        axis: usize,
        rank: usize,
        span: Span,
    },

    #[error("`.{method}` names axis {axis} twice; each axis may be named once")]
    TensorAxisRepeated {
        method: String,
        axis: usize,
        span: Span,
    },

    #[error(
        "`.permute` was given {found} axes for a rank-{rank} tensor; a permutation names every axis exactly once"
    )]
    TensorPermuteRank {
        found: usize,
        rank: usize,
        span: Span,
    },

    #[error(
        "`.flatten` was given axes that are not adjacent; flattening merges a contiguous run of axes into one, so name them in shape order"
    )]
    TensorFlattenNotAdjacent { span: Span },

    #[error(
        "`.flatten` was given an empty axis list; name the axes to merge, or call `.flatten()` to merge them all"
    )]
    TensorFlattenNoAxes { span: Span },

    #[error(
        "{operation} needs every extent of `{ty}` at compile time, but an axis is `?`; a dynamic extent is not known until run time, so build or read the tensor at a static shape and pass it where a `?` is expected"
    )]
    TensorDynamicExtent {
        operation: String,
        ty: Type,
        span: Span,
    },

    #[error(
        "`?{name}` is not allowed here: a dynamic name may be written, outside `@grad`, `@gpu` and `@kernel` signatures, at the top of a parameter's or a field's tensor type, in a `val` or `mut` annotation, in a return type, or in a constructor's or `.as_shape`'s shape; write `?` where this position binds no name"
    )]
    DynamicNameNotAllowed { name: String, span: Span },

    #[error(
        "the return type names `?{name}`, but no parameter does; the returned extent must come from an argument, so write `?{name}` on a parameter's tensor too"
    )]
    DynamicNameUnbound { name: String, span: Span },

    #[error(
        "`{name}` is a dynamic extent `?{name}` in this scope and cannot also name a variable, parameter or constant; the extent is read as `{name}` where it is a value"
    )]
    DynamicNameConflict { name: String, span: Span },

    #[error(
        "`{op}` joins axis `{left_axis}` of {left} with axis `{right_axis}` of {right}, and a dynamic axis joins only the same name `?B` on the other side; write both axes as `?B`, or narrow one operand to a shape it can join with `.as_shape::<[...]>()`"
    )]
    TensorDynamicAxisMismatch {
        op: String,
        left: Type,
        right: Type,
        left_axis: String,
        right_axis: String,
        span: Span,
    },

    #[error(
        "`Tensor::{ctor}` needs `dims:` with {expected} extent(s), one per open axis (a `?` or an unbound `?B` of its shape, a name written twice taking one entry), but {found} given"
    )]
    TensorDimsCount {
        ctor: String,
        expected: usize,
        found: usize,
        span: Span,
    },

    #[error(
        "`Tensor::{ctor}` takes `dims:` only for an open axis, and this shape has none; drop `dims:` or write a `?` or an unbound `?B` in the shape"
    )]
    TensorDimsWithoutOpenAxis { ctor: String, span: Span },

    #[error(
        "`Tensor::{ctor}` takes its shape from the expected type {expected} here, which names the bound extent `?{name}`; a constructor reads a bound name from a shape written on the call, a `val` annotation, the function's return type or an annotated binding it is assigned to, so write it on the call: `{turbofish}::{ctor}()`"
    )]
    TensorCtorBoundNameInferred {
        ctor: String,
        name: String,
        expected: Type,
        turbofish: String,
        span: Span,
    },

    #[error(
        "`.as_shape` consumes its receiver, and a borrowed {ty} cannot be given up; narrow an owned tensor, or `.clone()` the borrow first"
    )]
    TensorAsShapeBorrowed { ty: Type, span: Span },

    #[error(
        "`.as_shape` names {found} axes for a tensor of rank {expected}; the written shape must have the receiver's rank"
    )]
    TensorAsShapeRank {
        expected: usize,
        found: usize,
        span: Span,
    },

    #[error(
        "`.as_shape` takes literal, extent-parameter, `?` and `?B` axes, not a shape splice or an extent expression"
    )]
    TensorAsShapeEntry { span: Span },

    #[error(
        "`.{method}` needs every extent of the receiver to be known here, but '{name}' is a shape parameter; a shape-generic tensor's extents are not numbers until it is instantiated"
    )]
    TensorShapeCastSymbolicExtent {
        method: String,
        name: String,
        span: Span,
    },

    #[error(
        "`.{method}()` reduces a tensor's elements, which requires an integer or float element type; this tensor holds {element}"
    )]
    TensorReduceElementType {
        method: String,
        element: Type,
        span: Span,
    },

    #[error(
        "`.{method}()` reduces over no elements, so it has no value to produce; reduce a tensor whose reduced axis is non-empty"
    )]
    TensorReduceEmpty { method: String, span: Span },

    #[error(
        "the `keep:` argument of `.{method}()` has to be the literal `true` or `false`, because it decides the result's shape"
    )]
    TensorKeepNotConstant { method: String, span: Span },

    #[error(
        "`.{method}()` gives a position along one axis, so it needs that axis: write `.{method}(axis: -1)`, or `.flatten().{method}(axis: 0)` for a position in the whole tensor"
    )]
    TensorArgReduceNeedsAxis { method: String, span: Span },

    #[error(
        "`.{method}()` answers with `i32` positions, which reach 2147483647, and the axis it reads holds {extent} elements"
    )]
    TensorIndexAxisTooLong {
        method: String,
        extent: u64,
        span: Span,
    },

    #[error(
        "`.cast::<{to}>()` converts each element as `as` does, and `as` has no conversion from `{from}` to `{to}`; the target must be a number, and a `bool` element converts to an integer only"
    )]
    TensorCastUnsupported { from: Type, to: Type, span: Span },

    #[error(
        "`.{method}()` orders a tensor's elements, which requires an integer or float element type; this tensor holds {element}"
    )]
    TensorSortElementType {
        method: String,
        element: Type,
        span: Span,
    },

    #[error(
        "`.item()` reads the one element of a rank-0 tensor, and this tensor has rank {rank}; index one element with one position per axis, or reduce it with `.sum()` first"
    )]
    TensorItemRank { rank: usize, span: Span },

    #[error(
        "`.{method}()` orders one axis of a tensor, and a rank-0 tensor has none; order a tensor with at least one axis"
    )]
    TensorSortRankZero { method: String, span: Span },

    #[error(
        "`.{method}()` orders an axis with no elements, so there is no ordering to produce; order a tensor whose sorted axis is non-empty"
    )]
    TensorSortEmpty { method: String, span: Span },

    #[error(
        "the `{label}:` argument of `.{method}()` has to be a constant, because it decides the result's shape and the comparator before any element is read; write it as a literal, e.g. `{example}`"
    )]
    TensorSortArgNotConstant {
        method: String,
        label: String,
        example: String,
        span: Span,
    },

    #[error(
        "`.topk(k: {k})` selects more elements than the sorted axis holds, which is {extent}; ask for between 1 and {extent}"
    )]
    TensorTopKOutOfRange { k: usize, extent: usize, span: Span },

    #[error("`.topk(k: 0)` selects no elements; ask for at least one")]
    TensorTopKZero { span: Span },

    #[error("{function} {reason}")]
    TensorJoinInvalid {
        function: String,
        reason: String,
        span: Span,
    },

    #[error(
        "the `{label}:` argument of {function} has to be a constant, because it decides the result's shape; write it as a constant expression, e.g. `{example}`"
    )]
    TensorJoinArgNotConstant {
        function: String,
        label: String,
        example: String,
        span: Span,
    },

    #[error("`.gather` {reason}")]
    TensorGatherInvalid { reason: String, span: Span },

    #[error(
        "`.split_at(at: {at})` splits past the end of the axis, whose extent is {extent}; `at` lies between 0 and the extent"
    )]
    TensorSplitOutOfRange {
        at: String,
        extent: String,
        span: Span,
    },

    #[error(
        "`einsum` reads its subscripts at compile time, so they have to be a string literal, e.g. `einsum(\"ij,jk->ik\", a, b)`; a value computed at run time cannot decide the result's shape"
    )]
    EinsumSubscriptNotLiteral { span: Span },

    #[error("`einsum(\"{subscripts}\", ...)` is not a subscript string: {reason}")]
    EinsumMalformedSubscripts {
        subscripts: String,
        reason: String,
        span: Span,
    },

    #[error(
        "`einsum` was given {found} operands for {expected} comma-separated subscripts; write one subscript per operand"
    )]
    EinsumOperandCount {
        expected: usize,
        found: usize,
        span: Span,
    },

    #[error(
        "`einsum` operand {position} is {ty}, not a tensor; every operand of a contraction is a tensor whose rank its subscript names"
    )]
    EinsumOperandNotTensor {
        position: usize,
        ty: Type,
        span: Span,
    },

    #[error(
        "subscript '{subscript}' names {expected} axes but `einsum` operand {position} has rank {found}; a subscript carries one letter per axis"
    )]
    EinsumOperandRank {
        position: usize,
        subscript: String,
        expected: usize,
        found: usize,
        span: Span,
    },

    #[error(
        "`einsum` operand {position} holds {found} elements but the first holds {expected}; every operand of one contraction shares an element type, or every one is FP8"
    )]
    EinsumElementMismatch {
        position: usize,
        expected: Type,
        found: Type,
        span: Span,
    },

    #[error(
        "`einsum` contracts a tensor's elements, which requires an integer or float element type; this tensor holds {element}"
    )]
    EinsumElementType { element: Type, span: Span },

    #[error(
        "`einsum` binds '{letter}' to extent {first} and then to {second}; a repeated letter names one axis length, which is what makes the contraction well defined"
    )]
    EinsumExtentConflict {
        letter: char,
        first: String,
        second: String,
        span: Span,
    },

    #[error(
        "`einsum` writes '{letter}' on the right of `->` but no operand's subscript binds it; an output letter takes its extent from an input"
    )]
    EinsumOutputLetterUnbound { letter: char, span: Span },

    #[error(
        "`einsum` writes '{letter}' twice on the right of `->`; each result axis is a distinct letter, because a repeated one would name two extents at once"
    )]
    EinsumOutputLetterRepeated { letter: char, span: Span },

    #[error(
        "`einsum` operand {position} writes `...` over {found}, but an earlier operand's `...` covers {first}; every operand that writes `...` shares the same leading axes"
    )]
    EinsumEllipsisMismatch {
        position: usize,
        first: String,
        found: String,
        span: Span,
    },

    #[error(
        "`.{method}` takes a function, but this argument is {found}; write a closure with annotated parameters, e.g. `|x: f32| -> f32 {{ x * 2.0 }}`"
    )]
    TensorApplyNotCallable {
        method: String,
        found: Type,
        span: Span,
    },

    #[error(
        "`.{method}` calls its function with {expected} argument(s) per element, but this one takes {found}"
    )]
    TensorApplyArity {
        method: String,
        expected: usize,
        found: usize,
        span: Span,
    },

    #[error(
        "`.{method}` hands {expected} to parameter {position} of its function, which takes {found}"
    )]
    TensorApplyParamType {
        method: String,
        position: usize,
        expected: Type,
        found: Type,
        span: Span,
    },

    #[error(
        "`.{method}` builds a tensor out of what its function returns, which requires an integer or a float; this one returns {found}"
    )]
    TensorApplyResultElement {
        method: String,
        found: Type,
        span: Span,
    },

    #[error(
        "`.zip` walks two tensors at the same index, so both carry one shape; the receiver is {receiver} and the argument is {other}"
    )]
    TensorZipShapeMismatch {
        receiver: Type,
        other: Type,
        span: Span,
    },

    #[error("`.zip` takes a tensor to walk alongside the receiver, not {found}")]
    TensorZipOperandNotTensor { found: Type, span: Span },

    #[error(
        "`.reduce` carries its seed from one element to the next, so the function must answer the seed's type {expected}; this one answers {found}"
    )]
    TensorReduceAccumulator {
        expected: Type,
        found: Type,
        span: Span,
    },

    #[error("`Tensor::{ctor}` does not apply to {ty}: {reason}")]
    TensorConstructorNotApplicable {
        ctor: String,
        ty: Type,
        reason: String,
        span: Span,
    },

    #[error(
        "trait '{trait_name}' is not object-safe and cannot be used as `dyn {trait_name}`: {reason}"
    )]
    TraitNotObjectSafe {
        trait_name: String,
        reason: String,
        span: Span,
    },

    #[error(
        "`impl Trait` is only allowed in a function parameter or the return type of a function or method"
    )]
    ImplTraitNotAllowedHere { span: Span },

    #[error(
        "cannot infer the concrete type of the `impl {trait_name}` return: the body must end in a value whose type does not depend on this function's own result, directly or through another `impl Trait` function"
    )]
    ImplReturnNotInferable { trait_name: String, span: Span },

    #[error(
        "the `impl {trait_name}` return type resolves to `{ty}`, which does not implement '{trait_name}'"
    )]
    ImplReturnDoesNotImplement {
        trait_name: String,
        ty: Type,
        span: Span,
    },

    #[error("`impl {trait_name} for {type_name}` is missing required method '{method}'")]
    MissingTraitMethod {
        trait_name: String,
        type_name: String,
        method: String,
        span: Span,
    },

    #[error("method '{method}' is not a member of trait '{trait_name}'")]
    NotATraitMethod {
        trait_name: String,
        method: String,
        span: Span,
    },

    #[error(
        "method '{method}' in `impl {trait_name} for {type_name}` does not match the trait signature: {detail}"
    )]
    TraitMethodSignatureMismatch {
        trait_name: String,
        type_name: String,
        method: String,
        detail: String,
        span: Span,
    },

    #[error("type argument `{ty}` for '{param}' does not implement required trait '{trait_name}'")]
    TraitBoundNotSatisfied {
        param: String,
        ty: Type,
        trait_name: String,
        span: Span,
    },

    #[error("cannot apply binary operator {op} to types {left} and {right}")]
    InvalidBinaryOperator {
        op: String,
        left: Type,
        right: Type,
        span: Span,
    },

    #[error(
        "cannot compare values of type '{type_name}' with `{op}`: '{type_name}' implements no `PartialEq`; add `impl PartialEq for {type_name}` (the struct must derive `Copy`) or compare the fields"
    )]
    MissingPartialEqImpl {
        type_name: String,
        op: String,
        span: Span,
    },

    #[error(
        "in `impl {trait_name}`, `type Output = {expected}` does not match method return type {found}"
    )]
    AssociatedTypeMismatch {
        trait_name: String,
        expected: Type,
        found: Type,
        span: Span,
    },

    #[error(
        "`Self::{name}` has no binding here: an associated type is named inside the trait that declares it or an `impl` that binds it"
    )]
    UnboundAssociatedType { name: String, span: Span },

    #[error(
        "`Self` names a type only inside an `impl` block (the type it extends) or a `trait` (its implementing type)"
    )]
    SelfOutsideImpl { span: Span },

    #[error("trait '{trait_name}' declares no associated type '{name}'")]
    UnknownAssociatedType {
        trait_name: String,
        name: String,
        span: Span,
    },

    #[error(
        "`impl {trait_name} for {type_name}` does not bind associated type '{name}': add `type {name} = <type>`"
    )]
    MissingAssociatedType {
        trait_name: String,
        type_name: String,
        name: String,
        span: Span,
    },

    #[error(
        "`dyn {trait_name}` leaves associated type '{assoc}' unbound: a trait object names a type only with every one bound, as `dyn {trait_name}<{assoc} = T>`"
    )]
    UnboundDynAssociatedType {
        trait_name: String,
        assoc: String,
        span: Span,
    },

    #[error(
        "method '{method}' of trait '{trait_name}' names associated type `Self::{assoc}`, which this bound leaves open: write `{trait_name}<{assoc} = T>` to say what it is"
    )]
    UnconstrainedAssociatedType {
        trait_name: String,
        method: String,
        assoc: String,
        span: Span,
    },

    #[error(
        "bound `{trait_name}<{assoc} = {expected}>` is not satisfied by {ty}, which binds `{assoc}` to {found}"
    )]
    AssociatedTypeBoundMismatch {
        trait_name: String,
        assoc: String,
        expected: Type,
        found: Type,
        ty: Type,
        span: Span,
    },

    #[error(
        "`{trait_name}` is implemented by the compiler for the numeric scalars only, so `impl {trait_name} for {type_name}` is not allowed"
    )]
    NumericFamilyImpl {
        trait_name: String,
        type_name: String,
        span: Span,
    },

    #[error("`impl {trait_name} for {type_name}` requires `impl {supertrait} for {type_name}`")]
    MissingSupertraitImpl {
        trait_name: String,
        supertrait: String,
        type_name: String,
        span: Span,
    },

    #[error("trait '{trait_name}' is its own supertrait")]
    SupertraitCycle { trait_name: String, span: Span },

    #[error("return type mismatch: expected {expected}, found {found}")]
    ReturnTypeMismatch {
        expected: Type,
        found: Type,
        span: Span,
    },

    #[error("missing return statement in function returning {expected}")]
    MissingReturn { expected: Type, span: Span },

    #[error("unknown type name '{name}'")]
    UnknownTypeName { name: String, span: Span },

    #[error("cannot call non-function type {ty}")]
    NotCallable { ty: Type, span: Span },

    #[error(
        "`>>` takes the composed function's parameter type from its first operand, and this one fixes none: name a generic's instance with a turbofish (`f::<T>`), or write the composition where a function type is expected"
    )]
    ComposeParamUntyped { span: Span },

    #[error(
        "an instantiated method `x.m::<T>` is a bound method, a value only as a `|>` target or a `>>` stage; an instantiated function or associated function (`f::<T>`, `Cell::new::<T>`) is a value on its own"
    )]
    InstanceNotAValue { span: Span },

    #[error("variable '{name}' used without initialization")]
    UninitializedVariable { name: String, span: Span },

    #[error("cannot bind '{name}': the initializer has type void, which is not a value")]
    VoidBinding { name: String, span: Span },

    #[error("cannot assign to immutable variable '{name}'")]
    AssignToImmutable { name: String, span: Span },

    #[error(
        "cannot assign to '{name}': it is a constant, fixed at compile time; declare a `mut` binding to hold a value that changes"
    )]
    AssignToConst { name: String, span: Span },

    #[error("integer literal {value} out of range for type {ty}")]
    IntegerLiteralOutOfRange { value: i128, ty: Type, span: Span },

    #[error(
        "float literal out of range for type {ty}: its value rounds past the largest finite one"
    )]
    FloatLiteralOutOfRange { ty: Type, span: Span },

    /// FP8 is a storage and exchange format: a scalar has `==`, `!=` and `as`, a tensor
    /// `.cast`, `@` and data movement, and nothing else.
    #[error(
        "{what} is not defined on `{ty}`, an FP8 storage format: convert it with {remedy} first"
    )]
    Fp8Operation {
        what: String,
        ty: Type,
        remedy: &'static str,
        span: Span,
    },

    #[error(
        "literal -{magnitude} is negative and {ty} is unsigned: use a signed type, or `0{ty}.wrapping_sub({magnitude}{ty})` if the two's-complement wrap was intended"
    )]
    NegativeLiteralForUnsignedType {
        magnitude: i128,
        ty: Type,
        span: Span,
    },

    #[error("'break' used outside of a loop")]
    BreakOutsideLoop { span: Span },

    #[error("'continue' used outside of a loop")]
    ContinueOutsideLoop { span: Span },

    #[error("use of undefined loop label `'{name}`")]
    UndefinedLabel { name: String, span: Span },

    #[error(
        "'break' with a value is only allowed in a 'loop'; 'while' and 'for' always yield unit,"
    )]
    BreakValueInUnitLoop { span: Span },

    #[error("a range bound or `.step(n)` stride must be an integer type, found {found}")]
    InvalidForRangeType { found: Type, span: Span },

    #[error(
        "name '{name}' contains '__', which is reserved for compiler-generated symbols; use a single underscore"
    )]
    ReservedNameSeparator { name: String, span: Span },

    #[error("struct '{name}' already defined")]
    StructAlreadyDefined { name: String, span: Span },

    #[error("unknown struct '{name}'")]
    UnknownStruct { name: String, span: Span },

    #[error("struct '{struct_name}' has no field '{field_name}'")]
    UnknownField {
        struct_name: String,
        field_name: String,
        span: Span,
    },

    #[error(
        "field '{field_name}' of struct '{struct_name}' is private to the module that declares it; write `export` before the field to make it reachable from another module"
    )]
    PrivateField {
        struct_name: String,
        field_name: String,
        span: Span,
    },

    #[error("missing field '{field_name}' in struct literal for '{struct_name}'")]
    MissingStructField {
        struct_name: String,
        field_name: String,
        span: Span,
    },

    #[error("field '{field_name}' provided more than once in struct literal")]
    DuplicateStructField { field_name: String, span: Span },

    #[error("cannot assign to field '{field_name}' of immutable binding '{var_name}'")]
    AssignToImmutableField {
        var_name: String,
        field_name: String,
        span: Span,
    },

    #[error("type '{struct_name}' has no method '{method_name}'")]
    MethodNotFound {
        struct_name: String,
        method_name: String,
        span: Span,
    },

    #[error("unknown type '{type_name}' in path expression '{type_name}::{member}'")]
    UnknownPathType {
        type_name: String,
        member: String,
        span: Span,
    },

    #[error("'{type_name}' has no associated function '{member}'")]
    UnknownAssociatedFunction {
        type_name: String,
        member: String,
        span: Span,
    },

    #[error("constant '{name}' already defined")]
    ConstAlreadyDefined { name: String, span: Span },

    #[error(
        "constant '{name}' is cyclic: its initializer reads itself, directly or through other constants"
    )]
    CyclicConst { name: String, span: Span },

    #[error(
        "constant expression required: only literals, arithmetic on literals, and references to other constants are allowed"
    )]
    InvalidConstExpr { span: Span },

    #[error("constant expression has no value: {reason}")]
    ConstHasNoValue { reason: String, span: Span },

    #[error("comparison operators cannot be chained: use `&&` to combine separate comparisons")]
    ComparisonChain { span: Span },

    #[error(
        "`??` expects an `Option<T>` or `Result<T, E>` on the left, found {found}: `??` unwraps a fallible value or falls back"
    )]
    NullCoalesceOnNonFallible { found: Type, span: Span },

    #[error(
        "`?` expects an `Option<T>` or `Result<T, E>`, found {found}: `?` unwraps a fallible value or propagates its failure"
    )]
    TryOnNonFallible { found: Type, span: Span },

    #[error(
        "`?` on a {operand} has nowhere to propagate: the enclosing function returns {found}, but it must return an `{expected}` for the failure to be forwarded; otherwise handle the value with `match`, `??`, or `val-else`"
    )]
    TryOutsideFallibleFunction {
        operand: Type,
        expected: String,
        found: Type,
        span: Span,
    },

    #[error(
        "the `else` branch of a `val-else` can fall through: it must exit the scope with `return`, `break`, `continue`, `panic(...)`, or `unreachable()`"
    )]
    ValElseMustDiverge { span: Span },

    #[error(
        "`else |{name}|` has nothing to bind: `Option::None` carries no payload; write `else` or `else |_|`"
    )]
    ValElseBindingOnOption { name: String, span: Span },

    #[error("use of moved value '{name}': bind a `.clone()` if you need an independent copy")]
    UseOfMovedValue {
        name: String,
        span: Span,
        moved_at: Span,
    },

    #[error(
        "'{name}' is moved out inside a loop body, but it is bound outside the loop: the next iteration would move it again. Move a `.clone()` instead, borrow it with `&`, or give the binding a fresh value before the iteration ends"
    )]
    MovedInLoopBody { name: String, span: Span },

    #[error(
        "'{name}' is moved out inside a `match` guard: a guard that fails hands the value to the next arm, which would find it gone. Borrow it with `&`, or move a `.clone()` instead"
    )]
    MovedInMatchGuard { name: String, span: Span },

    #[error(
        "cannot move out of '{name}': it is reached through a `&` borrow, which owns nothing to give away; bind a `.clone()` instead, or take the value by a binding that owns it"
    )]
    CannotMoveOutOfBorrow { name: String, span: Span },

    #[error(
        "cannot move a `{ty}` out of a `Vec` slot: the slot cannot be left empty. Borrow it with `&v[i]`, copy it with `v[i].clone()`, or take it out with `v.remove(i)` / `v.swap_remove(i)`"
    )]
    CannotMoveOutOfCollection { ty: Type, span: Span },

    #[error(
        "cannot borrow this expression: `&` requires a place (a variable, a field or an element of one); bind it to a `val` first"
    )]
    CannotBorrowValue { span: Span },

    #[error(
        "this borrow of a temporary may outlive its statement: the call may keep it in its result or in a `&mut` argument; bind the value to a `val` first"
    )]
    TemporaryBorrowEscapes { span: Span },

    #[error(
        "cannot mutably borrow '{name}': `&mut` requires a `mut` binding; declare it with `mut`"
    )]
    CannotBorrowMutably { name: String, span: Span },

    #[error(
        "cannot dereference a non-reference value of type `{found}`: `*` applies only to `&T` / `&mut T`"
    )]
    CannotDereference { found: Type, span: Span },

    #[error(
        "cannot assign through an immutable reference `&{inner}`: writing through `*` requires a `&mut {inner}`"
    )]
    CannotAssignThroughRef { inner: Type, span: Span },

    #[error(
        "cannot assign through '{name}': the place is reached through a shared `&` borrow, and only a `&mut` borrow may write; `mut` on the binding lets it be re-pointed, not written through"
    )]
    AssignThroughSharedBorrow { name: String, span: Span },

    #[error(
        "cannot assign into a temporary: this place is rooted at a value no binding holds, so the write would be lost when the statement ends; bind the value to a `mut` first"
    )]
    AssignToTemporary { span: Span },

    #[error(
        "cannot borrow '{name}' as mutable: it is already borrowed; a `&mut` borrow is exclusive, so no other borrow of '{name}' may be live at the same time"
    )]
    CannotMutablyBorrowWhileBorrowed { name: String, span: Span },

    #[error(
        "cannot borrow '{name}' as immutable: it is already mutably borrowed; an active `&mut` borrow excludes all other borrows of '{name}'"
    )]
    CannotBorrowWhileMutablyBorrowed { name: String, span: Span },

    #[error(
        "cannot use '{name}' while it is mutably borrowed: a `&mut` borrow is exclusive, so every access to '{name}' must go through the borrow until it ends"
    )]
    CannotUseWhileMutablyBorrowed { name: String, span: Span },

    #[error(
        "cannot call or lend the `mut` function value in '{name}' through a shared `&` borrow: its call may write the environment it carries, so it needs the value itself or a `&mut` borrow"
    )]
    MutFunctionThroughSharedBorrow { name: String, span: Span },

    #[error(
        "cannot move out of '{name}' while it is borrowed: the borrow would be left pointing at a value '{name}' no longer owns; end the borrow first, or move a `.clone()`"
    )]
    CannotMoveWhileBorrowed { name: String, span: Span },

    #[error(
        "cannot assign to '{name}' while it is borrowed: the borrow would be left pointing at the replaced value; end the borrow first, or write through the borrow with `*`"
    )]
    CannotAssignWhileBorrowed { name: String, span: Span },

    #[error(
        "cannot return a reference to '{name}': it is local to this function and does not outlive the call; return a reference derived from a parameter instead"
    )]
    ReturnsReferenceToLocal { name: String, span: Span },

    #[error(
        "'{place}' does not live long enough: '{holder}' is declared outside the scope that owns '{place}' and would still hold a borrow of it once '{place}' is dropped; declare '{holder}' in that scope, or keep '{place}' alive as long as '{holder}'"
    )]
    BorrowOutlivesPlace {
        place: String,
        holder: String,
        span: Span,
    },

    #[error(
        "closure parameter '{param}' does not live long enough: it borrows its argument for one call of the closure only, and '{holder}' outlives that call; store a copy of the value instead"
    )]
    ClosureParamOutlivesCall {
        param: String,
        holder: String,
        span: Span,
    },

    #[error(
        "'{place}' does not live long enough: this value holds a borrow of it and leaves the scope that declares it; move '{place}' out of the block, or take it by value with `move`"
    )]
    BorrowLeavesScope { place: String, span: Span },

    #[error(
        "cannot store a borrow of '{name}' through a reference: '{name}' is local to this function and does not outlive the call, while the reference's target does; store a borrow derived from a parameter instead"
    )]
    StoresReferenceToLocal { name: String, span: Span },

    #[error(
        "cannot return a borrow carried by parameter '{name}': the return type names lifetimes that '{name}''s type does not, so callers do not keep '{name}' borrowed for the result; name one of the result's lifetimes in '{name}''s type"
    )]
    ReturnsBorrowOfUnnamedLifetime { name: String, span: Span },

    #[error(
        "cannot store a borrow carried by parameter '{name}' into what '{target}' points at: a caller keeps '{name}' borrowed for that referent only when its type can hold a reference and names no lifetime, or when both types name one lifetime, as in `{target}: &mut T<'a>` and `{name}: &'a U`"
    )]
    StoresBorrowOfUnnamedLifetime {
        name: String,
        target: String,
        span: Span,
    },

    #[error(
        "a range value is the standard library's `Range`, which is missing from this program; a range still works in a `for` head and as a `.slice()` argument"
    )]
    RangeNotAllowed { span: Span },

    #[error(
        "`.rev()` walks a range, or the `.iter()` of an array, slice or `Vec`, from its last element: write `(start..end).rev()` or `xs.iter().rev()`, or index through a reversed range"
    )]
    RevOnNonRange { span: Span },

    #[error(
        "`.step(n)` strides over an iterator, and this receiver is not one: write `xs.iter().step(n)`, `(start..end).step(n)`, or `(start..end).rev().step(n)` to stride down"
    )]
    StepOnNonRange { span: Span },

    #[error("`.slice()` / `.char_slice()` expects a range argument `a..b` or `a..=b`")]
    SliceExpectsRange { span: Span },

    #[error(
        "cannot index a value of type {found}: indexing applies only to arrays `[T; N]` and `Vec<T>`"
    )]
    NotIndexable { found: Type, span: Span },

    #[error(
        "cannot iterate over a value of type {found}: a `for` head must be a range, an array, a `Vec<T>`, a `&[T]`, a map, a tensor, or a type implementing `IntoIterator` or `Iterator`"
    )]
    NotIterable { found: Type, span: Span },

    #[error(
        "cannot iterate over a value of type {found}: a `for` over a tensor walks its leading axis, and a rank-0 tensor has none; read its element with `.item()`"
    )]
    TensorLoopRankZero { found: Type, span: Span },

    #[error(
        "a `for` head binding a pair `(a, b)` needs a two-element tuple item, and this head yields {found}; add `.enumerate()` to the iterable to bind positions, or iterate `.char_indices()` for byte offsets"
    )]
    PairHeadOverNonPair { found: Type, span: Span },

    #[error(
        "cannot iterate over a value of type {found}: the `IntoIterator` / `Iterator` protocol is implemented on the owned type; iterate the value itself, or write `&mut` to drive an `Iterator` in place"
    )]
    BorrowedIterableHead { found: Type, span: Span },

    #[error("`.{adapter}()` needs a function of one parameter, but was given {found}")]
    LoopAdapterNotCallable {
        adapter: String,
        found: Type,
        span: Span,
    },

    #[error(
        "`.{adapter}()` is applied to elements of type {expected}, but its function takes {found}"
    )]
    LoopAdapterInput {
        adapter: String,
        expected: Type,
        found: Type,
        span: Span,
    },

    #[error(
        "`.{adapter}()` needs a function returning {expected}, but its function returns {found}"
    )]
    LoopAdapterOutput {
        adapter: String,
        expected: String,
        found: Type,
        span: Span,
    },

    #[error(
        "cannot infer the element type of `{name}::new()`; annotate the binding, e.g. `val v: {name}<...> = {name}::new()`"
    )]
    CollectionTypeNotInferable { name: String, span: Span },

    #[error("{ty} cannot be stored in a `{collection}`: an element must be a sized value")]
    InvalidCollectionElement {
        collection: String,
        ty: Type,
        span: Span,
    },

    #[error("{ty} is not a valid `{collection}` key: {reason}")]
    InvalidCollectionKey {
        collection: String,
        ty: Type,
        reason: String,
        span: Span,
    },

    #[error("`impl Copy for {type_name}` is not allowed: {reason}")]
    InvalidCopyImpl {
        type_name: String,
        reason: String,
        span: Span,
    },

    #[error("an index must be an integer, found {found}")]
    IndexNotInteger { found: Type, span: Span },

    #[error("array literal has {found} elements but type annotation expects {expected}")]
    ArrayLengthMismatch {
        expected: usize,
        found: usize,
        span: Span,
    },

    #[error(
        "cannot index a value of type {found}: `.N` tuple indexing applies only to tuples `(T1, T2, ...)`"
    )]
    NotATuple { found: Type, span: Span },

    #[error("tuple index {index} is out of range: the tuple has {arity} elements")]
    TupleIndexOutOfBounds {
        index: usize,
        arity: usize,
        span: Span,
    },

    #[error(
        "cannot infer the element type of an empty array literal: add a type annotation like `[i32; 0]`"
    )]
    CannotInferEmptyArray { span: Span },

    #[error(
        "array pattern binds {expected} element(s) but the array has {found}: list every element or add a `..rest` pattern"
    )]
    ArrayPatternLengthMismatch {
        expected: usize,
        found: usize,
        span: Span,
    },

    #[error("enum '{name}' is already defined")]
    EnumAlreadyDefined { name: String, span: Span },

    #[error(
        "type name '{name}' is already defined: a newtype may not reuse the name of an existing type"
    )]
    NewtypeAlreadyDefined { name: String, span: Span },

    #[error("newtype '{name}' is cyclic: a newtype may not wrap itself directly or transitively")]
    CyclicNewtype { name: String, span: Span },

    #[error(
        "enum variant payload type {ty} is not supported: a payload must be sized, so `void` is refused and `dyn Trait` or `[T]` must sit behind a reference"
    )]
    UnsupportedEnumPayload { ty: Type, span: Span },

    #[error(
        "this impl of `{second}` overlaps the impl of `{first}`: an instance matches both and both supply the {what}, and there is no specialization to choose between them"
    )]
    OverlappingImpls {
        what: String,
        first: String,
        second: String,
        span: Span,
    },

    #[error(
        "enum '{name}' holds itself: a payload is stored inline, so an enum that contains itself, directly or through a struct, array, tuple or another enum, has no finite size"
    )]
    RecursiveEnum { name: String, span: Span },

    #[error(
        "struct '{name}' holds itself: a field is stored inline, so a struct that contains itself, directly or through another struct, array, tuple or enum, has no finite size; hold it behind a `Vec` instead"
    )]
    RecursiveStruct { name: String, span: Span },

    #[error(
        "cannot move a field out of '{ty}', which implements Drop: its destructor reads every field, so the field can only be borrowed or cloned"
    )]
    CannotMoveOutOfDrop { ty: Type, span: Span },

    #[error("enum '{enum_name}' has no variant '{variant}'")]
    UnknownEnumVariant {
        enum_name: String,
        variant: String,
        span: Span,
    },

    #[error("enum variant '{enum_name}::{variant}' is a {expected} variant: {hint}")]
    EnumVariantFormMismatch {
        enum_name: String,
        variant: String,
        expected: String,
        hint: String,
        span: Span,
    },

    #[error(
        "enum variant '{enum_name}::{variant}' takes {expected} field(s) but {found} were provided"
    )]
    EnumVariantArityMismatch {
        enum_name: String,
        variant: String,
        expected: usize,
        found: usize,
        span: Span,
    },

    #[error("enum variant '{enum_name}::{variant}' has no field '{field}'")]
    UnknownEnumField {
        enum_name: String,
        variant: String,
        field: String,
        span: Span,
    },

    #[error("missing field '{field}' for enum variant '{enum_name}::{variant}'")]
    MissingEnumField {
        enum_name: String,
        variant: String,
        field: String,
        span: Span,
    },

    #[error("field '{field}' is set more than once for enum variant '{enum_name}::{variant}'")]
    DuplicateEnumField {
        enum_name: String,
        variant: String,
        field: String,
        span: Span,
    },

    #[error("non-exhaustive match: {reason}; add the missing pattern(s) or a `_` wildcard arm")]
    NonExhaustiveMatch { reason: String, span: Span },

    #[error(
        "cannot match on a value of type {ty}: `match` supports enums, integers, `char`, `bool`, `string`, tuples, structs, arrays and borrowed slices"
    )]
    UnsupportedMatchScrutinee { ty: Type, span: Span },

    #[error(
        "this `match` never runs an arm: its scrutinee leaves before it produces a value; remove the `match` and keep the scrutinee"
    )]
    MatchOnDivergingValue { span: Span },

    #[error(
        "this expression leaves before it produces a value, and nothing here says what type the value would have; write it as a statement of its own"
    )]
    DivergingOperand { span: Span },

    #[error(
        "this pattern matches {pattern_ty} but the value being matched has type {scrutinee_ty}"
    )]
    PatternTypeMismatch {
        pattern_ty: String,
        scrutinee_ty: Type,
        span: Span,
    },

    #[error("match arms have incompatible types: expected {expected}, found {found}")]
    MatchArmTypeMismatch {
        expected: Type,
        found: Type,
        span: Span,
    },

    #[error("a range pattern requires an ordered scalar (integer or `char`)")]
    InvalidRangePattern { span: Span },

    #[error(
        "variant '{variant}' is written without its enum: qualify it as `Enum::{variant}` or import it with `import Enum::{{{variant}}}`"
    )]
    UnimportedVariantPattern { variant: String, span: Span },

    #[error(
        "enum variant '{enum_name}::{variant}' is a {expected} variant; its pattern must match that form"
    )]
    VariantPatternFormMismatch {
        enum_name: String,
        variant: String,
        expected: String,
        span: Span,
    },

    #[error(
        "'{name}' is not bound in every alternative of this `|` pattern: bind it in all of them"
    )]
    OrPatternBindingMissing { name: String, span: Span },

    #[error(
        "'{name}' has type {first} in one alternative of this `|` pattern and {other} in another: an arm's bindings have one type"
    )]
    OrPatternBindingType {
        name: String,
        first: Type,
        other: Type,
        span: Span,
    },

    #[error(
        "a pattern cannot test a {ty} value: bind it and compare in a guard (e.g. `Some(s) if s == ...`)"
    )]
    UntestableLiteralPattern { ty: Type, span: Span },

    #[error(
        "'{name} @' moves the whole value, so its pattern cannot bind a part of it as well: use `_` inside the pattern"
    )]
    AtPatternBindsOwner { name: String, span: Span },

    #[error(
        "closure parameter '{name}' needs a type: annotate it (`|{name}: T| ...`), or write the closure where a function type says what it takes, such as a typed binding `val f: (T) -> R = ...` or an argument to a function-typed parameter"
    )]
    ClosureParamNeedsType { name: String, span: Span },

    #[error(
        "a closure inside a `@kernel` body captures '{name}' of non-Copy type {ty}: a kernel closure runs in place over the thread's own values, which are all Copy"
    )]
    ClosureCapturesNonCopy { name: String, ty: Type, span: Span },

    #[error(
        "`.{method}` calls its function once per element, but this one gives a capture away, so it can run only once: pass a `.clone()` of the capture to the call, or borrow it"
    )]
    OnceFunctionPerElement { method: String, span: Span },

    #[error(
        "this function value stays in the call that made it (a `mut` function-typed parameter, or a closure over one): call it, lend it to a function-typed parameter or bind it, but it cannot be returned or stored"
    )]
    ScopeBoundClosureStored { span: Span },

    #[error(
        "a closure body that uses `return` needs a return type: write `|params| -> R {{ ... }}`, or give the closure a function type from its context; without one, the body's last expression is its result"
    )]
    ClosureBlockNeedsReturnType { span: Span },

    #[error(
        "a value of type {ty} cannot be interpolated into a string: interpolation renders integers, floats, `bool`, `char`, and `string`"
    )]
    UnformattableType { ty: Type, span: Span },

    #[error("a value of struct type '{name}' cannot be interpolated: {hint}")]
    UnrenderableStruct {
        name: String,
        hint: String,
        span: Span,
    },

    #[error("format specifier `{spec}` does not apply to a value of type {ty}: {hint}")]
    FormatSpecMismatch {
        spec: String,
        ty: Type,
        hint: String,
        span: Span,
    },

    #[error("format field width {width} exceeds the maximum of {max}")]
    FormatWidthTooLarge { width: u32, max: u32, span: Span },

    #[error("format precision {precision} exceeds the maximum of {max}")]
    FormatPrecisionTooLarge {
        precision: u32,
        max: u32,
        span: Span,
    },

    #[error(
        "{place} outlives {pool}, so storing a value of type '{ty}' there would leave the arena that the block releases at its closing brace; declare the binding inside the pool, or build the value outside it"
    )]
    PoolStoreEscapes {
        place: String,
        ty: Type,
        pool: String,
        span: Span,
    },

    #[error(
        "{callee} can store what it is given into {place}, which outlives {pool}; an argument that may hold memory from this block's arena, or an enclosing pool's, is refused, since that store could be left pointing into an arena released before {place} is. Build the value outside the pool, or move the call out of it"
    )]
    PoolValueRetainedByCallee {
        callee: String,
        place: String,
        pool: String,
        span: Span,
    },

    #[error(
        "'{keyword}' may carry only a number, `bool` or `char` out of {pool}: anything else may live in the block's arena, which is released on the way out"
    )]
    PoolControlFlowEscapes {
        keyword: String,
        pool: String,
        span: Span,
    },

    #[error(
        "'{type_name}' implements 'Drop' but not 'PoolAware', so a value of it{origin} may not be owned by {pool}; the arena is released in one store and cannot run a destructor per object. Implement 'PoolAware' for '{type_name}', or build the value outside the pool"
    )]
    PoolDropOnlyValue {
        type_name: String,
        /// Where the value came from, rendered into the message: `" returned by 'open'"`
        /// for a call, empty for a literal written in the block itself. The diagnostic
        /// names the constructing function when there is one.
        origin: String,
        pool: String,
        span: Span,
    },

    #[error(
        "`@grad` {form} is not supported yet; annotate a free function, or an instance method of a non-generic inherent `impl`, with `@grad` or `@grad(wrt: [...])`"
    )]
    GradFormUnsupported { form: String, span: Span },

    /// An `order:` naming no derivative the language has. A third would need an `S ++ S ++ S`
    /// buffer nothing reads yet.
    #[error(
        "`@grad` asks for {found}, a derivative order the language does not have; write `order: 1` or `order: 2`"
    )]
    GradOrderUnsupported { found: String, span: Span },

    #[error("`@no_grad` {problem}")]
    NoGradForm { problem: String, span: Span },

    #[error("`@checkpoint` {problem}")]
    CheckpointForm { problem: String, span: Span },

    #[error("`@gpu` {problem}")]
    GpuForm { problem: String, span: Span },

    #[error("`@kernel` {problem}")]
    KernelForm { problem: String, span: Span },

    #[error("`@test` {problem}")]
    TestForm { problem: String, span: Span },

    #[error("`@track_caller` {problem}")]
    TrackCallerForm { problem: String, span: Span },

    #[error("`@grad` function '{function}' {problem}")]
    GradSignature {
        function: String,
        problem: String,
        span: Span,
    },

    /// A `grad(...)` that wraps no direct call to a `@grad` function: the call is what it needs.
    #[error("`grad` {problem}")]
    GradCall { problem: String, span: Span },

    /// A method of the gradient slots tensors had before gradients were values.
    #[error("a tensor has no `.{method}()`: {remedy}")]
    SlotMethodRemoved {
        method: String,
        remedy: String,
        span: Span,
    },

    /// A method call whose named arguments do not bind to the method its receiver's type
    /// selects. The message names the naming rule the call breaks.
    #[error("{problem}")]
    NamedArgument { problem: String, span: Span },
}

impl TypeError {
    /// `what`, refused on the FP8 operand `operand` (a scalar or a tensor), naming the
    /// conversion that leads out: `as` for a scalar, `.cast` for a tensor.
    pub(crate) fn fp8_operation(what: String, operand: &Type, span: Span) -> Self {
        let remedy = match operand.referent() {
            Type::Tensor { .. } => "`.cast::<f32>()`",
            _ => "`as f32`",
        };
        Self::Fp8Operation {
            what,
            ty: operand.referent().clone(),
            remedy,
            span,
        }
    }

    /// The source span this error points at.
    ///
    /// Every variant carries one: the driver resolves it against the source file
    /// to render a line, a column and a caret, which is why the `Display` messages
    /// above carry no location of their own.
    pub fn span(&self) -> Span {
        match self {
            Self::Mismatch { span, .. }
            | Self::UndefinedVariable { span, .. }
            | Self::UndefinedFunction { span, .. }
            | Self::InvalidMainSignature { span, .. }
            | Self::FunctionUsedAsValue { span, .. }
            | Self::GenericParamShadowsBuiltin { span, .. }
            | Self::MethodGenericShadowsImpl { span, .. }
            | Self::BindingShadowsGenericParam { span, .. }
            | Self::GenericMethodInTraitImpl { span, .. }
            | Self::GenericParamNotInferable { span, .. }
            | Self::InstantiationTooDeep { span, .. }
            | Self::UnknownArrayLength { span, .. }
            | Self::ConstParamSizes { span, .. }
            | Self::ArrayLengthTooLarge { span, .. }
            | Self::TensorTooLarge { span, .. }
            | Self::UndeclaredLifetime { span, .. }
            | Self::ConstParamNotInteger { span, .. }
            | Self::ConstPredicateViolated { span, .. }
            | Self::TurbofishCountMismatch { span, .. }
            | Self::ToCheckedTargetNotInteger { span, .. }
            | Self::ParseTargetUnsupported { span, .. }
            | Self::ParseNeedsPrelude { span, .. }
            | Self::TurbofishKindMismatch { span, .. }
            | Self::GenericStructNeedsArgs { span, .. }
            | Self::GenericEnumNeedsArgs { span, .. }
            | Self::GenericEnumNotInferable { span, .. }
            | Self::GenericArgCountMismatch { span, .. }
            | Self::NotAGenericType { span, .. }
            | Self::LifetimeArgumentCount { span, .. }
            | Self::LifetimeArgumentsUndeclared { span, .. }
            | Self::VariableAlreadyDefined { span, .. }
            | Self::FunctionAlreadyDefined { span, .. }
            | Self::ArgumentCountMismatch { span, .. }
            | Self::InvalidOperator { span, .. }
            | Self::CopyDeriveNonCopyField { span, .. }
            | Self::UnknownDerive { span, .. }
            | Self::UnknownAttribute { span, .. }
            | Self::UnimplementedAttribute { span, .. }
            | Self::AttributeOnConst { span, .. }
            | Self::DuplicateDerive { span, .. }
            | Self::DuplicateOperatorImpl { span, .. }
            | Self::DeriveConflictsWithImpl { span, .. }
            | Self::DeriveFieldUnsupported { span, .. }
            | Self::DropTypeCannotBeCopy { span, .. }
            | Self::ImplMemberNamesVariant { span, .. }
            | Self::InvalidDropImpl { span, .. }
            | Self::UnknownTrait { span, .. }
            | Self::TraitAlreadyDefined { span, .. }
            | Self::DynTraitNotBehindReference { span, .. }
            | Self::SliceNotBehindReference { span, .. }
            | Self::NonScalarTensorElement { span, .. }
            | Self::TensorShapeRequired { span, .. }
            | Self::TensorExtentMismatch { span, .. }
            | Self::TensorRankMismatch { span, .. }
            | Self::TensorScalarNeedsConstructor { span, .. }
            | Self::TensorTypeNotInferable { span, .. }
            | Self::UnknownTensorConstructor { span, .. }
            | Self::TensorReadNeedsType { span }
            | Self::TensorWriteNeedsBorrow { span, .. }
            | Self::TensorElementNotArithmetic { span, .. }
            | Self::TensorMaskOperand { span, .. }
            | Self::TensorMaskCondition { span, .. }
            | Self::TensorSelectValue { span, .. }
            | Self::TensorBroadcastMismatch { span, .. }
            | Self::TensorMatMulMismatch { span, .. }
            | Self::TensorIndexRankMismatch { span, .. }
            | Self::TensorIndexOutOfBounds { span, .. }
            | Self::TensorSliceBoundNotConstant { span, .. }
            | Self::TensorSliceStepNotConstant { span, .. }
            | Self::RangeStepNotPositive { span, .. }
            | Self::TensorSliceOutOfRange { span, .. }
            | Self::TensorIndexOnNonTensor { span, .. }
            | Self::AssignToTensorSlice { span }
            | Self::AssignToNewtypeInner { span, .. }
            | Self::UnknownTensorDimension { span, .. }
            | Self::UnknownShapeParam { span, .. }
            | Self::SizeParamKind { span, .. }
            | Self::ShapeSplicedTwice { span, .. }
            | Self::TensorSpliceRank { span, .. }
            | Self::ShapeParamAsValue { span, .. }
            | Self::TensorShapeParamConflict { span, .. }
            | Self::DuplicateTensorAxisName { span, .. }
            | Self::TensorAxisNameMismatch { span, .. }
            | Self::TensorLiteralSymbolicExtent { span, .. }
            | Self::TensorTransposeRank { span, .. }
            | Self::TensorShapeArgNotLiteral { span, .. }
            | Self::TensorReshapeExtentNotConstant { span, .. }
            | Self::TensorReshapeRepeatedInference { span, .. }
            | Self::TensorReshapeElementCount { span, .. }
            | Self::TensorReshapeIndivisible { span, .. }
            | Self::UnknownTensorAxisName { span, .. }
            | Self::TensorAxisOutOfRange { span, .. }
            | Self::TensorAxisRepeated { span, .. }
            | Self::TensorPermuteRank { span, .. }
            | Self::TensorFlattenNotAdjacent { span, .. }
            | Self::TensorFlattenNoAxes { span, .. }
            | Self::TensorDynamicExtent { span, .. }
            | Self::DynamicNameNotAllowed { span, .. }
            | Self::DynamicNameUnbound { span, .. }
            | Self::DynamicNameConflict { span, .. }
            | Self::TensorDynamicAxisMismatch { span, .. }
            | Self::TensorDimsCount { span, .. }
            | Self::TensorDimsWithoutOpenAxis { span, .. }
            | Self::TensorCtorBoundNameInferred { span, .. }
            | Self::TensorAsShapeBorrowed { span, .. }
            | Self::TensorAsShapeRank { span, .. }
            | Self::TensorAsShapeEntry { span, .. }
            | Self::TensorShapeCastSymbolicExtent { span, .. }
            | Self::TensorReduceElementType { span, .. }
            | Self::TensorReduceEmpty { span, .. }
            | Self::TensorSortElementType { span, .. }
            | Self::TensorKeepNotConstant { span, .. }
            | Self::TensorArgReduceNeedsAxis { span, .. }
            | Self::TensorIndexAxisTooLong { span, .. }
            | Self::TensorCastUnsupported { span, .. }
            | Self::TensorItemRank { span, .. }
            | Self::TensorSortRankZero { span, .. }
            | Self::TensorSortEmpty { span, .. }
            | Self::TensorSortArgNotConstant { span, .. }
            | Self::TensorTopKOutOfRange { span, .. }
            | Self::TensorTopKZero { span, .. }
            | Self::TensorJoinInvalid { span, .. }
            | Self::TensorJoinArgNotConstant { span, .. }
            | Self::TensorSplitOutOfRange { span, .. }
            | Self::TensorGatherInvalid { span, .. }
            | Self::TensorApplyNotCallable { span, .. }
            | Self::TensorApplyArity { span, .. }
            | Self::TensorApplyParamType { span, .. }
            | Self::TensorApplyResultElement { span, .. }
            | Self::TensorZipShapeMismatch { span, .. }
            | Self::TensorZipOperandNotTensor { span, .. }
            | Self::TensorReduceAccumulator { span, .. }
            | Self::EinsumSubscriptNotLiteral { span, .. }
            | Self::EinsumMalformedSubscripts { span, .. }
            | Self::EinsumOperandCount { span, .. }
            | Self::EinsumOperandNotTensor { span, .. }
            | Self::EinsumOperandRank { span, .. }
            | Self::EinsumElementMismatch { span, .. }
            | Self::EinsumElementType { span, .. }
            | Self::EinsumExtentConflict { span, .. }
            | Self::EinsumOutputLetterUnbound { span, .. }
            | Self::EinsumOutputLetterRepeated { span, .. }
            | Self::EinsumEllipsisMismatch { span, .. }
            | Self::TensorConstructorNotApplicable { span, .. }
            | Self::TraitNotObjectSafe { span, .. }
            | Self::ImplTraitNotAllowedHere { span, .. }
            | Self::ImplReturnNotInferable { span, .. }
            | Self::ImplReturnDoesNotImplement { span, .. }
            | Self::MissingTraitMethod { span, .. }
            | Self::NotATraitMethod { span, .. }
            | Self::TraitMethodSignatureMismatch { span, .. }
            | Self::TraitBoundNotSatisfied { span, .. }
            | Self::InvalidBinaryOperator { span, .. }
            | Self::MissingPartialEqImpl { span, .. }
            | Self::AssociatedTypeMismatch { span, .. }
            | Self::UnboundAssociatedType { span, .. }
            | Self::SelfOutsideImpl { span }
            | Self::UnknownAssociatedType { span, .. }
            | Self::MissingAssociatedType { span, .. }
            | Self::UnconstrainedAssociatedType { span, .. }
            | Self::UnboundDynAssociatedType { span, .. }
            | Self::AssociatedTypeBoundMismatch { span, .. }
            | Self::NumericFamilyImpl { span, .. }
            | Self::MissingSupertraitImpl { span, .. }
            | Self::SupertraitCycle { span, .. }
            | Self::ReturnTypeMismatch { span, .. }
            | Self::MissingReturn { span, .. }
            | Self::UnknownTypeName { span, .. }
            | Self::NotCallable { span, .. }
            | Self::ComposeParamUntyped { span }
            | Self::InstanceNotAValue { span }
            | Self::UninitializedVariable { span, .. }
            | Self::VoidBinding { span, .. }
            | Self::AssignToImmutable { span, .. }
            | Self::AssignToConst { span, .. }
            | Self::IntegerLiteralOutOfRange { span, .. }
            | Self::FloatLiteralOutOfRange { span, .. }
            | Self::Fp8Operation { span, .. }
            | Self::NegativeLiteralForUnsignedType { span, .. }
            | Self::BreakOutsideLoop { span, .. }
            | Self::ContinueOutsideLoop { span, .. }
            | Self::UndefinedLabel { span, .. }
            | Self::BreakValueInUnitLoop { span, .. }
            | Self::InvalidForRangeType { span, .. }
            | Self::ReservedNameSeparator { span, .. }
            | Self::StructAlreadyDefined { span, .. }
            | Self::UnknownStruct { span, .. }
            | Self::UnknownField { span, .. }
            | Self::PrivateField { span, .. }
            | Self::MissingStructField { span, .. }
            | Self::DuplicateStructField { span, .. }
            | Self::AssignToImmutableField { span, .. }
            | Self::MethodNotFound { span, .. }
            | Self::UnknownPathType { span, .. }
            | Self::UnknownAssociatedFunction { span, .. }
            | Self::ConstAlreadyDefined { span, .. }
            | Self::CyclicConst { span, .. }
            | Self::InvalidConstExpr { span, .. }
            | Self::ConstHasNoValue { span, .. }
            | Self::ComparisonChain { span, .. }
            | Self::NullCoalesceOnNonFallible { span, .. }
            | Self::TryOnNonFallible { span, .. }
            | Self::TryOutsideFallibleFunction { span, .. }
            | Self::ValElseMustDiverge { span, .. }
            | Self::ValElseBindingOnOption { span, .. }
            | Self::UseOfMovedValue { span, .. }
            | Self::MovedInLoopBody { span, .. }
            | Self::MovedInMatchGuard { span, .. }
            | Self::CannotMoveOutOfBorrow { span, .. }
            | Self::CannotMoveOutOfCollection { span, .. }
            | Self::CannotBorrowValue { span, .. }
            | Self::TemporaryBorrowEscapes { span }
            | Self::CannotBorrowMutably { span, .. }
            | Self::CannotDereference { span, .. }
            | Self::CannotAssignThroughRef { span, .. }
            | Self::AssignThroughSharedBorrow { span, .. }
            | Self::AssignToTemporary { span }
            | Self::CannotMutablyBorrowWhileBorrowed { span, .. }
            | Self::CannotBorrowWhileMutablyBorrowed { span, .. }
            | Self::CannotUseWhileMutablyBorrowed { span, .. }
            | Self::MutFunctionThroughSharedBorrow { span, .. }
            | Self::CannotMoveWhileBorrowed { span, .. }
            | Self::CannotAssignWhileBorrowed { span, .. }
            | Self::ReturnsReferenceToLocal { span, .. }
            | Self::BorrowOutlivesPlace { span, .. }
            | Self::ClosureParamOutlivesCall { span, .. }
            | Self::BorrowLeavesScope { span, .. }
            | Self::StoresReferenceToLocal { span, .. }
            | Self::ReturnsBorrowOfUnnamedLifetime { span, .. }
            | Self::StoresBorrowOfUnnamedLifetime { span, .. }
            | Self::RangeNotAllowed { span, .. }
            | Self::RevOnNonRange { span }
            | Self::StepOnNonRange { span }
            | Self::SliceExpectsRange { span, .. }
            | Self::NotIndexable { span, .. }
            | Self::NotIterable { span, .. }
            | Self::TensorLoopRankZero { span, .. }
            | Self::BorrowedIterableHead { span, .. }
            | Self::PairHeadOverNonPair { span, .. }
            | Self::LoopAdapterNotCallable { span, .. }
            | Self::LoopAdapterInput { span, .. }
            | Self::LoopAdapterOutput { span, .. }
            | Self::CollectionTypeNotInferable { span, .. }
            | Self::InvalidCollectionElement { span, .. }
            | Self::InvalidCollectionKey { span, .. }
            | Self::InvalidCopyImpl { span, .. }
            | Self::IndexNotInteger { span, .. }
            | Self::ArrayLengthMismatch { span, .. }
            | Self::NotATuple { span, .. }
            | Self::TupleIndexOutOfBounds { span, .. }
            | Self::CannotInferEmptyArray { span, .. }
            | Self::ArrayPatternLengthMismatch { span, .. }
            | Self::EnumAlreadyDefined { span, .. }
            | Self::NewtypeAlreadyDefined { span, .. }
            | Self::CyclicNewtype { span, .. }
            | Self::UnsupportedEnumPayload { span, .. }
            | Self::RecursiveEnum { span, .. }
            | Self::RecursiveStruct { span, .. }
            | Self::CannotMoveOutOfDrop { span, .. }
            | Self::OverlappingImpls { span, .. }
            | Self::GradFormUnsupported { span, .. }
            | Self::GradOrderUnsupported { span, .. }
            | Self::NoGradForm { span, .. }
            | Self::CheckpointForm { span, .. }
            | Self::GpuForm { span, .. }
            | Self::KernelForm { span, .. }
            | Self::NamedArgument { span, .. }
            | Self::TestForm { span, .. }
            | Self::TrackCallerForm { span, .. }
            | Self::GradSignature { span, .. }
            | Self::GradCall { span, .. }
            | Self::SlotMethodRemoved { span, .. }
            | Self::UnknownEnumVariant { span, .. }
            | Self::EnumVariantFormMismatch { span, .. }
            | Self::EnumVariantArityMismatch { span, .. }
            | Self::UnknownEnumField { span, .. }
            | Self::MissingEnumField { span, .. }
            | Self::DuplicateEnumField { span, .. }
            | Self::NonExhaustiveMatch { span, .. }
            | Self::UnsupportedMatchScrutinee { span, .. }
            | Self::MatchOnDivergingValue { span }
            | Self::DivergingOperand { span }
            | Self::PatternTypeMismatch { span, .. }
            | Self::MatchArmTypeMismatch { span, .. }
            | Self::InvalidRangePattern { span, .. }
            | Self::UnimportedVariantPattern { span, .. }
            | Self::VariantPatternFormMismatch { span, .. }
            | Self::OrPatternBindingMissing { span, .. }
            | Self::OrPatternBindingType { span, .. }
            | Self::AtPatternBindsOwner { span, .. }
            | Self::UntestableLiteralPattern { span, .. }
            | Self::ClosureParamNeedsType { span, .. }
            | Self::ClosureCapturesNonCopy { span, .. }
            | Self::OnceFunctionPerElement { span, .. }
            | Self::ScopeBoundClosureStored { span }
            | Self::ClosureBlockNeedsReturnType { span, .. }
            | Self::UnformattableType { span, .. }
            | Self::UnrenderableStruct { span, .. }
            | Self::FormatSpecMismatch { span, .. }
            | Self::FormatWidthTooLarge { span, .. }
            | Self::FormatPrecisionTooLarge { span, .. }
            | Self::PoolStoreEscapes { span, .. }
            | Self::PoolValueRetainedByCallee { span, .. }
            | Self::PoolControlFlowEscapes { span, .. }
            | Self::PoolDropOnlyValue { span, .. } => *span,
        }
    }
}
