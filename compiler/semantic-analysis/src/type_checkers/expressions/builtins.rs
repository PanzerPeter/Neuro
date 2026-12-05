// Intrinsic methods on builtin (non-struct) receivers, and the divergent panic family.
//
// Reached from the `check_expr` dispatch in this module's `mod.rs`. Every file
// here adds methods to the same `impl TypeChecker` block.

use super::{CLONE_METHOD, TypeChecker};
use crate::errors::TypeError;
use crate::type_checkers::backward::{
    BACKWARD_METHOD, GRAD_METHOD, HESSIAN_METHOD, ZERO_GRAD_METHOD,
};
use crate::type_checkers::tensor_apply::is_apply_method;
use crate::type_checkers::tensor_gather::GATHER_METHOD;
use crate::type_checkers::tensor_join::SPLIT_AT_METHOD;
use crate::type_checkers::tensor_masks::{SELECT_METHOD, is_mask_reduction};
use crate::type_checkers::tensor_reduce::is_reduce_method;
use crate::type_checkers::tensor_shape::{
    AS_SHAPE_METHOD, FLATTEN_METHOD, RESHAPE_METHOD, TRANSPOSE_METHOD, is_shape_method,
};
use crate::type_checkers::tensor_sort::is_sort_method;
use crate::type_checkers::tensors::DEVICE_TYPE_NAME;
use crate::types::{ArrayLen, CollectionKind, Type};
use ast_types::{Expr, GenericArg};
use shared_types::Span;

/// The borrowing sub-range intrinsics. Both hand back a view into the receiver's
/// storage, so both register a borrow of it.
pub(crate) const SLICE_METHOD: &str = "slice";
pub(crate) const CHAR_SLICE_METHOD: &str = "char_slice";

/// The codepoint iterator `string.chars()` hands out, declared in the prelude.
pub(crate) const CHARS_STRUCT: &str = "Chars";
/// `string.chars()`: the method that produces one.
pub(crate) const CHARS_METHOD: &str = "chars";
/// `string.lines()` and `string.split(sep)`, and the prelude iterators they hand out.
pub(crate) const LINES_METHOD: &str = "lines";
pub(crate) const SPLIT_METHOD: &str = "split";
const LINES_STRUCT: &str = "Lines";
const SPLIT_STRUCT: &str = "Split";
/// The prelude-private decode intrinsic `Chars::next` steps with: the Unicode scalar
/// whose UTF-8 encoding begins at a byte offset.
pub(crate) const CHAR_AT_METHOD: &str = "__char_at";

/// The consuming device transfer `tensor.to(device)`.
pub(crate) const TENSOR_TO_METHOD: &str = "to";

/// `tensor.detach()`, the value-level gradient fence.
const DETACH_METHOD: &str = "detach";

/// `tensor.item()`, the read of a rank-0 tensor's one element.
const ITEM_METHOD: &str = "item";

/// `tensor.flat(i)`, the read of an element by its row-major position.
const FLAT_METHOD: &str = "flat";

/// `float.to_checked::<T>()`, the float-to-integer conversion that reports a value `T`
/// cannot hold instead of saturating it.
pub(super) const TO_CHECKED_METHOD: &str = "to_checked";

/// `string.parse::<T>()`, which reads the text as a value of `T`.
pub(super) const PARSE_METHOD: &str = "parse";

/// `tensor.cast::<U>()`, the element conversion `as` performs on a scalar.
pub(super) const CAST_METHOD: &str = "cast";

/// The prelude types `.parse` answers with, and the variants the backend builds.
const RESULT_ENUM: &str = "Result";
const RESULT_VARIANTS: [&str; 2] = ["Ok", "Err"];
const PARSE_ERROR_ENUM: &str = "ParseError";
const PARSE_ERROR_VARIANTS: [&str; 3] = ["Empty", "Invalid", "OutOfRange"];

/// The NaN test: `bool` on a float scalar, a mask on a float tensor.
const IS_NAN_METHOD: &str = "is_nan";

/// The elementwise math methods with arguments: `.pow`'s exponent and `.clamp`'s bounds.
const POW_METHOD: &str = "pow";
const CLAMP_METHOD: &str = "clamp";

/// Whether `method` names an elementwise math method, on a float scalar or a float tensor.
fn is_math_method(method: &str) -> bool {
    matches!(
        method,
        "exp" | "log" | "sqrt" | "tanh" | "sin" | "cos" | "erf" | "abs" | POW_METHOD | CLAMP_METHOD
    )
}

/// Whether `.t()` on `tensor` swaps two axes its shape writes: the last two entries are axes,
/// not a splice, so the swap is the same at every rank the splice takes.
fn swaps_written_axes(tensor: &Type) -> bool {
    let Type::Tensor { shape, .. } = tensor else {
        return false;
    };
    shape.len() >= 2
        && shape[shape.len() - 2..]
            .iter()
            .all(|axis| !matches!(axis.extent, ArrayLen::Splice(_)))
}

/// The methods an FP8 tensor has: what needs no arithmetic on its elements (moving, reading
/// one, a shape cast, `.to`) and the `.cast` out of the format.
fn fp8_tensor_method(method: &str) -> bool {
    is_shape_method(method)
        || matches!(
            method,
            CAST_METHOD
                | TENSOR_TO_METHOD
                | CLONE_METHOD
                | DETACH_METHOD
                | ITEM_METHOD
                | FLAT_METHOD
                | AS_SHAPE_METHOD
        )
}

impl TypeChecker {
    /// `Unknown` once `method` is refused on an FP8 receiver: a scalar has no method, a
    /// tensor only [`fp8_tensor_method`]. The arguments are still checked, for their own
    /// errors.
    fn refuse_fp8_method(
        &mut self,
        recv: &Type,
        method: &str,
        args: &[Expr],
        call_span: Span,
    ) -> Option<Type> {
        let fp8 = recv.fp8_operand()?;
        if fp8 != recv.referent() && fp8_tensor_method(method) {
            return None;
        }
        for arg in args {
            self.check_expr(arg, None);
        }
        self.record_error(TypeError::fp8_operation(
            format!("`.{method}()`"),
            recv,
            call_span,
        ));
        Some(Type::Unknown)
    }

    /// Resolve a compiler-known intrinsic method on a builtin (non-struct) receiver.
    ///
    /// Returns `Some(return_type)` when `method` names an intrinsic for `recv` (recording
    /// an arity diagnostic when the argument count is wrong) and `None` when no such
    /// intrinsic exists, so the caller falls through to the standard `MethodNotFound` error.
    ///
    /// `object` is the receiver expression, needed by the borrowing intrinsics: a
    /// `.slice(range)` result points into the receiver's storage, so the receiver has to
    /// be a place and the borrow it hands out has to be registered against that place.
    /// `type_args` is the call's turbofish, which `.to_checked::<T>()` and `.parse::<T>()`
    /// read.
    pub(super) fn resolve_builtin_method(
        &mut self,
        recv: &Type,
        object: &Expr,
        method: &str,
        type_args: &[GenericArg],
        args: &[Expr],
        call_span: Span,
    ) -> Option<Type> {
        // Every method below that counts or picks axes needs a rank, and a spliced shape
        // has none until it is instantiated. What is valid at every rank goes on to its
        // own check: a reshape or a whole flatten only counts elements, a `.t()` whose
        // last two entries are axes swaps those two at every rank, a traversal
        // keeps the shape it walks, and a reduction or a sort finds its axis among the
        // written ones.
        let rank_free = method == RESHAPE_METHOD
            || (method == FLATTEN_METHOD && args.is_empty())
            || (method == TRANSPOSE_METHOD && swaps_written_axes(recv.referent()))
            || is_reduce_method(method)
            || is_apply_method(method)
            || is_sort_method(method);
        if let Type::Tensor { shape, .. } = recv.referent()
            && !rank_free
            && (is_shape_method(method)
                || is_apply_method(method)
                || is_sort_method(method)
                || method == ITEM_METHOD)
        {
            let (shape, referent) = (shape.clone(), recv.referent().clone());
            if self.reject_splice(&shape, &format!("`.{method}`"), &referent, call_span) {
                return Some(Type::Unknown);
            }
        }
        if let Some(refused) = self.refuse_fp8_method(recv, method, args, call_span) {
            return Some(refused);
        }
        // String methods auto-deref through an immutable borrow `&string`, so the
        // referent drives the string match below.
        match (recv.referent(), method) {
            // O(1) byte length read from the string fat pointer's stored `len`.
            (Type::String, "len") => {
                if !args.is_empty() {
                    self.record_error(TypeError::ArgumentCountMismatch {
                        expected: 0,
                        found: args.len(),
                        span: call_span,
                    });
                }
                Some(Type::U64)
            }
            // Explicit deep copy of an owned string. Takes no arguments and yields a
            // fresh `string`. The canonical opt-out of move-by-default for non-`Copy` types.
            (Type::String, "clone") => {
                if !args.is_empty() {
                    self.record_error(TypeError::ArgumentCountMismatch {
                        expected: 0,
                        found: args.len(),
                        span: call_span,
                    });
                }
                Some(Type::String)
            }
            // Borrowed sub-slice. Takes a single range argument `a..b` / `a..=b`
            // and yields a `&string` view into the receiver's UTF-8 data (zero copy).
            // `.slice` indexes bytes, `.char_slice` codepoints; the two differ only in
            // how the backend turns the range into byte offsets, so they share a check.
            (Type::String, "slice" | "char_slice") => {
                let slice_ty = Type::Reference {
                    inner: Box::new(Type::String),
                    mutable: false,
                };
                Some(self.check_slice_call(object, slice_ty, args, call_span))
            }
            // Borrowed sub-slice of a contiguous sequence: `&[T]` over the receiver's
            // own storage, zero copy. The three receivers share one check because they
            // share one result: only the backend cares that an array's length is a
            // constant, a `Vec`'s a header field, and a slice's already in hand.
            (Type::Array { element, .. }, "slice") | (Type::Slice(element), "slice") => {
                let slice_ty = Type::Reference {
                    inner: Box::new(Type::Slice(element.clone())),
                    mutable: false,
                };
                Some(self.check_slice_call(object, slice_ty, args, call_span))
            }
            (
                Type::Collection {
                    kind: CollectionKind::Vec,
                    args: params,
                },
                "slice",
            ) => {
                let element = params.first().cloned().unwrap_or(Type::Unknown);
                let slice_ty = Type::Reference {
                    inner: Box::new(Type::Slice(Box::new(element))),
                    mutable: false,
                };
                Some(self.check_slice_call(object, slice_ty, args, call_span))
            }
            // `slice.len()` reads the length word of the `(ptr, len)` fat pointer, so
            // it is O(1) exactly as it is on the array or `Vec` behind it.
            (Type::Slice(_), "len") => {
                if !args.is_empty() {
                    self.record_error(TypeError::ArgumentCountMismatch {
                        expected: 0,
                        found: args.len(),
                        span: call_span,
                    });
                }
                Some(Type::U64)
            }
            // Text to number. Reads the receiver and keeps nothing of it, so it registers
            // no borrow.
            (Type::String, PARSE_METHOD) => Some(self.check_parse(type_args, args, call_span)),
            // Array length, the compile-time `N` of `[T; N]`. Auto-derefs through
            // a borrow of an array (`&[T; N]`). Takes no arguments and yields `u64`.
            // `.chars()`: the codepoint iterator. Nullary, and a borrow rather
            // than a move: the iterator holds a view into the receiver's UTF-8 bytes, so
            // it registers the same transient borrow `.slice` does.
            (Type::String, CHARS_METHOD) => {
                if !args.is_empty() {
                    self.record_error(TypeError::ArgumentCountMismatch {
                        expected: 0,
                        found: args.len(),
                        span: call_span,
                    });
                }
                Some(self.chars_iterator(object, call_span))
            }
            // `.lines()` and `.split(sep)`: iterators over `&string` pieces of the
            // receiver, borrowing it as `.chars()` does. The separator is a `&string`, so
            // a literal passes as it is, and the iterator holds its borrow too.
            (Type::String, LINES_METHOD) => {
                self.check_call_args(args, &[], call_span);
                Some(self.text_iterator(object, LINES_STRUCT, call_span))
            }
            (Type::String, SPLIT_METHOD) => {
                let separator = Type::Reference {
                    inner: Box::new(Type::String),
                    mutable: false,
                };
                self.check_call_args(args, &[separator], call_span);
                Some(self.text_iterator(object, SPLIT_STRUCT, call_span))
            }
            // The decode step `Chars::next` is written against. Private to the prelude:
            // the language specifies no byte-indexed access to a string, and this is the
            // one place inside the compiler's own source that needs it.
            (Type::String, CHAR_AT_METHOD) if self.in_prelude() => {
                self.check_char_at_arg(args, call_span);
                Some(Type::Char)
            }
            (Type::Array { .. }, "len") => {
                if !args.is_empty() {
                    self.record_error(TypeError::ArgumentCountMismatch {
                        expected: 0,
                        found: args.len(),
                        span: call_span,
                    });
                }
                Some(Type::U64)
            }
            // IEEE-754 NaN test. Nullary, yields `bool`. Matched on `recv` (not the
            // referent) like the integer intrinsics below: reading a scalar through `&T`
            // needs the deref operator.
            (_, IS_NAN_METHOD) if self.is_floating(recv) => {
                if !args.is_empty() {
                    self.record_error(TypeError::ArgumentCountMismatch {
                        expected: 0,
                        found: args.len(),
                        span: call_span,
                    });
                }
                Some(Type::Bool)
            }
            // `MIN.abs()` does not fit the type, so it is an integer overflow like `-MIN`.
            // Unsigned integers have no `.abs()`: it would be the identity.
            (_, "abs") if recv.is_signed_int() => {
                if !args.is_empty() {
                    self.record_error(TypeError::ArgumentCountMismatch {
                        expected: 0,
                        found: args.len(),
                        span: call_span,
                    });
                }
                Some(recv.clone())
            }
            // Wrapping/saturating arithmetic and the right-shift method.
            // Each takes one same-typed argument and returns the receiver's integer type.
            // Matched on `recv` (not the referent): integer intrinsics require a value
            // receiver, since reading a scalar through `&T` needs the deref operator.
            (
                _,
                "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "saturating_add"
                | "saturating_sub" | "saturating_mul" | "shr",
            ) if self.is_integral(recv) => {
                self.check_unary_int_intrinsic_arg(recv, args, call_span);
                Some(recv.clone())
            }
            // Checked float-to-integer conversion: `None` where `as` would saturate or map
            // NaN to zero. Value receiver only, like `is_nan`.
            (_, TO_CHECKED_METHOD) if self.is_floating(recv) => {
                Some(self.check_to_checked(type_args, args, call_span))
            }
            // Overflow-reporting arithmetic. Same argument contract as the intrinsics
            // above, but the result is `Option<T>` over the receiver's type: `None` is
            // the overflow answer, so the caller must deconstruct before using the value.
            (_, "checked_add" | "checked_sub" | "checked_mul") if self.is_integral(recv) => {
                self.check_unary_int_intrinsic_arg(recv, args, call_span);
                Some(self.option_of(recv.clone(), call_span))
            }
            // A tensor owns its buffer and is not `Copy`, so `.clone()` is the explicit
            // deep-copy path out of move-by-default: the opt-out the use-after-move
            // diagnostic already points at. Auto-derefs `&Tensor<T, S>`: copying through
            // a borrow is how a shared weight is duplicated without moving it out of
            // whatever owns it.
            (Type::Tensor { .. }, CLONE_METHOD) => {
                if !args.is_empty() {
                    self.record_error(TypeError::ArgumentCountMismatch {
                        expected: 0,
                        found: args.len(),
                        span: call_span,
                    });
                }
                Some(recv.referent().clone())
            }
            // The gradient slot. `.backward()` pairs with the `@grad` call its receiver came
            // from and ends that call's borrows; `.grad()` and `.hessian()` borrow the
            // receiver's derivatives; `.zero_grad()` releases both, so it needs the receiver
            // exclusively.
            (Type::Tensor { .. }, BACKWARD_METHOD) => {
                Some(self.check_backward(object, args, call_span))
            }
            (Type::Tensor { .. }, GRAD_METHOD) => {
                Some(self.check_grad_read(recv, object, args, call_span))
            }
            (Type::Tensor { .. }, HESSIAN_METHOD) => {
                Some(self.check_hessian_read(recv, object, args, call_span))
            }
            (Type::Tensor { .. }, ZERO_GRAD_METHOD) => {
                Some(self.check_zero_grad(recv, object, args, call_span))
            }
            // `.to(device)` CONSUMES the tensor: it hands back a tensor whose buffer lives
            // on the requested device and releases the source one, so the receiver is
            // moved rather than borrowed. Matched on `recv` rather than the referent
            // because a borrow cannot be consumed: `(&t).to(...)` falls through to
            // `MethodNotFound` instead of quietly moving out of someone else's tensor.
            // The four shape-manipulation methods. An owned receiver is CONSUMED, its one
            // buffer moving into the differently shaped result; a borrow is read, as an
            // operator reads one, and the result is a fresh tensor. Their arguments are
            // read as syntax, never as values, because a `.permute` axis may be a
            // dimension name that no value scope declares.
            (_, AS_SHAPE_METHOD) if matches!(recv.referent(), Type::Tensor { .. }) => {
                Some(self.check_as_shape(object, recv, type_args, args, call_span))
            }
            (Type::Tensor { .. }, m) if is_shape_method(m) => {
                Some(self.check_tensor_shape_method(recv, object, m, args, call_span))
            }
            // The four reductions READ the receiver: they produce a scalar or allocate a
            // fresh, smaller tensor, and leave the buffer they summarised alone. So they
            // match on the referent, which accepts `&Tensor<T, S>` too, and record no
            // move: `w.mean()` must not consume a weight.
            (Type::Tensor { element, shape }, m) if is_reduce_method(m) => {
                let (element, shape) = (element.clone(), shape.clone());
                Some(self.check_tensor_reduce(&element, &shape, m, args, call_span))
            }
            // The mask methods. A reduction of a mask reads it as any reduction does;
            // `.select` takes its operands as an operator does.
            (Type::Tensor { element, .. }, m)
                if **element == Type::Bool && is_mask_reduction(m) =>
            {
                Some(self.check_mask_reduction(m, args, call_span))
            }
            (Type::Tensor { element, shape }, SELECT_METHOD) if **element == Type::Bool => {
                let shape = shape.clone();
                Some(self.check_mask_select((object, recv, &shape), args, call_span))
            }
            // `.is_nan()` on a float tensor is its mask of NaN elements, a fresh tensor read
            // from the receiver as elementwise math reads one.
            (Type::Tensor { element, shape }, IS_NAN_METHOD) if self.is_floating(element) => {
                let shape = shape.clone();
                self.check_call_args(args, &[], call_span);
                Some(Type::Tensor {
                    element: Box::new(Type::Bool),
                    shape,
                })
            }
            // Elementwise math reads the receiver for the same reason a reduction does: the
            // result is a fresh buffer of the receiver's shape, so `&Tensor<T, S>` is
            // accepted and nothing is moved.
            (Type::Tensor { element, shape }, m)
                if is_math_method(m) && self.is_floating(element) =>
            {
                let element = element.clone();
                let referent = recv.referent().clone();
                self.check_math_args(&element, m, args, call_span);
                Some(referent)
            }
            // On a scalar, a value receiver only, as with `is_nan`.
            (_, m) if is_math_method(m) && self.is_floating(recv) => {
                self.check_math_args(recv, m, args, call_span);
                Some(recv.clone())
            }
            // The functional traversals read the receiver for the same reason the
            // reductions do: `.map` and `.zip` allocate their own result and `.reduce`
            // allocates nothing, so `&Tensor<T, S>` is an acceptable receiver and no move
            // is recorded. Unlike a reduction's axis, every argument here is a value.
            (Type::Tensor { element, shape }, m) if is_apply_method(m) => {
                let (element, shape) = (element.clone(), shape.clone());
                Some(self.check_tensor_apply(&element, &shape, m, object, args, call_span))
            }
            // The order-based selections read the receiver for the same reason the
            // reductions do: each allocates its own result and leaves the buffer it
            // ordered alone, so `&Tensor<T, S>` is an acceptable receiver and no move is
            // recorded. `scores.topk(k: 5)` must not consume `scores`.
            (Type::Tensor { element, shape }, m) if is_sort_method(m) => {
                let (element, shape) = (element.clone(), shape.clone());
                Some(self.check_tensor_sort(&element, &shape, m, args, call_span))
            }
            // `.split_at` takes its receiver as a shape cast does: an owned one is consumed
            // and a borrowed one read.
            (Type::Tensor { .. }, SPLIT_AT_METHOD) => {
                Some(self.check_split_at(recv, object, args, call_span))
            }
            // `.gather` reads its receiver and its indices, as a join reads its parts.
            (Type::Tensor { .. }, GATHER_METHOD) => Some(self.check_gather(recv, args, call_span)),
            (Type::Tensor { .. }, TENSOR_TO_METHOD) if !matches!(recv, Type::Reference { .. }) => {
                // A transfer allocates the destination buffer, so it needs the size the
                // same way `.clone()` does.
                self.check_call_args(args, &[Type::Enum(DEVICE_TYPE_NAME.to_string())], call_span);
                self.record_move(object);
                Some(recv.clone())
            }
            // `.item()` is the rank-0 index the surface cannot spell as `t[]`. It reads the
            // receiver as an index does, so `&Tensor<T, []>` is accepted and nothing moves.
            (Type::Tensor { element, shape }, ITEM_METHOD) => {
                let (element, rank) = ((**element).clone(), shape.len());
                self.check_call_args(args, &[], call_span);
                if rank != 0 {
                    self.record_error(TypeError::TensorItemRank {
                        rank,
                        span: call_span,
                    });
                }
                Some(element)
            }
            // `.flat(i)` reads the element at row-major position `i` whatever the rank, and
            // borrows like an index. The position is turned into one per axis by the
            // extents, so they have to be known.
            (Type::Tensor { element, .. }, FLAT_METHOD) => {
                let element = (**element).clone();
                self.check_call_args(args, &[Type::U64], call_span);
                Some(element)
            }
            // `.cast::<U>()` takes its receiver as a shape cast does: an owned one is consumed
            // and a borrowed one read.
            (Type::Tensor { element, shape }, CAST_METHOD) => {
                let (element, shape) = ((**element).clone(), shape.clone());
                if !matches!(recv, Type::Reference { .. }) {
                    self.record_move(object);
                }
                let converted = self.check_tensor_cast(&element, type_args, args, call_span);
                Some(converted.map_or(Type::Unknown, |target| Type::Tensor {
                    element: Box::new(target),
                    shape,
                }))
            }
            // `.detach()` takes its receiver as a shape cast does: an owned buffer is handed
            // on with empty derivative slots rather than shared, because two tensors owning
            // one buffer would release it twice, and a borrow is read into a fresh one.
            (Type::Tensor { .. }, DETACH_METHOD) => {
                self.check_call_args(args, &[], call_span);
                if !matches!(recv, Type::Reference { .. }) {
                    self.record_move(object);
                }
                Some(recv.referent().clone())
            }
            _ => None,
        }
    }

    /// `.pow` takes its exponent and `.clamp` its two bounds as scalars of `element`; every
    /// other math method takes nothing.
    fn check_math_args(&mut self, element: &Type, method: &str, args: &[Expr], call_span: Span) {
        let bounds = [element.clone(), element.clone()];
        let params = match method {
            POW_METHOD => &bounds[..1],
            CLAMP_METHOD => &bounds[..],
            _ => &[],
        };
        self.check_call_args(args, params, call_span);
    }

    /// The `Chars` iterator type `.chars()` yields, with the receiver's borrow recorded.
    pub(crate) fn chars_iterator(&mut self, object: &Expr, call_span: Span) -> Type {
        self.text_iterator(object, CHARS_STRUCT, call_span)
    }

    /// The prelude iterator `name` over a string (`Chars`, `Lines` or `Split`), with
    /// the receiver's borrow recorded.
    ///
    /// The type is the standard library's, so a program checked without it has no
    /// iterator to hand out and gets the same unknown-type diagnostic any other missing
    /// library declaration produces.
    fn text_iterator(&mut self, object: &Expr, name: &str, call_span: Span) -> Type {
        self.register_slice_borrow(object, call_span);
        if !self.is_declared_struct(name) {
            self.record_error(TypeError::UnknownTypeName {
                name: name.to_string(),
                span: call_span,
            });
            return Type::Unknown;
        }
        Type::Struct(name.to_string())
    }

    /// Validate `__char_at`'s single byte-offset argument.
    fn check_char_at_arg(&mut self, args: &[Expr], call_span: Span) {
        if args.len() != 1 {
            self.record_error(TypeError::ArgumentCountMismatch {
                expected: 1,
                found: args.len(),
                span: call_span,
            });
            return;
        }
        if let Some(arg_ty) = self.check_expr(&args[0], Some(&Type::U64))
            && !arg_ty.is_compatible_with(&Type::U64)
        {
            self.record_error(TypeError::Mismatch {
                expected: Type::U64,
                found: arg_ty,
                span: args[0].span(),
            });
        }
    }

    /// Validate the single argument of an integer intrinsic (`wrapping_*`, `saturating_*`,
    /// `.shr`): exactly one argument whose type matches the receiver's integer type. Records
    /// an arity or mismatch diagnostic on violation; the call's result type is unaffected.
    pub(super) fn check_unary_int_intrinsic_arg(
        &mut self,
        recv: &Type,
        args: &[Expr],
        call_span: Span,
    ) {
        if args.len() != 1 {
            self.record_error(TypeError::ArgumentCountMismatch {
                expected: 1,
                found: args.len(),
                span: call_span,
            });
            return;
        }

        if let Some(arg_ty) = self.check_expr(&args[0], Some(recv))
            && !arg_ty.is_compatible_with(recv)
        {
            self.record_error(TypeError::Mismatch {
                expected: recv.clone(),
                found: arg_ty,
                span: args[0].span(),
            });
        }
    }

    /// Type-check a `.slice(range)` / `.char_slice(range)` call: the receiver must be a
    /// borrowable place, and the single argument an `a..b` / `a..=b` range over integer
    /// bounds. `slice_ty` is the borrowed view the receiver yields, which the caller has
    /// already derived from the receiver type. On any violation a diagnostic is recorded
    /// and `slice_ty` is still returned so checking continues with the documented type.
    fn check_slice_call(
        &mut self,
        object: &Expr,
        slice_ty: Type,
        args: &[Expr],
        call_span: Span,
    ) -> Type {
        self.register_slice_borrow(object, call_span);
        self.check_slice_range_arg(slice_ty, args, call_span)
    }

    /// Register the shared borrow a `.slice(range)` call takes of its receiver.
    ///
    /// The returned view points into the receiver's storage, so it is a borrow in every
    /// sense the checker already models: it conflicts with a live `&mut`, and a `val`
    /// initializer promotes it to a persistent borrow that keeps the receiver frozen for
    /// as long as the slice binding lives.
    pub(crate) fn register_slice_borrow(&mut self, object: &Expr, call_span: Span) {
        let Some(place) = Self::slice_borrow_root(object) else {
            return;
        };
        let path = Self::borrow_path(Self::slice_borrow_base(object));
        if let Some((_, exclusive)) = self.symbols.borrow_counts_at(&place, &path)
            && exclusive > 0
        {
            self.record_error(TypeError::CannotBorrowWhileMutablyBorrowed {
                name: place.clone(),
                span: call_span,
            });
        }
        self.symbols.add_transient_borrow_at(&place, &path, false);
    }

    /// The binding a `.slice` receiver ultimately borrows from, seen through a chain of
    /// slice calls: `s.slice(a..b).slice(c..d)` borrows `s`, since every view in the
    /// chain points into the same buffer.
    ///
    /// `None` for a receiver rooted in a temporary (a call result, a literal). Such a
    /// view is sound for the rest of the frame the temporary lives in, and the borrow
    /// tracker's rule throughout is to record only borrows it can name rather than
    /// guess at the ones it cannot.
    pub(crate) fn slice_borrow_root(expr: &Expr) -> Option<String> {
        Self::place_root_name(Self::slice_borrow_base(expr))
    }

    /// The place a chain of `.slice` calls views, `s.a` in `s.a.slice(r).slice(q)`: what
    /// the borrow counts against. Anything else is its own base.
    pub(crate) fn slice_borrow_base(expr: &Expr) -> &Expr {
        match expr {
            Expr::Paren(inner, _) => Self::slice_borrow_base(inner),
            Expr::Call { func, .. } => match func.as_ref() {
                Expr::FieldAccess { object, field, .. }
                    if field.name == SLICE_METHOD || field.name == CHAR_SLICE_METHOD =>
                {
                    Self::slice_borrow_base(object)
                }
                _ => expr,
            },
            other => other,
        }
    }

    /// Validate the single range argument shared by every `.slice`-family intrinsic:
    /// exactly one `a..b` / `a..=b` argument whose bounds are integers.
    fn check_slice_range_arg(&mut self, slice_ty: Type, args: &[Expr], call_span: Span) -> Type {
        if args.len() != 1 {
            self.record_error(TypeError::ArgumentCountMismatch {
                expected: 1,
                found: args.len(),
                span: call_span,
            });
            return slice_ty;
        }

        let Expr::Range { start, end, .. } = &args[0] else {
            self.record_error(TypeError::SliceExpectsRange {
                span: args[0].span(),
            });
            return slice_ty;
        };

        for bound in [start.as_ref(), end.as_ref()] {
            if let Some(bound_ty) = self.check_expr(bound, Some(&Type::U64))
                && !matches!(bound_ty, Type::Unknown)
                && !bound_ty.is_integer()
            {
                self.record_error(TypeError::Mismatch {
                    expected: Type::U64,
                    found: bound_ty,
                    span: bound.span(),
                });
            }
        }

        slice_ty
    }

    /// Type-check a call to a compiler-known panic-family builtin:
    /// `panic(msg: string)`, `assert(cond: bool)`, or `unreachable()`.
    ///
    /// Returns `Some(ty)` when `func_name` names a builtin (recording an arity or
    /// argument-type diagnostic on violation) and `None` otherwise, so the caller falls
    /// through to ordinary function resolution. The result type is `Type::Unknown`: these
    /// builtins **diverge** (they abort and never return), so the call must satisfy any
    /// context: a unit statement, a non-`void` tail return (`func f() -> i32 { panic(..) }`),
    /// or a value binding. `Type::Unknown` is the type system's "compatible with everything"
    /// type, which is exactly the divergent (`never`) contract until a dedicated `!` type lands.
    pub(super) fn resolve_panic_builtin(
        &mut self,
        func_name: &str,
        args: &[Expr],
        span: Span,
    ) -> Option<Type> {
        // Each builtin's single fixed parameter type, or `None` for the nullary `unreachable`.
        let expected_param = match func_name {
            "panic" => Some(Type::String),
            "assert" => Some(Type::Bool),
            "unreachable" => None,
            _ => return None,
        };

        let expected_arity = if expected_param.is_some() { 1 } else { 0 };
        if args.len() != expected_arity {
            self.record_error(TypeError::ArgumentCountMismatch {
                expected: expected_arity,
                found: args.len(),
                span,
            });
            return Some(Type::Unknown);
        }

        if let (Some(expected), Some(arg)) = (expected_param, args.first())
            && let Some(arg_ty) = self.check_expr(arg, Some(&expected))
            && !arg_ty.is_compatible_with(&expected)
        {
            self.record_error(TypeError::Mismatch {
                expected,
                found: arg_ty,
                span: arg.span(),
            });
        }

        Some(Type::Unknown)
    }

    /// Type-check a call to a compiler-known standard-output builtin:
    /// `print(text: string)` or `println(text: string)`.
    ///
    /// Returns `Some(Type::Void)` when `func_name` names one (recording an arity or
    /// argument-type diagnostic on violation) and `None` otherwise, so the caller falls
    /// through to ordinary function resolution. Unlike the panic family these **return**,
    /// so the result is the real unit type rather than the divergent `Type::Unknown`.
    ///
    /// The argument may be an owned `string` or an immutable `&string` slice: both are
    /// the same `{ ptr, len }` pair, and `.slice(range)` yields the latter. It is read,
    /// not consumed, so no move is recorded and the caller may keep using the value.
    pub(super) fn resolve_io_builtin(
        &mut self,
        func_name: &str,
        args: &[Expr],
        span: Span,
    ) -> Option<Type> {
        if !matches!(func_name, "print" | "println") {
            return None;
        }

        if args.len() != 1 {
            self.record_error(TypeError::ArgumentCountMismatch {
                expected: 1,
                found: args.len(),
                span,
            });
            return Some(Type::Void);
        }

        if let Some(arg_ty) = self.check_expr(&args[0], Some(&Type::String)) {
            // A `&mut string` is a pointer to the fat pointer, not the fat pointer
            // itself, so it is rejected here rather than peeled with the shared borrows.
            let accepted = match &arg_ty {
                Type::Unknown => true,
                Type::Reference { inner, mutable } => !*mutable && matches!(**inner, Type::String),
                other => matches!(other, Type::String),
            };
            if !accepted {
                self.record_error(TypeError::Mismatch {
                    expected: Type::String,
                    found: arg_ty,
                    span: args[0].span(),
                });
            }
        }

        Some(Type::Void)
    }

    /// Enforce the rules for the receiver of a `&mut self` method call, which
    /// borrows the receiver mutably for the call's duration.
    ///
    /// A receiver reached through a `&mut T` borrow is already write-capable and
    /// passes; a `&T` receiver cannot yield write access, so it is rejected. An
    /// owned receiver must root in a `mut` binding: mutating `o.inner` needs `o`
    /// itself mutable. A receiver with no place root (a call or literal temporary)
    /// is not assignable, so it is rejected like any `&mut` of a value. The call takes a
    /// transient exclusive borrow of the receiver's place and checks it against every
    /// overlapping borrow (matching `&place` borrows); it clears at statement end.
    pub(crate) fn check_mut_self_receiver(
        &mut self,
        object: &Expr,
        obj_ty: &Type,
        span: shared_types::Span,
    ) {
        if let Type::Reference { mutable, .. } = obj_ty {
            if !mutable {
                let name = Self::place_root_name(object).unwrap_or_else(|| "value".to_string());
                self.record_error(TypeError::CannotBorrowMutably { name, span });
            } else if let Some(name) = Self::place_root_name(object) {
                self.refuse_frozen_reborrow(&name, &Self::borrow_path(object), span);
            }
            return;
        }

        let Some(name) = Self::place_root_name(object) else {
            self.record_error(TypeError::CannotBorrowValue { span });
            return;
        };
        self.mut_receivers.push(name.clone());
        let Some(info) = self.symbols.lookup(&name) else {
            return;
        };
        // A sub-place reached through a reference is as writable as that reference,
        // whatever its root binding was declared: the rule `p.c.n += 1` already follows.
        let writable = self
            .nearest_reference(object, obj_ty)
            .unwrap_or(info.mutable);
        if !writable {
            self.record_error(TypeError::CannotBorrowMutably {
                name: name.clone(),
                span,
            });
            return;
        }
        // The call borrows the receiver's place exclusively, so `b.v.push(x)` is refused
        // while anything borrows `b` or `b.v`, and not while only `b.n` is borrowed.
        let path = Self::borrow_path(object);
        if let Some((shared, exclusive)) = self.symbols.borrow_counts_at(&name, &path)
            && (shared > 0 || exclusive > 0)
        {
            self.record_error(TypeError::CannotMutablyBorrowWhileBorrowed {
                name: name.clone(),
                span,
            });
        }
        self.symbols.add_transient_borrow_at(&name, &path, true);
    }

    /// Type `.to_checked::<T>()`: exactly one turbofish type, an integer or a `T: Integer`,
    /// and no value arguments. Yields `Option<T>`, or `Unknown` once an error is recorded.
    fn check_to_checked(&mut self, type_args: &[GenericArg], args: &[Expr], span: Span) -> Type {
        let Some(target) = self.nullary_turbofish_target(TO_CHECKED_METHOD, type_args, args, span)
        else {
            return Type::Unknown;
        };
        if !self.is_integral(&target) {
            if !matches!(target, Type::Unknown) {
                self.record_error(TypeError::ToCheckedTargetNotInteger { ty: target, span });
            }
            return Type::Unknown;
        }
        self.option_of(target, span)
    }

    /// The element type `.cast::<U>()` converts `element` to: `U`, when `as` converts every
    /// value of `element` to it. `None` once an error is recorded, which types the call as
    /// unknown.
    ///
    /// A type parameter bounded by `Numeric` converts to and from every number at each
    /// instance, so it is admitted where a concrete pair is checked against `as` itself.
    fn check_tensor_cast(
        &mut self,
        element: &Type,
        type_args: &[GenericArg],
        args: &[Expr],
        span: Span,
    ) -> Option<Type> {
        let target = self.nullary_turbofish_target(CAST_METHOD, type_args, args, span)?;
        if matches!(target, Type::Unknown) || matches!(element, Type::Unknown) {
            return None;
        }
        let converts = match (element, &target) {
            (Type::Bool, to) => self.is_integral(to),
            (Type::Generic(_), _) | (_, Type::Generic(_)) => {
                self.is_arithmetic(element) && self.is_arithmetic(&target)
            }
            (from, to) => (self.is_arithmetic(to) || to.is_fp8()) && to.is_valid_cast(from),
        };
        if !converts {
            self.record_error(TypeError::TensorCastUnsupported {
                from: element.clone(),
                to: target,
                span,
            });
            return None;
        }
        Some(target)
    }

    /// `string.parse::<T>()`: nullary, `T` an integer, a float, `bool` or a type parameter
    /// bounded by `Numeric`, and the result
    /// `Result<T, ParseError>`. The backend builds that value by variant name, so a program
    /// checked without the standard library's `Result` or `ParseError` is told here.
    fn check_parse(&mut self, type_args: &[GenericArg], args: &[Expr], span: Span) -> Type {
        let Some(target) = self.nullary_turbofish_target(PARSE_METHOD, type_args, args, span)
        else {
            return Type::Unknown;
        };
        let parsable = self.is_arithmetic(&target) || target.is_bool();
        if !parsable {
            if !matches!(target, Type::Unknown) {
                self.record_error(TypeError::ParseTargetUnsupported { ty: target, span });
            }
            return Type::Unknown;
        }
        let result_is_the_prelude_s = self.generic_enums.get(RESULT_ENUM).is_some_and(|def| {
            def.generics.len() == 2
                && RESULT_VARIANTS
                    .iter()
                    .all(|name| def.variants.iter().any(|v| v.name.name == *name))
        });
        let error_is_the_prelude_s = PARSE_ERROR_VARIANTS.iter().all(|name| {
            self.lookup_enum_variant(PARSE_ERROR_ENUM, name)
                .is_some_and(|variant| variant.fields.is_empty())
        });
        let missing = match (result_is_the_prelude_s, error_is_the_prelude_s) {
            (false, _) => RESULT_ENUM,
            (true, false) => PARSE_ERROR_ENUM,
            (true, true) => {
                let error = Type::Enum(PARSE_ERROR_ENUM.to_string());
                return self.instantiate_generic(RESULT_ENUM, &[target, error], span);
            }
        };
        self.record_error(TypeError::ParseNeedsPrelude {
            name: missing.to_string(),
            span,
        });
        Type::Unknown
    }

    /// The one type argument of a nullary conversion method, recording a diagnostic for a
    /// call with arguments and answering `None` when the turbofish gives no usable type.
    fn nullary_turbofish_target(
        &mut self,
        method: &str,
        type_args: &[GenericArg],
        args: &[Expr],
        span: Span,
    ) -> Option<Type> {
        if !args.is_empty() {
            self.record_error(TypeError::ArgumentCountMismatch {
                expected: 0,
                found: args.len(),
                span,
            });
        }
        match type_args {
            [GenericArg::Type(ty)] => self.resolve_type(ty),
            [GenericArg::Const { .. }] => {
                self.record_error(TypeError::TurbofishKindMismatch {
                    param: "T".to_string(),
                    expected: "type".to_string(),
                    span,
                });
                None
            }
            _ => {
                self.record_error(TypeError::TurbofishCountMismatch {
                    name: method.to_string(),
                    expected: 1,
                    found: type_args.len(),
                    span,
                });
                None
            }
        }
    }
}
