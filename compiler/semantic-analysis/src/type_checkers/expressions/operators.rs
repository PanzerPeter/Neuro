// Binary and unary operators and the `as` cast.
//
// Reached from the `check_expr` dispatch in this module's `mod.rs`. Every file
// here adds methods to the same `impl TypeChecker` block.

use super::TypeChecker;
use crate::errors::TypeError;
use crate::type_checkers::OperatorMethod;
use crate::type_checkers::collections::OPTION_ENUM;
use crate::type_checkers::derivable::COMPARABLE_TRAIT;
use crate::type_checkers::literals::{float_suffix_to_type, suffix_to_type};
use crate::type_checkers::operator_traits::{
    OperatorForm, binary_operator_trait, unary_operator_trait,
};
use crate::type_checkers::statements::temporary_borrow_position;
use crate::type_checkers::val_else::expr_diverges;
use crate::types::Type;
use crate::warnings::{Warning, WarningCode};
use ast_types::{BinaryOp, Expr, UnaryOp};
use shared_types::{Literal, Span};

/// The `Result<T, E>` half of the fallible pair `??` unwraps. Like `Option`, it comes
/// from the prelude rather than the compiler; `??` recognizes it by name.
pub(super) const RESULT_ENUM: &str = "Result";

/// The variant of `Option` that carries a value, the one `??` unwraps.
const OPTION_SUCCESS_VARIANT: &str = "Some";

/// The variant of `Result` that carries a value. `Err`'s payload is discarded by `??`.
const RESULT_SUCCESS_VARIANT: &str = "Ok";

/// A fallible value's resolved shape: which prelude enum it is, which monomorphized
/// instance, and what its success variant carries.
pub(super) struct FallibleKind {
    pub(super) instance: String,
    pub(super) base: String,
    pub(super) payload: Type,
}

impl TypeChecker {
    pub(super) fn check_binary_expr(
        &mut self,
        left: &Expr,
        op: &BinaryOp,
        right: &Expr,
        span: &Span,
        expected: Option<&Type>,
    ) -> Option<Type> {
        // `??` is the one binary operator whose operands are not symmetric: the right
        // side is typed by the left's *payload*, not by the left itself. Handled before
        // the shared operand check below, which would type `fallback` as an Option.
        if matches!(op, BinaryOp::NullCoalesce) {
            return self.check_null_coalesce(left, right, span, expected);
        }

        if op.is_comparison()
            && let Expr::Binary { op: inner_op, .. } = left
            && inner_op.is_comparison()
        {
            self.record_error(TypeError::ComparisonChain { span: *span });
            return Some(Type::Unknown);
        }

        // Check both operands even if one fails, for better error reporting.
        // Left is checked bare to get its natural type, then right uses it
        // as the expected type for symmetric inference. A tensor on the left expects the
        // right to be its ELEMENT instead, so `matrix * 2.0` types its literal as
        // the scalar being broadcast rather than as the default `f64`.
        //
        // Arithmetic built from literals alone has no type of its own, so it takes the
        // numeric type its context expects, exactly as a lone literal does: in
        // `val d: u8 = 200 + 50` both literals are `u8`.
        let left_expectation = self.scalar_broadcast_expectation(right).or_else(|| {
            expected
                .filter(|ty| ty.is_integer() || ty.is_float() || ty.is_half_float())
                .filter(|_| keeps_operand_type(*op) && is_literal_arithmetic(left))
                .cloned()
        });
        // A borrowed operand is read through: `x + 1` with `x: &i32` is `i32` arithmetic,
        // and `x` stays borrowed. Applied before anything compares the two types, so the
        // literal rules below see the referent.
        let errors_before_left = self.errors.len();
        let mut left_ty = self
            .check_expr(left, left_expectation.as_ref())
            .unwrap_or(Type::Unknown)
            .auto_deref();
        let left_was_clean = self.errors.len() == errors_before_left;
        // Operator-trait dispatch on a user type: the operator is the impl's method call,
        // decided by the left operand alone, so the right one is typed by the method's
        // parameter. Checked before the tensor and built-in paths, which take neither.
        let mut methods = self.binary_operator_methods(&left_ty, *op);
        if methods.len() > 1 {
            return Some(
                self.check_overloaded_operator(left, &left_ty, *op, right, methods, *span),
            );
        }
        if let Some(method) = methods.pop() {
            return Some(self.check_operator_call(left, &left_ty, *op, right, method, *span));
        }
        // A type parameter takes an arithmetic or bitwise operator from a bound naming its
        // trait, as the call `left.op(right)` with `Rhs` its default, the parameter itself.
        // Each instance lowers to its own type's operator.
        if let Some(trait_name) = binary_operator_trait(*op, OperatorForm::Value)
            && let Some(result) = self.bound_operator_result(&left_ty, trait_name, *span)
        {
            if !self.is_type_copy(&left_ty) {
                self.record_consumed_receiver(left, &left_ty, *span);
            }
            self.check_call_args(std::slice::from_ref(right), &[left_ty], *span);
            return Some(result);
        }
        let right_expectation =
            Self::tensor_element_expectation(&left_ty).unwrap_or_else(|| left_ty.clone());
        let right_ty = self
            .check_expr(right, Some(&right_expectation))
            .unwrap_or(Type::Unknown)
            .auto_deref();
        // The lookahead above sees a tensor on the right only when it is a binding.
        // Anywhere else (`0.5 * make()`), a bare literal on the left took its default
        // type before the tensor was known; it is the scalar broadcast all the same, so
        // it is re-typed as the element now. Only an unsuffixed literal qualifies,
        // because re-checking one has no effect beyond its type.
        // A scalar on the right is the same case: `0.5 * x` with `x: f32` means what
        // `x * 0.5` means, so the literal takes the other operand's type of its own kind.
        if left_expectation.is_none() && left_was_clean && is_bare_literal(left) {
            let retyped = Self::tensor_element_expectation(&right_ty).or_else(|| {
                literal_follows_right_operand(*op, &left_ty, &right_ty).then(|| right_ty.clone())
            });
            if let Some(target) = retyped {
                left_ty = self
                    .check_expr(left, Some(&target))
                    .unwrap_or(Type::Unknown);
            }
        }

        // If either operand is Unknown (error), propagate Unknown
        if matches!(left_ty, Type::Unknown) || matches!(right_ty, Type::Unknown) {
            return Some(Type::Unknown);
        }

        // FP8 has `==` and `!=` and no other operator; a tensor of it has `@` as well,
        // which the tensor path below owns.
        let tensor_operand = matches!(left_ty.referent(), Type::Tensor { .. })
            || matches!(right_ty.referent(), Type::Tensor { .. });
        if let Some(fp8) = [&left_ty, &right_ty]
            .into_iter()
            .find(|ty| ty.fp8_operand().is_some())
            && !(tensor_operand && matches!(op, BinaryOp::MatMul))
            && (tensor_operand || !matches!(op, BinaryOp::Equal | BinaryOp::NotEqual))
        {
            self.record_error(TypeError::fp8_operation(format!("`{op}`"), fp8, *span));
            return Some(Type::Unknown);
        }

        // A tensor operand takes the element-wise rule with its broadcast shape
        // join, on either side of the operator. Checked before the built-in numeric path
        // below, which reads a tensor as a non-numeric operand and rejects it.
        if matches!(left_ty.referent(), Type::Tensor { .. })
            || matches!(right_ty.referent(), Type::Tensor { .. })
        {
            return Some(self.check_tensor_binary(left, &left_ty, *op, right, &right_ty, *span));
        }

        match op {
            // Arithmetic operators: require numeric types, return same type
            BinaryOp::Add
            | BinaryOp::Subtract
            | BinaryOp::Multiply
            | BinaryOp::Divide
            | BinaryOp::Modulo => {
                // String concatenation: `+` joins two strings into a new
                // owned, immutable `string`. A `&string` slice participates too, so
                // a single string reference is peeled exactly as equality does. The
                // other arithmetic operators have no string meaning. Checked before
                // the numeric path, which would reject a non-numeric operand.
                let left_cat = left_ty.peel_string_ref();
                let right_cat = right_ty.peel_string_ref();
                if matches!(left_cat, Type::String) || matches!(right_cat, Type::String) {
                    if matches!(op, BinaryOp::Add)
                        && matches!(left_cat, Type::String)
                        && matches!(right_cat, Type::String)
                    {
                        return Some(Type::String);
                    }
                    self.record_error(TypeError::InvalidBinaryOperator {
                        op: op.to_string(),
                        left: left_ty.clone(),
                        right: right_ty.clone(),
                        span: *span,
                    });
                    return Some(Type::Unknown);
                }

                let has_op = if matches!(op, BinaryOp::Modulo) {
                    self.is_integral(&left_ty) || left_ty.is_numeric() || left_ty.is_half_float()
                } else {
                    self.is_arithmetic(&left_ty)
                };
                if !has_op {
                    self.record_error(TypeError::InvalidBinaryOperator {
                        op: op.to_string(),
                        left: left_ty.clone(),
                        right: right_ty.clone(),
                        span: *span,
                    });
                    return Some(Type::Unknown);
                }

                if !left_ty.is_compatible_with(&right_ty) {
                    self.record_error(TypeError::Mismatch {
                        expected: left_ty.clone(),
                        found: right_ty,
                        span: *span,
                    });
                    return Some(Type::Unknown);
                }

                Some(left_ty)
            }

            // Comparison operators: require compatible types, return bool.
            // `&string` is a borrowed string slice, so an owned `string`
            // and a `&string` slice compare equal byte-wise in any combination.
            BinaryOp::Equal | BinaryOp::NotEqual => {
                let left_cmp = left_ty.peel_string_ref();
                let right_cmp = right_ty.peel_string_ref();
                if !left_cmp.is_compatible_with(&right_cmp) {
                    self.record_error(TypeError::Mismatch {
                        expected: left_ty,
                        found: right_ty,
                        span: *span,
                    });
                    return Some(Type::Unknown);
                }
                // Equality is built in for the scalars and for `string`; every other
                // operand needs a `PartialEq` impl, and the dispatch above has already
                // taken that path when one exists. Two operands of the same aggregate
                // type are compatible, so without this rejection the operator reaches
                // codegen, which asks the aggregate for its integer variant and aborts.
                if !self.has_builtin_equality(&left_cmp) && !self.has_derived_equality(&left_cmp) {
                    match left_ty.referent() {
                        Type::Struct(name) => self.record_error(TypeError::MissingPartialEqImpl {
                            type_name: name.clone(),
                            op: op.to_string(),
                            span: *span,
                        }),
                        _ => self.record_error(TypeError::InvalidBinaryOperator {
                            op: op.to_string(),
                            left: left_ty.clone(),
                            right: right_ty,
                            span: *span,
                        }),
                    }
                    return Some(Type::Unknown);
                }
                Some(Type::Bool)
            }

            // Ordering operators: require numeric, `char` or string operands (this gives
            // `char` and `string` built-in total orders), return bool.
            BinaryOp::Less | BinaryOp::Greater | BinaryOp::LessEqual | BinaryOp::GreaterEqual => {
                if !left_ty.is_compatible_with(&right_ty) {
                    self.record_error(TypeError::Mismatch {
                        expected: left_ty,
                        found: right_ty,
                        span: *span,
                    });
                    return Some(Type::Unknown);
                }

                // A type parameter is ordered by its bound; a generic body is checked once
                // as a template, and each instance's real operator is found at lowering.
                let ordered_param = matches!(left_ty.referent(), Type::Generic(_))
                    && self.satisfies_bound(left_ty.referent(), COMPARABLE_TRAIT);
                let text = matches!(left_ty.referent(), Type::String);
                if !self.is_arithmetic(&left_ty) && !left_ty.is_char() && !text && !ordered_param {
                    self.record_error(TypeError::InvalidBinaryOperator {
                        op: op.to_string(),
                        left: left_ty.clone(),
                        right: right_ty.clone(),
                        span: *span,
                    });
                    return Some(Type::Unknown);
                }

                Some(Type::Bool)
            }

            // Bitwise operators: require integer types, return same type
            BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor | BinaryOp::Shl => {
                if !self.is_integral(&left_ty) {
                    self.record_error(TypeError::InvalidBinaryOperator {
                        op: op.to_string(),
                        left: left_ty.clone(),
                        right: right_ty.clone(),
                        span: *span,
                    });
                    return Some(Type::Unknown);
                }

                if !left_ty.is_compatible_with(&right_ty) {
                    self.record_error(TypeError::Mismatch {
                        expected: left_ty.clone(),
                        found: right_ty,
                        span: *span,
                    });
                    return Some(Type::Unknown);
                }

                Some(left_ty)
            }

            // `@` is defined on tensors only, and the tensor rule above has already taken
            // every operand pair carrying one. A scalar pair here is an error, not a
            // product.
            BinaryOp::MatMul => {
                self.record_error(TypeError::InvalidBinaryOperator {
                    op: op.to_string(),
                    left: left_ty,
                    right: right_ty,
                    span: *span,
                });
                Some(Type::Unknown)
            }

            // Handled by the guard clause at the top of this function.
            BinaryOp::NullCoalesce => Some(Type::Unknown),

            // Logical operators: require bool types, return bool
            BinaryOp::And | BinaryOp::Or => {
                let mut has_error = false;

                if !left_ty.is_bool() {
                    self.record_error(TypeError::InvalidBinaryOperator {
                        op: op.to_string(),
                        left: left_ty,
                        right: right_ty.clone(),
                        span: *span,
                    });
                    has_error = true;
                }

                if !right_ty.is_bool() {
                    self.record_error(TypeError::InvalidBinaryOperator {
                        op: op.to_string(),
                        left: Type::Bool,
                        right: right_ty,
                        span: *span,
                    });
                    has_error = true;
                }

                if has_error {
                    Some(Type::Unknown)
                } else {
                    Some(Type::Bool)
                }
            }
        }
    }

    /// Check `left OP right` as the call `left.op(right)`.
    ///
    /// The left operand is the receiver, handed over before the right one is read, so
    /// `a + a` on a non-`Copy` type is a use after move. The right operand is the call's
    /// argument, except under a comparison: the operator reads it, so it may be written
    /// bare or borrowed and the call borrows it either way.
    fn check_operator_call(
        &mut self,
        left: &Expr,
        left_ty: &Type,
        op: BinaryOp,
        right: &Expr,
        method: OperatorMethod,
        span: Span,
    ) -> Type {
        if self.consuming_self_methods.contains(&method.mangled) {
            self.record_consumed_receiver(left, left_ty, span);
        }
        let Some(rhs) = method.rhs else {
            return method.result;
        };
        if !op.is_comparison() {
            self.check_call_args(std::slice::from_ref(right), &[rhs], span);
            return method.result;
        }
        let expected = rhs.referent();
        let right_ty = self
            .check_expr(right, Some(expected))
            .unwrap_or(Type::Unknown)
            .auto_deref();
        if !matches!(right_ty, Type::Unknown) && !right_ty.referent().is_compatible_with(expected) {
            self.record_error(TypeError::InvalidBinaryOperator {
                op: op.to_string(),
                left: left_ty.clone(),
                right: right_ty,
                span,
            });
            return Type::Unknown;
        }
        method.result
    }

    /// Check `left OP right` where the left operand's type implements the operator's trait
    /// more than once, through the impl the right operand selects.
    fn check_overloaded_operator(
        &mut self,
        left: &Expr,
        left_ty: &Type,
        op: BinaryOp,
        right: &Expr,
        methods: Vec<OperatorMethod>,
        span: Span,
    ) -> Type {
        let (right_ty, method) = self.select_operator_method(op.is_comparison(), right, methods);
        let Some(method) = method else {
            if !matches!(right_ty, Type::Unknown) {
                self.record_error(TypeError::InvalidBinaryOperator {
                    op: op.to_string(),
                    left: left_ty.clone(),
                    right: right_ty,
                    span,
                });
            }
            return Type::Unknown;
        };
        if self.consuming_self_methods.contains(&method.mangled) {
            self.record_consumed_receiver(left, left_ty, span);
        }
        method.result
    }

    /// Pick, from a type's impls of one operator trait, the one whose `Rhs` the right
    /// operand `right` is, and pass the operand to it. The operand is typed on its
    /// own first; a comparison matches on the referent, as it reads either form. A bare
    /// literal has no type of its own yet, so it takes the first impl whose `Rhs` is a
    /// number of its kind. Answers the operand's type and the method, `None` when no impl
    /// takes it (nothing is reported here).
    pub(crate) fn select_operator_method(
        &mut self,
        compare: bool,
        right: &Expr,
        mut methods: Vec<OperatorMethod>,
    ) -> (Type, Option<OperatorMethod>) {
        // The right operand is the picked method's argument, so it may borrow a temporary
        // as a call argument does.
        self.temporary_borrow_slot = temporary_borrow_position(right);
        let mut right_ty = self.check_expr(right, None).unwrap_or(Type::Unknown);
        self.temporary_borrow_slot = None;
        if matches!(right_ty, Type::Unknown) {
            return (right_ty, None);
        }
        let fits = |checker: &Self, rhs: &Type, found: &Type| {
            if compare {
                found.referent().is_compatible_with(rhs.referent())
            } else {
                checker.assignable(found, rhs)
            }
        };
        let mut chosen = methods
            .iter()
            .position(|m| m.rhs.as_ref().is_some_and(|rhs| fits(self, rhs, &right_ty)));
        if chosen.is_none() && is_bare_literal(right) {
            let kind = |ty: &Type| (ty.is_integer(), ty.is_float() || ty.is_half_float());
            let literal_kind = kind(&right_ty);
            chosen = methods.iter().position(|m| {
                m.rhs
                    .as_ref()
                    .is_some_and(|rhs| kind(rhs.referent()) == literal_kind)
            });
            if let Some(rhs) = chosen.and_then(|i| methods[i].rhs.clone()) {
                right_ty = self
                    .check_expr(right, Some(rhs.referent()))
                    .unwrap_or(Type::Unknown);
            }
        }
        let method = chosen.map(|i| methods.swap_remove(i));
        if !compare && let Some(rhs) = method.as_ref().and_then(|m| m.rhs.as_ref()) {
            let mut lent = Vec::new();
            self.pass_argument(right, rhs, &mut lent);
            let lends = self.lend_arguments(lent);
            self.end_lends(lends);
        }
        (right_ty, method)
    }

    /// Whether `==` / `!=` on `ty` are the field-wise comparison `@derive(PartialEq)`
    /// generates. A borrow compares its referent: the operator has no meaning on the
    /// reference itself, and requiring `*r` at each operand would be noise.
    fn has_derived_equality(&self, ty: &Type) -> bool {
        match ty.referent() {
            Type::Struct(name) => self.struct_is_partial_eq(name),
            Type::Newtype(_) => self.is_derived_comparable(ty),
            _ => false,
        }
    }

    /// Whether `==` / `!=` are defined on `ty` without a `PartialEq` impl.
    ///
    /// The scalars the backend compares with a single instruction, `string` (compared
    /// byte-wise), and a newtype forwarding one of those. A generic parameter answers
    /// `true`: a generic body is checked once as a template, so the operand's real type
    /// is only known at the instantiation, which lowering checks instead.
    fn has_builtin_equality(&self, ty: &Type) -> bool {
        match ty {
            // Cycles are rejected when the newtype is registered, so this terminates.
            Type::Newtype(name) => self
                .lookup_newtype_inner(name)
                .cloned()
                .map(|inner| self.has_builtin_equality(&inner))
                .unwrap_or(false),
            Type::Generic(_) | Type::Unknown => true,
            Type::Bool | Type::Char | Type::String => true,
            other => other.is_numeric() || other.is_half_float() || other.is_fp8(),
        }
    }

    /// Check `lhs ?? fallback`: the left side must be an `Option<T>` or `Result<T, E>`,
    /// the fallback must produce that `T`, and the expression's type is `T`.
    ///
    /// The `Result` error payload is deliberately unconstrained: `??` means "I do not
    /// care why it failed", so `E` never reaches the fallback.
    fn check_null_coalesce(
        &mut self,
        left: &Expr,
        right: &Expr,
        span: &Span,
        expected: Option<&Type>,
    ) -> Option<Type> {
        let left_expected = expected.filter(|_| super::safetensors::reads_tensor_by_context(left));
        let left_ty = self
            .check_expr(left, left_expected)
            .unwrap_or(Type::Unknown);
        // The fallback is still checked on every error path so a second mistake inside it
        // is reported in the same pass rather than on the next compile.
        if matches!(left_ty, Type::Unknown) {
            self.check_expr(right, None);
            return Some(Type::Unknown);
        }

        let Some(payload) = self.fallible_payload(&left_ty) else {
            self.record_error(TypeError::NullCoalesceOnNonFallible {
                found: left_ty,
                span: *span,
            });
            self.check_expr(right, None);
            return Some(Type::Unknown);
        };

        // `??` yields the payload itself, so the fallible value is given up.
        self.record_move(left);
        // A borrowed `Copy` payload is read through when the fallback is the value rather
        // than a borrow of one, as every built-in operator reads a borrowed operand:
        // `m.get(k) ?? 0` is an `i32`, where `0` has no address to lend.
        let read_through = match &payload {
            Type::Reference { inner, .. }
                if !matches!(right, Expr::Reference { .. }) && self.is_type_copy(inner) =>
            {
                Some((**inner).clone())
            }
            _ => None,
        };
        let right_ty = self
            .check_expr(right, Some(read_through.as_ref().unwrap_or(&payload)))
            .unwrap_or(Type::Unknown);
        // A diverging fallback (`?? panic(..)`, `?? return x`) never produces a value,
        // so the expression is the payload: this is the language's unwrap.
        if expr_diverges(right) {
            return Some(payload);
        }
        if matches!(right_ty, Type::Unknown) {
            return Some(Type::Unknown);
        }

        if payload.is_compatible_with(&right_ty) {
            return Some(payload);
        }
        if let Some(value) = read_through.filter(|value| value.is_compatible_with(&right_ty)) {
            return Some(value);
        }
        self.record_error(TypeError::Mismatch {
            expected: payload,
            found: right_ty,
            span: *span,
        });
        Some(Type::Unknown)
    }

    /// The payload type `??` unwraps out of a fallible enum: `Option`'s `Some` or
    /// `Result`'s `Ok`. `None` for every other type, which is what makes `??` reject them.
    fn fallible_payload(&self, ty: &Type) -> Option<Type> {
        self.fallible_kind(ty).map(|kind| kind.payload)
    }

    /// Resolve a type to the fallible enum it is, if any: the concrete instance, the
    /// prelude base it was monomorphized from, and the payload its success variant carries.
    ///
    /// Shared by `??` and `?`, the two operators that read a fallible value, so both
    /// recognize exactly the same set of left-hand types.
    pub(super) fn fallible_kind(&self, ty: &Type) -> Option<FallibleKind> {
        let Type::Enum(instance) = ty.referent() else {
            return None;
        };
        // A monomorphized `Option<i32>` answers with the template it came from; a program
        // that shadows the prelude with a non-generic `Option` is its own base.
        let base = self
            .enum_instance_base(instance)
            .unwrap_or_else(|| instance.clone());
        let variant = match base.as_str() {
            OPTION_ENUM => OPTION_SUCCESS_VARIANT,
            RESULT_ENUM => RESULT_SUCCESS_VARIANT,
            _ => return None,
        };
        let info = self.lookup_enum_variant(instance, variant)?;
        Some(FallibleKind {
            instance: instance.clone(),
            base: base.to_string(),
            payload: info.fields.first().map(|(_, ty)| ty.clone())?,
        })
    }

    pub(super) fn check_unary_expr(
        &mut self,
        op: &UnaryOp,
        operand: &Expr,
        span: &Span,
        expected: Option<&Type>,
    ) -> Option<Type> {
        // `-2147483648` is a negation over the literal `2147483648`, so range-checking
        // that literal on its own rejects the most negative value of every signed type:
        // the magnitude is one past the type's maximum, while the value the expression
        // denotes is in range. Check the negated value instead.
        //
        // The same check is what rejects `val x: u8 = -1`: a literal that does not fit
        // its type is a compile error, and -1 does not fit an unsigned type however it
        // is spelled. Without it `-1` could silently become the type's maximum, while the
        // computed `0u8 - 1u8` panics on the debug tier.
        if let (
            UnaryOp::Negate,
            Expr::Literal(shared_types::Literal::Integer(magnitude, suffix), lit_span),
        ) = (op, operand)
        {
            let target = match suffix {
                Some(suffix) => crate::type_checkers::literals::suffix_to_type(suffix),
                None => expected
                    .filter(|t| t.is_integer())
                    .cloned()
                    .unwrap_or(Type::I32),
            };
            if target.is_integer() {
                let negated = -*magnitude;
                if self.check_integer_range(negated, &target) {
                    return Some(target);
                }
                // An unsigned target rejects every negative value, so "out of range"
                // under-explains: the author wrote a negative number for a type that has
                // none. Name that, and name the spelling that does produce the wrap.
                // Keyed on the TARGET's signedness, not the value's sign: `-200` for
                // `i8` is out of range too, and is not this diagnostic.
                if !target.is_signed_int() {
                    self.record_error(TypeError::NegativeLiteralForUnsignedType {
                        magnitude: *magnitude,
                        ty: target,
                        span: *lit_span,
                    });
                    return Some(Type::Unknown);
                }
                self.record_error(TypeError::IntegerLiteralOutOfRange {
                    value: negated,
                    ty: target,
                    span: *lit_span,
                });
                return Some(Type::Unknown);
            }
        }

        let expected_operand = match op {
            // A minus on a float literal is part of the literal, so an FP8 one is a value too.
            UnaryOp::Negate => expected
                .filter(|t| self.is_arithmetic(t) || (t.is_fp8() && is_float_literal(operand))),
            UnaryOp::Not => None,
            UnaryOp::BitNot => expected.filter(|t| self.is_integral(t)),
        };

        let operand_ty = self
            .check_expr(operand, expected_operand)
            .unwrap_or(Type::Unknown)
            .auto_deref();

        if matches!(operand_ty, Type::Unknown) {
            return Some(Type::Unknown);
        }

        // Operator-trait dispatch on a user type: `-a` via `Neg`, `~a` via
        // `BitNot`. The boolean `!a` (`UnaryOp::Not`) is never overloadable.
        if let Some(method) = self.unary_operator_method(&operand_ty, *op) {
            if self.consuming_self_methods.contains(&method.mangled) {
                self.record_consumed_receiver(operand, &operand_ty, *span);
            }
            return Some(method.result);
        }
        if let Some(trait_name) = unary_operator_trait(*op)
            && let Some(result) = self.bound_operator_result(&operand_ty, trait_name, *span)
        {
            if !self.is_type_copy(&operand_ty) {
                self.record_consumed_receiver(operand, &operand_ty, *span);
            }
            return Some(result);
        }

        if let Some(fp8) = operand_ty.fp8_operand()
            && !(matches!(op, UnaryOp::Negate) && fp8.is_fp8() && is_float_literal(operand))
        {
            let operand_ty = operand_ty.clone();
            self.record_error(TypeError::fp8_operation(
                format!("`{op}`"),
                &operand_ty,
                *span,
            ));
            return Some(Type::Unknown);
        }
        if operand_ty.is_fp8() {
            return Some(operand_ty);
        }

        match op {
            UnaryOp::Negate => {
                if !self.is_arithmetic(&operand_ty) {
                    self.record_error(TypeError::InvalidOperator {
                        op: op.to_string(),
                        ty: operand_ty,
                        span: *span,
                    });
                    return Some(Type::Unknown);
                }
                Some(operand_ty)
            }
            UnaryOp::Not => {
                if !operand_ty.is_bool() {
                    self.record_error(TypeError::InvalidOperator {
                        op: op.to_string(),
                        ty: operand_ty,
                        span: *span,
                    });
                    return Some(Type::Unknown);
                }
                Some(Type::Bool)
            }
            // `~` on a mask is its element-wise complement, a fresh mask. It takes its operand
            // as a binary operator does: an owned mask is consumed, a borrowed one read.
            UnaryOp::BitNot if matches!(operand_ty.referent(), Type::Tensor { .. }) => {
                let Type::Tensor { element, .. } = operand_ty.referent() else {
                    return Some(Type::Unknown);
                };
                if **element != Type::Bool {
                    self.record_error(TypeError::TensorMaskOperand {
                        op: op.to_string(),
                        element: (**element).clone(),
                        span: *span,
                    });
                    return Some(Type::Unknown);
                }
                if !matches!(operand_ty, Type::Reference { .. }) {
                    self.record_move(operand);
                }
                Some(operand_ty.referent().clone())
            }
            UnaryOp::BitNot => {
                if !self.is_integral(&operand_ty) {
                    self.record_error(TypeError::InvalidOperator {
                        op: op.to_string(),
                        ty: operand_ty,
                        span: *span,
                    });
                    return Some(Type::Unknown);
                }
                Some(operand_ty)
            }
        }
    }

    pub(super) fn check_cast_expr(
        &mut self,
        expr: &Expr,
        target_type: &ast_types::Type,
        span: &Span,
    ) -> Option<Type> {
        let from_type = self.check_expr(expr, None)?;
        if matches!(from_type, Type::Unknown) {
            return Some(Type::Unknown);
        }

        let to_type = self.resolve_type(target_type)?;
        if matches!(to_type, Type::Unknown) {
            return Some(Type::Unknown);
        }

        if to_type.is_valid_cast(&from_type) {
            if from_type.is_float() && to_type.is_integer() {
                self.warn_constant_cast_out_of_range(expr, &from_type, &to_type, *span);
            }
            Some(to_type)
        } else {
            self.record_error(TypeError::Mismatch {
                expected: to_type.clone(),
                found: from_type,
                span: *span,
            });
            Some(Type::Unknown)
        }
    }

    /// Warn when a float cast to an integer type has a constant operand the target cannot
    /// hold. The cast is still defined (it saturates, and NaN becomes zero), but a
    /// constant that is known to clamp is almost always a typo or a wrong type.
    fn warn_constant_cast_out_of_range(
        &mut self,
        operand: &Expr,
        from: &Type,
        to: &Type,
        span: Span,
    ) {
        let Some(value) = self.const_float_value(operand, from, 0) else {
            return;
        };
        // An `f32` constant is rounded to `f32` before the cast sees it, and that rounding
        // can carry it across a bound: `4294967295.0f32` is `2^32`.
        let value = if matches!(from, Type::F32) {
            value as f32 as f64
        } else {
            value
        };
        // `as i128` is exact for every in-range truncation and saturates far past every
        // bound otherwise; only NaN, which it maps to zero, needs its own test.
        if !value.is_nan() && self.check_integer_range(value.trunc() as i128, to) {
            return;
        }
        let what = if value.is_nan() {
            "constant NaN converts to 0".to_string()
        } else {
            let bound = if value < 0.0 { "minimum" } else { "maximum" };
            format!("constant `{value:?}` does not fit `{to}` and saturates to its {bound}")
        };
        self.warnings.push(Warning {
            code: WarningCode::FloatCastOutOfRange,
            message: format!(
                "{what}; use `.to_checked::<{to}>()` for an `Option`, or silence with \
                 `@allow(float_cast_out_of_range)` on the enclosing function or `const`"
            ),
            span,
        });
    }

    /// The value of a compile-time float expression of type `ty`: a float literal, a
    /// `const` naming one, a cast of a constant number to a float type, and negation,
    /// grouping and arithmetic over those. Every step is rounded to `ty`, as the program
    /// computes it, so an `f32` sum that rounds across a bound is seen to. `None` for
    /// anything the program decides at run time. `const_hops` counts the `const` names
    /// followed to reach `expr`, so zero means the expression being cast itself.
    fn const_float_value(&self, expr: &Expr, ty: &Type, const_hops: u8) -> Option<f64> {
        let value = match expr {
            Expr::Literal(Literal::Float(v, Some(suffix)), _) => {
                round_to_float(*v, &float_suffix_to_type(suffix))
            }
            Expr::Literal(Literal::Float(v, None), _) => *v,
            Expr::Paren(inner, _) => self.const_float_value(inner, ty, const_hops)?,
            Expr::Unary {
                op: UnaryOp::Negate,
                operand,
                ..
            } => -self.const_float_value(operand, ty, const_hops)?,
            Expr::Binary {
                left, op, right, ..
            } => {
                let (l, r) = (
                    self.const_float_value(left, ty, const_hops)?,
                    self.const_float_value(right, ty, const_hops)?,
                );
                match op {
                    BinaryOp::Add => l + r,
                    BinaryOp::Subtract => l - r,
                    BinaryOp::Multiply => l * r,
                    BinaryOp::Divide => l / r,
                    BinaryOp::Modulo => l % r,
                    _ => return None,
                }
            }
            Expr::Cast {
                expr: operand,
                target_type,
                ..
            } => {
                let target = primitive_number(target_type).filter(Type::is_float)?;
                self.const_number_value(operand, const_hops)
                    .map(|v| round_to_float(v, &target))?
            }
            // A local shadows a `const` of the same name, but only in the expression
            // being cast: a `const` initializer sees module scope alone. A `const` cycle
            // is rejected elsewhere; the hop bound only keeps this walk finite.
            Expr::Identifier(ident)
                if const_hops < MAX_CONST_HOPS
                    && (const_hops > 0 || self.symbols.lookup(&ident.name).is_none()) =>
            {
                let init = self.constant_values.get(&ident.name)?;
                self.const_float_value(init, ty, const_hops + 1)?
            }
            _ => return None,
        };
        Some(round_to_float(value, ty))
    }

    /// The value of the operand of a cast to a float type: a float constant at the type it
    /// has, or an integer literal or integer `const`, which the cast converts exactly as
    /// far as `f64` can hold it.
    fn const_number_value(&self, expr: &Expr, const_hops: u8) -> Option<f64> {
        match expr {
            Expr::Literal(Literal::Integer(v, _), _) => Some(*v as f64),
            Expr::Paren(inner, _) => self.const_number_value(inner, const_hops),
            Expr::Identifier(ident)
                if const_hops < MAX_CONST_HOPS
                    && (const_hops > 0 || self.symbols.lookup(&ident.name).is_none()) =>
            {
                let ty = self.constants.get(&ident.name)?;
                if ty.is_integer() {
                    return self
                        .fold_const_int(expr, ty, 0)
                        .ok()
                        .flatten()
                        .map(|v| v as f64);
                }
                let init = self.constant_values.get(&ident.name)?;
                self.const_float_value(init, ty, const_hops + 1)
            }
            _ => match self.const_int_type(expr) {
                Some(ty) => self
                    .fold_const_int(expr, &ty, 0)
                    .ok()
                    .flatten()
                    .map(|v| v as f64),
                None => {
                    let ty = self.const_float_type(expr);
                    self.const_float_value(expr, &ty, const_hops)
                }
            },
        }
    }

    /// The integer type of a constant integer expression, read off a suffix or a `const`
    /// it names; `i32` when it is integer arithmetic over unsuffixed literals alone, and
    /// `None` when it is not integer arithmetic at all.
    fn const_int_type(&self, expr: &Expr) -> Option<Type> {
        match expr {
            Expr::Literal(Literal::Integer(_, Some(suffix)), _) => Some(suffix_to_type(suffix)),
            Expr::Literal(Literal::Integer(_, None), _) => Some(Type::I32),
            Expr::Paren(inner, _) | Expr::Unary { operand: inner, .. } => {
                self.const_int_type(inner)
            }
            Expr::Identifier(ident) => self
                .constants
                .get(&ident.name)
                .filter(|ty| ty.is_integer())
                .cloned(),
            Expr::Binary { left, right, .. } => {
                let (l, r) = (self.const_int_type(left)?, self.const_int_type(right)?);
                // A bare literal takes the type of the operand beside it.
                Some(if matches!(**left, Expr::Literal(..)) {
                    r
                } else {
                    l
                })
            }
            _ => None,
        }
    }

    /// The float type a constant float expression is computed in, read off its suffix,
    /// its cast or the `const` it names; an unsuffixed literal is `f64`.
    fn const_float_type(&self, expr: &Expr) -> Type {
        match expr {
            Expr::Literal(Literal::Float(_, Some(suffix)), _) => float_suffix_to_type(suffix),
            Expr::Paren(inner, _) | Expr::Unary { operand: inner, .. } => {
                self.const_float_type(inner)
            }
            Expr::Binary { left, .. } => self.const_float_type(left),
            Expr::Cast { target_type, .. } => primitive_number(target_type).unwrap_or(Type::F64),
            Expr::Identifier(ident) => self
                .constants
                .get(&ident.name)
                .filter(|ty| ty.is_float())
                .cloned()
                .unwrap_or(Type::F64),
            _ => Type::F64,
        }
    }
}

/// How many `const` names a constant float walk follows. A `const` cycle is rejected
/// elsewhere; the bound only keeps the walk finite.
const MAX_CONST_HOPS: u8 = 32;

/// `value` as the float type `ty` holds it: `f32` rounds, `f64` is exact. Half types are
/// left in `f64`, since no constant they hold is near an integer type's bound.
fn round_to_float(value: f64, ty: &Type) -> f64 {
    match ty {
        Type::F32 => value as f32 as f64,
        _ => value,
    }
}

/// The numeric primitive a cast names, or `None` for any other type.
fn primitive_number(ty: &ast_types::Type) -> Option<Type> {
    let ast_types::Type::Named(ident) = ty else {
        return None;
    };
    Some(match ident.name.as_str() {
        "i8" => Type::I8,
        "i16" => Type::I16,
        "i32" => Type::I32,
        "i64" => Type::I64,
        "u8" => Type::U8,
        "u16" => Type::U16,
        "u32" => Type::U32,
        "u64" => Type::U64,
        "f8e4m3" => Type::F8E4M3,
        "f8e5m2" => Type::F8E5M2,
        "f16" => Type::F16,
        "bf16" => Type::BF16,
        "f32" => Type::F32,
        "f64" => Type::F64,
        _ => return None,
    })
}

/// Whether `op`'s result has its operands' type, so a type expected of the result is
/// the type expected of each operand.
fn keeps_operand_type(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Add
            | BinaryOp::Subtract
            | BinaryOp::Multiply
            | BinaryOp::Divide
            | BinaryOp::Modulo
            | BinaryOp::BitAnd
            | BinaryOp::BitOr
            | BinaryOp::BitXor
            | BinaryOp::Shl
    )
}

/// Whether an unsuffixed literal on the left of `op`, typed at its default `left`, takes
/// the scalar type `right` of the operand beside it. Only between two integer or two float
/// types: an integer literal never becomes a float. `<<` is left out because its result is
/// the left operand's type, which the shift amount does not decide.
fn literal_follows_right_operand(op: BinaryOp, left: &Type, right: &Type) -> bool {
    let float = |ty: &Type| ty.is_float() || ty.is_half_float();
    let same_kind = (left.is_integer() && right.is_integer()) || (float(left) && float(right));
    let symmetric = (keeps_operand_type(op) && op != BinaryOp::Shl) || op.is_comparison();
    same_kind && symmetric && left != right
}

/// Whether `expr` is arithmetic over numeric literals alone (`200 + 50`, `-(1 << 3)`):
/// the operand shape whose type only its context can decide.
fn is_literal_arithmetic(expr: &Expr) -> bool {
    match expr {
        Expr::Literal(Literal::Integer(..) | Literal::Float(..), _) => true,
        Expr::Paren(inner, _) => is_literal_arithmetic(inner),
        Expr::Unary {
            op: UnaryOp::Negate | UnaryOp::BitNot,
            operand,
            ..
        } => is_literal_arithmetic(operand),
        Expr::Binary {
            left, op, right, ..
        } => keeps_operand_type(*op) && is_literal_arithmetic(left) && is_literal_arithmetic(right),
        _ => false,
    }
}

/// An unsuffixed numeric literal, possibly negated or parenthesised: the one operand whose
/// type is decided entirely by its context and whose check has no other effect.
pub(crate) fn is_bare_literal(expr: &Expr) -> bool {
    match expr {
        Expr::Literal(Literal::Integer(_, None) | Literal::Float(_, None), _) => true,
        Expr::Paren(inner, _) => is_bare_literal(inner),
        Expr::Unary {
            op: UnaryOp::Negate,
            operand,
            ..
        } => is_bare_literal(operand),
        _ => false,
    }
}

/// Whether `expr` is an unsuffixed or suffixed float literal, the one operand a minus on an FP8
/// value may take.
fn is_float_literal(expr: &Expr) -> bool {
    matches!(expr, Expr::Literal(shared_types::Literal::Float(..), _))
}
