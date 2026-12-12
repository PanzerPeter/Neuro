//! Resolving a `for` head against the `IntoIterator` / `Iterator` protocol.
//!
//! The built-in sequence heads (a range, an array, a `Vec`, a borrowed slice) are
//! answered before this module is consulted and keep their counted-loop lowering. What
//! reaches here is a head whose type is a user nominal type, which is iterable exactly
//! when the protocol says so.

use ast_types::{Expr, UnaryOp};
use shared_types::Span;

use crate::errors::TypeError;
use crate::types::{CollectionKind, Type};

use super::TypeChecker;
use super::expressions::const_predicates::eval_literal_int;

/// The prelude trait a container implements to produce an iterator.
const INTO_ITERATOR_TRAIT: &str = "IntoIterator";
/// The prelude trait an iterator itself implements.
const ITERATOR_TRAIT: &str = "Iterator";
/// The associated type naming what a step yields.
const ITEM_ASSOC: &str = "Item";
/// `IntoIterator`'s producing method.
const INTO_ITER_METHOD: &str = "into_iter";
/// The method a `for` head calls per step, named when a bound leaves its `Item` open.
pub(crate) const NEXT_METHOD: &str = "next";
/// The `for`-head form that drives a `Chars` iterator by byte offset.
const CHAR_INDICES_METHOD: &str = "char_indices";
/// The adapter that walks an array or `Vec` head from the end.
const REV_METHOD: &str = "rev";
/// The map head forms binding one half of each entry, indexed by that half's position
/// in the entry pair.
pub(crate) const MAP_VIEWS: [&str; 2] = ["keys", "values"];

/// An integer literal with no suffix, whose type comes from its context.
fn unsuffixed_integer(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Literal(shared_types::Literal::Integer(_, None), _)
    )
}

/// The value of a constant `.step(n)` stride. A negative one is the case worth
/// catching, and the shared folder does not read a leading `-`, so it is peeled here.
pub(crate) fn constant_stride(step: &Expr) -> Option<i128> {
    match step {
        Expr::Unary {
            op: UnaryOp::Negate,
            operand,
            ..
        } => eval_literal_int(operand).and_then(i128::checked_neg),
        Expr::Paren(inner, _) => constant_stride(inner),
        other => eval_literal_int(other),
    }
}

impl TypeChecker {
    /// Type-check a range's two bounds, in a `for` head or as a value, and answer the
    /// element type: the start's, or `Unknown` when it has none. Both must be integers
    /// of one type. An unsuffixed literal start (`0..v.len()`) takes the end's type, so
    /// the end is checked first then; otherwise the start leads, typed by `hint` (a
    /// `Range<u64>` the value is expected to be) when there is one.
    pub(crate) fn check_range_bounds(
        &mut self,
        start: &Expr,
        end: &Expr,
        hint: Option<&Type>,
    ) -> Type {
        let (start_ty, end_ty) = if unsuffixed_integer(start) && !unsuffixed_integer(end) {
            let end_ty = self.check_expr(end, None).unwrap_or(Type::Unknown);
            let start_ty = self
                .check_expr(start, Some(&end_ty))
                .unwrap_or(Type::Unknown);
            (start_ty, end_ty)
        } else {
            let start_ty = self.check_expr(start, hint).unwrap_or(Type::Unknown);
            let end_ty = self
                .check_expr(end, Some(&start_ty))
                .unwrap_or(Type::Unknown);
            (start_ty, end_ty)
        };
        if !matches!(start_ty, Type::Unknown) && !start_ty.is_integer() {
            self.record_error(TypeError::InvalidForRangeType {
                found: start_ty.clone(),
                span: start.span(),
            });
        }
        if !matches!(end_ty, Type::Unknown) && !end_ty.is_integer() {
            self.record_error(TypeError::InvalidForRangeType {
                found: end_ty.clone(),
                span: end.span(),
            });
        }
        if !matches!(start_ty, Type::Unknown)
            && !matches!(end_ty, Type::Unknown)
            && !end_ty.is_compatible_with(&start_ty)
        {
            self.record_error(TypeError::Mismatch {
                expected: start_ty.clone(),
                found: end_ty,
                span: end.span(),
            });
        }
        start_ty
    }

    /// Type-check the stride of a `for` head's `.step(n)`: an integer of the range's own
    /// element type, since the induction variable advances by it. A constant stride is
    /// checked positive here; a run-time one is guarded where the loop starts.
    pub(crate) fn check_range_step(&mut self, step: &Expr, element: &Type) {
        let ty = self
            .check_expr(step, Some(element))
            .unwrap_or(Type::Unknown);
        if matches!(ty, Type::Unknown) {
            return;
        }
        if !ty.is_integer() {
            self.record_error(TypeError::InvalidForRangeType {
                found: ty,
                span: step.span(),
            });
            return;
        }
        if !matches!(element, Type::Unknown) && !ty.is_compatible_with(element) {
            self.record_error(TypeError::Mismatch {
                expected: element.clone(),
                found: ty,
                span: step.span(),
            });
            return;
        }
        if let Some(value) = constant_stride(step).filter(|value| *value <= 0) {
            self.record_error(TypeError::RangeStepNotPositive {
                step: value,
                span: step.span(),
            });
        }
    }

    /// Type-check a `for` head of the form `text.char_indices()`, yielding the `Chars`
    /// iterator it drives.
    ///
    /// The call is not a method anywhere else in the language: it is a head form, like
    /// `.enumerate()`, and the position it binds is a byte offset read off the iterator
    /// rather than a payload it can yield: `Iterator::next` answers `Option<Self::Item>`,
    /// and an `Option` payload may only be a scalar, so a pair cannot travel through it.
    pub(crate) fn check_char_indices_head(&mut self, receiver: &Expr, span: Span) -> Type {
        let receiver_ty = self.check_expr(receiver, None).unwrap_or(Type::Unknown);
        if !matches!(receiver_ty.referent(), Type::String) {
            if !matches!(receiver_ty, Type::Unknown) {
                self.record_error(TypeError::MethodNotFound {
                    struct_name: receiver_ty.to_string(),
                    method_name: CHAR_INDICES_METHOD.to_string(),
                    span,
                });
            }
            return Type::Unknown;
        }
        self.chars_iterator(receiver, span)
    }

    /// What one step of iterating over `head` binds, or `None` when `head` does not
    /// implement the protocol.
    ///
    /// A type implementing `Iterator` is its own iterator, by the blanket
    /// `impl<I: Iterator> IntoIterator for I` stated as a rule, since a blanket impl has
    /// no syntax yet. `IntoIterator` is consulted first, so a container that implements
    /// both still hands out its dedicated iterator.
    pub(crate) fn iteration_item(&self, head: &Type) -> Option<Type> {
        let name = nominal_name(head)?;

        if self
            .trait_impls
            .contains(&(INTO_ITERATOR_TRAIT.to_string(), name.clone()))
        {
            let iterator = self.method_return_type(&name, INTO_ITER_METHOD)?;
            return self.iterator_item(&iterator);
        }

        self.iterator_item(head)
    }

    /// What `ty`'s own `impl Iterator` yields, or `None` when it has no such impl.
    ///
    /// This is also what enforces `IntoIterator::Iter: Iterator`: the bound has no
    /// syntax on an associated-type declaration, so the requirement is checked here, on
    /// the type `into_iter` actually returned.
    pub(crate) fn iterator_item(&self, ty: &Type) -> Option<Type> {
        let name = nominal_name(ty)?;
        self.impl_assoc
            .get(&(ITERATOR_TRAIT.to_string(), name))
            .and_then(|bindings| bindings.get(ITEM_ASSOC))
            .cloned()
    }

    /// What the type parameter `param` yields by its `Iterator<Item = T>` bound, or `None`
    /// when no bound makes it an iterator.
    ///
    /// A bound that leaves `Item` open is reported against `method`, the call that needs
    /// the element type, and answers `Unknown`.
    pub(crate) fn bound_iterator_item(
        &mut self,
        param: &str,
        method: &str,
        span: Span,
    ) -> Option<Type> {
        let bound = self
            .param_bounds(param, span)
            .into_iter()
            .find(|bound| bound.trait_name == ITERATOR_TRAIT)?;
        let item = bound
            .assoc
            .iter()
            .find(|(name, _)| name == ITEM_ASSOC)
            .map(|(_, ty)| ty.clone());
        if item.is_none() {
            self.record_error(TypeError::UnconstrainedAssociatedType {
                trait_name: ITERATOR_TRAIT.to_string(),
                method: method.to_string(),
                assoc: ITEM_ASSOC.to_string(),
                span,
            });
        }
        Some(item.unwrap_or(Type::Unknown))
    }

    /// The declared return type of `type_name`'s `method_name`, resolved through the
    /// mangled key the impl registered.
    fn method_return_type(&self, type_name: &str, method_name: &str) -> Option<Type> {
        let mangled = self
            .impl_methods
            .get(type_name)
            .and_then(|methods| methods.get(method_name))?;
        match self.functions.get(mangled) {
            Some(Type::Function { ret, .. }) => Some((**ret).clone()),
            _ => None,
        }
    }
}

/// The receiver of a `text.char_indices()` `for` head, or `None` for any other iterable.
///
/// The parser has already rejected a decorated or single-bound one, so a match here is a
/// head the loop lowering will drive by byte offset.
pub(crate) fn char_indices_receiver(iterable: &Expr) -> Option<&Expr> {
    let Expr::Call { func, args, .. } = iterable else {
        return None;
    };
    let Expr::FieldAccess { object, field, .. } = func.as_ref() else {
        return None;
    };
    if field.name != CHAR_INDICES_METHOD || !args.is_empty() {
        return None;
    }
    Some(object.as_ref())
}

/// The receiver of a `m.keys()` / `m.values()` `for` head and the half of each entry it
/// binds (0 the key, 1 the value), or `None` for any other iterable. Whether the receiver
/// is a map is the caller's question: another type's own `keys` is a method call.
pub(crate) fn map_view_receiver(iterable: &Expr) -> Option<(&Expr, usize)> {
    let Expr::Call { func, args, .. } = iterable else {
        return None;
    };
    let Expr::FieldAccess { object, field, .. } = func.as_ref() else {
        return None;
    };
    let half = MAP_VIEWS.iter().position(|view| *view == field.name)?;
    args.is_empty().then_some((object.as_ref(), half))
}

/// The receiver of a `x.rev()` `for` head, or `None` for any other iterable. Whether it
/// is the by-value head form is decided by the receiver's type ([`walks_reversed`]).
pub(crate) fn rev_head_receiver(iterable: &Expr) -> Option<&Expr> {
    let Expr::Call { func, args, .. } = iterable else {
        return None;
    };
    let Expr::FieldAccess { object, field, .. } = func.as_ref() else {
        return None;
    };
    (field.name == REV_METHOD && args.is_empty()).then_some(object.as_ref())
}

/// Whether `.rev()` on a `for` head of type `ty` is the head form walking from the end: an
/// array or a `Vec` held by value. Any other receiver's `.rev()` is a method call.
pub(crate) fn walks_reversed(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Array { .. }
            | Type::Collection {
                kind: CollectionKind::Vec,
                ..
            }
    )
}

/// The key and value types of a `HashMap` / `BTreeMap`, through any borrow of one.
pub(crate) fn map_entry_types(ty: &Type) -> Option<(Type, Type)> {
    match ty.referent() {
        Type::Collection {
            kind: CollectionKind::HashMap | CollectionKind::BTreeMap,
            args,
        } => Some((args.first()?.clone(), args.get(1)?.clone())),
        _ => None,
    }
}

/// The declaration name behind a nominal type, which is the key both trait tables use.
fn nominal_name(ty: &Type) -> Option<String> {
    match ty {
        Type::Struct(name) | Type::Enum(name) | Type::Newtype(name) => Some(name.clone()),
        _ => None,
    }
}
