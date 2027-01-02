//! Type-checking for the `.map(f)` / `.filter(p)` chain a `for` head may wear.
//!
//! The chain transforms the element type the loop binding receives: `.map(f)`
//! replaces it with `f`'s return type, `.filter(p)` leaves it alone. Each adapter's
//! argument is an ordinary expression of function type, checked in the scope
//! *outside* the loop, so it cannot see the loop binding it feeds.

use ast_types::{Expr, LoopAdapter, LoopAdapterKind};

use super::TypeChecker;
use super::closures::closure_context;
use super::statements::function_value_position;
use crate::errors::TypeError;
use crate::types::Type;

/// What `.filter()`'s predicate must answer, named for the diagnostic.
pub(crate) const FILTER_RESULT: &str = "bool";
/// What `.map()`'s function must answer, named for the diagnostic.
pub(crate) const MAP_RESULT: &str = "a value";
/// The loop-scoped name an adapter chain's closure literals hold their borrows under.
/// `$` cannot appear in a source identifier, so no binding can collide with it.
const ADAPTER_HOLDER: &str = "$adapters";

impl TypeChecker {
    /// Fold an adapter chain over the element type the head produces.
    ///
    /// `element` is `None` when the base head failed to type, in which case the
    /// adapters are still checked, since their arguments may hold errors of their own,
    /// but no element-type mismatch is reported against a type nobody knows.
    /// `walked` are the head's own expressions (the iterable, or a range's bounds), which
    /// an adapter's closure literal may not write.
    pub(crate) fn check_loop_adapters(
        &mut self,
        element: Option<Type>,
        adapters: &[LoopAdapter],
        walked: &[&Expr],
    ) -> Option<Type> {
        let mut current = element;
        for adapter in adapters {
            current = self.check_loop_adapter(current, adapter, walked);
        }
        current
    }

    /// Hold the borrows of every closure literal an adapter chain was written with, for
    /// as long as the loop scope just opened lives. The literal is called on every
    /// iteration, so the body must not write what it reads, as it may not while a bound
    /// closure holds the same borrows.
    pub(crate) fn hold_adapter_borrows(&mut self, adapters: &[LoopAdapter]) {
        let borrows: Vec<(String, bool)> = adapters
            .iter()
            .filter_map(|adapter| function_value_position(&adapter.callee))
            .filter_map(|span| self.borrowing_closures.get(&span))
            .flatten()
            .cloned()
            .collect();
        if borrows.is_empty()
            || self
                .symbols
                .define(ADAPTER_HOLDER.to_string(), Type::Void, false)
                .is_err()
        {
            return;
        }
        for (place, exclusive) in borrows {
            self.symbols
                .attach_borrow(ADAPTER_HOLDER, &place, exclusive);
        }
    }

    fn check_loop_adapter(
        &mut self,
        element: Option<Type>,
        adapter: &LoopAdapter,
        walked: &[&Expr],
    ) -> Option<Type> {
        let name = adapter_name(adapter.kind).to_string();
        let answer = match adapter.kind {
            LoopAdapterKind::Filter => Type::Bool,
            LoopAdapterKind::Map => Type::Unknown,
        };
        // The element a predicate accepts is the one the loop binds, so one that is not
        // `Copy` is lent to it.
        let taken = element.clone().map(|ty| match adapter.kind {
            LoopAdapterKind::Filter if self.is_lent_to_predicate(&ty) => Type::Reference {
                inner: Box::new(ty),
                mutable: false,
            },
            _ => ty,
        });
        // Whether `T` itself copies is an instance's answer, and an instance's body is
        // compiled from the source alone: there the predicate writes `&T` out.
        let inferred = match (&element, &taken) {
            (Some(element), Some(taken))
                if element != taken
                    && !matches!(element, Type::Collection { .. } | Type::Tensor { .. })
                    && self.mentions_type_parameter(element) =>
            {
                Type::Unknown
            }
            _ => taken.clone().unwrap_or(Type::Unknown),
        };
        let context = closure_context(&adapter.callee, vec![inferred], answer);
        // The function value is READ, not moved: it is evaluated once, called per
        // element, and stays usable after the loop. A borrowing closure literal written
        // here dies with the loop, which holds its borrows (`hold_adapter_borrows`).
        let callee_ty = self.check_per_element_callee(&adapter.callee, &context, walked);
        self.refuse_once_per_element(&callee_ty, &name, adapter.span);

        let (param, ret) = match &callee_ty {
            Type::Function { params, ret, .. } if params.len() == 1 => {
                (params[0].clone(), (**ret).clone())
            }
            Type::Unknown => return None,
            found => {
                self.record_error(TypeError::LoopAdapterNotCallable {
                    adapter: name,
                    found: found.clone(),
                    span: adapter.span,
                });
                return None;
            }
        };

        if let Some(taken) = &taken
            && !matches!(taken, Type::Unknown)
            && !self.assignable(taken, &param)
        {
            self.record_error(TypeError::LoopAdapterInput {
                adapter: name.clone(),
                expected: taken.clone(),
                found: param,
                span: adapter.span,
            });
        }

        match adapter.kind {
            LoopAdapterKind::Filter => {
                if !matches!(ret, Type::Bool | Type::Unknown) {
                    self.record_error(TypeError::LoopAdapterOutput {
                        adapter: name,
                        expected: FILTER_RESULT.to_string(),
                        found: ret,
                        span: adapter.span,
                    });
                }
                element
            }
            LoopAdapterKind::Map => {
                if matches!(ret, Type::Void) {
                    self.record_error(TypeError::LoopAdapterOutput {
                        adapter: name,
                        expected: MAP_RESULT.to_string(),
                        found: ret,
                        span: adapter.span,
                    });
                    return None;
                }
                Some(ret)
            }
        }
    }

    /// Whether a `.filter` predicate takes an element of type `ty` as a `&T`. A borrow is
    /// passed as it is, a `&mut` one included.
    fn is_lent_to_predicate(&self, ty: &Type) -> bool {
        !matches!(ty, Type::Reference { .. }) && self.is_type_move_tracked(ty)
    }
}

/// The method spelling of an adapter, as it appears in a diagnostic.
pub(crate) fn adapter_name(kind: LoopAdapterKind) -> &'static str {
    match kind {
        LoopAdapterKind::Map => "map",
        LoopAdapterKind::Filter => "filter",
    }
}
