// Calls inside a pool that could keep a value the block allocated in something that outlives it.

use ast_types::{Expr, SelfParam};
use shared_types::Span;

use crate::errors::TypeError;
use crate::type_checkers::{TraitMethodSig, TypeChecker};
use crate::types::Type;

use super::provenance::Emission;
use super::root_binding;

impl TypeChecker {
    /// Reject a call inside a pool that hands a value the block may have allocated to a
    /// callee able to store it somewhere outliving the block.
    ///
    /// The store rules above watch places written in the block's own source; this one
    /// covers the store a callee performs on the caller's behalf, which no amount of
    /// looking at the block's text reveals. Inert outside a pool.
    pub(crate) fn check_pool_retention(&mut self, func: &Expr, args: &[Expr], span: Span) {
        if self.pool_stack.is_empty() {
            return;
        }
        let places = self.retaining_places(func, args);
        let Some(place) = places.first().cloned() else {
            return;
        };
        // Nothing the block owns is being handed over, so there is nothing to retain. A
        // parameter of pointerless type receives no address, whatever computed the argument.
        // A function value is judged by what it captured: a callee may keep one. With one
        // channel only, an argument rooted at that very place can only be stored back
        // into itself; a second channel could carry it into an older place.
        let params = self.declared_params(func).unwrap_or_default();
        let handed_over = args.iter().enumerate().any(|(i, arg)| {
            !params.get(i).is_some_and(|param| self.pool_safe(param))
                && !(places.len() == 1
                    && root_binding(arg).is_some_and(|root| format!("'{root}'") == place))
                && !self.carries_no_arena(arg, Emission::InPlace)
        });
        if !handed_over {
            return;
        }
        let Some(pool) = self.pool_stack.last() else {
            return;
        };
        let pool = pool.pool.clone();
        let callee = callee_label(func);
        self.record_error(TypeError::PoolValueRetainedByCallee {
            callee,
            place,
            pool,
            span,
        });
    }

    /// Reject a collection `push` / `insert` inside a pool that stores a value the block
    /// may have allocated into a collection declared before it. The receiver keeps its
    /// argument exactly as a `&mut self` method would, but a builtin has no signature for
    /// [`check_pool_retention`](TypeChecker::check_pool_retention) to read, so the
    /// collection surface names the stored positions itself in `stored`. Inert outside a
    /// pool.
    pub(crate) fn check_pool_collection_store(
        &mut self,
        receiver: &Expr,
        method: &str,
        args: &[Expr],
        stored: &[Type],
        span: Span,
    ) {
        if self.pool_stack.is_empty() {
            return;
        }
        let handed_over = args
            .iter()
            .zip(stored)
            .any(|(arg, ty)| !self.pool_safe(ty) && !self.carries_no_arena(arg, Emission::InPlace));
        if !handed_over {
            return;
        }
        let Some(place) = self.outliving_root(receiver) else {
            return;
        };
        let Some(pool) = self.pool_stack.last() else {
            return;
        };
        let pool = pool.pool.clone();
        self.record_error(TypeError::PoolValueRetainedByCallee {
            callee: format!("'{method}'"),
            place,
            pool,
            span,
        });
    }

    /// Every outliving place this call gives the callee write access to, quoted.
    ///
    /// Write access is read from the signature, not from the callee's body: a `&mut`
    /// parameter, or a `&mut self` receiver, is the whole set of channels through which
    /// a callee can leave something behind in its caller. Whether the body actually
    /// stores through one is not asked, for the same reason `carries_no_arena` does not
    /// ask what a callee allocates: an unproven answer has to keep the value inside the
    /// block.
    fn retaining_places(&self, func: &Expr, args: &[Expr]) -> Vec<String> {
        let mut places = Vec::new();
        // The receiver is not in `args`; it rides inside a field-access callee. A declared
        // method's mutability lives in `mut_self_methods` rather than in the signature,
        // where `self` is recorded as the bare struct type; a method dispatched through a
        // trait (a `dyn` or a bounded type parameter) reads it off the trait.
        if let Some(object) = self.callee_operand(func) {
            let writes = match (self.retention_key(func), self.trait_method_sig(func)) {
                (Some(key), _) => self.mut_self_methods.contains(&key),
                (None, Some(sig)) => matches!(sig.self_param, Some(SelfParam::RefMut)),
                // No signature in view: any receiver that is not a shared borrow.
                (None, None) => {
                    self.dispatched_by_trait(func)
                        && !self
                            .projection_type(object)
                            .is_some_and(|ty| matches!(ty, Type::Reference { mutable: false, .. }))
                }
            };
            if writes {
                places.extend(self.outliving_root(object));
            }
        }
        // A closure that captured an outer binding by `&mut` can store its arguments
        // there, a channel its parameter list does not show.
        if let Expr::Identifier(ident) = func
            && let Some(pool) = self.pool_stack.last()
            && self
                .symbols
                .lookup(&ident.name)
                .is_some_and(|info| matches!(info.ty, Type::Function { .. }))
        {
            for (place, scope) in self.symbols.exclusive_borrows(&ident.name) {
                let holds_pointers = self
                    .symbols
                    .lookup(&place)
                    .is_none_or(|symbol| !self.pool_safe(symbol.ty.referent()));
                if scope < pool.scope_floor && holds_pointers {
                    places.push(format!("'{place}'"));
                }
            }
        }
        match self.declared_params(func) {
            Some(params) => places.extend(
                params
                    .iter()
                    .zip(args)
                    .filter(|(param, _)| matches!(param, Type::Reference { mutable: true, .. }))
                    .filter_map(|(_, arg)| self.outliving_root(arg)),
            ),
            // A trait method whose signature names `Self` has no usable parameter list, so
            // every argument that is itself a `&mut` is taken to keep what the call hands over.
            None if self.dispatched_by_trait(func) => places.extend(
                args.iter()
                    .filter(|arg| self.is_mut_reference(arg))
                    .filter_map(|arg| self.outliving_root(arg)),
            ),
            None => {}
        }
        places.dedup();
        places
    }

    /// Whether `func` is a method reached through a trait object or a type parameter, whose
    /// body is not in view at the call.
    fn dispatched_by_trait(&self, func: &Expr) -> bool {
        self.callee_operand(func)
            .and_then(|object| self.projection_type(object))
            .is_some_and(|ty| matches!(ty.referent(), Type::DynObject(..) | Type::Generic(_)))
    }

    /// The trait signature of a method called through a trait object, or through a type
    /// parameter one of whose bounds declares it.
    pub(crate) fn trait_method_sig(&self, func: &Expr) -> Option<&TraitMethodSig> {
        let Expr::FieldAccess { object, field, .. } = func else {
            return None;
        };
        match self.projection_type(object)?.referent() {
            Type::DynObject(name, _) => self.trait_member(name, &field.name),
            Type::Generic(name) => self
                .generic_bounds
                .get(name)?
                .iter()
                .find_map(|bound| self.trait_member(&bound.trait_name, &field.name)),
            _ => None,
        }
    }

    /// [`callee_key`](TypeChecker::callee_key), widened for the retention rule to a method
    /// whose receiver is reached through an index or a tuple field (`arr[0].set(..)`,
    /// `p.0.set(..)`), or is an enum or newtype.
    fn retention_key(&self, func: &Expr) -> Option<String> {
        if let Some(key) = self.callee_key(func) {
            return Some(key);
        }
        let Expr::FieldAccess { object, field, .. } = func else {
            return None;
        };
        match self.projection_type(object)?.referent() {
            Type::Struct(name) | Type::Enum(name) | Type::Newtype(name) => {
                self.method_key(name, &field.name).cloned()
            }
            _ => None,
        }
    }

    /// Whether `expr` is a `&mut` borrow written at the call (`&mut a`) or a value of
    /// `&mut` type.
    fn is_mut_reference(&self, expr: &Expr) -> bool {
        matches!(expr, Expr::Reference { mutable: true, .. })
            || self
                .projection_type(expr)
                .is_some_and(|ty| matches!(ty, Type::Reference { mutable: true, .. }))
    }

    /// The callee's declared parameter types, aligned with the call's positional
    /// arguments: a declared function or method, a generic template, or a function value
    /// (a closure binding or a struct field of function type), whose type carries them,
    /// or a trait method dispatched through a `dyn` or a type parameter. `None` for a
    /// callee with no signature to read: a builtin, or a trait method whose registered
    /// parameters are placeholders for `Self`.
    pub(crate) fn declared_params(&self, func: &Expr) -> Option<&[Type]> {
        if let Some(key) = self.retention_key(func) {
            let Some(Type::Function { params, .. }) = self.functions.get(&key) else {
                return None;
            };
            // An instance method's signature carries the implicit `self` in front of the
            // declared parameters, so the positional arguments start one later.
            return match self.callee_operand(func) {
                Some(_) => params.get(1..),
                None => Some(params.as_slice()),
            };
        }
        if let Some(sig) = self.trait_method_sig(func) {
            // A trait signature's `params` exclude `self` already.
            return (!sig.resolved_per_use).then_some(sig.params.as_slice());
        }
        // A generic template is not in `functions`, since each call site monomorphizes
        // its own instance, but its signature still says which parameters are `&mut`.
        if let Expr::Identifier(id) = func
            && let Some(sig) = self.generic_funcs.get(&id.name)
        {
            return Some(sig.params.as_slice());
        }
        let value_ty = match func {
            Expr::Identifier(id) => &self.symbols.lookup(&id.name)?.ty,
            Expr::FieldAccess { object, field, .. } => {
                let Type::Struct(owner) = self.projection_type(object)?.referent().clone() else {
                    return None;
                };
                &self
                    .struct_defs
                    .get(&owner)?
                    .iter()
                    .find(|(name, _)| *name == field.name)?
                    .1
            }
            _ => return None,
        };
        match value_ty.referent() {
            Type::Function { params, .. } => Some(params.as_slice()),
            _ => None,
        }
    }

    /// Whether the place `expr` names (or borrows, for `&place` / `&mut place`) is
    /// reached through a mutable reference.
    pub(super) fn reaches_through_mut(&self, expr: &Expr) -> bool {
        let place = match expr {
            Expr::Reference { operand, .. } => operand,
            Expr::Paren(inner, _) => return self.reaches_through_mut(inner),
            other => other,
        };
        self.projection_type(place)
            .is_some_and(|ty| self.nearest_reference(place, &ty) == Some(true))
    }

    /// The receiver a method call passes as `self`, which the operand walk must clear
    /// alongside the explicit arguments. `None` for a call that has none.
    pub(super) fn callee_operand<'a>(&self, func: &'a Expr) -> Option<&'a Expr> {
        match func {
            Expr::FieldAccess { object, .. } => Some(object),
            _ => None,
        }
    }
}

/// The callee's own name, quoted for a diagnostic. A callee with no name to quote is
/// already excluded by [`TypeChecker::callee_key`].
fn callee_label(func: &Expr) -> String {
    let name = match func {
        Expr::Identifier(id) => &id.name,
        Expr::Path { member, .. } => &member.name,
        Expr::FieldAccess { field, .. } => &field.name,
        _ => return "the callee".to_string(),
    };
    format!("'{name}'")
}
