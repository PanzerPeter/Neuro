// Methods a receiver has through a trait bound on its type parameter.

use super::BoundMethod;
use crate::errors::TypeError;
use crate::type_checkers::declarations::traits::{
    collect_self_assoc, declares_generics, signature_types,
};
use crate::type_checkers::expressions::TypeChecker;
use crate::type_checkers::resolution::{SELF_ASSOC_PREFIX, SELF_TYPE_NAME};
use crate::types::Type;
use ast_types::SelfParam;
use shared_types::Span;
use std::collections::HashMap;

impl TypeChecker {
    /// Resolve a method call on a bounded type parameter to a trait method signature.
    ///
    /// Searches every trait the parameter's bounds reach, supertraits included; the first
    /// trait declaring a method of this name wins. Returns `None` when no bound trait declares it.
    ///
    /// A signature naming `Self` or an associated type is re-resolved from the trait's
    /// declaration, with `Self` standing for the parameter and each associated type for
    /// the bound's `Trait<Assoc = T>` constraint, exactly as an impl's own bindings
    /// resolve it. A bare bound constrains no associated type, so such a call is
    /// reported instead.
    pub(in crate::type_checkers::expressions) fn resolve_generic_trait_method(
        &mut self,
        param: &str,
        method: &str,
        span: Span,
    ) -> Option<BoundMethod> {
        let found = self.trait_method_through_bound(param, method, span)?;
        let opaque = self
            .param_bounds(param, span)
            .into_iter()
            .find_map(|bound| {
                let sig = self.traits.get(&bound.trait_name)?.methods.get(method)?;
                Some((bound, sig.opaque.clone()?))
            });
        let Some((bound, opaque)) = opaque else {
            return Some(found);
        };
        // The hidden type each impl chose is not known through a bound: the call sees a
        // placeholder meeting only the traits the declaration names.
        let name = format!("impl {} from {param}::{method}", opaque.trait_name.name);
        let saved = std::mem::replace(&mut self.self_assoc, bound.assoc.into_iter().collect());
        let saved_self = self.self_type.replace(Type::Generic(param.to_string()));
        let bounds = self.resolve_bounds(std::slice::from_ref(&opaque));
        self.self_assoc = saved;
        self.self_type = saved_self;
        self.opaque_bounds.insert(name.clone(), bounds);
        Some(match found {
            BoundMethod::Plain(params, _) => BoundMethod::Plain(params, Type::Generic(name)),
            BoundMethod::Generic(mut sig, exclusive) => {
                sig.ret = Type::Generic(name);
                BoundMethod::Generic(sig, exclusive)
            }
        })
    }

    /// [`Self::resolve_generic_trait_method`] with an `impl Trait` return left `void`.
    fn trait_method_through_bound(
        &mut self,
        param: &str,
        method: &str,
        span: Span,
    ) -> Option<BoundMethod> {
        for bound in self.param_bounds(param, span) {
            let Some(sig) = self
                .traits
                .get(&bound.trait_name)
                .and_then(|info| info.methods.get(method))
                .cloned()
            else {
                continue;
            };
            let generic = declares_generics(&sig.decl);
            if !sig.resolved_per_use && !generic {
                return Some(BoundMethod::Plain(sig.params.clone(), sig.ret));
            }
            let mut named = Vec::new();
            for ty in signature_types(&sig.decl) {
                collect_self_assoc(ty, &mut named);
            }
            if let Some(open) = named
                .iter()
                .find(|a| !bound.assoc.iter().any(|(n, _)| n == &a.name))
            {
                self.record_error(TypeError::UnconstrainedAssociatedType {
                    trait_name: bound.trait_name.clone(),
                    method: method.to_string(),
                    assoc: open.name.clone(),
                    span,
                });
                return Some(BoundMethod::Plain(sig.params.clone(), sig.ret.clone()));
            }
            if generic {
                let assoc_types = self.visible_assoc(&bound.trait_name);
                let mut open = self.open_trait_signature(&sig.decl, &assoc_types);
                open.fixed = bound
                    .assoc
                    .iter()
                    .map(|(name, ty)| (format!("{SELF_ASSOC_PREFIX}{name}"), ty.clone()))
                    .collect();
                open.fixed
                    .insert(SELF_TYPE_NAME.to_string(), Type::Generic(param.to_string()));
                let exclusive = sig.self_param == Some(SelfParam::RefMut);
                return Some(BoundMethod::Generic(open, exclusive));
            }
            let saved = std::mem::replace(
                &mut self.self_assoc,
                bound.assoc.iter().cloned().collect::<HashMap<_, _>>(),
            );
            let saved_self = self.self_type.replace(Type::Generic(param.to_string()));
            let params: Vec<Type> = sig
                .decl
                .params
                .iter()
                .map(|p| self.resolve_type(&p.ty).unwrap_or(Type::Unknown))
                .collect();
            let ret = sig
                .decl
                .return_type
                .as_ref()
                .map(|t| self.resolve_type(t).unwrap_or(Type::Unknown))
                .unwrap_or(Type::Void);
            self.self_assoc = saved;
            self.self_type = saved_self;
            return Some(BoundMethod::Plain(params, ret));
        }
        None
    }
}
