//! Impl coverage: which instances of a generic type an `impl` reaches.
//!
//! An impl that names the declaration's parameters as declared covers every instance. Any
//! other argument list (`W<i32>`, `Pair<T, T>`, `impl<U> W<U>`) is a pattern: the impl is
//! registered and checked against the instance its arguments spell, and an instance gets its
//! methods only when its arguments match. Two impls whose patterns can match one instance
//! may not supply the same method or marker trait (§3.8).

use super::mangle_struct_instance;
use super::structs::instance_impl_subst;
use crate::errors::TypeError;
use crate::type_checkers::TypeChecker;
use crate::types::Type;
use ast_types::{GenericArg, ImplDef};
use shared_types::Span;
use std::collections::HashMap;

impl TypeChecker {
    /// `def` retargeted at the instance its type arguments spell under its own parameters
    /// (in scope), or `None` when they do not resolve, which was reported.
    pub(super) fn pattern_impl(&mut self, def: &ImplDef) -> Option<ImplDef> {
        let target = ast_types::Type::Generic {
            name: def.type_name.clone(),
            args: def
                .type_args
                .iter()
                .cloned()
                .map(GenericArg::Type)
                .collect(),
            lifetimes: def.type_lifetimes.clone(),
            span: def.type_name.span,
        };
        let (Type::Struct(instance) | Type::Enum(instance)) = self.resolve_type(&target)? else {
            return None;
        };
        let mut stored = def.clone();
        stored.type_name.name = instance;
        Some(stored)
    }

    /// The impl's parameters bound for the instance `args` of `base`, or `None` when the
    /// instance is not one the impl covers: its pattern does not match, or a pattern impl's
    /// bounds are not met.
    pub(super) fn impl_subst_for(
        &mut self,
        imp: &ImplDef,
        base: &str,
        args: &[Type],
        span: Span,
    ) -> Option<HashMap<String, Type>> {
        if imp.type_name.name == base {
            return Some(instance_impl_subst(imp, args));
        }
        let (_, pattern) = self.instance_parts(&imp.type_name.name)?;
        let mut subst = HashMap::new();
        let unified = pattern.len() == args.len()
            && pattern
                .iter()
                .zip(args)
                .all(|(p, a)| self.unify_generic(p, a, &mut subst));
        // `unify_generic` admits a call's coercions (`&[T]` from an array); coverage is exact.
        let exact = unified
            && pattern
                .iter()
                .zip(args)
                .all(|(p, a)| self.substitute_generic(p, &subst, span) == *a);
        (exact && self.instance_meets_impl_bounds(&imp.type_name.name, &imp.methods, &subst))
            .then_some(subst)
    }

    /// Whether `new` overlaps an impl of `base` registered before it: some instance
    /// matches both patterns and both supply one method, or both are the same marker
    /// trait. The overlap is reported at `new`, the second impl.
    pub(super) fn overlaps_earlier_impl(&mut self, base: &str, new: &ImplDef) -> bool {
        let Some(new_args) = self.impl_terms(new, false) else {
            return false;
        };
        let earlier = self.generic_impls.get(base).cloned().unwrap_or_default();
        for old in &earlier {
            let shares = old.methods.iter().find_map(|m| {
                new.methods
                    .iter()
                    .any(|n| n.name.name == m.name.name)
                    .then(|| format!("method `{}`", m.name.name))
            });
            let marker = match (&old.trait_name, &new.trait_name) {
                (Some(a), Some(b))
                    if a.name == b.name && old.methods.is_empty() && new.methods.is_empty() =>
                {
                    Some(format!("trait `{}`", a.name))
                }
                _ => None,
            };
            let Some(what) = shares.or(marker) else {
                continue;
            };
            let Some(old_args) = self.impl_terms(old, true) else {
                continue;
            };
            let mut subst = HashMap::new();
            if new_args.len() == old_args.len()
                && new_args
                    .iter()
                    .zip(&old_args)
                    .all(|(a, b)| unify(a, b, &mut subst))
            {
                self.record_error(TypeError::OverlappingImpls {
                    what,
                    first: self.impl_target_name(old),
                    second: self.impl_target_name(new),
                    span: new.type_name.span,
                });
                return true;
            }
        }
        false
    }

    /// What an impl is written for, `W<T>` for one covering every instance.
    fn impl_target_name(&self, imp: &ImplDef) -> String {
        match self.instance_parts(&imp.type_name.name) {
            Some((base, args)) => mangle_struct_instance(&base, &args),
            None => imp.type_name.name.clone(),
        }
    }

    /// The argument pattern of a registered impl as terms, its parameters variables of
    /// `side`.
    fn impl_terms(&self, imp: &ImplDef, side: bool) -> Option<Vec<Term>> {
        let (_, args) = self.instance_parts(&imp.type_name.name)?;
        let vars: Vec<&str> = imp.generics.iter().map(|g| g.name.name.as_str()).collect();
        Some(args.iter().map(|a| self.term(a, side, &vars)).collect())
    }

    fn term(&self, ty: &Type, side: bool, vars: &[&str]) -> Term {
        let app = |head: &str, args: Vec<Term>| Term::App(head.to_string(), args);
        match ty {
            Type::Generic(name) if vars.contains(&name.as_str()) => Term::Var(side, name.clone()),
            Type::Struct(name) | Type::Enum(name) => match self.instance_parts(name) {
                Some((base, args)) => app(
                    &base,
                    args.iter().map(|a| self.term(a, side, vars)).collect(),
                ),
                None => app(name, Vec::new()),
            },
            Type::Reference { inner, mutable } => app(
                if *mutable { "&mut" } else { "&" },
                vec![self.term(inner, side, vars)],
            ),
            Type::Slice(inner) => app("[]", vec![self.term(inner, side, vars)]),
            Type::Tuple(elements) => app(
                "()",
                elements.iter().map(|e| self.term(e, side, vars)).collect(),
            ),
            Type::Collection { kind, args } => app(
                &format!("{kind:?}"),
                args.iter().map(|a| self.term(a, side, vars)).collect(),
            ),
            // ponytail: any other type naming a parameter (an array of length `N`, a
            // tensor, a function) is a fresh variable, so overlap is over-reported there,
            // never missed. Decompose it when a program needs those impls side by side.
            other if other.mentions_generic() => Term::Var(side, format!("#{other}")),
            other => app(&other.to_string(), Vec::new()),
        }
    }
}

/// A type as unification sees it: a parameter of one of the two impls, or a head
/// applied to arguments.
#[derive(Clone, PartialEq)]
enum Term {
    Var(bool, String),
    App(String, Vec<Term>),
}

type Subst = HashMap<(bool, String), Term>;

/// Follow bound variables to the term they stand for.
fn walk(term: &Term, subst: &Subst) -> Term {
    let mut term = term.clone();
    while let Term::Var(side, name) = &term {
        match subst.get(&(*side, name.clone())) {
            Some(bound) => term = bound.clone(),
            None => break,
        }
    }
    term
}

fn occurs(side: bool, name: &str, term: &Term, subst: &Subst) -> bool {
    match walk(term, subst) {
        Term::Var(s, n) => s == side && n == name,
        Term::App(_, args) => args.iter().any(|a| occurs(side, name, a, subst)),
    }
}

/// First-order unification: whether one instance matches both terms.
fn unify(a: &Term, b: &Term, subst: &mut Subst) -> bool {
    match (walk(a, subst), walk(b, subst)) {
        (Term::Var(s1, n1), Term::Var(s2, n2)) if s1 == s2 && n1 == n2 => true,
        (Term::Var(side, name), other) | (other, Term::Var(side, name)) => {
            if occurs(side, &name, &other, subst) {
                return false;
            }
            subst.insert((side, name), other);
            true
        }
        (Term::App(f, xs), Term::App(g, ys)) => {
            f == g && xs.len() == ys.len() && xs.iter().zip(&ys).all(|(x, y)| unify(x, y, subst))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn var(side: bool, name: &str) -> Term {
        Term::Var(side, name.to_string())
    }

    fn leaf(name: &str) -> Term {
        Term::App(name.to_string(), Vec::new())
    }

    fn overlap(a: &[Term], b: &[Term]) -> bool {
        let mut subst = Subst::new();
        a.iter().zip(b).all(|(x, y)| unify(x, y, &mut subst))
    }

    #[test]
    fn subset_against_one_instance() {
        let same = [var(false, "T"), var(false, "T")];
        assert!(!overlap(&same, &[leaf("i32"), leaf("f64")]));
        assert!(overlap(&same, &[leaf("i32"), leaf("i32")]));
        assert!(overlap(&same, &[var(true, "A"), var(true, "B")]));
    }

    #[test]
    fn variables_on_both_sides() {
        // `Pair<T, i32>` and `Pair<i32, U>` both match `Pair<i32, i32>`.
        assert!(overlap(
            &[var(false, "T"), leaf("i32")],
            &[leaf("i32"), var(true, "U")]
        ));
        // `Pair<T, Option<T>>` and `Pair<Option<U>, U>` need `T = Option<Option<T>>`.
        let opt = |t: Term| Term::App("Option".to_string(), vec![t]);
        assert!(!overlap(
            &[var(false, "T"), opt(var(false, "T"))],
            &[opt(var(true, "U")), var(true, "U")]
        ));
        // The same name on the two sides is two variables.
        assert!(overlap(
            &[var(false, "T"), leaf("f64")],
            &[leaf("i32"), var(true, "T")]
        ));
    }
}
