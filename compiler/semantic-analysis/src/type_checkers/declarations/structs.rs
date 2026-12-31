//! Struct declarations: field registration, derive validation, and generic
//! struct instantiation.
//!
//! One of the declaration-kind modules under `declarations`; each adds methods
//! to the same `impl TypeChecker` block.

use super::{
    CLONE_TRAIT, COPY_TRAIT, DEBUG_TRAIT, DERIVABLE_TRAITS, DERIVE_ATTRIBUTE, HASHABLE_TRAIT,
    PARTIAL_EQ_TRAIT, mangle_struct_instance,
};
use crate::errors::TypeError;
use crate::type_checkers::TypeChecker;
use crate::type_checkers::resolution::NameSlot;
use crate::types::Type;
use ast_types::{ImplDef, StructDef};
use shared_types::Span;
use std::collections::HashMap;
use std::rc::Rc;

/// How many instances' impls may be registered inside one another: the cap lowering
/// puts on an instantiation chain, so a chain the checker accepts lowers.
const MAX_IMPL_INSTANCE_DEPTH: u32 = 128;

impl TypeChecker {
    /// Whether a struct, enum, newtype or trait already holds `name`. Type names share
    /// one namespace, so a second declaration of a name is refused whatever its kind.
    /// Kinds register in a fixed order (newtypes, enums, traits, structs), and each
    /// checks the kinds before it, so the later declaration in that order is reported.
    pub(crate) fn nominal_name_taken(&self, name: &str) -> bool {
        self.struct_defs.contains_key(name)
            || self.generic_structs.contains_key(name)
            || self.enum_defs.contains_key(name)
            || self.newtype_defs.contains_key(name)
            || self.trait_names.contains(name)
    }

    /// Declare a struct's name, and a generic one's template, before any field resolves, so
    /// a field may name a struct declared after it. Whether the name was free.
    pub(crate) fn predeclare_struct(&mut self, def: &StructDef) -> bool {
        if self.nominal_name_taken(&def.name.name) {
            self.record_error(TypeError::StructAlreadyDefined {
                name: def.name.name.clone(),
                span: def.name.span,
            });
            return false;
        }
        self.struct_defs.insert(def.name.name.clone(), Vec::new());
        self.declared_lifetimes
            .insert(def.name.name.clone(), def.lifetimes.len());
        self.record_visibility(def);
        self.record_derive_intent(def);
        if !def.generics.is_empty() {
            self.generic_structs
                .insert(def.name.name.clone(), Rc::new(def.clone()));
        }
        true
    }

    /// Resolve the field types of a struct [`Self::predeclare_struct`] declared.
    ///
    /// A generic struct is not itself a usable type: each distinct set of type arguments
    /// is monomorphized into a distinct nominal struct on demand. The template's field
    /// types (carrying [`Type::Generic`] placeholders) are stored under the base name so
    /// generic `impl` method bodies resolve `self.field` while being checked abstractly.
    /// Its fields resolve as its own module, so a prelude struct's field gets the
    /// prelude's latitude (`check_key_type`).
    pub(crate) fn resolve_struct_fields(&mut self, def: &StructDef) {
        let outer = match def.generics.is_empty() {
            true => self.current_module,
            false => std::mem::replace(&mut self.current_module, def.module),
        };
        self.enter_generic_scope(&def.generics, &def.lifetimes);
        let mut fields: Vec<(String, Type)> = Vec::new();
        for field in &def.fields {
            if let Some(ty) = self.resolve_type_naming(&field.ty, NameSlot::Top) {
                fields.push((field.name.name.clone(), ty));
            }
        }
        self.exit_generic_scope();
        self.current_module = outer;
        self.struct_defs.insert(def.name.name.clone(), fields);
    }

    /// Substitute the fields of every instance made so far again. A field naming an
    /// instance of a generic struct declared after it (`w: Wrap<i32>`) instantiates it
    /// before the template's own fields resolve, with none.
    pub(crate) fn refresh_early_instances(&mut self) {
        let instances: Vec<(String, (String, Vec<Type>))> = self
            .struct_instances
            .iter()
            .map(|(name, instance)| (name.clone(), instance.clone()))
            .collect();
        for (mangled, (base, args)) in instances {
            let Some(template) = self.generic_structs.get(&base).cloned() else {
                continue;
            };
            let subst: HashMap<String, Type> = template
                .generics
                .iter()
                .map(|gp| gp.name.name.clone())
                .zip(args)
                .collect();
            let template_fields = self.struct_defs.get(&base).cloned().unwrap_or_default();
            let span = template.name.span;
            let fields = template_fields
                .iter()
                .map(|(n, t)| (n.clone(), self.substitute_generic(t, &subst, span)))
                .collect();
            self.struct_defs.insert(mangled, fields);
        }
    }

    /// Record which module a struct was declared in and which of its fields it keeps
    /// private, so a field reached from another module can be rejected.
    pub(super) fn record_visibility(&mut self, def: &StructDef) {
        self.struct_modules
            .insert(def.name.name.clone(), def.module);
        let private: std::collections::HashSet<String> = def
            .fields
            .iter()
            .filter(|f| !f.exported)
            .map(|f| f.name.name.clone())
            .collect();
        if !private.is_empty() {
            self.private_fields.insert(def.name.name.clone(), private);
        }
    }

    /// Record the `@derive(...)` intent declared on a struct, rejecting any argument
    /// that names no derivable trait.
    ///
    /// `Copy` implies `Clone` (a Copy type is trivially cloneable), matching Rust. A
    /// name outside the derivable set is a diagnostic: a derive that quietly does
    /// nothing is worse than one that refuses, because the program then compiles
    /// against behavior it does not have.
    pub(super) fn record_derive_intent(&mut self, def: &StructDef) {
        let mut derived: Vec<&str> = Vec::new();
        for attr in &def.attributes {
            if attr.name.name != DERIVE_ATTRIBUTE {
                continue;
            }
            for arg in &attr.args {
                let name = arg.name.as_str();
                let Some(known) = DERIVABLE_TRAITS.iter().find(|d| **d == name) else {
                    self.record_error(TypeError::UnknownDerive {
                        name: name.to_string(),
                        derivable: DERIVABLE_TRAITS.join(", "),
                        span: arg.span,
                    });
                    continue;
                };
                if derived.contains(known) {
                    self.record_error(TypeError::DuplicateDerive {
                        struct_name: def.name.name.clone(),
                        name: name.to_string(),
                        span: arg.span,
                    });
                    continue;
                }
                derived.push(known);
            }
        }
        let struct_name = &def.name.name;
        for name in derived {
            let set = match name {
                COPY_TRAIT => &mut self.copy_structs,
                CLONE_TRAIT => &mut self.clone_structs,
                DEBUG_TRAIT => &mut self.debug_structs,
                PARTIAL_EQ_TRAIT => &mut self.partial_eq_structs,
                _ => &mut self.hashable_structs,
            };
            set.insert(struct_name.clone());
            if name == COPY_TRAIT {
                self.clone_structs.insert(struct_name.clone());
            }
        }
    }

    /// Validate `@derive(Debug)`, `@derive(Clone)`, `@derive(PartialEq)` and
    /// `@derive(Hashable)`: every field must itself be handled by the same derived rule.
    ///
    /// A derive generates code over the fields, so it can only reach a field whose type
    /// the generated code knows how to handle: a scalar, `string`, another struct carrying
    /// the same derive, or a type implementing the trait by hand, whose own method the
    /// generated code calls. Run after every impl is registered, so a field naming a
    /// type declared or implemented later still resolves.
    pub(crate) fn validate_field_derives(&mut self, def: &StructDef) {
        let spans: HashMap<String, Span> = def
            .fields
            .iter()
            .map(|f| (f.name.name.clone(), f.span))
            .collect();
        self.validate_derived_fields_of(&def.name.name, &def.name.name, |name| {
            spans.get(name).copied().unwrap_or(def.name.span)
        });
    }

    /// [`Self::validate_field_derives`] for the generic-struct instance `instance` of
    /// `template`, reported against the template's name at `span`.
    pub(crate) fn validate_instance_derives(&mut self, instance: &str, template: &str, span: Span) {
        self.validate_derived_fields_of(instance, template, |_| span);
    }

    /// The field rule behind [`Self::validate_field_derives`], applied to whichever
    /// registered field list `registered` names and reported against `reported`.
    ///
    /// The two names differ for a monomorphized instance: its fields live under the
    /// mangled key, while the diagnostic must name the struct the programmer wrote.
    fn validate_derived_fields_of(
        &mut self,
        registered: &str,
        reported: &str,
        span_of: impl Fn(&str) -> Span,
    ) {
        let debug = self.debug_structs.contains(registered);
        let partial_eq = self.partial_eq_structs.contains(registered);
        let hashable = self.hashable_structs.contains(registered);
        // `Copy` reports its own fields, and every `Copy` field is cloned by the copy.
        let clone = self.clone_structs.contains(registered)
            && !self.is_type_copy(&Type::Struct(registered.to_string()));
        if !debug && !partial_eq && !clone && !hashable {
            return;
        }
        // Collect offenders first to avoid borrowing `self` mutably while iterating fields.
        let mut offenders: Vec<(&'static str, String, Type, String, Span)> = Vec::new();
        if let Some(fields) = self.struct_defs.get(registered) {
            for (field_name, field_ty) in fields {
                let span = span_of(field_name);
                // A derive can only ever be added to a struct, so the "derive it too"
                // remedy is offered only when the offending field IS one; for any other
                // type there is nothing to put the attribute on.
                let derivable = matches!(field_ty, Type::Struct(_));
                // A shared reference meets `Debug`, `Hashable` and `PartialEq` by
                // forwarding to its referent, so the field is judged by what it points at.
                let read = match field_ty {
                    Type::Reference {
                        mutable: false,
                        inner,
                    } => inner.as_ref(),
                    other => other,
                };
                if debug
                    && !self.is_debug_renderable(read)
                    && !self.implements_by_hand(read, DEBUG_TRAIT)
                {
                    let reason = if derivable {
                        "renders no debug form; give it `@derive(Debug)` too"
                    } else {
                        "renders no debug form, and no derive applies to that type"
                    };
                    offenders.push((
                        DEBUG_TRAIT,
                        field_name.clone(),
                        field_ty.clone(),
                        reason.to_string(),
                        span,
                    ));
                }
                if clone
                    && !self.is_derived_cloneable(field_ty)
                    && !self.implements_by_hand(field_ty, CLONE_TRAIT)
                {
                    // A struct that derives `Clone` is never an offender here: if it owns a
                    // buffer, its own derive is the one refused.
                    let reason = if derivable {
                        "has no `.clone()`; give it `@derive(Clone)` too"
                    } else if matches!(field_ty, Type::Reference { mutable: true, .. }) {
                        "is an exclusive borrow, and a `.clone()` would duplicate it"
                    } else {
                        "owns a buffer that a derived `.clone()` cannot copy yet; write `impl Clone` by hand"
                    };
                    offenders.push((
                        CLONE_TRAIT,
                        field_name.clone(),
                        field_ty.clone(),
                        reason.to_string(),
                        span,
                    ));
                }
                if hashable
                    && !self.is_derived_hashable(read)
                    && !self.implements_by_hand(read, HASHABLE_TRAIT)
                {
                    let reason = if derivable {
                        "has no hash; give it `@derive(Hashable)` too"
                    } else {
                        "has no hash: only integers, `bool`, `char`, `string` and `@derive(Hashable)` structs do"
                    };
                    offenders.push((
                        HASHABLE_TRAIT,
                        field_name.clone(),
                        field_ty.clone(),
                        reason.to_string(),
                        span,
                    ));
                }
                if partial_eq
                    && !self.is_derived_comparable(read)
                    && !self.implements_by_hand(read, PARTIAL_EQ_TRAIT)
                {
                    let reason = if derivable {
                        "has no field-wise equality; give it `@derive(PartialEq)` too"
                    } else {
                        "has no field-wise equality, and no derive applies to that type"
                    };
                    offenders.push((
                        PARTIAL_EQ_TRAIT,
                        field_name.clone(),
                        field_ty.clone(),
                        reason.to_string(),
                        span,
                    ));
                }
            }
        }
        for (trait_name, field_name, field_type, reason, span) in offenders {
            self.record_error(TypeError::DeriveFieldUnsupported {
                struct_name: reported.to_string(),
                trait_name: trait_name.to_string(),
                field_name,
                field_type,
                reason,
                span,
            });
        }
    }

    /// Whether `ty` implements `trait_name` through an `impl` block, whose method a
    /// derive calls on a field of that type. A `PartialEq` impl counts only when it
    /// compares the type with itself, the call the derived `==` makes.
    pub(crate) fn implements_by_hand(&self, ty: &Type, trait_name: &str) -> bool {
        if !matches!(ty, Type::Struct(_) | Type::Enum(_)) {
            return false;
        }
        self.type_implements_trait(ty, trait_name)
            && (trait_name != PARTIAL_EQ_TRAIT
                || self
                    .binary_operator_methods(ty, ast_types::BinaryOp::Equal)
                    .first()
                    .is_none_or(|method| {
                        method.rhs.as_ref().is_none_or(|rhs| rhs.referent() == ty)
                    }))
    }

    /// Validate that a struct deriving `Copy` has only `Copy` fields.
    ///
    /// Emits a `CopyDeriveNonCopyField` error for each offending field. Run after all
    /// structs are registered so a field whose type is another struct resolves regardless
    /// of declaration order.
    pub(crate) fn validate_copy_derive(&mut self, def: &StructDef) {
        if !self.declares_copy(&def.name.name) {
            return;
        }
        // Collect offenders first to avoid borrowing `self` mutably while iterating fields.
        let mut offenders: Vec<(String, Type, Span)> = Vec::new();
        if let Some(fields) = self.struct_defs.get(&def.name.name) {
            for (field_name, field_ty) in fields {
                // A field mentioning `T` defers to each instance: the type argument a
                // construction site supplies is checked for `Copy` where it is written.
                if !field_ty.mentions_generic() && !self.is_type_copy(field_ty) {
                    let span = def
                        .fields
                        .iter()
                        .find(|f| &f.name.name == field_name)
                        .map(|f| f.span)
                        .unwrap_or(def.name.span);
                    offenders.push((field_name.clone(), field_ty.clone(), span));
                }
            }
        }
        for (field_name, field_type, span) in offenders {
            self.record_error(TypeError::CopyDeriveNonCopyField {
                struct_name: def.name.name.clone(),
                field_name,
                field_type,
                span,
            });
        }
    }

    /// Register a generic `impl` template, e.g. `impl<T> Wrapper<T>`.
    ///
    /// The method signatures are registered under the base struct name (with the
    /// impl's type parameters in scope, so `T` resolves to a placeholder) by reusing
    /// the ordinary impl-registration path; the block is also stored so instantiating
    /// the struct can materialize each method for a concrete instance.
    pub(crate) fn register_generic_impl(&mut self, def: &ImplDef) {
        let base = def.type_name.name.clone();
        let is_enum = self.generic_enums.contains_key(&base);
        if !is_enum && !self.generic_structs.contains_key(&base) {
            self.record_error(TypeError::UnknownStruct {
                name: base.clone(),
                span: def.type_name.span,
            });
            return;
        }
        // An impl naming the declaration's parameters as declared covers every instance
        // and is checked against the template. Any other argument list (one instance, a
        // subset, renamed or reordered parameters) is a pattern: its body is checked
        // against the instance its arguments spell, and only matching instances get it.
        let declared: Vec<ast_types::GenericParam> = if is_enum {
            self.generic_enums.get(&base).map(|d| d.generics.clone())
        } else {
            self.generic_structs.get(&base).map(|d| d.generics.clone())
        }
        .unwrap_or_default();
        let template: Vec<String> = declared.iter().map(|g| g.name.name.clone()).collect();
        let as_declared = def.type_args.len() == template.len()
            && def.type_args.iter().zip(&template).all(|(arg, name)| {
                matches!(arg, ast_types::Type::Named(ident)
                    if &ident.name == name && def.generics.iter().any(|g| &g.name.name == name))
            });
        // The type's extent parameter takes a size parameter, so a const one is refused here.
        for declared in declared
            .iter()
            .filter(|g| matches!(g.kind, ast_types::GenericParamKind::Extent))
        {
            if let Some(gp) = def
                .generics
                .iter()
                .find(|g| g.name.name == declared.name.name)
                && matches!(gp.kind, ast_types::GenericParamKind::Const(_))
            {
                self.record_error(TypeError::ConstParamSizes {
                    name: gp.name.name.clone(),
                    what: "the type's extent",
                    span: gp.name.span,
                });
            }
        }
        self.enter_generic_scope(&def.generics, &def.lifetimes);
        // Read before the methods are registered, so these are the impl's bounds alone.
        let bounds = self.generic_bounds.clone();
        let stored = if as_declared {
            Some(def.clone())
        } else {
            self.pattern_impl(def)
        };
        let Some(stored) = stored.filter(|stored| !self.overlaps_earlier_impl(&base, stored))
        else {
            self.exit_generic_scope();
            return;
        };
        // A pattern impl's template is the instance it spells, under that name.
        let key = stored.type_name.name.clone();
        if !bounds.is_empty() {
            for method in &def.methods {
                self.impl_bounds
                    .insert(format!("{}__{}", key, method.name.name), bounds.clone());
            }
        }
        let _ = self.register_impl(&stored);
        self.exit_generic_scope();
        self.generic_impls
            .entry(base.clone())
            .or_default()
            .push(Rc::new(stored));

        // An enum instance can already exist here: a struct field or another enum's
        // payload naming `Tree<i32>` is resolved in the declaration pass, before any impl
        // is registered, and the instance would otherwise never learn these methods.
        if is_enum {
            let existing: Vec<(String, Vec<Type>)> = self
                .enum_instances
                .iter()
                .filter(|(_, (b, _))| *b == base)
                .map(|(mangled, (_, args))| (mangled.clone(), args.clone()))
                .collect();
            for (mangled, args) in existing {
                self.instantiate_impls_for(&base, &mangled, &args, def.type_name.span);
            }
        }
    }

    /// Type-check a generic `impl` block's method bodies once, abstractly:
    /// the impl's type parameters are in scope, so a field typed `T` resolves to a
    /// placeholder: exactly the soundness contract of a bounds-free type parameter.
    ///
    /// A pattern impl is checked as registered, against the instance it spells. An impl
    /// registration refused has no body to check.
    pub(crate) fn check_generic_impl(&mut self, def: &ImplDef) {
        let Some(stored) = self
            .generic_impls
            .get(&def.type_name.name)
            .and_then(|impls| impls.iter().find(|imp| imp.span == def.span))
            .cloned()
        else {
            return;
        };
        self.enter_generic_scope(&def.generics, &def.lifetimes);
        self.check_impl(&stored);
        self.exit_generic_scope();
    }

    /// Materialize a monomorphized instance of a generic struct with concrete type
    /// arguments, registering its concrete fields and impl methods on demand,
    /// and return its distinct nominal [`Type::Struct`]. Idempotent per instance.
    pub(crate) fn instantiate_generic_struct(
        &mut self,
        base: &str,
        args: &[Type],
        span: Span,
    ) -> Type {
        let template = match self.generic_structs.get(base) {
            Some(t) => t.clone(),
            None => {
                self.record_error(TypeError::NotAGenericType {
                    name: base.to_string(),
                    span,
                });
                return Type::Unknown;
            }
        };
        if args.len() != template.generics.len() {
            self.record_error(TypeError::GenericArgCountMismatch {
                name: base.to_string(),
                expected: template.generics.len(),
                found: args.len(),
                span,
            });
            return Type::Unknown;
        }

        let mangled = mangle_struct_instance(base, args);
        if !self.struct_instances.contains_key(&mangled) {
            self.struct_instances
                .insert(mangled.clone(), (base.to_string(), args.to_vec()));
            let mut subst: HashMap<String, Type> = HashMap::new();
            for (gp, arg) in template.generics.iter().zip(args.iter()) {
                // Validate each argument's kind: a const parameter takes a value, a
                // shape parameter a shape, a type parameter a type.
                // A generic method's own parameter is out of scope while an instance of its
                // `impl` is registered, and was checked with the method.
                let open = matches!(arg, Type::Generic(name)
                    if !self.generic_scope.contains(name) && !self.const_scope.contains_key(name));
                let expected = generic_arg_kind(&gp.kind);
                if !open && !matches!(arg, Type::Unknown) && self.arg_kind(arg) != expected {
                    self.record_error(TypeError::TurbofishKindMismatch {
                        param: gp.name.name.clone(),
                        expected: expected.to_string(),
                        span,
                    });
                }
                subst.insert(gp.name.name.clone(), arg.clone());
            }

            // Value predicates (`where N > 0`) hold against the concrete const values.
            self.check_where_predicates(&template.where_predicates, &subst);

            let template_fields = self.struct_defs.get(base).cloned().unwrap_or_default();
            let concrete_fields: Vec<(String, Type)> = template_fields
                .iter()
                .map(|(n, t)| (n.clone(), self.substitute_generic(t, &subst, span)))
                .collect();
            self.struct_defs.insert(mangled.clone(), concrete_fields);

            // A monomorphized instance is the template's struct, so it inherits the
            // template's module and its private fields verbatim.
            if let Some(module) = self.struct_modules.get(base).copied() {
                self.struct_modules.insert(mangled.clone(), module);
            }
            if let Some(private) = self.private_fields.get(base).cloned() {
                self.private_fields.insert(mangled.clone(), private);
            }

            // `Copy` is not inherited here: `struct_copies` decides it per instance.
            if self.clone_structs.contains(base) {
                self.clone_structs.insert(mangled.clone());
            }
            if self.debug_structs.contains(base) {
                self.debug_structs.insert(mangled.clone());
            }
            if self.partial_eq_structs.contains(base) {
                self.partial_eq_structs.insert(mangled.clone());
            }
            if self.hashable_structs.contains(base) {
                self.hashable_structs.insert(mangled.clone());
            }
            // The template's own fields are type parameters, which no derive rule can
            // judge; the concrete substitution is the first point at which it can, once
            // the impls a field may implement the trait through are registered.
            match &mut self.deferred_instance_derives {
                Some(pending) => pending.push((mangled.clone(), base.to_string(), span)),
                None => self.validate_instance_derives(&mangled, base, span),
            }

            self.instantiate_impls_for(base, &mangled, args, span);
        } else if self.registering_instances.is_empty() {
            // A path naming the instance outside any registration is a use of it.
            self.ensure_deferred_impls(&Type::Struct(mangled.clone()));
        }

        Type::Struct(mangled)
    }

    /// Whether every concrete argument of an instance meets the bounds of the impl that
    /// declares `methods`. Arguments that still mention a type parameter count as met.
    pub(super) fn instance_meets_impl_bounds(
        &self,
        base: &str,
        methods: &[ast_types::MethodDef],
        impl_subst: &HashMap<String, Type>,
    ) -> bool {
        let Some(bounds) = methods
            .first()
            .and_then(|m| self.impl_bounds.get(&format!("{}__{}", base, m.name.name)))
        else {
            return true;
        };
        bounds.iter().all(|(param, param_bounds)| {
            let Some(concrete) = impl_subst.get(param) else {
                return true;
            };
            self.mentions_type_parameter(concrete)
                || param_bounds.iter().all(|b| {
                    !self.is_checkable_bound(&b.trait_name)
                        || self.satisfies_bound(concrete, &b.trait_name)
                })
        })
    }

    /// Register the methods of every generic `impl` of `base` for the concrete
    /// instance `mangled`, substituting the impl's type parameters (mapped positionally
    /// from the impl's type arguments to the struct's concrete arguments) into each
    /// method signature, which turns the receiver's template type into the instance.
    ///
    /// An instance born while a smaller instance of the same template registers is a
    /// level of a chain like `wrap(self) -> W<W<I>>`: it leaves the impls
    /// [`Self::is_deferrable`] names to [`Self::ensure_deferred_impls`], so the chain
    /// stops at the levels the program uses. It still takes their conformances, which
    /// the bounds of the next level read. A growing chain is longer by name at every
    /// level.
    pub(crate) fn instantiate_impls_for(
        &mut self,
        base: &str,
        mangled: &str,
        args: &[Type],
        span: Span,
    ) {
        let Some(impls) = self.generic_impls.get(base).cloned() else {
            return;
        };
        let nested = self
            .registering_instances
            .iter()
            .any(|(b, m)| b == base && mangled.len() > m.len());
        let impls = if nested {
            self.deferred_impls
                .insert(mangled.to_string(), (base.to_string(), args.to_vec(), span));
            let (deferred, now): (Vec<_>, Vec<_>) =
                impls.into_iter().partition(|i| self.is_deferrable(i));
            for imp in &deferred {
                if let Some(impl_subst) = self.impl_subst_for(imp, base, args, span) {
                    self.record_conformance(imp, mangled, &impl_subst);
                }
            }
            now
        } else {
            impls
        };
        self.register_nested(&impls, base, mangled, args, span);
    }

    /// Whether a nested level leaves `imp` waiting for a use: an inherent block, or a
    /// trait impl whose signatures build a larger instance. Every other trait impl is
    /// registered at once, since a destructor or an operator is reached without a call.
    fn is_deferrable(&self, imp: &ImplDef) -> bool {
        if imp.trait_name.is_none() {
            return true;
        }
        let signatures = imp.methods.iter().flat_map(|m| {
            let params = m.params.iter().map(|p| &p.ty);
            params.chain(&m.return_type)
        });
        let assoc = imp.assoc_types.iter().chain(&imp.inherited_assoc);
        signatures
            .chain(assoc.map(|(_, ty)| ty))
            .any(|ty| self.grows(ty))
    }

    /// Whether `ty` applies a generic struct, or a generic type with impls, to an
    /// argument built from something else (`W<W<I>>`, `W<(I, I)>`, `Wrapper<Self>`).
    /// A struct counts without impls, since its fields may name a larger instance;
    /// `Option<(I, I)>` does not.
    fn grows(&self, ty: &ast_types::Type) -> bool {
        use ast_types::{GenericArg, Type as Ast};
        match ty {
            Ast::Generic { name, args, .. } => args.iter().any(|arg| {
                let GenericArg::Type(arg) = arg else {
                    return false;
                };
                let built = !matches!(arg, Ast::Named(id) if id.name != "Self");
                let reaches = self.generic_impls.contains_key(&name.name)
                    || self.generic_structs.contains_key(&name.name);
                (built && reaches) || self.grows(arg)
            }),
            Ast::Reference { inner, .. } => self.grows(inner),
            Ast::Array { element, .. } | Ast::Slice { element, .. } => self.grows(element),
            Ast::Tuple { elements, .. } => elements.iter().any(|t| self.grows(t)),
            Ast::Function { params, ret, .. } => {
                params.iter().any(|t| self.grows(t)) || self.grows(ret)
            }
            Ast::Named(_) | Ast::ImplTrait { .. } | Ast::DynTrait { .. } | Ast::Tensor { .. } => {
                false
            }
        }
    }

    /// Register the impls `ty`'s instance left waiting, now that a use names its type.
    pub(crate) fn ensure_deferred_impls(&mut self, ty: &Type) {
        if self.deferred_impls.is_empty() {
            return;
        }
        let (Type::Struct(name) | Type::Enum(name)) = ty.referent() else {
            return;
        };
        let Some((base, args, span)) = self.deferred_impls.remove(name) else {
            return;
        };
        let name = name.clone();
        let impls: Vec<Rc<ImplDef>> = self
            .generic_impls
            .get(&base)
            .into_iter()
            .flatten()
            .filter(|i| self.is_deferrable(i))
            .cloned()
            .collect();
        self.register_nested(&impls, &base, &name, &args, span);
    }

    /// Register `impls` for `mangled` inside the instances already registering, past
    /// the depth cap a chain through trait impls still meets.
    fn register_nested(
        &mut self,
        impls: &[Rc<ImplDef>],
        base: &str,
        mangled: &str,
        args: &[Type],
        span: Span,
    ) {
        if self.registering_instances.len() >= MAX_IMPL_INSTANCE_DEPTH as usize {
            self.record_error(TypeError::InstantiationTooDeep {
                name: base.to_string(),
                limit: MAX_IMPL_INSTANCE_DEPTH,
                span,
            });
            return;
        }
        self.registering_instances
            .push((base.to_string(), mangled.to_string()));
        self.register_instance_impls(impls, base, mangled, args, span);
        self.registering_instances.pop();
    }

    /// [`Self::register_nested`] past its depth check.
    fn register_instance_impls(
        &mut self,
        impls: &[Rc<ImplDef>],
        base: &str,
        mangled: &str,
        args: &[Type],
        span: Span,
    ) {
        for imp in impls {
            let Some(impl_subst) = self.impl_subst_for(imp, base, args, span) else {
                continue;
            };
            for method in &imp.methods {
                let base_key = format!("{}__{}", imp.type_name.name, method.name.name);
                let inst_key = format!("{}__{}", mangled, method.name.name);
                if self.functions.contains_key(&inst_key) {
                    continue;
                }
                let Some(sig) = self.functions.get(&base_key).cloned() else {
                    continue;
                };
                let inst_sig = self.substitute_generic(&sig, &impl_subst, span);
                self.functions.insert(inst_key.clone(), inst_sig);
                if self.self_borrowing_methods.contains(&base_key) {
                    let _ = self.self_borrowing_methods.insert(inst_key.clone());
                }
                if let Some(mut own) = self.generic_methods.get(&base_key).cloned() {
                    // A method bound may constrain an associated type to the impl's `T`,
                    // which this instance has fixed.
                    for bound in own.bounds.values_mut().flatten() {
                        for (_, ty) in &mut bound.assoc {
                            *ty = self.substitute_generic(ty, &impl_subst, span);
                        }
                    }
                    self.generic_methods.insert(inst_key.clone(), own);
                }
                if self.mut_self_methods.contains(&base_key) {
                    self.mut_self_methods.insert(inst_key.clone());
                }
                if self.consuming_self_methods.contains(&base_key) {
                    self.consuming_self_methods.insert(inst_key.clone());
                }
                self.impl_methods
                    .entry(mangled.to_string())
                    .or_default()
                    .insert(method.name.name.clone(), inst_key);
                if let Some(trait_name) = &imp.trait_name {
                    // The template's impl already reported a repeated argument list.
                    let _ =
                        self.record_operator_method(&trait_name.name, mangled, &method.name.name);
                }
            }

            if !self.record_conformance(imp, mangled, &impl_subst) {
                continue;
            }
            let Some(trait_ident) = &imp.trait_name else {
                continue;
            };
            let key = (trait_ident.name.clone(), imp.type_name.name.clone());
            if let Some(bindings) = self.impl_assoc.get(&key).cloned() {
                let concrete: HashMap<String, Type> = bindings
                    .iter()
                    .map(|(n, t)| (n.clone(), self.substitute_generic(t, &impl_subst, span)))
                    .collect();
                self.impl_assoc
                    .insert((key.0, mangled.to_string()), concrete);
            }
        }
    }

    /// Record that `mangled` implements the trait `imp` implements for its template,
    /// when its arguments meet the impl's bounds. Without this a generic iterator
    /// adapter would satisfy `Iterator` under its base name only, and no `for` head
    /// over an instance of it could find its `Item`.
    fn record_conformance(
        &mut self,
        imp: &ImplDef,
        mangled: &str,
        impl_subst: &HashMap<String, Type>,
    ) -> bool {
        let Some(trait_ident) = &imp.trait_name else {
            return false;
        };
        // `impl<T: Show> Show for Cell<T>` makes `Cell<N>` a `Show` only when `N` is
        // one. An argument still naming a type parameter is undecided here and keeps
        // the conformance; its own bound is checked where it is used.
        let met = self.instance_meets_impl_bounds(&imp.type_name.name, &imp.methods, impl_subst);
        if met {
            self.trait_impls
                .insert((trait_ident.name.clone(), mangled.to_string()));
        }
        met
    }
}

/// The impl's type parameters bound to the instance's arguments, positionally.
pub(super) fn instance_impl_subst(imp: &ImplDef, args: &[Type]) -> HashMap<String, Type> {
    let mut subst = HashMap::new();
    for (ta, arg) in imp.type_args.iter().zip(args) {
        if let ast_types::Type::Named(id) = ta
            && imp.generics.iter().any(|g| g.name.name == id.name)
        {
            subst.insert(id.name.clone(), arg.clone());
        }
    }
    subst
}

/// The kind of argument a generic parameter takes, as a diagnostic names it.
pub(crate) fn generic_arg_kind(kind: &ast_types::GenericParamKind) -> &'static str {
    match kind {
        ast_types::GenericParamKind::Const(_) | ast_types::GenericParamKind::Extent => "const",
        ast_types::GenericParamKind::Shape => "shape",
        ast_types::GenericParamKind::Type => "type",
    }
}

impl TypeChecker {
    /// The kind of a resolved generic argument. A parameter in scope passed on is
    /// `Type::Generic` whatever its kind, so its declaration decides.
    pub(crate) fn arg_kind(&self, arg: &Type) -> &'static str {
        match arg {
            Type::ConstValue(_) | Type::Extent(_) => "const",
            Type::Shape(_) => "shape",
            Type::Generic(name) => match self.const_scope.get(name) {
                Some(Type::Shape(_)) => "shape",
                Some(_) => "const",
                None => "type",
            },
            _ => "type",
        }
    }
}
