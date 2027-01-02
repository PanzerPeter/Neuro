//! The impls of a generic type on one of its instances: which apply, when each is registered,
//! and the HIR items emitted for them.

use std::rc::Rc;

use ast_types::ImplDef;
use neuro_hir::{HirImpl, HirItem, HirType};

use crate::{ImplSet, Lowerer, LoweringError};

use super::split_mono_args;

impl Lowerer {
    /// The impl's parameters bound for the instance whose arguments `subst` and
    /// `const_subst` hold under the declaration's parameter names, or `None` when the
    /// instance is not one the impl covers. Mirrors the checker: the impl's arguments
    /// (`W<T>`, `W<i32>`, `Pair<T, T>`) bind its parameters, then must spell the
    /// instance exactly.
    pub(crate) fn impl_coverage(
        &mut self,
        imp: &ImplDef,
        base_generics: &[ast_types::GenericParam],
        subst: &std::collections::HashMap<String, HirType>,
        const_subst: &std::collections::HashMap<String, u64>,
    ) -> Option<(
        std::collections::HashMap<String, HirType>,
        std::collections::HashMap<String, u64>,
    )> {
        let names: std::collections::HashSet<String> =
            imp.generics.iter().map(|g| g.name.name.clone()).collect();
        let mut types = std::collections::HashMap::new();
        let mut consts = const_subst.clone();
        for (ta, gp) in imp.type_args.iter().zip(base_generics) {
            if let Some(value) = const_subst.get(&gp.name.name) {
                let ast_types::Type::Named(id) = ta else {
                    return None;
                };
                let bound = if names.contains(&id.name) {
                    *consts.entry(id.name.clone()).or_insert(*value)
                } else {
                    id.name.parse::<u64>().ok()?
                };
                if bound != *value {
                    return None;
                }
            } else {
                let concrete = subst.get(&gp.name.name)?;
                self.unify_ast_hir(ta, concrete, &names, &names, &mut types, &mut consts);
            }
        }
        let saved_ty = std::mem::replace(&mut self.type_subst, types.clone());
        let saved_c = std::mem::replace(&mut self.const_subst, consts.clone());
        let exact = imp.type_args.iter().zip(base_generics).all(|(ta, gp)| {
            subst
                .get(&gp.name.name)
                .is_none_or(|concrete| self.resolve_type(ta).ok().as_ref() == Some(concrete))
        });
        self.type_subst = saved_ty;
        self.const_subst = saved_c;
        exact.then_some((types, consts))
    }

    /// `subst` with the impl's associated types bound under it as `Self::Name`, as
    /// [`Self::enter_impl_assoc`] binds them for a plain impl: a generic impl's methods
    /// are resolved per instance, so its `type Item = T` resolves per instance too.
    pub(super) fn with_impl_assoc(
        &mut self,
        imp: &ImplDef,
        subst: std::collections::HashMap<String, HirType>,
    ) -> Result<std::collections::HashMap<String, HirType>, LoweringError> {
        let saved = std::mem::replace(&mut self.type_subst, subst);
        let entered = self.enter_impl_assoc(imp);
        let bound = std::mem::replace(&mut self.type_subst, saved);
        entered?;
        Ok(bound)
    }

    /// Which impls a new instance registers now. A larger instance of a template, born
    /// while one of its instances registers or emits, is a level of a chain like
    /// `wrap(self) -> W<W<I>>`: it leaves the impls [`Self::is_deferrable`] names for
    /// [`Self::ensure_deferred_impls`], so the chain stops at the levels the program
    /// uses. It still takes their conformances, which the bounds of the next level
    /// read. A growing chain is longer by name at every level.
    pub(super) fn born_impls(&mut self, base: &str, mangled: &str, chain: crate::Chain) -> ImplSet {
        let nested = self
            .instance_stack
            .iter()
            .any(|(b, m)| b == base && mangled.len() > m.len());
        if !nested {
            return ImplSet::All;
        }
        let deferred = crate::Deferred {
            chain,
            taken: std::collections::HashSet::new(),
        };
        self.deferred_impls.insert(mangled.to_string(), deferred);
        let conformances: Vec<String> = self
            .generic_impls
            .get(base)
            .into_iter()
            .flatten()
            .filter(|imp| self.is_deferrable(imp))
            .filter_map(|imp| Some(imp.trait_name.as_ref()?.name.clone()))
            .collect();
        for trait_name in conformances {
            self.trait_impls.insert((trait_name, mangled.to_string()));
        }
        ImplSet::Eager
    }

    /// Whether `which` registers and emits `imp`.
    fn covers(&self, which: &ImplSet, imp: &ImplDef) -> bool {
        match which {
            ImplSet::All => true,
            ImplSet::Eager => !self.is_deferrable(imp),
            ImplSet::Method(_) => {
                self.is_deferrable(imp)
                    && imp
                        .methods
                        .iter()
                        .any(|m| which.covers_method(&m.name.name))
            }
            ImplSet::Rest(_) => self.is_deferrable(imp),
        }
    }

    /// Whether a nested level leaves `imp` waiting for a use: an inherent block, or a
    /// trait impl whose signatures build a larger instance. Every other trait impl is
    /// registered at once, since a destructor or an operator is reached without a call.
    /// Mirrors the checker.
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

    /// Register and queue every impl the instance `ty` names left waiting, now that a
    /// value of it is used.
    pub(crate) fn ensure_deferred_impls(&mut self, ty: &HirType) -> Result<(), LoweringError> {
        if self.deferred_impls.is_empty() {
            return Ok(());
        }
        let (HirType::Struct(mangled) | HirType::Enum(mangled)) = ty.referent() else {
            return Ok(());
        };
        let Some(deferred) = self.deferred_impls.remove(mangled) else {
            return Ok(());
        };
        self.queue_deferred(
            mangled.clone(),
            deferred.chain,
            ImplSet::Rest(deferred.taken),
        )
    }

    /// Register and queue the one deferred method `method` of the instance `ty` names,
    /// for a call or a path. Only that method: its siblings may build the next level,
    /// whose own bodies would ask again without end.
    pub(crate) fn ensure_deferred_method(
        &mut self,
        ty: &HirType,
        method: &str,
    ) -> Result<(), LoweringError> {
        let (HirType::Struct(mangled) | HirType::Enum(mangled)) = ty.referent() else {
            return Ok(());
        };
        let Some(deferred) = self.deferred_impls.get_mut(mangled) else {
            return Ok(());
        };
        if !deferred.taken.insert(method.to_string()) {
            return Ok(());
        }
        let chain = deferred.chain;
        self.queue_deferred(mangled.clone(), chain, ImplSet::Method(method.to_string()))
    }

    fn queue_deferred(
        &mut self,
        mangled: String,
        chain: crate::Chain,
        impls: ImplSet,
    ) -> Result<(), LoweringError> {
        let (base, args) = match self.instance_args(&mangled) {
            Some((base, args)) => (base.to_string(), args.to_vec()),
            None => return Err(LoweringError::UnresolvedType { name: mangled }),
        };
        let (subst, const_subst) = split_mono_args(&self.template_generics(&base), &args);
        self.register_instance_methods(&base, &mangled, &subst, &const_subst, &impls)?;
        self.mono_deferred_pending.push(crate::MonoStruct {
            chain,
            base,
            mangled,
            subst,
            const_subst,
            impls,
        });
        Ok(())
    }

    /// Register the signature of every method of each generic `impl` of `base` in
    /// `which` for the concrete instance `mangled`, so calls on the instance resolve.
    pub(super) fn register_instance_methods(
        &mut self,
        base: &str,
        mangled: &str,
        subst: &std::collections::HashMap<String, HirType>,
        const_subst: &std::collections::HashMap<String, u64>,
        which: &ImplSet,
    ) -> Result<(), LoweringError> {
        self.instance_stack
            .push((base.to_string(), mangled.to_string()));
        let registered = self.register_impls_of(base, mangled, subst, const_subst, which);
        self.instance_stack.pop();
        registered
    }

    /// [`Self::register_instance_methods`] inside its stack entry.
    fn register_impls_of(
        &mut self,
        base: &str,
        mangled: &str,
        subst: &std::collections::HashMap<String, HirType>,
        const_subst: &std::collections::HashMap<String, u64>,
        which: &ImplSet,
    ) -> Result<(), LoweringError> {
        let impls = self.generic_impls.get(base).cloned().unwrap_or_default();
        let base_generics = self.template_generics(base);
        let self_ty = self.impl_target_type(mangled)?;
        for imp in &impls {
            if !self.covers(which, imp) {
                continue;
            }
            let Some((impl_subst, impl_consts)) =
                self.impl_coverage(imp, &base_generics, subst, const_subst)
            else {
                continue;
            };
            let const_subst = &impl_consts;
            let impl_subst = self.with_impl_assoc(imp, impl_subst)?;
            let saved_ty = std::mem::replace(&mut self.type_subst, impl_subst.clone());
            self.record_trait_assoc(imp, mangled);
            self.type_subst = saved_ty;
            for method in &imp.methods {
                if !which.covers_method(&method.name.name) {
                    continue;
                }
                if method.self_param == Some(ast_types::SelfParam::RefMut) {
                    self.mut_self_method_names.insert(method.name.name.clone());
                }
                let inst_key = format!("{}__{}", mangled, method.name.name);
                if self.functions.contains_key(&inst_key)
                    || self.generic_methods.contains_key(&inst_key)
                {
                    continue;
                }
                if !method.generics.is_empty() {
                    let template = crate::GenericMethod {
                        type_name: mangled.to_string(),
                        self_type: self_ty.clone(),
                        def: method.clone(),
                        grad_result: self
                            .written_grad_results
                            .method(imp, &method.name.name)
                            .cloned(),
                        subst: impl_subst.clone(),
                        const_subst: const_subst.clone(),
                        const_types: self.const_param_types(&base_generics)?,
                    };
                    self.generic_methods.insert(inst_key, Rc::new(template));
                    continue;
                }
                let saved_ty = std::mem::replace(&mut self.type_subst, impl_subst.clone());
                let saved_c = std::mem::replace(&mut self.const_subst, const_subst.clone());
                let mut params = Vec::new();
                if let Some(mode) = &method.self_param {
                    params.push(crate::items::register::receiver_param(mode, &self_ty));
                }
                for param in &method.params {
                    params.push(self.resolve_type(&param.ty)?);
                }
                if matches!(method.return_type, Some(ast_types::Type::ImplTrait { .. })) {
                    let receiver = usize::from(method.self_param.is_some());
                    let held = crate::items::HeldReturn {
                        key: inst_key,
                        owner: mangled.to_string(),
                        method: method.clone(),
                        self_ty: self_ty.clone(),
                        params: params.split_off(receiver),
                        subst: impl_subst.clone(),
                        const_subst: const_subst.clone(),
                    };
                    let registered = self.register_instance_return(held);
                    self.type_subst = saved_ty;
                    self.const_subst = saved_c;
                    registered?;
                    continue;
                }
                let ret = match &method.return_type {
                    Some(t) => self.resolve_type(t)?,
                    None => HirType::Void,
                };
                let result = self.written_grad_results.method(imp, &method.name.name);
                self.register_grad_method(&inst_key, method, result.cloned().as_ref())?;
                self.type_subst = saved_ty;
                self.const_subst = saved_c;
                self.functions.insert(inst_key.clone(), (params, ret));
                if let Some(sig) =
                    crate::extents::ExtentSignature::of(&method.params, method.return_type.as_ref())
                {
                    self.extent_sigs.insert(inst_key.clone(), sig);
                }
                self.impl_methods
                    .entry(mangled.to_string())
                    .or_default()
                    .insert(method.name.name.clone(), inst_key);
            }
            let saved_ty = std::mem::replace(&mut self.type_subst, impl_subst.clone());
            let saved_c = std::mem::replace(&mut self.const_subst, const_subst.clone());
            let registered = self.register_operator_impl(imp, mangled);
            self.type_subst = saved_ty;
            self.const_subst = saved_c;
            registered?;
            // The instance implements whatever the template's impl did. Mirrors the
            // checker; without it a `for` head over a generic iterator adapter would
            // find no protocol on the instance the head actually has.
            if let Some(trait_name) = &imp.trait_name {
                self.trait_impls
                    .insert((trait_name.name.clone(), mangled.to_string()));
            }
        }
        Ok(())
    }

    /// Give every struct and enum instance built before the generic impls were recorded
    /// (a field or payload naming `Tree<i32>` resolves in the declaration pass) its
    /// methods and trait conformances.
    pub(crate) fn register_existing_instance_methods(&mut self) -> Result<(), LoweringError> {
        let mut existing: Vec<(String, String, Vec<crate::MonoArg>)> = self
            .enum_instance_base
            .iter()
            .filter(|(_, base)| self.generic_impls.contains_key(*base))
            .map(|(mangled, base)| {
                let args = self
                    .enum_instance_args
                    .get(mangled)
                    .cloned()
                    .unwrap_or_default();
                (mangled.clone(), base.clone(), args)
            })
            .collect();
        existing.extend(
            self.struct_instances
                .iter()
                .filter(|(_, (base, _))| self.generic_impls.contains_key(base))
                .map(|(mangled, (base, args))| (mangled.clone(), base.clone(), args.clone())),
        );
        for (mangled, base, args) in existing {
            let (subst, const_subst) = split_mono_args(&self.template_generics(&base), &args);
            self.register_instance_methods(&base, &mangled, &subst, &const_subst, &ImplSet::All)?;
        }
        Ok(())
    }

    /// Emit one `HirItem::Impl` per generic impl of `base` in `which` for the instance
    /// `mangled`, with method bodies lowered under the impl's concrete type-parameter
    /// substitution.
    pub(crate) fn emit_instance_impls(
        &mut self,
        base: &str,
        mangled: &str,
        generics: &[ast_types::GenericParam],
        subst: &std::collections::HashMap<String, HirType>,
        const_subst: &std::collections::HashMap<String, u64>,
        which: &ImplSet,
    ) -> Result<(), LoweringError> {
        // A body building a larger instance of its own template is a level of a chain
        // too, so the instance is on the stack while its bodies lower.
        self.instance_stack
            .push((base.to_string(), mangled.to_string()));
        let emitted = self.emit_impls_of(base, mangled, generics, subst, const_subst, which);
        self.instance_stack.pop();
        emitted
    }

    /// [`Self::emit_instance_impls`] inside its stack entry.
    fn emit_impls_of(
        &mut self,
        base: &str,
        mangled: &str,
        generics: &[ast_types::GenericParam],
        subst: &std::collections::HashMap<String, HirType>,
        const_subst: &std::collections::HashMap<String, u64>,
        which: &ImplSet,
    ) -> Result<(), LoweringError> {
        let impls = self.generic_impls.get(base).cloned().unwrap_or_default();
        let self_type = self.impl_target_type(mangled)?;
        for imp in &impls {
            if !self.covers(which, imp) {
                continue;
            }
            let Some((impl_subst, impl_consts)) =
                self.impl_coverage(imp, generics, subst, const_subst)
            else {
                continue;
            };
            let const_subst = &impl_consts;
            // The checker refuses every call that would reach a method of an impl whose
            // bounds this instance misses, so the impl is not emitted for it: its bodies
            // call trait methods the argument does not have.
            if !self.instance_meets_impl_bounds(imp, &impl_subst) {
                continue;
            }
            let const_types = self.const_param_types(generics)?;
            // A generic method's instances are emitted per call, from its own worklist.
            let bodies: Vec<_> = imp
                .methods
                .iter()
                .filter(|m| m.generics.is_empty() && which.covers_method(&m.name.name))
                .collect();
            // A deferred set may leave an impl with nothing new to emit.
            if bodies.is_empty() && matches!(which, ImplSet::Method(_) | ImplSet::Rest(_)) {
                continue;
            }
            let params: Vec<_> = imp.generics.iter().collect();
            self.param_receivers =
                self.declared_receivers(&params, &impl_subst, |pass, subst| {
                    let subst = pass.with_impl_assoc(imp, subst)?;
                    let self_type = pass.opaque_self_type(imp, mangled, &subst)?;
                    pass.lower_instance_methods(
                        &self_type,
                        &bodies,
                        subst,
                        const_subst,
                        &const_types,
                    )
                    .map(drop)
                })?;
            let impl_subst = self.with_impl_assoc(imp, impl_subst)?;
            let lowered = self.lower_instance_methods(
                &self_type,
                &bodies,
                impl_subst,
                const_subst,
                &const_types,
            );
            self.param_receivers.clear();
            let methods = lowered?;
            self.mono_items.push(HirItem::Impl(HirImpl {
                type_name: mangled.to_string(),
                self_type: self_type.clone(),
                trait_name: imp.trait_name.as_ref().map(|t| t.name.clone()),
                methods,
                span: imp.span,
            }));
        }
        Ok(())
    }

    /// Lower `bodies` for one instance under its substitutions.
    pub(super) fn lower_instance_methods(
        &mut self,
        self_type: &HirType,
        bodies: &[&ast_types::MethodDef],
        subst: std::collections::HashMap<String, HirType>,
        const_subst: &std::collections::HashMap<String, u64>,
        const_types: &std::collections::HashMap<String, HirType>,
    ) -> Result<Vec<neuro_hir::HirMethod>, LoweringError> {
        let saved_ty = std::mem::replace(&mut self.type_subst, subst);
        let saved_c = std::mem::replace(&mut self.const_subst, const_subst.clone());
        let saved_ct = std::mem::replace(&mut self.const_types, const_types.clone());
        let lowered = bodies
            .iter()
            .map(|method| self.lower_method(self_type, method))
            .collect();
        self.type_subst = saved_ty;
        self.const_subst = saved_c;
        self.const_types = saved_ct;
        lowered
    }

    /// Whether every argument of an instance implements the traits its impl bounds the
    /// parameter by. Only declared traits count, as in the checker.
    fn instance_meets_impl_bounds(
        &self,
        imp: &ImplDef,
        impl_subst: &std::collections::HashMap<String, HirType>,
    ) -> bool {
        imp.generics.iter().all(|param| {
            let Some(concrete) = impl_subst.get(&param.name.name) else {
                return true;
            };
            let reached = param
                .bounds
                .iter()
                .flat_map(|bound| self.trait_closure(&bound.trait_name.name));
            reached.collect::<Vec<_>>().iter().all(|trait_name| {
                !self.traits.contains_key(trait_name)
                    || self.implements_derivable(concrete, trait_name)
                    || match concrete {
                        HirType::Struct(name)
                        | HirType::Enum(name)
                        | HirType::Newtype { name, .. } => self
                            .trait_impls
                            .contains(&(trait_name.clone(), name.clone())),
                        _ => false,
                    }
            })
        })
    }

    /// Whether `ty` implements a derivable trait with no `impl` block, by the checker's
    /// rule (`implements_without_impl`): a builtin type, a struct deriving it, or a `&T`
    /// for `Copy` and `Clone`.
    fn implements_derivable(&self, ty: &HirType, trait_name: &str) -> bool {
        use crate::items::register::{
            CLONE_TRAIT, COMPARABLE_TRAIT, COPY_TRAIT, DEBUG_TRAIT, FLOAT_TRAIT, HASHABLE_TRAIT,
            INTEGER_TRAIT, NUMERIC_TRAIT, PARTIAL_EQ_TRAIT,
        };
        let integer = matches!(
            ty,
            HirType::I8
                | HirType::I16
                | HirType::I32
                | HirType::I64
                | HirType::U8
                | HirType::U16
                | HirType::U32
                | HirType::U64
        );
        let float = matches!(
            ty,
            HirType::F16 | HirType::BF16 | HirType::F32 | HirType::F64
        );
        let text = matches!(ty, HirType::Bool | HirType::Char | HirType::String);
        let derives = |set: &std::collections::HashSet<String>| matches!(ty, HirType::Struct(name) if set.contains(name));
        if let HirType::Reference { mutable, .. } = ty {
            return !mutable && matches!(trait_name, COPY_TRAIT | CLONE_TRAIT);
        }
        match trait_name {
            COPY_TRAIT => self.is_copy(ty),
            CLONE_TRAIT => {
                matches!(ty, HirType::String) || derives(&self.clone_structs) || self.is_copy(ty)
            }
            DEBUG_TRAIT => integer || float || text || derives(&self.debug_structs),
            HASHABLE_TRAIT => integer || text || derives(&self.hashable_structs),
            PARTIAL_EQ_TRAIT => match ty {
                HirType::Newtype { inner, .. } => self.implements_derivable(inner, trait_name),
                _ => integer || float || text || derives(&self.partial_eq_structs),
            },
            COMPARABLE_TRAIT => integer || matches!(ty, HirType::Char | HirType::String),
            NUMERIC_TRAIT => integer || float,
            INTEGER_TRAIT => integer,
            FLOAT_TRAIT => float,
            _ => false,
        }
    }
}
