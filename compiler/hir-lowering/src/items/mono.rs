//! Monomorphization: a generic struct or enum instantiated per type-argument list, its
//! impl methods registered for the instance, and the instance items emitted.

use std::rc::Rc;

use ast_types::ImplDef;
use neuro_hir::{HirField, HirFunction, HirImpl, HirItem, HirParam, HirStruct, HirType};

use crate::autodiff::METHOD_SEPARATOR;
use crate::{ImplSet, Lowerer, LoweringError, MonoInstance};

/// Split a monomorphized instance's positional arguments into a type substitution and a
/// const substitution, keyed by the template's generic parameter names in order.
pub(super) fn split_mono_args(
    generics: &[ast_types::GenericParam],
    args: &[crate::MonoArg],
) -> (
    std::collections::HashMap<String, HirType>,
    std::collections::HashMap<String, u64>,
) {
    let mut type_subst = std::collections::HashMap::new();
    let mut const_subst = std::collections::HashMap::new();
    for (gp, arg) in generics.iter().zip(args) {
        match arg {
            crate::MonoArg::Type(t) => {
                type_subst.insert(gp.name.name.clone(), t.clone());
            }
            crate::MonoArg::Const(v) => {
                const_subst.insert(gp.name.name.clone(), *v);
            }
        }
    }
    (type_subst, const_subst)
}

impl Lowerer {
    /// Materialize a monomorphized generic-struct instance: register its
    /// concrete fields and impl-method signatures, queue its HIR items for emission,
    /// and return the mangled instance name. Idempotent per instance.
    pub(crate) fn instantiate_generic_struct(
        &mut self,
        base: &str,
        args: &[crate::MonoArg],
    ) -> Result<String, LoweringError> {
        let template = match self.generic_structs.get(base) {
            Some(t) => t.clone(),
            None => {
                return Err(LoweringError::UnresolvedType {
                    name: base.to_string(),
                });
            }
        };
        let mangled = crate::mangle_struct_instance(base, args);
        if !self.struct_instances.contains_key(&mangled) {
            let chain = self.next_link(base, None)?;
            self.struct_instances
                .insert(mangled.clone(), (base.to_string(), args.to_vec()));
            let (subst, const_subst) = split_mono_args(&template.generics, args);

            let saved_ty = std::mem::replace(&mut self.type_subst, subst.clone());
            let saved_c = std::mem::replace(&mut self.const_subst, const_subst.clone());
            let mut fields = Vec::with_capacity(template.fields.len());
            for field in &template.fields {
                fields.push((field.name.name.clone(), self.resolve_type(&field.ty)?));
            }
            self.type_subst = saved_ty;
            self.const_subst = saved_c;
            self.structs.insert(mangled.clone(), fields);

            if self.clone_structs.contains(base) {
                self.clone_structs.insert(mangled.clone());
            }
            for set in [
                &mut self.partial_eq_structs,
                &mut self.debug_structs,
                &mut self.hashable_structs,
            ] {
                if set.contains(base) {
                    set.insert(mangled.clone());
                }
            }

            let impls = self.born_impls(base, &mangled, chain);
            self.register_instance_methods(base, &mangled, &subst, &const_subst, &impls)?;
            self.mono_struct_pending.push(crate::MonoStruct {
                chain,
                base: base.to_string(),
                mangled: mangled.clone(),
                subst,
                const_subst,
                impls,
            });
        }
        Ok(mangled)
    }

    /// The impl's parameters bound for the instance whose arguments `subst` and
    /// `const_subst` hold under the declaration's parameter names, or `None` when the
    /// instance is not one the impl covers. Mirrors the checker: the impl's arguments
    /// (`W<T>`, `W<i32>`, `Pair<T, T>`) bind its parameters, then must spell the
    /// instance exactly.
    pub(super) fn impl_coverage(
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
    fn born_impls(&mut self, base: &str, mangled: &str, chain: crate::Chain) -> ImplSet {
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
                    params.push(super::register::receiver_param(mode, &self_ty));
                }
                for param in &method.params {
                    params.push(self.resolve_type(&param.ty)?);
                }
                if matches!(method.return_type, Some(ast_types::Type::ImplTrait { .. })) {
                    let receiver = usize::from(method.self_param.is_some());
                    let held = super::HeldReturn {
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
    pub(super) fn register_existing_instance_methods(&mut self) -> Result<(), LoweringError> {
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

    /// Emit the HIR items for one monomorphized struct instance: an ordinary
    /// `HirItem::Struct` plus one `HirItem::Impl` per generic impl, with method bodies
    /// lowered under the impl's concrete type-parameter substitution.
    pub(super) fn emit_mono_struct(&mut self, ms: &crate::MonoStruct) -> Result<(), LoweringError> {
        let template = match self.generic_structs.get(&ms.base) {
            Some(t) => t.clone(),
            None => {
                return Err(LoweringError::UnresolvedType {
                    name: ms.base.clone(),
                });
            }
        };

        let saved_ty = std::mem::replace(&mut self.type_subst, ms.subst.clone());
        let saved_c = std::mem::replace(&mut self.const_subst, ms.const_subst.clone());
        let mut hir_fields = Vec::with_capacity(template.fields.len());
        for field in &template.fields {
            hir_fields.push(HirField {
                name: field.name.name.clone(),
                ty: self.resolve_type(&field.ty)?,
                span: field.span,
            });
        }
        self.type_subst = saved_ty;
        self.const_subst = saved_c;
        self.mono_items.push(HirItem::Struct(HirStruct {
            name: ms.mangled.clone(),
            written_name: super::written_name(&ms.base),
            fields: hir_fields,
            span: template.span,
        }));

        self.emit_instance_impls(
            &ms.base,
            &ms.mangled,
            &template.generics,
            &ms.subst,
            &ms.const_subst,
            &ms.impls,
        )
    }

    /// Emit one `HirItem::Impl` per generic impl of `base` in `which` for the instance
    /// `mangled`, with method bodies lowered under the impl's concrete type-parameter
    /// substitution.
    pub(super) fn emit_instance_impls(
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
    fn lower_instance_methods(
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
        use super::register::{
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

    /// Materialize a monomorphized generic-enum instance: register its concrete
    /// variants, queue its HIR item for emission, and return the mangled instance name.
    /// Idempotent per instance.
    pub(crate) fn instantiate_generic_enum(
        &mut self,
        base: &str,
        args: &[crate::MonoArg],
    ) -> Result<String, LoweringError> {
        let template = match self.generic_enums.get(base) {
            Some(t) => t.clone(),
            None => {
                return Err(LoweringError::UnresolvedType {
                    name: base.to_string(),
                });
            }
        };
        let mangled = crate::mangle_struct_instance(base, args);
        if !self.enums.contains_key(&mangled) {
            let chain = self.next_link(base, None)?;
            let (subst, const_subst) = split_mono_args(&template.generics, args);
            let saved_ty = std::mem::replace(&mut self.type_subst, subst.clone());
            let saved_c = std::mem::replace(&mut self.const_subst, const_subst.clone());
            let variants = self.resolve_variants(&template);
            self.type_subst = saved_ty;
            self.const_subst = saved_c;
            self.enums.insert(mangled.clone(), variants?);
            self.enum_instance_base
                .insert(mangled.clone(), base.to_string());
            self.enum_instance_args
                .insert(mangled.clone(), args.to_vec());
            let impls = self.born_impls(base, &mangled, chain);
            self.register_instance_methods(base, &mangled, &subst, &const_subst, &impls)?;
            self.mono_enum_pending.push(crate::MonoEnum {
                chain,
                base: base.to_string(),
                mangled: mangled.clone(),
                subst,
                const_subst,
                impls,
            });
        }
        Ok(mangled)
    }

    /// The concrete instance a construction or pattern written with a generic enum's
    /// base name refers to, taken from the surrounding expected type.
    pub(crate) fn enum_instance_from_expected(
        &self,
        base: &str,
        expected: Option<&HirType>,
    ) -> Option<String> {
        let Some(HirType::Enum(name)) = expected else {
            return None;
        };
        (self.enum_instance_base.get(name).map(|s| s.as_str()) == Some(base)).then(|| name.clone())
    }

    /// Emit the HIR item for one monomorphized enum instance: an ordinary
    /// `HirItem::Enum` whose payload types are fully concrete.
    pub(super) fn emit_mono_enum(&mut self, me: &crate::MonoEnum) -> Result<(), LoweringError> {
        let template = match self.generic_enums.get(&me.base) {
            Some(t) => t.clone(),
            None => {
                return Err(LoweringError::UnresolvedType {
                    name: me.base.clone(),
                });
            }
        };
        let saved_ty = std::mem::replace(&mut self.type_subst, me.subst.clone());
        let saved_c = std::mem::replace(&mut self.const_subst, me.const_subst.clone());
        let lowered = self.lower_enum(&template);
        self.type_subst = saved_ty;
        self.const_subst = saved_c;
        let mut lowered = lowered?;
        lowered.name = me.mangled.clone();
        self.mono_items.push(HirItem::Enum(lowered));
        self.emit_instance_impls(
            &me.base,
            &me.mangled,
            &template.generics,
            &me.subst,
            &me.const_subst,
            &me.impls,
        )
    }

    /// Bind explicit turbofish arguments to `generics`, positionally.
    pub(crate) fn seed_turbofish(
        &mut self,
        generics: &[ast_types::GenericParam],
        type_args: &[ast_types::GenericArg],
        subst: &mut std::collections::HashMap<String, HirType>,
        const_subst: &mut std::collections::HashMap<String, u64>,
    ) -> Result<(), LoweringError> {
        for (gp, arg) in generics.iter().zip(type_args) {
            match arg {
                ast_types::GenericArg::Const { value, .. } => {
                    const_subst.insert(gp.name.name.clone(), *value as u64);
                }
                // The caller's own size parameter passed on: a bare name parses as a type.
                ast_types::GenericArg::Type(ast_types::Type::Named(id))
                    if self.const_subst.contains_key(&id.name) =>
                {
                    const_subst.insert(gp.name.name.clone(), self.const_subst[&id.name]);
                }
                ast_types::GenericArg::Type(ty) => {
                    subst.insert(gp.name.name.clone(), self.resolve_type(ty)?);
                }
                ast_types::GenericArg::Shape { dims, .. } => {
                    subst.insert(gp.name.name.clone(), self.resolve_shape_carrier(dims)?);
                }
            }
        }
        Ok(())
    }

    /// Lower the arguments of a call to the generic method `key` against what its
    /// instance already fixes (the impl's parameters) and what the turbofish names.
    pub(crate) fn lower_generic_method_args(
        &mut self,
        key: &str,
        type_args: &[ast_types::GenericArg],
        args: &[ast_types::Expr],
    ) -> Result<Vec<neuro_hir::HirExpr>, LoweringError> {
        let template = self.generic_methods.get(key).cloned().ok_or_else(|| {
            LoweringError::UnresolvedCall {
                target: key.to_string(),
            }
        })?;
        let def = &template.def;
        let (gnames, cnames) = generic_name_sets(&def.generics);
        let mut subst = template.subst.clone();
        let mut const_subst = template.const_subst.clone();
        self.seed_turbofish(&def.generics, type_args, &mut subst, &mut const_subst)?;
        let params: Vec<&ast_types::Type> = def.params.iter().map(|p| &p.ty).collect();
        self.lower_generic_args(
            &params,
            args,
            &gnames,
            &cnames,
            &mut subst,
            &mut const_subst,
        )
    }

    /// Instantiate the generic method `key` for one call, mirroring the checker: its own
    /// parameters come from the turbofish, then from unifying its parameter annotations
    /// against the lowered arguments. Queues the instance once and returns its method
    /// name within the type, with its visible (non-`self`) parameter types and return type.
    pub(crate) fn instantiate_generic_method(
        &mut self,
        key: &str,
        type_args: &[ast_types::GenericArg],
        lowered_args: &[neuro_hir::HirExpr],
        span: shared_types::Span,
    ) -> Result<(String, Vec<HirType>, HirType), LoweringError> {
        let template = self.generic_methods.get(key).cloned().ok_or_else(|| {
            LoweringError::UnresolvedCall {
                target: key.to_string(),
            }
        })?;
        let def = &template.def;
        let (gnames, cnames) = generic_name_sets(&def.generics);
        let mut subst = template.subst.clone();
        let mut const_subst = template.const_subst.clone();
        self.seed_turbofish(&def.generics, type_args, &mut subst, &mut const_subst)?;
        for (param, larg) in def.params.iter().zip(lowered_args) {
            self.unify_ast_hir(
                &param.ty,
                &larg.ty,
                &gnames,
                &cnames,
                &mut subst,
                &mut const_subst,
            );
        }
        self.infer_from_bounds(&def.generics, &mut subst, &mut const_subst);
        let unbound = def
            .generics
            .iter()
            .find(|g| !subst.contains_key(&g.name.name) && !const_subst.contains_key(&g.name.name));
        if let Some(gp) = unbound {
            return Err(LoweringError::UnresolvedType {
                name: format!("{} parameter '{}'", key, gp.name.name),
            });
        }

        // The instance marker holds a character no name can, so the instance never
        // collides with a method the type declares.
        let name = crate::mangle_instance(&def.name.name, &def.generics, &subst, &const_subst);
        let saved_ty = std::mem::replace(&mut self.type_subst, subst.clone());
        let saved_c = std::mem::replace(&mut self.const_subst, const_subst.clone());
        let signature = self.method_signature(&template.self_type, def);
        let instance_key = format!("{}__{}", template.type_name, name);
        let grad = self.register_grad_method(&instance_key, def, template.grad_result.as_ref());
        self.type_subst = saved_ty;
        self.const_subst = saved_c;
        let (params, ret) = signature?;
        grad?;

        self.functions
            .insert(instance_key.clone(), (params.clone(), ret.clone()));
        if self.mono_seen.insert(instance_key) {
            let chain = self.next_link(key, Some(span))?;
            self.mono_method_pending.push(crate::MonoMethod {
                chain,
                key: key.to_string(),
                name: name.clone(),
                subst,
                const_subst,
            });
        }
        let visible = match def.self_param {
            Some(_) => params.get(1..).unwrap_or_default().to_vec(),
            None => params,
        };
        Ok((name, visible, ret))
    }

    /// Emit one generic-method instance as a one-method `HirItem::Impl` of its type, so a
    /// backend lowers it, receiver and symbol included, exactly like a written method.
    pub(super) fn emit_mono_method(&mut self, mm: &crate::MonoMethod) -> Result<(), LoweringError> {
        let template = self.generic_methods.get(&mm.key).cloned().ok_or_else(|| {
            LoweringError::UnresolvedCall {
                target: mm.key.clone(),
            }
        })?;
        let mut const_types = template.const_types.clone();
        const_types.extend(self.const_param_types(&template.def.generics)?);
        let bodies = [&template.def];
        let owner = self.impl_declaring(&template.type_name, &template.def.name.name);
        let mut params: Vec<_> = template.def.generics.iter().collect();
        params.extend(owner.iter().flat_map(|imp| &imp.generics));
        self.param_receivers = self.declared_receivers(&params, &mm.subst, |pass, subst| {
            let self_type = match &owner {
                Some(imp) => pass.opaque_self_type(imp, &template.type_name, &subst)?,
                None => template.self_type.clone(),
            };
            pass.lower_instance_methods(&self_type, &bodies, subst, &mm.const_subst, &const_types)
                .map(drop)
        })?;
        let lowered = self.lower_instance_methods(
            &template.self_type,
            &bodies,
            mm.subst.clone(),
            &mm.const_subst,
            &const_types,
        );
        self.param_receivers.clear();
        let mut method = lowered?
            .pop()
            .ok_or_else(|| LoweringError::UnresolvedCall {
                target: mm.key.clone(),
            })?;
        method.name = mm.name.clone();
        let key = format!("{}{METHOD_SEPARATOR}{}", template.type_name, mm.name);
        self.marks.add(&key, &template.def.attributes);
        self.mono_items.push(HirItem::Impl(HirImpl {
            type_name: template.type_name.clone(),
            self_type: template.self_type.clone(),
            trait_name: None,
            methods: vec![method],
            span: template.def.span,
        }));
        Ok(())
    }

    /// Lower one monomorphized instance of a generic template: substitute its type
    /// parameters (via [`Lowerer::type_subst`]) and emit a concrete function named by
    /// the instance's mangled name.
    pub(super) fn lower_mono_instance(
        &mut self,
        instance: &MonoInstance,
    ) -> Result<HirFunction, LoweringError> {
        let template = match self.generic_templates.get(&instance.fn_name) {
            Some(t) => t.clone(),
            None => {
                return Err(LoweringError::UnresolvedCall {
                    target: instance.fn_name.clone(),
                });
            }
        };

        let generics: Vec<_> = template.generics.iter().collect();
        self.param_receivers =
            self.declared_receivers(&generics, &instance.subst, |pass, subst| {
                pass.lower_template(&template, instance, subst).map(drop)
            })?;
        let lowered = self.lower_template(&template, instance, instance.subst.clone());
        self.param_receivers.clear();
        lowered
    }

    /// Lower `template`'s signature and body under `subst`, named for `instance`.
    fn lower_template(
        &mut self,
        template: &ast_types::FunctionDef,
        instance: &MonoInstance,
        subst: std::collections::HashMap<String, HirType>,
    ) -> Result<HirFunction, LoweringError> {
        let const_types = self.const_param_types(&template.generics)?;
        let saved_ty = std::mem::replace(&mut self.type_subst, subst);
        let saved_c = std::mem::replace(&mut self.const_subst, instance.const_subst.clone());
        let saved_ct = std::mem::replace(&mut self.const_types, const_types);

        let mut params = Vec::with_capacity(template.params.len());
        for param in &template.params {
            params.push(HirParam {
                name: param.name.name.clone(),
                ty: self.resolve_type(&param.ty)?,
                span: param.span,
            });
        }
        let param_types: Vec<HirType> = params.iter().map(|param| param.ty.clone()).collect();
        let return_type = self.template_return_type(template, &param_types)?;

        let target = super::target_of(&template.attributes);
        self.push_scope();
        for param in &params {
            self.define(param.name.clone(), param.ty.clone());
        }
        let mut body = self.bind_parameter_extents(&template.params, template.span)?;
        body.extend(self.lower_function_body(
            &template.body,
            &return_type,
            template.return_type.as_ref(),
            target,
        )?);
        self.pop_scope();
        let result_extents = super::gpu_result_extents(
            target,
            &params,
            &return_type,
            &body,
            &template.name.name,
            template.span,
        )?;
        params.extend(super::caller_location_param(
            &template.attributes,
            template.span,
        ));

        self.type_subst = saved_ty;
        self.const_subst = saved_c;
        self.const_types = saved_ct;

        Ok(HirFunction {
            result_extents,
            name: instance.mangled.clone(),
            params,
            return_type,
            body,
            target,
            span: template.span,
        })
    }
}

/// The names of `generics` split by kind: type parameters, then const parameters.
pub(crate) fn generic_name_sets(
    generics: &[ast_types::GenericParam],
) -> (
    std::collections::HashSet<String>,
    std::collections::HashSet<String>,
) {
    let (types, consts): (Vec<_>, Vec<_>) = generics.iter().partition(|g| {
        matches!(
            g.kind,
            ast_types::GenericParamKind::Type | ast_types::GenericParamKind::Shape
        )
    });
    (
        types.iter().map(|g| g.name.name.clone()).collect(),
        consts.iter().map(|g| g.name.name.clone()).collect(),
    )
}

/// Whether `ty` names a type or const parameter of `gnames` / `cnames` that `subst` /
/// `const_subst` has not bound yet, so a context written in it fixes nothing there.
pub(crate) fn mentions_any(
    ty: &ast_types::Type,
    gnames: &std::collections::HashSet<String>,
    cnames: &std::collections::HashSet<String>,
    subst: &std::collections::HashMap<String, neuro_hir::HirType>,
    const_subst: &std::collections::HashMap<String, u64>,
) -> bool {
    let open_type = |name: &str| gnames.contains(name) && !subst.contains_key(name);
    let open_const = |name: &str| cnames.contains(name) && !const_subst.contains_key(name);
    let inner = |ty: &ast_types::Type| mentions_any(ty, gnames, cnames, subst, const_subst);
    match ty {
        ast_types::Type::Named(ident) => open_type(&ident.name) || open_const(&ident.name),
        ast_types::Type::Reference { inner: of, .. }
        | ast_types::Type::Slice { element: of, .. } => inner(of),
        ast_types::Type::Array { element, size, .. } => {
            matches!(size, ast_types::ArraySize::Const(id) if open_const(&id.name))
                || inner(element)
        }
        ast_types::Type::Tuple { elements, .. } => elements.iter().any(inner),
        ast_types::Type::Generic { args, .. } => args.iter().any(|arg| match arg {
            ast_types::GenericArg::Type(ty) => inner(ty),
            ast_types::GenericArg::Const { .. } => false,
            ast_types::GenericArg::Shape { dims, .. } => dims
                .iter()
                .any(|dim| dim_is_open(dim, &open_type, &open_const)),
        }),
        ast_types::Type::Function { params, ret, .. } => params.iter().any(inner) || inner(ret),
        ast_types::Type::Tensor {
            element_type,
            shape,
            ..
        } => {
            shape
                .iter()
                .any(|dim| dim_is_open(dim, &open_type, &open_const))
                || inner(element_type)
        }
        ast_types::Type::ImplTrait { .. } | ast_types::Type::DynTrait { .. } => false,
    }
}

/// Whether a shape entry reads a parameter nothing has bound yet: an extent parameter,
/// one inside an extent expression, or a splice.
fn dim_is_open(
    dim: &ast_types::TensorDim,
    open_type: &dyn Fn(&str) -> bool,
    open_const: &dyn Fn(&str) -> bool,
) -> bool {
    match &dim.extent {
        ast_types::TensorExtent::Param(id) => open_const(&id.name),
        ast_types::TensorExtent::Splice(id) => open_type(&id.name),
        ast_types::TensorExtent::Expr(expr) => reads_open(expr, open_type, open_const),
        ast_types::TensorExtent::Literal(_)
        | ast_types::TensorExtent::Dynamic(_)
        | ast_types::TensorExtent::NamedDynamic(_) => false,
    }
}

fn reads_open(
    expr: &ast_types::Expr,
    open_type: &dyn Fn(&str) -> bool,
    open_const: &dyn Fn(&str) -> bool,
) -> bool {
    match expr {
        ast_types::Expr::Identifier(id) => open_const(&id.name),
        ast_types::Expr::Paren(inner, _) => reads_open(inner, open_type, open_const),
        ast_types::Expr::Binary { left, right, .. } => {
            reads_open(left, open_type, open_const) || reads_open(right, open_type, open_const)
        }
        ast_types::Expr::Call { func, .. } => matches!(&**func,
            ast_types::Expr::FieldAccess { object, .. }
                if matches!(&**object, ast_types::Expr::Identifier(id) if open_type(&id.name))),
        _ => false,
    }
}
